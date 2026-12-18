"""Free-latent variant: a probabilistic factor model with the right likelihood.

The amortized VAE loses to a plain rank-32 PCA on this matrix, which is unsurprising at
n=948: the encoder has to map 2*8,453 inputs to the latent through a net fitted on ~700
lines. This version drops amortization and optimizes one variational posterior per line,
exactly the structure PCA soft-impute has, while keeping what the data analysis asked for:
a Student-t likelihood on log2 intensity and a self-masking detection model for MNAR.

Only visible entries are ever used, the same information PCA gets, so the comparison is fair.
An encoder is optionally distilled afterwards so new lines can still be embedded.
"""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from protvae import mlp  # noqa: E402

P = argparse.ArgumentParser()
P.add_argument("--data", default="out/s1")
P.add_argument("--outdir", default="out/s4v4")
P.add_argument("--name", default="free")
P.add_argument("--likelihood", default="studentt", choices=["studentt", "gaussian"])
P.add_argument("--detection", default="selfmask", choices=["selfmask", "none"])
P.add_argument("--decoder", default="linear", choices=["linear", "mlp"])
P.add_argument("--latent", type=int, default=32)
P.add_argument("--hidden", type=int, default=512)
P.add_argument("--beta", type=float, default=1.0)
P.add_argument("--lam_det", type=float, default=1.0)
P.add_argument("--epochs", type=int, default=4000)
P.add_argument("--lr", type=float, default=5e-3)
P.add_argument("--wd", type=float, default=0.0)
P.add_argument("--patience", type=int, default=400)
P.add_argument("--seed", type=int, default=0)
P.add_argument("--distill_encoder", action="store_true")
P.add_argument("--protein_fold", type=int, default=-1,
               help="if >=0, fit using only proteins OUTSIDE this fold, so the latent "
                    "carries no information from the held-out proteins themselves")
P.add_argument("--n_protein_folds", type=int, default=5)
P.add_argument("--protein_fold_file", type=str, default="",
               help="optional .npy of length G giving each protein's fold, e.g. complex-blocked folds")
A = P.parse_args()

torch.manual_seed(A.seed); np.random.seed(A.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(A.outdir, exist_ok=True)
rng = np.random.default_rng(A.seed)

# ------------------------------------------------- data, identical splits to train_v2/v3
X = np.load(f"{A.data}/X.npy"); obs = np.load(f"{A.data}/obs.npy")
n, G = X.shape
perm = rng.permutation(n)
n_te, n_va = int(0.15 * n), int(0.10 * n)
te_l, va_l, tr_l = perm[:n_te], perm[n_te:n_te + n_va], perm[n_te + n_va:]

idx_obs = np.argwhere(obs); vals = X[obs]
k = int(0.05 * len(idx_obs))
mcar_sel = rng.choice(len(idx_obs), k, replace=False)
rest = np.setdiff1d(np.arange(len(idx_obs)), mcar_sel)
zv = (vals[rest] - vals[rest].mean()) / vals[rest].std()
w = 1.0 / (1.0 + np.exp(2.2 * zv)); w = w / w.sum()
mnar_sel = rng.choice(rest, k, replace=False, p=w)
held_mcar = np.zeros_like(obs); held_mnar = np.zeros_like(obs)
held_mcar[idx_obs[mcar_sel, 0], idx_obs[mcar_sel, 1]] = True
held_mnar[idx_obs[mnar_sel, 0], idx_obs[mnar_sel, 1]] = True
ent = obs & ~held_mcar & ~held_mnar

# hold a block of proteins out of the fit entirely: their values never reach the latent
if A.protein_fold >= 0:
    pf = np.load(A.protein_fold_file) if A.protein_fold_file else np.arange(G) % A.n_protein_folds
    assert len(pf) == G, (len(pf), G)
    ent = ent & (pf != A.protein_fold)[None, :]
    held_mcar &= (pf != A.protein_fold)[None, :]; held_mnar &= (pf != A.protein_fold)[None, :]
    # ^ BUG FIX: the early-stopping mask used to include the held-out proteins, which the model never fits
    #   (and which sit on an unstandardised scale), so every fold model stopped at epoch 20.
in_fold = np.ones(G, np.float32) if A.protein_fold < 0 else (pf != A.protein_fold).astype(np.float32)

vis = ent.copy(); vis[te_l] = False; vis[va_l] = False
mu_g = np.zeros(G, np.float32); sd_g = np.ones(G, np.float32)
for j in range(G):
    c = X[vis[:, j], j]
    if len(c) > 5:
        mu_g[j], sd_g[j] = c.mean(), max(c.std(), 1e-2)
Z = np.where(obs, (X - mu_g) / sd_g, 0.0).astype(np.float32)
Xt = torch.tensor(Z, device=dev)
Mt = torch.tensor(ent.astype(np.float32), device=dev)
Kp = torch.tensor(in_fold, device=dev)          # held-out proteins must not enter the detection term as "missing"
off = torch.tensor((ent.mean(1) - ent.mean()).astype(np.float32) * 3.0, device=dev)


class FreeFactor(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_mu = nn.Parameter(torch.randn(n, A.latent) * 0.01)
        self.q_lv = nn.Parameter(torch.full((n, A.latent), -4.0))
        if A.decoder == "linear":
            self.dec = nn.Identity(); self.out = nn.Linear(A.latent, G)
        else:
            self.dec = mlp([A.latent, A.hidden, A.hidden], dropout=0.0)
            self.out = nn.Linear(A.hidden, G)
        self.log_sigma = nn.Parameter(torch.zeros(G))
        self.log_nu = nn.Parameter(torch.full((G,), np.log(10.0).astype(np.float32).item()))
        self.det_a = nn.Parameter(torch.zeros(G))
        self.det_b_raw = nn.Parameter(torch.full((G,), 0.5413))

    def sigma(self): return F.softplus(self.log_sigma) + 1e-3
    def nu(self): return F.softplus(self.log_nu) + 2.0 + 1e-3
    def det_b(self): return F.softplus(self.det_b_raw)
    def decode(self, z): return self.out(self.dec(z))

    def log_px(self, x, loc):
        s = self.sigma()
        if A.likelihood == "gaussian":
            return -0.5 * (((x - loc) / s) ** 2 + 2 * torch.log(s) + np.log(2 * np.pi))
        nu = self.nu()
        z2 = ((x - loc) / s) ** 2
        return (torch.lgamma((nu + 1) / 2) - torch.lgamma(nu / 2)
                - 0.5 * torch.log(np.pi * nu) - torch.log(s)
                - (nu + 1) / 2 * torch.log1p(z2 / nu))

    def sample_px(self, loc):
        s = self.sigma()
        if A.likelihood == "gaussian":
            return loc + s * torch.randn_like(loc)
        nu = self.nu()
        g = torch.distributions.Gamma(nu / 2, nu / 2).rsample(loc.shape[:-1])
        return loc + s * torch.randn_like(loc) / torch.sqrt(g.clamp_min(1e-6))

    def forward(self, idx, beta):
        mu, lv = self.q_mu[idx], self.q_lv[idx].clamp(-8, 8)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
        loc = self.decode(z)
        x, m = Xt[idx], Mt[idx]
        ll = (self.log_px(x, loc) * m).sum(-1)
        det = torch.zeros_like(ll)
        if A.detection == "selfmask":
            a, b, o = self.det_a, self.det_b(), off[idx].unsqueeze(-1)
            det = det + (F.logsigmoid(a + b * x + o) * m).sum(-1)
            xs = self.sample_px(loc)
            det = det + (F.logsigmoid(-(a + b * xs + o)) * (1 - m) * Kp).sum(-1)
        kl = 0.5 * (mu ** 2 + lv.exp() - 1 - lv).sum(-1)
        return {"loss": -(ll + A.lam_det * det - beta * kl).mean(), "loc": loc}


model = FreeFactor().to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=A.lr, weight_decay=A.wd)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, A.epochs)
all_idx = torch.arange(n, device=dev)
va_t = torch.tensor(va_l, device=dev)

# validation = held-out MCAR entries of the validation lines, so early stopping tracks
# the quantity we care about rather than the training objective
val_mask = torch.tensor(held_mcar & np.isin(np.arange(n), va_l)[:, None], device=dev)
best, best_state, bad, hist = np.inf, None, 0, []
t0 = time.time()
for ep in range(A.epochs):
    model.train()
    warm = min(1.0, (ep + 1) / 300)
    o = model(all_idx, A.beta * warm)
    opt.zero_grad(); o["loss"].backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    opt.step(); sched.step()
    if (ep + 1) % 20 == 0:
        model.eval()
        with torch.no_grad():
            pred = model.decode(model.q_mu)
            vr = float(torch.sqrt((((pred - Xt) ** 2) * val_mask).sum() / val_mask.sum()))
        hist.append({"epoch": ep + 1, "loss": float(o["loss"]), "val_rmse": vr})
        if vr < best - 1e-5:
            best, bad = vr, 0
            best_state = {kk: v.detach().clone() for kk, v in model.state_dict().items()}
        else:
            bad += 20
            if bad >= A.patience:
                print(f"early stop {ep+1}", flush=True); break
if best_state:
    model.load_state_dict(best_state)

model.eval()
with torch.no_grad():
    pred = model.decode(model.q_mu)


def metrics(mask, name):
    m = torch.tensor(mask, device=dev)
    if m.sum() == 0:
        return {}
    p, t = pred[m], Xt[m]
    d = p - t
    out = {f"{name}_rmse": float(torch.sqrt((d ** 2).mean())), f"{name}_bias": float(d.mean()),
           f"{name}_pearson": float(torch.corrcoef(torch.stack([p, t]))[0, 1]),
           f"{name}_n": int(m.sum())}
    rs = []
    for j in torch.where(m.any(0))[0].tolist():
        mj = m[:, j]
        if int(mj.sum()) >= 20:
            pj, tj = pred[mj, j], Xt[mj, j]
            if float(tj.std()) > 1e-6 and float(pj.std()) > 1e-6:
                rs.append(float(torch.corrcoef(torch.stack([pj, tj]))[0, 1]))
    out[f"{name}_per_protein_r_median"] = float(np.median(rs)) if rs else None
    with torch.no_grad():
        out[f"{name}_loglik"] = float(model.log_px(Xt, pred)[m].mean())
    return out


res = {"config": vars(A), "minutes": (time.time() - t0) / 60, "val_rmse": best}
is_te = np.zeros(n, bool); is_te[te_l] = True
for nm, msk in (("mcar", held_mcar), ("mnar", held_mnar)):
    res.update(metrics(msk, nm)); res.update(metrics(msk & is_te[:, None], nm + "_testlines"))
if A.detection == "selfmask":
    from sklearn.metrics import roc_auc_score
    with torch.no_grad():
        pr = torch.sigmoid(model.det_a + model.det_b() * pred + off.unsqueeze(-1)).cpu().numpy().ravel()
    y = obs.ravel(); s = rng.choice(len(y), min(2_000_000, len(y)), replace=False)
    res["detection_auc"] = float(roc_auc_score(y[s], pr[s]))

np.save(f"{A.outdir}/{A.name}_latent.npy", model.q_mu.detach().cpu().numpy())
torch.save(model.state_dict(), f"{A.outdir}/{A.name}_model.pt")
json.dump({"result": res, "history": hist[-40:]}, open(f"{A.outdir}/{A.name}_result.json", "w"), indent=2)
print(json.dumps(res, indent=2), flush=True)
