"""Train and compare proteomics VAE variants, with a fair, MNAR-aware evaluation.

Everything is scored on one common scale: standardized log2 intensity, per protein.
That matters because a model fit to 2**x (the NB control) otherwise gets credit for
across-protein mean differences, which is not the quantity of interest.

Two hold-out schemes, both carved out of the observed entries of every line:
  * MCAR  - entries removed uniformly at random.
  * MNAR  - entries removed with probability increasing as the value falls, mimicking the
            detection process the data actually has. This is where a self-masking
            detection model should earn its place; a model that ignores MNAR should
            over-estimate these values (positive bias).
Lines are also split, so the MNAR/MCAR entries of held-out lines test both at once.
"""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from protvae import ProtVAE, NBVAE   # noqa: E402

P = argparse.ArgumentParser()
P.add_argument("--data", default="out/s1")
P.add_argument("--outdir", default="out/s2v2")
P.add_argument("--name", default="full")
P.add_argument("--likelihood", default="studentt", choices=["studentt", "gaussian", "nb", "pca"])
P.add_argument("--decoder", default="mlp", choices=["mlp", "linear"])
P.add_argument("--detection", default="selfmask", choices=["selfmask", "none"])
P.add_argument("--no_mask_input", action="store_true")
P.add_argument("--latent", type=int, default=32)
P.add_argument("--hidden", type=int, default=512)
P.add_argument("--layers", type=int, default=2)
P.add_argument("--dropout", type=float, default=0.1)
P.add_argument("--beta", type=float, default=1.0)
P.add_argument("--lam_det", type=float, default=1.0)
P.add_argument("--epochs", type=int, default=3000)
P.add_argument("--lr", type=float, default=1e-3)
P.add_argument("--wd", type=float, default=1e-4)
P.add_argument("--batch", type=int, default=128)
P.add_argument("--patience", type=int, default=300)
P.add_argument("--seed", type=int, default=0)
P.add_argument("--mask_aug", type=float, default=0.0,
               help="fraction of visible entries hidden from the encoder each step; the "
                    "likelihood still scores them, so the model learns to impute")
P.add_argument("--n_pred_samples", type=int, default=1)
A = P.parse_args()

torch.manual_seed(A.seed); np.random.seed(A.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(A.outdir, exist_ok=True)
rng = np.random.default_rng(A.seed)

# ----------------------------------------------------------------- data + splits
X = np.load(f"{A.data}/X.npy"); obs = np.load(f"{A.data}/obs.npy")
n, G = X.shape

perm = rng.permutation(n)
n_te, n_va = int(0.15 * n), int(0.10 * n)
te_l, va_l, tr_l = perm[:n_te], perm[n_te:n_te + n_va], perm[n_te + n_va:]

# ---- hold-out entries: 5% MCAR + 5% MNAR, disjoint
idx_obs = np.argwhere(obs)
vals = X[obs]
k = int(0.05 * len(idx_obs))
mcar_sel = rng.choice(len(idx_obs), k, replace=False)
rest = np.setdiff1d(np.arange(len(idx_obs)), mcar_sel, assume_unique=False)
# MNAR: probability of being dropped falls with the value, matching the detection curve
# fitted in Stage 1 (logit slope ~2.2 per SD of abundance).
zv = (vals[rest] - vals[rest].mean()) / vals[rest].std()
w = 1.0 / (1.0 + np.exp(2.2 * zv))          # low values -> high drop probability
w = w / w.sum()
mnar_sel = rng.choice(rest, k, replace=False, p=w)

held_mcar = np.zeros_like(obs); held_mnar = np.zeros_like(obs)
held_mcar[idx_obs[mcar_sel, 0], idx_obs[mcar_sel, 1]] = True
held_mnar[idx_obs[mnar_sel, 0], idx_obs[mnar_sel, 1]] = True
ent = obs & ~held_mcar & ~held_mnar          # what the model is allowed to see

# ---- standardize on training-visible entries only
vis = ent.copy(); vis[te_l] = False; vis[va_l] = False
mu_g = np.zeros(G, np.float32); sd_g = np.ones(G, np.float32)
for j in range(G):
    c = X[vis[:, j], j]
    if len(c) > 5:
        mu_g[j], sd_g[j] = c.mean(), max(c.std(), 1e-2)
Z = np.where(obs, (X - mu_g) / sd_g, 0.0).astype(np.float32)

Xt = torch.tensor(Z, device=dev)
Mt = torch.tensor(ent.astype(np.float32), device=dev)
off = torch.tensor((ent.mean(1) - ent.mean()).astype(np.float32) * 3.0, device=dev)
tr = torch.tensor(tr_l, device=dev); va = torch.tensor(va_l, device=dev); te = torch.tensor(te_l, device=dev)

if A.likelihood == "nb":
    C = np.where(ent, np.clip(2.0 ** X, 0, 1e7), 0.0).astype(np.float32)
    Ct = torch.tensor(C, device=dev); lib = Ct.sum(1).clamp_min(1.0)
    med_lib = float(np.median(lib.cpu().numpy()))


def metrics(pred_std, mask, name):
    """pred_std, truth on the standardized per-protein scale."""
    m = torch.tensor(mask, device=dev)
    if m.sum() == 0:
        return {}
    p, t = pred_std[m], Xt[m]
    d = p - t
    out = {f"{name}_rmse": float(torch.sqrt((d ** 2).mean())),
           f"{name}_bias": float(d.mean()),
           f"{name}_pearson": float(torch.corrcoef(torch.stack([p, t]))[0, 1]),
           f"{name}_n": int(m.sum())}
    # per-protein correlation, median over proteins with >=20 held-out entries
    cols = torch.where(m.any(0))[0]
    rs = []
    for j in cols.tolist():
        mj = m[:, j]
        if int(mj.sum()) >= 20:
            pj, tj = pred_std[mj, j], Xt[mj, j]
            if float(tj.std()) > 1e-6 and float(pj.std()) > 1e-6:
                rs.append(float(torch.corrcoef(torch.stack([pj, tj]))[0, 1]))
    out[f"{name}_per_protein_r_median"] = float(np.median(rs)) if rs else None
    out[f"{name}_per_protein_n"] = len(rs)
    return out


# ----------------------------------------------------------------- PCA baseline
if A.likelihood == "pca":
    Zi = np.where(ent, Z, 0.0)
    # iterative soft-impute style PCA on the visible entries
    cur = Zi.copy()
    for _ in range(30):
        U, S, Vt = np.linalg.svd(cur, full_matrices=False)
        S[A.latent:] = 0
        rec = (U * S) @ Vt
        cur = np.where(ent, Z, rec)
    pred = torch.tensor(rec.astype(np.float32), device=dev)
    res = {"config": vars(A), "n_genes": G}
    for nm, msk in (("mcar", held_mcar), ("mnar", held_mnar)):
        res.update(metrics(pred, msk, nm))
        res.update(metrics(pred, msk & np.isin(np.arange(n), te_l)[:, None], nm + "_testlines"))
    json.dump({"result": res}, open(f"{A.outdir}/{A.name}_result.json", "w"), indent=2)
    np.save(f"{A.outdir}/{A.name}_latent.npy", (U * S)[:, :A.latent])
    print(json.dumps(res, indent=2)); sys.exit(0)

# ----------------------------------------------------------------- model
if A.likelihood == "nb":
    model = NBVAE(G, A.latent, A.hidden, A.layers, A.dropout).to(dev)
else:
    model = ProtVAE(G, A.latent, A.hidden, A.layers, A.dropout, likelihood=A.likelihood,
                    decoder=A.decoder, detection=A.detection,
                    use_mask_input=not A.no_mask_input).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=A.lr, weight_decay=A.wd)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, A.epochs)


def fwd(idx, beta, aug=0.0):
    """aug: hide a random slice of the visible entries from the ENCODER only. The
    decoder likelihood still scores them, so the objective becomes denoising/imputation
    rather than plain reconstruction."""
    m_full = Mt[idx]
    if aug > 0:
        keep = (torch.rand_like(m_full) > aug).float()
        m_in = m_full * keep
    else:
        m_in = m_full
    if A.likelihood == "nb":
        return model(Ct[idx], m_in, lib[idx], beta=beta, score_mask=m_full)
    return model(Xt[idx], m_in, beta=beta, lam_det=A.lam_det, sample_offset=off[idx],
                 score_mask=m_full)


@torch.no_grad()
def predict_std():
    """Decoder mean for every line, on the standardized per-protein scale."""
    model.eval()
    if A.likelihood == "nb":
        h = model.enc(torch.cat([torch.log1p(Ct) * Mt, Mt], -1))
        rho = F.softmax(model.out(model.dec(model.to_mu(h))), -1)
        mu = rho * med_lib
        lg = torch.log2(mu.clamp_min(1e-6))
        return (lg - torch.tensor(mu_g, device=dev)) / torch.tensor(sd_g, device=dev)
    mu_z, _ = model.encode(Xt, Mt)
    return model.decode(mu_z)


best, best_state, bad, hist = np.inf, None, 0, []
t0 = time.time()
for ep in range(A.epochs):
    model.train()
    warm = min(1.0, (ep + 1) / 200)
    idx = tr[torch.randperm(len(tr), device=dev)]
    tot = 0.0
    for i in range(0, len(idx), A.batch):
        b = idx[i:i + A.batch]
        o = fwd(b, A.beta * warm, aug=A.mask_aug)
        opt.zero_grad(); o["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step(); tot += float(o["loss"].detach()) * len(b)
    sched.step()
    if (ep + 1) % 10 == 0:
        model.eval()
        with torch.no_grad():
            vl = float(fwd(va, A.beta)["loss"])
        hist.append({"epoch": ep + 1, "train": tot / len(idx), "val": vl})
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 10
            if bad >= A.patience:
                print(f"early stop {ep+1}", flush=True); break
if best_state:
    model.load_state_dict(best_state)

pred = predict_std()
res = {"config": vars(A), "n_genes": G, "minutes": (time.time() - t0) / 60,
       "n_train_lines": len(tr_l), "n_test_lines": len(te_l), "val_loss": best}
is_te = np.zeros(n, bool); is_te[te_l] = True
for nm, msk in (("mcar", held_mcar), ("mnar", held_mnar)):
    res.update(metrics(pred, msk, nm))
    res.update(metrics(pred, msk & is_te[:, None], nm + "_testlines"))

# held-out log density under the model's own likelihood (comparable across t/gaussian)
if A.likelihood in ("studentt", "gaussian"):
    with torch.no_grad():
        for nm, msk in (("mcar", held_mcar), ("mnar", held_mnar)):
            m = torch.tensor(msk, device=dev)
            res[f"{nm}_loglik"] = float(model.log_px(Xt, pred)[m].mean())

# does the detection head predict which entries are missing?
if A.likelihood != "nb" and A.detection == "selfmask":
    with torch.no_grad():
        logit = model.det_a + model.det_b() * pred + off.unsqueeze(-1)
        p = torch.sigmoid(logit).cpu().numpy().ravel()
    y = obs.ravel()
    from sklearn.metrics import roc_auc_score
    s = rng.choice(len(y), min(2_000_000, len(y)), replace=False)
    res["detection_auc"] = float(roc_auc_score(y[s], p[s]))
    res["detection_b_median"] = float(model.det_b().median())

with torch.no_grad():
    model.eval()
    if A.likelihood == "nb":
        h = model.enc(torch.cat([torch.log1p(Ct) * Mt, Mt], -1)); Zl = model.to_mu(h)
    else:
        Zl, _ = model.encode(Xt, Mt)
np.save(f"{A.outdir}/{A.name}_latent.npy", Zl.cpu().numpy())
np.save(f"{A.outdir}/{A.name}_splits.npy", is_te.astype(int))
torch.save(model.state_dict(), f"{A.outdir}/{A.name}_model.pt")
json.dump({"result": res, "history": hist[-40:]}, open(f"{A.outdir}/{A.name}_result.json", "w"), indent=2)
print(json.dumps(res, indent=2), flush=True)
