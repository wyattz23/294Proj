"""Train and compare proteomics VAE variants.

Evaluation has two independent axes:
  * held-out ENTRIES  - 10% of observed values masked out at random; we report imputation
    RMSE/Pearson and the held-out log density. This scores the likelihood.
  * held-out LINES    - 15% of cell lines never seen in training; we report the same on
    their observed entries, plus a lineage linear probe on the latent.

Usage: python -I src/train_protvae.py --config NAME [--epochs N] ...
"""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from protvae import ProtVAE, NBVAE   # noqa: E402

P = argparse.ArgumentParser()
P.add_argument("--data", default="out/s1")
P.add_argument("--outdir", default="out/s2")
P.add_argument("--name", default="full")
P.add_argument("--likelihood", default="studentt", choices=["studentt", "gaussian", "nb"])
P.add_argument("--decoder", default="mlp", choices=["mlp", "linear"])
P.add_argument("--detection", default="selfmask", choices=["selfmask", "none"])
P.add_argument("--no_mask_input", action="store_true")
P.add_argument("--latent", type=int, default=32)
P.add_argument("--hidden", type=int, default=512)
P.add_argument("--layers", type=int, default=2)
P.add_argument("--dropout", type=float, default=0.1)
P.add_argument("--beta", type=float, default=1.0)
P.add_argument("--lam_det", type=float, default=1.0)
P.add_argument("--epochs", type=int, default=2000)
P.add_argument("--lr", type=float, default=1e-3)
P.add_argument("--wd", type=float, default=1e-4)
P.add_argument("--batch", type=int, default=128)
P.add_argument("--patience", type=int, default=200)
P.add_argument("--seed", type=int, default=0)
P.add_argument("--min_det", type=float, default=0.0, help="drop proteins below this detection rate")
A = P.parse_args()

torch.manual_seed(A.seed); np.random.seed(A.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(A.outdir, exist_ok=True)

# ----------------------------------------------------------------- data
X = np.load(f"{A.data}/X.npy")          # lines x proteins, NaN = not detected
obs = np.load(f"{A.data}/obs.npy")
n, G = X.shape
if A.min_det > 0:
    keep = obs.mean(0) >= A.min_det
    X, obs, G = X[:, keep], obs[:, keep], int(keep.sum())
    np.save(f"{A.outdir}/{A.name}_genekeep.npy", keep)

rng = np.random.default_rng(A.seed)
# held-out lines
perm = rng.permutation(n)
n_test = int(0.15 * n); n_val = int(0.10 * n)
te_l, va_l, tr_l = perm[:n_test], perm[n_test:n_test + n_val], perm[n_test + n_val:]
# held-out entries, carved out of every line so imputation can be scored on unseen lines too
ent = obs.copy()
all_obs_idx = np.argwhere(obs)
sel = rng.choice(len(all_obs_idx), int(0.10 * len(all_obs_idx)), replace=False)
hold_rows, hold_cols = all_obs_idx[sel, 0], all_obs_idx[sel, 1]
ent[hold_rows, hold_cols] = False       # mask used as model input (never shown to the model)

# standardize on the training-visible entries only
vis = ent.copy(); vis[te_l] = False; vis[va_l] = False
mu_g = np.array([X[vis[:, j], j].mean() if vis[:, j].sum() > 5 else 0.0 for j in range(G)], np.float32)
sd_g = np.array([X[vis[:, j], j].std() if vis[:, j].sum() > 5 else 1.0 for j in range(G)], np.float32)
sd_g = np.maximum(sd_g, 1e-2)
Z = np.where(obs, (X - mu_g) / sd_g, 0.0).astype(np.float32)

Xt = torch.tensor(Z, device=dev)
Mt = torch.tensor(ent.astype(np.float32), device=dev)       # model input mask
Ot = torch.tensor(obs.astype(np.float32), device=dev)       # true observation mask
off = torch.tensor((ent.mean(1) - ent.mean()).astype(np.float32) * 3.0, device=dev)

if A.likelihood == "nb":
    C = np.where(obs, np.clip(2.0 ** X, 0, 1e6), 0.0).astype(np.float32)
    Ct = torch.tensor(C, device=dev)
    lib = Ct.sum(1).clamp_min(1.0)

tr = torch.tensor(tr_l, device=dev); va = torch.tensor(va_l, device=dev); te = torch.tensor(te_l, device=dev)

# ----------------------------------------------------------------- model
if A.likelihood == "nb":
    model = NBVAE(G, A.latent, A.hidden, A.layers, A.dropout).to(dev)
else:
    model = ProtVAE(G, A.latent, A.hidden, A.layers, A.dropout,
                    likelihood=A.likelihood, decoder=A.decoder, detection=A.detection,
                    use_mask_input=not A.no_mask_input).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=A.lr, weight_decay=A.wd)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, A.epochs)


def step(idx, train=True, beta=None):
    model.train(train)
    b = beta if beta is not None else A.beta
    if A.likelihood == "nb":
        o = model(Ct[idx], Mt[idx], lib[idx], beta=b)
    else:
        o = model(Xt[idx], Mt[idx], beta=b, lam_det=A.lam_det, sample_offset=off[idx])
    return o


@torch.no_grad()
def evaluate(line_idx, entry_mask=None):
    """entry_mask: boolean array over (n,G) of entries to score (held-out entries)."""
    model.eval()
    if A.likelihood == "nb":
        o = model(Ct[line_idx], Mt[line_idx], lib[line_idx], beta=A.beta)
        pred = torch.log2(o["loc"].clamp_min(1e-6))
    else:
        o = model(Xt[line_idx], Mt[line_idx], beta=A.beta, lam_det=A.lam_det,
                  sample_offset=off[line_idx])
        pred = o["loc"]
    res = {"loss": float(o["loss"]), "ll_obs": float(o["ll_obs"]), "kl": float(o["kl"]),
           "det": float(o["det"])}
    if entry_mask is not None:
        mm = torch.tensor(entry_mask[line_idx.cpu().numpy()], device=dev)
        if mm.sum() > 0:
            if A.likelihood == "nb":
                tgt = torch.log2(Ct[line_idx].clamp_min(1e-6))
            else:
                tgt = Xt[line_idx]
            p, t = pred[mm], tgt[mm]
            res["rmse"] = float(torch.sqrt(((p - t) ** 2).mean()))
            pc = torch.corrcoef(torch.stack([p, t]))[0, 1]
            res["pearson"] = float(pc)
            res["n_entries"] = int(mm.sum())
            if A.likelihood != "nb":
                # held-out log density under the fitted likelihood
                lp = model.log_px(tgt, pred)[mm]
                res["loglik_per_entry"] = float(lp.mean())
    return res


held_entry = np.zeros_like(obs); held_entry[hold_rows, hold_cols] = True
best, best_state, bad = np.inf, None, 0
hist = []
t0 = time.time()
for ep in range(A.epochs):
    warm = min(1.0, (ep + 1) / 200)      # KL warm-up
    idx = tr[torch.randperm(len(tr), device=dev)]
    tot = 0.0
    for i in range(0, len(idx), A.batch):
        b = idx[i:i + A.batch]
        o = step(b, True, beta=A.beta * warm)
        opt.zero_grad(); o["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step(); tot += float(o["loss"]) * len(b)
    sched.step()
    if (ep + 1) % 10 == 0:
        ev = evaluate(va)
        hist.append({"epoch": ep + 1, "train": tot / len(idx), **{f"val_{k}": v for k, v in ev.items()}})
        if ev["loss"] < best - 1e-4:
            best, bad = ev["loss"], 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 10
            if bad >= A.patience:
                print(f"early stop at epoch {ep+1}", flush=True); break
        if (ep + 1) % 200 == 0:
            print(f"ep {ep+1} train {tot/len(idx):.1f} val {ev['loss']:.1f}", flush=True)

if best_state is not None:
    model.load_state_dict(best_state)

out = {
    "config": vars(A), "device": dev, "n_genes": G,
    "n_train_lines": len(tr_l), "n_val_lines": len(va_l), "n_test_lines": len(te_l),
    "n_held_entries": int(held_entry.sum()), "minutes": (time.time() - t0) / 60,
    "val": evaluate(va, held_entry),
    "test": evaluate(te, held_entry),              # unseen lines AND unseen entries
    "train_entries": evaluate(tr, held_entry),     # seen lines, unseen entries
}

# latent for downstream use
with torch.no_grad():
    model.eval()
    if A.likelihood == "nb":
        h = model.enc(torch.cat([torch.log1p(Ct) * Mt, Mt], -1)); Zl = model.to_mu(h)
    else:
        Zl, _ = model.encode(Xt, Mt)
np.save(f"{A.outdir}/{A.name}_latent.npy", Zl.cpu().numpy())
np.save(f"{A.outdir}/{A.name}_splits.npy",
        np.array([1 if i in set(tr_l.tolist()) else 2 if i in set(va_l.tolist()) else 3
                  for i in range(n)]))
torch.save(model.state_dict(), f"{A.outdir}/{A.name}_model.pt")
with open(f"{A.outdir}/{A.name}_result.json", "w") as f:
    json.dump({"result": out, "history": hist[-50:]}, f, indent=2)
print(json.dumps(out, indent=2), flush=True)
