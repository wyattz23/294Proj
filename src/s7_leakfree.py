"""Leak-free version of the protein-state arm.

In s5c the protein embedding was fitted on all proteins, so predicting protein j from it
lets j's own measurements reach the prediction. Here the proteins are split into 5 blocks
and a separate ProtVAE is fitted per block, using only the proteins OUTSIDE it. Protein j
is then scored with the embedding of the model that never saw j. What survives is
cross-protein information, which is the quantity of interest.

Shared sample-level technical variation is NOT removed by this - that needs a second
platform - so the result is still an upper bound on biological cross-protein signal.

Usage: python -I src/s7_leakfree.py <folddir> <s1dir> <rnadir> <outdir> [n_folds]
"""
import sys, os, json
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

folddir, s1dir, rnadir, outdir = sys.argv[1:5]
NF = int(sys.argv[5]) if len(sys.argv) > 5 else 5
os.makedirs(outdir, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"

X = np.load(f"{s1dir}/X.npy"); obs = np.load(f"{s1dir}/obs.npy")
prot = pd.read_csv(f"{s1dir}/proteins.csv"); pm = pd.read_csv(f"{s1dir}/models.csv")
rm = pd.read_csv(f"{rnadir}/scvi_models.csv")
pi = {m: i for i, m in enumerate(pm.model_id.astype(str))}
ri = {m: i for i, m in enumerate(rm.model_id.astype(str))}
shared = [m for m in pm.model_id.astype(str) if m in ri]
ip = np.array([pi[m] for m in shared])
Xs, obss = X[ip], obs[ip]
tissue = rm.set_index(rm.model_id.astype(str)).loc[shared, "tissue"].fillna("unknown").to_numpy().astype(str)
n, G = Xs.shape
mu_g = np.array([Xs[obss[:, j], j].mean() if obss[:, j].sum() > 5 else 0.0 for j in range(G)])
sd_g = np.array([max(Xs[obss[:, j], j].std(), 1e-2) if obss[:, j].sum() > 5 else 1.0 for j in range(G)])
Yn = np.where(obss, (Xs - mu_g) / sd_g, 0.0).astype(np.float32)

vc = pd.Series(tissue).value_counts()
folds = [t for t in vc.index if vc[t] >= 15 and t != "unknown"]
inf = np.isin(tissue, folds)
pf = np.load(os.environ["S7_FOLD_FILE"]) if os.environ.get("S7_FOLD_FILE") else np.arange(G) % NF
PRE = os.environ.get("S7_PREFIX", "pf")
ALPHAS = [1.0, 10.0, 100.0, 1000.0]

Yt = torch.tensor(Yn, device=dev)
Ot = torch.tensor(obss.astype(np.float32), device=dev)


def batched_ridge(Z, Mtr, cols_keep):
    """Ridge from shared features Z (n,d) to every protein, alpha by GCV per protein."""
    d = Z.shape[1]; p = d + 1
    Zc = torch.cat([Z, torch.ones(len(Z), 1, device=dev)], 1)       # (n,p)
    Mk = Mtr * cols_keep.float()[None, :]; j = torch.where(cols_keep)[0]
    A = torch.zeros(Mtr.shape[1], p, p, device=dev); b = torch.zeros(Mtr.shape[1], p, device=dev)
    A[j] = torch.einsum("np,nq,ng->gpq", Zc, Zc, Mk[:, j]); b[j] = torch.einsum("np,ng->gp", Zc, (Mk * Yt)[:, j])
    yy = (Mtr * Yt * Yt).sum(0).double()
    nobs = Mtr.sum(0)
    W = torch.zeros(A.shape[0], p, device=dev, dtype=torch.float64)
    idx = torch.where(cols_keep & (nobs >= 40))[0]
    if len(idx) == 0:
        return W.float(), nobs
    A64, b64 = A[idx].double(), b[idx].double()
    eye = torch.eye(p, device=dev, dtype=torch.float64)
    best = torch.full((len(idx),), float("inf"), device=dev, dtype=torch.float64)
    Wi = torch.zeros(len(idx), p, device=dev, dtype=torch.float64)
    for a in ALPHAS:
        R = eye * a; R[-1, -1] = 0.0
        Ar = A64 + R + eye * 1e-6
        w = torch.linalg.solve(Ar, b64.unsqueeze(-1)).squeeze(-1)
        tr = torch.diagonal(torch.linalg.solve(Ar, A64), dim1=1, dim2=2).sum(1)
        rss = yy[idx] - 2 * (w * b64).sum(1) + torch.einsum("gp,gpq,gq->g", w, A64, w)
        g = rss.clamp_min(0) / (nobs.double()[idx] - tr).clamp_min(1e-3) ** 2
        better = g < best
        best = torch.where(better, g, best)
        Wi = torch.where(better.unsqueeze(1), w, Wi)
    W[idx] = Wi
    return W.float(), nobs


pred_leakfree = np.full((n, G), np.nan, np.float32)
pred_leaky = np.full((n, G), np.nan, np.float32)
Zp_full = StandardScaler().fit_transform(
    np.load(f"{folddir}/../s4v4/free_tdet_lat64_latent.npy")[ip]).astype(np.float32)
Zfull_t = torch.tensor(Zp_full, device=dev)

for k in range(NF):
    lat = np.load(f"{folddir}/{PRE}{k}_latent.npy")[ip]
    Zk = torch.tensor(StandardScaler().fit_transform(lat).astype(np.float32), device=dev)
    keep = torch.tensor(pf == k, device=dev)        # only score the proteins held out of this fit
    for t in folds:
        te = tissue == t; tr = inf & ~te
        Mtr = Ot * torch.tensor(tr.astype(np.float32), device=dev).unsqueeze(1)
        te_idx = torch.tensor(np.where(te)[0], device=dev)
        for Zm, store in ((Zk, pred_leakfree), (Zfull_t, pred_leaky)):
            W, nobs = batched_ridge(Zm, Mtr, keep)
            P = Zm[te_idx] @ W[:, :-1].T + W[:, -1].unsqueeze(0)
            pr = P.cpu().numpy()
            bad = ((nobs < 40) | (W.abs().sum(1) == 0)).cpu().numpy()
            pr[:, bad] = np.nan
            cols = (pf == k)
            store[np.ix_(np.where(te)[0], np.where(cols)[0])] = pr[:, cols]
    print("protein fold", k, "done", flush=True)

rows = []
for t in folds:
    te = tissue == t
    for j in range(G):
        m = te & obss[:, j]
        if m.sum() < 10:
            continue
        y = Yn[m, j]
        if y.std() < 1e-6:
            continue
        ss = ((y - y.mean()) ** 2).sum()
        r = {"protein": prot.symbol.iloc[j], "tissue": t, "n": int(m.sum()),
             "detection": float(obss[:, j].mean())}
        for nm, store in (("prot_latent_leakfree", pred_leakfree), ("prot_latent_leaky", pred_leaky)):
            p_ = store[m, j]
            r[nm] = float(1 - ((y - p_) ** 2).sum() / ss) if np.isfinite(p_).all() else np.nan
        rows.append(r)
df = pd.DataFrame(rows)
df.to_csv(f"{outdir}/leakfree_r2.csv", index=False)
d = df.dropna(subset=["prot_latent_leakfree", "prot_latent_leaky"])
per_t = d.groupby("tissue")[["prot_latent_leakfree", "prot_latent_leaky"]].median()
rep = {"n": int(len(d)),
       "median_leakfree": float(d.prot_latent_leakfree.median()),
       "median_leaky": float(d.prot_latent_leaky.median()),
       "frac_positive_leakfree": float((d.prot_latent_leakfree > 0).mean()),
       "tissue_vote_leakfree": float(per_t.prot_latent_leakfree.mean()),
       "tissue_vote_leaky": float(per_t.prot_latent_leaky.mean()),
       "paired_drop_median": float((d.prot_latent_leaky - d.prot_latent_leakfree).median())}
json.dump(rep, open(f"{outdir}/s7_report.json", "w"), indent=2)
print(json.dumps(rep, indent=2), flush=True)
