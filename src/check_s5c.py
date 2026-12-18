"""Spot-check the batched GPU ridge against a direct per-protein implementation.

Recomputes one fold, one arm, for a sample of proteins with plain numpy and compares
the predictions to what s5c_fast produced. Usage:
  python -I src/check_s5c.py <protlatent.npy> <s1dir> <rnadir> <s5cdir>
"""
import sys
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

lat_p, s1dir, rnadir, s5cdir = sys.argv[1:5]
X = np.load(f"{s1dir}/X.npy"); obs = np.load(f"{s1dir}/obs.npy")
prot = pd.read_csv(f"{s1dir}/proteins.csv"); pm = pd.read_csv(f"{s1dir}/models.csv")
Zp_all = np.load(lat_p); Zr_all = np.load(f"{rnadir}/scvi_latent.npy")
rm = pd.read_csv(f"{rnadir}/scvi_models.csv")

pi = {m: i for i, m in enumerate(pm.model_id.astype(str))}
ri = {m: i for i, m in enumerate(rm.model_id.astype(str))}
shared = [m for m in pm.model_id.astype(str) if m in ri]
ip = np.array([pi[m] for m in shared]); ir = np.array([ri[m] for m in shared])
Zp = StandardScaler().fit_transform(Zp_all[ip]).astype(np.float32)
Xs, obss = X[ip], obs[ip]
tissue = rm.set_index(rm.model_id.astype(str)).loc[shared, "tissue"].fillna("unknown").to_numpy().astype(str)
n, G = Xs.shape
mu_g = np.array([Xs[obss[:, j], j].mean() if obss[:, j].sum() > 5 else 0.0 for j in range(G)])
sd_g = np.array([max(Xs[obss[:, j], j].std(), 1e-2) if obss[:, j].sum() > 5 else 1.0 for j in range(G)])
Yn = np.where(obss, (Xs - mu_g) / sd_g, 0.0).astype(np.float32)

vc = pd.Series(tissue).value_counts()
folds = [t for t in vc.index if vc[t] >= 15 and t != "unknown"]
inf = np.isin(tissue, folds)
t = "Lung"
te = tissue == t; tr = inf & ~te
ALPHAS = [1.0, 10.0, 100.0, 1000.0]


def direct(Z, j):
    m = tr & obss[:, j]
    if m.sum() < 40:
        return None
    Xc = np.hstack([Z[m], np.ones((m.sum(), 1))]).astype(np.float64)
    y = Yn[m, j].astype(np.float64)
    A = Xc.T @ Xc; b = Xc.T @ y
    best, bw = np.inf, None
    for a in ALPHAS:
        R = np.eye(A.shape[0]) * a; R[-1, -1] = 0
        w = np.linalg.solve(A + R, b)
        tr_ = np.trace(np.linalg.solve(A + R, A))
        r = y - Xc @ w
        g = (r @ r) / max((len(y) - tr_) ** 2, 1e-9)
        if g < best:
            best, bw = g, w
    Xq = np.hstack([Z[te], np.ones((te.sum(), 1))])
    return Xq @ bw


ref = pd.read_csv(f"{s5cdir}/per_protein_tissue_r2.csv")
ref = ref[ref.tissue == t].set_index("protein")
rng = np.random.default_rng(0)
cand = [j for j in range(G) if (tr & obss[:, j]).sum() >= 60 and (te & obss[:, j]).sum() >= 15]
sample = rng.choice(cand, 40, replace=False)

diffs = []
for j in sample:
    p = direct(Zp, j)
    if p is None:
        continue
    m = te & obss[:, j]
    y = Yn[m, j]
    sel = m[te]
    r2 = 1 - ((y - p[sel]) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    sym = prot.symbol.iloc[j]
    if sym in ref.index:
        v = ref.loc[sym, "prot_latent"]
        v = float(v.iloc[0]) if hasattr(v, "iloc") else float(v)
        diffs.append(abs(r2 - v))
diffs = np.array(diffs)
print(f"checked {len(diffs)} proteins in fold {t}, arm prot_latent")
print(f"max |R2 difference| = {diffs.max():.2e}   median = {np.median(diffs):.2e}")
print("PASS" if diffs.max() < 1e-3 else "MISMATCH - investigate")
