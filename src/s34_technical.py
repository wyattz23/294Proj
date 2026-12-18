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



# ---------------------------------------------------------------- s34 arms
import re as _re
PC = pd.read_csv(f"{rnadir}/scvi_models.csv")
Tm = np.load(f"{rnadir}/rna_tpm.npy").astype(np.float32)
tgs = pd.read_csv(f"{rnadir}/rna_genes.csv").gene_symbol.astype(str).to_numpy()
rid = {m: i for i, m in enumerate(PC.model_id.astype(str))}
ir = np.array([rid[m] for m in shared])
Tsh = Tm[ir]
finite = np.isfinite(Tsh).all(0) & (np.nanstd(Tsh, 0) > 1e-6)
Tpc = Tsh[:, finite].astype(np.float64)
print('finite genes', int(finite.sum()), flush=True)
tfi = {}
[tfi.setdefault(s, i) for i, s in enumerate(tgs)]
own_col = np.array([tfi.get(s, -1) for s in prot.symbol.astype(str)])

# line-level technical covariates: depth (proteins detected), mean and sd of intensity,
# and growth rate where known
depth = obss.sum(1).astype(np.float64)
mi = np.array([Xs[i][obss[i]].mean() for i in range(n)])
si = np.array([Xs[i][obss[i]].std() for i in range(n)])
cov = [depth, mi, si, depth ** 2 / depth.mean() ** 2]
MOD = pd.read_csv(f"{s1dir}/models.csv")
if "doubling_time" in MOD.columns:
    dt = MOD.set_index(MOD.model_id.astype(str)).loc[shared, "doubling_time"].to_numpy(float)
    dt = np.where(np.isfinite(dt), dt, np.nanmedian(dt[np.isfinite(dt)]))
    cov.append(dt)
TECH = StandardScaler().fit_transform(np.column_stack(cov)).astype(np.float32)
print("technical covariates:", TECH.shape, flush=True)

ARMS = {}
ARMS["technical"] = TECH
ARMS["technical_plus_rnapc"] = None        # filled per tissue (RNA PCs must be fitted on training lines)

pred = {k: np.full((n, G), np.nan, np.float32) for k in ("technical", "technical_plus_rnapc", "own_rna", "own_rna_plus_technical")}
allcols = torch.ones(G, dtype=torch.bool, device=dev)

for t in folds:
    te = tissue == t; tr = inf & ~te
    Mtr = Ot * torch.tensor(tr.astype(np.float32), device=dev).unsqueeze(1)
    te_idx = torch.tensor(np.where(te)[0], device=dev)
    # RNA PCs fitted on training lines only
    Z = Tpc - Tpc[tr].mean(0)
    U, s_, Vt = np.linalg.svd(Z[tr], full_matrices=False)
    V = Vt[:8].T
    RP = (Z @ V) / ((Z[tr] @ V).std(0) + 1e-6)
    feats = {"technical": TECH,
             "technical_plus_rnapc": np.column_stack([TECH, RP]).astype(np.float32)}
    for nm, F in feats.items():
        Zt = torch.tensor(StandardScaler().fit_transform(F).astype(np.float32), device=dev)
        W, nobs = batched_ridge(Zt, Mtr, allcols)
        P = Zt[te_idx] @ W[:, :-1].T + W[:, -1].unsqueeze(0)
        pr = P.cpu().numpy()
        bad = ((nobs < 40) | (W.abs().sum(1) == 0)).cpu().numpy()
        pr[:, bad] = np.nan
        pred[nm][np.ix_(np.where(te)[0], np.arange(G))] = pr
    # per-protein arms: own transcript, and own transcript + technical
    tri = np.where(tr)[0]; tei = np.where(te)[0]
    for jg in range(G):
        c = own_col[jg]
        if c < 0:
            continue
        if not np.isfinite(Tsh[:, c]).all():
            continue
        o = obss[tri, jg]
        if o.sum() < 40:
            continue
        y = Yn[tri[o], jg]; ym = y.mean()
        for nm, M in (("own_rna", Tsh[:, [c]].astype(np.float64)),
                      ("own_rna_plus_technical", np.column_stack([Tsh[:, c], TECH]).astype(np.float64))):
            A_ = M[tri[o]]; mu_, sd_ = A_.mean(0), A_.std(0) + 1e-3
            A_ = (A_ - mu_) / sd_
            w_ = np.linalg.solve(A_.T @ A_ + 10.0 * np.eye(A_.shape[1]), A_.T @ (y - ym))
            pred[nm][tei, jg] = ym + ((M[tei] - mu_) / sd_) @ w_
    print("tissue", t, "done", flush=True)

pred_leakfree = pred["technical"]          # names kept so the scoring tail below works
pred_leaky = pred["technical_plus_rnapc"]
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
        for nm, store in (("technical", pred["technical"]), ("technical_plus_rnapc", pred["technical_plus_rnapc"]), ("own_rna", pred["own_rna"]), ("own_rna_plus_technical", pred["own_rna_plus_technical"])):
            p_ = store[m, j]
            r[nm] = float(1 - ((y - p_) ** 2).sum() / ss) if np.isfinite(p_).all() else np.nan
        rows.append(r)
df = pd.DataFrame(rows)
df.to_csv(f"{outdir}/leakfree_r2.csv", index=False)
d = df.dropna(subset=["technical"])
per_t = d.groupby("tissue")[["technical", "technical_plus_rnapc", "own_rna", "own_rna_plus_technical"]].median()
rep = {"n": int(len(d))}
for c in ("technical", "technical_plus_rnapc", "own_rna", "own_rna_plus_technical"):
    v = df[c].dropna()
    rep[c] = {"median": float(v.median()), "frac_positive": float((v > 0).mean()),
              "n": int(len(v)), "tissue_vote": float(per_t[c].mean())}
json.dump(rep, open(f"{outdir}/s34_report.json", "w"), indent=1)
print(json.dumps(rep, indent=1))
