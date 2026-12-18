"""Matched-power control for the cross-platform test.

s9 found the cross-platform protein state scores negative R2 in every lineage. That could
mean the within-ProCan signal is technical, or simply that 292 lines and ~10-30 lines per
held-out lineage are too few for a 64-dim state, so even a good predictor scores negative.

This runs BOTH arms on exactly the same lines, lineages and folds:
  within_procan   state fitted on ProCan,  target protein held out of the fit
  cross_platform  state fitted on CCLE,    target protein held out of the fit
  shuffled        the ProCan state with its lines permuted - a null with identical shape

If within_procan stays clearly positive where cross_platform is negative, the comparison is
informative. If both collapse, the test is underpowered and says nothing.

Usage: python -I src/s11_matched_power.py <ccledir> <procanfolddir> <cclefolddir> <s1dir> <rnadir> <outdir>
"""
import sys, os, json
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

ccledir, pfoldd, cfoldd, s1dir, rnadir, outdir = sys.argv[1:7]
NF = 5
os.makedirs(outdir, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"

X = np.load(f"{s1dir}/X.npy"); obs = np.load(f"{s1dir}/obs.npy")
prot = pd.read_csv(f"{s1dir}/proteins.csv"); pm = pd.read_csv(f"{s1dir}/models.csv")
cm = pd.read_csv(f"{ccledir}/ccle_models.csv")
rm = pd.read_csv(f"{rnadir}/scvi_models.csv")

pidx = {m: i for i, m in enumerate(pm.model_id.astype(str))}
tis = rm.set_index(rm.model_id.astype(str))["tissue"].fillna("unknown").astype(str).to_dict()
keep = [(i, pidx[m]) for i, m in enumerate(cm.model_id.astype(str)) if m in pidx]
ci = np.array([a for a, _ in keep]); pi_ = np.array([b for _, b in keep])
ids = cm.model_id.astype(str).to_numpy()[ci]
tissue = np.array([tis.get(m, "unknown") for m in ids])
P, Pobs = X[pi_], obs[pi_]
n, G = P.shape

mu_g = np.array([P[Pobs[:, j], j].mean() if Pobs[:, j].sum() > 5 else 0.0 for j in range(G)])
sd_g = np.array([max(P[Pobs[:, j], j].std(), 1e-2) if Pobs[:, j].sum() > 5 else 1.0 for j in range(G)])
Y = np.where(Pobs, (P - mu_g) / sd_g, 0.0).astype(np.float32)
Yt = torch.tensor(Y, device=dev); Ot = torch.tensor(Pobs.astype(np.float32), device=dev)

vc = pd.Series(tissue).value_counts()
folds = [t for t in vc.index if vc[t] >= 10 and t != "unknown"]
inf = np.isin(tissue, folds)
pf = np.arange(G) % NF
ALPHAS = [1.0, 10.0, 100.0, 1000.0]
print(f"{n} lines, {len(folds)} folds, {inf.sum()} lines in folds", flush=True)


def batched_ridge(Z, Mtr, cols_keep, min_obs=25):
    p = Z.shape[1] + 1
    Zc = torch.cat([Z, torch.ones(len(Z), 1, device=dev)], 1)
    A = torch.einsum("np,nq,ng->gpq", Zc, Zc, Mtr)
    b = torch.einsum("np,ng->gp", Zc, Mtr * Yt)
    yy = (Mtr * Yt * Yt).sum(0).double(); nobs = Mtr.sum(0)
    W = torch.zeros(A.shape[0], p, device=dev, dtype=torch.float64)
    idx = torch.where(cols_keep & (nobs >= min_obs))[0]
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
        best = torch.where(better, g, best); Wi = torch.where(better.unsqueeze(1), w, Wi)
    W[idx] = Wi
    return W.float(), nobs


rng = np.random.default_rng(0)
ARMS = {"within_procan": (pfoldd, "pf", pi_, False),
        "cross_platform": (cfoldd, "cf", ci, False),
        "shuffled_procan": (pfoldd, "pf", pi_, True)}
pred = {k: np.full((n, G), np.nan, np.float32) for k in ARMS}

for arm, (d_, pre, rows, shuf) in ARMS.items():
    for k in range(NF):
        lat = np.load(f"{d_}/{pre}{k}_latent.npy")[rows]
        if shuf:
            lat = lat[rng.permutation(len(lat))]
        Zk = torch.tensor(StandardScaler().fit_transform(lat).astype(np.float32), device=dev)
        cols_keep = torch.tensor(pf == k, device=dev)
        for t in folds:
            te = tissue == t; tr = inf & ~te
            Mtr = Ot * torch.tensor(tr.astype(np.float32), device=dev).unsqueeze(1)
            W, nobs = batched_ridge(Zk, Mtr, cols_keep)
            ti = torch.tensor(np.where(te)[0], device=dev)
            Pr = (Zk[ti] @ W[:, :-1].T + W[:, -1].unsqueeze(0)).cpu().numpy()
            bad = ((nobs < 25) | (W.abs().sum(1) == 0)).cpu().numpy()
            Pr[:, bad] = np.nan
            cols = (pf == k)
            pred[arm][np.ix_(np.where(te)[0], np.where(cols)[0])] = Pr[:, cols]
    print(arm, "done", flush=True)

rows_out = []
for t in folds:
    te = tissue == t
    for j in range(G):
        m = te & Pobs[:, j]
        if m.sum() < 8:
            continue
        y = Y[m, j]
        if y.std() < 1e-6:
            continue
        ss = ((y - y.mean()) ** 2).sum()
        r = {"protein": prot.symbol.iloc[j], "tissue": t, "n": int(m.sum())}
        good = True
        for arm in ARMS:
            p_ = pred[arm][m, j]
            if not np.isfinite(p_).all():
                good = False; break
            r[arm] = float(1 - ((y - p_) ** 2).sum() / ss)
        if good:
            rows_out.append(r)
df = pd.DataFrame(rows_out)
df.to_csv(f"{outdir}/matched_power.csv", index=False)

ceil = pd.read_csv(f"{os.path.dirname(outdir.rstrip('/'))}/s9/cross_platform_ceiling.csv")
CPLX = r"^(RPS|RPL|MRPS|MRPL)\d|^PSM[ABCDEG]|^CCT\d|^PFDN|^EIF3"
df = df.merge(ceil[["protein", "cross_platform_r"]], on="protein", how="left")
df["complex"] = df.protein.str.match(CPLX, na=False)

per_t = df.groupby("tissue")[list(ARMS)].median()
rep = {"n_lines": int(n), "n_rows": int(len(df)), "n_folds": len(folds),
       "median": {k: float(df[k].median()) for k in ARMS},
       "frac_positive": {k: float((df[k] > 0).mean()) for k in ARMS},
       "tissue_vote": {k: float(per_t[k].mean()) for k in ARMS}}
sub = df[df.cross_platform_r > 0.4]
rep["reproducible_only"] = {k: float(sub[k].median()) for k in ARMS}
rep["reproducible_only_n"] = int(len(sub))
cxs = df[df["complex"]]
rep["complex_only"] = {k: float(cxs[k].median()) for k in ARMS}
rep["complex_only_n"] = int(len(cxs))
json.dump(rep, open(f"{outdir}/s11_report.json", "w"), indent=2)
print(json.dumps(rep, indent=2), flush=True)
