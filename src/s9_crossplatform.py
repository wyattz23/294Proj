"""The cross-platform control, and a per-protein reproducibility ceiling.

Two questions the within-ProCan analysis cannot answer:

A. How much of a protein's across-line variation is reproducible at all? ProCan (DIA) and
   CCLE (TMT) measured 292 of the same lines in different labs on different instruments,
   so their agreement per protein is a ceiling on explainable variance. The gap reported in
   s6 should be read against this, not against total variance.

B. Does a protein state still predict a protein when the state comes from a DIFFERENT
   platform? Within ProCan, every protein in a line shares one MS run, so shared technical
   variation inflates the protein-state arm even after the target protein is held out.
   Here the state is fitted on CCLE and used to predict ProCan, so no run is shared. The
   target protein is also held out of the CCLE fit, so this measures cross-protein,
   cross-platform information only.

Usage: python -I src/s9_crossplatform.py <ccledir> <cclefolddir> <s1dir> <rnadir> <outdir>
"""
import sys, os, json
import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.preprocessing import StandardScaler

ccledir, foldd, s1dir, rnadir, outdir = sys.argv[1:6]
NF = 5
os.makedirs(outdir, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"

X = np.load(f"{s1dir}/X.npy"); obs = np.load(f"{s1dir}/obs.npy")
prot = pd.read_csv(f"{s1dir}/proteins.csv"); pm = pd.read_csv(f"{s1dir}/models.csv")
C = np.load(f"{ccledir}/ccle_X.npy"); cm = pd.read_csv(f"{ccledir}/ccle_models.csv")
rm = pd.read_csv(f"{rnadir}/scvi_models.csv")

pidx = {m: i for i, m in enumerate(pm.model_id.astype(str))}
tis = rm.set_index(rm.model_id.astype(str))["tissue"].fillna("unknown").astype(str).to_dict()
keep = [(i, pidx[m]) for i, m in enumerate(cm.model_id.astype(str)) if m in pidx]
ci = np.array([a for a, _ in keep]); pi_ = np.array([b for _, b in keep])
ids = cm.model_id.astype(str).to_numpy()[ci]
tissue = np.array([tis.get(m, "unknown") for m in ids])
P = X[pi_]; Pobs = obs[pi_]; Cm = C[ci]; Cobs = np.isfinite(Cm)
n, G = P.shape
print(f"{n} lines shared between ProCan and CCLE", flush=True)

# ---------------------------------------------------------------- A. ceiling
rows = []
for j in range(G):
    m = Pobs[:, j] & Cobs[:, j]
    if m.sum() >= 30:
        a, b = P[m, j], Cm[m, j]
        if a.std() > 1e-6 and b.std() > 1e-6:
            r = float(np.corrcoef(a, b)[0, 1])
            rows.append({"protein": prot.symbol.iloc[j], "idx": j, "n": int(m.sum()),
                         "cross_platform_r": r, "ceiling_r2": max(r, 0) ** 2,
                         "detection": float(Pobs[:, j].mean())})
ceil = pd.DataFrame(rows)
ceil.to_csv(f"{outdir}/cross_platform_ceiling.csv", index=False)
rep = {"n_lines_shared": int(n), "n_proteins_scored": int(len(ceil)),
       "cross_platform_r_median": float(ceil.cross_platform_r.median()),
       "cross_platform_r_q": {str(q): float(ceil.cross_platform_r.quantile(q))
                              for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
       "frac_r_below_0.3": float((ceil.cross_platform_r < 0.3).mean()),
       "ceiling_r2_median": float(ceil.ceiling_r2.median())}
print("cross-platform r median %.3f" % rep["cross_platform_r_median"], flush=True)

# ---------------------------------------------------------------- B. cross-platform state
mu_g = np.array([P[Pobs[:, j], j].mean() if Pobs[:, j].sum() > 5 else 0.0 for j in range(G)])
sd_g = np.array([max(P[Pobs[:, j], j].std(), 1e-2) if Pobs[:, j].sum() > 5 else 1.0 for j in range(G)])
Y = np.where(Pobs, (P - mu_g) / sd_g, 0.0).astype(np.float32)
Yt = torch.tensor(Y, device=dev); Ot = torch.tensor(Pobs.astype(np.float32), device=dev)

vc = pd.Series(tissue).value_counts()
folds = [t for t in vc.index if vc[t] >= 10 and t != "unknown"]
inf = np.isin(tissue, folds)
print(f"{len(folds)} lineage folds covering {inf.sum()} lines: "
      + ", ".join(f"{t}({vc[t]})" for t in folds), flush=True)
pf = np.arange(G) % NF
ALPHAS = [1.0, 10.0, 100.0, 1000.0]


def batched_ridge(Z, Mtr, cols_keep):
    d = Z.shape[1]; p = d + 1
    Zc = torch.cat([Z, torch.ones(len(Z), 1, device=dev)], 1)
    A = torch.einsum("np,nq,ng->gpq", Zc, Zc, Mtr)
    b = torch.einsum("np,ng->gp", Zc, Mtr * Yt)
    yy = (Mtr * Yt * Yt).sum(0).double()
    nobs = Mtr.sum(0)
    W = torch.zeros(A.shape[0], p, device=dev, dtype=torch.float64)
    idx = torch.where(cols_keep & (nobs >= 25))[0]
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


pred = np.full((n, G), np.nan, np.float32)
for k in range(NF):
    lat = np.load(f"{foldd}/cf{k}_latent.npy")[ci]
    Zk = torch.tensor(StandardScaler().fit_transform(lat).astype(np.float32), device=dev)
    cols_keep = torch.tensor(pf == k, device=dev)
    for t in folds:
        te = tissue == t; tr = inf & ~te
        Mtr = Ot * torch.tensor(tr.astype(np.float32), device=dev).unsqueeze(1)
        W, nobs = batched_ridge(Zk, Mtr, cols_keep)
        te_idx = torch.tensor(np.where(te)[0], device=dev)
        Pr = (Zk[te_idx] @ W[:, :-1].T + W[:, -1].unsqueeze(0)).cpu().numpy()
        bad = ((nobs < 25) | (W.abs().sum(1) == 0)).cpu().numpy()
        Pr[:, bad] = np.nan
        cols = (pf == k)
        pred[np.ix_(np.where(te)[0], np.where(cols)[0])] = Pr[:, cols]
    print("protein fold", k, "done", flush=True)

rows = []
for t in folds:
    te = tissue == t
    for j in range(G):
        m = te & Pobs[:, j]
        if m.sum() < 8:
            continue
        y = Y[m, j]
        if y.std() < 1e-6:
            continue
        p_ = pred[m, j]
        if not np.isfinite(p_).all():
            continue
        ss = ((y - y.mean()) ** 2).sum()
        rows.append({"protein": prot.symbol.iloc[j], "tissue": t, "n": int(m.sum()),
                     "r2_crossplatform_state": float(1 - ((y - p_) ** 2).sum() / ss)})
cp = pd.DataFrame(rows)
cp.to_csv(f"{outdir}/crossplatform_r2.csv", index=False)
per_t = cp.groupby("tissue").r2_crossplatform_state.median()
rep.update({"crossplatform_n": int(len(cp)),
            "crossplatform_median_r2": float(cp.r2_crossplatform_state.median()),
            "crossplatform_frac_positive": float((cp.r2_crossplatform_state > 0).mean()),
            "crossplatform_tissue_vote": float(per_t.mean()),
            "crossplatform_per_tissue": per_t.round(4).to_dict()})

# compare with the within-ProCan leak-free arm on the same proteins
lf_p = f"{os.path.dirname(outdir.rstrip('/'))}/s7/leakfree_r2.csv"
if os.path.exists(lf_p):
    lf = pd.read_csv(lf_p)
    mrg = cp.merge(lf[["protein", "tissue", "prot_latent_leakfree"]], on=["protein", "tissue"])
    rep["matched_n"] = int(len(mrg))
    rep["within_procan_median_on_matched"] = float(mrg.prot_latent_leakfree.median())
    rep["crossplatform_median_on_matched"] = float(mrg.r2_crossplatform_state.median())
    rep["paired_drop_median"] = float((mrg.prot_latent_leakfree - mrg.r2_crossplatform_state).median())

json.dump(rep, open(f"{outdir}/s9_report.json", "w"), indent=2)
print(json.dumps(rep, indent=2), flush=True)
