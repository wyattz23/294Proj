"""Two-dimensional views of the protein state, plus the numbers that back them.

The headline protein state is the 64-d free-latent Student-t model (out/s4v4).
A UMAP is a picture, not evidence, so this script also measures the thing the
picture appears to show: how often a line's nearest neighbours in the FULL latent
space share its lineage, against a label-shuffled baseline. The coordinates are
only ever used for display.

Per-line within-lineage R^2 is defined so that it averages, over the lines of a
lineage, to exactly that lineage's fold R^2 in s4:

    r2_i = 1 - ||resid_i||^2 / mean_{j in t}( ||Zp_j - mean_t||^2 )

i.e. the denominator is one number per lineage, not per line, so lines that sit
near their lineage centroid do not blow up.

Usage: python -I src/s36_embed.py <projdir> <s4dir> <outdir>
"""
import sys, os, json
import numpy as np
import pandas as pd

PROJ, S4DIR, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
rep = {}

Zp = np.load(f"{S4DIR}/Zp_aligned.npy")          # standardized protein latent
resid = np.load(f"{S4DIR}/residual.npy")         # out-of-fold LOLO ridge residual
meta = pd.read_csv(f"{S4DIR}/paired_models.csv")
tissue = meta["tissue"].fillna("unknown").to_numpy().astype(str)
n, d = Zp.shape
rep["n_lines"], rep["n_latent_dims"] = int(n), int(d)
print(f"Zp {Zp.shape}  resid {resid.shape}  {len(set(tissue))} lineages", flush=True)

# the lineages s4 scored on (>= 12 lines), so panel colours match the folds
vc = pd.Series(tissue).value_counts()
folds = [t for t in vc.index if vc[t] >= 12 and t != "unknown"]
rep["fold_lineages"] = {t: int(vc[t]) for t in folds}

# ---------------------------------------------------------------- per-line R^2
r2_line = np.full(n, np.nan)
for t in folds:
    m = tissue == t
    dev = ((Zp[m] - Zp[m].mean(0)) ** 2).sum(1)      # per-line sq. deviation
    denom = dev.mean()                                # ONE number for the lineage
    r2_line[m] = 1.0 - ((resid[m] ** 2).sum(1) / denom)

# the averaging identity, checked against s4's own per-fold numbers
s4 = json.load(open(f"{S4DIR}/s4_report.json"))
pf = {f["tissue"]: f["r2_within_tissue"] for f in s4["mapping"]["ridge"]["per_fold"]}
worst = 0.0
for t in folds:
    got, want = float(np.mean(r2_line[tissue == t])), pf[t]
    worst = max(worst, abs(got - want))
rep["max_abs_dev_from_s4_fold_r2"] = float(worst)
print(f"per-line R2 averages to the s4 fold R2 to within {worst:.2e}", flush=True)
assert worst < 1e-5, "per-line R2 does not reconstruct the fold R2"

ok = np.isfinite(r2_line)
rep["per_line_r2"] = {
    "n_scored": int(ok.sum()),
    "median": float(np.median(r2_line[ok])),
    "frac_negative": float((r2_line[ok] < 0).mean()),
    "q05": float(np.quantile(r2_line[ok], 0.05)),
    "q95": float(np.quantile(r2_line[ok], 0.95)),
}

# residual PC1 score per line (the leading direction RNA cannot reach)
from sklearn.decomposition import PCA
fin = np.isfinite(resid).all(1)
pca_r = PCA(n_components=4).fit(resid[fin])
rpc = np.full(n, np.nan)
rpc[fin] = pca_r.transform(resid[fin])[:, 0]
rep["residual_pc1_var_ratio"] = float(pca_r.explained_variance_ratio_[0])

# ---------------------------------------------------------------- neighbourhood purity (in 32-d, not in 2-d)
from sklearn.neighbors import NearestNeighbors
rng = np.random.default_rng(0)
inf = np.isin(tissue, folds)
Zf, tf = Zp[inf], tissue[inf]
nn = NearestNeighbors(n_neighbors=16).fit(Zf)
_, idx = nn.kneighbors(Zf)
idx = idx[:, 1:]                                    # drop self
purity = {}
for k in (5, 10, 15):
    same = (tf[idx[:, :k]] == tf[:, None]).mean()
    sh = np.mean([(rng.permutation(tf)[idx[:, :k]] == rng.permutation(tf)[:, None]).mean()
                  for _ in range(20)])
    purity[f"k{k}"] = {"observed": float(same), "shuffled": float(sh)}
    print(f"k={k:2d} lineage purity {same:.3f} vs shuffled {sh:.3f}", flush=True)
rep["lineage_purity_32d"] = purity

# same, but for the residual: does the RNA-unexplained part still know the lineage?
Rf = resid[inf]
okr = np.isfinite(Rf).all(1)
nnr = NearestNeighbors(n_neighbors=16).fit(Rf[okr])
_, idxr = nnr.kneighbors(Rf[okr])
idxr = idxr[:, 1:]
tr = tf[okr]
rep["lineage_purity_residual_32d"] = {}
for k in (5, 10, 15):
    same = (tr[idxr[:, :k]] == tr[:, None]).mean()
    sh = np.mean([(rng.permutation(tr)[idxr[:, :k]] == rng.permutation(tr)[:, None]).mean()
                  for _ in range(20)])
    rep["lineage_purity_residual_32d"][f"k{k}"] = {"observed": float(same),
                                                   "shuffled": float(sh)}
print("residual purity", rep["lineage_purity_residual_32d"], flush=True)

# ---------------------------------------------------------------- 2-d coordinates (display only)
pca2 = PCA(n_components=2).fit(Zp)
XY_pca = pca2.transform(Zp)
rep["pca_var_ratio_1_2"] = [float(x) for x in pca2.explained_variance_ratio_[:2]]

import umap
UM = dict(n_neighbors=15, min_dist=0.1, metric="euclidean", random_state=0)
rep["umap_params"] = {k: v for k, v in UM.items()}
XY_umap = umap.UMAP(n_components=2, **UM).fit_transform(Zp)
print("umap done", XY_umap.shape, flush=True)

# a second UMAP seed, to show the figure is not a seed artefact
XY_umap2 = umap.UMAP(n_components=2, **{**UM, "random_state": 1}).fit_transform(Zp)

# the SAME view of the residual: if the RNA map had removed lineage, this would be a blob
XY_res = np.full((n, 2), np.nan, dtype=np.float32)
XY_res[fin] = umap.UMAP(n_components=2, **UM).fit_transform(resid[fin])
print("residual umap done", int(fin.sum()), "lines", flush=True)

np.save(f"{OUT}/umap.npy", np.asarray(XY_umap, dtype=np.float32))
np.save(f"{OUT}/umap_seed1.npy", np.asarray(XY_umap2, dtype=np.float32))
np.save(f"{OUT}/umap_residual.npy", XY_res)
np.save(f"{OUT}/pca2.npy", XY_pca.astype(np.float32))
pd.DataFrame({"model_id": meta.model_id, "tissue": tissue,
              "r2_line": r2_line, "resid_pc1": rpc}).to_csv(f"{OUT}/lines.csv", index=False)
json.dump(rep, open(f"{OUT}/s36_report.json", "w"), indent=2)
print(json.dumps(rep, indent=2), flush=True)
