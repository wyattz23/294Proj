"""Map the scVI RNA embedding onto the ProtVAE protein embedding and analyse the residual.

The residual is the part of protein-latent variation that RNA cannot reach - a latent-space
read on post-transcriptional variation. Everything is scored on held-out LINEAGES, so a
mapping that merely recognises tissue cannot score well.

Usage: python -I src/s4_map.py <protlatent.npy> <s1dir> <scvidir> <outdir>
"""
import sys, os, json
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import RidgeCV, LogisticRegression
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

prot_lat_p, s1dir, scvidir, outdir = sys.argv[1:5]
os.makedirs(outdir, exist_ok=True)
rep = {}

Zp_all = np.load(prot_lat_p)
pm = pd.read_csv(f"{s1dir}/models.csv")
Zr_all = np.load(f"{scvidir}/scvi_latent.npy")
rm = pd.read_csv(f"{scvidir}/scvi_models.csv")

# ---------------------------------------------------------------- align lines
pi = {m: i for i, m in enumerate(pm.model_id.astype(str))}
ri = {m: i for i, m in enumerate(rm.model_id.astype(str))}
shared = [m for m in pm.model_id.astype(str) if m in ri]
Zp = Zp_all[[pi[m] for m in shared]]
Zr = Zr_all[[ri[m] for m in shared]]
meta = rm.set_index(rm.model_id.astype(str)).loc[shared].reset_index(drop=True)
tissue = meta["tissue"].fillna("unknown").to_numpy().astype(str)
print(f"{len(shared)} paired lines; Zr {Zr.shape} Zp {Zp.shape}", flush=True)
rep["n_paired"] = len(shared)

# standardize both latents
Zr = StandardScaler().fit_transform(Zr)
Zp = StandardScaler().fit_transform(Zp)

# tissues with enough lines become the held-out folds
vc = pd.Series(tissue).value_counts()
folds = [t for t in vc.index if vc[t] >= 12 and t != "unknown"]
rep["folds"] = {t: int(vc[t]) for t in folds}
print("folds:", rep["folds"], flush=True)


def fit_predict(Xtr, Ytr, Xte, kind="ridge"):
    if kind == "ridge":
        m = RidgeCV(alphas=np.logspace(-2, 4, 25))
        m.fit(Xtr, Ytr)
        return m.predict(Xte), m
    m = MLPRegressor(hidden_layer_sizes=(256, 256), max_iter=2000, early_stopping=True,
                     random_state=0, alpha=1e-3)
    m.fit(Xtr, Ytr)
    return m.predict(Xte), m


def r2_per_dim(Y, P):
    ss_res = ((Y - P) ** 2).sum(0)
    ss_tot = ((Y - Y.mean(0)) ** 2).sum(0)
    return 1 - ss_res / np.maximum(ss_tot, 1e-12)


# ---------------------------------------------------------------- leave-one-lineage-out
res = {}
resid = np.full_like(Zp, np.nan)
pred_all = np.full_like(Zp, np.nan)
for kind in ("ridge", "mlp"):
    per_fold = []
    for t in folds:
        te = tissue == t
        tr = ~te & np.isin(tissue, folds)
        P, _ = fit_predict(Zr[tr], Zp[tr], Zr[te], kind)
        # score against the held-out tissue's own mean, so tissue identity alone earns nothing
        ss_res = ((Zp[te] - P) ** 2).sum()
        ss_tot = ((Zp[te] - Zp[te].mean(0)) ** 2).sum()
        per_fold.append({"tissue": t, "n": int(te.sum()),
                         "r2_within_tissue": float(1 - ss_res / ss_tot),
                         "r2_global_ref": float(1 - ss_res / ((Zp[te] - Zp[tr].mean(0)) ** 2).sum())})
        if kind == "ridge":
            resid[te] = Zp[te] - P
            pred_all[te] = P
    res[kind] = {
        "per_fold": per_fold,
        "median_r2_within_tissue": float(np.median([f["r2_within_tissue"] for f in per_fold])),
        "mean_r2_within_tissue": float(np.mean([f["r2_within_tissue"] for f in per_fold])),
        "median_r2_global_ref": float(np.median([f["r2_global_ref"] for f in per_fold])),
    }
    print(kind, "median within-tissue R2 %.3f  global-ref R2 %.3f"
          % (res[kind]["median_r2_within_tissue"], res[kind]["median_r2_global_ref"]), flush=True)
rep["mapping"] = res

# random (non-lineage) split, for contrast: how much of the apparent mapping is tissue?
rng = np.random.default_rng(0)
inf = np.isin(tissue, folds)
idx = np.where(inf)[0]
perm = rng.permutation(idx)
cut = int(0.75 * len(perm))
P, _ = fit_predict(Zr[perm[:cut]], Zp[perm[:cut]], Zr[perm[cut:]], "ridge")
rep["mapping"]["random_split_r2"] = float(
    1 - ((Zp[perm[cut:]] - P) ** 2).sum() / ((Zp[perm[cut:]] - Zp[perm[:cut]].mean(0)) ** 2).sum())
print("random-split R2 %.3f" % rep["mapping"]["random_split_r2"], flush=True)

# ---------------------------------------------------------------- the residual
ok = np.isfinite(resid).all(1)
R = resid[ok]
rep["residual"] = {
    "n_lines": int(ok.sum()),
    "frac_variance_unexplained": float((R ** 2).sum() / ((Zp[ok] - Zp[ok].mean(0)) ** 2).sum()),
}
# is the residual structured, or isotropic noise?
pc = PCA().fit(R)
ev = pc.explained_variance_ratio_
rep["residual"]["pc_var_ratio_1_10"] = [float(x) for x in ev[:10]]
rep["residual"]["participation_ratio"] = float((ev.sum() ** 2) / (ev ** 2).sum())
# a matched isotropic null
null = rng.normal(size=R.shape)
ev0 = PCA().fit(null).explained_variance_ratio_
rep["residual"]["pc1_ratio_vs_isotropic_null"] = [float(ev[0]), float(ev0[0])]

# does the residual still carry tissue identity? (it should carry little, if the map worked)
def probe(Y, lab, n_splits=5):
    from sklearn.model_selection import cross_val_score
    m = LogisticRegression(max_iter=4000)
    try:
        return float(np.mean(cross_val_score(m, Y, lab, cv=n_splits, scoring="accuracy")))
    except Exception as e:
        return None

lab = tissue[ok]
keep = pd.Series(lab).map(pd.Series(lab).value_counts()) >= 10
rep["residual"]["tissue_probe_acc_residual"] = probe(R[keep.to_numpy()], lab[keep.to_numpy()])
rep["residual"]["tissue_probe_acc_protlatent"] = probe(Zp[ok][keep.to_numpy()], lab[keep.to_numpy()])
rep["residual"]["tissue_probe_acc_rnalatent"] = probe(Zr[ok][keep.to_numpy()], lab[keep.to_numpy()])
rep["residual"]["tissue_base_rate"] = float(pd.Series(lab[keep.to_numpy()]).value_counts(normalize=True).max())
print("tissue probe: prot %.3f rna %.3f residual %.3f (base %.3f)" % (
    rep["residual"]["tissue_probe_acc_protlatent"], rep["residual"]["tissue_probe_acc_rnalatent"],
    rep["residual"]["tissue_probe_acc_residual"], rep["residual"]["tissue_base_rate"]), flush=True)

np.save(f"{outdir}/residual.npy", resid)
np.save(f"{outdir}/pred_prot_from_rna.npy", pred_all)
np.save(f"{outdir}/Zp_aligned.npy", Zp)
np.save(f"{outdir}/Zr_aligned.npy", Zr)
pd.DataFrame({"model_id": shared, "tissue": tissue}).to_csv(f"{outdir}/paired_models.csv", index=False)
json.dump(rep, open(f"{outdir}/s4_report.json", "w"), indent=2)
print(json.dumps(rep, indent=2)[:3000], flush=True)
