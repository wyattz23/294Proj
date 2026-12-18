"""s16_transfer.py -- which proteins survive the platform change, and why.

S15 reports a median over proteins. The median hides the fact that transfer is
very unevenly distributed: some proteins are predicted across platforms almost as
well as within one, and some collapse entirely. This asks what distinguishes
them, reusing the per-protein correlation vectors S15 saved and the per-protein
feature table built in S12.

Two response variables:
  transfer    the per-protein r on CCLE after re-centring
  retention   transfer minus the same protein's within-platform (new-line) r,
              i.e. what the platform change cost that protein specifically

Usage:
    python -I src/s16_transfer.py out/s15 out/s12 out/s13 out/s1 out/s16
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

S15, S12, S13, S1, OUT = sys.argv[1:6]
os.makedirs(OUT, exist_ok=True)

z = np.load(f"{S15}/prot_r_L1_new_line.npz", allow_pickle=True)
R, common, keys = z["r"], z["common"], [str(k) for k in z["keys"]]
sym = pd.read_csv(f"{S1}/proteins.csv").symbol.astype(str).values
assert R.shape[1] == len(sym), (R.shape, len(sym))
print(f"{R.shape[0]} model/level rows, {common.sum()} proteins scored everywhere")


def vec(model, level):
    return R[keys.index(f"{model}|{level}")]


D = pd.DataFrame({"protein": sym})
for m in ("free_t", "pca", "t_det"):
    D[f"{m}_line"] = vec(m, "L1_new_line")
    D[f"{m}_plat"] = vec(m, "L3_new_platform_recentred")
    D[f"{m}_raw"] = vec(m, "L3_new_platform_zeroshot")
D["transfer"] = D.free_t_plat
D["retention"] = D.free_t_plat - D.free_t_line
D = D[common].reset_index(drop=True)

# ---------------------------------------------------------------- features
F = pd.read_csv(f"{S12}/per_protein_features.csv")
A = pd.read_csv(f"{S13}/dosage_attenuation.csv")[["protein", "attenuation", "slope_rna"]]
M = D.merge(F, on="protein", how="left").merge(A, on="protein", how="left")
print(f"{len(M)} proteins, {M.cross_platform_r.notna().sum()} with a reliability estimate")

FEATS = [c for c in ["cross_platform_r", "r", "abundance", "detection", "prot_sd",
                     "rna_mean", "rna_sd", "string_degree", "length", "mass",
                     "foldindex", "tm_windows", "f_K", "loc_membrane",
                     "loc_nucleus", "loc_mitochondrion", "in_complex",
                     "attenuation"] if c in M.columns]


def rank_resid(y, X):
    """Residual of rank(y) after least squares on the ranks of the columns in X."""
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    out = np.full(len(y), np.nan)
    if ok.sum() < 50:
        return out
    ry = stats.rankdata(y[ok])
    rx = np.column_stack([stats.rankdata(X[ok, j]) for j in range(X.shape[1])])
    rx = np.column_stack([np.ones(ok.sum()), (rx - rx.mean(0)) / rx.std(0)])
    beta, *_ = np.linalg.lstsq(rx, ry, rcond=None)
    out[ok] = ry - rx @ beta
    return out


rows = []
ctrl = M[["abundance", "detection"]].to_numpy(float)
for f in FEATS:
    x = M[f].to_numpy(float)
    for resp in ("transfer", "retention"):
        y = M[resp].to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 50:
            continue
        rho, p = stats.spearmanr(x[ok], y[ok])
        # control abundance and detection, the two things that drive everything
        rx, ry = rank_resid(x, ctrl), rank_resid(y, ctrl)
        ok2 = np.isfinite(rx) & np.isfinite(ry)
        prho, pp = stats.spearmanr(rx[ok2], ry[ok2])
        rows.append(dict(feature=f, response=resp, n=int(ok.sum()),
                         rho=rho, p=p, partial_rho=prho, partial_p=pp))
U = pd.DataFrame(rows)
U.to_csv(f"{OUT}/transfer_univariate.csv", index=False)
print("\n=== transfer (CCLE r), ranked by |partial rho| ===")
print(U[U.response == "transfer"].reindex(
    U[U.response == "transfer"].partial_rho.abs().sort_values(ascending=False).index)
    [["feature", "n", "rho", "partial_rho"]].round(3).to_string(index=False))
print("\n=== retention (CCLE r minus within-platform r) ===")
print(U[U.response == "retention"].reindex(
    U[U.response == "retention"].partial_rho.abs().sort_values(ascending=False).index)
    [["feature", "n", "rho", "partial_rho"]].round(3).to_string(index=False))

# ---------------------------------------------------------------- families
fams = [c for c in M.columns if c.startswith("fam_")]
frows = []
for f in fams:
    m = M[f].fillna(0).astype(bool).to_numpy()
    if m.sum() < 8:
        continue
    for resp in ("transfer", "retention"):
        a, b = M[resp][m].dropna(), M[resp][~m].dropna()
        if len(a) < 8:
            continue
        frows.append(dict(family=f[4:], response=resp, n=int(len(a)),
                          median=float(a.median()), median_other=float(b.median()),
                          delta=float(a.median() - b.median()),
                          mwu_p=float(stats.mannwhitneyu(a, b).pvalue)))
FC = pd.DataFrame(frows)
FC.to_csv(f"{OUT}/transfer_by_family.csv", index=False)
print("\n=== by family ===")
print(FC.pivot_table(index="family", columns="response",
                     values=["n", "median", "delta"]).round(3).to_string())

# ---------------------------------------------------------------- the tails
keep = M[(M.cross_platform_r > 0.5) & (M.n > 400)].copy()
keep = keep.sort_values("transfer")
cols = ["protein", "transfer", "free_t_line", "retention", "cross_platform_r",
        "r", "abundance", "string_degree", "attenuation"]
keep.head(25)[cols].to_csv(f"{OUT}/worst_transfer.csv", index=False)
keep.tail(25)[cols].iloc[::-1].to_csv(f"{OUT}/best_transfer.csv", index=False)
print(f"\nwell-measured subset: {len(keep)} proteins")
print("worst transfer:", ", ".join(keep.head(10).protein))
print("best transfer:", ", ".join(keep.tail(10).protein[::-1]))

rep = {
    "n_proteins": int(len(M)),
    "transfer_median": float(M.transfer.median()),
    "transfer_q25": float(M.transfer.quantile(.25)),
    "transfer_q75": float(M.transfer.quantile(.75)),
    "retention_median": float(M.retention.median()),
    "frac_transfer_negative": float((M.transfer < 0).mean()),
    "frac_retention_better": float((M.retention > 0).mean()),
    "rho_transfer_reliability": float(
        stats.spearmanr(M.cross_platform_r, M.transfer, nan_policy="omit")[0]),
    "rho_transfer_mrna_r": float(
        stats.spearmanr(M.r, M.transfer, nan_policy="omit")[0]),
    "n_well_measured": int(len(keep)),
}
json.dump(rep, open(f"{OUT}/s16_report.json", "w"), indent=2)
print("\n" + json.dumps(rep, indent=2))
