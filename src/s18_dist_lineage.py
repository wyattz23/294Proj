"""s18_dist_lineage.py -- is the likelihood choice an artefact of pooling?

Section 3 measures the mean-variance relation, the tail weight and the
missingness mechanism over all 948 lines at once. Pooling across lineages can
manufacture all three: mixing populations with different means inflates variance
superlinearly, mixes of normals have positive excess kurtosis, and lineages with
different mass-spectrometry depth create an apparent abundance-dependent dropout.

So we repeat every diagnostic within each lineage separately. If the exponent is
still 2, the CV still flat and the tails still heavy inside a single lineage,
none of the three can be a pooling artefact.

Usage:
    python -I src/s18_dist_lineage.py out/s1 out/s4b out/s18
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

S1, S4, OUT = sys.argv[1:4]
os.makedirs(OUT, exist_ok=True)

X = np.load(f"{S1}/X.npy").astype(np.float64)
obs = np.load(f"{S1}/obs.npy")
pm = pd.read_csv(f"{S1}/models.csv")
tiss = (pd.read_csv(f"{S4}/paired_models.csv")
        .drop_duplicates("model_id").set_index("model_id").tissue)
lin = pm.model_id.map(tiss).fillna("unknown").values
print(f"{X.shape[0]} lines, {X.shape[1]} proteins")


def diagnostics(rows, label):
    """Every Section 3 measurement, on the subset of lines given by `rows`."""
    Xs, Os = X[rows], obs[rows]
    n = len(rows)
    cnt = Os.sum(0)
    keep = cnt >= max(8, int(0.25 * n))          # enough lines to estimate a variance

    # mean-variance on the LINEAR scale, as in Section 3
    mu = np.full(len(cnt), np.nan)
    va = np.full(len(cnt), np.nan)
    L = np.where(Os, 2.0 ** Xs, np.nan)
    with np.errstate(invalid="ignore"):
        mu[keep] = np.nanmean(L[:, keep], 0)
        va[keep] = np.nanvar(L[:, keep], 0, ddof=1)
    ok = keep & np.isfinite(mu) & np.isfinite(va) & (mu > 0) & (va > 0)
    slope = np.polyfit(np.log(mu[ok]), np.log(va[ok]), 1)[0]
    cv = np.sqrt(va[ok]) / mu[ok]

    # tails and mean-SD coupling on the LOG scale
    kurt, sd_log, mean_log = [], [], []
    for j in np.flatnonzero(keep):
        v = Xs[Os[:, j], j]
        if len(v) >= 8:
            kurt.append(stats.kurtosis(v, fisher=True))
            sd_log.append(v.std(ddof=1))
            mean_log.append(v.mean())
    kurt = np.array(kurt)
    rho_log = stats.spearmanr(mean_log, sd_log)[0] if len(kurt) > 10 else np.nan

    # missingness vs abundance
    det = cnt[keep] / n
    ab = np.array(mean_log)
    rho_det = stats.spearmanr(ab, det)[0] if len(ab) > 10 else np.nan

    # Fisher's g2 is biased downward in small samples: under normality its
    # expectation is about -6/(n+1), which at n=16 is -0.35.  Without this the
    # small lineages look light-tailed when they are merely small.
    kurt_null = -6.0 / (n + 1)
    return dict(group=label, n_lines=n, n_proteins=int(keep.sum()),
                kurtosis_null=float(kurt_null),
                kurtosis_excess=float(np.median(kurt) - kurt_null),
                var_exponent=float(slope), cv_median=float(np.median(cv)),
                cv_iqr=float(np.subtract(*np.percentile(cv, [75, 25]))),
                kurtosis_median=float(np.median(kurt)),
                frac_kurt_gt1=float(np.mean(kurt > 1)),
                rho_mean_sd_log=float(rho_log),
                rho_detection_abundance=float(rho_det),
                missing_frac=float(1 - Os.mean()))


rows = [diagnostics(np.arange(X.shape[0]), "ALL (pooled)")]
counts = pd.Series(lin).value_counts()
for t in counts.index:
    if t == "unknown" or counts[t] < 16:
        continue
    rows.append(diagnostics(np.flatnonzero(lin == t), t))
    print(f"  {t:32s} n={counts[t]:4d} exponent={rows[-1]['var_exponent']:.3f}",
          flush=True)

D = pd.DataFrame(rows)
D.to_csv(f"{OUT}/dist_by_lineage.csv", index=False)
within = D.iloc[1:]
rep = {
    "n_lineages": int(len(within)),
    "pooled_exponent": float(D.var_exponent.iloc[0]),
    "within_exponent_median": float(within.var_exponent.median()),
    "within_exponent_min": float(within.var_exponent.min()),
    "within_exponent_max": float(within.var_exponent.max()),
    "within_cv_median": float(within.cv_median.median()),
    "within_kurtosis_median": float(within.kurtosis_median.median()),
    "within_kurtosis_excess_median": float(within.kurtosis_excess.median()),
    "big_lineage_kurtosis_excess": {
        r.group: round(float(r.kurtosis_excess), 3)
        for r in within[within.n_lines >= 100].itertuples()},
    "kurtosis_excess_n_ge_100_median": float(
        within[within.n_lines >= 100].kurtosis_excess.median()),
    "rho_nlines_vs_kurtosis": float(
        stats.spearmanr(within.n_lines, within.kurtosis_median)[0]),
    "within_frac_kurt_gt1_median": float(within.frac_kurt_gt1.median()),
    "within_rho_detection_median": float(within.rho_detection_abundance.median()),
    "within_rho_mean_sd_log_median": float(within.rho_mean_sd_log.median()),
    "n_lineages_exponent_in_1p8_2p2": int(
        ((within.var_exponent > 1.8) & (within.var_exponent < 2.2)).sum()),
}
json.dump(rep, open(f"{OUT}/s18_report.json", "w"), indent=2)
print("\n" + D.round(3).to_string(index=False))
print("\n" + json.dumps(rep, indent=2))
