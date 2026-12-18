"""Stage 1: what distribution does ProCan DIA-MS protein intensity actually follow?

Decides the VAE likelihood. Run with `python -I src/s1_dist.py <matrix.tsv> <outdir>`.
Inputs are untrusted downloaded data; paths come in as argv.
"""
import sys, json, os
import numpy as np
import pandas as pd
from scipy import stats

mat_path, outdir = sys.argv[1], sys.argv[2]
os.makedirs(outdir, exist_ok=True)
rep = {}

# ---------------------------------------------------------------- load
# Header row = uniprot_id, then a 'symbol' row, then a row naming the first two columns
# ('model_name', 'model_id'), then one row per cell line.
raw = pd.read_csv(mat_path, sep="\t", low_memory=False)
uni = raw.columns[2:].to_numpy()
sym = raw.iloc[0, 2:].to_numpy().astype(str)
labels = raw.iloc[1, :2].tolist()
assert set(labels) == {"model_name", "model_id"}, labels
body = raw.iloc[2:].reset_index(drop=True)
c_name, c_id = labels.index("model_name"), labels.index("model_id")
model_id = body.iloc[:, c_id].to_numpy().astype(str)
model_name = body.iloc[:, c_name].to_numpy().astype(str)
X = body.iloc[:, 2:].to_numpy(dtype=np.float32)      # lines x proteins, NaN = not detected
n, g = X.shape
obs = ~np.isnan(X)
rep["shape"] = {"lines": int(n), "proteins": int(g)}
rep["missing_frac"] = float(1 - obs.mean())
print(f"matrix {n} lines x {g} proteins, missing {rep['missing_frac']:.3f}", flush=True)

np.save(os.path.join(outdir, "X.npy"), X)
np.save(os.path.join(outdir, "obs.npy"), obs)
pd.DataFrame({"uniprot": uni, "symbol": sym}).to_csv(os.path.join(outdir, "proteins.csv"), index=False)
pd.DataFrame({"model_id": model_id, "model_name": model_name}).to_csv(
    os.path.join(outdir, "models.csv"), index=False)

v = X[obs]
rep["values"] = {
    "min": float(v.min()), "max": float(v.max()), "mean": float(v.mean()),
    "sd": float(v.std()), "skew": float(stats.skew(v)), "kurtosis_excess": float(stats.kurtosis(v)),
    "q": {str(p): float(np.percentile(v, p)) for p in (0.1, 1, 5, 25, 50, 75, 95, 99, 99.9)},
    "n_negative": int((v < 0).sum()), "frac_negative": float((v < 0).mean()),
}
print("value range", rep["values"]["min"], rep["values"]["max"],
      "frac<0", rep["values"]["frac_negative"], flush=True)

# ---------------------------------------------------------------- is it count-like?
# Counts (NB) have variance growing with mean on the natural scale. After a log the
# relationship should flatten. Test on the given (log) scale AND on 2**x.
n_obs = obs.sum(0)
keep = n_obs >= 50
mu = np.nanmean(X[:, keep], axis=0)
sd = np.nanstd(X[:, keep], axis=0)
rho_log = stats.spearmanr(mu, sd).statistic
lin = np.where(np.isfinite(X[:, keep]), 2.0 ** X[:, keep], np.nan)
mu_l = np.nanmean(lin, axis=0)
sd_l = np.nanstd(lin, axis=0)
ok = np.isfinite(mu_l) & np.isfinite(sd_l) & (mu_l > 0) & (sd_l > 0)
rho_lin = stats.spearmanr(mu_l[ok], sd_l[ok]).statistic
# NB would give var = mu + mu^2/phi, i.e. log-log slope of var vs mu between 1 and 2.
sl = np.polyfit(np.log(mu_l[ok]), np.log(sd_l[ok] ** 2), 1)[0]
# Poisson/NB also force a fixed mean-CV law; a log-normal gives constant CV instead.
cv_l = sd_l[ok] / mu_l[ok]
rep["mean_variance"] = {
    "spearman_mean_sd_log_scale": float(rho_log),
    "spearman_mean_sd_linear_scale": float(rho_lin),
    "loglog_slope_var_vs_mean_linear": float(sl),
    "cv_linear_median": float(np.median(cv_l)),
    "cv_linear_iqr": [float(np.percentile(cv_l, 25)), float(np.percentile(cv_l, 75))],
    "sd_log_median": float(np.median(sd)),
    "sd_log_iqr": [float(np.percentile(sd, 25)), float(np.percentile(sd, 75))],
    "n_proteins_used": int(ok.sum()),
}
print("mean-sd spearman: log %.3f linear %.3f ; loglog var~mean slope %.2f"
      % (rho_log, rho_lin, sl), flush=True)

# ---------------------------------------------------------------- per-protein shape
# Normality of each protein's profile across lines (observed values only).
sk, ku, sw = [], [], []
rng = np.random.default_rng(0)
idx = np.where(keep)[0]
for j in idx:
    c = X[obs[:, j], j]
    sk.append(stats.skew(c)); ku.append(stats.kurtosis(c))
    if len(c) > 20:
        s = c if len(c) <= 5000 else rng.choice(c, 5000, replace=False)
        sw.append(stats.shapiro(s).pvalue)
sk, ku, sw = np.array(sk), np.array(ku), np.array(sw)
rep["per_protein_shape"] = {
    "skew_median": float(np.median(sk)), "skew_iqr": [float(np.percentile(sk, 25)), float(np.percentile(sk, 75))],
    "excess_kurtosis_median": float(np.median(ku)),
    "excess_kurtosis_iqr": [float(np.percentile(ku, 25)), float(np.percentile(ku, 75))],
    "frac_excess_kurtosis_gt_1": float((ku > 1).mean()),
    "shapiro_frac_reject_0.05": float((sw < 0.05).mean()),
    "shapiro_frac_reject_bonf": float((sw < 0.05 / max(len(sw), 1)).mean()),
}
print("per-protein skew med %.2f  excess kurt med %.2f  shapiro reject %.2f"
      % (np.median(sk), np.median(ku), (sw < 0.05).mean()), flush=True)

# ---------------------------------------------------------------- missingness is MNAR?
# Per protein, detection rate vs mean observed abundance. If low-abundance proteins are the
# ones that go missing, detection rate should rise with abundance.
det = obs.mean(0)
mu_all = np.where(n_obs > 0, np.nanmean(X, axis=0), np.nan)
m_ok = np.isfinite(mu_all) & (n_obs >= 5)
rep["mnar_protein_level"] = {
    "spearman_detection_vs_mean_abundance": float(stats.spearmanr(det[m_ok], mu_all[m_ok]).statistic),
    "detection_median": float(np.median(det)),
    "frac_proteins_fully_observed": float((det == 1).mean()),
    "frac_proteins_det_lt_0.5": float((det < 0.5).mean()),
}
# Within a protein, is a *line's* missing value likely to be a low one? Use each line's
# overall level: lines with low global intensity for that protein's neighbours.
# Stronger test: per line, detection count vs line median intensity.
line_det = obs.mean(1)
line_med = np.array([np.nanmedian(X[i, obs[i]]) if obs[i].any() else np.nan for i in range(n)])
rep["mnar_line_level"] = {
    "spearman_line_detection_vs_line_median": float(stats.spearmanr(line_det, line_med).statistic),
    "line_detection_median": float(np.median(line_det)),
}
# Left-censoring signature: compare the observed distribution of proteins with high vs low
# detection. Censored-at-the-bottom proteins should show a truncated left tail.
hi = det > 0.95
lo = (det > 0.3) & (det < 0.7)
rep["censoring"] = {
    "mean_abundance_high_detection": float(np.nanmean(mu_all[hi])),
    "mean_abundance_mid_detection": float(np.nanmean(mu_all[lo])),
    "skew_high_detection": float(np.nanmedian(sk[det[idx] > 0.95])) if (det[idx] > 0.95).any() else None,
    "skew_mid_detection": float(np.nanmedian(sk[(det[idx] > 0.3) & (det[idx] < 0.7)]))
    if ((det[idx] > 0.3) & (det[idx] < 0.7)).any() else None,
}
print("detection vs abundance spearman %.3f"
      % rep["mnar_protein_level"]["spearman_detection_vs_mean_abundance"], flush=True)

# Logistic fit: P(detected) as a function of protein mean abundance, pooled.
from sklearn.linear_model import LogisticRegression
z = (mu_all[m_ok] - np.nanmean(mu_all[m_ok])) / np.nanstd(mu_all[m_ok])
lr = LogisticRegression(max_iter=1000).fit(z.reshape(-1, 1), (det[m_ok] > 0.9).astype(int))
rep["mnar_protein_level"]["logit_slope_per_sd_abundance"] = float(lr.coef_[0, 0])

# ---------------------------------------------------------------- how low-rank is it?
Xf = np.where(obs, X, np.nan)
col_mu = np.nanmean(Xf, axis=0)
Xi = np.where(obs, Xf, col_mu[None, :])
Xi = Xi - Xi.mean(0, keepdims=True)
sv = np.linalg.svd(Xi, compute_uv=False)
var = sv ** 2 / (sv ** 2).sum()
rep["spectrum"] = {
    "var_explained_pc1_10": [float(x) for x in var[:10]],
    "n_pcs_for_50pct": int(np.searchsorted(np.cumsum(var), 0.5) + 1),
    "n_pcs_for_80pct": int(np.searchsorted(np.cumsum(var), 0.8) + 1),
}
print("PCs for 50%%/80%% var: %d / %d" % (rep["spectrum"]["n_pcs_for_50pct"],
                                          rep["spectrum"]["n_pcs_for_80pct"]), flush=True)

np.save(os.path.join(outdir, "pca_var.npy"), var)
with open(os.path.join(outdir, "s1_report.json"), "w") as f:
    json.dump(rep, f, indent=2)
print(json.dumps(rep, indent=2))
