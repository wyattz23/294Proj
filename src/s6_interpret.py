"""Which proteins sit in the gap between RNA and protein state, and what do they share?

Inputs the per-protein / per-tissue R2 table from s5b. For each protein we take the
median over held-out tissues of
    gap = R2(protein embedding) - max over the deployable RNA arms
and ask what predicts a large gap: abundance, detection rate, variability, and the number
of physical partners in STRING that are themselves measured here.

Usage: python -I src/s6_interpret.py <s5bdir> <s1dir> <stringdir> <outdir>
"""
import sys, os, json, gzip
import numpy as np
import pandas as pd
from scipy import stats

s5b, s1dir, stringdir, outdir = sys.argv[1:5]
os.makedirs(outdir, exist_ok=True)
DEPLOY = ["own_rna", "own_rna_state", "rna_latent", "prot_latent_from_rna"]

df = pd.read_csv(f"{s5b}/per_protein_tissue_r2.csv")
# Prefer the leak-free protein arm: in s5c the embedding was fitted using the target
# protein, so its advantage is mostly self-prediction.
lf = os.path.join(os.path.dirname(s5b.rstrip("/")), "s7", "leakfree_r2.csv")
arm = "prot_latent"
if os.path.exists(lf):
    df = df.merge(pd.read_csv(lf)[["protein", "tissue", "prot_latent_leakfree"]],
                  on=["protein", "tissue"], how="left")
    arm = "prot_latent_leakfree"
print("protein arm:", arm, flush=True)
df = df.dropna(subset=DEPLOY + [arm])
df["best_deploy"] = df[DEPLOY].max(axis=1)
df["gap"] = df[arm] - df["best_deploy"]

per = df.groupby("protein").agg(
    gap=("gap", "median"), prot_latent=(arm, "median"),
    best_deploy=("best_deploy", "median"), own_rna=("own_rna", "median"),
    detection=("detection", "first"), sd=("sd", "median"), n_tissue=("tissue", "nunique"),
).reset_index()
per = per[per.n_tissue >= 8]
print(f"{len(per)} proteins scored in >=8 held-out tissues", flush=True)

# protein abundance from the raw matrix
X = np.load(f"{s1dir}/X.npy"); obs = np.load(f"{s1dir}/obs.npy")
prot = pd.read_csv(f"{s1dir}/proteins.csv")
ab = pd.DataFrame({"protein": prot.symbol.astype(str),
                   "abundance": np.where(obs.sum(0) > 0, np.nanmean(np.where(obs, X, np.nan), 0), np.nan)})
ab = ab.groupby("protein").abundance.mean().reset_index()
per = per.merge(ab, on="protein", how="left")

# STRING physical partners that are themselves measured
deg = None
try:
    info = pd.read_csv(f"{stringdir}/string_info.txt.gz", sep="\t", compression="gzip")
    id2sym = dict(zip(info.iloc[:, 0], info.preferred_name))
    links = pd.read_csv(f"{stringdir}/string_links.txt.gz", sep=" ", compression="gzip")
    links = links[links.combined_score >= 700]
    a = links.protein1.map(id2sym); b = links.protein2.map(id2sym)
    meas = set(per.protein)
    ok = a.isin(meas) & b.isin(meas)
    deg = pd.Series(pd.concat([a[ok], b[ok]]).value_counts(), name="string_degree")
    per = per.merge(deg.rename_axis("protein").reset_index(), on="protein", how="left")
    per["string_degree"] = per.string_degree.fillna(0)
    print(f"STRING: {ok.sum()} high-confidence edges among measured proteins", flush=True)
except Exception as e:
    print("STRING step skipped:", e, flush=True)

rep = {"n_proteins": int(len(per)),
       "gap_median": float(per.gap.median()),
       "gap_q": {str(q): float(per.gap.quantile(q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
       "frac_gap_gt_0.1": float((per.gap > 0.1).mean()),
       "prot_latent_median": float(per.prot_latent.median()),
       "best_deploy_median": float(per.best_deploy.median())}

for v in ["abundance", "detection", "sd", "string_degree"]:
    if v in per.columns and per[v].notna().sum() > 50:
        s = stats.spearmanr(per[v], per.gap, nan_policy="omit")
        rep[f"spearman_gap_vs_{v}"] = {"rho": float(s.statistic), "p": float(s.pvalue)}

# partial: does STRING degree still track the gap after abundance and detection?
if "string_degree" in per.columns:
    from sklearn.linear_model import LinearRegression
    sub = per.dropna(subset=["abundance", "detection", "string_degree", "gap"])
    Xc = sub[["abundance", "detection"]].to_numpy()
    rg_ = sub.gap - LinearRegression().fit(Xc, sub.gap).predict(Xc)
    rd = sub.string_degree - LinearRegression().fit(Xc, sub.string_degree).predict(Xc)
    s = stats.spearmanr(rd, rg_)
    rep["partial_spearman_gap_vs_degree_given_abundance_detection"] = {
        "rho": float(s.statistic), "p": float(s.pvalue), "n": int(len(sub))}

per = per.sort_values("gap", ascending=False)
per.to_csv(f"{outdir}/per_protein_gap.csv", index=False)
rep["top_gap_proteins"] = per.head(40).protein.tolist()
rep["bottom_gap_proteins"] = per.tail(40).protein.tolist()
rep["best_rna_predicted"] = per.sort_values("own_rna", ascending=False).head(40).protein.tolist()
json.dump(rep, open(f"{outdir}/s6_report.json", "w"), indent=2)
print(json.dumps({k: v for k, v in rep.items() if not k.startswith(("top_", "bottom_", "best_"))},
                 indent=2), flush=True)
print("top gap:", ", ".join(rep["top_gap_proteins"][:20]), flush=True)
