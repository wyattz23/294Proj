"""Does the protein-state signal survive where the measurement is reliable?

The cross-platform test is attenuated by CCLE's own noise and by a low reproducibility
ceiling, so a flat result overall could mean "no biology" or "no power". This splits both
the within-ProCan and the cross-platform arms by how reproducibly each protein is measured
(ProCan vs CCLE correlation) and by membership of a large obligate complex, and expresses
R2 as a fraction of each protein's reproducible variance.

Usage: python -I src/s10_subgroups.py <s9dir> <s7dir> <outdir>
"""
import sys, os, json
import numpy as np
import pandas as pd
from scipy import stats

s9dir, s7dir, outdir = sys.argv[1:4]
os.makedirs(outdir, exist_ok=True)

ceil = pd.read_csv(f"{s9dir}/cross_platform_ceiling.csv")
cp = pd.read_csv(f"{s9dir}/crossplatform_r2.csv")
lf = pd.read_csv(f"{s7dir}/leakfree_r2.csv")

CPLX = r"^(RPS|RPL|MRPS|MRPL)\d|^PSM[ABCDEG]|^CCT\d|^PFDN|^EIF3"
ceil["complex"] = ceil.protein.str.match(CPLX, na=False)

d = (cp.merge(lf[["protein", "tissue", "prot_latent_leakfree"]], on=["protein", "tissue"])
       .merge(ceil[["protein", "cross_platform_r", "ceiling_r2", "complex"]], on="protein"))
print(f"{len(d)} protein x lineage rows with both arms and a ceiling", flush=True)

rep = {"n_rows": int(len(d))}
bins = [(-1, 0.2, "r < 0.2"), (0.2, 0.4, "0.2-0.4"), (0.4, 0.6, "0.4-0.6"), (0.6, 1.01, "r > 0.6")]
tab = []
for lo, hi, lab in bins:
    s = d[(d.cross_platform_r >= lo) & (d.cross_platform_r < hi)]
    if len(s) < 50:
        continue
    tab.append({"reproducibility": lab, "n": int(len(s)),
                "n_proteins": int(s.protein.nunique()),
                "within_procan": float(s.prot_latent_leakfree.median()),
                "cross_platform": float(s.r2_crossplatform_state.median()),
                "frac_cp_positive": float((s.r2_crossplatform_state > 0).mean()),
                "median_ceiling_r2": float(s.ceiling_r2.median())})
rep["by_reproducibility"] = tab
print(pd.DataFrame(tab).to_string(index=False), flush=True)

cx = []
for flag, lab in ((True, "large obligate complex"), (False, "other")):
    s = d[d["complex"] == flag]
    cx.append({"group": lab, "n": int(len(s)), "n_proteins": int(s.protein.nunique()),
               "median_cross_platform_r": float(s.cross_platform_r.median()),
               "within_procan": float(s.prot_latent_leakfree.median()),
               "cross_platform": float(s.r2_crossplatform_state.median()),
               "frac_cp_positive": float((s.r2_crossplatform_state > 0).mean())})
rep["by_complex"] = cx
print(pd.DataFrame(cx).to_string(index=False), flush=True)

# the sharpest cell: reproducible AND in a complex
s = d[(d.cross_platform_r > 0.4) & d["complex"]]
o = d[(d.cross_platform_r > 0.4) & ~d["complex"]]
rep["reproducible_complex"] = {
    "n": int(len(s)), "n_proteins": int(s.protein.nunique()),
    "cross_platform_median": float(s.r2_crossplatform_state.median()),
    "frac_positive": float((s.r2_crossplatform_state > 0).mean()),
    "within_procan_median": float(s.prot_latent_leakfree.median())}
rep["reproducible_other"] = {
    "n": int(len(o)), "n_proteins": int(o.protein.nunique()),
    "cross_platform_median": float(o.r2_crossplatform_state.median()),
    "frac_positive": float((o.r2_crossplatform_state > 0).mean()),
    "within_procan_median": float(o.prot_latent_leakfree.median())}
if len(s) > 30 and len(o) > 30:
    u = stats.mannwhitneyu(s.r2_crossplatform_state, o.r2_crossplatform_state,
                           alternative="greater")
    rep["reproducible_complex_vs_other_p"] = float(u.pvalue)
print(json.dumps({k: rep[k] for k in ("reproducible_complex", "reproducible_other",
                                      "reproducible_complex_vs_other_p") if k in rep}, indent=2),
      flush=True)

d.to_csv(f"{outdir}/subgroups.csv", index=False)
json.dump(rep, open(f"{outdir}/s10_report.json", "w"), indent=2)
