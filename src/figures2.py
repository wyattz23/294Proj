"""Figures for the mismatch analyses (S12 determinants, S13 dosage, S14 residual).

Static PNG, validated 5-slot categorical palette, direct value labels instead of
a hover layer, no dual axes.
"""
import json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from scipy import stats

ROOT = "/scratch/users/xiangz/294Proj"
FIG = f"{ROOT}/out/fig"
os.makedirs(FIG, exist_ok=True)

C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
INK, MUTED, GRID = "#1b1b1f", "#6b6b76", "#e3e3e8"
plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "figure.dpi": 220, "savefig.dpi": 220, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.bbox": "tight",
})


def bare(ax, grid="y"):
    """Drop the box and keep grid lines on one axis only (grid='none' for neither)."""
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", visible=(grid in ("x", "both")))
    ax.grid(axis="y", visible=(grid in ("y", "both")))


def lolli(ax, labels, vals, color, baseline=None, fmt="{:+.2f}", pad=None):
    """Horizontal lollipop: a dot per value with its number written beside it."""
    y = np.arange(len(labels))
    ax.hlines(y, 0 if baseline is None else baseline, vals,
              color=color, lw=1.4, alpha=.55)
    ax.plot(vals, y, "o", ms=4.5, color=color, zorder=3)
    ax.set_yticks(y); ax.set_yticklabels(labels)
    ax.invert_yaxis()
    span = (max(vals) - min(vals)) or 1
    pad = pad if pad is not None else span * 0.06
    for yy, v in zip(y, vals):
        ax.annotate(fmt.format(v), (v, yy), xytext=(pad if v >= 0 else -pad, 0),
                    textcoords="offset points", va="center",
                    ha="left" if v >= 0 else "right", fontsize=6.5, color=INK)


F = pd.read_csv(f"{ROOT}/out/s12/per_protein_features.csv")
U = pd.read_csv(f"{ROOT}/out/s12/univariate.csv")
FAMD = pd.read_csv(f"{ROOT}/out/s12/family_contrasts.csv")
r12 = json.load(open(f"{ROOT}/out/s12/s12_report.json"))
D = pd.read_csv(f"{ROOT}/out/s13/dosage_attenuation.csv")
FT = pd.read_csv(f"{ROOT}/out/s13/attenuation_by_family.csv")
r13 = json.load(open(f"{ROOT}/out/s13/s13_report.json"))
CVv = pd.read_csv(f"{ROOT}/out/s14/residual_pc_covariates.csv")
LD = pd.read_csv(f"{ROOT}/out/s14/residual_pc_loadings.csv")
r14 = json.load(open(f"{ROOT}/out/s14/s14_report.json"))

PRETTY = {"prot_sd": "protein variability", "abundance": "mean abundance",
          "rna_mean": "mean mRNA", "detection": "detection rate",
          "loc_membrane": "membrane", "string_degree": "STRING degree",
          "rna_sd": "mRNA variability", "loc_nucleus": "nucleus",
          "length": "chain length", "tm_windows": "TM segment",
          "foldindex": "FoldIndex (order)", "gravy": "hydropathy",
          "f_K": "lysine fraction", "loc_secreted": "secreted",
          "f_M": "methionine fraction", "f_P": "proline fraction",
          "f_DE": "acidic fraction", "f_C": "cysteine fraction",
          "loc_mito": "mitochondrion", "loc_cytoplasm": "cytoplasm",
          "lowcomplex": "low complexity", "nend_destab": "N-end destabilising"}

# ===================================================================== FIG 8
fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.4))
ax = axes[0, 0]
bins = np.linspace(-0.4, 1.1, 60)
sub = F[F.cross_platform_r.notna()]
ax.hist(sub.r, bins=bins, color=C[0], alpha=.75, label="observed")
ax.hist(sub.r_disatt, bins=bins, histtype="step", lw=1.4, color=C[1],
        label="corrected for\nmeasurement noise")
for v, c, nm in [(sub.r.median(), C[0], "0.27"), (sub.r_disatt.median(), C[1], "0.48")]:
    ax.axvline(v, color=c, lw=1.0, ls=":")
    ax.annotate(nm, (v, ax.get_ylim()[1] * .93), ha="center", fontsize=7,
                color=c, fontweight="bold",
                bbox=dict(fc="white", ec="none", pad=1))
ax.set_xlabel("mRNA–protein correlation across cell lines")
ax.set_ylabel("proteins")
ax.set_title("a  Half the apparent mismatch is noise", loc="left")
ax.legend(loc="upper left", bbox_to_anchor=(-.02, .80))
bare(ax)

ax = axes[0, 1]
m = F.cross_platform_r.notna() & F.r.notna()
hb = ax.hexbin(F.loc[m, "cross_platform_r"], F.loc[m, "r"], gridsize=38,
               cmap="Blues", mincnt=1, linewidths=0)
ax.set_xlabel("ProCan–CCLE reproducibility of the protein")
ax.set_ylabel("mRNA–protein correlation")
ax.set_title("b  Agreement tracks reproducibility", loc="left")
ax.annotate(f"Spearman {r12['spearman_r_vs_reliability']:.2f}\nn = {int(m.sum())}",
            (.04, .93), xycoords="axes fraction", va="top", fontsize=7.5,
            bbox=dict(fc="white", ec=GRID, pad=2))
plt.colorbar(hb, ax=ax, label="proteins", pad=.02).outline.set_visible(False)
bare(ax, grid="none")

ax = axes[1, 0]
top = U.reindex(U.partial_rho.abs().sort_values(ascending=False).index).head(9)
lolli(ax, [PRETTY.get(f, f) for f in top.feature], top.partial_rho.to_numpy(), C[0])
ax.axvline(0, color=MUTED, lw=.8)
ax.set_xlabel("partial Spearman with mRNA–protein correlation")
ax.set_title("c  What predicts agreement", loc="left")
ax.set_xlim(-.42, .42)
bare(ax, grid="x")

ax = axes[1, 1]
fam = FAMD[FAMD.family != "in_complex"].nsmallest(8, "delta")
lolli(ax, fam.family.tolist(), fam.median_r.to_numpy(), C[1],
      baseline=float(F.r.median()), fmt="{:.2f}")
ax.axvline(float(F.r.median()), color=MUTED, lw=.9, ls="--")
ax.annotate(f"all proteins {F.r.median():.2f}", (float(F.r.median()), 0.02),
            xycoords=("data", "axes fraction"), xytext=(-4, 0),
            textcoords="offset points", fontsize=6.5, color=MUTED,
            ha="right", rotation=90, va="bottom")
ax.set_xlabel("median mRNA–protein correlation")
ax.set_title("d  Complexes are decoupled", loc="left")
bare(ax, grid="x")
fig.subplots_adjust(hspace=.58, wspace=.42)
fig.savefig(f"{FIG}/fig8_determinants.png")
plt.close(fig)
print("fig8 done")

# ===================================================================== FIG 9
R = D[D.dosage_responsive == 1].copy()
fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.4))

ax = axes[0, 0]
ax.scatter(R.slope_rna, R.slope_prot, s=3, color="#c3c7cf", linewidths=0,
           rasterized=True, label="all dosage-responsive genes")
fams = [("proteasome", C[1]), ("ribosome", C[2]), ("chaperonin", C[3])]
for nm, col in fams:
    s = R[R[f"fam_{nm}"] == 1]
    ax.scatter(s.slope_rna, s.slope_prot, s=14, color=col, linewidths=0, label=nm)
lim = (0, 1.15)
ax.plot(lim, lim, color=INK, lw=.9, ls="--")
ax.annotate("protein tracks DNA 1:1", (.47, .52), xycoords="axes fraction",
            fontsize=6.3, color=INK, rotation=37, rotation_mode="anchor")
ax.set_xlim(*lim); ax.set_ylim(-0.15, 1.15)
ax.set_xlabel("mRNA response to copy number (SD per doubling)")
ax.set_ylabel("protein response")
ax.set_title("a  Protein under-responds to gene dosage", loc="left")
# direct labels beat a legend box here: the corner is empty and the marks are tiny
for k, (nm, col) in enumerate(fams):
    ax.annotate(nm, (.03, .95 - .075 * k), xycoords="axes fraction", color=col,
                fontsize=7.2, fontweight="bold", va="top")
n_plot = int(R[["slope_rna", "slope_prot"]].notna().all(1).sum())
ax.annotate(f"grey: all {n_plot:,} genes with both slopes", (.97, .04),
            xycoords="axes fraction", color=MUTED, fontsize=6.3, ha="right")
bare(ax, grid="none")

ax = axes[0, 1]
m = R.attenuation.notna() & R.attenuation_ccle.notna()
hb = ax.hexbin(R.loc[m, "attenuation"], R.loc[m, "attenuation_ccle"], gridsize=34,
               cmap="Blues", mincnt=1, linewidths=0, extent=(-1.5, 2, -1.5, 2))
ax.set_xlabel("attenuation, ProCan protein")
ax.set_ylabel("attenuation, CCLE protein")
ax.set_title("b  Buffering reproduces on a second platform", loc="left")
ax.annotate(f"Spearman {r13['spearman_procan_vs_ccle_attenuation']:.2f}\n"
            f"n = {r13['n_both']}", (.04, .93), xycoords="axes fraction",
            va="top", fontsize=7.5, bbox=dict(fc="white", ec=GRID, pad=2))
plt.colorbar(hb, ax=ax, label="genes", pad=.02).outline.set_visible(False)
bare(ax, grid="none")

ax = axes[1, 0]
ft = FT[FT.family != "in_complex"].sort_values("att_procan")
y = np.arange(len(ft))
ax.hlines(y, ft.att_procan, ft.att_ccle, color=GRID, lw=2.5, zorder=1)
ax.plot(ft.att_procan, y, "o", ms=5, color=C[0], label="ProCan", zorder=3)
ax.plot(ft.att_ccle, y, "s", ms=4.5, color=C[1], label="CCLE", zorder=3)
ax.set_yticks(y); ax.set_yticklabels(ft.family)
base = r13["attenuation_median"]
ax.axvline(base, color=MUTED, lw=.9, ls="--")
ax.annotate(f"all genes {base:.2f}", (base, 0.99), xycoords=("data", "axes fraction"),
            xytext=(3, -2), textcoords="offset points", fontsize=6.5, color=MUTED,
            ha="left", va="top")
for yy, v in zip(y, ft.att_procan):
    ax.annotate(f"{v:.2f}", (v, yy), xytext=(0, 7), textcoords="offset points",
                ha="center", fontsize=6.3, color=C[0])
ax.set_xlabel("attenuation  (1 − protein response / mRNA response)")
ax.set_title("c  Buffered in both datasets", loc="left")
ax.legend(loc="lower right")
bare(ax, grid="x")

ax = axes[1, 1]
g = R.dropna(subset=["attenuation", "gap"]).copy()
g["dec"] = pd.qcut(g.attenuation, 10, labels=False, duplicates="drop")
agg = g.groupby("dec").agg(att=("attenuation", "median"), gap=("gap", "median"),
                           n=("gap", "size"),
                           lo=("gap", lambda v: np.percentile(v, 25)),
                           hi=("gap", lambda v: np.percentile(v, 75)))
ax.fill_between(agg.att, agg.lo, agg.hi, color=C[0], alpha=.16, lw=0)
ax.plot(agg.att, agg.gap, "-o", color=C[0], lw=1.6, ms=4)
ax.axhline(0, color=MUTED, lw=.8)
ax.set_xlabel("attenuation decile (median)")
ax.set_ylabel("gain of protein state ($\\Delta R^2$)")
ax.set_title("d  Buffered genes are where the proteome helps", loc="left")
ax.annotate(f"Spearman {r13['spearman_attenuation_vs_gap']:.2f}  (n = {len(g)})",
            (.04, .93), xycoords="axes fraction", va="top", fontsize=7.5,
            bbox=dict(fc="white", ec=GRID, pad=2))
ax.annotate("band: interquartile range", (.96, .06), xycoords="axes fraction",
            ha="right", fontsize=6.3, color=MUTED)
bare(ax)
fig.subplots_adjust(hspace=.58, wspace=.40)
fig.savefig(f"{FIG}/fig9_dosage.png")
plt.close(fig)
print("fig9 done")

# ==================================================================== FIG 10
fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.5))
ax = axes[0]
v = np.array(r14["residual_var_share"])
ax.bar(np.arange(1, len(v) + 1), v * 100, color=C[0], width=.68)
iso = r14["isotropic_expectation"] * 100
ax.axhline(iso, color=C[1], lw=1.1, ls="--")
ax.annotate(f"isotropic {iso:.1f}%", (len(v) + .45, iso), ha="right",
            va="bottom", fontsize=6.5, color=C[1],
            bbox=dict(fc="white", ec="none", pad=.8))
ax.annotate(f"{v[0]*100:.1f}%", (1, v[0] * 100), xytext=(0, 3),
            textcoords="offset points", ha="center", fontsize=6.5, color=INK)
ax.set_xlabel("residual principal component")
ax.set_ylabel("variance share (%)")
ax.set_title("a  The residual is structured", loc="left")
ax.xaxis.set_major_locator(MaxNLocator(integer=True))
bare(ax)

ax = axes[1]
cv = CVv.head(5)
y = np.arange(len(cv))
w = .38
ax.barh(y - w / 2, cv.rho_depth.abs(), height=w, color=C[0], label="MS depth")
ax.barh(y + w / 2, cv.rho_doubling.abs(), height=w, color=C[1], label="doubling time")
ax.plot(cv.eta2_lineage, y, "D", ms=4.5, color=C[2], label="lineage ($\\eta^2$)")
ax.set_yticks(y); ax.set_yticklabels([f"PC{k}" for k in cv.pc])
ax.invert_yaxis()
for yy, a, b in zip(y, cv.rho_depth.abs(), cv.rho_doubling.abs()):
    ax.annotate(f"{a:.2f}", (a, yy - w / 2), xytext=(3, 0), textcoords="offset points",
                va="center", fontsize=6, color=INK)
ax.set_xlabel("|Spearman| with the PC   /   $\\eta^2$")
ax.set_title("b  What each axis is", loc="left")
ax.legend(loc="upper center", bbox_to_anchor=(.5, -.30), ncol=3,
          columnspacing=1.1, handletextpad=.5)
ax.set_xlim(0, 1.0)
bare(ax, grid="x")

ax = axes[2]
famcols = [c for c in LD.columns if c.startswith("fam_")]
rows = []
for c in famcols:
    s = LD[LD[c] == 1]["resid_pc1"].dropna()
    if len(s) >= 5:
        rows.append((c[4:], float(s.median()), len(s)))
rows.sort(key=lambda t: t[1])
rows = rows[:4] + rows[-4:]
vals = [r[1] for r in rows]
lolli(ax, [r[0] for r in rows], vals, C[2], fmt="{:+.2f}")
ax.axvline(0, color=MUTED, lw=.8)
ax.set_xlim(min(vals) - .30, max(vals) + .32)
ax.set_xlabel("median loading on residual PC1")
ax.set_title("c  Who moves along PC1", loc="left")
bare(ax, grid="x")
fig.subplots_adjust(wspace=.66, bottom=.26)
fig.savefig(f"{FIG}/fig10_residual.png")
plt.close(fig)
print("fig10 done")

# ------------------------------------------------- case-study table for the paper
cs = F.merge(D[["protein", "attenuation", "slope_rna", "slope_prot"]],
             on="protein", how="left")
cs = cs[(cs.n > 400) & cs.cross_platform_r.notna() & (cs.cross_platform_r > 0.5)]
worst = cs.nsmallest(15, "r")[["protein", "r", "r_disatt", "cross_platform_r",
                               "attenuation", "gap", "string_degree", "detection"]]
best = cs.nlargest(15, "r")[["protein", "r", "r_disatt", "cross_platform_r",
                             "attenuation", "gap", "string_degree", "detection"]]
worst.to_csv(f"{ROOT}/out/s12/case_decoupled.csv", index=False)
best.to_csv(f"{ROOT}/out/s12/case_coupled.csv", index=False)
print("\nMOST DECOUPLED (well-measured, well-sampled):")
print(worst.to_string(index=False))
print("\nMOST COUPLED:")
print(best.to_string(index=False))
