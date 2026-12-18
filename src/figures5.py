"""Figure for the capacity and seed sweep of the transfer benchmark (S17).

Colour means model identity and matches Figure 11. Error bars are one standard
deviation over three seeds, each a fresh line split and a fresh initialisation.
"""
import glob
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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


def bare(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", visible=False)


rows = []
for p in sorted(glob.glob(f"{ROOT}/out/s17/seed*_lat*/ood_results.csv")):
    d = pd.read_csv(p)
    rep = json.load(open(os.path.join(os.path.dirname(p), "s15_report.json")))
    for m in ("pca", "free_t", "t_det"):
        g = d[(d.model == m) & (d.split == "L1_new_line")].set_index("level")
        rows.append(dict(seed=rep["seed"], latent=rep["latent"], model=m,
                         L0=g.loc["L0_new_entry", "prot_r_common"],
                         L1=g.loc["L1_new_line", "prot_r_common"],
                         L3=g.loc["L3_new_platform_recentred", "prot_r_common"]))
S = pd.DataFrame(rows)
print(f"{len(S)} rows, latents {sorted(S.latent.unique())}, "
      f"seeds {sorted(S.seed.unique())}")

MOD = [("pca", "PCA", C[0]), ("free_t", "free $t$", C[1]), ("t_det", "$t$+det", C[2])]
LEV = [("L0", "a  New entries, seen line"), ("L1", "b  New line"),
       ("L3", "c  New platform (CCLE)")]

fig, ax = plt.subplots(1, 3, figsize=(7.8, 2.7), sharey=True)
fig.subplots_adjust(wspace=.16)
lats = sorted(S.latent.unique())
x = np.log2(lats)

for k, (lev, title) in enumerate(LEV):
    a = ax[k]
    for mkey, lab, col in MOD:
        g = S[S.model == mkey].groupby("latent")[lev]
        mu, sd = g.mean().reindex(lats), g.std().reindex(lats)
        a.errorbar(x, mu, yerr=sd, fmt="-o", ms=3.5, lw=1.5, capsize=2,
                   elinewidth=.9, color=col, zorder=3)
        if k == 2:
            a.annotate(f"{lab} {mu.iloc[-1]:.2f}", (x[-1], mu.iloc[-1]),
                       xytext=(6, 0), textcoords="offset points", va="center",
                       fontsize=6.5, color=col, annotation_clip=False)
    a.set_xticks(x)
    a.set_xticklabels([str(l) for l in lats], fontsize=6.5)
    a.set_xlabel("latent width $d$")
    a.set_title(title, loc="left")
    bare(a)
ax[0].set_ylabel("median per-protein $r$")
ax[2].set_xlim(x[0] - .3, x[-1] + 2.0)

fig.savefig(f"{FIG}/fig13_capacity.png", bbox_inches="tight")
print(f"wrote {FIG}/fig13_capacity.png")
