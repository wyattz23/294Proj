"""Figure for the per-protein transfer analysis (S16).

Static PNG, validated palette, direct value labels, no dual axes. Families are
identified by their axis labels rather than by colour, so no panel needs a
legend.
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", visible=(grid in ("x", "both")))
    ax.grid(axis="y", visible=(grid in ("y", "both")))


z = np.load(f"{ROOT}/out/s15/prot_r_L1_new_line.npz", allow_pickle=True)
R, common, keys = z["r"], z["common"], [str(k) for k in z["keys"]]
sym = pd.read_csv(f"{ROOT}/out/s1/proteins.csv").symbol.astype(str).values
plat = R[keys.index("free_t|L3_new_platform_recentred")][common]
line = R[keys.index("free_t|L1_new_line")][common]
F = pd.DataFrame({"protein": sym[common], "transfer": plat, "line": line})
F["retention"] = F.transfer - F.line
F = F.merge(pd.read_csv(f"{ROOT}/out/s12/per_protein_features.csv"),
            on="protein", how="left")
TF = pd.read_csv(f"{ROOT}/out/s16/transfer_by_family.csv")

NICE = {"mitoribosome": "mitoribosome", "oxphos": "OXPHOS", "eif": "eIF",
        "ribosome": "ribosome", "proteasome": "proteasome",
        "chaperonin": "chaperonin", "spliceosome": "spliceosome"}

fig, ax = plt.subplots(2, 2, figsize=(7.6, 5.4))
fig.subplots_adjust(hspace=.58, wspace=.30)

# ------------------------------------------------------------ a: distribution
a = ax[0, 0]
a.hist(F.transfer, bins=60, color=C[0], alpha=.85, lw=0)
m, q1, q3 = F.transfer.median(), F.transfer.quantile(.25), F.transfer.quantile(.75)
a.axvline(m, color=INK, lw=1.2)
a.annotate(f"median {m:.2f}", (m, .97), xycoords=("data", "axes fraction"),
           xytext=(5, -2), textcoords="offset points", fontsize=6.5, color=INK,
           va="top")
a.annotate(f"IQR {q1:.2f}--{q3:.2f}\n{100*(F.transfer < 0).mean():.1f}% below zero",
           (.02, .72), xycoords="axes fraction", fontsize=6.5, color=MUTED)
a.set_xlabel("per-protein $r$ on CCLE")
a.set_ylabel("proteins")
a.set_title("a  Transfer is unevenly spread", loc="left")
bare(a)

# ------------------------------------------------------------ b: reliability
b = ax[0, 1]
ok = F.cross_platform_r.notna()
b.hexbin(F.cross_platform_r[ok], F.transfer[ok], gridsize=38, mincnt=1,
         cmap="Blues", linewidths=0)
x = F.cross_platform_r[ok].to_numpy()
y = F.transfer[ok].to_numpy()
bins = np.quantile(x, np.linspace(0, 1, 11))
cx = [(bins[i] + bins[i + 1]) / 2 for i in range(10)]
cy = [np.median(y[(x >= bins[i]) & (x < bins[i + 1])]) for i in range(10)]
b.plot(cx, cy, "-o", ms=3.5, lw=1.5, color=C[1], zorder=4)
rho = stats.spearmanr(x, y)[0]
b.annotate(f"$\\rho = {rho:.2f}$\ndecile medians in orange", (.03, .90),
           xycoords="axes fraction", fontsize=6.5, color=MUTED, va="top")
b.set_xlabel("ProCan--CCLE reliability")
b.set_ylabel("per-protein $r$ on CCLE")
b.set_title("b  Reliability predicts transfer", loc="left")
bare(b, grid="none")

# ------------------------------------------------------------ c/d: families
for axis, resp, title, col in ((ax[1, 0], "transfer", "c  Which families transfer", C[0]),
                               (ax[1, 1], "retention", "d  Which families lose most", C[1])):
    d = TF[TF.response == resp].sort_values("median")
    yy = np.arange(len(d))
    axis.hlines(yy, 0, d["median"], color=col, lw=1.4, alpha=.55)
    axis.plot(d["median"], yy, "o", ms=5, color=col, zorder=3)
    # Value labels in a column at the far edge rather than beside each dot: at
    # this scale a label beside the dot runs across the panel-median rule.
    lx, lha = (0.995, "right") if resp == "transfer" else (0.005, "left")
    for yi, (v, n) in enumerate(zip(d["median"], d["n"])):
        axis.annotate(f"{v:+.2f} ($n${n})", (lx, yi),
                      xycoords=("axes fraction", "data"), fontsize=6.3,
                      color=col, va="center", ha=lha)
    axis.set_yticks(yy)
    axis.set_yticklabels([NICE.get(f, f) for f in d.family], fontsize=6.8)
    base = F[resp].median()
    axis.axvline(base, ls="--", lw=1, color=MUTED, zorder=1)
    axis.annotate("panel median", (base, -.75), xytext=(3, 0),
                  textcoords="offset points", fontsize=6, color=MUTED,
                  va="center", ha="left")
    lo, hi = min(d["median"].min(), base), max(d["median"].max(), base)
    pad = .46 * (hi - lo + .1)
    axis.set_xlim(lo - pad, hi + pad)
    axis.set_ylim(-1.3, len(d) - .25)
    axis.set_xlabel("median " + resp)
    axis.set_title(title, loc="left")
    bare(axis, grid="x")

fig.savefig(f"{FIG}/fig12_transfer.png", bbox_inches="tight")
print(f"wrote {FIG}/fig12_transfer.png")
