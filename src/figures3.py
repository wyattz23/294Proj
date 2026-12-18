"""Figure for the out-of-distribution evaluation (S15).

Static PNG, validated 5-slot categorical palette, direct value labels instead of
a hover layer, no dual axes.  Colour means model identity and is the same in
every panel, so no panel needs its own legend.
"""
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


def bare(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", visible=(grid in ("x", "both")))
    ax.grid(axis="y", visible=(grid in ("y", "both")))


D = pd.read_csv(f"{ROOT}/out/s15/ood_results.csv")
M = D[D.split == "L1_new_line"]

# colour = model, fixed across panels; five slots, assigned once and never cycled
MOD = [("pca", "PCA rank-32", C[0]), ("free_t", "free $t$", C[1]),
       ("t_det", "$t$+det", C[2]), ("t", "$t$ amortised", C[3]),
       ("gauss", "Gaussian", C[4])]
LEV = ["L0_new_entry", "L1_new_line", "L3_new_platform_recentred",
       "L3_new_platform_zeroshot"]
XLAB = ["new\nentries", "new\nline", "platform\nre-centred", "platform\nraw scale"]


def place(ax, xpos, items, gap, dx=6):
    """Write a direct label per series at xpos, pushed apart so none collide.

    Direct labels beat a legend here, but five converging lines put their labels
    on top of each other.  Sort by value and walk upward enforcing a minimum gap
    in data coordinates.
    """
    items = sorted(items, key=lambda t: t[0])
    ys = []
    for v, _, _ in items:
        ys.append(v if not ys else max(v, ys[-1] + gap))
    for (v, txt, col), y in zip(items, ys):
        ax.annotate(txt, (xpos, v), xytext=(dx, 0), textcoords="offset points",
                    va="center", fontsize=6.5, color=col,
                    xycoords="data", annotation_clip=False) if abs(y - v) < 1e-9 else \
            ax.annotate(txt, (xpos, y), xytext=(dx, 0), textcoords="offset points",
                        va="center", fontsize=6.5, color=col, annotation_clip=False)


def series(model, col):
    d = M[M.model == model].set_index("level")[col]
    return np.array([d.get(l, np.nan) for l in LEV], float)


fig, ax = plt.subplots(2, 2, figsize=(8.2, 6.0))
fig.subplots_adjust(hspace=.70, wspace=.34)
x = np.arange(len(LEV))

# ---------------------------------------------------------------- a: the ladder
a = ax[0, 0]
for mkey, lab, col in MOD:
    y = series(mkey, "prot_r_common")
    a.plot(x, y, "-o", ms=4, lw=1.6, color=col, zorder=3)
# the in-domain ceiling: a PCA fitted on CCLE itself
orc = M[(M.model == "pca_oracle_ccle") &
        (M.level == "L3_new_platform_recentred")].prot_r_common.iloc[0]
a.plot([2], [orc], "D", ms=5, color=MUTED, zorder=4)
a.annotate(f"CCLE-trained ceiling {orc:.2f}", (2, orc), xytext=(-4, 7),
           textcoords="offset points", ha="right", fontsize=6.5, color=MUTED)
place(a, 3, [(series(k, "prot_r_common")[3], f"{lab} {series(k, 'prot_r_common')[3]:.2f}", c)
             for k, lab, c in MOD], gap=.050)
a.set_xticks(x); a.set_xticklabels(XLAB, fontsize=6.5)
a.set_xlabel("increasing distribution shift $\\rightarrow$", fontsize=6.5)
a.set_xlim(-.25, 5.1); a.set_ylim(0, .80)
a.set_ylabel("median per-protein $r$")
a.set_title("a  Point prediction under shift", loc="left")
bare(a)

# ---------------------------------------------------------------- b: lineage shift
b = ax[0, 1]
rows = []
for sp, nice in [("L2_Lung", "Lung\n167 lines"),
                 ("L2_Haematopoietic and Lymphoid", "Haem. &\nlymphoid\n161 lines")]:
    d = D[D.split == sp]
    for mkey, lab, col in MOD[:3]:
        p = d[d.model == mkey].set_index("level").prot_r_common
        rows.append((nice, lab, col, p.get("L0_new_entry"), p.get(sp)))
yy = np.arange(len(rows))[::-1]
for yi, (grp, lab, col, v0, v2) in zip(yy, rows):
    b.plot([v2, v0], [yi, yi], "-", lw=1.3, color=col, alpha=.45, zorder=2)
    b.plot([v0], [yi], "o", ms=5, mfc="white", mec=col, mew=1.4, zorder=3)
    b.plot([v2], [yi], "o", ms=5, color=col, zorder=3)
    b.annotate(f"{v2:.2f}", (v2, yi), xytext=(-5, 0), textcoords="offset points",
               ha="right", va="center", fontsize=6.5, color=col)
b.set_yticks(yy)
b.set_yticklabels([f"{lab}" for _, lab, _, _, _ in rows], fontsize=6.5)
b.set_xlim(.20, .80); b.set_xlabel("median per-protein $r$")
b.annotate("Lung held out", (.205, yy[0] + .45), ha="left", fontsize=6.5, color=MUTED)
b.annotate("Haematopoietic held out", (.205, yy[3] + .45), ha="left",
           fontsize=6.5, color=MUTED)
b.annotate("open = that lineage kept in training", (.205, yy[-1] - .85), fontsize=6,
           color=MUTED, ha="left")
b.set_ylim(yy[-1] - 1.3, yy[0] + 1.0)
b.set_title("b  Lineage shift vs. platform shift", loc="left")
bare(b, grid="x")

# ---------------------------------------------------------------- c: calibration
c = ax[1, 0]
c.axhline(.90, ls="--", lw=1, color=MUTED, zorder=1)
c.annotate("nominal 90%", (3.85, .90), xytext=(0, 4), textcoords="offset points",
           ha="right", fontsize=6.5, color=MUTED)
for mkey, lab, col in MOD[1:]:
    c.plot(x, series(mkey, "cov90"), "-o", ms=4, lw=1.6, color=col, zorder=3)
place(c, 3, [(series(k, "cov90")[3], f"{lab} {series(k, 'cov90')[3]:.2f}", col)
             for k, lab, col in MOD[1:]], gap=.070)
c.set_xticks(x); c.set_xticklabels(XLAB, fontsize=6.5)
c.set_xlabel("increasing distribution shift $\\rightarrow$", fontsize=6.5)
c.set_xlim(-.25, 5.1); c.set_ylim(0, 1.02)
c.set_ylabel("coverage of the 90% interval")
c.set_title("c  Interval calibration", loc="left")
bare(c)

# ---------------------------------------------------------------- d: log density
d = ax[1, 1]
FLOOR = -9.0
for mkey, lab, col in MOD[1:]:
    d.plot(x, np.clip(series(mkey, "loglik"), FLOOR, None), "-o",
           ms=4, lw=1.6, color=col, zorder=3)
gz = M[(M.model == "gauss") & (M.level == LEV[3])].loglik.iloc[0]
place(d, 3, [(np.clip(series(k, "loglik")[3], FLOOR, None),
              f"{lab} {gz:.0f}" if k == "gauss" else f"{lab} {series(k, 'loglik')[3]:.1f}",
              col) for k, lab, col in MOD[1:]], gap=.80)
d.set_xticks(x); d.set_xticklabels(XLAB, fontsize=6.5)
d.set_xlabel("increasing distribution shift $\\rightarrow$", fontsize=6.5)
d.set_xlim(-.25, 5.1); d.set_ylim(FLOOR - .6, -1.0)
d.set_ylabel("held-out log density")
d.set_title("d  Held-out density", loc="left")
bare(d)

fig.savefig(f"{FIG}/fig11_ood.png", bbox_inches="tight")
print(f"wrote {FIG}/fig11_ood.png")
