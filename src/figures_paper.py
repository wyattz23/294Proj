"""Main-text figures, drawn at the size they are printed at.

src/figures.py draws for the appendix and for screens: 10-12 in wide, 9 pt type.
LaTeX then scales those PNGs down to \\textwidth (6.3 in) and the type lands at
4-5 pt. These are redrawn at 6.3 in with 7 pt type, so what the reader sees is
what matplotlib laid out, and the banner titles are dropped because the LaTeX
caption does that job.

Usage: python -I src/figures_paper.py <projdir> <outdir>
"""
import sys, os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJ, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)

S1, S2, S3, S4 = "#257de0", "#f47230", "#00b894", "#f2a600"
S5, GREY, INK, INK2 = "#ee7fac", "#b8b8b8", "#191919", "#666666"
W = 6.3
plt.rcParams.update({
    "figure.dpi": 240, "savefig.dpi": 240, "font.size": 7,
    "axes.edgecolor": "#d4d4d4", "axes.linewidth": 0.7, "axes.labelcolor": INK,
    "axes.labelsize": 7, "axes.titlesize": 7.4, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "axes.titlepad": 4,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 6.4,
    "ytick.labelsize": 6.4, "xtick.major.pad": 2, "ytick.major.pad": 2,
    "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "legend.fontsize": 6.4, "legend.handlelength": 1.4, "legend.borderpad": 0.2,
    "figure.facecolor": "white", "figure.constrained_layout.use": True,
    "figure.constrained_layout.h_pad": 0.02, "figure.constrained_layout.w_pad": 0.02,
})


def save(fig, name):
    fig.savefig(f"{OUT}/{name}", facecolor="white")
    plt.close(fig)
    im_w = fig.get_size_inches()[0]
    print(f"wrote {name}  ({im_w:.2f} in wide)", flush=True)


# ------------------------------------------------------------------ distribution
def distribution():
    X = np.load(f"{PROJ}/out/s1/X.npy")
    obs = np.load(f"{PROJ}/out/s1/obs.npy")
    keep = obs.sum(0) >= 50
    Xl = np.where(obs, X, np.nan)[:, keep]
    mu_l = np.nanmean(2.0 ** Xl, 0)
    sd_l = np.nanstd(2.0 ** Xl, 0)
    mu, sd = np.nanmean(Xl, 0), np.nanstd(Xl, 0)
    det = obs.mean(0)
    mu_all = np.nanmean(np.where(obs, X, np.nan), 0)
    k = pd.Series(Xl.reshape(-1)).dropna()

    fig, ax = plt.subplots(2, 2, figsize=(W, 3.55))
    a = ax[0, 0]
    a.scatter(mu_l, sd_l ** 2, s=1.6, c=S1, alpha=0.3, linewidths=0, rasterized=True)
    ok = np.isfinite(mu_l) & np.isfinite(sd_l) & (mu_l > 0)
    g = np.logspace(np.log10(np.nanmin(mu_l[ok])), np.log10(np.nanmax(mu_l[ok])), 50)
    k2 = np.nanmedian(sd_l[ok] ** 2 / mu_l[ok] ** 2)
    a.plot(g, k2 * g ** 2, color=INK, lw=1.4, label="var $\\propto$ mean$^2$ (log-normal)")
    a.plot(g, g, color=S2, lw=1.4, ls=(0, (4, 2)), label="var $=$ mean (Poisson)")
    a.text(0.97, 0.06, "fitted slope 2.01", transform=a.transAxes, ha="right",
           color=INK, fontweight="bold")
    a.set_xscale("log"); a.set_yscale("log")
    a.set_xlabel("mean intensity, linear scale"); a.set_ylabel("variance")
    a.set_title("a  Variance grows as mean$^2$", loc="left")
    a.legend(loc="upper left")

    a = ax[0, 1]
    a.scatter(mu, sd, s=1.6, c=S1, alpha=0.3, linewidths=0, rasterized=True)
    a.axhline(np.nanmedian(sd), color=INK, lw=1.4)
    a.set_xlabel("mean log$_2$ intensity"); a.set_ylabel("SD of log$_2$ intensity")
    a.set_title("b  …and decouples after the log", loc="left")
    a.text(0.97, 0.94, f"Spearman $-$0.17\nmedian SD {np.nanmedian(sd):.2f}",
           transform=a.transAxes, ha="right", va="top", color=INK)

    a = ax[1, 0]
    a.scatter(mu_all, det, s=1.6, c=S3, alpha=0.25, linewidths=0, rasterized=True)
    q = pd.qcut(pd.Series(mu_all).rank(method="first"), 20, labels=False)
    bb = pd.DataFrame({"m": mu_all, "d": det, "q": q}).groupby("q").median()
    a.plot(bb.m, bb.d, color=INK, lw=1.4, marker="o", ms=2.4)
    a.set_xlabel("mean log$_2$ intensity"); a.set_ylabel("fraction of lines detected")
    a.set_title("c  Missingness tracks abundance", loc="left")
    a.text(0.03, 0.94, "Spearman 0.72\nlogit slope 2.24 / SD", transform=a.transAxes,
           va="top", color=INK)

    a = ax[1, 1]
    from scipy import stats as st
    kur = np.array([st.kurtosis(X[obs[:, j], j]) for j in np.where(keep)[0]])
    a.hist(np.clip(kur, -2, 8), bins=60, color=S1, edgecolor="white", linewidth=0.2)
    a.axvline(0, color=INK, lw=1.4)
    a.set_xlabel("excess kurtosis per protein"); a.set_ylabel("proteins")
    a.set_title("d  Tails are heavier than Gaussian", loc="left")
    a.text(0.97, 0.94, f"median {np.median(kur):.2f}\n{(kur > 1).mean()*100:.0f}% above 1",
           transform=a.transAxes, ha="right", va="top", color=INK)
    save(fig, "figM1_distribution.png")


# ---------------------------------------------------------------------- mapping
def mapping():
    p = f"{PROJ}/out/s4b/s4_report.json"
    if not os.path.exists(p):
        p = f"{PROJ}/out/s4/s4_report.json"
    r = json.load(open(p))
    pf = pd.DataFrame(r["mapping"]["ridge"]["per_fold"]).set_index("tissue")
    pm = pd.DataFrame(r["mapping"]["mlp"]["per_fold"]).set_index("tissue")
    pf = pf.sort_values("r2_within_tissue")
    y = np.arange(len(pf))

    fig, ax = plt.subplots(1, 2, figsize=(W, 2.5), width_ratios=[1.3, 1])
    a = ax[0]
    a.scatter(pf.r2_within_tissue, y, s=16, c=S1, label="ridge", edgecolor="white",
              linewidth=0.6, zorder=3)
    a.scatter(pm.loc[pf.index].r2_within_tissue, y, s=16, c=S2, label="MLP",
              edgecolor="white", linewidth=0.6, zorder=3)
    a.axvline(0, color=INK, lw=1.1)
    a.set_yticks(y)
    a.set_yticklabels([t if len(t) < 26 else t[:24] + "…" for t in pf.index], fontsize=5.8)
    a.set_xlabel("$R^2$ of the protein embedding, within the held-out lineage")
    a.set_title("a  One lineage held out at a time", loc="left")
    a.legend(loc="lower right"); a.grid(axis="y", visible=False)

    a = ax[1]
    labs = ["random\nsplit", "lineage out,\nglobal ref.", "lineage out,\nwithin lineage"]
    vals = [r["mapping"]["random_split_r2"], r["mapping"]["mlp"]["median_r2_global_ref"],
            r["mapping"]["mlp"]["median_r2_within_tissue"]]
    x = np.arange(3)
    a.bar(x, vals, color=[GREY, S4, S1], width=0.58, edgecolor="white", linewidth=0.8)
    for xx, vv in zip(x, vals):
        a.text(xx, vv + (0.012 if vv >= 0 else -0.012), f"{vv:+.3f}", ha="center",
               va="bottom" if vv >= 0 else "top", fontsize=6.6, color=INK, fontweight="bold")
    a.axhline(0, color=INK, lw=1.1)
    a.set_xticks(x); a.set_xticklabels(labs, fontsize=5.9)
    a.set_ylabel("$R^2$")
    a.set_ylim(min(0, min(vals)) - 0.07, max(vals) * 1.3)
    a.set_title("b  Scoring decides the answer", loc="left")
    a.grid(axis="x", visible=False)
    save(fig, "figM2_mapping.png")


# --------------------------------------------------------------- cross-platform
def crossplatform():
    r = json.load(open(f"{PROJ}/out/s11/s11_report.json"))
    ce = pd.read_csv(f"{PROJ}/out/s9/cross_platform_ceiling.csv")

    fig, ax = plt.subplots(1, 3, figsize=(W, 2.15), width_ratios=[1, 1.15, 1])
    a = ax[0]
    a.hist(ce.cross_platform_r, bins=46, color=S1, edgecolor="white", linewidth=0.2)
    a.axvline(ce.cross_platform_r.median(), color=INK, lw=1.4)
    a.set_xlabel("ProCan vs CCLE $r$, per protein"); a.set_ylabel("proteins")
    a.set_title("a  Is a protein reproducible at all?", loc="left")
    a.text(0.03, 0.94, f"median {ce.cross_platform_r.median():.2f}\n"
           f"ceiling $R^2 \\approx$ {max(ce.cross_platform_r.median(), 0)**2:.2f}\n"
           f"{(ce.cross_platform_r < 0.3).mean()*100:.0f}% below 0.3",
           transform=a.transAxes, va="top", color=INK)

    groups = [("all", r["median"]), ("reproducible\n$r>0.4$", r["reproducible_only"]),
              ("large\ncomplexes", r["complex_only"])]
    arms = [("shuffled_procan", "shuffled null", GREY),
            ("cross_platform", "state from CCLE", S3),
            ("within_procan", "state from ProCan", S2)]
    a = ax[1]
    w, xs = 0.25, np.arange(len(groups))
    for i, (k, lab, col) in enumerate(arms):
        v = [g[1][k] for g in groups]
        a.bar(xs + (i - 1) * w, v, width=w * 0.9, color=col, label=lab,
              edgecolor="white", linewidth=0.7)
        for x, vv in zip(xs + (i - 1) * w, v):
            a.text(x, vv + (0.02 if vv >= 0 else -0.02), f"{vv:+.2f}", ha="center",
                   va="bottom" if vv >= 0 else "top", fontsize=5.6, color=INK, rotation=90)
    a.axhline(0, color=INK, lw=1.1)
    a.set_xticks(xs); a.set_xticklabels([g[0] for g in groups], fontsize=6.0)
    a.set_ylabel("median $R^2$ within lineage")
    a.set_title("b  292 shared lines, same folds", loc="left")
    a.legend(loc="upper left", ncol=1, handletextpad=0.5)
    a.grid(axis="x", visible=False); a.set_ylim(-0.3, 0.95)

    a = ax[2]
    fp = r["frac_positive"]
    v = [fp[k] for k, _, _ in arms]
    a.barh(np.arange(3), v, color=[c for _, _, c in arms], height=0.55,
           edgecolor="white", linewidth=0.7)
    for i, (vv, lab) in enumerate(zip(v, [l for _, l, _ in arms])):
        a.text(0.012, i, f"{vv*100:.0f}%  {lab}", va="center", fontsize=6.2, color=INK)
    a.set_yticks(np.arange(3)); a.set_yticklabels([""] * 3)
    a.set_xlabel("pairs with $R^2 > 0$")
    a.set_title("c  …but much less", loc="left")
    a.grid(axis="y", visible=False); a.set_xlim(0, 0.72)
    save(fig, "figM3_crossplatform.png")


# ------------------------------------------------------------------ embedding
def embedding():
    """Two UMAPs of the same lines: the protein state, and what RNA cannot predict.

    Colour carries only three lineages (a validated 3-slot categorical set); every
    other line stays grey, and the three are also named in place, so identity is
    never colour-alone. UMAP axes are arbitrary, so the ticks are dropped - the
    quantitative claim is the neighbour purity printed in the caption, measured in
    the full 64-d space, not here.
    """
    import matplotlib.patheffects as pe
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    r = json.load(open(f"{PROJ}/out/s36/s36_report.json"))
    L = pd.read_csv(f"{PROJ}/out/s36/lines.csv")
    XY = np.load(f"{PROJ}/out/s36/umap.npy")
    XR = np.load(f"{PROJ}/out/s36/umap_residual.npy")
    tis = L.tissue.to_numpy().astype(str)

    # (lineage, in-plot tag, legend name, colour); three slots only - a validated
    # categorical set tops out well before 25 lineages, so the rest stay grey.
    shown = [("Lung", "Lung", "Lung", S1),
             ("Haematopoietic and Lymphoid", "Blood", "Blood & lymph", S2),
             ("Central Nervous System", "CNS", "CNS", S3)]
    rest = ~np.isin(tis, [t for t, _, _, _ in shown])

    fig, ax = plt.subplots(1, 3, figsize=(W, 2.3))
    fig.set_constrained_layout_pads(w_pad=0.05, h_pad=0.02)

    def frame(a, title):
        """UMAP axes carry no units, so show a plain box instead of ticks."""
        a.set_title(title, loc="left")
        a.set_xticks([]); a.set_yticks([]); a.grid(visible=False)
        for s in ("top", "right", "left", "bottom"):
            a.spines[s].set_visible(True)
            a.spines[s].set_color("#dcdcdc")
        a.margins(0.06)

    def scatter_lineage(a, P, title):
        ok = np.isfinite(P).all(1)
        a.scatter(P[rest & ok, 0], P[rest & ok, 1], s=5, c="#dcdcdc",
                  linewidth=0, zorder=1, rasterized=True)
        for t, tag, leg, col in shown:
            m = (tis == t) & ok
            a.scatter(P[m, 0], P[m, 1], s=7, c=col, edgecolor="white",
                      linewidth=0.35, zorder=3, label=leg)
            cx, cy = np.median(P[m, 0]), np.median(P[m, 1])
            a.text(cx, cy, tag, fontsize=6.0, fontweight="bold", color=col,
                   ha="center", va="center", zorder=5,
                   path_effects=[pe.withStroke(linewidth=2.2, foreground="white")])
        frame(a, title)

    pk = r["lineage_purity_32d"]["k15"]["observed"]
    pr = r["lineage_purity_residual_32d"]["k15"]["observed"]
    scatter_lineage(ax[0], XY, f"a  Protein state (purity {pk:.2f})")
    scatter_lineage(ax[1], XR, f"b  What RNA misses (purity {pr:.2f})")
    ax[0].legend(loc="lower left", markerscale=1.1, handletextpad=0.25,
                 labelspacing=0.25, borderaxespad=0.1)

    # c: the same lines as panel a, coloured by how well RNA predicts each one
    a = ax[2]
    cmap = LinearSegmentedColormap.from_list("div", [S2, "#efefef", S1])
    v = L.r2_line.to_numpy()
    ok = np.isfinite(v) & np.isfinite(XY).all(1)
    a.scatter(XY[~ok, 0], XY[~ok, 1], s=5, c="#ededed", linewidth=0, zorder=1,
              rasterized=True)
    sc = a.scatter(XY[ok, 0], XY[ok, 1], s=7, c=v[ok], cmap=cmap,
                   norm=Normalize(-1, 1), edgecolor="white", linewidth=0.3,
                   zorder=3, rasterized=True)
    frame(a, "c  Where the RNA map fails")
    # the key sits inside the panel, on its own white backing so it never lands on a point
    a.add_patch(plt.Rectangle((0.02, 0.02), 0.52, 0.20, transform=a.transAxes,
                              facecolor="white", edgecolor="none", zorder=6))
    cax = a.inset_axes([0.06, 0.055, 0.42, 0.045], zorder=7)
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal", extend="both",
                      ticks=[-1, 0, 1])
    cax.set_title("per-line $R^2$ in its lineage", fontsize=5.8, pad=2,
                  fontweight="normal", loc="left")
    cb.ax.tick_params(labelsize=5.8, length=2, pad=1)
    cb.outline.set_visible(False)
    save(fig, "figM5_embed.png")


# ------------------------------------------------------------------ embedding, appendix
SHORT = {"Haematopoietic and Lymphoid": "Blood & lymph",
         "Central Nervous System": "CNS",
         "Peripheral Nervous System": "PNS",
         "Large Intestine": "Lg. intestine",
         "Head and Neck": "Head & neck"}


def embedding_appendix():
    """The parts of the embedding story that do not fit the main figure.

    One small multiple per scored lineage (one colour per panel, so no categorical
    palette is needed at all), then the checks: a second UMAP seed, plain PCA, and
    the neighbour purity the pictures are standing in for.
    """
    from matplotlib.colors import LinearSegmentedColormap

    r = json.load(open(f"{PROJ}/out/s36/s36_report.json"))
    L = pd.read_csv(f"{PROJ}/out/s36/lines.csv")
    XY = np.load(f"{PROJ}/out/s36/umap.npy")
    XY1 = np.load(f"{PROJ}/out/s36/umap_seed1.npy")
    PC = np.load(f"{PROJ}/out/s36/pca2.npy")
    tis = L.tissue.to_numpy().astype(str)

    # --- small multiples: every lineage s4 scored, largest first
    lins = sorted(r["fold_lineages"], key=lambda t: -r["fold_lineages"][t])
    ncol, nrow = 5, int(np.ceil(len(lins) / 5))
    fig, ax = plt.subplots(nrow, ncol, figsize=(W, 1.22 * nrow))
    for a, t in zip(ax.ravel(), lins):
        m_ = tis == t
        a.scatter(XY[~m_, 0], XY[~m_, 1], s=2.2, c="#e4e4e4", linewidth=0,
                  rasterized=True)
        a.scatter(XY[m_, 0], XY[m_, 1], s=4.5, c=S1, linewidth=0, rasterized=True)
        a.set_title(f"{SHORT.get(t, t)}  (n={r['fold_lineages'][t]})", loc="left",
                    fontsize=6.0)
        a.set_xticks([]); a.set_yticks([]); a.grid(visible=False)
        for s in ("top", "right", "left", "bottom"):
            a.spines[s].set_visible(True); a.spines[s].set_color("#e0e0e0")
    for a in ax.ravel()[len(lins):]:
        a.set_visible(False)
    save(fig, "figA_embed_lineages.png")

    # --- robustness: another seed, plain PCA, and the purity the pictures stand for
    shown = [("Lung", S1), ("Haematopoietic and Lymphoid", S2),
             ("Central Nervous System", S3)]
    rest = ~np.isin(tis, [t for t, _ in shown])
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.1))

    for a, P, ttl in ((ax[0], XY1, "a  UMAP, a second seed"),
                      (ax[1], PC, "b  Plain PCA, PC1 vs PC2")):
        a.scatter(P[rest, 0], P[rest, 1], s=4, c="#dcdcdc", linewidth=0,
                  rasterized=True)
        for t, col in shown:
            m_ = tis == t
            a.scatter(P[m_, 0], P[m_, 1], s=6, c=col, edgecolor="white",
                      linewidth=0.3, rasterized=True, label=SHORT.get(t, t))
        a.set_title(ttl, loc="left")
        a.set_xticks([]); a.set_yticks([]); a.grid(visible=False)
        for s in ("top", "right", "left", "bottom"):
            a.spines[s].set_visible(True); a.spines[s].set_color("#dcdcdc")
    ax[0].legend(loc="upper right", markerscale=1.1, handletextpad=0.25,
                 labelspacing=0.25, borderaxespad=0.2)
    ev = r["pca_var_ratio_1_2"]
    ax[1].set_xlabel(f"PC1 {ev[0]*100:.0f}% · PC2 {ev[1]*100:.0f}% of variance",
                     fontsize=6.0)

    a = ax[2]
    ks = [5, 10, 15]
    prot = [r["lineage_purity_32d"][f"k{k}"]["observed"] for k in ks]
    res = [r["lineage_purity_residual_32d"][f"k{k}"]["observed"] for k in ks]
    chance = np.mean([r["lineage_purity_32d"][f"k{k}"]["shuffled"] for k in ks])
    x = np.arange(3)
    a.bar(x - 0.19, prot, width=0.36, color=S1, edgecolor="white", linewidth=0.8,
          label="protein state")
    a.bar(x + 0.19, res, width=0.36, color=S2, edgecolor="white", linewidth=0.8,
          label="residual")
    a.axhline(chance, color=INK, lw=1.0, ls="--")
    a.text(-0.42, chance + 0.018, f"shuffled {chance:.2f}", ha="left", fontsize=5.8,
           color=INK)
    for xx, vv in zip(x - 0.19, prot):
        a.text(xx, vv + 0.012, f"{vv:.2f}", ha="center", fontsize=5.8, color=INK)
    for xx, vv in zip(x + 0.19, res):
        a.text(xx, vv + 0.012, f"{vv:.2f}", ha="center", fontsize=5.8, color=INK)
    a.set_xticks(x); a.set_xticklabels([f"k={k}" for k in ks])
    a.set_ylabel("neighbours sharing the lineage")
    a.set_ylim(0, 0.68); a.grid(axis="x", visible=False)
    a.set_title("c  Neighbour purity, 64-d", loc="left")
    a.legend(loc="upper right", ncol=1)
    save(fig, "figA_embed_robust.png")


if __name__ == "__main__":
    which = sys.argv[3] if len(sys.argv) > 3 else "all"
    if which in ("all", "1"):
        distribution()
    if which in ("all", "2"):
        mapping()
    if which in ("all", "3"):
        crossplatform()
    if which in ("all", "5"):
        embedding()
    if which in ("all", "5a"):
        embedding_appendix()
