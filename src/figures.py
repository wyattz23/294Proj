"""Figures for the report. Static PNGs, light surface, direct value labels.

Palette: dataviz reference categorical slots (validated, light mode).
Usage: python -I src/figures.py <projdir> <outdir>
"""
import sys, os, json, glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

PROJ, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)

S1, S2, S3, S4 = "#257de0", "#f47230", "#00b894", "#f2a600"
S5, GREY, INK, INK2 = "#ee7fac", "#b8b8b8", "#191919", "#666666"
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "font.size": 9,
    "axes.edgecolor": "#d4d4d4", "axes.linewidth": 0.8, "axes.labelcolor": INK,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.7,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "legend.fontsize": 8, "savefig.bbox": "tight", "figure.facecolor": "white",
})


def save(fig, name):
    fig.savefig(f"{OUT}/{name}", facecolor="white")
    plt.close(fig)
    print("wrote", name, flush=True)


# ---------------------------------------------------------------- Fig 1: distribution
def fig1():
    X = np.load(f"{PROJ}/out/s1/X.npy"); obs = np.load(f"{PROJ}/out/s1/obs.npy")
    keep = obs.sum(0) >= 50
    Xl = np.where(obs, X, np.nan)[:, keep]
    mu_l = np.nanmean(2.0 ** Xl, 0); sd_l = np.nanstd(2.0 ** Xl, 0)
    mu, sd = np.nanmean(Xl, 0), np.nanstd(Xl, 0)
    det = obs.mean(0); mu_all = np.nanmean(np.where(obs, X, np.nan), 0)

    fig, ax = plt.subplots(2, 2, figsize=(9.6, 7.2))
    fig.subplots_adjust(hspace=0.42, wspace=0.26)

    a = ax[0, 0]
    ok = np.isfinite(mu_l) & np.isfinite(sd_l) & (mu_l > 0) & (sd_l > 0)
    a.scatter(mu_l[ok], sd_l[ok] ** 2, s=3, c=S1, alpha=0.25, linewidths=0)
    g = np.logspace(np.log10(np.nanpercentile(mu_l[ok], 1)), np.log10(np.nanpercentile(mu_l[ok], 99)), 50)
    k2 = np.nanmedian(sd_l[ok] ** 2 / mu_l[ok] ** 2)
    a.plot(g, k2 * g ** 2, color=INK, lw=2, label="var ∝ mean²  (log-normal)")
    a.plot(g, g, color=S2, lw=2, ls="--", label="var = mean  (Poisson)")
    a.set_xscale("log"); a.set_yscale("log")
    a.set_xlabel("mean intensity (linear scale)"); a.set_ylabel("variance")
    a.set_title("a  Variance grows as mean², not as mean")
    a.legend(loc="upper left")
    a.text(0.97, 0.05, "fitted slope 2.01", transform=a.transAxes, ha="right",
           color=INK, fontsize=8.5, fontweight="bold")

    a = ax[0, 1]
    a.scatter(mu, sd, s=3, c=S1, alpha=0.25, linewidths=0)
    a.axhline(np.median(sd), color=INK, lw=2)
    a.set_xlabel("mean log2 intensity"); a.set_ylabel("SD of log2 intensity")
    a.set_title("b  After the log, mean and spread decouple")
    a.text(0.97, 0.93, "Spearman −0.17\nmedian SD 0.90", transform=a.transAxes, ha="right",
           va="top", color=INK, fontsize=8.5)

    a = ax[1, 0]
    m = np.isfinite(mu_all)
    a.scatter(mu_all[m], det[m], s=3, c=S3, alpha=0.25, linewidths=0)
    bins = np.linspace(np.nanpercentile(mu_all[m], 1), np.nanpercentile(mu_all[m], 99), 22)
    bi = np.digitize(mu_all[m], bins)
    bx = [np.nanmean(mu_all[m][bi == i]) for i in range(1, len(bins))]
    by = [np.nanmean(det[m][bi == i]) for i in range(1, len(bins))]
    a.plot(bx, by, color=INK, lw=2.2, marker="o", ms=4)
    a.set_xlabel("mean log2 intensity"); a.set_ylabel("fraction of lines detected")
    a.set_title("c  Missingness tracks abundance (MNAR)")
    a.text(0.03, 0.93, "Spearman 0.72\nlogit slope 2.24 / SD", transform=a.transAxes,
           va="top", color=INK, fontsize=8.5)
    a.set_ylim(0, 1.02)

    a = ax[1, 1]
    from scipy import stats as st
    ku = np.array([st.kurtosis(X[obs[:, j], j]) for j in np.where(keep)[0]])
    a.hist(np.clip(ku, -2, 8), bins=60, color=S1, alpha=0.85, edgecolor="white", linewidth=0.3)
    a.axvline(0, color=INK, lw=2)
    a.annotate("Gaussian", xy=(0, 0.88), xycoords=("data", "axes fraction"),
               xytext=(-14, 0), textcoords="offset points", rotation=90, va="center",
               ha="center", color=INK, fontsize=8.5)
    a.set_xlabel("excess kurtosis per protein"); a.set_ylabel("proteins")
    a.set_title("d  Tails are heavier than Gaussian")
    a.text(0.97, 0.93, f"median {np.median(ku):.2f}\n{(ku>1).mean()*100:.0f}% above 1",
           transform=a.transAxes, ha="right", va="top", color=INK, fontsize=8.5)

    fig.suptitle("ProCan protein intensities are log-normal with abundance-dependent dropout,  "
                 "948 lines × 8,453 proteins", fontsize=10.5, fontweight="bold", color=INK, y=0.97)
    save(fig, "fig1_distribution.png")


# ---------------------------------------------------------------- Fig 2/3: models
def load_results():
    rows = []
    for d in ("out/s2v2", "out/s3v3", "out/s4v4"):
        for f in sorted(glob.glob(f"{PROJ}/{d}/*_result.json")):
            try:
                r = json.load(open(f))["result"]
            except Exception:
                continue
            rows.append(dict(name=os.path.basename(f).replace("_result.json", ""), family=d,
                             lik=r["config"]["likelihood"], det=r["config"]["detection"],
                             lat=r["config"]["latent"], lam=r["config"].get("lam_det"),
                             mcar_r=r.get("mcar_pearson"), mcar_rmse=r.get("mcar_rmse"),
                             pp=r.get("mcar_per_protein_r_median"),
                             mnar_bias=r.get("mnar_bias"), mcar_bias=r.get("mcar_bias"),
                             ll=r.get("mcar_loglik"), auc=r.get("detection_auc")))
    return pd.DataFrame(rows)


def fig2(df):
    pick = [("pca", "PCA rank-32"), ("nb", "NB VAE (count model)"),
            ("gauss", "Gaussian VAE"), ("t", "Student-t VAE"),
            ("free_g_lat128", "free-latent Gaussian"), ("free_t_lat128", "free-latent Student-t"),
            ("free_tdet_lat64", "free-latent t + detection")]
    sub = [df[df.name == k].iloc[0] for k, _ in pick if (df.name == k).any()]
    labs = [l for k, l in pick if (df.name == k).any()]
    # colour marks the likelihood family, so the same family keeps its hue across rows
    cols = [GREY, "#ec4647", S4, S1, S4, S1, S2]

    fig, ax = plt.subplots(1, 3, figsize=(11.0, 3.8))
    y = np.arange(len(labs))[::-1]
    for a, key, ttl, xlab in (
            (ax[0], "mcar_r", "a  Held-out imputation (MCAR)", "Pearson r"),
            (ax[1], "ll", "b  Held-out log density", "log density per entry"),
            (ax[2], "mnar_bias", "c  Bias on low-abundance (MNAR) entries", "mean prediction − truth")):
        v = np.array([s_[key] if s_[key] is not None and np.isfinite(s_[key]) else np.nan
                      for s_ in sub], float)
        fin = np.isfinite(v)
        if key == "ll":
            # no meaningful zero for a log density: show position, not length
            a.hlines(y[fin], v[fin].min() - 0.02, v[fin], color="#e8e8e8", lw=1.6, zorder=1)
            a.scatter(v[fin], y[fin], s=80, c=[cols[i] for i in np.where(fin)[0]],
                      edgecolor="white", linewidth=1.3, zorder=3)
            a.set_xlim(v[fin].min() - 0.035, v[fin].max() + 0.045)
        else:
            a.barh(y, np.nan_to_num(v), color=cols[:len(labs)], height=0.6,
                   edgecolor="white", linewidth=1.4)
        a.set_yticks(y); a.set_yticklabels(labs if a is ax[0] else [""] * len(labs))
        a.set_xlabel(xlab); a.set_title(ttl, loc="left")
        rng_ = (np.nanmax(v) - np.nanmin(v)) or 1.0
        for yy, vv in zip(y, v):
            if np.isfinite(vv):
                left = key == "mnar_bias" and vv < 0
                a.text(vv - rng_ * 0.035 if left else vv + rng_ * 0.035, yy, f"{vv:.3f}",
                       va="center", ha="right" if left else "left", fontsize=8, color=INK)
        a.grid(axis="y", visible=False)
        if key == "mnar_bias":
            a.axvline(0, color=INK, lw=1.4); a.set_xlim(-0.13, 0.37)
        if key == "mcar_r":
            a.set_xlim(0, 0.72)
    fig.suptitle("The likelihood the data asks for wins: counts lose, heavy tails help, "
                 "and the detection model removes the low-abundance bias",
                 fontsize=10.5, fontweight="bold", color=INK, y=1.05)
    fig.text(0.5, -0.07, "Colour marks the likelihood family: grey PCA · red negative binomial · "
             "yellow Gaussian · blue Student-t · orange Student-t with detection model",
             ha="center", fontsize=8, color=INK2)
    save(fig, "fig2_models.png")


def fig3(df):
    d = df[df.family == "out/s4v4"].copy()
    d = d[d.lat == 64]
    if d.empty:
        return
    fig, a = plt.subplots(figsize=(5.4, 4.0))
    has = d.det == "selfmask"
    a.scatter(d.loc[~has, "mcar_bias"], d.loc[~has, "mnar_bias"], s=70, c=GREY,
              label="no detection model", edgecolor="white", linewidth=1.2, zorder=3)
    a.scatter(d.loc[has, "mcar_bias"], d.loc[has, "mnar_bias"], s=70, c=S2,
              label="with detection model", edgecolor="white", linewidth=1.2, zorder=3)
    a.axhline(0, color=INK, lw=1.2); a.axvline(0, color=INK, lw=1.2)
    a.set_xlabel("bias on randomly held-out entries (MCAR)")
    a.set_ylabel("bias on low-value held-out entries (MNAR)")
    a.set_title("Only the detection model is unbiased where\nvalues go missing", loc="left")
    a.legend(loc="upper left")
    save(fig, "fig3_mnar_bias.png")


# ---------------------------------------------------------------- Fig 4: decomposition
def fig4():
    p = f"{PROJ}/out/s5c/per_protein_tissue_r2.csv"
    if not os.path.exists(p):
        p = f"{PROJ}/out/s5b/per_protein_tissue_r2.csv"
    if not os.path.exists(p):
        print("skip fig4"); return
    df = pd.read_csv(p)
    lf = f"{PROJ}/out/s7/leakfree_r2.csv"
    if os.path.exists(lf):
        df = df.merge(pd.read_csv(lf)[["protein", "tissue", "prot_latent_leakfree"]],
                      on=["protein", "tissue"], how="left")
    arms = [("own_rna", "own\ntranscript", S1), ("own_rna_state", "own tx\n+ RNA state", S4),
            ("rna_latent", "RNA state\n(scVI)", S3),
            ("prot_latent_from_rna", "protein state\nfrom RNA", S5),
            ("prot_latent_leakfree", "protein state,\nprotein held out", S2),
            ("prot_latent", "protein state,\nself-informed", GREY)]
    arms = [a for a in arms if a[0] in df.columns]
    d = df.dropna(subset=[a for a, _, _ in arms])
    fig, ax = plt.subplots(1, 2, figsize=(12.4, 4.6))
    fig.subplots_adjust(wspace=0.42)

    a = ax[0]
    for i, (k, lab, c) in enumerate(arms):
        v = np.clip(d[k], -1, 1)
        parts = a.violinplot(v, positions=[i], widths=0.75, showextrema=False)
        for b in parts["bodies"]:
            b.set_facecolor(c); b.set_alpha(0.55); b.set_edgecolor("white"); b.set_linewidth(1.2)
        m = float(np.median(d[k]))
        a.plot([i - 0.3, i + 0.3], [m, m], color=INK, lw=2.2, zorder=4)
        a.text(i, 1.02, f"{m:+.3f}", ha="center", fontsize=8.5, color=INK, fontweight="bold")
    a.axhline(0, color=INK, lw=1.3)
    a.set_xticks(range(len(arms)))
    a.set_xticklabels([l for _, l, _ in arms], fontsize=7.0, rotation=28, ha="right")
    a.set_ylabel("R² within a held-out lineage"); a.set_ylim(-1.05, 1.12)
    a.set_title("a  Per protein and held-out lineage", loc="left")
    a.grid(axis="x", visible=False)

    a = ax[1]
    per_t = d.groupby("tissue")[[k for k, _, _ in arms]].median().sort_values("prot_latent")
    y = np.arange(len(per_t))
    for k, lab, c in arms:
        if k in ("own_rna_state", "prot_latent_from_rna", "prot_latent"):
            continue
        a.scatter(np.clip(per_t[k], -0.35, None), y, s=46, c=c, label=lab.replace("\n", " "),
                  edgecolor="white", linewidth=1.1, zorder=3, clip_on=False)
    a.axvline(0, color=INK, lw=1.3)
    a.set_yticks(y); a.set_yticklabels(per_t.index, fontsize=7.4)
    a.set_xlim(-0.37, 0.45)
    a.set_xlabel("median R² within the held-out lineage")
    a.set_title("b  Every lineage tells the same story", loc="left")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=7.8)
    a.grid(axis="y", visible=False)
    a.annotate("−0.80, clipped", xy=(-0.355, list(per_t.index).index("Pancreas")),
               xytext=(6, 7), textcoords="offset points", fontsize=6.8, color=INK2)
    fig.text(0.07, -0.13, "Grey bar is not a valid predictor: that embedding was fitted using "
             "the target protein itself.", fontsize=7.4, color=INK2, ha="left")
    fig.suptitle("Inside a held-out lineage no RNA predictor beats the lineage mean; a protein "
                 "state barely does, once its own protein is held out",
                 fontsize=10.5, fontweight="bold", color=INK, y=1.03)
    save(fig, "fig4_decomposition.png")


# ---------------------------------------------------------------- Fig 5: mapping
def fig5():
    p = f"{PROJ}/out/s4b/s4_report.json"
    if not os.path.exists(p):
        p = f"{PROJ}/out/s4/s4_report.json"
    if not os.path.exists(p):
        print("skip fig5"); return
    r = json.load(open(p))
    pf = pd.DataFrame(r["mapping"]["ridge"]["per_fold"]).set_index("tissue")
    pm = pd.DataFrame(r["mapping"]["mlp"]["per_fold"]).set_index("tissue")
    pf = pf.sort_values("r2_within_tissue")
    y = np.arange(len(pf))
    fig, ax = plt.subplots(1, 2, figsize=(10.2, 4.2))
    a = ax[0]
    a.scatter(pf.r2_within_tissue, y, s=46, c=S1, label="ridge", edgecolor="white",
              linewidth=1.1, zorder=3)
    a.scatter(pm.loc[pf.index].r2_within_tissue, y, s=46, c=S2, label="MLP",
              edgecolor="white", linewidth=1.1, zorder=3)
    a.axvline(0, color=INK, lw=1.3)
    a.set_yticks(y); a.set_yticklabels(pf.index, fontsize=7.6)
    a.set_xlabel("R² of the protein embedding, within the held-out lineage")
    a.set_title("a  RNA → protein embedding, lineage held out", loc="left")
    a.legend(loc="lower right"); a.grid(axis="y", visible=False)

    a = ax[1]
    labs = ["random split\n(lineages mixed)", "lineage held out,\nscored vs global mean",
            "lineage held out,\nscored within lineage"]
    vals = [r["mapping"]["random_split_r2"], r["mapping"]["mlp"]["median_r2_global_ref"],
            r["mapping"]["mlp"]["median_r2_within_tissue"]]
    x = np.arange(3)
    a.bar(x, vals, color=[GREY, S4, S1], width=0.6, edgecolor="white", linewidth=1.4)
    for xx, vv in zip(x, vals):
        a.text(xx, vv + (0.012 if vv >= 0 else -0.012), f"{vv:+.3f}", ha="center",
               va="bottom" if vv >= 0 else "top", fontsize=9, color=INK, fontweight="bold")
    a.axhline(0, color=INK, lw=1.3)
    a.set_xticks(x); a.set_xticklabels(labs, fontsize=8)
    a.set_ylabel("R²"); a.set_ylim(min(0, min(vals)) - 0.055, max(vals) * 1.22)
    a.set_title("b  Most of the apparent mapping is lineage identity", loc="left")
    a.grid(axis="x", visible=False)
    save(fig, "fig5_mapping.png")


# ---------------------------------------------------------------- Fig 6: who sits in the gap
def fig6():
    p = f"{PROJ}/out/s6lf/per_protein_gap.csv"
    if not os.path.exists(p):
        p = f"{PROJ}/out/s6/per_protein_gap.csv"
    if not os.path.exists(p):
        print("skip fig6"); return
    d = pd.read_csv(p)
    # members of large obligate complexes: ribosome, proteasome, chaperonin, prefoldin, eIF3
    cplx = d.protein.str.match(r"^(RPS|RPL|MRPS|MRPL)\d|^PSM[ABCDEG]|^CCT\d|^PFDN|^EIF3",
                               na=False)
    ribo = cplx
    fig, ax = plt.subplots(1, 3, figsize=(12.2, 3.8))
    fig.subplots_adjust(wspace=0.34)

    a = ax[0]
    a.hist(d.loc[~ribo, "gap"], bins=60, color=GREY, alpha=0.9, label=f"other ({(~ribo).sum():,})",
           edgecolor="white", linewidth=0.3)
    a.hist(d.loc[ribo, "gap"], bins=60, color=S2, alpha=0.95,
           label=f"large complexes ({ribo.sum()})", edgecolor="white", linewidth=0.3)
    a.axvline(0, color=INK, lw=1.3)
    a.set_xlabel("R²(protein state) −\nR²(best RNA arm)"); a.set_ylabel("proteins")
    a.set_title("a  Complex subunits sit at the top", loc="left"); a.legend(loc="upper right")
    a.text(0.97, 0.62, f"median gap\nin complexes {d.loc[ribo,'gap'].median():.2f}\n"
           f"other {d.loc[~ribo,'gap'].median():.2f}", transform=a.transAxes, ha="right",
           va="top", fontsize=8.2, color=INK)

    a = ax[1]
    q = pd.qcut(d.string_degree.rank(method="first"), 8, labels=False)
    g = d.groupby(q).agg(x=("string_degree", "median"), y=("gap", "median"))
    a.plot(g.x, g.y, color=S1, lw=2.2, marker="o", ms=6, markeredgecolor="white", markeredgewidth=1.2)
    a.set_xlabel("physical partners in STRING\n(also measured here)")
    a.set_ylabel("median gap"); a.set_xscale("symlog")
    a.set_title("b  More partners, bigger gap", loc="left")
    a.text(0.03, 0.93, "Spearman 0.33\npartial 0.30 given\nabundance + detection",
           transform=a.transAxes, va="top", fontsize=8.2, color=INK)

    a = ax[2]
    q2 = pd.qcut(d.detection.rank(method="first"), 8, labels=False)
    g2 = d.groupby(q2).agg(x=("detection", "median"), y=("gap", "median"))
    a.plot(g2.x, g2.y, color=S3, lw=2.2, marker="o", ms=6, markeredgecolor="white", markeredgewidth=1.2)
    a.set_xlabel("fraction of lines where\nthe protein is detected")
    a.set_ylabel("median gap")
    a.set_title("c  …but also with how well it is measured", loc="left")
    a.text(0.03, 0.93, "Spearman 0.40", transform=a.transAxes, va="top", fontsize=8.2, color=INK)
    fig.suptitle("What a protein state reaches and RNA does not is concentrated in large "
                 "obligate complexes — and in well-measured proteins",
                 fontsize=10.5, fontweight="bold", color=INK, y=1.04)
    save(fig, "fig6_gap.png")


# ---------------------------------------------------------------- Fig 7: cross-platform
def fig7():
    p = f"{PROJ}/out/s11/s11_report.json"
    if not os.path.exists(p):
        print("skip fig7"); return
    r = json.load(open(p))
    c = f"{PROJ}/out/s9/cross_platform_ceiling.csv"
    fig, ax = plt.subplots(1, 3, figsize=(11.8, 3.9))
    fig.subplots_adjust(wspace=0.36)

    a = ax[0]
    if os.path.exists(c):
        ce = pd.read_csv(c)
        a.hist(ce.cross_platform_r, bins=50, color=S1, edgecolor="white", linewidth=0.3)
        a.axvline(ce.cross_platform_r.median(), color=INK, lw=2)
        a.set_xlabel("ProCan vs CCLE correlation, per protein")
        a.set_ylabel("proteins")
        a.set_title("a  How reproducible is a protein at all?", loc="left")
        a.text(0.03, 0.95, f"median r {ce.cross_platform_r.median():.2f}\n"
               f"→ ceiling R² ≈ {max(ce.cross_platform_r.median(),0)**2:.2f}\n"
               f"{(ce.cross_platform_r<0.3).mean()*100:.0f}% below r = 0.3",
               transform=a.transAxes, va="top", fontsize=8.2, color=INK)

    groups = [("all proteins", r["median"]), ("reproducible\n(r > 0.4)", r["reproducible_only"]),
              ("large obligate\ncomplexes", r["complex_only"])]
    arms = [("shuffled_procan", "shuffled null", GREY), ("cross_platform", "state from CCLE", S3),
            ("within_procan", "state from ProCan", S2)]
    a = ax[1]
    w = 0.26
    xs = np.arange(len(groups))
    for i, (k, lab, col) in enumerate(arms):
        v = [g[1][k] for g in groups]
        a.bar(xs + (i - 1) * w, v, width=w * 0.92, color=col, label=lab,
              edgecolor="white", linewidth=1.2)
        for x, vv in zip(xs + (i - 1) * w, v):
            a.text(x, vv + (0.014 if vv >= 0 else -0.014), f"{vv:+.2f}", ha="center",
                   va="bottom" if vv >= 0 else "top", fontsize=7.2, color=INK, rotation=90)
    a.axhline(0, color=INK, lw=1.3)
    a.set_xticks(xs); a.set_xticklabels([g[0] for g in groups], fontsize=8)
    a.set_ylabel("median R² within held-out lineage")
    a.set_title("b  Same 292 lines, same folds", loc="left")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=3, fontsize=7.6)
    a.grid(axis="x", visible=False)
    a.set_ylim(-0.26, 0.45)

    a = ax[2]
    fp = r["frac_positive"]
    v = [fp[k] for k, _, _ in arms]
    a.barh(np.arange(3), v, color=[c for _, _, c in arms], height=0.6,
           edgecolor="white", linewidth=1.3)
    for i, (vv, lab) in enumerate(zip(v, [l for _, l, _ in arms])):
        a.text(vv + 0.014, i, f"{vv*100:.0f}%   {lab}", va="center", fontsize=8.2, color=INK)
    a.set_yticks(np.arange(3)); a.set_yticklabels([""] * 3)
    a.set_xlabel("share of protein × lineage pairs with R² > 0")
    a.set_title("c  Information, but much less", loc="left")
    a.grid(axis="y", visible=False); a.set_xlim(0, 0.62)
    fig.suptitle("The protein-state signal is mostly within-run: it beats a shuffled null "
                 "across platforms, but far less than within one",
                 fontsize=10.5, fontweight="bold", color=INK, y=1.03)
    save(fig, "fig7_crossplatform.png")


if __name__ == "__main__":
    which = sys.argv[3] if len(sys.argv) > 3 else "all"
    df = load_results()
    if which in ("all", "1"): fig1()
    if which in ("all", "2"): fig2(df); fig3(df)
    if which in ("all", "4"): fig4()
    if which in ("all", "5"): fig5()
    if which in ("all", "6"): fig6()
    if which in ("all", "7"): fig7()
