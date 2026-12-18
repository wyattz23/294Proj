"""Figures for the overnight round: fig14 (what reproduces, main text), fig15 (tissue transfer, anchors, calibration)."""
import json, os, re
import numpy as np, pandas as pd
src = open("/scratch/users/xiangz/294Proj/src/figures4.py").read(); exec(src[:src.index("z = np.load(")])      # shared style
J = lambda p: json.load(open(f"{ROOT}/out/{p}"))
def box(a, y, v, c):
    q = np.nanquantile(v, [.1, .25, .5, .75, .9]); a.plot([q[0], q[4]], [y, y], color=c, lw=1, solid_capstyle="round"); a.plot([q[1], q[3]], [y, y], color=c, lw=6, solid_capstyle="butt", alpha=.55); a.plot(q[2], y, "o", color=c, ms=6, mec="white", mew=1); a.annotate(f"{q[2]:.2f}", (q[2], y), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7, color=INK)

# ================================================================== fig14
B = pd.read_csv(f"{ROOT}/out/s27/budget.csv"); P = pd.read_csv(f"{ROOT}/out/s21/per_protein_reliability.csv")[["protein", "rna_rel"]]; B = B.merge(P, on="protein", how="left"); sl = f"{ROOT}/out/s27/rna_within.csv"
if os.path.exists(sl): B = B.drop(columns="rna_rel").merge(pd.read_csv(sl), on="protein", how="left")      # within-tissue, like the protein rows
S = J("s22/s22_report.json"); K = J("s22b/s22b_report.json"); V = J("s27/s27_report.json")
fig, ax = plt.subplots(1, 3, figsize=(7.6, 2.75), gridspec_kw=dict(width_ratios=[1, 1.05, 1], wspace=.62))
a = ax[0]
for y, (lab, col, c) in enumerate([("mRNA,\ntwo labs", "rna_rel", C[1]), ("protein,\ntwo run sets", "ms_rel", C[0]), ("protein,\ntwo labs", "r_cross_lab", C[0]), ("protein minus\nmRNA, two labs", "r_resid_cross_lab", C[0])][::-1]): box(a, y, B[col], c)
a.set_yticks(range(4)); a.set_yticklabels(["protein minus\nmRNA, two labs", "protein,\ntwo labs", "protein,\ntwo run sets", "mRNA,\ntwo labs"]); a.set_ylim(-.5, 3.6); a.set_xlim(-.1, 1.02); a.set_xlabel("agreement across lines ($r$)"); a.set_title("a  What reproduces", loc="left"); bare(a, "x")
a = ax[1]; L = S["ladder_procan"]; M = K["ceiling_procan_matched"]; rungs = [("mRNA", "rna", None), ("same runs", "same", None), ("other runs", "other", "self_other_runs"), ("other lab", "xlab", "self_xlab")]
for i, (lab, k, sf) in enumerate(rungs):
    g = L[k]; a.plot([i+.24, i+.24], [g["null_min"]-.0008, g["null_max"]+.0008], color=MUTED, lw=5, alpha=.45, solid_capstyle="butt"); a.plot([i, i], g["ci"], color=C[0], lw=1.2); a.plot(i, g["gain"], "o", color=C[0], ms=6, mec="white", mew=1)
    a.annotate(f"{g['gain']:+.3f}".replace("-0.000", "0.000").replace("-", "−"), (i, max(g["gain"], g["ci"][1])), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=7)
a.set_xticks(range(4)); a.set_xticklabels([r[0].replace(" ", "\n") for r in rungs]); a.set_ylabel("gain in within-tissue $R^2$"); a.set_xlim(-.45, 3.5); a.set_ylim(-.012, .215); a.set_title("b  Partners measured in…", loc="left"); bare(a); a.plot([], [], "o", color=C[0], ms=5, label="CORUM partners"); a.plot([], [], color=MUTED, lw=5, alpha=.45, label="rewired partners"); a.legend(loc="upper left", handlelength=1, borderaxespad=0)
a = ax[2]; parts = [("ms_noise", "MS noise", "#b9b9c3"), ("rna", "mRNA", C[1]), ("stable", "not mRNA,\nboth labs", C[0]), ("lab_specific", "not mRNA,\none lab only", "#a9c9f4")]
for x, (g, lab) in enumerate([("corum", "complex\nsubunits"), ("other", "other\nproteins")]):
    b = 0
    for k, n, c in parts:
        v = V[g][k]["mean"]; a.bar(x, v, bottom=b, color=c, width=.62, edgecolor="white", lw=1.2); a.text(x, b+v/2, f"{100*v:.0f}%", ha="center", va="center", fontsize=7, color="white" if c in C[:2] else INK)
        if x == 1: a.annotate(n, (1.36, b+v/2), fontsize=7, va="center", color=INK, annotation_clip=False)
        b += v
a.set_xticks([0, 1]); a.set_xticklabels(["complex\nsubunits", "other\nproteins"]); a.set_xlim(-.45, 1.4); a.set_ylim(0, 1); a.set_yticks([0, .5, 1]); a.set_yticklabels(["0", "50%", "100%"]); a.set_title("c  Within-tissue variance", loc="left"); bare(a)
fig.savefig(f"{FIG}/fig14_reproduces.png"); plt.close(fig); print("fig14")

# ================================================================== fig15
if os.path.exists(f"{ROOT}/out/s24/null_replication_new_lines.npz"):
    fig, ax = plt.subplots(2, 2, figsize=(7.6, 5.9)); fig.subplots_adjust(hspace=.62, wspace=.36)
    a = ax[0, 0]; z = np.load(f"{ROOT}/out/s24/null_replication_new_lines.npz"); a.hist(z["random"][:, 0], bins=25, color=MUTED, alpha=.6, lw=0); top = a.get_ylim()[1]; a.axvline(z["sclc"][0], color=C[0], lw=2); a.axvline(np.median(z["nsclc"][:, 0]), color=C[1], lw=2)
    a.annotate(f"remove 34 small-cell\nlung lines: {z['sclc'][0]:+.3f}", (z["sclc"][0], top*.9), xytext=(-5, 0), textcoords="offset points", ha="right", va="top", fontsize=7); a.annotate("200 random\nremovals", (np.median(z["random"][:, 0]), top*.55), xytext=(22, 0), textcoords="offset points", fontsize=7, color=MUTED); a.set_xlabel("$R^2$ lost on 11 new neuroblastoma lines"); a.set_ylabel("removals"); a.set_title("a  Neuroblastoma replication", loc="left"); bare(a)
    a = ax[0, 1]; W = pd.read_csv(f"{ROOT}/out/s24/A_to_B_r.csv", index_col=0); o = np.argsort(-W.mean(0).to_numpy()); oo = np.argsort(-W.mean(1).to_numpy()); w = W.to_numpy()[np.ix_(oo, o)]; from matplotlib.colors import LinearSegmentedColormap as LC; im = a.imshow(w, cmap=LC.from_list("b", ["#f3f7fd", C[0], "#0c2f5e"]), vmin=0, aspect="auto"); sh = lambda t: {"Haematopoietic and Lymphoid": "Blood", "Central Nervous System": "CNS", "Peripheral Nervous System": "PNS", "Large Intestine": "Large int."}.get(t, t); a.set_xticks(range(len(o))); a.set_xticklabels([sh(W.columns[i]) for i in o], rotation=90, fontsize=5.5); a.set_yticks(range(len(oo))); a.set_yticklabels([sh(W.index[i]) for i in oo], fontsize=5.5); a.grid(False); a.set_xlabel("tested on"); a.set_ylabel("trained on (15 lines each)"); a.set_title("b  Tissue-to-tissue $r$", loc="left"); cb = fig.colorbar(im, ax=a, fraction=.045, pad=.02); cb.ax.tick_params(labelsize=6); cb.outline.set_visible(False)
    a = ax[1, 0]; D = pd.read_csv(f"{ROOT}/out/s25/summary.csv")
    for pf, c, lab in (("ProCan", C[0], "ProCan"), ("CCLE", C[1], "CCLE, not refitted")):
        d = D[(D.platform == pf) & (D.arm == "random") & (D.K <= 250)].sort_values("K"); g = D[(D.platform == pf) & (D.arm == "greedy") & (D.K <= 250)].sort_values("K"); r0, al = (float(D[(D.platform == pf) & (D.arm == k)].r2.iloc[0]) for k in ("rna", "all")); xs = np.arange(len(d))+1; a.plot(np.r_[0, xs], np.r_[r0, d.r2], "-o", color=c, lw=2, ms=5, mec="white", mew=.8); a.plot(np.r_[0, xs], np.r_[r0, g.r2], "--", color=c, lw=1.2); a.plot(len(d)+1, al, "D", color=c, ms=6, mec="white", mew=.8); a.annotate(lab, (len(d)+1, al), xytext=(-2, 7 if pf == "ProCan" else -16), textcoords="offset points", fontsize=6.5, ha="right", va="bottom" if pf == "ProCan" else "top", annotation_clip=False)
    a.set_xticks(range(len(d)+2)); a.set_xticklabels(["mRNA\nonly"]+[str(k) for k in d.K]+["all"]); a.set_xlabel("anchor proteins measured, plus mRNA"); a.set_ylabel("within-tissue $R^2$"); a.set_title("c  Anchor proteins", loc="left"); bare(a); a.plot([], [], "-", color=INK, lw=2, label="random panel"); a.plot([], [], "--", color=INK, lw=1.2, label="optimised panel"); a.legend(loc="lower right", fontsize=6.3, handletextpad=.4, labelspacing=.25, borderaxespad=.2)
    a = ax[1, 1]; Q = pd.read_csv(f"{ROOT}/out/s26/calibration.csv"); Q = Q[Q.model == "free_t"]; dm = [("new line", "new line"), ("L2_Lung", "lung\nheld out"), ("L2_Haematopoietic_and_Lymphoid", "blood\nheld out"), ("L3_new_platform_recentred", "new\nplatform")]
    for c, meth, k, lab, dx in ((MUTED, "nominal", 0, "as fitted", -.2), (C[0], "conformal, ProCan lines", None, "recalibrated on ProCan lines", 0), (C[2], "conformal, target lines", 5, "recalibrated on 5 target lines", .2)):
        for i, (d, _) in enumerate(dm):
            q = Q[(Q.domain == d) & (Q.method == meth) & ((Q.k == k) if k is not None else True)]
            if len(q): a.plot(i+dx, q.coverage.iloc[0], "o", color=c, ms=7, mec="white", mew=1, label=lab if i == 1 else None); a.annotate(f"{q.coverage.iloc[0]:.2f}", (i+dx, q.coverage.iloc[0]), xytext=(0, -11), textcoords="offset points", ha="center", fontsize=6)
    a.axhline(.9, color=INK, lw=.8, ls=(0, (4, 3))); a.set_xticks(range(4)); a.set_xticklabels([d[1] for d in dm]); a.set_xlim(-.5, 3.5); a.set_ylim(.28, 1.06); a.set_yticks([.4, .6, .8, 1]); a.set_ylabel("coverage of 90% intervals"); a.set_title("d  Interval calibration", loc="left"); a.legend(loc="lower left", ncol=1, fontsize=6.3, handletextpad=.2, labelspacing=.25, borderaxespad=0); bare(a)
    fig.savefig(f"{FIG}/fig15_extend.png"); plt.close(fig); print("fig15")

# ================================================================== fig16: single-column summary for the main text
plt.rcParams.update({"font.size": 7})
fig, ax = plt.subplots(2, 1, figsize=(3.25, 2.8), gridspec_kw=dict(hspace=.66, height_ratios=[1, 1.05]))
a = ax[0]
for y, (lab, col, c) in enumerate([("mRNA, two labs", "rna_rel", C[1]), ("protein, two run sets", "ms_rel", C[0]), ("protein, two labs", "r_cross_lab", C[0]), ("protein minus mRNA,\ntwo labs", "r_resid_cross_lab", C[0])][::-1]):
    box(a, y, B[col], c)
a.set_yticks(range(4)); a.set_yticklabels(["protein minus mRNA,\ntwo labs", "protein, two labs", "protein, two run sets", "mRNA, two labs"], fontsize=6.4)
a.set_ylim(-.6, 3.7); a.set_xlim(-.05, 1.02); a.set_xlabel("agreement across lines ($r$)", fontsize=6.6); a.set_title("a  What reproduces", loc="left", fontsize=7.5); bare(a, "x"); a.tick_params(labelsize=6.4)
a = ax[1]
for i, (lab, k, sf) in enumerate(rungs):
    g = L[k]; a.plot([i+.22, i+.22], [g["null_min"]-.0008, g["null_max"]+.0008], color=MUTED, lw=4.5, alpha=.45, solid_capstyle="butt"); a.plot([i, i], g["ci"], color=C[0], lw=1.2); a.plot(i, g["gain"], "o", color=C[0], ms=5, mec="white", mew=1)
    a.annotate(f"{g['gain']:+.3f}".replace("-0.000", "0.000").replace("-", "−"), (i, max(g["gain"], g["ci"][1])), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=6.4)
a.set_xticks(range(4)); a.set_xticklabels([r[0].replace(" ", "\n") for r in rungs], fontsize=6.4); a.set_ylabel("gain in within-tissue $R^2$", fontsize=6.6); a.set_xlim(-.5, 3.5); a.set_ylim(-.012, .225)
a.set_title("b  Adding a protein's CORUM partners", loc="left", fontsize=7.5); bare(a); a.tick_params(labelsize=6.4)
a.plot([], [], "o", color=C[0], ms=4, label="partners"); a.plot([], [], color=MUTED, lw=4.5, alpha=.45, label="rewired null")
a.legend(loc="upper left", handlelength=1, borderaxespad=0, fontsize=6.3, labelspacing=.2)
fig.savefig(f"{FIG}/fig16_summary.png"); plt.close(fig); print("fig16")
