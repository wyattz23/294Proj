"""Tables for the appendix sections added in round 5 (reliability, ladder, budget,
slopes, tissue transfer, anchors, calibration, screened transcripts, proposal map).
Imports the helpers from mktables so formatting stays identical."""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mktables import R, num, pval, table  # noqa: E402  (mktables also rewrites its own tables)

J = lambda p: json.load(open(f"{R}/{p}"))

# ------------------------------------------------------------------ rel
s21 = J("out/s21/s21_report.json")
e, b, d = s21["E_disattenuation"], s21["B_protein"], s21["D_same_lab"]
rows = [f"raw per-protein $r$ & --- & {num(e['r'])} \\\\",
        f"$\\div$ MS reliability & replicate runs & {num(e['r_ms'])} \\\\",
        f"$\\div$ MS and mRNA reliability & $+$ two RNA releases & {num(e['r_ms_rna'])} \\\\",
        f"$\\div$ cross-platform coefficient & two platforms & {num(e['r_plat'])} \\\\",
        f"$\\div$ all of the above & all three & {num(e['r_all'])} \\\\",
        "\\addlinespace",
        f"MS split-half, per protein & runs within a line & {num(b['split_half_r']['median'])} \\\\",
        f"MS reliability of released means & Spearman--Brown & {num(b['line_mean_reliability']['median'])} \\\\",
        f"mRNA, Sanger vs.\\ Broad & $155$ lines & {num(s21['A_rna']['cross_lab_r']['median'])} \\\\",
        f"mRNA, same data two pipelines & control & {num(s21['A_rna']['pipeline_only_r']['median'])} \\\\",
        f"ProCan vs.\\ CCLE protein & $292$ lines & {num(b['matched']['cross_platform'])} \\\\"]
table("rel", "llr", "Quantity & Source & Median \\\\", rows,
      f"Measured reliabilities and the disattenuation ladder. The upper block corrects the "
      f"per-protein mRNA--protein correlation by successively more of what the replicate runs and "
      f"the two RNA releases measure (${{n = {e['n']:,}}}$ proteins); "
      f"{100*e['frac_r_all_gt1']:.1f}\\% of the fully corrected values exceed $1$, so the last rung "
      f"is an over-correction and bounds the ladder rather than estimating it. The lower block "
      f"gives the reliabilities themselves. The same-laboratory mRNA advantage for predicting "
      f"ProCan protein is $+{d['ProCan']['paired_diff']:.3f}$ "
      f"$[{d['ProCan']['ci'][0]:.3f}, {d['ProCan']['ci'][1]:.3f}]$.",
      "tab:rel")

# ------------------------------------------------------------------ ladder
s22, s22b = J("out/s22/s22_report.json"), J("out/s22b/s22b_report.json")
def lad(key, panel):
    p = s22[key]; out = []
    for arm, lab in [("rna", "partner mRNA"), ("same", "partner protein, same runs"),
                     ("other", "partner protein, other runs"), ("xlab", "partner protein, other lab")]:
        if arm not in p: continue
        a = p[arm]
        out.append(f"{panel} & {lab} & {num(a['gain'],4)} & "
                   f"[{a['ci'][0]:.4f}, {a['ci'][1]:.4f}] & {num(a['null_max'],4)} & "
                   f"{a['n_null_ge']}/{a['n_null']} \\\\")
    return out
rows = lad("full_923", "all lines") + ["\\addlinespace"] + lad("ladder_procan", "ProCan target") \
     + ["\\addlinespace"] + lad("ladder_ccle", "CCLE target")
s22c = J("out/s29stack/s22_report.json")["twohop_stacked"]
rows += ["\\addlinespace"]
for arm, lab in [("rna2", "partner-of-partner mRNA"), ("same2", "partner-of-partner protein, same runs"),
                 ("other2", "partner-of-partner protein, other runs")]:
    a = s22c[arm]
    rows.append(f"round 2, on top of round 1 & {lab} & {num(a['gain'],4)} & "
                f"[{a['ci'][0]:.4f}, {a['ci'][1]:.4f}] & {num(a['null_max'],4)} & {a['n_null_ge']}/{a['n_null']} \\\\")
m = s22b["ceiling_procan_matched"]
table("ladder", "llrrrr",
      "Panel & Partner message from & gain in $\\R$ & 95\\% CI & null max & null $\\geq$ \\\\", rows,
      f"The partner-message ladder on CORUM complexes. Each row adds the mean message of a "
      f"protein's complex partners to a within-tissue model that already has the protein's own "
      f"transcript, and reports the gain in within-tissue $\\R$. The null is "
      f"degree-preserving rewired graphs; \\emph{{null $\\geq$}} counts how many of them gain at "
      f"least as much. Partner mRNA is indistinguishable from a random graph of the same degree. "
      f"Partner protein is far above the null, and --- the point of the table --- loses only "
      f"{100*(1-m['partners_other']/m['partners_same']):.0f}\\% when the message is read from "
      f"different runs of the same sample, against an order of magnitude when it is read from the "
      f"other laboratory. On the same matched pairs a protein's own re-measurement gains "
      f"{m['self_other_runs']:.3f} in other runs and {m['self_xlab']:.3f} across laboratories, so "
      f"partners recover {100*m['partners_other']/m['self_other_runs']:.0f}\\% and "
      f"{100*m['partners_xlab']/m['self_xlab']:.0f}\\% of a direct measurement respectively. The last block "
      f"adds a second round of message passing --- partners of partners, excluding direct partners --- to a "
      f"base that already contains the first round: it gains a few thousandths, about "
      f"{100*s22c['same2']['gain']/0.1058:.0f}\\% of what round one gains, and the mRNA channel again "
      f"matches its own null.",
      "tab:ladder", sep="4pt", wide=True)

# ------------------------------------------------------------------ budget
s27 = J("out/s27/s27_report.json")
SET = [("all", "all proteins"), ("corum", "CORUM subunits"), ("other", "other proteins"),
       ("well_measured", "well-measured half")]
rows = []
for k, lab in SET:
    if k not in s27: continue
    s = s27[k]
    rows.append(f"{lab} & {s['n']:,} & {100*s['ms_noise']['mean']:.1f} & {100*s['rna']['mean']:.1f} & "
                f"{100*s['stable']['mean']:.1f} & {100*s['lab_specific']['mean']:.1f} & "
                f"{100*s['share_of_lab_invariant_signal_explained_by_rna']:.1f} & "
                f"{100*s['frac_stable_gt_rna']:.1f} \\\\")
table("budget", "lrrrrrrr",
      "Protein set & $n$ & MS noise & mRNA & stable & lab-specific & mRNA share & stable $>$ mRNA \\\\",
      rows,
      "Variance budget for within-tissue protein variation, in per cent of total variance. "
      "\\emph{MS noise} is estimated from replicate runs, \\emph{mRNA} is what the protein's own "
      "transcript explains, \\emph{stable} is lab-invariant signal that mRNA does not explain, and "
      "\\emph{lab-specific} is variation reproducible within one laboratory that the other does not "
      "see. \\emph{mRNA share} is mRNA as a fraction of all lab-invariant signal; the last column is "
      "the fraction of proteins whose stable share exceeds their mRNA share. The split assumes the "
      f"two platforms are equally reliable; the pessimistic alternative puts a floor of "
      f"{100*s27['all']['stable_low']['mean']:.1f}\\% on the stable share.",
      "tab:budget", sep="4pt", wide=True)

# ------------------------------------------------------------------ transfer matrix
s24 = J("out/s24/s24_report.json"); mx = s24["matrix"]
rows = []
for met, lab in [("r", "per-protein $r$"), ("R2", "within-tissue $\\R$"), ("slope", "slope")]:
    m_ = mx[met]
    rows.append(f"{lab} & {num(m_['median'])} & {num(m_['rna_distance']['rho'])} & "
                f"{num(m_['protein_distance']['rho'])} & {num(m_['germ_layer_differs']['rho'])} & "
                f"{pval(m_['germ_layer_differs']['p'])} & "
                + ", ".join(list(m_['best_source'])[:3]) + " \\\\")
rep_ = s24["replication_new_lines"]; att = s24["attempt_cohort_lines"]
table("transfermatrix", "lrrrrrl",
      "Metric & median & $\\rho$ RNA dist. & $\\rho$ prot. dist. & $\\rho$ germ layer & $p$ & best sources \\\\",
      rows,
      f"Size-matched tissue-to-tissue transfer: train on {mx['lines_per_source']} lines of one "
      f"tissue, test on another, {mx['repeats']} repeats over {len(mx['tissues'])} tissues. "
      f"Transfer tracks transcriptome and proteome distance between source and target, not whether "
      f"the tissues share a germ layer. The pre-specified replication is separate: on "
      f"{rep_['n_test']} neuroblastoma lines the earlier analysis never used, removing "
      f"{rep_['n_sclc']} small-cell lung lines costs {rep_['R2']['loss_sclc']:.4f} in $\\R$ against "
      f"{rep_['R2']['loss_random']:.4f} for random removals of the same size "
      f"($p = {rep_['R2']['p']:.3f}$), with a non-small-cell control at "
      f"{rep_['R2']['loss_nsclc']:.4f}; on the earlier cohort the excess is "
      f"{att['R2']['excess']:.4f}.",
      "tab:transfermatrix", sep="4pt", wide=True)

# ------------------------------------------------------------------ anchors
an = pd.read_csv(f"{R}/out/s25/summary.csv"); ctl = pd.read_csv(f"{R}/out/s25/anchor_controls_summary.csv")
rows = []
for K in [0, 25, 100, 250, 1000]:
    pr = an[(an.platform == "ProCan") & (an.K == K)]
    g = pr[pr.arm == "greedy"].r2.values; rn = pr[pr.arm == "random"].r2.values
    cc = an[(an.platform == "CCLE") & (an.K == K)]
    cg = cc[cc.arm == "greedy"].r2.values; cr = cc[cc.arm == "random"].r2.values
    if K == 0:
        g = pr[pr.arm == "rna"].r2.values; rn = g; cg = cc[cc.arm == "rna"].r2.values; cr = cg
    rows.append(f"{'mRNA only' if K == 0 else K} & {num(rn[0]) if len(rn) else '---'} & "
                f"{num(g[0]) if len(g) else '---'} & {num(cr[0]) if len(cr) else '---'} & "
                f"{num(cg[0]) if len(cg) else '---'} \\\\")
allp = an[(an.platform == "ProCan") & (an.arm == "all")].r2.values[0]
allc = an[(an.platform == "CCLE") & (an.arm == "all")].r2.values[0]
rows.append(f"all $7{{,}}083$ & {num(allp)} & {num(allp)} & {num(allc)} & {num(allc)} \\\\")
rows.append("\\addlinespace")
for _, r in ctl[(ctl.K.isin([0, 100])) & (ctl.arm.isin(["rna", "depth", "greedy"]))].iterrows():
    rows.append(f"\\textit{{{r['arm']}, {r['source']}, {r['scope']}}} & \\multicolumn{{4}}{{r}}{{{num(r['r2'])}}} \\\\")
table("anchors", "lrrrr",
      "Anchors $K$ & \\multicolumn{2}{c}{ProCan $\\R$} & \\multicolumn{2}{c}{CCLE $\\R$} \\\\"
      "\n & random & greedy & random & greedy \\\\", rows,
      "Anchor panels: leave-one-tissue-out within-tissue $\\R$ for predicting $7{,}083$ proteins "
      "from mRNA plus $K$ measured proteins. Greedy selection converges to random selection, and "
      "a hundred anchors recover most of what the whole proteome recovers. The lower block gives "
      "the controls: a depth-tracking panel of the same size reaches a third as far, anchors read "
      "from other runs of the same sample still work, and anchors measured by the other laboratory "
      "do not help at all.",
      "tab:anchors", sep="4pt")

# ------------------------------------------------------------------ calib
cal = pd.read_csv(f"{R}/out/s26/calibration.csv")
cal = cal[cal.model == "free_t"]
DOM = {"new line": "new line", "L2_Lung": "held-out lung", "L2_Haematopoietic_and_Lymphoid": "held-out blood",
       "L3_new_platform_recentred": "new platform, re-centred", "L3_new_platform_zeroshot": "new platform, raw"}
rows = []
for d_, lab in DOM.items():
    s = cal[cal.domain == d_]
    nom = s[s.method == "nominal"]; pc = s[s.method == "conformal, ProCan lines"]
    tg = s[(s.method == "conformal, target lines") & (s.k == 5)]
    f = lambda df, c: num(df[c].values[0]) if len(df) else "---"
    rows.append(f"{lab} & {f(nom,'coverage')} & {f(pc,'coverage')} & {f(tg,'coverage')} & "
                f"{f(tg,'sd_cov')} & {f(pc,'mcar')} & {f(pc,'mnar')} & {f(pc,'width')} \\\\")
table("calib", "lrrrrrrr",
      "Condition & nominal & conf.\\ ProCan & conf.\\ $5$ target & SD & MCAR & MNAR & width \\\\",
      rows,
      "Empirical coverage of the nominal central $90\\%$ predictive interval of the free Student-$t$ "
      "model. \\emph{nominal} is the model as fitted; \\emph{conf.\\ ProCan} applies one "
      "multiplicative width factor calibrated on held-out ProCan lines; \\emph{conf.\\ $5$ target} "
      "calibrates on five lines of the target condition instead, with SD over repeated draws. MCAR "
      "and MNAR split the conformal coverage by how the entry was held out, and \\emph{width} is the "
      "mean interval width in standardised units. Five target lines beat ninety-four training "
      "lines; no width factor repairs the MCAR/MNAR asymmetry.",
      "tab:calib", sep="4pt", wide=True)

# ------------------------------------------------------------------ screened
s28 = J("out/s28/s28_report.json")
PROT = [("in_sample", "select, fit and score on all lines"), ("leaky_cv", "select on all lines, CV the fit"),
        ("nested_cv", "select and fit inside each fold"), ("lolo", "select and fit with the tissue absent")]
rows = [f"{lab} & {num(s28[k]['own']['global_median'])} & {num(s28[k]['screened']['global_median'])} & "
        f"{num(s28[k]['own']['within_median'])} & {num(s28[k]['screened']['within_median'])} \\\\"
        for k, lab in PROT]
e2 = s28["eta2"]
table("screened", "lrrrr",
      "Protocol & \\multicolumn{2}{c}{vs.\\ global mean} & \\multicolumn{2}{c}{vs.\\ tissue mean} \\\\"
      "\n & own & selected & own & selected \\\\", rows,
      f"Per-protein ridge on the $30$ transcripts most correlated with each protein (\\emph{{selected}}) "
      f"against the protein's own transcript (\\emph{{own}}), median $\\R$ over "
      f"{s28['n_proteins']:,} proteins. The advantage of selection is entirely a property of where "
      f"selection happens: it is large in sample, survives cross-validating the fit alone, vanishes "
      f"when selection moves inside the fold, and reverses when the scored tissue is withheld. "
      f"Selected transcripts are tissue-marked --- median lineage $\\eta^2$ {e2['selected']:.2f} "
      f"against {e2['candidates']:.2f} for the candidate pool and {e2['own']:.2f} for the proteins' "
      f"own transcripts.",
      "tab:screened", sep="4pt")
print("done2")

# ------------------------------------------------------------------ sanity
s29 = J("out/s29b/s29_report.json")
sc, tp, bt = s29["secreted"], s29["top_mtor"], s29["batch"]
pc = bt["pc_eta2"]
rows = [f"secreted, mesenchymal shift & protein per mRNA & {num(sc['protein_per_mrna_shift_secreted'])} & "
        f"{num(sc['protein_per_mrna_shift_other'])} & {pval(sc['mwu_p'])} & not confirmed \\\\",
        f"secreted, mesenchymal shift & mRNA only & {num(sc['mrna_shift_secreted'])} & {num(sc['mrna_shift_other'])} & --- & context \\\\",
        f"$5'$TOP vs.\\ doubling time & $\\rho$, protein per mRNA & {num(tp['rho_top_vs_doubling'])} & "
        f"{num(tp['rho_other_vs_doubling'])} & {pval(tp['p_difference'])} & confirmed \\\\",
        f"$5'$TOP, strict set & $\\rho$, difference & {num(tp['rho_strict_difference'])} & --- & {pval(tp['p_strict'])} & confirmed \\\\",
        "\\addlinespace",
        f"batch vs.\\ tissue & Cram\\'er's $V$ & {num(bt['cramers_v_batch_tissue'])} & "
        f"{num(bt['cramers_v_instrument_tissue'])} & --- & weak \\\\"]
for i in (1, 2, 3):
    k = f"PC{i}"
    rows.append(f"protein {k} ({100*bt['var_share_pc'][i-1]:.1f}\\% of var.) & $\\eta^2$ batch / tissue & "
                f"{num(pc[k]['batch'])} & {num(pc[k]['tissue'])} & --- & biological \\\\")
table("sanity", "llrrrl",
      "Check & Quantity & target set & comparison & $p$ & verdict \\\\", rows,
      f"The three checks the proposal pre-specified. For the secreted and $5'$TOP rows the two numeric "
      f"columns are the target set and the complementary set of proteins ({sc['n_secreted']} secreted "
      f"against {sc['n_other']}; {tp['n_top']} $5'$TOP, {tp['n_strict']} strict, over {tp['n_lines']} "
      f"lines with a doubling time). For the batch rows they are batch and tissue respectively "
      f"({bt['n_runs']:,} runs, {bt['n_batches']} batches, {bt['n_instruments']} instruments). "
      f"Protein-per-mRNA is the residual of protein on its own transcript, standardised per protein.",
      "tab:sanity", sep="4pt", wide=True)

# ---------------------------------------------------------------- zero-shot per-protein prediction
import os as _os
if _os.path.exists(f"{R}/out/s31/cv_scores.csv"):
    Z = pd.read_csv(f"{R}/out/s31/cv_scores.csv"); Z = Z[Z.model == "gbm"]
    nice = {"r": "mRNA--protein $r_i$", "attenuation": "dosage attenuation",
            "slope": "corrected slope $b_g$", "gap_lf": "protein-state gap"}
    order = ["annotation", "no family labels", "measurement", "all"]
    lab = {"annotation": "annotation only", "no family labels": "\\quad without family labels",
           "measurement": "measurement only", "all": "both"}
    L = [r"\begin{table}[tbp]", r"\centering\small", r"\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{llcc}", r"\toprule",
         r"Target & Features & $\R$ & $\rho$ \\", r"\midrule"]
    for t in ("r", "attenuation", "slope", "gap_lf"):
        d = Z[Z.target == t]
        if not len(d):
            continue
        for i, f in enumerate(order):
            row = d[d.features == f]
            if not len(row):
                continue
            L.append(f"{nice[t] if i == 0 else ''} & {lab[f]} & {num(float(row.r2.iloc[0]), 2)} & "
                     f"{num(float(row.spearman.iloc[0]), 2)} \\\\")
        L.append(r"\addlinespace")
    L = L[:-1] + [r"\bottomrule", r"\end{tabular}",
                  r"\caption{Predicting a protein's buffering from what is known about it, "
                  r"five-fold cross-validated with folds grouped by CORUM complex so that no protein "
                  r"is scored by a model that saw a partner. Gradient boosting; ridge is $0.03$--$0.12$ "
                  r"lower throughout. \emph{Annotation} is sequence, localisation, STRING degree, "
                  r"gnomAD constraint and family labels; \emph{measurement} is abundance, detection "
                  r"rate, variability and cross-platform agreement.}",
                  r"\label{tab:zeroshot}", r"\end{table}"]
    open(f"{R}/paper/tab/zeroshot.tex", "w").write("\n".join(L) + "\n")
    print("wrote tab/zeroshot.tex")

# ---------------------------------------------------------------- regulator channel
if _os.path.exists(f"{R}/out/s32/s32_report.json"):
    G32 = J("out/s32/s32_report.json")
    nm = {"e3_ligase": "E3 ubiquitin ligases", "rbp": "RNA-binding proteins",
          "chaperone": "chaperones", "proteasome_tx": "proteasome subunits"}
    L = [r"\begin{table}[tbp]", r"\centering\small", r"\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{lrcccc}", r"\toprule",
         r"Regulator set & $n$ & gain & null mean & null max & $\geq$ \\", r"\midrule"]
    for k in ("e3_ligase", "rbp", "chaperone", "proteasome_tx"):
        v = G32[k]
        L.append(f"{nm[k]} & {G32['set_sizes'][k]} & {num(v['gain'], 3)} & {num(v['null_mean'], 3)} & "
                 f"{num(v['null_max'], 3)} & {v['n_null_ge']}/10 \\\\")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\caption{Does the regulatory machinery's \emph{expression} explain what a protein's own "
          r"transcript misses? Gain in within-tissue $\R$ from adding $20$ principal components of a "
          r"regulator set's mRNA to the protein's own transcript, under leave-one-lineage-out over "
          + f"${G32['n_proteins']:,}".replace(",", "{,}") + r"$ proteins and "
          + f"${G32['n_lines']}$" + r" lines, against $10$ random gene sets matched on set size and on "
          r"expression mean and variance. The last column counts matched random sets that did at least "
          r"as well. The own-transcript baseline is $"
          + num(G32["median_own_mrna"], 3).replace("$", "") + r"$.}",
          r"\label{tab:regulators}", r"\end{table}"]
    open(f"{R}/paper/tab/regulators.tex", "w").write("\n".join(L) + "\n")
    print("wrote tab/regulators.tex")
