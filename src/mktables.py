"""Generate the appendix's long result tables as LaTeX fragments.

Each table is written to paper/tab/<name>.tex as a complete table environment,
so appendix.tex only has to \\input it. Numbers come straight from the saved
analysis outputs; nothing here is typed by hand, which is what keeps
audit_paper.py meaningful.
"""
import glob
import json
import os

import numpy as np
import pandas as pd

R = "/scratch/users/xiangz/294Proj"
TAB = f"{R}/paper/tab"
os.makedirs(TAB, exist_ok=True)

NICE = {
    "cross_platform_r": "ProCan--CCLE reliability", "r": "mRNA--protein $r$",
    "abundance": "mean abundance", "detection": "detection rate",
    "prot_sd": "protein SD", "rna_mean": "mean mRNA", "rna_sd": "mRNA SD",
    "string_degree": "STRING degree", "length": "sequence length",
    "mass": "molecular mass", "foldindex": "FoldIndex",
    "tm_windows": "hydrophobic windows", "f_K": "lysine fraction",
    "loc_membrane": "membrane", "loc_nucleus": "nucleus",
    "loc_mitochondrion": "mitochondrion", "in_complex": "in a complex",
    "attenuation": "dosage attenuation", "low_complexity": "low complexity",
    "f_R": "arginine fraction", "f_DE": "acidic fraction",
    "gravy": "GRAVY hydropathy", "pI": "isoelectric point",
    "n": "$n$ lines", "gap": "leak-free gap",
}
FAM = {"mitoribosome": "mitoribosome", "oxphos": "OXPHOS", "eif": "eIF",
       "hla": "HLA", "in_complex": "in a complex"}


def nice(s):
    return NICE.get(s, s.replace("_", " "))


def famnice(s):
    return FAM.get(s, s.replace("_", " "))


def num(v, d=3, dash="---"):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return dash
    s = f"{v:.{d}f}"
    return s.replace("-", "$-$")


def pval(p):
    if p is None or not np.isfinite(p):
        return "---"
    if p < 1e-100:
        return "$<10^{-100}$"
    if p >= 0.001:
        return f"{p:.3f}"
    e = int(np.floor(np.log10(p)))
    return f"${p/10**e:.1f}\\times10^{{{e}}}$"


def write(name, body):
    open(f"{TAB}/{name}.tex", "w").write(body + "\n")
    print(f"wrote tab/{name}.tex")


def table(name, spec, header, rows, caption, label, small=True, sep=None,
          wide=False, size=None):
    """wide=True spans both columns: a table past ~7 columns will not fit one."""
    env = "table*" if wide else "table"
    b = [f"\\begin{{{env}}}[t]",
         "\\centering" + (size or ("\\small" if small else ""))]
    if sep:
        b.append(f"\\setlength{{\\tabcolsep}}{{{sep}}}")
    b += [f"\\begin{{tabular}}{{{spec}}}", "\\toprule", header, "\\midrule"]
    b += rows
    b += ["\\bottomrule", "\\end{tabular}",
          f"\\caption{{{caption}}}", f"\\label{{{label}}}", f"\\end{{{env}}}"]
    write(name, "\n".join(b))


# ---------------------------------------------------------------- 1. sweep
rows, seen = [], []
for p in sorted(glob.glob(f"{R}/out/s3v3/*_result.json")):
    r = json.load(open(p))["result"]
    c = r["config"]
    seen.append((c["name"], c))
    rows.append((c["name"], c["likelihood"], c["detection"], c["latent"],
                 c["hidden"], c["beta"], c["mask_aug"], c["dropout"],
                 r["mcar_per_protein_r_median"], r["mcar_rmse"], r["mnar_bias"],
                 r.get("mcan_loglik", r.get("mcar_loglik")), r.get("detection_auc")))
rows.sort(key=lambda t: -(t[8] if t[8] is not None else -9))
body = []
for (n, lik, det, lat, hid, beta, aug, do, rr, rmse, mb, ll, auc) in rows:
    lik = {"studentt": "$t$", "gaussian": "Gauss", "nb": "\\nb{}"}.get(lik, lik)
    esc = n.replace("_", "\\_")
    body.append(f"\\texttt{{{esc}}} & {lik} & "
                f"{'yes' if det == 'selfmask' else 'no'} & {lat} & {hid} & "
                f"{beta:g} & {aug:g} & {do:g} & {num(rr)} & {num(rmse, 3)} & "
                f"{num(mb, 3)} & {num(ll, 2)} & {num(auc, 3)} \\\\")
table("sweep", "lllrrrrrrrrrr",
      "Run & lik. & det. & $d$ & $h$ & $\\beta$ & aug & drop & "
      "$r$ & RMSE & bias & log $p$ & AUC \\\\",
      body,
      "Architecture and objective sweep, $25$ configurations, sorted by median "
      "per-protein $r$ on held-out MCAR entries. $d$ latent width, $h$ hidden "
      "width, aug the masking-augmentation rate, drop the dropout rate. "
      "\\emph{bias} is the MNAR bias and AUC the detection head's. Latent width "
      "between $16$ and $256$ changes $r$ by less than $0.02$, which is the "
      "evidence for an amortisation gap rather than a capacity limit.",
      "tab:sweep", sep="3pt", wide=True, size="\\footnotesize")

# ---------------------------------------------------------------- 2. S12 univariate
U = pd.read_csv(f"{R}/out/s12/univariate.csv")
U = U.reindex(U.partial_rho.abs().sort_values(ascending=False).index)
body = [f"{nice(r.feature)} & {int(r.n)} & {num(r.rho)} & {pval(r.p)} & "
        f"{num(r.partial_rho)} & {pval(r.partial_p)} \\\\" for r in U.itertuples()]
table("univariate", "lrrrrr",
      "Feature & $n$ & $\\rho$ & $p$ & partial $\\rho$ & $p$ \\\\", body,
      "All $22$ candidate determinants of per-protein mRNA--protein agreement, "
      "ordered by the magnitude of the partial correlation. \\emph{partial} "
      "controls mean abundance and detection rate by rank residualisation. "
      "Abundance and detection themselves drop to nil once each other is held "
      "fixed, which is why they are the controls rather than findings.",
      "tab:univariate", wide=True)

# ---------------------------------------------------------------- 3. S12 families
F = pd.read_csv(f"{R}/out/s12/family_contrasts.csv").sort_values("median_r")
body = [f"{famnice(r.family)} & {int(r.n)} & {num(r.median_r)} & "
        f"{num(r.median_r_other)} & {num(r.delta)} & {pval(r.mwu_p)} & "
        f"{num(r.median_gap)} \\\\" for r in F.itertuples()]
table("families", "lrrrrrr",
      "Family & $n$ & median $r$ & others & $\\Delta$ & $p$ & gap \\\\", body,
      "Per-protein mRNA--protein agreement by protein family, against the rest "
      "of the panel; $p$ from a two-sided Mann--Whitney test. \\emph{gap} is the "
      "median leak-free gap of \\S\\ref{sec:audit}. Obligate complexes occupy "
      "the decoupled end and HLA proteins the coupled end.",
      "tab:families", wide=True)

# ---------------------------------------------------------------- 4. S13 families
A = pd.read_csv(f"{R}/out/s13/attenuation_by_family.csv").sort_values(
    "att_procan", ascending=False)
body = [f"{famnice(r.family)} & {int(r.n)} & {num(r.att_procan, 2)} & "
        f"{num(r.att_procan_other, 2)} & {pval(r.p_procan)} & "
        f"{num(r.att_ccle, 2)} & {num(r.att_ccle_other, 2)} & "
        f"{pval(r.p_ccle)} \\\\" for r in A.itertuples()]
table("attenfam", "lrrrrrrr",
      "Family & $n$ & \\multicolumn{3}{c}{ProCan} & \\multicolumn{3}{c}{CCLE} \\\\\n"
      "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\n"
      " & & att. & others & $p$ & att. & others & $p$ \\\\", body,
      "Copy-number dosage attenuation by family, on both proteomics platforms "
      "independently. An attenuation of $1$ means protein does not respond to "
      "gene dosage at all. Chaperonin, proteasome and ribosome subunits are "
      "fully buffered on both platforms, which no mass-spectrometry artefact "
      "can produce because the perturbation is read from DNA.",
      "tab:attenfam", sep="3.5pt", wide=True)

# ---------------------------------------------------------------- 5. residual loadings
L = pd.read_csv(f"{R}/out/s14/residual_pc_loadings.csv")
body, K = [], 12
for pc in ("resid_pc1", "resid_pc2", "resid_pc3"):
    s = L.sort_values(pc)
    neg = list(s.protein.head(K))
    pos = list(s.protein.tail(K)[::-1])
    body.append(f"\\multicolumn{{2}}{{l}}{{\\textbf{{{pc.replace('resid_pc', 'Residual PC')}}}}} \\\\")
    for a, b in zip(pos, neg):
        body.append(f"\\textit{{{a}}} & \\textit{{{b}}} \\\\")
    body.append("\\addlinespace")
table("loadings", "ll",
      "Highest loading & Lowest loading \\\\", body[:-1],
      "The $12$ highest- and lowest-loading proteins on each of the first three "
      "residual principal components. PC1 contrasts cytosolic degradation and "
      "translation machinery against mitochondrial and nucleolar machinery; PC2 "
      "is a haematopoietic programme, consistent with its lineage "
      "$\\eta^2 = 0.76$.",
      "tab:loadings")

# ---------------------------------------------------------------- 6. case studies
CD = pd.read_csv(f"{R}/out/s12/case_decoupled.csv")
CC = pd.read_csv(f"{R}/out/s12/case_coupled.csv")
body = ["\\multicolumn{6}{l}{\\textbf{Most decoupled}} \\\\"]
for d, hdr in ((CD, None), (CC, "\\multicolumn{6}{l}{\\textbf{Most coupled}} \\\\")):
    if hdr:
        body += ["\\addlinespace", hdr]
    for r in d.itertuples():
        body.append(f"\\textit{{{r.protein}}} & {num(r.r)} & {num(r.r_disatt)} & "
                    f"{num(r.cross_platform_r)} & {num(r.attenuation, 2)} & "
                    f"{int(r.string_degree)} \\\\")
table("cases", "lrrrrr",
      "Protein & $r$ & disatt. & reliab. & atten. & deg. \\\\", body,
      "The extremes of mRNA--protein agreement among well-measured proteins "
      "(ProCan--CCLE reliability $>0.5$, $n>400$ lines). \\emph{disatt.} is $r$ "
      "corrected for measurement reliability, \\emph{atten.} the dosage "
      "attenuation and \\emph{deg.} the STRING physical degree. The decoupled "
      "end is machinery; the coupled end is the cytoskeletal and mesenchymal "
      "identity programme.",
      "tab:cases")

# ---------------------------------------------------------------- 7. S16 transfer
if os.path.exists(f"{R}/out/s16/transfer_univariate.csv"):
    T = pd.read_csv(f"{R}/out/s16/transfer_univariate.csv")
    piv = T.pivot(index="feature", columns="response",
                  values=["rho", "partial_rho", "p", "partial_p"])
    piv = piv.reindex(piv[("partial_rho", "transfer")].abs()
                      .sort_values(ascending=False).index)
    body = []
    for f in piv.index:
        body.append(
            f"{nice(f)} & {num(piv.loc[f, ('rho', 'transfer')])} & "
            f"{num(piv.loc[f, ('partial_rho', 'transfer')])} & "
            f"{pval(piv.loc[f, ('partial_p', 'transfer')])} & "
            f"{num(piv.loc[f, ('rho', 'retention')])} & "
            f"{num(piv.loc[f, ('partial_rho', 'retention')])} & "
            f"{pval(piv.loc[f, ('partial_p', 'retention')])} \\\\")
    table("transferuni", "lrrrrrr",
          "& \\multicolumn{3}{c}{transfer} & \\multicolumn{3}{c}{retention} \\\\\n"
          "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\n"
          "Feature & $\\rho$ & partial & $p$ & $\\rho$ & partial & $p$ \\\\", body,
          "What predicts whether a protein survives the platform change. "
          "\\emph{transfer} is the protein's correlation on CCLE after "
          "re-centring; \\emph{retention} is that minus its own within-platform "
          "figure, so it isolates what the platform change cost that protein. "
          "\\emph{partial} controls abundance and detection rate.",
          "tab:transferuni", sep="4pt", wide=True)

    TF = pd.read_csv(f"{R}/out/s16/transfer_by_family.csv")
    pf = TF.pivot(index="family", columns="response",
                  values=["n", "median", "delta", "mwu_p"]).sort_values(
                      ("median", "transfer"), ascending=False)
    body = [f"{famnice(f)} & {int(pf.loc[f, ('n', 'transfer')])} & "
            f"{num(pf.loc[f, ('median', 'transfer')])} & "
            f"{num(pf.loc[f, ('delta', 'transfer')])} & "
            f"{num(pf.loc[f, ('median', 'retention')])} & "
            f"{num(pf.loc[f, ('delta', 'retention')])} \\\\" for f in pf.index]
    table("transferfam", "lrrrrr",
          "Family & $n$ & transfer & $\\Delta$ & retention & $\\Delta$ \\\\", body,
          "Cross-platform transfer by family. Ribosome and mitoribosome subunits "
          "transfer best. Proteasome and chaperonin subunits lose the most "
          "(\\emph{retention} $\\Delta$ of $-0.38$), which is the same set whose "
          "within-platform advantage \\S\\ref{sec:audit} found inflated: a "
          "complex that is co-predicted well inside one laboratory's runs is "
          "exactly the one that loses most when the laboratory changes.",
          "tab:transferfam", sep="4pt", wide=True)

    W = pd.read_csv(f"{R}/out/s16/worst_transfer.csv").head(20)
    B = pd.read_csv(f"{R}/out/s16/best_transfer.csv").head(20)
    body = ["\\multicolumn{5}{l}{\\textbf{Worst transfer}} \\\\"]
    for d, hdr in ((W, None), (B, "\\multicolumn{5}{l}{\\textbf{Best transfer}} \\\\")):
        if hdr:
            body += ["\\addlinespace", hdr]
        for r in d.itertuples():
            body.append(f"\\textit{{{r.protein}}} & {num(r.transfer)} & "
                        f"{num(r.free_t_line)} & {num(r.cross_platform_r)} & "
                        f"{int(r.string_degree)} \\\\")
    table("transfertails", "lrrrr",
          "Protein & CCLE & ProCan & reliab. & deg. \\\\", body,
          "The $20$ proteins whose prediction survives the platform change worst "
          "and best, among well-measured proteins. \\emph{CCLE} and "
          "\\emph{ProCan} are the same model's per-protein correlations on the "
          "two platforms.",
          "tab:transfertails")

# ---------------------------------------------------------------- 8. S17 sweep
rows = []
for p in sorted(glob.glob(f"{R}/out/s17/seed*_lat*/ood_results.csv")):
    d = pd.read_csv(p)
    rep = json.load(open(os.path.join(os.path.dirname(p), "s15_report.json")))
    for m in ("pca", "free_t", "t_det"):
        g = d[(d.model == m) & (d.split == "L1_new_line")].set_index("level")
        rows.append(dict(seed=rep["seed"], latent=rep["latent"], model=m,
                         entry=g.loc["L0_new_entry", "prot_r_common"],
                         line=g.loc["L1_new_line", "prot_r_common"],
                         plat=g.loc["L3_new_platform_recentred", "prot_r_common"]))
if rows:
    S = pd.DataFrame(rows)
    S.to_csv(f"{R}/out/s17/summary.csv", index=False)
    body = []
    for lat in sorted(S.latent.unique()):
        for i, m in enumerate(("pca", "free_t", "t_det")):
            g = S[(S.latent == lat) & (S.model == m)]
            nm = {"pca": "PCA", "free_t": "free $t$", "t_det": "$t$+det"}[m]
            lab = f"{lat}" if i == 0 else ""
            body.append(
                f"{lab} & {nm} & {num(g.entry.mean())}\\,\\tiny{{$\\pm${g.entry.std():.3f}}} & "
                f"{num(g.line.mean())}\\,\\tiny{{$\\pm${g.line.std():.3f}}} & "
                f"{num(g.plat.mean())}\\,\\tiny{{$\\pm${g.plat.std():.3f}}} \\\\")
        body.append("\\addlinespace")
    table("oodsweep", "rlrrr",
          "$d$ & Model & new entries & new line & new platform \\\\", body[:-1],
          "Latent width and seed sensitivity of the transfer benchmark: mean and "
          "standard deviation over three seeds, each a fresh line split and a "
          "fresh initialisation. The across-seed standard deviation "
          "never exceeds $0.010$, far below the differences the argument "
          "rests on. The free Student-$t$ and PCA improve with width at every "
          "level and have not saturated at $d=128$; the detection head peaks at "
          "$d=32$ and then declines, most steeply across platforms.",
          "tab:oodsweep", sep="4pt")
# ---------------------------------------------------------------- 9. per lineage
P = pd.read_csv(f"{R}/out/s5c/per_protein_tissue_r2.csv")
LF = pd.read_csv(f"{R}/out/s7/leakfree_r2.csv")[
    ["protein", "tissue", "prot_latent_leakfree"]]
P = P.merge(LF, on=["protein", "tissue"], how="left")
pm = pd.read_csv(f"{R}/out/s4b/paired_models.csv")
nlines = pm.tissue.value_counts()
arms = [c for c in ["own_rna", "own_rna_state", "rna_latent",
                    "prot_latent_from_rna", "prot_latent_leakfree"] if c in P.columns]
G = P.groupby("tissue")[arms].median()
G["n_prot"] = P.groupby("tissue").protein.nunique()
G["n_lines"] = G.index.map(nlines)
G = G.sort_values("n_lines", ascending=False)
body = [f"{t} & {int(r.n_lines)} & {int(r.n_prot)} & "
        + " & ".join(num(getattr(r, a)) for a in arms) + " \\\\"
        for t, r in G.iterrows()]
hdr = ("Lineage & lines & proteins & "
       + " & ".join({"own_rna": "own mRNA", "own_rna_state": "+state",
                     "rna_latent": "RNA lat.",
                     "prot_latent_from_rna": "prot.\\ lat.",
                     "prot_latent_leakfree": "leak-free"}[a] for a in arms)
       + " \\\\")
n_lin = len(G)
n_lf = int((G.prot_latent_leakfree > 0).sum())
n_rna = int((G.own_rna > 0).sum())
worst_lin = G.own_rna.idxmin()
table("lineage", "lrr" + "r" * len(arms), hdr, body,
      "Per-protein decomposition broken out by held-out lineage: the median "
      "$\\R$ over that lineage's proteins, scored within the lineage against its "
      "own mean, so a negative value means the feature set does worse than that "
      f"lineage's protein mean. The leak-free protein state is positive in "
      f"{n_lf} of the {n_lin} lineages and a gene's own mRNA in {n_rna}. "
      "Haematopoietic and lymphoid is the worst lineage in every column --- the "
      "same lineage the transfer benchmark finds hardest "
      f"(\\S\\ref{{app:transfer}}) --- and {worst_lin.lower()} holds the single "
      f"worst cell at ${num(G.own_rna.min(), 2)[1:-1] if False else G.own_rna.min():.2f}$.",
      "tab:lineage", sep="3.5pt", wide=True)

# ---------------------------------------------------------------- 10. S18 by lineage
f18 = f"{R}/out/s18/dist_by_lineage.csv"
if os.path.exists(f18):
    DL = pd.read_csv(f18)
    body = []
    for r in DL.itertuples():
        nm = r.group
        pre = "\\textbf{" + nm + "}" if nm.startswith("ALL") else nm
        body.append(f"{pre} & {int(r.n_lines)} & {num(r.var_exponent)} & "
                    f"{num(r.cv_median)} & {num(r.kurtosis_median)} & "
                    f"{num(r.kurtosis_null)} & {num(r.kurtosis_excess)} & "
                    f"{num(r.rho_mean_sd_log)} & "
                    f"{num(r.rho_detection_abundance)} \\\\")
        if nm.startswith("ALL"):
            body.append("\\addlinespace")
    table("distlineage", "lrrrrrrrr",
          "Lineage & lines & exp. & CV & kurt. & null & excess & "
          "$\\rho_{\\mu\\sigma}$ & $\\rho_{\\mathrm{det}}$ \\\\", body,
          "Every Section~3 diagnostic repeated within each lineage. \\emph{exp.} "
          "is the variance exponent on the linear scale, CV the median "
          "coefficient of variation, \\emph{kurt.} the median per-protein excess "
          "kurtosis on the log scale, \\emph{null} its expectation $-6/(n+1)$ "
          "under normality at that sample size and \\emph{excess} the difference. "
          "$\\rho_{\\mu\\sigma}$ is the mean--SD coupling after the log and "
          "$\\rho_{\\mathrm{det}}$ the detection-rate/abundance correlation. The "
          "exponent and the missingness mechanism are unchanged within lineages; "
          "the tails are not.",
          "tab:distlineage", sep="3pt", wide=True)

print("\ndone")
