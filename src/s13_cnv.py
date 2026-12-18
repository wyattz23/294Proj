"""S13. Copy-number dosage attenuation: a mechanism test with an orthogonal axis.

Aneuploidy gives every cell line a natural, genome-wide dosage experiment.  For a
gene whose mRNA tracks its DNA copy number, the question is whether its protein
does too.  The shortfall

    attenuation = 1 - slope(protein ~ CN) / slope(mRNA ~ CN)

is post-transcriptional by construction: the perturbation is in the DNA, read out
by sequencing, so it cannot be manufactured by anything inside one MS run.  That
makes it the control our within-platform complex signal needed.

We estimate attenuation twice -- once with ProCan protein, once with CCLE protein
on the lines the two share -- and ask whether the two agree.
"""
import csv, gzip, json, os, sys
import numpy as np
import pandas as pd
from scipy import stats

ROOT = "/scratch/users/xiangz/294Proj"
OUT = f"{ROOT}/out/s13"
os.makedirs(OUT, exist_ok=True)
CNV = f"{ROOT}/data/raw/cnv_genes.csv.gz"

# ------------------------------------------------------------------ load ours
X = np.load(f"{ROOT}/out/s1/X.npy")
prot = pd.read_csv(f"{ROOT}/out/s1/proteins.csv")
pmod = pd.read_csv(f"{ROOT}/out/s1/models.csv")
T = np.load(f"{ROOT}/out/rna/rna_tpm.npy")
tg = pd.read_csv(f"{ROOT}/out/rna/rna_genes.csv")
rmod = pd.read_csv(f"{ROOT}/out/rna/rna_models.csv")

common = pd.Index(pmod.model_id).intersection(pd.Index(rmod.model_id))
Xc = X[pd.Index(pmod.model_id).get_indexer(common)]
Tc = T[pd.Index(rmod.model_id).get_indexer(common)].copy()  # already log2(TPM+1)
ok = np.isfinite(Tc).all(0)
Tc, tg = Tc[:, ok], tg.loc[ok].reset_index(drop=True)
tx_of = {s: j for j, s in enumerate(tg.gene_symbol)}
sym = prot.symbol.to_numpy().astype(str)
jtx = np.array([tx_of.get(s, -1) for s in sym])
line_of = {m: k for k, m in enumerate(common)}
want_sym = {s for s in sym}
print(f"lines {len(common)}  proteins {len(sym)}  with transcript {(jtx>=0).sum()}")

# ------------------------------------------------------- stream the CNV table
# 1 GB gzip, long format, several rows per (model, gene).  Keep only our lines
# and our genes, and only the first non-duplicate record for each pair.
CACHE = f"{OUT}/cn_matrix.npy"
if os.path.exists(CACHE):
    C = np.load(CACHE).astype(float)
    assert C.shape == (len(common), len(sym)), C.shape
    print(f"reusing cached CN matrix {C.shape}")
else:
    cn, nseen = {}, 0
    with gzip.open(CNV, "rt", newline="") as fh:
        rd = csv.reader(fh)
        hdr = next(rd)
        c_sym, c_mod = hdr.index("symbol"), hdr.index("model_id")
        c_tcn, c_dup = hdr.index("total_copy_number"), hdr.index("duplicate")
        for row in rd:
            nseen += 1
            if nseen % 20_000_000 == 0:
                print(f"  ...{nseen/1e6:.0f}M rows, kept {len(cn)}", flush=True)
            li = line_of.get(row[c_mod])
            if li is None:
                continue
            s = row[c_sym]
            if s not in want_sym:
                continue
            k = (li, s)
            if k in cn and cn[k][1] == "f":
                continue                   # already have a primary record
            v = row[c_tcn]
            if not v:
                continue
            try:
                cn[k] = (float(v), row[c_dup])
            except ValueError:
                continue
    print(f"CNV rows scanned {nseen}, kept pairs {len(cn)}")
    gene_idx = {s: i for i, s in enumerate(sym)}
    C = np.full((len(common), len(sym)), np.nan)
    for (li, s), (v, _d) in cn.items():
        C[li, gene_idx[s]] = v
    np.save(CACHE, C.astype(np.float32))
cov = np.isfinite(C).mean(0)
print(f"genes with CN in >50% of lines: {(cov>0.5).sum()}")

# ----------------------------------------------------------- dosage response
def slopes(cnv, y):
    """OLS slope, its t statistic and n, on complete cases.

    y is z-scored first, so the slope is in units of y's own standard deviation
    per doubling of copy number.  Without this the RNA and protein slopes live on
    different scales and their ratio is meaningless.  The price is that a noisy
    protein has a larger SD and so a smaller standardised slope, which looks like
    attenuation; we control for that downstream with the cross-platform
    reliability and with abundance and detection.
    """
    m = np.isfinite(cnv) & np.isfinite(y)
    n = int(m.sum())
    if n < 60:
        return np.nan, np.nan, n
    a, b = cnv[m], y[m]
    a = a - a.mean()
    if a.std() < 1e-8 or b.std() < 1e-8:
        return np.nan, np.nan, n
    bb = (b - b.mean()) / b.std()
    beta = float(a @ bb / (a @ a))
    resid = bb - beta * a
    se = np.sqrt((resid @ resid) / max(n - 2, 1) / (a @ a))
    return beta, float(beta / se) if se > 0 else np.nan, n

Xccle = np.load(f"{ROOT}/out/ccle/ccle_X.npy")
cmod = pd.read_csv(f"{ROOT}/out/ccle/ccle_models.csv")
cl_idx = np.array([line_of.get(m, -1) for m in cmod.model_id])
keep_c = cl_idx >= 0
Xccle, cl_idx = Xccle[keep_c], cl_idx[keep_c]
print(f"CCLE lines usable here: {len(cl_idx)}")

rows = []
for i, s in enumerate(sym):
    if jtx[i] < 0 or cov[i] <= 0.5:
        continue
    lcn = np.log2(np.clip(C[:, i], 0.25, None) / 2.0)      # log2 dosage ratio
    y_r = Tc[:, jtx[i]]
    y_p = Xc[:, i]
    a_r, t_r, n_r = slopes(lcn, y_r)
    a_p, t_p, n_p = slopes(lcn, y_p)
    a_c, t_c, n_c = slopes(lcn[cl_idx], Xccle[:, i])
    rows.append((s, n_r, n_p, n_c, a_r, t_r, a_p, t_p, a_c, t_c))
D = pd.DataFrame(rows, columns=["protein", "n_rna", "n_prot", "n_ccle", "slope_rna",
                                "t_rna", "slope_prot", "t_prot", "slope_ccle", "t_ccle"])
D = D.drop_duplicates("protein").reset_index(drop=True)

# attenuation is only defined where the transcript itself responds to dosage
resp = (D.t_rna > 3) & (D.slope_rna > 0.05)
D["dosage_responsive"] = resp.astype(int)
D["attenuation"] = np.where(resp, 1 - D.slope_prot / D.slope_rna, np.nan)
D["attenuation_ccle"] = np.where(resp, 1 - D.slope_ccle / D.slope_rna, np.nan)
D.attenuation = D.attenuation.clip(-1.5, 2.0)
D.attenuation_ccle = D.attenuation_ccle.clip(-1.5, 2.0)

# -------------------------------------------------------------- annotate
gap = pd.read_csv(f"{ROOT}/out/s6lf/per_protein_gap.csv")
D = D.merge(gap[["protein", "gap", "string_degree", "detection", "abundance"]],
            on="protein", how="left")
try:
    F = pd.read_csv(f"{ROOT}/out/s12/per_protein_features.csv")
    D = D.merge(F[["protein", "r", "cross_platform_r"]], on="protein", how="left")
except FileNotFoundError:
    print("note: s12 features not ready, skipping r merge")
D["in_complex"] = (D.string_degree.fillna(0) >= 20).astype(int)
FAM = [("ribosome", r"^RP[LS]\d|^RPLP|^RPSA$"), ("proteasome", r"^PSM[ABCDE]"),
       ("chaperonin", r"^CCT\d|^TCP1$"), ("oxphos", r"^NDUF|^UQCR|^COX\d|^ATP5"),
       ("spliceosome", r"^SNRP|^SF3[AB]")]
for name, pat in FAM:
    D[f"fam_{name}"] = D.protein.str.match(pat).astype(int)
D.to_csv(f"{OUT}/dosage_attenuation.csv", index=False)

R = D[resp.values].copy()
print(f"\ndosage-responsive genes: {len(R)} of {len(D)}")

def sp(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 30:
        return float("nan"), float("nan"), int(m.sum())
    s = stats.spearmanr(a[m], b[m])
    return float(s.statistic), float(s.pvalue), int(m.sum())

rho_pc, p_pc, n_pc = sp(R.attenuation.to_numpy(), R.attenuation_ccle.to_numpy())
rho_deg, p_deg, _ = sp(R.attenuation.to_numpy(), R.string_degree.to_numpy())
rho_degc, p_degc, _ = sp(R.attenuation_ccle.to_numpy(), R.string_degree.to_numpy())
rho_gap, p_gap, _ = sp(R.attenuation.to_numpy(), R.gap.to_numpy())

# partial: attenuation vs degree, controlling abundance and detection
def partial(a, b, ctrl):
    m = np.isfinite(a) & np.isfinite(b) & np.isfinite(ctrl).all(1)
    if m.sum() < 30:
        return float("nan"), int(m.sum())
    Z = np.c_[np.ones(m.sum()), stats.rankdata(ctrl[m], axis=0)]
    f = lambda v: (lambda rv: rv - Z @ np.linalg.lstsq(Z, rv, rcond=None)[0])(stats.rankdata(v))
    return float(stats.spearmanr(f(a[m]), f(b[m])).statistic), int(m.sum())

ctrl = R[["abundance", "detection"]].to_numpy(float)
pr_deg, n_pr = partial(R.attenuation.to_numpy(), R.string_degree.to_numpy(), ctrl)
pr_degc, _ = partial(R.attenuation_ccle.to_numpy(), R.string_degree.to_numpy(), ctrl)
# the standardised slope penalises noisy proteins, so also control reliability
if "cross_platform_r" in R.columns:
    ctrl3 = R[["abundance", "detection", "cross_platform_r"]].to_numpy(float)
    pr_deg_rel, n_rel = partial(R.attenuation.to_numpy(), R.string_degree.to_numpy(), ctrl3)
    pr_degc_rel, _ = partial(R.attenuation_ccle.to_numpy(), R.string_degree.to_numpy(), ctrl3)
else:
    pr_deg_rel = pr_degc_rel = float("nan"); n_rel = 0

famtab = []
for name, _ in FAM + [("in_complex", None)]:
    col = f"fam_{name}" if name != "in_complex" else "in_complex"
    a, b = R[R[col] == 1], R[R[col] == 0]
    if len(a.attenuation.dropna()) < 5:
        continue
    famtab.append(dict(
        family=name, n=int(a.attenuation.notna().sum()),
        att_procan=float(a.attenuation.median()), att_ccle=float(a.attenuation_ccle.median()),
        att_procan_other=float(b.attenuation.median()),
        att_ccle_other=float(b.attenuation_ccle.median()),
        p_procan=float(stats.mannwhitneyu(a.attenuation.dropna(), b.attenuation.dropna()).pvalue),
        p_ccle=float(stats.mannwhitneyu(a.attenuation_ccle.dropna(),
                                        b.attenuation_ccle.dropna()).pvalue)))
FT = pd.DataFrame(famtab).sort_values("att_procan", ascending=False)
FT.to_csv(f"{OUT}/attenuation_by_family.csv", index=False)
print(FT.to_string(index=False))

rep = dict(
    n_lines=int(len(common)), n_genes_with_cn=int((cov > 0.5).sum()),
    n_tested=int(len(D)), n_dosage_responsive=int(len(R)),
    slope_rna_median=float(R.slope_rna.median()),
    slope_prot_median=float(R.slope_prot.median()),
    slope_ccle_median=float(R.slope_ccle.median()),
    attenuation_median=float(R.attenuation.median()),
    attenuation_ccle_median=float(R.attenuation_ccle.median()),
    frac_attenuated_25=float((R.attenuation > 0.25).mean()),
    frac_attenuated_25_ccle=float((R.attenuation_ccle > 0.25).mean()),
    spearman_procan_vs_ccle_attenuation=rho_pc, p_procan_vs_ccle=p_pc, n_both=n_pc,
    spearman_attenuation_vs_degree=rho_deg, p_att_degree=p_deg,
    spearman_attenuation_ccle_vs_degree=rho_degc, p_att_ccle_degree=p_degc,
    partial_attenuation_vs_degree=pr_deg, partial_attenuation_ccle_vs_degree=pr_degc,
    n_partial=n_pr, spearman_attenuation_vs_gap=rho_gap, p_att_gap=p_gap,
    partial_attenuation_vs_degree_rel=pr_deg_rel,
    partial_attenuation_ccle_vs_degree_rel=pr_degc_rel, n_partial_rel=n_rel,
)
json.dump(rep, open(f"{OUT}/s13_report.json", "w"), indent=2)
print(json.dumps(rep, indent=2))
