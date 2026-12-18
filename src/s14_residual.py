"""S14. What is in the part of the proteome embedding that RNA cannot reach?

The RNA->protein map leaves ~94% of the protein latent variance unexplained.  A
residual that large is only interesting if it is structured and if we can say what
it is.  Three candidate explanations, tested against each other:

  technical    -- MS depth, i.e. how many proteins a line yielded at all
  proliferative-- doubling time; ribosome and proteasome content track growth
  biological   -- lineage-independent programmes that RNA does not encode

For each residual PC we report its variance share, how much of it each covariate
explains, and which protein families load on it.
"""
import json, os, re
import numpy as np
import pandas as pd
from scipy import stats

ROOT = "/scratch/users/xiangz/294Proj"
OUT = f"{ROOT}/out/s14"
os.makedirs(OUT, exist_ok=True)
S4 = f"{ROOT}/out/s4b"

Zp = np.load(f"{S4}/Zp_aligned.npy")
Zr = np.load(f"{S4}/Zr_aligned.npy")
pred = np.load(f"{S4}/pred_prot_from_rna.npy")
R = np.load(f"{S4}/residual.npy")
pm = pd.read_csv(f"{S4}/paired_models.csv")
print(f"Zp {Zp.shape}  Zr {Zr.shape}  resid {R.shape}  lines {len(pm)}  cols {list(pm.columns)}")

# lines in lineages too small to hold out got no out-of-fold prediction
keep = np.isfinite(R).all(1) & np.isfinite(pred).all(1)
print(f"dropping {int((~keep).sum())} lines with no out-of-fold prediction; "
      f"{int(keep.sum())} remain")
Zp, Zr, pred, R = Zp[keep], Zr[keep], pred[keep], R[keep]
pm = pm.loc[keep].reset_index(drop=True)

# ------------------------------------------------------------ residual PCA
Rc = R - R.mean(0)
U, S, Vt = np.linalg.svd(Rc, full_matrices=False)
var = S ** 2 / (S ** 2).sum()
PCs = U[:, :10] * S[:10]
pr = float((S ** 2).sum() ** 2 / (S ** 4).sum())          # participation ratio
print(f"residual PC var: {np.round(var[:6], 4)}  participation ratio {pr:.1f}")

# ------------------------------------------------------- line-level covariates
X = np.load(f"{ROOT}/out/s1/X.npy")
pmod = pd.read_csv(f"{ROOT}/out/s1/models.csv")
pos = pd.Index(pmod.model_id).get_indexer(pd.Index(pm.model_id))
assert (pos >= 0).all()
Xl = X[pos]
depth = np.isfinite(Xl).sum(1).astype(float)              # proteins quantified
tot = np.nanmean(Xl, axis=1)                              # mean log2 intensity

gr = pd.read_csv(f"{ROOT}/data/raw/growth_rate.csv")
gr = gr.dropna(subset=["doubling_time_hours"]).groupby("model_id").doubling_time_hours.median()
dbl = pm.model_id.map(gr).to_numpy(float)

ml = pd.read_csv(f"{ROOT}/data/raw/model_list.csv", low_memory=False)
lincol = "tissue" if "tissue" in ml.columns else "cancer_type"
lin = pm.model_id.map(dict(zip(ml.model_id, ml[lincol]))).fillna("NA").to_numpy()
print(f"depth {depth.min():.0f}-{depth.max():.0f}; doubling time available for "
      f"{np.isfinite(dbl).sum()}/{len(dbl)}; {len(set(lin))} lineages")

def eta2(y, groups):
    """one-way variance share of a categorical covariate"""
    m = np.isfinite(y)
    y, g = y[m], np.asarray(groups)[m]
    gt = y.mean()
    ssb = sum(len(y[g == k]) * (y[g == k].mean() - gt) ** 2 for k in set(g) if (g == k).sum() > 1)
    sst = ((y - gt) ** 2).sum()
    return float(ssb / sst) if sst > 0 else np.nan

def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 30:
        return np.nan, np.nan
    s = stats.spearmanr(a[m], b[m])
    return float(s.statistic), float(s.pvalue)

cov_rows = []
for k in range(6):
    y = PCs[:, k]
    rd, pd_ = corr(y, depth)
    rt, pt = corr(y, tot)
    rg, pg = corr(y, dbl)
    cov_rows.append(dict(pc=k + 1, var_share=float(var[k]),
                         rho_depth=rd, p_depth=pd_, rho_intensity=rt, p_intensity=pt,
                         rho_doubling=rg, p_doubling=pg, eta2_lineage=eta2(y, lin)))
CV = pd.DataFrame(cov_rows)
CV.to_csv(f"{OUT}/residual_pc_covariates.csv", index=False)
print(CV.to_string(index=False))

# same covariates against the RNA-predictable part, as a contrast
pc_pred = (pred - pred.mean(0))
Up, Sp, _ = np.linalg.svd(pc_pred, full_matrices=False)
PP = Up[:, :3] * Sp[:3]
pred_rows = [dict(pc=k + 1, rho_depth=corr(PP[:, k], depth)[0],
                  rho_doubling=corr(PP[:, k], dbl)[0],
                  eta2_lineage=eta2(PP[:, k], lin)) for k in range(3)]
pd.DataFrame(pred_rows).to_csv(f"{OUT}/predicted_pc_covariates.csv", index=False)
print(pd.DataFrame(pred_rows).to_string(index=False))

# --------------------------------------------- protein loadings on residual PCs
prot = pd.read_csv(f"{ROOT}/out/s1/proteins.csv")
sym = prot.symbol.to_numpy().astype(str)
L = np.full((Xl.shape[1], 5), np.nan)
for i in range(Xl.shape[1]):
    x = Xl[:, i]
    m = np.isfinite(x)
    if m.sum() < 150 or x[m].std() < 1e-8:
        continue
    xs = x[m] - x[m].mean()
    for k in range(5):
        y = PCs[m, k] - PCs[m, k].mean()
        d = np.sqrt((xs @ xs) * (y @ y))
        if d > 0:
            L[i, k] = (xs @ y) / d
LD = pd.DataFrame(L, columns=[f"resid_pc{k+1}" for k in range(5)])
LD.insert(0, "protein", sym)

FAM = [("ribosome", r"^RP[LS]\d|^RPLP|^RPSA$"), ("mitoribosome", r"^MRP[LS]\d"),
       ("proteasome", r"^PSM[ABCDE]"), ("chaperonin", r"^CCT\d|^TCP1$"),
       ("prefoldin", r"^PFDN"), ("eif", r"^EIF\d"),
       ("oxphos", r"^NDUF|^UQCR|^COX\d|^ATP5"), ("spliceosome", r"^SNRP|^SF3[AB]"),
       ("collagen", r"^COL\d"), ("keratin", r"^KRT\d"), ("hla", r"^HLA-"),
       ("interferon", r"^IFI|^ISG\d|^MX[12]$|^OAS\d"), ("histone", r"^H[1234]-|^HIST")]
for name, pat in FAM:
    LD[f"fam_{name}"] = LD.protein.str.match(pat).astype(int)
gapf = pd.read_csv(f"{ROOT}/out/s6lf/per_protein_gap.csv")
LD = LD.merge(gapf[["protein", "gap", "string_degree"]], on="protein", how="left")
LD.to_csv(f"{OUT}/residual_pc_loadings.csv", index=False)

enr = []
for k in range(1, 4):
    col = f"resid_pc{k}"
    for name, _ in FAM:
        a = LD.loc[LD[f"fam_{name}"] == 1, col].dropna()
        b = LD.loc[LD[f"fam_{name}"] == 0, col].dropna()
        if len(a) < 5:
            continue
        enr.append(dict(pc=k, family=name, n=len(a), median_loading=float(a.median()),
                        median_other=float(b.median()),
                        p=float(stats.mannwhitneyu(a, b).pvalue)))
E = pd.DataFrame(enr)
E["abs_delta"] = (E.median_loading - E.median_other).abs()
E = E.sort_values(["pc", "abs_delta"], ascending=[True, False])
E.to_csv(f"{OUT}/residual_pc_enrichment.csv", index=False)
print(E[E.pc <= 2].to_string(index=False))

top = {f"pc{k}": {
    "pos": LD.nlargest(15, f"resid_pc{k}").protein.tolist(),
    "neg": LD.nsmallest(15, f"resid_pc{k}").protein.tolist()} for k in range(1, 4)}

# ------------------------------------------- how much of the latent is each thing
def share(Z, cols):
    """variance of Z explained by a design matrix, averaged over latent dims"""
    A = np.c_[np.ones(len(Z)), cols]
    m = np.isfinite(A).all(1)
    A, Zm = A[m], Z[m]
    B = np.linalg.lstsq(A, Zm, rcond=None)[0]
    res = Zm - A @ B
    return float(1 - (res ** 2).sum() / ((Zm - Zm.mean(0)) ** 2).sum())

onehot = pd.get_dummies(pd.Series(lin)).to_numpy(float)[:, 1:]
parts = dict(
    lineage=share(Zp, onehot),
    rna_prediction=share(Zp, pred),
    depth=share(Zp, depth[:, None]),
    doubling=share(Zp, np.nan_to_num(dbl, nan=np.nanmedian(dbl))[:, None]),
    depth_and_doubling=share(Zp, np.c_[depth, np.nan_to_num(dbl, nan=np.nanmedian(dbl))]),
    residual_depth=share(R, depth[:, None]),
    residual_doubling=share(R, np.nan_to_num(dbl, nan=np.nanmedian(dbl))[:, None]),
    residual_lineage=share(R, onehot),
)
print(json.dumps(parts, indent=2))

rep = dict(n_lines=int(len(pm)), latent_dim=int(Zp.shape[1]),
           residual_var_share=[float(v) for v in var[:10]],
           participation_ratio=pr, isotropic_expectation=float(1 / R.shape[1]),
           variance_shares=parts, top_loading=top,
           covariates=CV.to_dict(orient="records"))
json.dump(rep, open(f"{OUT}/s14_report.json", "w"), indent=2)
print(json.dumps({k: v for k, v in rep.items() if k != "top_loading"}, indent=2)[:1500])
print("top PC1 +:", top["pc1"]["pos"])
print("top PC1 -:", top["pc1"]["neg"])
print("top PC2 +:", top["pc2"]["pos"])
print("top PC2 -:", top["pc2"]["neg"])
