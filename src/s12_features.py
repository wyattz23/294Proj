"""S12. Per-protein RNA-protein agreement and its determinants.

Question: *why* do mRNA and protein disagree for particular genes?

Three parts:
  (a) r_i, the across-line correlation between a gene's own mRNA and its protein.
  (b) Disattenuation: how much of a low r_i is just measurement noise?  The
      ProCan-CCLE cross-platform correlation estimates protein reliability, so
      r_true >= r_obs / sqrt(rel_prot * rel_rna).  With rel_rna = 1 this is a
      strict lower bound on the true correlation.
  (c) What predicts r_i: sequence/structure proxies, complex membership,
      abundance, detection.  Univariate, partial (controlling abundance and
      detection), and a cross-validated multivariate model.
"""
import json, re, gzip, sys
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold

ROOT = "/scratch/users/xiangz/294Proj"
OUT = f"{ROOT}/out/s12"
import os; os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- load
X = np.load(f"{ROOT}/out/s1/X.npy")                       # 948 x 8453 log2
prot = pd.read_csv(f"{ROOT}/out/s1/proteins.csv")
pmod = pd.read_csv(f"{ROOT}/out/s1/models.csv")
T = np.load(f"{ROOT}/out/rna/rna_tpm.npy")                # 923 x 32620
tg = pd.read_csv(f"{ROOT}/out/rna/rna_genes.csv")
rmod = pd.read_csv(f"{ROOT}/out/rna/rna_models.csv")

# align lines
common = pd.Index(pmod.model_id).intersection(pd.Index(rmod.model_id))
pi = pd.Index(pmod.model_id).get_indexer(common)
ri = pd.Index(rmod.model_id).get_indexer(common)
Xc, Tc = X[pi], T[ri].copy()  # release is already log2(TPM+1)
print(f"paired lines: {len(common)}  proteins: {Xc.shape[1]}  transcripts: {Tc.shape[1]}")

# drop the 51 NaN transcripts of the merged release
ok_tx = np.isfinite(Tc).all(0)
Tc, tg = Tc[:, ok_tx], tg.loc[ok_tx].reset_index(drop=True)

# map protein symbol -> transcript column
tx_of = {s: j for j, s in enumerate(tg.gene_symbol)}
sym = prot.symbol.to_numpy().astype(str)
jtx = np.array([tx_of.get(s, -1) for s in sym])
print(f"proteins with an own transcript: {(jtx >= 0).sum()}")

# ---------------------------------------------------------------- (a) r_i
MINN = 100
rows = []
for i in range(Xc.shape[1]):
    if jtx[i] < 0:
        continue
    x, t = Xc[:, i], Tc[:, jtx[i]]
    m = np.isfinite(x)
    n = int(m.sum())
    if n < MINN:
        continue
    xs, ts = x[m], t[m]
    if xs.std() < 1e-8 or ts.std() < 1e-8:
        continue
    rows.append((sym[i], prot.uniprot.iloc[i], n,
                 float(np.corrcoef(xs, ts)[0, 1]),
                 float(stats.spearmanr(xs, ts).statistic),
                 float(m.mean()), float(np.nanmean(x)), float(np.nanstd(x)),
                 float(ts.mean()), float(ts.std())))
F = pd.DataFrame(rows, columns=["protein", "uniprot", "n", "r", "rho", "detection",
                                "abundance", "prot_sd", "rna_mean", "rna_sd"])
F = F.drop_duplicates("protein").reset_index(drop=True)
print(f"scored proteins: {len(F)}   median r = {F.r.median():.3f}")

# ---------------------------------------------------------------- (b) reliability
ceil = pd.read_csv(f"{ROOT}/out/s9/cross_platform_ceiling.csv")
F = F.merge(ceil[["protein", "cross_platform_r"]], on="protein", how="left")
rel = F.cross_platform_r.clip(lower=0.05, upper=0.99)
F["r_disatt"] = (F.r / np.sqrt(rel)).clip(-1.5, 1.5)        # rel_rna = 1 (bound)
F["r_disatt_090"] = (F.r / np.sqrt(rel * 0.90)).clip(-1.5, 1.5)
has = F.cross_platform_r.notna()

# ---------------------------------------------------------------- features
# sequence features from the human reviewed proteome
KD = dict(zip("AVLIPFWMGSTCYNQDEKRH",
              [1.8, 4.2, 3.8, 4.5, -1.6, 2.8, -0.9, 1.9, -0.4, -0.8,
               -0.7, 2.5, -1.3, -3.5, -3.5, -3.5, -3.5, -3.9, -4.5, -3.2]))
KDN = {k: (v + 4.5) / 9.0 for k, v in KD.items()}           # 0-1 for FoldIndex
DESTAB = set("RKHFWYLIND")                                  # N-end rule, destabilising

def seqfeat(s):
    L = len(s)
    if L < 20:
        return None
    c = {a: s.count(a) / L for a in set(s)}
    h = np.mean([KDN.get(a, 0.5) for a in s])
    net = abs(sum(c.get(a, 0) for a in "DE") - sum(c.get(a, 0) for a in "KR"))
    fold = 2.785 * h - net - 1.151                           # Prilusky 2005 FoldIndex
    # low-complexity: Shannon entropy in 20-aa windows
    ent = []
    for k in range(0, L - 20, 10):
        w = s[k:k + 20]
        p = np.array([w.count(a) for a in set(w)], float) / 20
        ent.append(-(p * np.log2(p)).sum())
    lc = float(np.mean(np.array(ent) < 3.0)) if ent else 0.0
    # transmembrane proxy: hydrophobic 19-mers
    tm = 0
    for k in range(0, L - 19):
        if np.mean([KD.get(a, 0) for a in s[k:k + 19]]) > 1.6:
            tm += 1
    nterm = s[1] if s.startswith("M") and L > 1 else s[0]
    return dict(length=L, gravy=float(np.mean([KD.get(a, 0) for a in s])),
                foldindex=float(fold), lowcomplex=lc, tm_windows=int(tm > 0),
                f_K=c.get("K", 0), f_C=c.get("C", 0), f_M=c.get("M", 0),
                f_P=c.get("P", 0), f_DE=sum(c.get(a, 0) for a in "DE"),
                nend_destab=int(nterm in DESTAB))

up = pd.read_csv(f"{ROOT}/data/annot/human_sp.tsv.gz", sep="\t", low_memory=False)
up.columns = [c.strip() for c in up.columns]
seqcol = [c for c in up.columns if c.lower() == "sequence"][0]
acc = [c for c in up.columns if c.lower() in ("entry", "accession")][0]
loccol = [c for c in up.columns if "subcellular" in c.lower()]
print(f"uniprot rows {len(up)}; cols {list(up.columns)}")

sf, locs = {}, {}
for _, rr in up.iterrows():
    s = rr[seqcol]
    if not isinstance(s, str):
        continue
    d = seqfeat(s)
    if d:
        sf[rr[acc]] = d
    if loccol:
        L = rr[loccol[0]]
        locs[rr[acc]] = L if isinstance(L, str) else ""

SF = pd.DataFrame.from_dict(sf, orient="index")
SF.index.name = "uniprot"
F = F.merge(SF.reset_index(), on="uniprot", how="left")
print(f"sequence features matched: {F.length.notna().sum()} / {len(F)}")

# subcellular compartment flags
def hasloc(u, pat):
    s = locs.get(u, "")
    return int(bool(re.search(pat, s, re.I))) if s else np.nan
for name, pat in [("loc_membrane", r"\bmembrane\b"), ("loc_nucleus", r"\bnucleus\b"),
                  ("loc_mito", r"mitochondri"), ("loc_secreted", r"\bsecreted\b"),
                  ("loc_cytoplasm", r"cytoplasm")]:
    F[name] = [hasloc(u, pat) for u in F.uniprot]

# STRING physical degree (already computed in s6)
gap = pd.read_csv(f"{ROOT}/out/s6lf/per_protein_gap.csv")
F = F.merge(gap[["protein", "string_degree", "gap", "prot_latent", "own_rna"]],
            on="protein", how="left")

# curated families
FAM = [("ribosome", r"^RP[LS]\d|^RPLP|^RPSA$"), ("mitoribosome", r"^MRP[LS]\d"),
       ("proteasome", r"^PSM[ABCDE]"), ("chaperonin", r"^CCT\d|^TCP1$"),
       ("prefoldin", r"^PFDN"), ("eif", r"^EIF\d"), ("histone", r"^H[1234]-|^HIST"),
       ("collagen", r"^COL\d"), ("keratin", r"^KRT\d"), ("hla", r"^HLA-"),
       ("interferon", r"^IFI|^ISG\d|^MX[12]$|^OAS\d"),
       ("oxphos", r"^NDUF|^UQCR|^COX\d|^ATP5"), ("spliceosome", r"^SNRP|^SF3[AB]")]
for name, pat in FAM:
    F[f"fam_{name}"] = F.protein.str.match(pat).astype(int)
F["in_complex"] = (F.string_degree.fillna(0) >= 20).astype(int)

F.to_csv(f"{OUT}/per_protein_features.csv", index=False)

# ---------------------------------------------------------------- (c) determinants
feats = ["abundance", "detection", "prot_sd", "rna_mean", "rna_sd", "string_degree",
         "length", "gravy", "foldindex", "lowcomplex", "tm_windows", "f_K", "f_C",
         "f_M", "f_P", "f_DE", "nend_destab", "loc_membrane", "loc_nucleus",
         "loc_mito", "loc_secreted", "loc_cytoplasm"]
feats = [f for f in feats if f in F.columns and F[f].notna().sum() > 0.5 * len(F)]

uni = []
for f in feats:
    m = F[f].notna() & F.r.notna()
    if m.sum() < 100:
        continue
    s = stats.spearmanr(F.loc[m, f], F.loc[m, "r"])
    # partial, controlling abundance + detection, by residualising both on ranks
    Z = F.loc[m, ["abundance", "detection"]].to_numpy()
    Z = np.c_[np.ones(len(Z)), stats.rankdata(Z[:, 0]), stats.rankdata(Z[:, 1])]
    def resid(v):
        v = stats.rankdata(v)
        return v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
    ps = stats.spearmanr(resid(F.loc[m, f]), resid(F.loc[m, "r"]))
    uni.append(dict(feature=f, n=int(m.sum()), rho=float(s.statistic),
                    p=float(s.pvalue), partial_rho=float(ps.statistic),
                    partial_p=float(ps.pvalue)))
U = pd.DataFrame(uni).sort_values("rho", key=abs, ascending=False)
U.to_csv(f"{OUT}/univariate.csv", index=False)
print(U.to_string(index=False))

# multivariate, cross-validated
sub = F.dropna(subset=feats + ["r"]).reset_index(drop=True)
Xf = sub[feats].to_numpy(float)
y = sub.r.to_numpy(float)
kf = KFold(5, shuffle=True, random_state=0)
pred_g = np.zeros_like(y); pred_r = np.zeros_like(y)
for tr, te in kf.split(Xf):
    mu, sd = Xf[tr].mean(0), Xf[tr].std(0) + 1e-9
    g = HistGradientBoostingRegressor(max_depth=4, max_iter=400,
                                      learning_rate=0.05, random_state=0)
    g.fit(Xf[tr], y[tr]); pred_g[te] = g.predict(Xf[te])
    rr = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit((Xf[tr] - mu) / sd, y[tr])
    pred_r[te] = rr.predict((Xf[te] - mu) / sd)
def r2(p): return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())
print(f"CV R2 predicting r_i:  gbm {r2(pred_g):.3f}   ridge {r2(pred_r):.3f}  (n={len(y)})")

# family contrasts
famrows = []
for name, _ in FAM + [("in_complex", None)]:
    col = f"fam_{name}" if name != "in_complex" else "in_complex"
    if col not in F:
        continue
    a = F.loc[F[col] == 1, "r"].dropna()
    b = F.loc[F[col] == 0, "r"].dropna()
    if len(a) < 5:
        continue
    famrows.append(dict(family=name, n=len(a), median_r=float(a.median()),
                        median_r_other=float(b.median()),
                        delta=float(a.median() - b.median()),
                        mwu_p=float(stats.mannwhitneyu(a, b).pvalue),
                        median_gap=float(F.loc[F[col] == 1, "gap"].median())))
FAMD = pd.DataFrame(famrows).sort_values("delta")
FAMD.to_csv(f"{OUT}/family_contrasts.csv", index=False)
print(FAMD.to_string(index=False))

rep = dict(
    n_paired_lines=int(len(common)), n_proteins_scored=int(len(F)),
    r_median=float(F.r.median()), r_q=[float(q) for q in F.r.quantile([.1, .25, .75, .9])],
    rho_median=float(F.rho.median()),
    frac_r_below_0=float((F.r < 0).mean()), frac_r_above_05=float((F.r > 0.5).mean()),
    n_with_reliability=int(has.sum()),
    r_median_rel_subset=float(F.loc[has, "r"].median()),
    r_disatt_median=float(F.loc[has, "r_disatt"].median()),
    r_disatt_median_090=float(F.loc[has, "r_disatt_090"].median()),
    frac_disatt_below_03=float((F.loc[has, "r_disatt"] < 0.3).mean()),
    cv_r2_gbm=r2(pred_g), cv_r2_ridge=r2(pred_r), n_multivariate=int(len(y)),
    spearman_r_vs_gap=float(stats.spearmanr(F.r, F.gap, nan_policy="omit").statistic),
    spearman_r_vs_reliability=float(stats.spearmanr(F.r, F.cross_platform_r,
                                                    nan_policy="omit").statistic),
)
json.dump(rep, open(f"{OUT}/s12_report.json", "w"), indent=2)
print(json.dumps(rep, indent=2))
