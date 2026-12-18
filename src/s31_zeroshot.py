"""s31: can a protein's buffering be predicted from annotation alone, for a protein
we have never measured?

The proposal asked for per-gene terms predicted from protein features e_g, so that
unseen proteins can be scored.  Here the targets are the four per-protein
quantities this paper estimates --- the mRNA--protein correlation r_i, the
copy-number attenuation, the corrected within-tissue slope b_g, and the gap
between the leak-free protein state and the best RNA arm --- and the predictors
are split into what you can know without measuring the protein in this dataset
(sequence, localisation, complex membership, degree, gnomAD constraint) and what
you can only know by measuring it (abundance, detection rate, variability,
cross-platform agreement).

Three evaluations, all over proteins:
  1. 5-fold CV grouped by CORUM complex, so a protein is never scored by a model
     that saw a partner in the same complex;
  2. leave-one-family-out, which asks whether the annotation model generalises to
     a machine it has never seen rather than memorising family labels;
  3. permutation importance of the annotation-only model.
"""
import json, os, sys
import numpy as np, pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

R = sys.argv[1] if len(sys.argv) > 1 else "/scratch/users/xiangz/294Proj"
OUT = sys.argv[2] if len(sys.argv) > 2 else f"{R}/out/s31"
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(0)

F = pd.read_csv(f"{R}/out/s12/per_protein_features.csv")
L = pd.read_csv(f"{R}/data/ext/gnomad/lof_v211.bgz", sep="\t", compression="gzip")[
    ["gene", "oe_lof_upper", "pLI"]].drop_duplicates("gene").rename(
    columns={"gene": "protein", "oe_lof_upper": "loeuf"})
F = F.merge(L, on="protein", how="left")

# ---------------------------------------------------------------- targets
T13 = pd.read_csv(f"{R}/out/s13/dosage_attenuation.csv")
T13 = T13[T13.dosage_responsive == 1][["protein", "attenuation"]]

S23 = pd.read_csv(f"{R}/out/s23/slopes.csv")[["protein", "both_0.5"]].rename(columns={"both_0.5": "slope"})
S6 = pd.read_csv(f"{R}/out/s6lf/per_protein_gap.csv") if os.path.exists(f"{R}/out/s6lf/per_protein_gap.csv") else None
if S6 is not None:
    gc = [c for c in S6.columns if c.startswith("gap")][0]
    S6 = S6[["protein", gc]].rename(columns={gc: "gap_lf"})

D = F.merge(T13, on="protein", how="left").merge(S23, on="protein", how="left")
if S6 is not None:
    D = D.merge(S6, on="protein", how="left")
TARGETS = [("r", "mRNA--protein correlation"), ("attenuation", "copy-number attenuation"),
           ("slope", "corrected slope"), ("gap_lf" if S6 is not None else "gap", "protein-state gap")]

# ---------------------------------------------------------------- feature sets
SEQ = ["length", "gravy", "foldindex", "lowcomplex", "tm_windows", "f_K", "f_C", "f_M",
       "f_P", "f_DE", "nend_destab"]
LOC = ["loc_membrane", "loc_nucleus", "loc_mito", "loc_secreted", "loc_cytoplasm"]
NET = ["string_degree", "in_complex", "loeuf", "pLI"]
FAM = [c for c in D.columns if c.startswith("fam_")]
MEAS = ["abundance", "detection", "prot_sd", "rna_mean", "rna_sd", "cross_platform_r", "n"]
SETS = {"annotation": SEQ + LOC + NET + FAM, "no family labels": SEQ + LOC + NET,
        "measurement": MEAS, "all": SEQ + LOC + NET + FAM + MEAS}

# complex groups, so partners never straddle a fold
cx = {}
for line in open(f"{R}/data/ext/corum/corum_enrichr.gmt"):
    p = line.rstrip("\n").split("\t")
    if "(human)" not in p[0]:
        continue
    for g in p[2:]:
        cx.setdefault(g, p[0])
D["group"] = [cx.get(p, f"__single_{p}") for p in D.protein]

def cv_score(X, y, groups, model):
    gs = pd.Series(groups).astype("category").cat.codes.to_numpy()
    uniq = np.unique(gs); rng.shuffle(uniq)
    fold = {g: i % 5 for i, g in enumerate(uniq)}
    f = np.array([fold[g] for g in gs])
    pred = np.full(len(y), np.nan)
    for k in range(5):
        tr, te = f != k, f == k
        m = model()
        if isinstance(m, RidgeCV):
            sc = StandardScaler().fit(np.nan_to_num(X[tr]))
            m.fit(sc.transform(np.nan_to_num(X[tr])), y[tr])
            pred[te] = m.predict(sc.transform(np.nan_to_num(X[te])))
        else:
            m.fit(X[tr], y[tr]); pred[te] = m.predict(X[te])
    ok = np.isfinite(pred)
    ss = 1 - np.sum((y[ok]-pred[ok])**2)/np.sum((y[ok]-y[ok].mean())**2)
    return float(ss), float(stats.spearmanr(y[ok], pred[ok]).statistic), pred

gbm = lambda: HistGradientBoostingRegressor(max_depth=4, max_iter=300, learning_rate=.06,
                                            min_samples_leaf=25, l2_regularization=1.0,
                                            random_state=0)
ridge = lambda: RidgeCV(alphas=np.logspace(-2, 4, 25))

rep = {"n_proteins_total": int(len(D)), "feature_sets": {k: len(v) for k, v in SETS.items()}}
rows, preds = [], {}
for tgt, label in TARGETS:
    if tgt not in D.columns:
        continue
    d = D[np.isfinite(D[tgt])].copy()
    y = d[tgt].to_numpy(float)
    for sname, cols in SETS.items():
        cols = [c for c in cols if c in d.columns]
        X = d[cols].to_numpy(float)
        for mname, model in (("gbm", gbm), ("ridge", ridge)):
            r2, rho, pred = cv_score(X, y, d.group.to_numpy(), model)
            rows.append(dict(target=tgt, features=sname, model=mname, n=len(d),
                             r2=r2, spearman=rho))
            if mname == "gbm":
                preds[(tgt, sname)] = pd.DataFrame({"protein": d.protein.to_numpy(), "y": y, "pred": pred})
    print(tgt, "done", flush=True)
S = pd.DataFrame(rows); S.to_csv(f"{OUT}/cv_scores.csv", index=False)
print(S.pivot_table(index=["target", "features"], columns="model", values=["r2", "spearman"]).round(3).to_string(), flush=True)

# ---------------------------------------------------------------- leave-one-family-out
lofo = []
for tgt, _ in TARGETS:
    if tgt not in D.columns:
        continue
    d = D[np.isfinite(D[tgt])].copy(); y = d[tgt].to_numpy(float)
    cols = [c for c in SETS["no family labels"] if c in d.columns]      # no family labels at all
    X = d[cols].to_numpy(float)
    for fam in FAM:
        te = d[fam].to_numpy() == 1
        if te.sum() < 12:
            continue
        m = gbm(); m.fit(X[~te], y[~te]); p = m.predict(X[te])
        lofo.append(dict(target=tgt, family=fam[4:], n=int(te.sum()),
                         observed_median=float(np.median(y[te])),
                         predicted_median=float(np.median(p)),
                         population_median=float(np.median(y[~te])),
                         spearman_within=float(stats.spearmanr(y[te], p).statistic),
                         captured=float((np.median(p)-np.median(y[~te])) /
                                        (np.median(y[te])-np.median(y[~te]) + 1e-12))))
LF = pd.DataFrame(lofo); LF.to_csv(f"{OUT}/leave_one_family_out.csv", index=False)
print(LF.round(3).to_string(), flush=True)

# ---------------------------------------------------------------- permutation importance
imp = []
for tgt, _ in TARGETS:
    if tgt not in D.columns:
        continue
    d = D[np.isfinite(D[tgt])].copy(); y = d[tgt].to_numpy(float)
    cols = [c for c in SETS["annotation"] if c in d.columns]
    X = d[cols].to_numpy(float)
    gs = pd.Series(d.group.to_numpy()).astype("category").cat.codes.to_numpy()
    uniq = np.unique(gs); rng.shuffle(uniq); fold = {g: i % 5 for i, g in enumerate(uniq)}
    f = np.array([fold[g] for g in gs])
    base = np.zeros(len(cols)); cnt = 0
    for k in range(2):
        tr, te = f != k, f == k
        m = gbm(); m.fit(X[tr], y[tr])
        b = 1 - np.sum((y[te]-m.predict(X[te]))**2)/np.sum((y[te]-y[te].mean())**2)
        for j, c in enumerate(cols):
            Xp = X[te].copy(); Xp[:, j] = rng.permutation(Xp[:, j])
            bp = 1 - np.sum((y[te]-m.predict(Xp))**2)/np.sum((y[te]-y[te].mean())**2)
            base[j] += b - bp
        cnt += 1
    for j, c in enumerate(cols):
        imp.append(dict(target=tgt, feature=c, drop_in_r2=float(base[j]/cnt)))
I = pd.DataFrame(imp); I.to_csv(f"{OUT}/permutation_importance.csv", index=False)
for tgt, _ in TARGETS:
    s = I[I.target == tgt].nlargest(8, "drop_in_r2")
    if len(s):
        rep.setdefault("top_features", {})[tgt] = {r.feature: round(r.drop_in_r2, 4) for r in s.itertuples()}

rep["cv"] = {f"{r.target}|{r.features}|{r.model}": {"r2": round(r.r2, 4), "rho": round(r.spearman, 4), "n": int(r.n)}
             for r in S.itertuples()}
rep["lofo"] = {f"{r.target}|{r.family}": {"n": int(r.n), "obs": round(r.observed_median, 4),
                                          "pred": round(r.predicted_median, 4),
                                          "pop": round(r.population_median, 4),
                                          "captured": round(r.captured, 3),
                                          "rho": round(r.spearman_within, 3)}
               for r in LF.itertuples()}
json.dump(rep, open(f"{OUT}/s31_report.json", "w"), indent=1)
print(json.dumps({k: v for k, v in rep.items() if k != "cv"}, indent=1)[:3000])
