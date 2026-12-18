"""s29 -- the three sanity checks the proposal pre-specified, which nothing in the paper had run.

(1) secreted proteins should sit low in mesenchymal lines, because cell-pellet MS does not see
    what the cell exported.  Tested on protein-per-mRNA, so a transcriptional difference cannot
    produce the effect.
(2) 5'TOP proteins (ribosome, elongation factors) are translated under mTOR control, so their
    protein-per-mRNA should track proliferation; doubling time is the only mTOR proxy we have.
(3) MS batch against tissue: if batches are confounded with lineage, within-tissue comparisons
    inherit batch structure.  Measured as Cramer's V and as variance of protein PC1 explained.
Usage: python -I src/s29_sanity.py <projdir> <outdir>
"""
import sys, os, json, re, warnings
import numpy as np, pandas as pd
from scipy import stats
warnings.simplefilter("ignore")
R, OUT = sys.argv[1:3]; os.makedirs(OUT, exist_ok=True); rep = {}

prot = pd.read_csv(f"{R}/out/s1/proteins.csv").symbol.astype(str).to_numpy()
pm = pd.Index(pd.read_csv(f"{R}/out/s1/models.csv").model_id.astype(str))
m = pd.read_csv(f"{R}/out/rna/rna_models.csv"); tg = pd.read_csv(f"{R}/out/rna/rna_genes.csv").gene_symbol.astype(str).to_numpy()
T = np.load(f"{R}/out/rna/rna_tpm.npy").astype(np.float32); X = np.load(f"{R}/out/s1/X.npy")[pm.get_indexer(m.model_id.astype(str))]
tis = m.tissue.fillna("unknown").astype(str).to_numpy()
tf = {}; [tf.setdefault(s, i) for i, s in enumerate(tg)]; pf = {}; [pf.setdefault(s, i) for i, s in enumerate(prot)]
fin = np.isfinite(T).all(0)
kp = np.array([i for s, i in pf.items() if s in tf and fin[tf[s]] and T[:, tf[s]].std() > .05 and np.isfinite(X[:, i]).sum() >= 300])
S = prot[kp]; RNA = T[:, [tf[s] for s in S]].astype(np.float64); Y = X[:, kp].astype(np.float64); G = len(S)
vc = pd.Series(tis).value_counts(); keep_t = np.isin(tis, [t for t in vc.index if vc[t] >= 15 and t != "unknown"])
RNA, Y, tis = RNA[keep_t], Y[keep_t], tis[keep_t]; n = len(tis)
print(f"{n} lines, {G} proteins", flush=True)

# protein-per-mRNA: residual of protein on its own transcript, fitted across ALL lines (no tissue terms,
# because the tissue contrast is what we are testing), then z-scored per protein.
O = np.isfinite(Y); res = np.full_like(Y, np.nan)
for g in range(G):
    o = O[:, g]; x = RNA[o, g]; y = Y[o, g]
    b = np.cov(x, y, bias=True)[0, 1] / max(x.var(), 1e-9)
    e = y - (y.mean() + b * (x - x.mean())); res[o, g] = (e - e.mean()) / max(e.std(), 1e-9)

feat = pd.read_csv(f"{R}/out/s12/per_protein_features.csv").drop_duplicates("protein").set_index("protein")
sec = feat.loc_secreted.reindex(S).fillna(0).to_numpy() > .5
MES = ["Soft Tissue", "Bone"]                      # mesenchymal lineages in this panel
mes = np.isin(tis, MES)
D = pd.get_dummies(tis).to_numpy(float)
tm = (D.T @ np.where(O, res, 0)) / np.maximum(D.T @ O, 1)          # tissue x protein mean residual
tn = pd.get_dummies(tis).columns.to_numpy(); ism = np.isin(tn, MES)
d_sec = np.nanmean(tm[ism][:, sec], 0) - np.nanmean(tm[~ism][:, sec], 0)
d_oth = np.nanmean(tm[ism][:, ~sec], 0) - np.nanmean(tm[~ism][:, ~sec], 0)
u = stats.mannwhitneyu(d_sec[np.isfinite(d_sec)], d_oth[np.isfinite(d_oth)])
# and the transcript side, to show the prediction is about protein and not about expression
rz = np.where(O, (RNA - RNA.mean(0)) / (RNA.std(0) + 1e-9), np.nan)
tmr = (D.T @ np.nan_to_num(rz)) / np.maximum(D.T @ np.isfinite(rz), 1)
r_sec = np.nanmean(tmr[ism][:, sec], 0) - np.nanmean(tmr[~ism][:, sec], 0)
r_oth = np.nanmean(tmr[ism][:, ~sec], 0) - np.nanmean(tmr[~ism][:, ~sec], 0)
rep["secreted"] = {"n_secreted": int(sec.sum()), "n_other": int((~sec).sum()), "n_mes_lines": int(mes.sum()),
                   "protein_per_mrna_shift_secreted": float(np.nanmedian(d_sec)), "protein_per_mrna_shift_other": float(np.nanmedian(d_oth)),
                   "mwu_p": float(u.pvalue), "mrna_shift_secreted": float(np.nanmedian(r_sec)), "mrna_shift_other": float(np.nanmedian(r_oth))}
print("secreted", json.dumps(rep["secreted"]), flush=True)

# ---------------------------------------------------------------- 2. 5'TOP vs proliferation
TOP = re.compile(r"^(RPL|RPS)\d|^RPLP\d|^RPSA$|^EEF1A1$|^EEF1B2$|^EEF1D$|^EEF1G$|^EEF2$|^EIF3[A-F]$|^EIF4B$|^PABPC1$|^NPM1$|^RACK1$|^VIM$|^TPT1$|^NACA$|^HNRNPA1$")
top = np.array([bool(TOP.match(s)) for s in S])
gr = pd.read_csv(f"{R}/data/raw/growth_rate.csv").drop_duplicates("model_id").set_index("model_id").doubling_time_hours
dt = gr.reindex(m.model_id.astype(str)[keep_t]).to_numpy(float)
line_mean = lambda sel: np.array([np.nanmean(res[i, sel]) for i in range(n)])
ok = np.isfinite(dt)
mt, mo = line_mean(top), line_mean(~top)
rt = stats.spearmanr(dt[ok], mt[ok], nan_policy="omit"); ro = stats.spearmanr(dt[ok], mo[ok], nan_policy="omit")
rd = stats.spearmanr(dt[ok], (mt - mo)[ok], nan_policy="omit")
# sensitivity: the classic TOP set only (ribosomal proteins, elongation factors, PABPC1, RACK1, NPM1),
# dropping the TOP-like mRNAs whose status is debated and which include a mesenchymal marker
STRICT = re.compile(r"^(RPL|RPS)\d|^RPLP\d|^RPSA$|^EEF1A1$|^EEF1B2$|^EEF1D$|^EEF1G$|^EEF2$|^PABPC1$|^RACK1$|^NPM1$")
strict = np.array([bool(STRICT.match(s_)) for s_ in S]); ms = line_mean(strict)
rs = stats.spearmanr(dt[ok], (ms - mo)[ok], nan_policy="omit")
rep["top_mtor"] = {"n_strict": int(strict.sum()), "rho_strict_difference": float(rs.statistic), "p_strict": float(rs.pvalue),"n_top": int(top.sum()), "n_lines": int(ok.sum()), "rho_top_vs_doubling": float(rt.statistic), "p_top": float(rt.pvalue),
                   "rho_other_vs_doubling": float(ro.statistic), "p_other": float(ro.pvalue),
                   "rho_difference_vs_doubling": float(rd.statistic), "p_difference": float(rd.pvalue)}
print("top", json.dumps(rep["top_mtor"]), flush=True)

# ---------------------------------------------------------------- 3. MS batch against tissue
rp = pd.read_csv(f"{R}/data/ext/procan_rep/mapping_replicates.txt", sep="\t", low_memory=False)
rp = rp[~rp.SIDM.astype(str).str.startswith("Control")]
rp["tissue"] = rp.Tissue_type.astype(str)
def cramers_v(a, b):
    ct = pd.crosstab(a, b).to_numpy(); chi2 = stats.chi2_contingency(ct, correction=False)[0]
    nn = ct.sum(); k = min(ct.shape) - 1
    return float(np.sqrt(chi2 / (nn * max(k, 1)))), int(ct.shape[0]), int(ct.shape[1])
v_bt, nb, nt_ = cramers_v(rp.Batch.astype(str), rp.tissue)
v_it, ni, _ = cramers_v(rp.Instrument.astype(str), rp.tissue)
# variance of the released protein matrix's PC1 explained by batch vs by tissue, on lines we can map
first_batch = rp.drop_duplicates("SIDM").set_index("SIDM")
ids = m.model_id.astype(str)[keep_t].to_numpy()
bt = first_batch.Batch.reindex(ids).astype(str).to_numpy(); inst = first_batch.Instrument.reindex(ids).astype(str).to_numpy()
Z = np.where(O, (Y - np.nanmean(Y, 0)) / (np.nanstd(Y, 0) + 1e-9), 0.0)
U, sv, _ = np.linalg.svd(Z - Z.mean(0), full_matrices=False); pcs = U[:, :3] * sv[:3]
def eta2(lab, v):
    ok2 = (lab != "nan") & np.isfinite(v); lab, v = lab[ok2], v[ok2]
    d = pd.get_dummies(lab).to_numpy(float); mu = (d.T @ v) / np.maximum(d.sum(0), 1)
    return float(((d @ mu - v.mean()) ** 2).sum() / max(((v - v.mean()) ** 2).sum(), 1e-9))
rep["batch"] = {"n_runs": int(len(rp)), "n_batches": nb, "n_instruments": ni, "cramers_v_batch_tissue": v_bt,
                "cramers_v_instrument_tissue": v_it,
                "pc_eta2": {f"PC{i+1}": {"batch": eta2(bt, pcs[:, i]), "instrument": eta2(inst, pcs[:, i]), "tissue": eta2(tis, pcs[:, i])} for i in range(3)},
                "var_share_pc": [float(x) for x in (sv[:3] ** 2 / (sv ** 2).sum())]}
print("batch", json.dumps(rep["batch"]), flush=True)
json.dump(rep, open(f"{OUT}/s29_report.json", "w"), indent=1)
dpm = np.empty(G); dpm[sec] = d_sec; dpm[~sec] = d_oth
dmr = np.empty(G); dmr[sec] = r_sec; dmr[~sec] = r_oth
pd.DataFrame({"protein": S, "secreted": sec, "top": top, "mes_minus_other_protein_per_mrna": dpm,
              "mes_minus_other_mrna": dmr}).to_csv(f"{OUT}/sanity_per_protein.csv", index=False)
print("S29 DONE")
