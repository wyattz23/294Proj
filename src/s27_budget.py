"""s27 -- the proposal's title question as a variance budget.

Within-tissue variance of a protein's ProCan line mean, on lines both labs measured, split into
  ms_noise      1 - split-half reliability (Spearman-Brown) across instrument-disjoint runs
  rna           out-of-fold R2 of own RNA + 8 RNA PCs (5-fold by line, inside the tissue-centred data)
  stable        not RNA-predictable AND shared with the other laboratory's measurement
  lab_specific  repeatable in ProCan, not RNA-predictable, not shared: culture, preparation, chemistry
'stable' uses the two-measurement ICC argument: residual correlation r between labs estimates the shared
fraction of residual variance if the labs are equally good; bounds with all error in one lab are reported.
Usage: python -I src/s27_budget.py <projdir> <outdir>"""
import sys, os, json, warnings
import numpy as np, pandas as pd
from scipy import stats
warnings.simplefilter("ignore"); R, OUT = sys.argv[1:3]; os.makedirs(OUT, exist_ok=True); rng = np.random.default_rng(0)
prot = pd.read_csv(f"{R}/out/s1/proteins.csv").symbol.astype(str).to_numpy(); pm = pd.Index(pd.read_csv(f"{R}/out/s1/models.csv").model_id.astype(str)); rm = pd.read_csv(f"{R}/out/rna/rna_models.csv"); tg = pd.read_csv(f"{R}/out/rna/rna_genes.csv").gene_symbol.astype(str).to_numpy(); T = np.load(f"{R}/out/rna/rna_tpm.npy")
cm = pd.Index(pd.read_csv(f"{R}/out/ccle/ccle_models.csv").model_id.astype(str)); ids = rm.model_id.astype(str); ci = cm.get_indexer(ids); tis = rm.tissue.fillna("unknown").astype(str).to_numpy(); vc = pd.Series(tis[ci >= 0]).value_counts(); L = np.where((ci >= 0) & np.isin(tis, vc[vc >= 5].index) & (tis != "unknown"))[0]; xi = pm.get_indexer(ids)[L]
X = np.load(f"{R}/out/s1/X.npy")[xi]; A = np.load(f"{R}/out/s21/half_A.npy")[xi]; B = np.load(f"{R}/out/s21/half_B.npy")[xi]; C = np.load(f"{R}/out/ccle/ccle_X.npy")[ci[L]]
tf = {}; [tf.setdefault(s, i) for i, s in enumerate(tg)]; fin = np.isfinite(T).all(0); D = pd.get_dummies(tis[L]).to_numpy(float); H = T[L][:, np.argsort(-np.where(fin, T.std(0), 0))[:4000]]; H = (H-H.mean(0))/(H.std(0)+1e-6); H = H-D @ np.linalg.lstsq(D, H, rcond=None)[0]; U, s, _ = np.linalg.svd(H, full_matrices=False); P = U[:, :8]*s[:8]; P /= P.std(0); fold = rng.permutation(len(L)) % 5
def rtis(y, d): d = d[:, d.sum(0) > 0]; return y-d @ np.linalg.lstsq(d, y, rcond=None)[0]
rows = []; seen = set()
for g, sy in enumerate(prot):
    if sy in seen or sy not in tf or not fin[tf[sy]]: continue
    seen.add(sy); o = np.isfinite(X[:, g]) & np.isfinite(C[:, g])
    if o.sum() < 100: continue
    d = D[o]; x, c = rtis(X[o, g], d), rtis(C[o, g], d); h = np.isfinite(A[:, g]) & np.isfinite(B[:, g])
    if h.sum() < 100: continue
    rh = np.corrcoef(rtis(A[h, g], D[h]), rtis(B[h, g], D[h]))[0, 1]; rel = 2*rh/(1+rh) if rh > 0 else 0.
    f = np.column_stack([rtis(T[L][o, tf[sy]], d), P[o]]); f = (f-f.mean(0))/(f.std(0)+1e-9); k = fold[o]; ex, ec = np.zeros(o.sum()), np.zeros(o.sum())
    for v in range(5):
        tr = k != v; Q = np.linalg.solve(f[tr].T @ f[tr]+5*np.eye(9), f[tr].T); ex[~tr] = x[~tr]-x[tr].mean()-f[~tr] @ (Q @ (x[tr]-x[tr].mean())); ec[~tr] = c[~tr]-c[tr].mean()-f[~tr] @ (Q @ (c[tr]-c[tr].mean()))
    R2 = 1-(ex**2).sum()/((x-x.mean())**2).sum(); r = np.corrcoef(ex, ec)[0, 1]; R2c = 1-(ec**2).sum()/((c-c.mean())**2).sum(); rows.append((sy, int(o.sum()), rel, R2, R2c, np.corrcoef(x, c)[0, 1], r))
F = pd.DataFrame(rows, columns=["protein", "n", "ms_rel", "R2_rna", "R2_rna_ccle", "r_cross_lab", "r_resid_cross_lab"]); F["ms_noise"] = 1-F.ms_rel; F["rna"] = F.R2_rna; rs = F.r_resid_cross_lab
F["stable"] = (1-F.rna)*rs; F["stable_low"] = (1-F.rna)*np.sign(rs)*rs**2; F["lab_specific"] = 1-F.ms_noise-F.rna-F.stable
corum = {g for l in open(f"{R}/data/ext/corum/corum_enrichr.gmt") if "(human)" in l.split("\t")[0] for g in l.rstrip("\n").split("\t")[2:]}; F["corum"] = F.protein.isin(corum).astype(int); F.to_csv(f"{OUT}/budget.csv", index=False)
cols = ["ms_noise", "rna", "stable", "lab_specific", "stable_low", "ms_rel", "r_cross_lab", "r_resid_cross_lab"]; rep = {}
for nm, d in (("all", F), ("corum", F[F.corum == 1]), ("other", F[F.corum == 0]), ("well_measured", F[F.ms_rel > .8])):
    bs = np.array([d[cols].iloc[rng.integers(0, len(d), len(d))].mean() for _ in range(1000)]); rep[nm] = {"n": len(d), **{c: {"mean": float(d[c].mean()), "median": float(d[c].median()), "lo": float(np.quantile(bs[:, i], .025)), "hi": float(np.quantile(bs[:, i], .975))} for i, c in enumerate(cols)}}
    den = d.rna.mean()+d.stable.mean(); rep[nm]["share_of_lab_invariant_signal_explained_by_rna"] = float(d.rna.mean()/den); rep[nm]["frac_stable_gt_rna"] = float((d.stable > d.rna).mean())
rep["n_lines"] = len(L); json.dump(rep, open(f"{OUT}/s27_report.json", "w"), indent=1)
for k in ("all", "corum", "other", "well_measured"): print(k, rep[k]["n"], {c: round(rep[k][c]["mean"], 3) for c in cols}, round(rep[k]["share_of_lab_invariant_signal_explained_by_rna"], 3), round(rep[k]["frac_stable_gt_rna"], 3))
