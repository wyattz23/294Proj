"""s24 -- tissue-to-tissue transfer. (1) pre-specified replication, on lines the first attempt never
used, of "small-cell lung teaches neuroblastoma"; (2) size-matched train-on-A/test-on-B matrix.
Usage: python -I src/s24_tissue.py <projdir> <outdir> [n_random]"""
import sys, os, json
import numpy as np, pandas as pd, warnings
from scipy import stats
warnings.simplefilter("ignore"); R, OUT = sys.argv[1:3]; NB = int(sys.argv[3]) if len(sys.argv) > 3 else 200
os.makedirs(OUT, exist_ok=True); rng = np.random.default_rng(0); ALPHA = 5.0; rep = {}
prot = pd.read_csv(f"{R}/out/s1/proteins.csv").symbol.astype(str).to_numpy(); pm = pd.Index(pd.read_csv(f"{R}/out/s1/models.csv").model_id.astype(str))
m = pd.read_csv(f"{R}/out/rna/rna_models.csv"); tg = pd.read_csv(f"{R}/out/rna/rna_genes.csv").gene_symbol.astype(str).to_numpy()
ml = pd.read_csv(f"{R}/data/raw/model_list.csv", low_memory=False).drop_duplicates("model_id").set_index("model_id").patient_id
m["patient"] = ml.reindex(m.model_id).values; T = np.load(f"{R}/out/rna/rna_tpm.npy").astype(np.float32); X = np.load(f"{R}/out/s1/X.npy")[pm.get_indexer(m.model_id.astype(str))]
tf = {}; [tf.setdefault(s, i) for i, s in enumerate(tg)]; pf = {}; [pf.setdefault(s, i) for i, s in enumerate(prot)]; fin = np.isfinite(T).all(0)
kp = np.array([i for s, i in pf.items() if s in tf and fin[tf[s]] and T[:, tf[s]].std() > .05]); S = prot[kp]; RNA = T[:, [tf[s] for s in S]]; X = X[:, kp]; HV = T[:, np.argsort(-np.where(fin, T.std(0), 0))[:4000]]; G = len(S)

def fitpred(tr, te, npc, min_tr):
    """Fit own RNA + npc training PCs on tr; predict te. Protein z-scored on tr."""
    Y = X[tr]; O = np.isfinite(Y); n = O.sum(0); mu, sd = np.nanmean(Y, 0), np.nanstd(Y, 0); good = (n >= min_tr) & (sd > 1e-3)
    h = HV[tr]; hm, hs = h.mean(0), h.std(0)+1e-6; _, _, Vt = np.linalg.svd((h-hm)/hs, full_matrices=False); P = ((h-hm)/hs) @ Vt[:npc].T; ps = P.std(0); P /= ps; Q = ((HV[te]-hm)/hs) @ Vt[:npc].T/ps
    rm_, rs = RNA[tr].mean(0), RNA[tr].std(0)+1e-3; ow, oq = (RNA[tr]-rm_)/rs, (RNA[te]-rm_)/rs
    Ztr = np.column_stack([P, np.ones(len(P))]).astype(np.float32); Zte = np.column_stack([Q, np.ones(len(Q))]).astype(np.float32); M = O.astype(np.float32); y = np.where(O, (Y-mu)/np.where(good, sd, 1), 0).astype(np.float32); p = npc+2
    A = np.zeros((G, p, p)); b = np.zeros((G, p)); ZZ = np.einsum("np,nq->npq", Ztr, Ztr).reshape(len(Ztr), -1); A[:, 1:, 1:] = (M.T @ ZZ).reshape(G, p-1, p-1)
    c = (M*ow).T @ Ztr; A[:, 0, 1:] = c; A[:, 1:, 0] = c; A[:, 0, 0] = (M*ow*ow).sum(0); b[:, 0] = (ow*y).sum(0); b[:, 1:] = y.T @ Ztr
    pen = np.eye(p)*ALPHA; pen[-1, -1] = 1e-3; w = np.linalg.solve(A+pen, b[:, :, None])[:, :, 0]; return oq*w[:, 0]+Zte @ w[:, 1:].T, mu, sd, good
def score(pr, mu, sd, good, te, min_te):
    Y = (X[te]-mu)/np.where(good, sd, 1); O = np.isfinite(Y); n = np.maximum(O.sum(0), 1); y = np.where(O, Y, 0); ym = y.sum(0)/n; pm_ = np.where(O, pr, 0).sum(0)/n; ss = np.where(O, (y-ym)**2, 0).sum(0); k = good & (O.sum(0) >= min_te) & (ss > 1e-6)
    a, b = np.where(O, pr-pm_, 0), np.where(O, y-ym, 0); r = (a*b).sum(0)/np.sqrt((a**2).sum(0)*(b**2).sum(0)+1e-12)
    R2 = 1-np.where(O, (y-pr)**2, 0).sum(0)/np.where(ss > 0, ss, 1); sl = 1-((a-b)**2).sum(0)/np.where(ss > 0, ss, 1)
    return tuple(np.where(k, v, np.nan) for v in (R2, r, sl))

# ------------------------------------------------------------------ 1. replication
ct = m.cancer_type.astype(str); br = (m.data_source == "Broad").to_numpy(); nb = (ct == "Neuroblastoma").to_numpy(); sc = (ct == "Small Cell Lung Carcinoma").to_numpy(); ns = (ct == "Non-Small Cell Lung Carcinoma").to_numpy()
def replicate(cohort, label, n_rand):
    old = set(m.patient[(~cohort) & (nb | sc)].dropna()); te = np.where(cohort & nb & ~m.patient.isin(old))[0]; tp = set(m.patient[te].dropna()); pool = np.where(cohort & ~nb & ~m.patient.isin(tp).to_numpy())[0]
    S_ = np.array([i for i in pool if sc[i] and m.patient[i] not in old]); rest = np.array([i for i in pool if not sc[i]]); base_pool = np.r_[rest, S_]; mt = max(6, int(.7*len(te)))
    f = lambda tr: score(*fitpred(np.sort(tr), te, 8, 50), te, mt)[:2]; full = f(base_pool); loss = lambda s: [float(np.nanmedian(a-b)) for a, b in zip(full, s)]
    obs = loss(f(np.setdiff1d(base_pool, S_))); rd, nsl = [], []
    for b in range(n_rand): rd.append(loss(f(np.setdiff1d(base_pool, rng.choice(rest, len(S_), replace=False)))))
    nsp = rest[ns[rest]]
    if len(nsp) >= len(S_):
        for b in range(20): nsl.append(loss(f(np.setdiff1d(base_pool, rng.choice(nsp, len(S_), replace=False)))))
    rd = np.array(rd); np.savez(f"{OUT}/null_{label}.npz", random=rd, sclc=np.array(obs), nsclc=np.array(nsl)); o = {"n_test": len(te), "n_sclc": len(S_), "n_train": len(base_pool), "n_proteins": int(np.isfinite(full[0]).sum())}
    for i, k in enumerate(("R2", "r")): o[k] = {"full": float(np.nanmedian(full[i])), "loss_sclc": obs[i], "loss_random": float(np.median(rd[:, i])), "excess": obs[i]-float(np.median(rd[:, i])), "p": float((1+(rd[:, i] >= obs[i]).sum())/(1+n_rand)), "loss_nsclc": float(np.median(np.array(nsl)[:, i])) if nsl else None}
    rep[label] = o; print(label, json.dumps(o, indent=1), flush=True); json.dump(rep, open(f"{OUT}/s24_report.json", "w"), indent=1)
replicate(br, "replication_new_lines", NB); replicate(~br, "attempt_cohort_lines", NB)

# ------------------------------------------------------------------ 2. size-matched A -> B
if os.environ.get("S24_PART1"): sys.exit()
vc = m.tissue.value_counts(); tis = [t for t in vc.index if vc[t] >= 18]; idx = {t: np.where(m.tissue == t)[0] for t in tis}; K = 15; NREP = 10; k = len(tis); Mx = {q: np.full((k, k), np.nan) for q in ("R2", "r", "slope")}; acc = np.zeros((k, k, 3)); cn = np.zeros((k, k, 3))
for a, A in enumerate(tis):
    for _ in range(NREP):
        tr = np.sort(rng.choice(idx[A], K, replace=False))
        pr, mu, sd, good = fitpred(tr, np.arange(len(m)), 2, 12)
        for b, B in enumerate(tis):
            if a == b: continue
            s = score(pr[idx[B]], mu, sd, good, idx[B], 10); acc[a, b] += [np.nanmedian(v) for v in s]; cn[a, b] += 1
    print("source", A, flush=True)
W = acc/np.where(cn > 0, cn, np.nan); cenR = np.array([HV[idx[t]].mean(0) for t in tis]); Xz = (X-np.nanmean(X, 0))/np.nanstd(X, 0); cenP = np.array([np.nan_to_num(np.nanmean(Xz[idx[t]], 0)) for t in tis]); dR = 1-np.corrcoef(cenR-cenR.mean(0)); dP = 1-np.corrcoef(cenP-cenP.mean(0))
germ = {"Lung": "endo", "Haematopoietic and Lymphoid": "meso", "Central Nervous System": "ecto", "Skin": "ecto", "Breast": "ecto", "Large Intestine": "endo", "Bone": "meso", "Ovary": "meso", "Head and Neck": None, "Esophagus": "endo", "Kidney": "meso", "Pancreas": "endo", "Peripheral Nervous System": "ecto", "Stomach": "endo", "Soft Tissue": "meso", "Bladder": "endo", "Thyroid": "endo", "Liver": "endo"}
g = np.array([germ.get(t) or "" for t in tis]); gd = np.where((g[:, None] != "") & (g[None] != ""), (g[:, None] != g[None]).astype(float), np.nan); off = ~np.eye(k, dtype=bool)
def mantel(Wq, D, B=5000):
    def stat(Dm):                     # rank correlation with the target-tissue (column) difficulty removed
        o = off & np.isfinite(Dm); w = np.where(o, Wq, np.nan); w = w-np.nanmean(w, 0); return stats.spearmanr(w[o], Dm[o]).statistic
    s = stat(D); nl = [stat(D[np.ix_(q, q)]) for q in (rng.permutation(k) for _ in range(B))]; return {"rho": float(s), "p": float((1+(np.abs(nl) >= abs(s)).sum())/(1+B))}
rep["matrix"] = {"tissues": tis, "lines_per_source": K, "repeats": NREP}
for i, q in enumerate(("R2", "r", "slope")):
    w = W[:, :, i]; pd.DataFrame(w, index=tis, columns=tis).to_csv(f"{OUT}/A_to_B_{q}.csv"); rep["matrix"][q] = {"median": float(np.nanmedian(w)), "rna_distance": mantel(w, dR), "protein_distance": mantel(w, dP), "germ_layer_differs": mantel(w, gd), "best_source": {tis[j]: round(float(np.nanmean(w[j])), 4) for j in np.argsort(-np.nanmean(w, 1))[:4]}, "hardest_target": {tis[j]: round(float(np.nanmean(w[:, j])), 4) for j in np.argsort(np.nanmean(w, 0))[:4]}}
json.dump(rep, open(f"{OUT}/s24_report.json", "w"), indent=1); print(json.dumps(rep["matrix"], indent=1))
