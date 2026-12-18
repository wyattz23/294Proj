"""s28 -- is transcript selection regulation, or tissue recognition? (proposal question 1; cf. arXiv:2609.24004)

For every protein: ridge on its 30 most correlated transcripts (from the 4,000 most variable) against ridge on
its own transcript, under four protocols with identical estimators:
  in_sample   select, fit and score on all lines
  leaky_cv    select on ALL lines, then 5-fold CV of the fit only
  nested_cv   select and fit inside each random training fold
  lolo        select and fit with the scored lineage absent
R2 is reported against the global mean (what a tissue recogniser can win) and against the lineage's own mean.
Usage: python -I src/s28_screened.py <projdir> <outdir>"""
import sys, os, json, warnings
import numpy as np, pandas as pd
warnings.simplefilter("ignore"); R, OUT = sys.argv[1:3]; os.makedirs(OUT, exist_ok=True); rng = np.random.default_rng(0); TOP, ALPHA = 30, 10.
prot = pd.read_csv(f"{R}/out/s1/proteins.csv").symbol.astype(str).to_numpy(); pm = pd.Index(pd.read_csv(f"{R}/out/s1/models.csv").model_id.astype(str)); m = pd.read_csv(f"{R}/out/rna/rna_models.csv"); tg = pd.read_csv(f"{R}/out/rna/rna_genes.csv").gene_symbol.astype(str).to_numpy(); T = np.load(f"{R}/out/rna/rna_tpm.npy").astype(np.float32); X = np.load(f"{R}/out/s1/X.npy")[pm.get_indexer(m.model_id.astype(str))]; tis = m.tissue.fillna("unknown").astype(str).to_numpy()
vc = pd.Series(tis).value_counts(); kl = np.isin(tis, [t for t in vc.index if vc[t] >= 15 and t != "unknown"]); T, X, tis = T[kl], X[kl], tis[kl]; n = len(tis)
tf = {}; [tf.setdefault(s, i) for i, s in enumerate(tg)]; pf = {}; [pf.setdefault(s, i) for i, s in enumerate(prot)]; fin = np.isfinite(T).all(0); kp = np.array([i for s, i in pf.items() if s in tf and fin[tf[s]] and T[:, tf[s]].std() > .05 and np.isfinite(X[:, i]).sum() >= 200]); S = prot[kp]; X = X[:, kp].astype(np.float64); G = len(S); oc = np.array([tf[s] for s in S])
hv = np.argsort(-np.where(fin, T.std(0), 0))[:4000]; H = T[:, hv]; O = np.isfinite(X)
def screen(tr):
    h = H[tr]; o = O[tr].astype(np.float32); y = np.where(O[tr], X[tr], 0).astype(np.float32); N = o.sum(0); sx, sxx, sy, syy = h.T @ o, (h**2).T @ o, y.sum(0), (y**2).sum(0); c = h.T @ y-sx*sy/N; return np.argpartition(-np.abs(c/np.sqrt(np.maximum((sxx-sx**2/N)*(syy-sy**2/N), 1e-9))), TOP, axis=0)[:TOP].T
def fit(tr, te, sel):
    P = {k: np.full((len(te), G), np.nan) for k in ("own", "screened")}
    for g in range(G):
        o = O[tr, g]; y = X[tr[o], g]
        if len(y) < 50: continue
        for k, M in (("own", T[:, [oc[g]]]), ("screened", H[:, sel[g]])):
            A = M[tr[o]].astype(np.float64); mu, sd = A.mean(0), A.std(0)+1e-3; A = (A-mu)/sd; w = np.linalg.solve(A.T @ A+ALPHA*np.eye(A.shape[1]), A.T @ (y-y.mean())); P[k][:, g] = y.mean()+((M[te]-mu)/sd) @ w
    return P
al = np.arange(n); fr = rng.permutation(n) % 5; out = {}; sa = screen(al); out["in_sample"] = fit(al, al, sa)
def cv(lab, nested):
    P = {k: np.full((n, G), np.nan) for k in ("own", "screened")}
    for f in np.unique(lab):
        tr, te = np.where(lab != f)[0], np.where(lab == f)[0]; q = fit(tr, te, screen(tr) if nested else sa)
        for k in P: P[k][te] = q[k]
        print(f, flush=True)
    return P
out["leaky_cv"] = cv(fr, False); out["nested_cv"] = cv(fr, True); out["lolo"] = cv(tis, True); rep = {"n_lines": n, "n_proteins": G}; tab = {"protein": S}
D = pd.get_dummies(tis).to_numpy(float); Od = D.T @ O
def scores(P):
    W = O & np.isfinite(P); y = np.where(W, X, 0); e = np.where(W, X-P, 0); c = W.sum(0); g = 1-(e**2).sum(0)/np.where(W, (X-y.sum(0)/c)**2, 0).sum(0); tm = (D.T @ y)/np.maximum(D.T @ W, 1); w = 1-(e**2).sum(0)/np.where(W, (X-D @ tm)**2, 0).sum(0); return g, w
for p, Q in out.items():
    r = {}
    for k in ("own", "screened"): g, w = scores(Q[k]); tab[f"{p}_{k}_global"], tab[f"{p}_{k}_within"] = g, w; r[k] = {"global_median": float(np.nanmedian(g)), "global_gt_0.5": int((g > .5).sum()), "within_median": float(np.nanmedian(w)), "within_frac_pos": float(np.nanmean(w > 0)), "within_gt_0.5": int((w > .5).sum())}
    r["edge_global"] = float(np.nanmedian(tab[f"{p}_screened_global"]-tab[f"{p}_own_global"])); r["edge_within"] = float(np.nanmedian(tab[f"{p}_screened_within"]-tab[f"{p}_own_within"])); rep[p] = r; print(p, json.dumps(r), flush=True)
pd.DataFrame(tab).to_csv(f"{OUT}/screened.csv", index=False); json.dump(rep, open(f"{OUT}/s28_report.json", "w"), indent=1)
# how tissue-marked are the selected transcripts?  eta^2 of lineage, selected vs all candidates vs own transcripts
def eta(M): M = M-M.mean(0); b = (D @ ((D.T @ M)/D.sum(0)[:, None])); return (b**2).sum(0)/(M**2).sum(0)
e = eta(H.astype(float)); rep["eta2"] = {"selected": float(np.median(e[sa.ravel()])), "candidates": float(np.median(e)), "own": float(np.median(eta(T[:, oc].astype(float))))}; print(rep["eta2"]); json.dump(rep, open(f"{OUT}/s28_report.json", "w"), indent=1)
