"""s25b -- controls for s25 (shared functions): are the anchors reading biology or sample depth?
  depth      one number per sample: mean anchor residual, per-protein slope fitted on training lines
  same/other/xlab   anchors measured in the target's runs / other runs of the line / the other laboratory

s25 -- how few proteins must be measured to recover what RNA misses?

Stage 1: own RNA + 8 RNA PCs, per protein (training lines only). Stage 2: a rank-d factor model of the
stage-1 residuals, fitted by masked ALS on training lines. A held-out line shows its RNA and K anchor
proteins; the factor is inferred from the anchors' residuals and predicts every other protein.
Anchors are chosen on training lines only. Leave-one-lineage-out; score within lineage, never on anchors.
Then the same fitted model is applied to CCLE measurements of the shared lines (held-out lineages).
Usage: python -I src/s25_anchors.py <projdir> <outdir>"""
import sys, os, json
import numpy as np, pandas as pd, warnings
warnings.simplefilter("ignore"); R, OUT = sys.argv[1:3]; os.makedirs(OUT, exist_ok=True); rng = np.random.default_rng(0)
KS = [10, 25, 50, 100, 250, 500, 1000]; DIM = 32; LAM = 5.0
prot = pd.read_csv(f"{R}/out/s1/proteins.csv").symbol.astype(str).to_numpy(); pm = pd.Index(pd.read_csv(f"{R}/out/s1/models.csv").model_id.astype(str)); m = pd.read_csv(f"{R}/out/rna/rna_models.csv"); ids = m.model_id.astype(str); tis = m.tissue.fillna("unknown").astype(str).to_numpy()
tg = pd.read_csv(f"{R}/out/rna/rna_genes.csv").gene_symbol.astype(str).to_numpy(); T = np.load(f"{R}/out/rna/rna_tpm.npy").astype(np.float32); X = np.load(f"{R}/out/s1/X.npy")[pm.get_indexer(ids)]
cm = pd.Index(pd.read_csv(f"{R}/out/ccle/ccle_models.csv").model_id.astype(str)); ci = cm.get_indexer(ids); C = np.full_like(X, np.nan); C[ci >= 0] = np.load(f"{R}/out/ccle/ccle_X.npy")[ci[ci >= 0]]
tf = {}; [tf.setdefault(s, i) for i, s in enumerate(tg)]; pf = {}; [pf.setdefault(s, i) for i, s in enumerate(prot)]; fin = np.isfinite(T).all(0)
kp = np.array([i for s, i in pf.items() if s in tf and fin[tf[s]] and T[:, tf[s]].std() > .05 and np.isfinite(X[:, i]).sum() >= 150]); S = prot[kp]; RNA = T[:, [tf[s] for s in S]]; X, C = X[:, kp], C[:, kp]; HV = T[:, np.argsort(-np.where(fin, T.std(0), 0))[:4000]]; G = len(S)
corum = {}
for l in open(f"{R}/data/ext/corum/corum_enrichr.gmt"):
    f = l.rstrip("\n").split("\t")
    if f[0].endswith("(human)"): corum[f[0]] = [g for g in f[2:] if g]

def stage1(Y, O, own, Z, tr):
    M = (O & tr[:, None]).astype(np.float32); y = np.where(O, Y, 0); p = Z.shape[1]+1; A = np.zeros((G, p, p)); b = np.zeros((G, p)); ZZ = np.einsum("np,nq->npq", Z, Z).reshape(len(Z), -1); A[:, 1:, 1:] = (M.T @ ZZ).reshape(G, p-1, p-1); c = (M*own).T @ Z; A[:, 0, 1:] = c; A[:, 1:, 0] = c; A[:, 0, 0] = (M*own*own).sum(0); b[:, 0] = (M*own*y).sum(0); b[:, 1:] = (M*y).T @ Z
    pen = np.eye(p)*LAM; pen[-1, -1] = 1e-3; w = np.linalg.solve(A+pen, b[:, :, None])[:, :, 0]; return own*w[:, 0]+Z @ w[:, 1:].T
def solve_rows(E, O, W, lam):          # ridge factor per row, observed entries only
    WW = np.einsum("gp,gq->gpq", W, W).reshape(len(W), -1); A = (O.astype(np.float32) @ WW).reshape(len(E), W.shape[1], -1)+np.eye(W.shape[1])*lam; return np.linalg.solve(A, (np.where(O, E, 0) @ W)[:, :, None])[:, :, 0]
def als(E, O, d, it=12):
    U, s, Vt = np.linalg.svd(np.where(O, E, 0), full_matrices=False); W = (Vt[:d].T*s[:d]/np.sqrt(len(E))).astype(np.float32)
    for _ in range(it):
        Z = solve_rows(E, O, W, 1.0).astype(np.float32); Z = (Z-Z.mean(0))/(Z.std(0)+1e-6); W = solve_rows(E.T, O.T, Z, LAM).astype(np.float32)
    return W
def choose(how, K, W, det, sdres, g):
    ok = np.where(det >= .9)[0]         # an anchor must be reliably detectable
    if how == "random": return g.choice(ok, min(K, len(ok)), replace=False)
    if how == "complex":                # one best-detected subunit per complex, then random
        pos = {S[i]: i for i in ok}; pick = []
        for c in sorted(corum, key=lambda c: -len(corum[c])):
            k = [pos[g_] for g_ in corum[c] if g_ in pos]
            if k and not set(k) & set(pick): pick.append(max(k, key=lambda i: (W[i]**2).sum()))
            if len(pick) == K: break
        r = np.setdiff1d(ok, pick); return np.r_[pick, g.choice(r, K-len(pick), replace=False)].astype(int) if len(pick) < K else np.array(pick)
    # "greedy": D-optimal-like selection, minimise posterior variance of the factor
    sc = W[ok]/np.sqrt(sdres[ok])[:, None]; P = np.eye(W.shape[1]); out = []; live = np.ones(len(ok), bool)
    for _ in range(min(K, len(ok))):
        q = sc @ P; num = (q**2).sum(1)/(1+(q*sc).sum(1)); num[~live] = -1; i = int(num.argmax()); live[i] = False; out.append(ok[i]); v = P @ sc[i]; P -= np.outer(v, v)/(1+sc[i] @ v)
    return np.array(out)
def score(Yz, O, pr, te, mask, mt=10):
    W = O & te[:, None]; W[:, ~mask] = False; n = np.maximum(W.sum(0), 1); y = np.where(W, Yz, 0); ym = y.sum(0)/n; p = np.where(W, pr, 0); pm_ = p.sum(0)/n; a, b = np.where(W, pr-pm_, 0), np.where(W, Yz-ym, 0); ss = (b**2).sum(0); k = (W.sum(0) >= mt) & (ss > 1e-6); return np.where(k, 1-np.where(W, (Yz-pr)**2, 0).sum(0)/np.where(ss > 0, ss, 1), np.nan), np.where(k, (a*b).sum(0)/np.sqrt((a**2).sum(0)*ss+1e-12), np.nan)

AH = np.load(f"{R}/out/s21/half_A.npy")[pm.get_indexer(ids)][:, kp]; BH = np.load(f"{R}/out/s21/half_B.npy")[pm.get_indexer(ids)][:, kp]
rows = []; vc = pd.Series(tis).value_counts(); folds = [t for t in vc.index if vc[t] >= 15 and t != "unknown"]; sh = ci >= 0
for t in folds:
    te = tis == t; tr = ~te; h = (HV-HV[tr].mean(0))/(HV[tr].std(0)+1e-6); _, _, Vt = np.linalg.svd(h[tr], full_matrices=False); P = h @ Vt[:8].T; P /= P[tr].std(0); own = (RNA-RNA[tr].mean(0))/(RNA[tr].std(0)+1e-3); Z = np.column_stack([P, np.ones(len(P))]).astype(np.float32)
    # target = half-A runs; every matrix standardised on its own training lines
    def st(M, rows_): q = (M-np.nanmean(M[rows_], 0))/(np.nanstd(M[rows_], 0)+1e-3); q[:, np.isfinite(M[rows_]).sum(0) < 50] = np.nan; return q
    Ya = st(AH, tr); O = np.isfinite(Ya); base = stage1(Ya, O, own, Z, tr).astype(np.float32); Ea = Ya-base; W = als(Ea[tr], O[tr], DIM); sr = np.nanvar(Ea[tr], 0)+1e-2; det = O[tr].mean(0)
    Yb, Yc = st(BH, tr), st(C, sh & tr); src = {"same runs": Ea, "other runs": Yb-base, "other lab": Yc-base}
    g = np.random.default_rng(0); sets = {("greedy", 100): choose("greedy", 100, W, det, sr, g), ("random", 100): choose("random", 100, W, det, sr, g), ("random", 25): choose("random", 25, W, det, sr, g)}
    ev = np.ones(G, bool); ev[np.unique(np.concatenate(list(sets.values())))] = False; bl = np.arange(G) % 5
    for scope, tt, mt in (("all lines", te, 10), ("shared lines", te & sh, 8)):
        if tt.sum() < mt: continue
        def rec(arm, K, s_, pr): r2, r = score(Ya, O, pr, tt, ev, mt); rows.append(dict(scope=scope, tissue=t, arm=arm, K=K, source=s_, r2=np.nanmedian(r2), r=np.nanmedian(r), n=int(np.isfinite(r2).sum())))
        rec("rna", 0, "-", base)
        for s_, E_ in src.items():
            if s_ == "other lab" and scope == "all lines": continue
            Oe = np.isfinite(E_)
            for (how, K), a in sets.items():
                z = solve_rows(E_[tt][:, a]/np.sqrt(sr[a]), Oe[tt][:, a], W[a]/np.sqrt(sr[a])[:, None], 1.0); pr = base.copy(); pr[tt] += z @ W.T; rec(how, K, s_, pr)
                if how == "random" and K == 100:
                    dz = np.nanmean(E_[:, a], 1); ok = tr & np.isfinite(dz); q = dz[ok]-dz[ok].mean(); Et, Ot = np.where(O[ok], Ea[ok], 0), O[ok]; b = (Et*q[:, None]).sum(0)/((Ot*q[:, None]**2).sum(0)+LAM*q.var()); pr = base+np.nan_to_num(dz-dz[ok].mean())[:, None]*b; rec("depth", K, s_, pr)
            pr = base.copy()
            for b_ in range(5):
                a = np.where(bl != b_)[0]; z = solve_rows(E_[tt][:, a]/np.sqrt(sr[a]), Oe[tt][:, a], W[a]/np.sqrt(sr[a])[:, None], 1.0); q = pr[tt]; q[:, bl == b_] += (z @ W.T)[:, bl == b_]; pr[tt] = q
            rec("all", G, s_, pr)
    print(t, flush=True)
D = pd.DataFrame(rows); D.to_csv(f"{OUT}/anchor_controls.csv", index=False); s = D.groupby(["scope", "source", "arm", "K"])[["r2", "r"]].mean(); s["n_tis"] = D.groupby(["scope", "source", "arm", "K"]).tissue.nunique(); print(s.round(4).to_string()); s.reset_index().to_csv(f"{OUT}/anchor_controls_summary.csv", index=False)
