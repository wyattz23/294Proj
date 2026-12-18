"""s22b -- ceiling arms for s22 (same functions, message = the target itself measured elsewhere).

Original s22 docstring:
s22 -- do complex partners carry what RNA misses, and is it biology or shared MS runs?

The proposal's graph test (leave-one-lineage-out, degree-preserving rewired controls) with
the one control neither the proposal nor the first attempt had: the partner message is built
from progressively more independent measurements of the SAME line, everything else fixed.

  rna       partners' transcripts
  same      partners' protein from the same MS runs as the target
  other     partners' protein from different runs on other instruments (same lysate)
  xlab      partners' protein from the other platform and laboratory

Base model = own RNA + 8 RNA PCs (fitted on training lines only). Score = R2 against the held-out
lineage's own mean; median over proteins in a lineage, then mean over lineages.
Usage: python -I src/s22_graph.py <projdir> <outdir> [n_rewire_rna] [n_rewire_prot]
"""
import sys, os, json, re
import numpy as np, pandas as pd, warnings
warnings.simplefilter("ignore")
R, OUT = sys.argv[1:3]; NR = int(sys.argv[3]) if len(sys.argv) > 3 else 200; NP = int(sys.argv[4]) if len(sys.argv) > 4 else 20
os.makedirs(OUT, exist_ok=True); rng = np.random.default_rng(0)
ALPHA, NPC = 5.0, 8

prot = pd.read_csv(f"{R}/out/s1/proteins.csv"); sym = prot.symbol.astype(str).to_numpy()
pm = pd.Index(pd.read_csv(f"{R}/out/s1/models.csv").model_id.astype(str))
rm = pd.read_csv(f"{R}/out/rna/rna_models.csv"); tg = pd.read_csv(f"{R}/out/rna/rna_genes.csv").gene_symbol.astype(str).to_numpy()
ids = rm.model_id.astype(str).to_numpy(); T = np.load(f"{R}/out/rna/rna_tpm.npy"); tissue = rm.tissue.fillna("unknown").astype(str).to_numpy()
xi = pm.get_indexer(ids)
X = np.load(f"{R}/out/s1/X.npy")[xi]; A_ = np.load(f"{R}/out/s21/half_A.npy")[xi]; B_ = np.load(f"{R}/out/s21/half_B.npy")[xi]
cm = pd.Index(pd.read_csv(f"{R}/out/ccle/ccle_models.csv").model_id.astype(str)); ci = cm.get_indexer(ids)
C = np.full_like(X, np.nan); C[ci >= 0] = np.load(f"{R}/out/ccle/ccle_X.npy")[ci[ci >= 0]]

# panel: first occurrence of each symbol, with a complete transcript
first = {}; [first.setdefault(s, i) for i, s in enumerate(sym)]
tfirst = {}; [tfirst.setdefault(s, i) for i, s in enumerate(tg)]
fin = np.isfinite(T).all(0)
keep = np.array([i for s, i in first.items() if s in tfirst and fin[tfirst[s]] and T[:, tfirst[s]].std() > .05])
S = sym[keep]; RNA = T[:, [tfirst[s] for s in S]].astype(np.float32); X, A_, B_, C = (M[:, keep] for M in (X, A_, B_, C)); G = len(S)
v = np.argsort(-np.where(fin, T.std(0), 0))[:4000]; HV = T[:, v]

# ---- graph: CORUM human co-membership, all pairs unless S22_DROP_PARALOGS=1
ix = {s: i for i, s in enumerate(S)}; stem = lambda s: re.sub(r"\d+[A-Z]?\d*$", "", s); E = set()
PAR = os.environ.get("S22_DROP_PARALOGS", "0") == "1"     # sensitivity: drop same-stem (shared-peptide) pairs
for l in open(f"{R}/data/ext/corum/corum_enrichr.gmt"):
    f = l.rstrip("\n").split("\t")
    if not f[0].endswith("(human)"): continue
    k = sorted({ix[g] for g in f[2:] if g in ix})
    for a in range(len(k)):
        for b in range(a+1, len(k)):
            if PAR and stem(S[k[a]]) == stem(S[k[b]]): continue
            E.add((k[a], k[b]))
E = np.array(sorted(E))
# only annotated proteins can receive a message, and every partner is itself annotated
u = np.unique(E); E = np.searchsorted(u, E); S = S[u]; RNA = RNA[:, u]; X, A_, B_, C = (M[:, u] for M in (X, A_, B_, C)); G = len(S)
print(f"{len(ids)} lines, {G} proteins, {len(E)} edges, {len(np.unique(E))} annotated", flush=True)

def rewire(E, g, mult=10):
    """Double-edge swaps: every protein keeps its number of partners."""
    L = [tuple(e) for e in E]; H = set(L); n = len(L); I = g.integers(0, n, (mult*n, 2)); F = g.random(mult*n) < .5
    for (p, q_), f in zip(I, F):
        a, b = L[p]; c, d = L[q_]
        if f: c, d = d, c
        u, w = (a, d) if a < d else (d, a), (c, b) if c < b else (b, c)
        if a == d or c == b or u in H or w in H: continue
        H -= {L[p], L[q_]}; H |= {u, w}; L[p], L[q_] = u, w
    return np.array(L)
from scipy.sparse import csr_matrix
def adj(E):
    i = np.r_[E[:, 0], E[:, 1]]; j = np.r_[E[:, 1], E[:, 0]]
    return csr_matrix((np.ones(len(i), np.float32), (i, j)), shape=(G, G))

def zs(M, tr):
    m, s = np.nanmean(M[tr], 0), np.nanstd(M[tr], 0); Z = (M - m) / np.where(s > 1e-3, s, np.nan)
    Z[:, np.isfinite(M[tr]).sum(0) < 20] = np.nan; return Z
def message(Z, Ad, tr):
    O = np.isfinite(Z); num = (Ad @ np.where(O, Z, 0).T.astype(np.float32)).T; den = (Ad @ O.T.astype(np.float32)).T
    m = np.where(den > 0, num / np.maximum(den, 1), np.nan)
    mu, sd = np.nanmean(m[tr], 0), np.nanstd(m[tr], 0); m = (m - mu) / np.where(sd > 1e-6, sd, np.nan)
    return np.nan_to_num(m).astype(np.float32), (den[tr] > 0).mean(0) > .5

def run(Y, lines, sources, label, min_tis, min_tr=50, min_te=8, nnull=None, adjs=None):
    """Y target; sources {name: matrix}. Returns one row per protein x lineage with every arm."""
    L = np.where(lines)[0]; tis = tissue[L]; Yl = Y[L]; vc = pd.Series(tis).value_counts(); folds = [t for t in vc.index if vc[t] >= min_tis and t != "unknown"]
    out = []
    for t in folds:
        te = tis == t; tr = ~te
        hv = HV[L]; mu, sd = hv[tr].mean(0), hv[tr].std(0)+1e-6; hz = (hv-mu)/sd
        _, _, Vt = np.linalg.svd(hz[tr], full_matrices=False); pc = hz @ Vt[:NPC].T; pc = (pc-pc[tr].mean(0))/pc[tr].std(0)
        own = np.nan_to_num(zs(RNA[L], tr)); Yz = zs(Yl, tr); O = np.isfinite(Yz); y = np.nan_to_num(Yz).astype(np.float32)
        Ftr = np.concatenate([own[:, :, None], np.repeat(pc[:, None, :], G, 1), np.ones((len(L), G, 1))], 2).astype(np.float32)
        M = (O & tr[:, None]).astype(np.float32); ntr = M.sum(0); nte = (O & te[:, None]).sum(0)
        pen = np.eye(NPC+2)*ALPHA; pen[-1, -1] = 1e-3
        Gm = np.einsum("ngp,ng,ngq->gpq", Ftr, M, Ftr, optimize=True) + pen; Ai = np.linalg.inv(Gm)
        w0 = np.einsum("gpq,gq->gp", Ai, np.einsum("ngp,ng->gp", Ftr, M*y)); p0 = np.einsum("ngp,gp->ng", Ftr, w0)
        W = (O & te[:, None]); n = np.maximum(W.sum(0), 1); yt = np.where(W, y, 0); ym = yt.sum(0)/n; ss = np.where(W, (y-ym)**2, 0).sum(0)
        r2 = lambda p: 1 - np.where(W, (y-p)**2, 0).sum(0)/np.where(ss > 1e-6, ss, np.nan)
        def rr(p):
            pmn = np.where(W, p, 0).sum(0)/n; a = np.where(W, p-pmn, 0); b = np.where(W, y-ym, 0); return (a*b).sum(0)/np.sqrt((a**2).sum(0)*(b**2).sum(0)+1e-12)
        def arm(m):
            c = np.einsum("ngp,ng->gp", Ftr, M*m); Ac = np.einsum("gpq,gq->gp", Ai, c); s = (M*m*m).sum(0)+ALPHA-(c*Ac).sum(1)
            wm = ((M*m*y).sum(0)-(c*w0).sum(1))/s; return np.einsum("ngp,gp->ng", Ftr, w0-Ac*wm[:, None]) + m*wm
        Zs = {k: zs(v[L], tr) for k, v in sources.items()}; res = {"base": r2(p0), "base_r": rr(p0)}; good = (ntr >= min_tr) & (nte >= min_te) & (ss > 1e-6)
        for k, Z in Zs.items():
            m, g = message(Z, AD, tr); good &= g; pr = arm(m); res[k] = r2(pr); res[k+"_r"] = rr(pr)
        for k in Zs:
            for b, Ad in enumerate(NULLS[:nnull[k]]):
                m, _ = message(Zs[k], Ad, tr); res[f"{k}|null{b}"] = r2(arm(m))
        d = pd.DataFrame({c: v[good] for c, v in res.items()}); d.insert(0, "protein", S[good]); d.insert(1, "tissue", t); d.insert(2, "n", nte[good]); out.append(d)
        print(label, t, int(te.sum()), len(d), flush=True)
    d = pd.concat(out); keepc = [c for c in d.columns if "|null" not in c]; d[keepc].to_csv(f"{OUT}/{label}.csv", index=False)
    return d

def summ(d, srcs):
    out = {"n_pairs": int(len(d)), "n_proteins": int(d.protein.nunique()), "n_tissues": int(d.tissue.nunique()), "base_R2": float(d.groupby("tissue").base.median().mean()), "base_r": float(d.groupby("tissue").base_r.median().mean())}
    for k in srcs:
        pt = (d[k]-d.base).groupby(d.tissue).median(); ptr = (d[k+"_r"]-d.base_r).groupby(d.tissue).median(); bs = [pt.sample(len(pt), replace=True, random_state=i).mean() for i in range(2000)]
        nl = [float((d[c]-d.base).groupby(d.tissue).median().mean()) for c in d.columns if c.startswith(k+"|null")]
        out[k] = {"gain": float(pt.mean()), "ci": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))], "tissues_pos": int((pt > 0).sum()), "gain_r": float(ptr.mean()),
                  "null_median": float(np.median(nl)) if nl else None, "null_max": float(np.max(nl)) if nl else None, "null_min": float(np.min(nl)) if nl else None, "n_null": len(nl), "n_null_ge": int(np.sum(np.array(nl) >= pt.mean()))}
    return out


from scipy.sparse import identity
AD = identity(G, format="csr", dtype=np.float32); NULLS = []; rep = {}; sh = ci >= 0
cap = {}
def ceil(Y, src, label, mates):
    d = run(Y, sh, src, label, 10, nnull={k: 0 for k in src})
    rep[label] = summ(d, src)
    # identical protein x lineage pairs for partner arms (s22) and self arms (here)
    p = pd.read_csv(f"{OUT}/../s22/{mates}.csv"); j = p.merge(d, on=["protein", "tissue"], suffixes=("", "_self")); o = {"n_pairs": len(j)}
    for c in [c for c in p.columns if c in ("rna", "same", "other", "xlab")]: o["partners_"+c] = float((j[c]-j.base).groupby(j.tissue).median().mean())
    for c in src: o[c] = float((j[c]-j.base_self).groupby(j.tissue).median().mean()); o[c+"_r"] = float((j[c+"_r"]-j.base_r_self).groupby(j.tissue).median().mean())
    rep[label+"_matched"] = o; print(label, json.dumps(o, indent=1), flush=True)
ceil(A_, {"self_other_runs": B_, "self_xlab": C}, "ceiling_procan", "ladder_procan")
ceil(C, {"self_xlab": X}, "ceiling_ccle", "ladder_ccle")
# Is the part RNA misses even the same quantity in the two labs? Correlate out-of-fold-free residuals.
L = np.where(sh)[0]; D = pd.get_dummies(tissue[L]).to_numpy(float); hz = HV[L]; hz = (hz-hz.mean(0))/(hz.std(0)+1e-6); U, s_, _ = np.linalg.svd(hz, full_matrices=False); pcs = U[:, :NPC]
def resid(M, full):
    Rr = np.full((len(L), G), np.nan)
    for g in range(G):
        o = np.isfinite(M[L, g])
        if o.sum() < 100: continue
        F = np.column_stack([D[o], pcs[o], RNA[L][o, g]]) if full else D[o]; Rr[o, g] = M[L, g][o]-F @ np.linalg.lstsq(F, M[L, g][o], rcond=None)[0]
    return Rr
def cc(a, b):
    out = np.full(G, np.nan)
    for g in range(G):
        o = np.isfinite(a[:, g]) & np.isfinite(b[:, g])
        if o.sum() >= 100: out[g] = np.corrcoef(a[o, g], b[o, g])[0, 1]
    return out
AA = adj(E); msg = lambda M: message(zs(M[L], np.ones(len(L), bool)), AA, np.ones(len(L), bool))[0]; rr = {}
for nm, full in (("within_tissue", False), ("within_tissue_minus_RNA", True)):
    a, b, c, x = (resid(M, full) for M in (A_, B_, C, X)); m1 = np.zeros((len(ids), G)); m1[L] = msg(X); m2 = np.zeros((len(ids), G)); m2[L] = msg(C); ma, mb = np.zeros_like(m1), np.zeros_like(m1); ma[L], mb[L] = msg(A_), msg(B_)
    v = {"protein_split_half": cc(a, b), "protein_cross_lab": cc(x, c), "complex_mean_split_half": cc(resid(ma, full), resid(mb, full)), "complex_mean_cross_lab": cc(resid(m1, full), resid(m2, full))}
    rr[nm] = {k: {"median": float(np.nanmedian(q)), "q25": float(np.nanquantile(q, .25)), "q75": float(np.nanquantile(q, .75)), "n": int(np.isfinite(q).sum())} for k, q in v.items()}; pd.DataFrame({"protein": S, **v}).to_csv(f"{OUT}/residual_reproducibility_{nm}.csv", index=False)
rep["residual_reproducibility"] = rr; print(json.dumps(rr, indent=1)); json.dump(rep, open(f"{OUT}/s22b_report.json", "w"), indent=1)
