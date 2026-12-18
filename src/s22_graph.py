"""s22 -- do complex partners carry what RNA misses, and is it biology or shared MS runs?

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

def run(Y, lines, sources, label, min_tis, min_tr=50, min_te=8, nnull=None, adjs=None, base_msg=None):
    """Y target; sources {name: matrix}. Returns one row per protein x lineage with every arm."""
    L = np.where(lines)[0]; tis = tissue[L]; Yl = Y[L]; vc = pd.Series(tis).value_counts(); folds = [t for t in vc.index if vc[t] >= min_tis and t != "unknown"]
    out = []
    for t in folds:
        te = tis == t; tr = ~te
        hv = HV[L]; mu, sd = hv[tr].mean(0), hv[tr].std(0)+1e-6; hz = (hv-mu)/sd
        _, _, Vt = np.linalg.svd(hz[tr], full_matrices=False); pc = hz @ Vt[:NPC].T; pc = (pc-pc[tr].mean(0))/pc[tr].std(0)
        own = np.nan_to_num(zs(RNA[L], tr)); Yz = zs(Yl, tr); O = np.isfinite(Yz); y = np.nan_to_num(Yz).astype(np.float32)
        cols = [own[:, :, None], np.repeat(pc[:, None, :], G, 1), np.ones((len(L), G, 1))]
        if base_msg is not None:   # round 1 goes INTO the base, so the round-2 arms are tested on top of it
            mb, gb = message(zs(base_msg[L], tr), AD, tr); cols.insert(1, mb[:, :, None])
        Ftr = np.concatenate(cols, 2).astype(np.float32)
        M = (O & tr[:, None]).astype(np.float32); ntr = M.sum(0); nte = (O & te[:, None]).sum(0)
        pen = np.eye(Ftr.shape[2])*ALPHA; pen[-1, -1] = 1e-3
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
        gr = lambda k: (adjs or {}).get(k, (AD, NULLS))      # per-source graph: the two-hop arms use their own
        for k, Z in Zs.items():
            m, g = message(Z, gr(k)[0], tr); good &= g; pr = arm(m); res[k] = r2(pr); res[k+"_r"] = rr(pr)
        for k in Zs:
            for b, Ad in enumerate(gr(k)[1][:nnull[k]]):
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

AD = adj(E); NULLS = [adj(rewire(E, np.random.default_rng(100+b))) for b in range(max(NR, NP))]; print("rewired", len(NULLS), flush=True)
rep = {"n_edges": int(len(E)), "n_annotated": int(len(np.unique(E)))}
def go(Y, lines, src, label, mt, **k):
    rep[label] = summ(run(Y, lines, src, label, mt, **k), src); print(label, json.dumps(rep[label], indent=1), flush=True); json.dump(rep, open(f"{OUT}/s22_report.json", "w"), indent=1)
al = np.ones(len(ids), bool); sh = ci >= 0
if os.environ.get("S22_TWOHOP") in ("1", "2"):
    # the proposal asks for 0, 1 and 2 rounds of message passing. Round 2 = partners of partners,
    # excluding the protein itself and its direct partners, with its own degree-preserving nulls.
    def two(A):
        B = (A @ A); B.data[:] = 1; B = B.tolil(); B.setdiag(0); B = (B.tocsr() - A.multiply(B)).maximum(0); B.eliminate_zeros(); return B
    AD2 = two(AD); NULLS2 = [two(N) for N in NULLS[:NP]]
    print(f"two-hop: {int(AD2.nnz/2)} pairs vs {len(E)} direct", flush=True)
    rep["n_twohop_pairs"] = int(AD2.nnz/2)
    if os.environ.get("S22_TWOHOP") == "1":
        go(A_, sh, {"rna": RNA, "rna2": RNA, "same": A_, "same2": A_, "other": B_, "other2": B_}, "twohop", 10,
           nnull={k: NP for k in ("rna", "rna2", "same", "same2", "other", "other2")},
           adjs={"rna2": (AD2, NULLS2), "same2": (AD2, NULLS2), "other2": (AD2, NULLS2)})
    if os.environ.get("S22_TWOHOP") == "2":
        # round 2 measured on top of round 1: the one-hop message is part of the base model
        go(A_, sh, {"same2": A_, "other2": B_, "rna2": RNA}, "twohop_stacked", 10,
           nnull={k: NP for k in ("same2", "other2", "rna2")},
           adjs={k: (AD2, NULLS2) for k in ("same2", "other2", "rna2")}, base_msg=A_)
    print("TWOHOP DONE"); sys.exit()
# 1. full panel. Target = half A, so "same" and "other" differ only in whether runs are shared.
go(A_, al, {"rna": RNA, "same": A_, "other": B_}, "full_923", 15, nnull={"rna": NR, "same": NP, "other": NP})
# 2. the ladder on the lines both platforms measured, every rung on identical proteins and folds
go(A_, sh, {"rna": RNA, "same": A_, "other": B_, "xlab": C}, "ladder_procan", 10, nnull={k: NP for k in ("rna", "same", "other", "xlab")})
# 3. the mirror image: predict CCLE protein
go(C, sh, {"rna": RNA, "same": C, "xlab": X}, "ladder_ccle", 10, nnull={k: NP for k in ("rna", "same", "xlab")})
print("ALL DONE")
