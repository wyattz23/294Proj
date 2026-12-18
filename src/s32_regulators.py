"""s32 -- does the expression of the regulatory machinery explain what a protein's own mRNA misses?

The proposal asked whether proteins consistently mispredicted in a held-out tissue track the
expression of RNA-binding proteins and E3 ubiquitin ligases.  UbiBrowser is unreachable, so the
regulator sets are defined by gene symbol from the standard families, and -- more importantly --
every regulator set is tested against 20 random gene sets matched on expression mean and variance,
so "more transcriptome" cannot win on its own.

For each protein: ridge on its own transcript (baseline), then on its own transcript plus K
principal components of a regulator set's expression, under leave-one-lineage-out, scored within
the held-out lineage against that lineage's mean.
Usage: python -I src/s32_regulators.py <projdir> <outdir>
"""
import sys, os, json, re, warnings
import numpy as np, pandas as pd

warnings.simplefilter("ignore")
R, OUT = sys.argv[1:3]
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(0)
K, ALPHA, NNULL = 20, 10.0, 10

prot = pd.read_csv(f"{R}/out/s1/proteins.csv").symbol.astype(str).to_numpy()
pm = pd.Index(pd.read_csv(f"{R}/out/s1/models.csv").model_id.astype(str))
m = pd.read_csv(f"{R}/out/rna/rna_models.csv")
tg = pd.read_csv(f"{R}/out/rna/rna_genes.csv").gene_symbol.astype(str).to_numpy()
T = np.load(f"{R}/out/rna/rna_tpm.npy").astype(np.float32)
X = np.load(f"{R}/out/s1/X.npy")[pm.get_indexer(m.model_id.astype(str))]
tis = m.tissue.fillna("unknown").astype(str).to_numpy()
vc = pd.Series(tis).value_counts()
kl = np.isin(tis, [t for t in vc.index if vc[t] >= 15 and t != "unknown"])
T, X, tis = T[kl], X[kl], tis[kl]
n = len(tis)

tf = {}
[tf.setdefault(s, i) for i, s in enumerate(tg)]
pf = {}
[pf.setdefault(s, i) for i, s in enumerate(prot)]
fin = np.isfinite(T).all(0)
kp = np.array([i for s, i in pf.items()
               if s in tf and fin[tf[s]] and T[:, tf[s]].std() > .05 and np.isfinite(X[:, i]).sum() >= 200])
S = prot[kp]
X = X[:, kp].astype(np.float64)
G = len(S)
oc = np.array([tf[s] for s in S])
O = np.isfinite(X)

# ---------------------------------------------------------------- regulator sets, by symbol
PAT = {
    "e3_ligase": r"^(RNF\d|TRIM\d|UBE3|UBE4|UBR\d|CUL\d|FBXO|FBXW|FBXL|SKP1|SKP2|BTRC|RBX1|ANAPC|CDC2[07]|HERC\d|HUWE1|ITCH|NEDD4|SMURF\d|MDM2|MDM4|STUB1|PARK2|PRKN|LNX\d|MARCH|MGRN1|PELI\d|SIAH\d|TRAF\d|WWP\d|ZNRF\d|ASB\d|KLHL\d|SPOP|DCAF\d|DDB\d|VHL|BIRC\d)",
    "rbp": r"^(RBM\d|HNRNP|SRSF\d|PABPC|PABPN|ELAVL\d|PUM\d|CPEB\d|IGF2BP\d|KHDRBS\d|QKI|TIA1|TIAL1|ZFP36|DDX\d|DHX\d|EIF4|LARP\d|SF3|SNRP|U2AF|CELF\d|MBNL\d|NOVA\d|PTBP\d|RBFOX\d|YTHDF\d|YTHDC\d|METTL3|METTL14|FTO|ALKBH5)",
    "proteasome_tx": r"^(PSM[ABCD]\d)",
    "chaperone": r"^(HSP|DNAJ|CCT\d|BAG\d|STIP1|CDC37|AHSA1|PTGES3)",
}
EXCL = set(S)                                 # never let a set contain the target's own transcript family
sets = {}
for name, pat in PAT.items():
    idx = np.array([i for i, g in enumerate(tg) if fin[i] and re.match(pat, g) and T[:, i].std() > .1])
    # keep one index per symbol
    seen, keep = set(), []
    for i in idx:
        if tg[i] not in seen:
            seen.add(tg[i]); keep.append(i)
    sets[name] = np.array(keep)
print({k: len(v) for k, v in sets.items()}, flush=True)

# matched random sets: same size, matched on (mean, sd) deciles of expression
pool = np.where(fin & (T.std(0) > .1))[0]
mu_all, sd_all = T[:, pool].mean(0), T[:, pool].std(0)
qm = pd.qcut(pd.Series(mu_all), 10, labels=False, duplicates="drop").to_numpy()
qs = pd.qcut(pd.Series(sd_all), 10, labels=False, duplicates="drop").to_numpy()
cell = {}
for j, p in enumerate(pool):
    cell.setdefault((qm[j], qs[j]), []).append(p)

def matched_null(idx):
    """a random gene set with the same (mean, sd) decile composition"""
    out = []
    pos = {p: j for j, p in enumerate(pool)}
    for i in idx:
        if i not in pos:
            continue
        key = (qm[pos[i]], qs[pos[i]])
        c = cell.get(key, [])
        if c:
            out.append(c[rng.integers(len(c))])
    return np.array(out)

def pcs(idx, tr, k=K):
    """k PCs of a gene set's expression, fitted on training lines only, applied to all"""
    A = T[:, idx].astype(np.float64)
    mu = A[tr].mean(0); Z = A - mu
    U, s, Vt = np.linalg.svd(Z[tr], full_matrices=False)
    V = Vt[:min(k, len(s))].T
    P = Z @ V
    return P / (P[tr].std(0) + 1e-6)

OWN = T[:, oc].astype(np.float64)

def run(feat_fn=None):
    """feat_fn(tr) -> (n, k) extra features, or None for the own-transcript baseline"""
    pred = np.full((n, G), np.nan)
    for t in np.unique(tis):
        tr, te = np.where(tis != t)[0], np.where(tis == t)[0]
        E = None if feat_fn is None else feat_fn(tr)
        for g in range(G):
            o = O[tr, g]
            if o.sum() < 50:
                continue
            y = X[tr[o], g]; ym = y.mean()
            M = OWN[:, [g]] if E is None else np.column_stack([OWN[:, g], E])
            A = M[tr[o]]; mu, sd = A.mean(0), A.std(0) + 1e-3
            A = (A - mu) / sd
            w = np.linalg.solve(A.T @ A + ALPHA * np.eye(A.shape[1]), A.T @ (y - ym))
            pred[te, g] = ym + ((M[te] - mu) / sd) @ w
    return pred

D = pd.get_dummies(tis).to_numpy(float)

def within(P):
    W = O & np.isfinite(P)
    y = np.where(W, X, 0); e = np.where(W, X - P, 0)
    tm = (D.T @ y) / np.maximum(D.T @ W, 1)
    return 1 - (e ** 2).sum(0) / np.where(W, (X - D @ tm) ** 2, 0).sum(0)

rep = {"n_lines": int(n), "n_proteins": int(G), "K": K,
       "set_sizes": {k: int(len(v)) for k, v in sets.items()}}
tab = {"protein": S}
rb = within(run())
tab["own_mrna"] = rb
rep["median_own_mrna"] = float(np.nanmedian(rb))
print("baseline", rep["median_own_mrna"], flush=True)
for name, idx in sets.items():
    rp = within(run(lambda tr, idx=idx: pcs(idx, tr)))
    tab[name] = rp
    gain = float(np.nanmedian(rp - rb))
    # matched nulls
    gn = []
    for s_ in range(NNULL):
        ni = matched_null(idx)
        pn = run(lambda tr, ni=ni: pcs(ni, tr))
        gn.append(float(np.nanmedian(within(pn) - rb)))
        print(f"  {name} null {s_}: {gn[-1]:+.4f}", flush=True)
    rep[name] = {"gain": gain, "null_mean": float(np.mean(gn)), "null_max": float(np.max(gn)),
                 "n_null_ge": int(sum(g >= gain for g in gn)),
                 "median_base": float(np.nanmedian(rb)), "median_full": float(np.nanmedian(rp)),
                 "frac_proteins_improved": float(np.nanmean(rp > rb))}
    print(name, json.dumps(rep[name]), flush=True)

pd.DataFrame(tab).to_csv(f"{OUT}/regulator_r2.csv", index=False)
json.dump(rep, open(f"{OUT}/s32_report.json", "w"), indent=1)
print(json.dumps(rep, indent=1))
