"""s21 -- how much of each layer is measurement? Replicates instead of assumptions.

A. RNA: 155 lines whose RNA in our panel came from Sanger were also sequenced at the Broad.
B. Protein: ~6 DIA runs per line. Split each line's runs into two halves that share no
   instrument, so agreement between halves measures MS noise alone (same lysate).
C. Is complex co-variation partly technical? HEK293T control runs and within-line run
   residuals contain no biological between-line variation, so any excess correlation of
   complex partners there is made by the measurement.
D. Same-lab advantage: ProCan/CCLE protein x Sanger/Broad RNA on identical lines.
Usage: python -I src/s21_reliability.py <projdir> <outdir>
"""
import sys, os, json, re
import numpy as np, pandas as pd
R, OUT = sys.argv[1:3]; os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(0); rep = {}

def colcorr(A, B, min_n):
    """Column-wise Pearson over jointly finite rows."""
    m = np.isfinite(A) & np.isfinite(B); n = m.sum(0)
    a = np.where(m, A, 0.).astype(float); b = np.where(m, B, 0.).astype(float)
    with np.errstate(all="ignore"):
        ma, mb = a.sum(0) / n, b.sum(0) / n
        a = np.where(m, a - ma, 0); b = np.where(m, b - mb, 0)
        r = (a * b).sum(0) / np.sqrt((a**2).sum(0) * (b**2).sum(0))
    r[n < min_n] = np.nan
    return r, n

X = np.load(f"{R}/out/s1/X.npy"); prot = pd.read_csv(f"{R}/out/s1/proteins.csv")
pm = pd.read_csv(f"{R}/out/s1/models.csv").model_id.astype(str).to_numpy()
T = np.load(f"{R}/out/rna/rna_tpm.npy"); tg = pd.read_csv(f"{R}/out/rna/rna_genes.csv").gene_symbol.astype(str)
rm = pd.read_csv(f"{R}/out/rna/rna_models.csv")
C = np.load(f"{R}/out/ccle/ccle_X.npy"); cm = pd.read_csv(f"{R}/out/ccle/ccle_models.csv").model_id.astype(str)
sym = prot.symbol.astype(str).to_numpy()

# ------------------------------------------------------------------ A. RNA
M = pd.read_csv(f"{R}/data/ext/depmap24q2/Model.csv")
E = pd.read_csv(f"{R}/data/ext/depmap24q2/expr_logp1.csv", index_col=0)
E.columns = [re.sub(r" \(\d+\)$", "", c) for c in E.columns]
E = E.loc[:, ~E.columns.duplicated()]
s2a = M[M.ModelID.isin(E.index)].dropna(subset=["SangerModelID"]).drop_duplicates("SangerModelID").set_index("SangerModelID").ModelID
col = {g: i for i, g in reversed(list(enumerate(tg)))}
genes = [g for g in E.columns if g in col]
Tg = T[:, [col[g] for g in genes]]
both = rm.model_id.astype(str).isin(s2a.index).to_numpy()
B = np.full_like(Tg, np.nan)
B[both] = E.loc[s2a[rm.model_id[both]].values, genes].to_numpy(np.float32)
san = (rm.data_source == "Sanger").to_numpy()
r_rna, n_rna = colcorr(Tg[san], B[san], 50)
r_same, _ = colcorr(Tg[~san], B[~san], 50)        # same Broad data, two pipelines: near 1
g_r = pd.DataFrame({"gene": genes, "rna_rel": r_rna, "pipeline_r": r_same,
                    "mean": np.nanmean(Tg, 0), "sd": np.nanstd(Tg, 0)})
G = pd.Index(genes)
pg = G.get_indexer(sym)
rna_rel = np.where(pg >= 0, r_rna[np.clip(pg, 0, None)], np.nan)
q = lambda v: {k: float(np.nanquantile(v, p)) for k, p in (("q25", .25), ("median", .5), ("q75", .75))}
rep["A_rna"] = {"n_lines": int((san & both).sum()), "panel_genes": int(np.isfinite(rna_rel).sum()),
                "cross_lab_r": q(rna_rel), "pipeline_only_r": q(np.where(pg >= 0, r_same[np.clip(pg, 0, None)], np.nan))}
print(json.dumps(rep, indent=1), flush=True)

# ------------------------------------------------------------------ B. MS runs
mp = pd.read_csv(f"{R}/data/ext/procan_rep/mapping_replicates.txt", sep="\t").set_index("Automatic_MS_filename")
Q = pd.read_csv(f"{R}/data/ext/procan_rep/matrix_8498_replicates.txt", sep="\t", index_col=0).astype(np.float32)
Q.columns = [c.split(";")[0] for c in Q.columns]
mp = mp.loc[Q.index]
Q = Q.reindex(columns=prot.uniprot.astype(str)).to_numpy()
sid = mp.SIDM.astype(str).to_numpy().astype("U40"); ins = mp.Instrument.astype(str).to_numpy().astype("U8"); bat = mp.Batch.astype(str).to_numpy().astype("U8")
print("runs", Q.shape, "proteins absent", int((~np.isfinite(Q)).all(0).sum()), flush=True)
import warnings; warnings.simplefilter("ignore")
HA = np.full((len(pm), Q.shape[1]), np.nan, np.float32); HB = HA.copy(); HM = HA.copy()
nr = np.zeros(len(pm), int)
for i, m in enumerate(pm):
    k = np.where(sid == m)[0]; nr[i] = len(k)
    if len(k): HM[i] = np.nanmean(Q[k], 0)
    u = rng.permutation(np.unique(ins[k]))
    if len(u) < 2: continue
    # greedy balance of runs between the two instrument groups
    cnt = {v: (ins[k] == v).sum() for v in u}; a, b, na, nb = [], [], 0, 0
    for v in sorted(u, key=lambda v: -cnt[v]):
        if na <= nb: a.append(v); na += cnt[v]
        else: b.append(v); nb += cnt[v]
    HA[i] = np.nanmean(Q[k[np.isin(ins[k], a)]], 0); HB[i] = np.nanmean(Q[k[np.isin(ins[k], b)]], 0)
np.save(f"{OUT}/half_A.npy", HA); np.save(f"{OUT}/half_B.npy", HB)
rr, _ = colcorr(HM, X, 50); rep["B_check_run_mean_vs_release_r"] = float(np.nanmedian(rr))
r_half, n_half = colcorr(HA, HB, 50)
r_full = 2 * r_half / (1 + r_half)                  # Spearman-Brown for the full line mean
Cp = np.full_like(X, np.nan); ix = pd.Index(pm).get_indexer(cm); Cp[ix[ix >= 0]] = C[ix >= 0]
r_plat, _ = colcorr(X, Cp, 50)
# same shared lines, so the ladder is not confounded by which lines are compared
sh = np.isin(pm, cm.to_numpy()); rh_s, _ = colcorr(HA[sh], HB[sh], 50)
ok = np.isfinite(r_plat) & np.isfinite(rh_s)
rep["B_protein"] = {"n_runs_lines": int(nr.sum()), "split_half_r": q(r_half), "line_mean_reliability": q(r_full),
    "matched": {"n": int(ok.sum()), "split_half_SB": float(np.median(2*rh_s[ok]/(1+rh_s[ok]))), "cross_platform": float(np.median(r_plat[ok]))}}
print(json.dumps(rep["B_protein"], indent=1), flush=True)

# ------------------------------------------------------------------ C. technical co-variation
sets = []
for l in open(f"{R}/data/ext/corum/corum_enrichr.gmt"):
    f = l.rstrip("\n").split("\t")
    if f[0].endswith("(human)"): sets.append([g for g in f[2:] if g])
psym = {s: i for i, s in reversed(list(enumerate(sym)))}
stem = lambda s: re.sub(r"[\dA-Z]?\d*$", "", s)
pairs = set()
for s in sets:
    k = sorted({psym[g] for g in s if g in psym})
    for a in range(len(k)):
        for b in range(a+1, len(k)): pairs.add((k[a], k[b]))
pairs = np.array(sorted(pairs))
def resid(A, lab):
    A = A.copy()
    for g in np.unique(lab):
        k = lab == g
        A[k] = A[k] - np.nanmean(A[k], 0) if k.sum() > 1 else np.nan
    return A
hek = np.char.startswith(sid, "Control_HEK293T")
lab = np.char.add(np.char.add(sid, "|"), np.char.add(ins, bat))
layers = {"HEK293T control runs": resid(Q[hek], lab[hek]),
          "same line, between runs": resid(Q[~hek], np.char.add(sid, ins)[~hek]),
          "between lines, ProCan": X, "between lines, CCLE": Cp}
def paircorr(A, P, min_n=100):
    out = np.full(len(P), np.nan)
    for s in range(0, len(P), 4000):
        r, _ = colcorr(A[:, P[s:s+4000, 0]], A[:, P[s:s+4000, 1]], min_n); out[s:s+4000] = r
    return out
def depth_adj(A):       # remove each row's mean over proteins (loading / depth)
    z = (A - np.nanmean(A, 0)) / np.nanstd(A, 0); return z - np.nanmean(z, 1, keepdims=True)
rnd = np.column_stack([pairs[:, 0], rng.permutation(pairs[:, 1])]); rnd = rnd[rnd[:, 0] != rnd[:, 1]]
rep["C_pairs"] = {"n_pairs": int(len(pairs))}; PC = {"i": pairs[:, 0], "j": pairs[:, 1]}
for nme, A in layers.items():
    A = depth_adj(A); a, b = paircorr(A, pairs), paircorr(A, rnd); PC[nme] = a
    rep["C_pairs"][nme] = {"partners": float(np.nanmedian(a)), "random": float(np.nanmedian(b)), "n": int(np.isfinite(a).sum())}
pd.DataFrame(PC).to_csv(f"{OUT}/pair_corr.csv", index=False)
print(json.dumps(rep["C_pairs"], indent=1), flush=True)

# ------------------------------------------------------------------ D. same-lab 2x2
com = pd.Index(pm).intersection(pd.Index(rm.model_id[san & both])); ri = pd.Index(rm.model_id).get_indexer(com); xi = pd.Index(pm).get_indexer(com)
P_ = pg >= 0; S_ = Tg[ri][:, pg[P_]]; B_ = B[ri][:, pg[P_]]
D = {}
for nme, Y, L in (("ProCan", X, np.ones(len(com), bool)), ("CCLE", Cp, sh[xi])):
    Yk = Y[xi][:, P_][L]
    a, n1 = colcorr(Yk, S_[L], 30); b, _ = colcorr(Yk, B_[L], 30); o = np.isfinite(a) & np.isfinite(b); d = (a-b)[o]
    bs = [np.median(rng.choice(d, len(d))) for _ in range(1000)]
    D[nme] = {"n_lines": int(L.sum()), "n_proteins": int(o.sum()), "RNA_Sanger": float(np.median(a[o])), "RNA_Broad": float(np.median(b[o])),
              "paired_diff": float(np.median(d)), "ci": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]}
rep["D_same_lab"] = D; print(json.dumps(D, indent=1), flush=True)

# ------------------------------------------------------------------ noise-corrected r_i
F = pd.read_csv(f"{R}/out/s12/per_protein_features.csv")[["protein", "r", "in_complex", "string_degree"]]
P = pd.DataFrame({"protein": sym, "rna_rel": rna_rel, "ms_rel": r_full, "platform_rel": r_plat, "n_half": n_half}).drop_duplicates("protein")
D2 = F.merge(P, on="protein"); D2["ok"] = (D2.ms_rel > .1) & (D2.platform_rel > .1) & (D2.rna_rel > .1)
K = D2[D2.ok].copy()
K["r_ms"] = K.r/np.sqrt(K.ms_rel); K["r_ms_rna"] = K.r/np.sqrt(K.ms_rel*K.rna_rel); K["r_plat"] = K.r/np.sqrt(K.platform_rel); K["r_all"] = K.r/np.sqrt(K.platform_rel*K.rna_rel)
rep["E_disattenuation"] = {"n": int(len(K)), **{c: float(K[c].median()) for c in ("r", "r_ms", "r_ms_rna", "r_plat", "r_all")},
    "unexplained_R2_frac_after_all": float(1-np.median(np.clip(K.r_all, -1, 1)**2)), "frac_r_all_gt1": float((K.r_all > 1).mean()),
    "frac_below_0.3": float((K.r_all < .3).mean())}
D2.merge(K[["protein", "r_ms", "r_ms_rna", "r_plat", "r_all"]], on="protein", how="left").to_csv(f"{OUT}/per_protein_reliability.csv", index=False)
print(json.dumps(rep["E_disattenuation"], indent=1)); json.dump(rep, open(f"{OUT}/s21_report.json", "w"), indent=1)
