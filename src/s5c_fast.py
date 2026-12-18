"""Per-protein variance decomposition, batched on the GPU.

Same estimator and the same folds as s5b, but every protein's ridge is solved at once.
For a feature block that is shared across proteins (an embedding) the normal equations
are accumulated with einsum against the per-protein observation mask; for the protein's
own transcript, which differs per protein, the blocks are accumulated the same way.
alpha is picked per protein by GCV, using trace((A+R)^-1 A) - no n x n matrix is formed.

Arms (all ridge, so differences are information, not model class):
  own_rna, own_rna_state, rna_latent, prot_latent_from_rna  [deployable]
  prot_latent                                               [ORACLE - uses held-out protein]

Usage: python -I src/s5c_fast.py <protlatent.npy> <s1dir> <rnadir> <outdir>
"""
import sys, os, json
import numpy as np
import pandas as pd
import torch
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

lat_p, s1dir, rnadir, outdir = sys.argv[1:5]
os.makedirs(outdir, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
print("device", dev, flush=True)

X = np.load(f"{s1dir}/X.npy"); obs = np.load(f"{s1dir}/obs.npy")
prot = pd.read_csv(f"{s1dir}/proteins.csv"); pm = pd.read_csv(f"{s1dir}/models.csv")
Zp_all = np.load(lat_p); Zr_all = np.load(f"{rnadir}/scvi_latent.npy")
rm = pd.read_csv(f"{rnadir}/scvi_models.csv")
T = np.load(f"{rnadir}/rna_tpm.npy"); rg = pd.read_csv(f"{rnadir}/rna_genes.csv")

pi = {m: i for i, m in enumerate(pm.model_id.astype(str))}
ri = {m: i for i, m in enumerate(rm.model_id.astype(str))}
shared = [m for m in pm.model_id.astype(str) if m in ri]
ip = np.array([pi[m] for m in shared]); ir = np.array([ri[m] for m in shared])
Zp = StandardScaler().fit_transform(Zp_all[ip]).astype(np.float32)
Zr = StandardScaler().fit_transform(Zr_all[ir]).astype(np.float32)
Xs, obss = X[ip], obs[ip]
tissue = rm.set_index(rm.model_id.astype(str)).loc[shared, "tissue"].fillna("unknown").to_numpy().astype(str)
n, G = Xs.shape

Tm = T[ir].copy()  # release is already log2(TPM+1)
bad_tx = ~np.isfinite(Tm).all(0)
sym2col = {}
for k, s in enumerate(rg.gene_symbol.astype(str)):
    sym2col.setdefault(s, k)
own_col = np.array([sym2col.get(s, -1) for s in prot.symbol.astype(str)])
has_own = (own_col >= 0) & ~bad_tx[np.clip(own_col, 0, None)]
Tms = StandardScaler().fit_transform(np.nan_to_num(Tm)).astype(np.float32)
# own-transcript matrix aligned to proteins: F[:, j] is protein j's own transcript
F = np.zeros((n, G), np.float32)
F[:, has_own] = Tms[:, own_col[has_own]]

mu_g = np.array([Xs[obss[:, j], j].mean() if obss[:, j].sum() > 5 else 0.0 for j in range(G)])
sd_g = np.array([max(Xs[obss[:, j], j].std(), 1e-2) if obss[:, j].sum() > 5 else 1.0 for j in range(G)])
Yn = np.where(obss, (Xs - mu_g) / sd_g, 0.0).astype(np.float32)

vc = pd.Series(tissue).value_counts()
folds = [t for t in vc.index if vc[t] >= 15 and t != "unknown"]
inf = np.isin(tissue, folds)
print(f"{n} lines, {G} proteins, {len(folds)} folds, {has_own.sum()} with own transcript", flush=True)

Ft = torch.tensor(F, device=dev); Yt = torch.tensor(Yn, device=dev)
Ot = torch.tensor(obss.astype(np.float32), device=dev)
ALPHAS = [1.0, 10.0, 100.0, 1000.0]


def normal_equations(M, Z=None, use_own=False):
    """Return A (G,p,p) and b (G,p) for the per-protein design [own?, Z?, 1].
    M is (n,G): 1 where protein j is observed in line i and the line is in the fit."""
    blocks_A, blocks_b, parts = [], [], []
    MY = M * Yt
    cols = []
    if use_own:
        cols.append(("own", None))
    if Z is not None:
        cols.append(("z", Z))
    cols.append(("one", None))
    p = (1 if use_own else 0) + (Z.shape[1] if Z is not None else 0) + 1

    def col_vec(kind, Zm, idx=None):
        if kind == "own":
            return Ft                                   # (n,G)
        if kind == "one":
            return torch.ones_like(Ft)
        return Zm[:, idx].unsqueeze(1).expand(-1, G)     # (n,G)

    flat = []
    for kind, Zm in cols:
        if kind == "z":
            flat += [("z", Zm, i) for i in range(Zm.shape[1])]
        else:
            flat.append((kind, None, None))
    A = torch.zeros(G, p, p, device=dev)
    b = torch.zeros(G, p, device=dev)
    vecs = [col_vec(k, Zm, i) for k, Zm, i in flat]
    for a_ in range(p):
        b[:, a_] = (M * vecs[a_] * Yt).sum(0)
        for c_ in range(a_, p):
            v = (M * vecs[a_] * vecs[c_]).sum(0)
            A[:, a_, c_] = v
            A[:, c_, a_] = v
    return A, b, p


def solve_gcv(A, b, M, valid, nobs, min_obs=40):
    """Pick alpha per protein by GCV, return weights (G,p).

    Only proteins with enough observations are solved. A protein with too few makes its
    normal-equation matrix singular, and because torch.linalg.solve raises for the whole
    batch, one such protein would otherwise knock out an alpha for every protein at once
    and leave them all over-regularized. A small jitter on the full diagonal, the
    intercept included, keeps the retained systems well posed.
    """
    G_, p = b.shape
    W = torch.zeros(G_, p, device=dev, dtype=torch.float64)
    idx = torch.where(valid & (nobs >= min_obs))[0]
    if len(idx) == 0:
        return W.float()
    A64 = A[idx].double(); b64 = b[idx].double()
    yy = (M * Yt * Yt).sum(0).double()[idx]
    nb = nobs.double()[idx]
    eye = torch.eye(p, device=dev, dtype=torch.float64)
    best = torch.full((len(idx),), float("inf"), device=dev, dtype=torch.float64)
    Wi = torch.zeros(len(idx), p, device=dev, dtype=torch.float64)
    for a in ALPHAS:
        R = eye * a
        R[-1, -1] = 0.0
        Areg = A64 + R + eye * 1e-6
        w = torch.linalg.solve(Areg, b64.unsqueeze(-1)).squeeze(-1)
        tr = torch.diagonal(torch.linalg.solve(Areg, A64), dim1=1, dim2=2).sum(1)
        rss = yy - 2 * (w * b64).sum(1) + torch.einsum("gp,gpq,gq->g", w, A64, w)
        g = rss.clamp_min(0) / (nb - tr).clamp_min(1e-3) ** 2
        better = g < best
        best = torch.where(better, g, best)
        Wi = torch.where(better.unsqueeze(1), w, Wi)
    W[idx] = Wi
    return W.float()


ARMS = ["own_rna", "own_rna_state", "rna_latent", "prot_latent_from_rna", "prot_latent"]
pred = {k: np.full((n, G), np.nan, np.float32) for k in ARMS}
inf_t = torch.tensor(inf.astype(np.float32), device=dev)

for t in folds:
    te = (tissue == t); tr = inf & ~te
    f = MLPRegressor(hidden_layer_sizes=(256, 256), max_iter=2000, early_stopping=True,
                     random_state=0, alpha=1e-3).fit(Zr[tr], Zp[tr])
    Zp_hat = f.predict(Zr).astype(np.float32)
    Zrt = torch.tensor(Zr, device=dev)
    Zpt = torch.tensor(Zp, device=dev)
    Zht = torch.tensor(Zp_hat, device=dev)
    Mtr = Ot * torch.tensor(tr.astype(np.float32), device=dev).unsqueeze(1)
    nobs = Mtr.sum(0)
    te_idx = torch.tensor(np.where(te)[0], device=dev)

    specs = {"own_rna": (None, True), "own_rna_state": (Zrt, True),
             "rna_latent": (Zrt, False), "prot_latent_from_rna": (Zht, False),
             "prot_latent": (Zpt, False)}
    has_own_t = torch.tensor(has_own, device=dev)
    for arm, (Zm, use_own) in specs.items():
        A, b, p = normal_equations(Mtr, Zm, use_own)
        valid = has_own_t if use_own else torch.ones(G, dtype=torch.bool, device=dev)
        W = solve_gcv(A, b, Mtr, valid, nobs)
        # predict for held-out lines
        comp = []
        if use_own:
            comp.append(Ft[te_idx])                                   # (k,G)
        if Zm is not None:
            comp.append(Zm[te_idx])                                   # (k,d) -> expand later
        k = len(te_idx)
        P = torch.zeros(k, G, device=dev)
        ci = 0
        if use_own:
            P += Ft[te_idx] * W[:, ci].unsqueeze(0); ci += 1
        if Zm is not None:
            d = Zm.shape[1]
            P += Zm[te_idx] @ W[:, ci:ci + d].T
            ci += d
        P += W[:, ci].unsqueeze(0)
        pr = P.cpu().numpy()
        if arm in ("own_rna", "own_rna_state"):
            pr[:, ~has_own] = np.nan
        bad = ((nobs < 40) | (W.abs().sum(1) == 0)).cpu().numpy()
        pr[:, bad] = np.nan
        pred[arm][np.where(te)[0]] = pr
    print("fold", t, "done", flush=True)

rows = []
for t in folds:
    te = (tissue == t)
    for j in range(G):
        m = te & obss[:, j]
        if m.sum() < 10:
            continue
        y = Yn[m, j]
        if y.std() < 1e-6:
            continue
        ss = ((y - y.mean()) ** 2).sum()
        r = {"protein": prot.symbol.iloc[j], "tissue": t, "n": int(m.sum()),
             "detection": float(obss[:, j].mean()), "sd": float(y.std())}
        for k in ARMS:
            p_ = pred[k][m, j]
            r[k] = float(1 - ((y - p_) ** 2).sum() / ss) if np.isfinite(p_).all() else np.nan
        rows.append(r)
df = pd.DataFrame(rows)
df.to_csv(f"{outdir}/per_protein_tissue_r2.csv", index=False)

both = df.dropna(subset=ARMS)
per_t = both.groupby("tissue")[ARMS].median()
summ = {"n_rows": int(len(df)), "n_complete": int(len(both)),
        "median": {k: float(both[k].median()) for k in ARMS},
        "frac_positive": {k: float((both[k] > 0).mean()) for k in ARMS},
        "tissue_vote_mean": {k: float(per_t[k].mean()) for k in ARMS},
        "tissue_vote_table": per_t.round(4).to_dict(),
        "paired_deltas_median": {
            "state_minus_own": float((both.own_rna_state - both.own_rna).median()),
            "oracle_minus_best_deployable": float(
                (both.prot_latent - both[["own_rna", "own_rna_state", "rna_latent",
                                          "prot_latent_from_rna"]].max(axis=1)).median())}}
json.dump(summ, open(f"{outdir}/s5b_report.json", "w"), indent=2)
print(json.dumps({k: summ[k] for k in ("n_complete", "median", "frac_positive",
                                       "tissue_vote_mean", "paired_deltas_median")}, indent=2), flush=True)
