"""Per-protein variance decomposition, leave-one-lineage-out, all arms matched.

Every arm is the same estimator (ridge, alpha chosen on held-in lines) applied to a
different feature set, so differences are about information, not about model class:

  own_rna              the protein's own transcript                      [deployable]
  own_rna_state        own transcript + the scVI RNA embedding           [deployable]
  rna_latent           the scVI RNA embedding alone                      [deployable]
  prot_latent_from_rna the protein embedding predicted from RNA by f     [deployable]
  prot_latent          the protein embedding itself                      [ORACLE]

prot_latent uses protein measured in the held-out line, so it locates information rather
than offering a predictor. The gap between it and the deployable arms is the part of
protein variation that a protein state captures and RNA does not reach.

Scores are within held-out tissue, against that tissue's own mean, so tissue identity
earns nothing.
Usage: python -I src/s5b_decompose.py <protlatent.npy> <s1dir> <rnadir> <outdir>
"""
import sys, os, json
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

lat_p, s1dir, rnadir, outdir = sys.argv[1:5]
os.makedirs(outdir, exist_ok=True)

X = np.load(f"{s1dir}/X.npy"); obs = np.load(f"{s1dir}/obs.npy")
prot = pd.read_csv(f"{s1dir}/proteins.csv"); pm = pd.read_csv(f"{s1dir}/models.csv")
Zp_all = np.load(lat_p)
Zr_all = np.load(f"{rnadir}/scvi_latent.npy")
rm = pd.read_csv(f"{rnadir}/scvi_models.csv")
T = np.load(f"{rnadir}/rna_tpm.npy"); rg = pd.read_csv(f"{rnadir}/rna_genes.csv")

pi = {m: i for i, m in enumerate(pm.model_id.astype(str))}
ri = {m: i for i, m in enumerate(rm.model_id.astype(str))}
shared = [m for m in pm.model_id.astype(str) if m in ri]
ip = np.array([pi[m] for m in shared]); ir = np.array([ri[m] for m in shared])
Zp = StandardScaler().fit_transform(Zp_all[ip])
Zr = StandardScaler().fit_transform(Zr_all[ir])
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
Tms = StandardScaler().fit_transform(np.nan_to_num(Tm))

# standardize protein values globally (per protein) for comparability
mu_g = np.array([Xs[obss[:, j], j].mean() if obss[:, j].sum() > 5 else 0.0 for j in range(G)])
sd_g = np.array([max(Xs[obss[:, j], j].std(), 1e-2) if obss[:, j].sum() > 5 else 1.0 for j in range(G)])
Y = np.where(obss, (Xs - mu_g) / sd_g, np.nan)

vc = pd.Series(tissue).value_counts()
folds = [t for t in vc.index if vc[t] >= 15 and t != "unknown"]
inf = np.isin(tissue, folds)
print(f"{n} lines, {G} proteins, {len(folds)} folds, {has_own.sum()} with own transcript", flush=True)

ALPHAS = np.array([1.0, 10.0, 100.0, 1000.0])


def ridge_fit_predict(Xtr, ytr, Xte, alphas=ALPHAS):
    """Ridge with alpha chosen by leave-one-out GCV on the training rows. Small d, so
    the closed form is cheap."""
    d = Xtr.shape[1]
    Xc = np.hstack([Xtr, np.ones((len(Xtr), 1))])
    Xq = np.hstack([Xte, np.ones((len(Xte), 1))])
    XtX = Xc.T @ Xc
    Xty = Xc.T @ ytr
    best, bw = np.inf, None
    for a in alphas:
        R = np.eye(d + 1) * a
        R[-1, -1] = 0.0
        try:
            w = np.linalg.solve(XtX + R, Xty)
        except np.linalg.LinAlgError:
            continue
        # GCV. trace(H) = trace((X'X+R)^-1 X'X), a d x d computation - never form the
        # n x n hat matrix, which would dominate the cost at ~900 lines per fit.
        try:
            tr = float(np.trace(np.linalg.solve(XtX + R, XtX)))
            r = ytr - Xc @ w
            g = (r @ r) / max((len(ytr) - tr) ** 2, 1e-6)
        except np.linalg.LinAlgError:
            continue
        if g < best:
            best, bw = g, w
    if bw is None:
        bw = np.zeros(d + 1); bw[-1] = ytr.mean()
    return Xq @ bw


ARMS = ["own_rna", "own_rna_state", "rna_latent", "prot_latent_from_rna", "prot_latent"]
pred = {k: np.full((n, G), np.nan) for k in ARMS}

for t in folds:
    te = (tissue == t); tr = inf & ~te
    f = MLPRegressor(hidden_layer_sizes=(256, 256), max_iter=2000, early_stopping=True,
                     random_state=0, alpha=1e-3).fit(Zr[tr], Zp[tr])
    Zp_hat = np.zeros_like(Zp); Zp_hat[te] = f.predict(Zr[te]); Zp_hat[tr] = f.predict(Zr[tr])
    feats = {
        "rna_latent": Zr,
        "prot_latent_from_rna": Zp_hat,
        "prot_latent": Zp,
    }
    for j in range(G):
        mtr = tr & obss[:, j]
        if mtr.sum() < 40 or not te.any():
            continue
        y = Y[:, j]
        for k, Fm in feats.items():
            pred[k][te, j] = ridge_fit_predict(Fm[mtr], y[mtr], Fm[te])
        if has_own[j]:
            o = Tms[:, own_col[j]].reshape(-1, 1)
            pred["own_rna"][te, j] = ridge_fit_predict(o[mtr], y[mtr], o[te])
            os_ = np.hstack([o, Zr])
            pred["own_rna_state"][te, j] = ridge_fit_predict(os_[mtr], y[mtr], os_[te])
    print("fold", t, "done", flush=True)

rows = []
for t in folds:
    te = (tissue == t)
    for j in range(G):
        m = te & obss[:, j]
        if m.sum() < 10:
            continue
        y = Y[m, j]
        if y.std() < 1e-6:
            continue
        ss = ((y - y.mean()) ** 2).sum()
        r = {"protein": prot.symbol.iloc[j], "tissue": t, "n": int(m.sum()),
             "detection": float(obss[:, j].mean()), "sd": float(y.std())}
        for k in ARMS:
            p = pred[k][m, j]
            r[k] = float(1 - ((y - p) ** 2).sum() / ss) if np.isfinite(p).all() else np.nan
        rows.append(r)
df = pd.DataFrame(rows)
df.to_csv(f"{outdir}/per_protein_tissue_r2.csv", index=False)

both = df.dropna(subset=ARMS)
summ = {"n_rows": int(len(df)), "n_complete": int(len(both)),
        "median": {k: float(both[k].median()) for k in ARMS},
        "frac_positive": {k: float((both[k] > 0).mean()) for k in ARMS}}
per_t = both.groupby("tissue")[ARMS].median()
summ["tissue_vote_mean"] = {k: float(per_t[k].mean()) for k in ARMS}
summ["tissue_vote_table"] = per_t.round(4).to_dict()
summ["paired_deltas_median"] = {
    "state_minus_own": float((both.own_rna_state - both.own_rna).median()),
    "protfromrna_minus_state": float((both.prot_latent_from_rna - both.own_rna_state).median()),
    "oracle_minus_best_deployable": float(
        (both.prot_latent - both[["own_rna", "own_rna_state", "rna_latent",
                                  "prot_latent_from_rna"]].max(axis=1)).median()),
}
json.dump(summ, open(f"{outdir}/s5b_report.json", "w"), indent=2)
print(json.dumps({k: summ[k] for k in ("n_complete", "median", "frac_positive",
                                       "tissue_vote_mean", "paired_deltas_median")}, indent=2), flush=True)
