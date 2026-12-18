"""Per-protein variance decomposition through the two embeddings.

For every protein we ask how much of its across-line variation, inside a held-out tissue,
is reached by each of:
  own_rna     - the protein's own transcript (the standard proxy)
  rna_latent  - the whole scVI RNA embedding, mapped through a learned f and the ProtVAE decoder
  prot_latent - the protein VAE's own embedding (the ceiling a 32-d protein state can reach)
The gap between prot_latent and rna_latent is variation that the protein embedding captures
and RNA cannot - a latent-space estimate of post-transcriptional variation.

Scoring is leave-one-lineage-out and within-tissue, so tissue identity earns nothing.
Usage: python -I src/s5_decompose.py <protlatent> <protmodel.pt> <s1dir> <rnadir> <outdir> [likelihood] [latent]
"""
import sys, os, json
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import RidgeCV
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from protvae import ProtVAE  # noqa: E402

lat_p, model_p, s1dir, rnadir, outdir = sys.argv[1:6]
likelihood = sys.argv[6] if len(sys.argv) > 6 else "studentt"
n_latent = int(sys.argv[7]) if len(sys.argv) > 7 else 32
os.makedirs(outdir, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"

X = np.load(f"{s1dir}/X.npy"); obs = np.load(f"{s1dir}/obs.npy")
prot = pd.read_csv(f"{s1dir}/proteins.csv"); pm = pd.read_csv(f"{s1dir}/models.csv")
Zp_all = np.load(lat_p)
Zr_all = np.load(f"{rnadir}/scvi_latent.npy")
rm = pd.read_csv(f"{rnadir}/scvi_models.csv")
T = np.load(f"{rnadir}/rna_tpm.npy")
rg = pd.read_csv(f"{rnadir}/rna_genes.csv")

pi = {m: i for i, m in enumerate(pm.model_id.astype(str))}
ri = {m: i for i, m in enumerate(rm.model_id.astype(str))}
shared = [m for m in pm.model_id.astype(str) if m in ri]
ip = np.array([pi[m] for m in shared]); ir = np.array([ri[m] for m in shared])
Zp, Zr = Zp_all[ip], Zr_all[ir]
Xs, obss = X[ip], obs[ip]
tissue = rm.set_index(rm.model_id.astype(str)).loc[shared, "tissue"].fillna("unknown").to_numpy().astype(str)
print(f"{len(shared)} paired lines", flush=True)

# own-transcript matrix aligned to the protein panel
Tm = T[ir].copy()  # release is already log2(TPM+1)
sym2col = {}
for k, s in enumerate(rg.gene_symbol.astype(str)):
    sym2col.setdefault(s, k)
own_col = np.array([sym2col.get(s, -1) for s in prot.symbol.astype(str)])
# 51 transcripts carry NaN in the merged release; they cannot serve as predictors
bad_tx = ~np.isfinite(Tm).all(0)
has_own = (own_col >= 0) & ~bad_tx[np.clip(own_col, 0, None)]
print(f"{has_own.sum()} of {len(own_col)} proteins have a matching transcript", flush=True)

Zp = StandardScaler().fit_transform(Zp)
Zr = StandardScaler().fit_transform(Zr)

vc = pd.Series(tissue).value_counts()
folds = [t for t in vc.index if vc[t] >= 15 and t != "unknown"]
inf = np.isin(tissue, folds)
print(f"{len(folds)} folds covering {inf.sum()} lines", flush=True)

# protein decoder, to turn latent predictions back into protein values
net = ProtVAE(Xs.shape[1], n_latent, 512, 2, 0.1, likelihood=likelihood,
              detection="selfmask", use_mask_input=True).to(dev)
sd = torch.load(model_p, map_location=dev)
net.load_state_dict(sd); net.eval()


def decode(Z):
    with torch.no_grad():
        return net.decode(torch.tensor(Z, dtype=torch.float32, device=dev)).cpu().numpy()


# standardize protein values the same way the VAE saw them
mu_g = np.array([Xs[obss[:, j], j].mean() if obss[:, j].sum() > 5 else 0.0 for j in range(Xs.shape[1])])
sd_g = np.array([max(Xs[obss[:, j], j].std(), 1e-2) if obss[:, j].sum() > 5 else 1.0 for j in range(Xs.shape[1])])
Y = np.where(obss, (Xs - mu_g) / sd_g, np.nan)

rows = []
pred_store = {k: np.full_like(Y, np.nan) for k in ("own_rna", "rna_latent", "prot_latent")}
for t in folds:
    te = (tissue == t); tr = inf & ~te
    # f: RNA latent -> protein latent, fitted without this tissue
    f = MLPRegressor(hidden_layer_sizes=(256, 256), max_iter=2000, early_stopping=True,
                     random_state=0, alpha=1e-3).fit(Zr[tr], Zp[tr])
    Zp_hat_te = f.predict(Zr[te])
    pred_store["rna_latent"][te] = decode(Zp_hat_te.astype(np.float32))
    pred_store["prot_latent"][te] = decode(Zp[te].astype(np.float32))
    # own transcript: one ridge per protein, fitted on the training tissues
    for j in np.where(has_own)[0]:
        mtr = tr & obss[:, j]
        if mtr.sum() < 40:
            continue
        x = Tm[:, own_col[j]].reshape(-1, 1)
        r = RidgeCV(alphas=np.logspace(-2, 4, 15)).fit(x[mtr], Y[mtr, j])
        pred_store["own_rna"][te, j] = r.predict(x[te]).ravel()
    print("fold", t, "done", flush=True)

# score each protein inside each held-out tissue, against that tissue's own mean
res = []
for t in folds:
    te = (tissue == t)
    for j in range(Y.shape[1]):
        m = te & obss[:, j]
        if m.sum() < 10:
            continue
        y = Y[m, j]
        if y.std() < 1e-6:
            continue
        ss_tot = ((y - y.mean()) ** 2).sum()
        row = {"protein": prot.symbol.iloc[j], "tissue": t, "n": int(m.sum()),
               "detection": float(obss[:, j].mean())}
        for k, Pm_ in pred_store.items():
            p = Pm_[m, j]
            row[k] = float(1 - ((y - p) ** 2).sum() / ss_tot) if np.isfinite(p).all() else np.nan
        res.append(row)
df = pd.DataFrame(res)
df.to_csv(f"{outdir}/per_protein_tissue_r2.csv", index=False)

summ = {}
for k in ("own_rna", "rna_latent", "prot_latent"):
    s = df[k].dropna()
    summ[k] = {"median_r2": float(s.median()), "mean_r2": float(s.mean()),
               "frac_positive": float((s > 0).mean()), "n": int(len(s))}
# paired, within protein-tissue
both = df.dropna(subset=["own_rna", "rna_latent", "prot_latent"])
summ["paired_n"] = int(len(both))
summ["delta_rnalatent_minus_ownrna"] = float((both.rna_latent - both.own_rna).median())
summ["delta_protlatent_minus_rnalatent"] = float((both.prot_latent - both.rna_latent).median())
# per tissue, so each tissue gets one vote
per_t = both.groupby("tissue")[["own_rna", "rna_latent", "prot_latent"]].median()
summ["per_tissue_median"] = per_t.to_dict()
summ["tissue_vote"] = {k: float(per_t[k].mean()) for k in per_t.columns}
json.dump(summ, open(f"{outdir}/s5_report.json", "w"), indent=2)
print(json.dumps(summ["tissue_vote"], indent=2), flush=True)
print(json.dumps({k: summ[k] for k in ("paired_n", "delta_rnalatent_minus_ownrna",
                                       "delta_protlatent_minus_rnalatent")}, indent=2), flush=True)
