"""s23 -- RNA->protein slopes corrected for RNA error and for abundance-dependent detection.

The proposal's measurement model, per protein g and line c in tissue t:
    r_gc ~ N(x_gc, s_g^2)                    RNA is a noisy copy of true RNA
    y_gc ~ N(a_gt + b_g x_gc, sigma_g^2)     tissue intercepts, so b is a WITHIN-tissue slope
    P(observed | y_gc) = logistic(alpha_g + beta_g y_gc),  beta_g >= 0
For normal x the error model is equivalent to regressing on r and dividing the slope by the
within-tissue reliability lambda_g, which 155 twice-sequenced lines estimate. Unobserved y
are integrated out by Gauss-Hermite quadrature. Simulations with known truth come first.
Usage: python -I src/s23_slopes.py <projdir> <outdir>
"""
import sys, os, json, re
import numpy as np, pandas as pd, torch
from scipy import stats
R, OUT = sys.argv[1:3]; os.makedirs(OUT, exist_ok=True); torch.manual_seed(0); rng = np.random.default_rng(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.set_num_threads(4)
gh_x, gh_w = np.polynomial.hermite_e.hermegauss(12); gh_w = gh_w/gh_w.sum()

def fit(Rn, Y, tis, detect=True, steps=400, beta_fix=None, prior=.5):
    """All proteins at once. Rn (n,G) tissue-centred RNA in SD units; Y (n,G) protein in SD units, nan = missing."""
    n, G = Y.shape; O = np.isfinite(Y); D = pd.get_dummies(tis).to_numpy(np.float32); nt = D.sum(0)
    # moment start: tissue means on observed values, then the complete-case slope
    cnt = D.T @ O; m0 = (D.T @ np.where(O, Y, 0))/np.maximum(cnt, 1); Yc = np.where(O, Y - D @ m0, 0); Rm = D @ ((D.T @ (Rn*O))/np.maximum(cnt, 1)); Rc = (Rn-Rm)*O
    b0 = (Rc*Yc).sum(0)/np.maximum((Rc**2).sum(0), 1e-6)
    if not detect: return b0
    t = lambda a: torch.tensor(np.asarray(a, np.float32), device=dev)
    a = t(m0 - ((D.T @ (Rn*O))/np.maximum(cnt, 1))*b0).requires_grad_(); b = t(b0).requires_grad_(); ls = t(np.log(np.sqrt((Yc-Rc*b0)**2).sum(0)/np.maximum(O.sum(0), 1)*1.25+1e-2)).requires_grad_()
    al = t(np.log(O.mean(0)+.02)-np.log(1-O.mean(0)+.02)).requires_grad_(); lb = torch.zeros(G, device=dev, requires_grad=True)
    y, o, rn, d = t(np.nan_to_num(Y)), t(O), t(Rn), t(D); gx, gw = t(gh_x), t(gh_w); P = [a, b, ls, al] + ([lb] if beta_fix is None else []); opt = torch.optim.Adam(P, lr=.03)
    for s in range(steps):
        be = torch.nn.functional.softplus(lb) if beta_fix is None else torch.full((G,), float(beta_fix), device=dev); sg = ls.exp(); mu = d @ a + rn*b
        ll = o*(-.5*((y-mu)/sg)**2 - ls + torch.nn.functional.logsigmoid(al+be*y))
        miss = sum(w*torch.sigmoid(-(al+be*(mu+sg*x))) for x, w in zip(gx, gw)); ll = ll + (1-o)*torch.log(miss+1e-9)
        # weak ridge on tissue offsets (a tissue with almost no detections is unidentified) and a weak prior on beta
        loss = -ll.sum() + .5*prior*((a-a.mean(0))**2).sum() + .5*((be-1)**2).sum(); opt.zero_grad(); loss.backward(); opt.step()
        if s == int(steps*.7):
            for g in opt.param_groups: g["lr"] = .008
    be = torch.nn.functional.softplus(lb).detach().cpu().numpy() if beta_fix is None else np.full(G, beta_fix)
    return b.detach().cpu().numpy(), be

rep = {}
# ------------------------------------------------------------------ simulation
rm = pd.read_csv(f"{R}/out/rna/rna_models.csv"); tis = rm.tissue.fillna("unknown").astype(str).to_numpy(); vc = pd.Series(tis).value_counts(); kl = np.isin(tis, [t for t in vc.index if vc[t] >= 10 and t != "unknown"]); tisk = tis[kl]; n = len(tisk); D = pd.get_dummies(tisk).to_numpy(float)
cen = lambda A: A - D @ ((D.T @ A)/D.sum(0)[:, None])
rows = []
for b in (0., .3, .7, 1.):
    for lam in (.5, .7, .9):
        for be in (0., 1., 2.):
            g = 60; x = rng.normal(size=(n, g))*np.sqrt(lam); r = x + rng.normal(size=(n, g))*np.sqrt(1-lam); y = D @ rng.normal(0, .5, (D.shape[1], g)) + b*x + rng.normal(0, .8, (n, g))
            alp = .7; o = rng.random((n, g)) < 1/(1+np.exp(-(alp+be*(y-y.mean(0))))); Yo = np.where(o, y, np.nan); r = cen(r)
            nv = fit(r, Yo, tisk, False); de, bh = fit(r, Yo, tisk); rows.append(dict(true=b, lam=lam, beta=be, miss=float(1-o.mean()), naive=np.median(nv), detect=np.median(de), rna=np.median(nv/lam), both=np.median(de/lam), beta_hat=np.median(bh)))
sim = pd.DataFrame(rows); sim.to_csv(f"{OUT}/simulation.csv", index=False); print(sim.round(3).to_string(), flush=True)
rep["simulation"] = {c: {"mean_bias": float((sim[c]-sim.true).mean()), "max_abs_bias": float((sim[c]-sim.true).abs().max())} for c in ("naive", "detect", "rna", "both")}; print(json.dumps(rep["simulation"], indent=1), flush=True)

# ------------------------------------------------------------------ real data
prot = pd.read_csv(f"{R}/out/s1/proteins.csv"); sym = prot.symbol.astype(str).to_numpy(); pm = pd.Index(pd.read_csv(f"{R}/out/s1/models.csv").model_id.astype(str)); tg = pd.read_csv(f"{R}/out/rna/rna_genes.csv").gene_symbol.astype(str).to_numpy()
T = np.load(f"{R}/out/rna/rna_tpm.npy"); X = np.load(f"{R}/out/s1/X.npy")[pm.get_indexer(rm.model_id.astype(str))]
tf = {}; [tf.setdefault(s, i) for i, s in enumerate(tg)]; ff = {}; [ff.setdefault(s, i) for i, s in enumerate(sym)]; fin = np.isfinite(T).all(0)
kp = np.array([i for s, i in ff.items() if s in tf and fin[tf[s]]]); S = sym[kp]; RN = cen(T[kl][:, [tf[s] for s in S]].astype(float)); Y = X[kl][:, kp].astype(float); O = np.isfinite(Y)
# within-tissue RNA reliability from lines sequenced at both centres
M = pd.read_csv(f"{R}/data/ext/depmap24q2/Model.csv"); E = pd.read_csv(f"{R}/data/ext/depmap24q2/expr_logp1.csv", index_col=0); E.columns = [re.sub(r" \(\d+\)$", "", c) for c in E.columns]; E = E.loc[:, ~E.columns.duplicated()]
s2a = M[M.ModelID.isin(E.index)].dropna(subset=["SangerModelID"]).drop_duplicates("SangerModelID").set_index("SangerModelID").ModelID
w = ((rm.data_source == "Sanger") & rm.model_id.isin(s2a.index)).to_numpy(); tw = tis[w]; v2 = pd.Series(tw).value_counts(); k2 = np.isin(tw, v2[v2 >= 3].index); D2 = pd.get_dummies(tw[k2]).to_numpy(float); c2 = lambda A: A - D2 @ ((D2.T @ A)/D2.sum(0)[:, None])
a1 = c2(T[w][k2][:, [tf[s] for s in S]].astype(float)); a2 = c2(E.loc[s2a[rm.model_id[w][k2]].values].reindex(columns=S).to_numpy(float))
with np.errstate(all="ignore"):
    cov = (a1*a2).sum(0); lam = cov/np.sqrt((a1**2).sum(0)*(a2**2).sum(0))
sdr = RN.std(0); ok = np.isfinite(lam) & (lam > .2) & (sdr > .15) & (O.sum(0) >= 150)
rep["n_reliability_lines"] = int(k2.sum()); rep["lambda_within_tissue"] = {q: float(np.nanquantile(lam, p)) for q, p in (("q25", .25), ("median", .5), ("q75", .75))}; rep["n_proteins"] = int(ok.sum())
Y, RN, O, S, lam, sdr = Y[:, ok], RN[:, ok], O[:, ok], S[ok], lam[ok], sdr[ok]; mu, sd = np.nanmean(Y, 0), np.nanstd(Y, 0); Yz, Rz = (Y-mu)/sd, RN/sdr; u = sd/sdr        # u: back to log2 protein per log2 RNA
nv = fit(Rz, Yz, tisk, False)*u; dt, bh = fit(Rz, Yz, tisk); dt = dt*u
res = pd.DataFrame({"protein": S, "lambda": lam, "detection": O.mean(0), "beta": bh, "naive": nv, "detect": dt}); scan = []
for sh in (0, .25, .5, .75, 1.):                   # share of the cross-lab disagreement that is Sanger-side error
    l = 1 - sh*(1-lam); scan.append(dict(share=sh, no_detect=float(np.median(nv/l)), detect=float(np.median(dt/l)))); res[f"both_{sh}"] = dt/l
rep["scan"] = scan; rep["beta_median"] = float(np.median(bh))
for be in (0., .5, 1., 2.): rep[f"detect_beta_fixed_{be}"] = float(np.median(fit(Rz, Yz, tisk, beta_fix=be)[0]*u))
# who is buffered, after correction
F = pd.read_csv(f"{R}/out/s12/per_protein_features.csv")[["protein", "abundance", "string_degree"]+[c for c in pd.read_csv(f"{R}/out/s12/per_protein_features.csv", nrows=1).columns if c.startswith("fam_")]]
corum = {g for l in open(f"{R}/data/ext/corum/corum_enrichr.gmt") if "(human)" in l.split("\t")[0] for g in l.rstrip("\n").split("\t")[2:]}; res["corum"] = res.protein.isin(corum).astype(int)
L = pd.read_csv(f"{R}/data/ext/gnomad/lof_v211.bgz", sep="\t", compression="gzip")[["gene", "oe_lof_upper"]].drop_duplicates("gene").rename(columns={"gene": "protein", "oe_lof_upper": "loeuf"}); res = res.merge(F, on="protein", how="left").merge(L, on="protein", how="left"); res.to_csv(f"{OUT}/slopes.csv", index=False)
def part(a, b, ctl, d):
    d = d.dropna(subset=[a, b]+ctl); Z = np.column_stack([stats.rankdata(d[c]) for c in ctl]+[np.ones(len(d))]); f = lambda v: (lambda z: z-Z@np.linalg.lstsq(Z, z, rcond=None)[0])(stats.rankdata(v)); r, p = stats.pearsonr(f(d[a]), f(d[b])); return {"rho": float(r), "p": float(p), "n": int(len(d))}
for s in ("naive", "both_0.5", "both_1.0"):
    rep[f"assoc_{s}"] = {"median_corum": float(res[res.corum == 1][s].median()), "median_other": float(res[res.corum == 0][s].median()), "partial_corum": part(s, "corum", ["abundance", "detection"], res), "partial_loeuf": part(s, "loeuf", ["abundance", "detection", "corum"], res), "partial_degree": part(s, "string_degree", ["abundance", "detection"], res),
        "families": {f[4:]: float(res[res[f] == 1][s].median()) for f in res.columns if f.startswith("fam_") and (res[f] == 1).sum() >= 8}}
json.dump(rep, open(f"{OUT}/s23_report.json", "w"), indent=1); print(json.dumps({k: v for k, v in rep.items() if k != "simulation"}, indent=1))
