"""s26 -- can ProtVAE's intervals be made honest, and does that survive distribution shift?

Nominal 90% intervals cover ~60% (S15). Split-conformal repair: score |y-p|/scale on calibration lines,
take the finite-sample quantile, apply it to disjoint lines. Lines, not entries, are the split unit.
Three sources of calibration: (a) other ProCan lines, (b) the same transplanted unchanged to a held-out
lineage or CCLE, (c) k lines of the new domain itself.
Usage: python -I src/s26_calibration.py <dumpdir> <outdir>"""
import sys, os, glob, json
import numpy as np, pandas as pd
from scipy import stats
D, OUT = sys.argv[1:3]; os.makedirs(OUT, exist_ok=True); A = .1; NS = 50; rows = []
def load(f):
    z = np.load(f); nu = z["nu"]; sg = np.broadcast_to(z["sg"], (max(int(z["j"].max())+1, z["sg"].size),)) if z["sg"].ndim == 0 else z["sg"]
    q = stats.t.ppf(1-A/2, nu[z["j"]]) if nu.ndim else np.full(len(z["j"]), stats.norm.ppf(1-A/2)); s = sg[z["j"]]*q        # nominal half-width
    return dict(i=z["i"], j=z["j"], e=np.abs(z["y"]-z["p"]), h=s, mnar=z["mnar"])
def quant(v, a=A): n = len(v); return np.partition(v, min(n-1, int(np.ceil((n+1)*(1-a)))-1))[min(n-1, int(np.ceil((n+1)*(1-a)))-1)]
def ev(d, c, m=None):
    m = np.ones(len(d["e"]), bool) if m is None else m; ok = d["e"][m] <= c*d["h"][m]; mn = d["mnar"][m]
    pl = pd.Series(ok).groupby(d["i"][m]).mean(); pp = pd.Series(ok).groupby(d["j"][m]).agg(["mean", "size"]); pp = pp[pp["size"] >= 20]["mean"]
    return dict(coverage=ok.mean(), mcar=ok[~mn].mean(), mnar=ok[mn].mean(), width=float(np.median(2*c*d["h"][m])), worst_decile_line=float(pl.quantile(.1)), prot_q10=float(pp.quantile(.1)) if len(pp) else np.nan)
fs = {tuple(os.path.basename(f)[5:-4].split("__")): f for f in glob.glob(f"{D}/dump_*.npz")}; print(sorted(fs))
for mdl in ("free_t", "t_det", "t", "gauss"):
    k1 = ("L1_new_line", mdl, "L1_new_line")
    if k1 not in fs: continue
    src = load(fs[k1]); dom = {"new line": src}
    for (tag, m, lvl), f in fs.items():
        if m == mdl and lvl != "L1_new_line" and tag in ("L1_new_line", lvl): dom[lvl] = load(f)
    for name, d in dom.items(): rows.append(dict(model=mdl, domain=name, method="nominal", k=0, **ev(d, 1.)))
    for s in range(NS):
        g = np.random.default_rng(s); L = np.unique(src["i"]); cal = np.isin(src["i"], g.choice(L, len(L)//2, replace=False)); c = quant(src["e"][cal]/src["h"][cal])
        rows.append(dict(model=mdl, domain="new line", method="conformal, ProCan lines", k=len(L)//2, c=c, **ev(src, c, ~cal)))
        for name, d in dom.items():
            if name == "new line": continue
            rows.append(dict(model=mdl, domain=name, method="conformal, ProCan lines", k=len(L)//2, c=c, **ev(d, c)))
            Ld = np.unique(d["i"])
            for k in (5, 10, 20, 50):
                if k > len(Ld)//2: continue
                cd = np.isin(d["i"], g.choice(Ld, k, replace=False)); c2 = quant(d["e"][cd]/d["h"][cd]); rows.append(dict(model=mdl, domain=name, method="conformal, target lines", k=k, c=c2, **ev(d, c2, ~cd)))
T = pd.DataFrame(rows); T.to_csv(f"{OUT}/calibration_raw.csv", index=False); S = T.groupby(["model", "domain", "method", "k"]).mean(numeric_only=True).reset_index(); S["sd_cov"] = T.groupby(["model", "domain", "method", "k"]).coverage.std().values; S.to_csv(f"{OUT}/calibration.csv", index=False); print(S.round(3).to_string())
