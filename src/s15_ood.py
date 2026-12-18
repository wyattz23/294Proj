"""s15_ood.py -- out-of-distribution evaluation of ProtVAE.

The model table in the paper scores held-out *entries* of lines the model was
fitted on.  That is an imputation benchmark: it measures how well a model fills
gaps in a proteome it has already seen, and says nothing about what happens when
it meets a proteome it was never fitted on.  The distinction matters most for the
model we declared the winner, because the free-latent variant has no encoder at
all -- it carries one free variational parameter per *training* line, so a new
sample cannot be encoded, only optimised for.

Four levels of shift, in increasing order:

  L0  new entries, seen line, seen platform   (the paper's protocol, for reference)
  L1  new line,    seen platform              (20% of ProCan lines held out entirely)
  L2  new lineage, seen platform              (leave-one-tissue-out, largest tissues)
  L3  new platform (CCLE TMT: different lab, different instrument, different
                    quantification chemistry; 292 lines on the same protein index)

Every unseen line is presented identically: the model sees a *context* of 80% of
that line's observed entries and must predict the remaining 20%, half chosen at
random (MCAR) and half chosen as that line's lowest remaining values (MNAR).
Values are per-protein z-scores computed on TRAINING lines only, so a model that
returns the protein's mean scores exactly r = 0 and RMSE = 1; any positive r is
protein-protein structure that survived the shift.

Usage:
    python -I src/s15_ood.py out/s1 out/ccle out/s4 out/s15
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from protvae import ProtVAE, NBVAE, mlp  # noqa: E402

S1, CCLE, S4, OUT = sys.argv[1:5]
os.makedirs(OUT, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
SEED = int(os.environ.get("S15_SEED", 0))
LATENT = int(os.environ.get("S15_LATENT", 32))
HIDDEN = int(os.environ.get("S15_HIDDEN", 512))
EPOCHS = int(os.environ.get("S15_EPOCHS", 1200))
PATIENCE = int(os.environ.get("S15_PATIENCE", 300))
FREE_STEPS = int(os.environ.get("S15_FREE_STEPS", 400))
N_LINEAGE = int(os.environ.get("S15_N_LINEAGE", 4))
print(f"device={dev}", flush=True)


# ------------------------------------------------------------------ data
X = np.load(f"{S1}/X.npy").astype(np.float32)
obs = np.load(f"{S1}/obs.npy")
pm = pd.read_csv(f"{S1}/models.csv")
n, G = X.shape
print(f"ProCan {n} x {G}, {100*(1-obs.mean()):.1f}% missing", flush=True)

tiss = (pd.read_csv(f"{S4}/paired_models.csv")
        .drop_duplicates("model_id").set_index("model_id").tissue)
lineage = pm.model_id.map(tiss).fillna("unknown").values
# A per-protein correlation over a held-out lineage needs enough held-out lines
# to estimate it: at a 20% target rate, 100 lines give ~20 target entries per
# protein, which is the floor evaluate() enforces.  Smaller lineages produce
# almost no scorable proteins, so leave-one-lineage-out runs on the large ones.
big = [t for t, c in pd.Series(lineage).value_counts().items()
       if t != "unknown" and c >= 100]
print(f"{len(big)} lineages with >=100 lines: {big}", flush=True)

Cx = np.load(f"{CCLE}/ccle_X.npy").astype(np.float32)
Cobs = np.isfinite(Cx)
Cx = np.nan_to_num(Cx)
print(f"CCLE {Cx.shape}, {Cobs.any(0).sum()} proteins shared", flush=True)


def masked_moments(A, M, min_n=5):
    """Per-column mean and SD over the entries M selects.

    Done with masked sums rather than a per-column loop: the loop form re-slices
    the whole matrix 8,453 times and dominates the runtime.
    """
    cnt = M.sum(0)
    mu = np.where(M, A, 0).sum(0) / np.maximum(cnt, 1)
    var = np.where(M, (A - mu) ** 2, 0).sum(0) / np.maximum(cnt - 1, 1)
    sd = np.maximum(np.sqrt(var), 1e-2)
    thin = cnt <= min_n
    mu[thin], sd[thin] = 0.0, 1.0
    return mu.astype(np.float32), sd.astype(np.float32)


def split_context(mask, vals, rng, frac=0.10):
    """Per line, carve that line's observed entries into context / MCAR / MNAR.

    MNAR targets are the lowest-valued entries still available after the MCAR
    draw, which mimics the detection limit that creates real missingness here.
    """
    ctx = mask.copy()
    t_mcar = np.zeros_like(mask)
    t_mnar = np.zeros_like(mask)
    for i in range(mask.shape[0]):
        o = np.flatnonzero(mask[i])
        if len(o) < 50:
            continue
        k = max(1, int(frac * len(o)))
        sel = rng.choice(len(o), k, replace=False)
        t_mcar[i, o[sel]] = True
        rest = np.setdiff1d(o, o[sel])
        lo = rest[np.argsort(vals[i, rest])[:k]]
        t_mnar[i, lo] = True
        ctx[i, o[sel]] = False
        ctx[i, lo] = False
    return ctx, t_mcar, t_mnar


# ------------------------------------------------------------------ metrics
def evaluate(pred, Z, t_mcar, t_mnar, sigma=None, nu=None):
    """Score predictions on the target entries.  pred/Z are (lines, G) arrays."""
    out = {}
    for nm, t in (("mcar", t_mcar), ("mnar", t_mnar), ("all", t_mcar | t_mnar)):
        if t.sum() == 0:
            continue
        a, b = Z[t], pred[t]
        out[f"{nm}_n"] = int(t.sum())
        out[f"{nm}_rmse"] = float(np.sqrt(np.mean((a - b) ** 2)))
        out[f"{nm}_bias"] = float(np.mean(b - a))
        out[f"{nm}_r"] = (float(np.corrcoef(a, b)[0, 1])
                          if a.std() > 1e-8 and b.std() > 1e-8 else 0.0)
    # Per-protein correlation ACROSS lines is the headline, because it is the
    # only one of these that is invariant to a per-protein offset and scale.
    # Pooled r is not: when the standardisation leaves a large constant offset on
    # each protein (as it does when ProCan's statistics are applied to TMT data),
    # predicting that offset alone buys a high pooled r while saying nothing
    # about whether across-line structure transferred.
    t = t_mcar | t_mnar
    pr = []
    for j in range(Z.shape[1]):
        i = np.flatnonzero(t[:, j])
        if len(i) >= 20 and Z[i, j].std() > 1e-8 and pred[i, j].std() > 1e-8:
            pr.append((j, np.corrcoef(Z[i, j], pred[i, j])[0, 1]))
    prv = np.full(Z.shape[1], np.nan)
    for j, v in pr:
        prv[j] = v
    pv = prv[np.isfinite(prv)]
    out["prot_r_median"] = float(np.median(pv)) if len(pv) else float("nan")
    out["prot_r_frac_pos"] = float(np.mean(pv > 0)) if len(pv) else float("nan")
    out["n_proteins_scored"] = int(len(pv))

    # per-line correlation: does the model get *this proteome* right?
    rs = []
    for i in range(Z.shape[0]):
        j = np.flatnonzero(t[i])
        if len(j) > 20 and Z[i, j].std() > 1e-8 and pred[i, j].std() > 1e-8:
            rs.append(np.corrcoef(Z[i, j], pred[i, j])[0, 1])
    out["line_r_median"] = float(np.median(rs)) if rs else float("nan")
    out["line_r_q25"] = float(np.quantile(rs, .25)) if rs else float("nan")
    out["n_lines"] = len(rs)
    if sigma is not None:
        from scipy import stats
        s = np.broadcast_to(sigma, Z.shape)[t]
        d = (Z[t] - pred[t]) / s
        q = (stats.t.ppf(.95, np.broadcast_to(nu, Z.shape)[t]) if nu is not None
             else stats.norm.ppf(.95))
        out["cov90"] = float(np.mean(np.abs(d) <= q))
        ll = (stats.t.logpdf(d, np.broadcast_to(nu, Z.shape)[t]) - np.log(s)
              if nu is not None else stats.norm.logpdf(d) - np.log(s))
        out["loglik"] = float(np.mean(ll))
    return out, prv


# ------------------------------------------------------------------ models
def fit_pca(Ztr, Mtr, rank=LATENT):
    """PCA on zero-filled standardized values; returns loadings (G, rank)."""
    A = Ztr * Mtr
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    return Vt[:rank].T.astype(np.float32)


def pca_predict(W, Zc, Mc, lam=1.0):
    """Project each line onto the loadings using only its context entries.

    Per line this is a ridge least-squares fit of the scores to the observed
    coordinates, which is the correct out-of-sample projection when the
    observation pattern differs from line to line.
    """
    Wt = torch.tensor(W, device=dev)
    P = np.zeros_like(Zc)
    for i in range(Zc.shape[0]):
        j = torch.tensor(np.flatnonzero(Mc[i]), device=dev)
        if len(j) < LATENT:
            continue
        Wi = Wt[j]
        x = torch.tensor(Zc[i][Mc[i]], device=dev)
        A = Wi.T @ Wi + lam * torch.eye(W.shape[1], device=dev)
        c = torch.linalg.solve(A, Wi.T @ x)
        P[i] = (Wt @ c).cpu().numpy()
    return P


def train_amortised(Ztr, Mtr_in, Mtr_score, kind, off_tr, seed=SEED):
    """kind in {gauss, t, t_det, nb}."""
    torch.manual_seed(seed)
    lik = "gaussian" if kind == "gauss" else "studentt"
    det = "selfmask" if kind == "t_det" else "none"
    if kind == "nb":
        model = NBVAE(G, n_latent=LATENT, hidden=HIDDEN).to(dev)
    else:
        model = ProtVAE(G, n_latent=LATENT, hidden=HIDDEN, likelihood=lik,
                        detection=det, n_mc=8).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    Zt = torch.tensor(Ztr, device=dev)
    Min = torch.tensor(Mtr_in.astype(np.float32), device=dev)
    Msc = torch.tensor(Mtr_score.astype(np.float32), device=dev)
    offt = torch.tensor(off_tr, device=dev)
    best, best_state, bad = np.inf, None, 0
    for ep in range(EPOCHS):
        model.train()
        beta = min(1.0, (ep + 1) / 300)
        if kind == "nb":
            cnt = torch.clamp(2 ** Zt, max=1e6) * Min
            o = model(cnt, Min, cnt.sum(1), beta=beta, score_mask=Msc)
        else:
            o = model(Zt, Min, beta=beta, lam_det=1.0,
                      sample_offset=offt, score_mask=Msc)
        opt.zero_grad(); o["loss"].backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step(); sched.step()
        if (ep + 1) % 25 == 0:
            v = float(o["loss"])
            if v < best - 1e-4:
                best, bad = v, 0
                best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
            else:
                bad += 25
                if bad >= PATIENCE:
                    break
    if best_state:
        model.load_state_dict(best_state)
    model.eval()
    return model


@torch.no_grad()
def amortised_predict(model, Zc, Mc, kind):
    Zt = torch.tensor(Zc, device=dev)
    Mt = torch.tensor(Mc.astype(np.float32), device=dev)
    if kind == "nb":
        cnt = torch.clamp(2 ** Zt, max=1e6) * Mt
        o = model(cnt, Mt, cnt.sum(1))
        P = torch.log2(o["loc"].clamp_min(1e-6)).cpu().numpy()
        # the NB decoder emits a composition times a library size, so its output
        # lives on its own per-protein scale.  Standardising the PREDICTIONS (not
        # the targets) uses no held-out information and removes a handicap that
        # would otherwise flatter every competitor.
        return (P - P.mean(0)) / np.maximum(P.std(0), 1e-6)
    return model.impute(Zt, Mt).cpu().numpy()


class FreeFactor(nn.Module):
    """Non-amortised: one free variational parameter pair per line, no encoder."""

    def __init__(self, n_lines, likelihood="studentt", detection="selfmask"):
        super().__init__()
        self.likelihood, self.detection = likelihood, detection
        self.q_mu = nn.Parameter(torch.randn(n_lines, LATENT) * 0.01)
        self.q_lv = nn.Parameter(torch.full((n_lines, LATENT), -4.0))
        self.dec = mlp([LATENT, HIDDEN, HIDDEN], dropout=0.0)
        self.out = nn.Linear(HIDDEN, G)
        self.log_sigma = nn.Parameter(torch.zeros(G))
        self.log_nu = nn.Parameter(torch.full((G,), float(np.log(10.0))))
        self.det_a = nn.Parameter(torch.zeros(G))
        self.det_b_raw = nn.Parameter(torch.full((G,), 0.5413))

    def sigma(self): return F.softplus(self.log_sigma) + 1e-3
    def nu(self): return F.softplus(self.log_nu) + 2.0 + 1e-3
    def det_b(self): return F.softplus(self.det_b_raw)
    def decode(self, z): return self.out(self.dec(z))

    def log_px(self, x, loc):
        s = self.sigma()
        if self.likelihood == "gaussian":
            return -0.5 * (((x - loc) / s) ** 2 + 2 * torch.log(s) + np.log(2 * np.pi))
        nu = self.nu()
        return (torch.lgamma((nu + 1) / 2) - torch.lgamma(nu / 2)
                - 0.5 * torch.log(np.pi * nu) - torch.log(s)
                - (nu + 1) / 2 * torch.log1p(((x - loc) / s) ** 2 / nu))

    def sample_px(self, loc):
        nu = self.nu()
        g = torch.distributions.Gamma(nu / 2, nu / 2).rsample(loc.shape[:-1])
        return loc + self.sigma() * torch.randn_like(loc) / torch.sqrt(g.clamp_min(1e-6))

    def elbo(self, idx, Zt, Min, Msc, off, beta):
        mu, lv = self.q_mu[idx], self.q_lv[idx].clamp(-8, 8)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
        loc = self.decode(z)
        x, m = Zt[idx], Msc[idx]
        ll = (self.log_px(x, loc) * m).sum(-1)
        det = torch.zeros_like(ll)
        if self.detection == "selfmask":
            a, b, o = self.det_a, self.det_b(), off[idx].unsqueeze(-1)
            det = det + (F.logsigmoid(a + b * x + o) * m).sum(-1)
            xs = self.sample_px(loc)
            det = det + (F.logsigmoid(-(a + b * xs + o)) * (1 - m)).sum(-1)
        kl = 0.5 * (mu ** 2 + lv.exp() - 1 - lv).sum(-1)
        return -(ll + det - beta * kl).mean()


def train_free(Ztr, Mtr_score, off_tr, seed=SEED):
    torch.manual_seed(seed)
    model = FreeFactor(Ztr.shape[0]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    Zt = torch.tensor(Ztr, device=dev)
    Msc = torch.tensor(Mtr_score.astype(np.float32), device=dev)
    offt = torch.tensor(off_tr, device=dev)
    idx = torch.arange(Ztr.shape[0], device=dev)
    for ep in range(EPOCHS):
        loss = model.elbo(idx, Zt, Msc, Msc, offt, min(1.0, (ep + 1) / 300))
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step(); sched.step()
    model.eval()
    return model


def free_predict(model, Zc, Mc, off_te, steps=None, lr=5e-2):
    """Test-time inference for a model with no encoder.

    The decoder, the per-protein scales and the detection curve are frozen; only
    the new lines' variational parameters are optimised, on their context
    entries.  This is the only way a non-amortised model can see a new sample,
    and the wall-clock cost is reported because it is the price of the design.
    """
    steps = FREE_STEPS if steps is None else steps
    m2 = FreeFactor(Zc.shape[0]).to(dev)
    src = model.state_dict()
    m2.load_state_dict({k: v for k, v in src.items()
                        if not k.startswith("q_")}, strict=False)
    for nmp, p in m2.named_parameters():
        p.requires_grad_(nmp.startswith("q_"))
    opt = torch.optim.Adam([m2.q_mu, m2.q_lv], lr=lr)
    Zt = torch.tensor(Zc, device=dev)
    Mt = torch.tensor(Mc.astype(np.float32), device=dev)
    offt = torch.tensor(off_te, device=dev)
    idx = torch.arange(Zc.shape[0], device=dev)
    t0 = time.time()
    for _ in range(steps):
        loss = m2.elbo(idx, Zt, Mt, Mt, offt, 1.0)
        opt.zero_grad(); loss.backward(); opt.step()
    torch.cuda.synchronize() if dev == "cuda" else None
    secs = time.time() - t0
    with torch.no_grad():
        pred = m2.decode(m2.q_mu).cpu().numpy()
    return pred, secs


# ------------------------------------------------------------------ one split
def run_split(tr_l, te_l, tag, models, rng, ccle=False):
    """Train on tr_l, evaluate L0 (entries of training lines) and L1/L2 (te_l)."""
    rows, prs = [], []

    def dump(name, lvl, P, Zv, mc, mn, sg, nuv):
        """S15_DUMP=1: keep predictions so s26 can study calibration."""
        if os.environ.get("S15_DUMP"):
            t = mc | mn; i, j = np.nonzero(t)
            np.savez_compressed(f"{OUT}/dump_{tag.replace(' ', '_')}__{name}__{lvl.replace(' ', '_')}.npz", i=i.astype(np.int32),
                                j=j.astype(np.int32), y=Zv[t], p=P[t], mnar=mn[t], sg=sg if sg is not None else 0, nu=nuv if nuv is not None else 0)

    def add(**kw):
        ev = kw.pop("_ev")
        rows.append(dict(**kw, **ev[0]))
        prs.append(ev[1])

    # per-protein standardization from TRAINING lines only
    mu_g, sd_g = masked_moments(X[tr_l], obs[tr_l])
    Z = np.where(obs, (X - mu_g) / sd_g, 0.0).astype(np.float32)

    # training lines: hold out entries for the L0 reference
    ctx_tr, mcar_tr, mnar_tr = split_context(obs[tr_l], Z[tr_l], rng, frac=0.10)
    off_tr = ((ctx_tr.mean(1) - ctx_tr.mean()) * 3.0).astype(np.float32)
    Ztr = Z[tr_l]

    # held-out lines: context / target
    ctx_te, mcar_te, mnar_te = split_context(obs[te_l], Z[te_l], rng, frac=0.10)
    off_te = ((ctx_te.mean(1) - ctx_tr.mean()) * 3.0).astype(np.float32)
    Zte = Z[te_l]
    Zte_c = Zte * ctx_te

    # Score L0 on as many lines as the held-out set contains.  A per-protein
    # correlation over 759 training lines and one over 189 held-out lines are not
    # the same estimator, and comparing them would confound the shift we want to
    # measure with the number of points each r is computed from.  Training still
    # uses every training line; only the L0 scoring set is thinned.
    keep = np.zeros(len(tr_l), bool)
    keep[rng.choice(len(tr_l), min(len(te_l), len(tr_l)), replace=False)] = True
    mcar_tr_s, mnar_tr_s = mcar_tr & keep[:, None], mnar_tr & keep[:, None]

    evals = [("L0_new_entry", Ztr, ctx_tr, mcar_tr_s, mnar_tr_s, off_tr),
             (tag, Zte, ctx_te, mcar_te, mnar_te, off_te)]

    # CCLE, evaluated once per split under two standardizations
    ccle_evals = []
    if ccle:
        cctx, cmcar, cmnar = split_context(Cobs, Cx, rng, frac=0.10)
        Zc_zero = np.where(Cobs, (Cx - mu_g) / sd_g, 0.0).astype(np.float32)
        # recentred: CCLE's own per-protein statistics, from CONTEXT entries only
        cmu, csd = masked_moments(Cx, cctx)
        Zc_re = np.where(Cobs, (Cx - cmu) / csd, 0.0).astype(np.float32)
        coff = ((cctx.mean(1) - ctx_tr.mean()) * 3.0).astype(np.float32)
        ccle_evals = [("L3_new_platform_zeroshot", Zc_zero, cctx, cmcar, cmnar, coff),
                      ("L3_new_platform_recentred", Zc_re, cctx, cmcar, cmnar, coff)]
        evals += ccle_evals

    for name in models:
        t0 = time.time()
        if name == "pca":
            W = fit_pca(Ztr, ctx_tr)
            fit_s = time.time() - t0
            for lvl, Zv, ctx, mc, mn, _ in evals:
                P = pca_predict(W, Zv * ctx, ctx)
                add(split=tag, model=name, level=lvl, fit_s=fit_s,
                    infer_s=np.nan, _ev=evaluate(P, Zv, mc, mn))
        elif name == "free_t":
            model = train_free(Ztr, ctx_tr, off_tr)
            fit_s = time.time() - t0
            with torch.no_grad():
                Ptr = model.decode(model.q_mu).cpu().numpy()
            sg = model.sigma().detach().cpu().numpy()
            nuv = model.nu().detach().cpu().numpy()
            add(split=tag, model=name, level="L0_new_entry", fit_s=fit_s,
                infer_s=0.0, _ev=evaluate(Ptr, Ztr, mcar_tr_s, mnar_tr_s, sg, nuv))
            for lvl, Zv, ctx, mc, mn, offv in evals[1:]:
                P, secs = free_predict(model, Zv * ctx, ctx, offv)
                dump(name, lvl, P, Zv, mc, mn, sg, nuv)
                add(split=tag, model=name, level=lvl, fit_s=fit_s,
                    infer_s=secs, _ev=evaluate(P, Zv, mc, mn, sg, nuv))
        else:
            model = train_amortised(Ztr, ctx_tr, ctx_tr, name, off_tr)
            fit_s = time.time() - t0
            sg = nuv = None
            if name not in ("nb",):
                sg = model.sigma().detach().cpu().numpy()
                nuv = (model.nu().detach().cpu().numpy()
                       if name != "gauss" else None)
            for lvl, Zv, ctx, mc, mn, _ in evals:
                t1 = time.time()
                P = amortised_predict(model, Zv * ctx, ctx, name)
                dump(name, lvl, P, Zv, mc, mn, sg, nuv)
                add(split=tag, model=name, level=lvl, fit_s=fit_s,
                    infer_s=time.time() - t1, _ev=evaluate(P, Zv, mc, mn, sg, nuv))
        print(f"  {name:8s} done ({time.time()-t0:.0f}s)", flush=True)

    # an oracle for the platform shift: PCA fitted on CCLE itself
    if ccle:
        for lvl, Zv, ctx, mc, mn, _ in ccle_evals:
            W = fit_pca(Zv, ctx)
            P = pca_predict(W, Zv * ctx, ctx)
            add(split=tag, model="pca_oracle_ccle", level=lvl, fit_s=np.nan,
                infer_s=np.nan, _ev=evaluate(P, Zv, mc, mn))
    # A level is only comparable to another if the two were scored on the same
    # proteins.  Which proteins clear the >=20-target-entry bar differs by level
    # (fewer held-out lines means fewer scorable proteins), and that alone moves
    # the median.  So also report the median over the proteins every level scored.
    A = np.vstack(prs)
    common = np.isfinite(A).all(0)
    for i, r in enumerate(rows):
        r["prot_r_common"] = float(np.median(A[i, common])) if common.any() else float("nan")
        r["n_common"] = int(common.sum())
    np.savez_compressed(f"{OUT}/prot_r_{tag.replace(' ', '_')}.npz",
                        r=A, common=common,
                        keys=np.array([f"{r['model']}|{r['level']}" for r in rows]))
    return rows


# ------------------------------------------------------------------ main
rng = np.random.default_rng(SEED)
all_rows = []

# ---- random line split: L0, L1, L3
perm = rng.permutation(n)
n_te = int(0.20 * n)
te_l, tr_l = perm[:n_te], perm[n_te:]
print(f"\n=== random line split: {len(tr_l)} train / {len(te_l)} test ===", flush=True)
all_rows += run_split(tr_l, te_l, "L1_new_line",
                      ["pca", "nb", "gauss", "t", "t_det", "free_t"], rng, ccle=True)

# ---- leave-one-lineage-out: L2
for t in ([] if os.environ.get("S15_SKIP_LOLO") else big[:N_LINEAGE]):
    te_l = np.flatnonzero(lineage == t)
    tr_l = np.flatnonzero(lineage != t)
    print(f"\n=== hold out lineage {t}: {len(te_l)} lines ===", flush=True)
    all_rows += run_split(tr_l, te_l, f"L2_{t}", ["pca", "t_det", "free_t"], rng)

D = pd.DataFrame(all_rows)
D.to_csv(f"{OUT}/ood_results.csv", index=False)

# ---- summary: the headline comparison
piv = (D[(D.split == "L1_new_line") & D.level.str.match("L0|L1|L3")]
       .pivot_table(index="model", columns="level", values="prot_r_common"))
print("\n=== median per-protein r, common protein set ===")
print(piv.round(3).to_string())

lolo = (D[D.level.str.match("L2")]
        .groupby("model")[["prot_r_common", "all_rmse", "line_r_median"]].median())
if len(lolo):
    print("\n=== leave-one-lineage-out (median over lineages) ===")
    print(lolo.round(3).to_string())

rep = {
    "latent": LATENT, "seed": SEED,
    "n_procan_lines": int(n), "n_proteins": int(G),
    "n_ccle_lines": int(Cx.shape[0]),
    "n_ccle_proteins_shared": int(Cobs.any(0).sum()),
    "lineages_held_out": big[:N_LINEAGE],
    "prot_r_common": piv.round(4).to_dict(),
    "lolo_median": lolo.round(4).to_dict(),
    "free_infer_seconds": D[D.model == "free_t"].groupby("level").infer_s.median().round(2).to_dict(),
}
json.dump(rep, open(f"{OUT}/s15_report.json", "w"), indent=2, default=float)
print(f"\nwrote {OUT}/ood_results.csv and {OUT}/s15_report.json", flush=True)
