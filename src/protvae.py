"""ProtVAE: a VAE for DIA-MS proteomics.

Design follows the Stage-1 distribution analysis of ProCan:
  * intensities are continuous and log-normal (var proportional to mean^2 on the linear
    scale, flat mean-variance on the log scale) -> NOT negative binomial. We model the
    released log2 intensity directly with a Gaussian or Student-t likelihood.
  * per-protein excess kurtosis is positive for ~47% of proteins -> Student-t is the
    default, with a learned per-protein degrees of freedom.
  * 39% of entries are missing and missingness is strongly abundance dependent
    (Spearman 0.72 between detection rate and mean abundance) -> missing not at random.
    We use a not-MIWAE style self-masking model: the decoder defines p(x|z), a logistic
    detection model defines p(observed|x), and the missing entries are marginalised with
    Monte-Carlo samples from p(x|z) instead of being imputed.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def mlp(sizes, dropout=0.1, norm=True):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            if norm:
                layers.append(nn.LayerNorm(sizes[i + 1]))
            layers.append(nn.GELU())
            if dropout:
                layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class ProtVAE(nn.Module):
    """VAE over standardized log2 protein intensities with an explicit detection model.

    likelihood: 'studentt' | 'gaussian' | 'nb'
      'nb' exists only as the deliberately-wrong control: it treats 2**x as a count.
    decoder: 'mlp' | 'linear'   ('linear' = interpretable, LDVAE-style)
    detection: 'selfmask' | 'none'
    use_mask_input: feed the observation mask to the encoder.
    """

    def __init__(self, n_genes, n_latent=32, hidden=512, n_layers=2, dropout=0.1,
                 likelihood="studentt", decoder="mlp", detection="selfmask",
                 use_mask_input=True, n_mc=1):
        super().__init__()
        self.G, self.d = n_genes, n_latent
        self.likelihood, self.detection = likelihood, detection
        self.use_mask_input, self.n_mc = use_mask_input, n_mc

        in_dim = n_genes * (2 if use_mask_input else 1)
        enc_sizes = [in_dim] + [hidden] * n_layers
        self.enc = mlp(enc_sizes + [hidden], dropout=dropout)
        self.to_mu = nn.Linear(hidden, n_latent)
        self.to_lv = nn.Linear(hidden, n_latent)

        if decoder == "linear":
            self.dec = nn.Identity()
            self.out = nn.Linear(n_latent, n_genes)
        else:
            self.dec = mlp([n_latent] + [hidden] * n_layers + [hidden], dropout=dropout)
            self.out = nn.Linear(hidden, n_genes)

        # per-protein dispersion / tail weight
        self.log_sigma = nn.Parameter(torch.zeros(n_genes))
        self.log_nu = nn.Parameter(torch.full((n_genes,), math.log(10.0)))
        # per-protein detection curve: logit P(observed) = a_g + softplus(b_g) * x
        self.det_a = nn.Parameter(torch.zeros(n_genes))
        self.det_b_raw = nn.Parameter(torch.full((n_genes,), 0.5413))  # softplus -> ~1.0
        # per-sample detection offset (MS run depth)
        self.use_sample_offset = True

    # ------------------------------------------------------------------ pieces
    def encode(self, x, m):
        h = torch.cat([x * m, m], -1) if self.use_mask_input else x * m
        h = self.enc(h)
        mu, lv = self.to_mu(h), self.to_lv(h).clamp(-8, 8)
        return mu, lv

    def decode(self, z):
        return self.out(self.dec(z))

    def sigma(self):
        return F.softplus(self.log_sigma) + 1e-3

    def nu(self):
        return F.softplus(self.log_nu) + 2.0 + 1e-3   # df > 2 keeps the variance finite

    def det_b(self):
        return F.softplus(self.det_b_raw)             # >= 0: higher abundance, better detected

    def log_px(self, x, loc):
        s = self.sigma()
        if self.likelihood == "gaussian":
            return -0.5 * (((x - loc) / s) ** 2 + 2 * torch.log(s) + math.log(2 * math.pi))
        if self.likelihood == "studentt":
            nu = self.nu()
            z2 = ((x - loc) / s) ** 2
            return (torch.lgamma((nu + 1) / 2) - torch.lgamma(nu / 2)
                    - 0.5 * torch.log(math.pi * nu) - torch.log(s)
                    - (nu + 1) / 2 * torch.log1p(z2 / nu))
        raise ValueError(self.likelihood)

    def sample_px(self, loc):
        s = self.sigma()
        if self.likelihood == "gaussian":
            return loc + s * torch.randn_like(loc)
        nu = self.nu()
        # Student-t as a Gaussian scale mixture: t = z / sqrt(g), g ~ Gamma(nu/2, nu/2)
        g = torch.distributions.Gamma(nu / 2, nu / 2).rsample(loc.shape[:-1])
        return loc + s * torch.randn_like(loc) / torch.sqrt(g.clamp_min(1e-6))

    # ------------------------------------------------------------------ loss
    def forward(self, x, m, beta=1.0, lam_det=1.0, sample_offset=None, score_mask=None):
        """x: standardized log2 intensity (0 where missing). m: mask the ENCODER sees.
        score_mask: entries the likelihood scores (defaults to m). They differ when
        masking augmentation hides visible entries from the encoder only."""
        s_m = m if score_mask is None else score_mask
        mu_z, lv_z = self.encode(x, m)
        z = mu_z + torch.randn_like(mu_z) * torch.exp(0.5 * lv_z)
        loc = self.decode(z)

        ll_obs = (self.log_px(x, loc) * s_m).sum(-1)

        det_term = torch.zeros_like(ll_obs)
        if self.detection == "selfmask":
            a, b = self.det_a, self.det_b()
            off = 0.0 if sample_offset is None else sample_offset.unsqueeze(-1)
            # observed: use the real value
            logit_obs = a + b * x + off
            det_term = det_term + (F.logsigmoid(logit_obs) * s_m).sum(-1)
            # missing: marginalise over p(x|z) with Monte-Carlo samples
            acc = 0.0
            for _ in range(self.n_mc):
                xs = self.sample_px(loc)
                acc = acc + F.logsigmoid(-(a + b * xs + off))
            det_term = det_term + ((acc / self.n_mc) * (1 - s_m)).sum(-1)

        kl = 0.5 * (mu_z ** 2 + lv_z.exp() - 1 - lv_z).sum(-1)
        elbo = ll_obs + lam_det * det_term - beta * kl
        return {
            "loss": -elbo.mean(), "ll_obs": ll_obs.mean(), "det": det_term.mean(),
            "kl": kl.mean(), "z": mu_z, "loc": loc,
        }

    @torch.no_grad()
    def impute(self, x, m):
        mu_z, _ = self.encode(x, m)
        return self.decode(mu_z)


class NBVAE(nn.Module):
    """Deliberately-wrong control: scVI's negative-binomial likelihood applied to
    2**(log2 intensity) treated as a count. Shows what the wrong likelihood costs."""

    def __init__(self, n_genes, n_latent=32, hidden=512, n_layers=2, dropout=0.1):
        super().__init__()
        self.G = n_genes
        self.enc = mlp([n_genes * 2] + [hidden] * n_layers + [hidden], dropout=dropout)
        self.to_mu, self.to_lv = nn.Linear(hidden, n_latent), nn.Linear(hidden, n_latent)
        self.dec = mlp([n_latent] + [hidden] * n_layers + [hidden], dropout=dropout)
        self.out = nn.Linear(hidden, n_genes)
        self.log_theta = nn.Parameter(torch.zeros(n_genes))

    def forward(self, counts, m, libsize, beta=1.0, score_mask=None, **kw):
        s_m = m if score_mask is None else score_mask
        h = self.enc(torch.cat([torch.log1p(counts) * m, m], -1))
        mu_z, lv_z = self.to_mu(h), self.to_lv(h).clamp(-8, 8)
        z = mu_z + torch.randn_like(mu_z) * torch.exp(0.5 * lv_z)
        rho = F.softmax(self.out(self.dec(z)), -1)
        mu = rho * libsize.unsqueeze(-1)
        theta = F.softplus(self.log_theta) + 1e-4
        ll = (torch.lgamma(counts + theta) - torch.lgamma(theta) - torch.lgamma(counts + 1)
              + theta * (torch.log(theta + 1e-8) - torch.log(theta + mu + 1e-8))
              + counts * (torch.log(mu + 1e-8) - torch.log(theta + mu + 1e-8)))
        ll = (ll * s_m).sum(-1)
        kl = 0.5 * (mu_z ** 2 + lv_z.exp() - 1 - lv_z).sum(-1)
        return {"loss": -(ll - beta * kl).mean(), "ll_obs": ll.mean(), "kl": kl.mean(),
                "det": torch.zeros((), device=counts.device), "z": mu_z, "loc": mu}
