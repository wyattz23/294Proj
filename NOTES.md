# CS294 Project — Proteomics VAE + RNA↔Protein latent mapping

Working dir: `/scratch/users/xiangz/294Proj`
Started: 2026-12-15 (overnight autonomous run)

## Goal (new direction, set by Xiang)
1. Analyze the ProCan proteomics data distribution properly — it is **not** counts, so scVI's
   NB/ZINB likelihood is the wrong model. Pick the right likelihood.
2. Build a VAE for proteomics with an architecture/loss matched to that distribution,
   including **MNAR missingness** (low-abundance proteins fail to be detected).
3. Encode RNA-seq with scVI (counts, NB).
4. Learn a mapping between the two embeddings; analyze what RNA *cannot* explain
   → a latent-space read on post-transcriptional variation.

## Why the likelihood matters (hypothesis to test in Stage 1)
- DIA-MS protein intensities are continuous, roughly log-normal, already log2-transformed in the
  ProCan release. Mean-variance coupling should be weak/absent after log, unlike counts.
- ~39% of values are missing, and missingness is **abundance-dependent** (MNAR), not random.
- Therefore: Gaussian or Student-t likelihood on log-intensity, **plus an explicit detection
  (selection) model** p(observed | abundance). Zero-filling would corrupt exactly the low end.

## Model plan
**ProtVAE** (ours)
- enc: concat(x⊙m, m) → MLP → q(z|x,m)
- dec: z → μ_g(z); per-protein scale σ_g (and ν_g if Student-t)
- detection head: logit p(obs)_g = α_g + β_g·μ_g(z), β_g ≥ 0
- loss = Σ_obs log p(x_g|z) + Σ_all log Bern(m_g|p_g) + KL

**Ablations / baselines**: PCA; Gaussian VAE ignoring mask; zero-impute VAE; NB VAE (deliberately
wrong, to show the point); no detection head; Student-t vs Gaussian.

**RNA**: scVI on merged read counts (lines as "cells").

**Mapping**: f: z_RNA → z_prot (linear + MLP), held-out-lineage evaluation.
Residual analysis = the post-transcriptional part. Then a joint model with shared +
modality-private latents, where the private protein latent is the quantity of interest.

## Stage log
- [x] S0 env + data download — started 2026-12-15 07:55

## Stage 1 result (2026-12-15, ProCan Protein_matrix_averaged_20250211)
948 cell lines x 8,453 proteins, 38.6% missing.

**The likelihood question — answered.**
| diagnostic | value | reading |
|---|---|---|
| log-log slope of var vs mean, linear scale | **2.009** | var ∝ mean² = log-normal. NB would give 1–2 and only reach 2 in the fully overdispersed limit. |
| CV on the linear scale | 0.61 (IQR 0.49–0.80) | ~constant CV, again log-normal |
| Spearman(mean, sd) on the log scale | **−0.17** | mean-variance already flat after log; nothing left for a count model to fix |
| per-protein excess kurtosis | median 0.92, 47% > 1 | heavier tails than Gaussian → **Student-t** |
| per-protein skew | median −0.48 | left-skewed, consistent with a soft detection limit |
| Shapiro rejects (p<0.05) | 86% of proteins | Gaussian is a decent but imperfect fit |

**Missingness is strongly MNAR.** Spearman(detection rate, mean abundance) = **0.715**;
logistic slope 2.24 per SD of abundance; median detection 0.68; no protein is fully observed;
39% of proteins are detected in under half the lines. Mean abundance is 4.82 for
high-detection proteins vs 2.46 for mid-detection ones.

**Not low-rank.** PC1 explains only 12.5%; 99 PCs for 50% of variance, 444 for 80%.
So most variance is protein-specific (noise + idiosyncratic biology), which caps how much
any latent-variable model can explain and argues for a modest latent dim plus a per-protein
noise term.

=> Design: **Student-t likelihood on log2 intensity + not-MIWAE self-masking detection head.**
NB/ZINB (what scVI uses) is the wrong family here.

## Data assembled
- proteomics: 948 lines x 8,453 proteins
- RNA (merged Sanger+Broad counts, 41,145 genes -> 32,620 expressed): **923 lines paired
  with proteomics** (534 Broad, 389 Sanger). data_source is a batch covariate for scVI.
  The earlier attempt used only the 389 Sanger lines; using both sources with a batch term
  gives 2.4x the data.

## Stage log
- [x] S0 env + data download
- [x] S1 distribution analysis -> out/s1/s1_report.json
- [x] S2 RNA prep -> out/rna/
- [~] S2b ProtVAE sweep (slurm 5452207)
- [~] S3 scVI (slurm 5452208)

## Stage 2 result: model comparison (2026-12-15)
Fair protocol: everything scored on standardized log2 intensity per protein. Entries held
out two ways - MCAR (uniform) and MNAR (dropped with probability rising as the value falls,
matching the Stage-1 detection curve). 5% each, disjoint, carved from every line.

### Amortized VAE (out/s2v2, out/s3v3)
| model | MCAR r | MCAR RMSE | MNAR bias | held-out loglik |
|---|---|---|---|---|
| PCA rank-32 (soft-impute) | **0.616** | 0.795 | +0.159 | - |
| NB VAE (the wrong likelihood) | 0.478 | 0.941 | +0.284 | - |
| Gaussian VAE | 0.555 | 0.840 | +0.194 | -1.228 |
| Student-t VAE | 0.560 | 0.839 | +0.231 | **-1.187** |
| Student-t + detection head | 0.499 | 0.942 | **-0.063** | -1.278 |

Masking augmentation (0.1-0.6) changed nothing, and latent 16-256 changed nothing, so the
gap to PCA is the **amortization gap**, not capacity or the training objective: the encoder
maps 2x8,453 inputs through a net fitted on ~700 lines.

### Free-latent factor model (out/s4v4) - one posterior per line, no encoder
| model | MCAR r | MCAR RMSE | per-protein r | MNAR bias | loglik | det AUC |
|---|---|---|---|---|---|---|
| PCA rank-32 | 0.616 | 0.795 | 0.624 | +0.159 | - | - |
| free Gaussian, 128 | 0.621 | 0.789 | 0.630 | +0.164 | -1.144 | - |
| free Student-t, 128 | **0.629** | **0.784** | 0.645 | +0.188 | **-1.097** | - |
| free t + detection, 64 | 0.584 | 0.848 | **0.650** | **-0.035** | -1.141 | 0.942 |
| free t + detection, lam 0.3 | 0.623 | 0.794 | 0.654 | +0.119 | -1.099 | 0.933 |
| free t + detection, lam 3.0 | 0.047 | 1.042 | 0.316 | -0.051 | -1.499 | 0.893 |

Reading:
1. **NB is clearly the wrong family** - worst on every metric, as Stage 1 predicted.
2. **Student-t beats Gaussian on held-out density** (-1.097 vs -1.144) with similar RMSE:
   the gain is in the tails, which is where it was predicted to be.
3. **The detection head does its job**: every model without it over-estimates MNAR-held-out
   values (+0.16 to +0.28); with it the bias is -0.04. It also gives the best per-protein
   correlation (0.650) and predicts missingness at AUC 0.94. It costs pooled RMSE, and
   lam_det=3 destroys the fit - the trade-off is real and has to be set deliberately.
4. Dropping amortization is what makes the VAE beat PCA at this sample size.

## Stage 4: RNA -> protein embedding map (out/s4, preliminary latent)
923 paired lines, 19 tissue folds. Leave-one-lineage-out:
- ridge: within-tissue R2 **0.009**; MLP: **0.096**
- same predictions scored against the global mean: 0.340 / 0.376
- random (non-lineage) split: 0.456
- tissue probe accuracy: RNA latent 0.747, protein latent 0.572, residual 0.481 (base 0.188)

So the RNA->protein latent map is **mostly tissue recognition**. Once the tissue is held out,
the RNA embedding explains almost none of the protein embedding's within-tissue variation.

## Final stage log (2026-12-15, overnight run complete)
- [x] S1 distribution analysis            out/s1
- [x] S2 RNA prep (923 paired lines)      out/rna
- [x] S2b amortized VAE sweeps            out/s2v2, out/s3v3
- [x] S3 scVI on RNA                      out/rna/scvi_*
- [x] S4 free-latent ProtVAE sweep        out/s4v4   <- final model
- [x] S4b RNA -> protein embedding map    out/s4b
- [x] S5 per-protein decomposition        out/s5b (CPU) + out/s5c (GPU), agree to 1.5e-7
- [x] S6 who sits in the gap              out/s6lf
- [x] S7 leak-free protein blocks         out/s7     <- 82% of the oracle was self-leakage
- [x] S8 CCLE prep (292 shared lines)     out/ccle
- [x] S9 reproducibility ceiling + cross-platform state  out/s9
- [x] S10 subgroups by reproducibility/complex           out/s10
- [x] S11 matched-power + shuffled null   out/s11   <- the decisive control
- [x] Figures 1-7                         out/fig
- [x] REPORT.md

Headline: the ProCan proteome is log-normal with MNAR dropout (so NB/scVI is the wrong
family); a free-latent Student-t VAE with a detection head beats PCA and is unbiased at low
abundance; RNA explains essentially nothing of protein variation within a held-out lineage;
a protein state does, but 82% of that was self-leakage and most of what remains does not
replicate on a second platform.

---

## Round 2 (15 Dec, morning): why mRNA and protein mismatch, and the paper

New analyses, all in `src/`, outputs in `out/s12`–`out/s14`:

- **s12_features.py** — per-protein mRNA–protein correlation `r_i` over 7,458 proteins,
  disattenuated by ProCan–CCLE reliability, plus 22 sequence/structure/complex features.
  Median r 0.265 → **0.479 after noise correction**; r vs reliability ρ=0.71; GBM predicts
  r_i at CV R² 0.50. Complexes decoupled (partial ρ with STRING degree −0.23).
- **s13_cnv.py** — copy-number dosage attenuation on the genome-wide PureCN matrix
  (`WES_pureCN_CNV_genes_latest.csv.gz`, 24.5M rows streamed). Median attenuation 0.48;
  **ProCan vs CCLE attenuation ρ=0.40, p≈1e-197** — the cross-platform validation the
  overnight run was missing. Chaperonin/proteasome/ribosome fully buffered in both.
  Attenuation vs the leak-free gap ρ=0.36.
- **s14_residual.py** — what the unexplained protein-state axis is. Residual PC1 = 13.2%
  (isotropic 1.6%), correlates with MS depth ρ=0.40 (a confound, reported as such);
  PC2 is lineage (η²=0.76); doubling time explains 0.14%. PC1 contrasts proteasome/eIF3
  against mitoribosome/OXPHOS.
- **figures2.py** — fig8 (determinants), fig9 (dosage), fig10 (residual).
- **mkbib.py** — bibliography resolved from Crossref with strict filtering (Crossref
  returns Faculty Opinions stubs and figure DOIs for plain title queries).
- **audit_paper.py** — 120 checks of paper numbers against the saved JSON. 0 failures.

Two bugs fixed this round: s13's first pass compared unstandardised slopes (RNA and
protein on different scales → nonsensical median attenuation −0.69); s14 crashed on SVD
because 35 lines in too-small lineages have no out-of-fold prediction.

Paper in `paper/` (ACL, 8 pages + 17 appendices): `cd paper && make`.

## Round 3 (15 Dec, afternoon) — out-of-distribution evaluation

Prompted by the question "did you test OOD?", the answer to which was no: the
model table scores held-out *entries* of lines the model was fitted on, which is
an imputation benchmark. `src/s15_ood.py` rebuilds the evaluation from scratch.

Four shift levels, one protocol: an unseen line is shown 80% of its observed
entries and must predict the other 20% (half MCAR, half the line's lowest
values). Score = median per-protein r across unseen lines.

* L0 new entries, seen line   * L1 new line (189 held out)
* L2 new lineage (LOLO)       * L3 new platform (CCLE TMT, 292 lines)

Three protocol traps found and fixed while building it, each of which changed
the conclusion:
 1. Pooled r across entries is inflated by per-protein offsets, which made the
    un-recentred CCLE condition look *better* than the recentred one. Fixed by
    scoring per-protein r across lines (offset invariant).
 2. Levels scored different protein sets (the >=20-target-entry bar), which alone
    moved the median. Fixed with a common protein set per split.
 3. L0 was scored on 759 lines and L1 on 189 — not the same estimator. Fixed by
    thinning the L0 scoring set to the held-out set's size.
Also: lineages under 100 lines cannot support per-protein r at all, so LOLO runs
on Lung (167) and Haematopoietic (161) only.

Headline (median per-protein r, 4,288 common proteins):
             entry  line  platform(centred)  platform(raw)
  PCA-32     .619   .623       .638             .408
  free t     .618   .627       .578             .231
  t+det      .626   .586       .513             .180
  CCLE-fit   —      —          .693            -.018

So: new lines are free; a new platform costs ~10% and recovers 83% of an
in-domain fit, but only after per-protein re-centring; a held-out lineage is the
hard shift (haematopoietic .576 -> .381). PCA matches or beats every VAE out of
domain — the VAE's value is the likelihood (Gaussian log density falls to -47.9
on the raw scale where the t reaches -7.7) and the detection head's MNAR bias
(0.45 vs 1.76), not point prediction. Nothing is calibrated: nominal 90%
intervals cover 46-61%.

Paper: new §4.1 + Table 4 in main; Appendix R + Figure 11 + Table 6. To fit the
8-page limit, fig10_residual moved to the appendix and several paragraphs were
tightened. audit_paper.py now runs 174 checks, 0 failures.

## Round 4 (15 Dec, evening) — appendix expanded to 18 pages

Asked for 15-20 appendix pages of real results, not padding. Three new analyses
plus ten generated tables.

**s16_transfer.py — what transfers, protein by protein.** Reuses the per-protein
r vectors s15 saved. Transfer median .578, IQR .40-.71; only 3.5% of proteins
transfer below zero and 38.8% do *better* across platforms than within ProCan.
Strongest partial correlate is ProCan-CCLE reliability (.20), same as for
mRNA-protein agreement. Families: ribosome .717 best, proteasome .438 worst.
The retention measure (CCLE r minus own ProCan r) is the interesting one:
proteasome and chaperonin lose .44, the largest in the panel — the same families
whose within-platform advantage s11/§7 found inflated by shared run structure.
Independent corroboration of the audit.

**s18_dist_lineage.py — is §3 a pooling artefact?** Repeats every distribution
diagnostic within each lineage.
 - variance exponent: within-lineage median 1.978, ALL 18 lineages in [1.8,2.2].
   NOT an artefact.
 - detection/abundance rho: within .709 vs pooled .710. NOT an artefact.
 - kurtosis: PARTLY an artefact, and this needed care. Raw within-lineage median
   is -0.03 vs pooled 1.02, which looks like the tails vanish — but Fisher's g2
   is biased to -6/(n+1) under normality (-0.35 at n=16) and the within-lineage
   kurtosis tracks lineage size at rho=0.92. Bias-corrected, the two lineages
   with >=100 lines show excess 0.616 and 0.643, so ~62% of the pooled excess
   survives. Reported honestly: the t is still right for the pooled matrix, but
   part of what it buys is robustness to heterogeneity, not to outliers.

**s17 (s15 re-run on a grid) — capacity and seeds.** 3 seeds x 5 latent widths,
45 fits, ~35 GPU-min. Seed SD never exceeds .010, so nothing in §4.1 is seed
noise. free_t and PCA improve monotonically to d=128 and have not saturated;
t_det peaks at d=32 then declines, worst across platforms — extra capacity spent
on a platform-specific detection curve. PCA leads free_t cross-platform at every
width. One unexplained non-monotonicity: PCA's in-domain score drops at d=128
while its OOD scores keep rising; reproduces across all 3 seeds, flagged not
explained.

**mktables.py** generates all 10 long tables into paper/tab/*.tex from the saved
outputs, so no appendix number is hand-typed. Tables past ~7 columns must be
table* (full width) or they overflow by up to 159pt.

Gotcha fixed: the Makefile did not depend on tab/*.tex, so table edits silently
produced no rebuild.

Paper now 27 pages: main ends p8, refs p9, appendix p10-27 (18 pages, 21
sections). audit_paper.py: 221 checks, 0 failures.

## Round 5 (15 Dec 21:20 – 16 Dec ~01:00): bridging the proposal

**Bugs found and fixed (all three changed numbers; one changed a conclusion).**
1. *Double-logged RNA.* Cell Model Passports `tpm` is already log2(TPM+1). Fixed;
   median mRNA–protein r 0.265 → 0.322, disattenuated 0.479 → 0.579.
2. *Failed RNA library.* SIDM00053 (MZ1-PC): 169k reads, 58 transcripts > 1 TPM.
   Dropped → 922 paired lines (534 Broad, 388 Sanger). scVI not retrained (noted).
3. *Under-trained leak-free fold models.* `train_v4.py` early-stopped on a mask
   that was not restricted to in-fold proteins, so all ten fold models stopped at
   epoch 20. Fixed (stopping mask + detection term restricted to in-fold).
   Refitted on CPU (540–940 epochs; held-out MCAR r 0.580–0.588 vs the full
   model's 0.584). **Consequence: self-prediction is 7% of the protein state's
   advantage (0.214 → 0.199), not 87% (0.214 → 0.028) as previously reported.**
   The matched-power control moved from −0.014 to +0.136 within ProCan
   (complex subunits +0.308 → +0.660); cross-platform and null arms barely moved,
   so the cross-platform collapse is unchanged in direction and larger in size.

**New analyses.**
- s21 reliability: RNA cross-lab r 0.710 (0.69 within tissue); MS split-half
  0.628 → 0.772 line-mean; matched 0.794 vs 0.413 cross-platform; disattenuation
  ladder 0.362 / 0.431 / 0.536 / 0.593 / 0.731 (10.4% > 1); same-lab RNA
  advantage +0.016.
- s22 independence ladder: partner message +0.127 (same runs), +0.119 (other
  runs), +0.013 (other lab), all above degree-preserving nulls; partner mRNA at
  the null. s22b: partners are 27% of a direct re-measurement at all three rungs.
  Two-hop (s29stack): round 2 adds 4% of round 1.
- s27 variance budget: 23.8% MS noise, 16.2% mRNA, 20.2% lab-invariant non-mRNA,
  39.8% lab-specific; mRNA = 44.5% of lab-invariant signal; 63.5% of proteins
  carry more stable non-mRNA than mRNA signal.
- s23 measurement-model slopes: simulation (36 conditions) shows both corrections
  are needed (bias −0.193 → −0.0014). Real data, 6,953 proteins: naive 0.316,
  +detection 0.489, +mRNA error 0.589 (mid-point) to 0.745. CORUM 0.442 vs 0.625;
  partial ρ with degree −0.26; LOEUF +0.044.
- s24 tissue transfer + pre-specified replication: small-cell-lung → neuroblastoma
  claim replicates (0.052 vs 0.0002, p = 0.005); transfer tracks expression
  distance (ρ −0.34/−0.52), not germ layer.
- s25 anchors: mRNA 0.022 → +100 anchors 0.206 → whole proteome 0.262;
  other-lab anchors do not help (−0.044).
- s26 calibration: nominal 90% covers 50–61%; split conformal with lines as the
  unit restores 83–90%, and five target lines reach 89–90% everywhere.
- s28 selected transcripts: 0.254 in sample → 0.115 nested → 0.001 under LOLO
  (own transcript 0.066). Selected transcripts are tissue markers (η² 0.44).
- s29 proposal sanity checks: 5′TOP/mTOR confirmed (ρ −0.31, p = 2e-20); secreted
  /mesenchymal not testable in a relative-quantification resource; MS batch not
  confounded with tissue (PC1 η² tissue 0.426 vs batch 0.006).
- s31 zero-shot: annotation-only models predict buffering for held-out proteins
  (folds grouped by complex) at ρ 0.35–0.48, R² 0.13–0.33, against 0.79–0.81 /
  0.30–0.71 when the protein is measured. Family labels add nothing. Leaving out
  a whole family recovers 60–88% of its shift (ribosome gap: predicts 0.54,
  population 0.076, truth 0.80).

**Paper.** Main rewritten and kept to 8 pages with one figure (fig16); appendix
now 25 sections / ~30 pages including a corrections section and a
proposal-coverage table. `src/audit_paper.py` is at 396 checks, 0 failures, and
now also checks the RNA scale and library QC — the two things it could not catch
before. Pushed to Overleaf as 44b96a1.

**Round 5 addenda (16 Dec 01:00–03:00).**
- s31 zero-shot: see above. Table `tab/zeroshot.tex`, App. "Scoring a protein we
  have never measured".
- s32 regulator channel: own-transcript baseline −0.048 within tissue; adding 20
  PCs of E3-ligase mRNA gives +0.042 against a matched-random-set null of +0.046
  (8/10 nulls ≥); RBPs +0.037 vs +0.039 (6/10); chaperones +0.019 vs +0.020
  (7/10); proteasome transcripts −0.006 vs +0.018 (10/10). **No regulator family
  beats an expression-matched random gene set.** This closes the proposal's
  UbiBrowser/RBP item with a controlled negative and contrasts with the partner
  *protein* message, which is an order of magnitude above its rewired null.
- audit_paper.py: 413 checks, 0 failures. Paper: 40 pages (8 main + refs + 30
  appendix, 26 appendix sections). Overleaf at fa16d5f.
- s22par (shared-peptide sensitivity): dropping same-stem CORUM pairs (19,529 →
  16,550 edges) gives ProCan ladder same +0.082, other +0.077 (null maxima 0.021,
  0.016, 0/10), xlab +0.0097 against null max 0.0103 (1/10) — the within-platform
  result is robust, the cross-laboratory rung is marginal and partly
  paralogue-driven. CCLE: same +0.106, xlab +0.0054 (0/10). Added to App. ladder
  and to Limitations. audit 424 checks, 0 failures. Overleaf fc3f1a3.
- s33 (complex-blocked leak-free state): refit the five fold models with CORUM
  connected components as the protein blocks (same fold sizes, 1,690–1,691; giant
  component 1,229 proteins; fold models reconstruct at r 0.561–0.593). A protein
  scored by a model blind to its whole complex keeps 96% of the advantage
  (+0.199 → +0.191); CORUM members 92% (+0.328 → +0.301); ribosome 98%
  (0.854 → 0.835), proteasome 93%, spliceosome 86%, mitoribosome 85%.
  **Partners are sufficient but not necessary** — the information is diffuse,
  consistent with greedy anchor panels barely beating random ones. Added to
  App. leak and one sentence in §map. audit 437 checks. Overleaf f00530e.
- s34 (run-quality control): technical covariates alone (depth, mean/SD intensity,
  growth) score −0.039 within lineage (40% positive); own transcript + technical
  +0.067 (61%); technical + 8 RNA PCs +0.022; against the leak-free state's
  +0.199. Depth matters but is not the explanation. App. leak. audit 444 checks.
- s35 (dimensionality): re-scoring the leak-free folds with the latent truncated
  to k PCs gives −0.031 (k=1), −0.010 (2), +0.026 (4), +0.097 (8), +0.128 (16),
  +0.160 (32), +0.167 (64); CORUM members up to +0.299. Not a single global axis;
  still rising at 32. (Ridge on unit-variance PCs ≠ ridge on the raw latent, so
  the k=64 point is the internal reference, not the +0.199 of App. leak.)
  App. leak. audit 459 checks, 0 failures.
- Main text expanded to 10 pages (round 5b): Related Work, the reliability table,
  the partner-ladder table and the gap ranking moved to the appendix; promoted to
  main are the distribution diagnostics, the embedding map, the dosage experiment,
  the cross-platform control, the variance budget, and a new TikZ schematic of the
  independence ladder (fig:rungs). Main now carries 6 figures + 4 tables.
  src/figures_paper.py redraws the four main plots at 6.3 in / 7 pt so LaTeX does
  not scale 9 pt type down to 4-5 pt; src/figures_main.py is the generic rescaling
  wrapper around figures.py. Appendix sections renumbered A1-A27 (\thesection
  patched; \Alph overflows past 26).
- S36 two-dimensional views of the protein state (round 5c, out/s36). The paper had
  no neighbour-embedding figure at all; added one, with the caveat that it proves
  nothing on its own. src/s36_embed.py computes UMAP (n_neighbors 15, min_dist 0.1,
  seed 0) and PCA of the 64-d state, the same UMAP of the LOLO residual, a per-line
  within-lineage R2, and -- the part that is actually evidence -- k-NN lineage
  purity in the FULL 64-d space, against 20 label shuffles.
  Purity k=5/10/15: protein state .571/.537/.514, residual .508/.474/.445, shuffled
  .096/.094/.096. So the RNA->protein map removes almost none of the lineage
  structure: the nearest-neighbour form of the logistic probe already in sec:map
  (.661 residual vs .685 state, base rate .188), and it agrees.
  Per-line R2 is defined with ONE denominator per lineage (mean squared deviation
  from the lineage centroid) so lines near the centroid cannot blow up; by
  construction it averages to the per-fold R2 of fig:mapping(a), asserted in the
  script (agreement 2.5e-7, float32). Median -0.112, 59.3% negative over 887 lines.
  Figures: figM5_embed.png (main, Figure 3) and figA_embed_{robust,lineages}.png
  (App. embed). Only three lineages carry colour in the main figure -- a categorical
  palette that passes a colour-vision check does not stretch to 19 -- so the
  appendix gives one small-multiple panel per lineage instead.
  NOTE for anyone reading s36_embed.py: s4b's latent is the 64-d free-latent
  Student-t model (out/s4v4/free_tdet_lat64_latent.npy), not the 32-d grid model
  of out/s2v2. audit 479 checks, 0 failures.
