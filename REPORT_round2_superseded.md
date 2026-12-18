# A VAE for proteomics, and what its embedding says that RNA does not

**CS294 project — overnight run, 2026-12-15**
Working directory: `/scratch/users/xiangz/294Proj`. Figures in `out/fig/`.

---

## Summary

1. **ProCan DIA-MS intensities are log-normal, not counts.** Variance grows as mean² on the
   linear scale (fitted log-log slope **2.01**, constant CV ≈ 0.61), and after the log the
   mean–spread relation is flat (Spearman −0.17). scVI's negative binomial is the wrong
   family here, and a NB VAE is measurably worse on every held-out metric.
2. **Missingness is strongly MNAR**: detection rate vs. abundance Spearman **0.72**, logistic
   slope 2.24 per SD. 38.6% of entries are missing and no protein is fully observed.
3. **ProtVAE** uses a Student-t likelihood on log2 intensity plus a not-MIWAE self-masking
   detection head. Student-t beats Gaussian on held-out density; the detection head removes
   the low-abundance bias every other model shows (+0.16…+0.28 → **−0.035**) and predicts
   missingness at AUC 0.94.
4. **Amortization, not capacity, was the bottleneck.** At n=948 the encoder VAE lost to a
   rank-32 PCA. Dropping amortization (one posterior per line) beat PCA: 0.629 vs 0.616.
5. **The RNA→protein embedding map is mostly lineage recognition.** Leave-one-lineage-out,
   the scVI embedding explains **R² = −0.05 to −0.08** of the protein embedding *within* the
   held-out lineage, against 0.17–0.20 when scored against the global mean and 0.30 on a
   random split. **93.6%** of protein-embedding variance is unreachable from RNA.
6. **Per protein, inside a held-out lineage, no RNA predictor beats that lineage's mean**
   (median R²: own transcript −0.025, own transcript + RNA state −0.011, RNA state −0.052).
7. **A protein state helps — but far less than it first appears.** Fitted on all proteins it
   scores +0.214, but that embedding is fitted *using the target protein*. Refitting with
   the target protein held out drops it to **+0.028** (56% of protein–lineage pairs positive).
   **82% of the apparent advantage was self-leakage.**
8. **What survives is concentrated in large obligate complexes.** The top-gap proteins are
   proteasome (PSMA/B/C/D), chaperonin CCT, prefoldin, eIF3 and ribosome subunits. The gap
   tracks STRING physical degree at Spearman 0.33, **0.30 after adjusting for abundance and
   detection**.
9. **But that complex signal is mostly within-run, not biology.** ProCan and CCLE measured
   292 of the same lines; per protein they agree at median r = 0.38, so only ~14% of a
   protein's across-line variance is reproducible at all. On those same 292 lines and folds,
   a protein state fitted on ProCan scores +0.31 for complex subunits, while one fitted on
   **CCLE scores −0.08**, barely above a shuffled null of −0.14. Cross-platform does beat
   the null overall (−0.093 vs −0.125; 28% vs 12% of pairs positive), so some real
   cross-protein information exists — but the large within-platform effect is dominated by
   variation shared inside one mass-spec run.

### Figures
| | |
|---|---|
| `out/fig/fig1_distribution.png` | the data is log-normal with abundance-dependent dropout |
| `out/fig/fig2_models.png` | model comparison: imputation, density, MNAR bias |
| `out/fig/fig3_mnar_bias.png` | only the detection model is unbiased where values go missing |
| `out/fig/fig4_decomposition.png` | per-protein decomposition, with and without leakage |
| `out/fig/fig5_mapping.png` | RNA → protein embedding is mostly lineage recognition |
| `out/fig/fig6_gap.png` | who sits in the gap: large obligate complexes |
| `out/fig/fig7_crossplatform.png` | the cross-platform control and the reproducibility ceiling |

---

## 1. Data

| | |
|---|---|
| Proteomics | ProCan `Protein_matrix_averaged_20250211`: **948 lines × 8,453 proteins**, 38.6% missing |
| RNA | Cell Model Passports merged RSEM (Sanger + Broad), 41,145 → 32,620 expressed genes |
| Paired | **923 lines** (534 Broad, 389 Sanger), 19 lineages with ≥12 lines |
| Graph | STRING v12 physical links, score ≥ 700 |

Using the *merged* RNA release with `data_source` as a batch covariate gives 923 paired
lines. Restricting to Sanger RNA, as the earlier attempt did, would give 389 — this is 2.4×
the data and adds Breast, Pancreas, Stomach, Bladder, Thyroid, Liver and Soft Tissue as
scorable lineages.

## 2. What distribution is this? (`out/s1`, Figure 1)

| diagnostic | value | reading |
|---|---|---|
| log-log slope of var vs mean, linear scale | **2.009** | var ∝ mean² — log-normal |
| CV on the linear scale | 0.61 (IQR 0.49–0.80) | ~constant CV, again log-normal |
| Spearman(mean, SD) on the log scale | −0.17 | already variance-stabilized |
| per-protein excess kurtosis | median 0.92, 47% > 1 | heavier tails than Gaussian |
| per-protein skew | median −0.48 | left-skewed, consistent with a soft detection limit |
| Shapiro rejects at p<0.05 | 86% | Gaussian is close but not right |
| detection rate vs mean abundance | Spearman **0.715** | missing not at random |
| PCs for 50% / 80% of variance | 99 / 444 | **not** low-rank; PC1 is 12.5% |

A negative binomial assumes variance = μ + μ²/φ on a count scale. Here the data is already
logged, the log-scale mean–variance relation is flat, and on the linear scale the exponent
is 2.01 with constant CV — the log-normal signature. The shallow spectrum also matters: most
variance is protein-specific, which caps what any latent model can explain and argues for a
modest latent plus a per-protein noise term.

**→ Design: Student-t likelihood on log2 intensity + explicit detection model.**

## 3. ProtVAE (`src/protvae.py`, `src/train_v4.py`)

For line *i*, protein *g*, with x the standardized log2 intensity and m the observation mask:

```
q(z | x, m)              encoder sees [x⊙m, m]   (or a free posterior per line)
x_g | z  ~  StudentT(μ_g(z), σ_g, ν_g)           per-protein scale and tail weight
m_g | x_g ~ Bernoulli(σ(α_g + softplus(β_g)·x_g + offset_i))
loss = −Σ_obs log p(x|z) − λ·Σ_all log p(m|x) + β·KL
```

Missing entries are **marginalized** with Monte-Carlo draws from p(x|z) (not-MIWAE
self-masking), never imputed. β_g ≥ 0 enforces "more abundant ⇒ better detected". The
per-sample offset absorbs MS run depth.

### Evaluation protocol
Everything is scored on standardized log2 intensity per protein, so the NB control cannot
earn credit for across-protein mean differences. Two disjoint hold-outs, 5% each, carved
from every line:
* **MCAR** — entries removed uniformly.
* **MNAR** — entries removed with probability rising as the value falls, matching the
  Stage-1 detection curve. This is where a detection model should earn its place.

### Results (Figures 2, 3)

| model | MCAR r | MCAR RMSE | per-protein r | MNAR bias | held-out log density | det AUC |
|---|---|---|---|---|---|---|
| PCA rank-32 (soft-impute) | 0.616 | 0.795 | 0.624 | +0.159 | — | — |
| NB VAE *(wrong family)* | 0.478 | 0.941 | 0.499 | +0.284 | — | — |
| Gaussian VAE (amortized) | 0.555 | 0.840 | 0.555 | +0.194 | −1.228 | — |
| Student-t VAE (amortized) | 0.560 | 0.839 | 0.564 | +0.231 | −1.187 | — |
| free-latent Gaussian, d=128 | 0.621 | 0.789 | 0.630 | +0.164 | −1.144 | — |
| **free-latent Student-t, d=128** | **0.629** | **0.784** | 0.645 | +0.188 | **−1.097** | — |
| **free-latent t + detection, d=64** | 0.584 | 0.848 | **0.650** | **−0.035** | −1.141 | **0.942** |
| free-latent t + detection, λ=3 | 0.047 | 1.042 | 0.316 | −0.051 | −1.499 | 0.893 |

1. **NB is the worst model on every metric** — the Stage-1 claim, confirmed empirically.
2. **Student-t beats Gaussian on held-out density** (−1.097 vs −1.144) at similar RMSE: the
   gain is in the tails, exactly where it was predicted.
3. **The detection head works as designed.** Every model without it over-predicts
   MNAR-held-out values by +0.16 to +0.28; with it the bias is −0.035. It also gives the
   best per-protein correlation. It *costs* pooled RMSE — and λ=3 destroys the fit, so the
   trade-off has to be set deliberately, not assumed.
4. **Amortization was the real bottleneck.** Masking augmentation (0.1–0.6) and latent size
   (16–256) changed nothing; dropping the encoder moved r from 0.56 to 0.63 and past PCA.
   At n=948 the encoder must map 16,906 inputs through a net fitted on ~700 lines.

## 4. scVI on RNA, and mapping the two embeddings (`out/s4b`, Figure 5)

scVI (NB, 4,000 HVGs, `data_source` as batch, 32-d) on the 923 paired lines. Then
f: z_RNA → z_prot, fitted leave-one-lineage-out over 19 lineages and scored **within** the
held-out lineage, so lineage identity earns nothing.

| scoring | ridge | MLP |
|---|---|---|
| within held-out lineage | **−0.081** | **−0.048** |
| same predictions, vs. the global mean | 0.168 | 0.196 |
| random split (lineages mixed) | 0.303 | — |

Lineage probe accuracy (base rate 0.188): RNA embedding 0.747, protein embedding 0.682,
residual 0.661. **93.6%** of protein-embedding variance is unexplained by RNA, and the
residual is structured, not noise (PC1 13.2% vs 2.5% for an isotropic null; participation
ratio 22.9).

So the RNA→protein mapping that looks respectable on a random split is almost entirely
recognizing which lineage a line belongs to.

## 5. Per-protein decomposition (`out/s5c`, `out/s7`, Figure 4)

Every arm is the same estimator — ridge, α by GCV — on a different feature set, scored per
protein within each held-out lineage against that lineage's own mean. 109,861 protein ×
lineage pairs scored on every arm (110,534 scored on at least one).

| arm | median R² | fraction > 0 |
|---|---|---|
| own transcript | −0.025 | 41% |
| own transcript + RNA state | −0.011 | 47% |
| RNA state (scVI) | −0.052 | 34% |
| protein state predicted from RNA | −0.048 | 36% |
| **protein state, target protein held out** | **+0.028** | **56%** |
| protein state, self-informed *(invalid)* | +0.214 | 75% |

**The leakage correction is the single most important result here.** A protein embedding
fitted on all proteins contains the target protein's own measurements. Splitting proteins
into 5 blocks and refitting the ProtVAE per block, so each protein is scored with an
embedding that never saw it, drops the median from +0.214 to **+0.028** — 82% of the
apparent advantage was self-prediction.

What remains is real but small: other proteins measured in the same line carry about 3% of a
protein's within-lineage variation, where RNA carries none. This is the same order as the
+0.06–0.08 partner-protein effect the earlier attempt reported, from a different method.

## 6. Who sits in the gap (`out/s6lf`, Figure 6)

Per protein, gap = R²(protein state, leak-free) − R²(best RNA arm), median over lineages,
6,430 proteins scored in ≥8 lineages. Median gap −0.021; **22% of proteins have gap > 0.1**.

Top-gap proteins: **EIF3I, PSMA5, PFDN6, RPS21, PSMA6, PSMA3, PSMB1, PSMC5, PSMA1, CCT2,
RPSA, PSMD11, PFDN1, EIF3A, PSMA4, RPS20, RPS17, CCT7, ATXN2L, CCT6A** — proteasome,
chaperonin CCT/TRiC, prefoldin, eIF3 and ribosome. Members of large obligate stoichiometric
complexes, which is what co-assembly and degradation of unassembled subunits would produce.

Bottom-gap and best-RNA-predicted proteins are enzymes and signaling proteins
(CYP27A1, CAT, S100A2; MARCKSL1, IDH2, CTSB, CYB5A), not complex members.

| correlate of the gap | Spearman |
|---|---|
| STRING physical degree (measured partners) | 0.33 |
| …partial, given abundance + detection | **0.30** |
| detection rate | 0.40 |
| mean abundance | 0.23 |

Complex membership predicts the gap beyond how well a protein is measured — but measurement
quality matters too, and that is a limitation, not a side note (§7).

## 7. The cross-platform control (`out/s9`, `out/s10`, `out/s11`, Figure 7)

Holding the target protein out removes self-prediction, but every protein in a line is
quantified in the **same MS run**, so shared technical variation (loading, depth,
normalization, batch) still inflates the protein-state arm. The only way to separate that
from biology is a second platform. CCLE TMT proteomics covers **292 of the ProCan lines**
and 7,541 of the proteins.

### A reproducibility ceiling
Per protein, ProCan and CCLE agree across the shared lines at **median r = 0.376**
(IQR 0.24–0.51); 37% of proteins fall below r = 0.3. Squaring, the **median ceiling is
R² ≈ 0.14**: that is all the across-line variance any model could explain, and most of the
rest is measurement. Every R² in §5 and §6 should be read against this number, not against 1.

### Does the state replicate on another platform?
A ProtVAE was fitted on CCLE with the same 5 protein blocks held out, and its embedding used
to predict **ProCan** protein within held-out lineages. All three arms were then run on
exactly the same 292 lines and 12 lineage folds, with a shuffled-lines null of identical
shape, so power is matched:

| arm (292 lines, 12 folds) | median R² | pairs with R² > 0 | complex subunits only |
|---|---|---|---|
| shuffled null | −0.125 | 12.4% | −0.139 |
| **state fitted on CCLE** | **−0.093** | **28.0%** | **−0.083** |
| **state fitted on ProCan** | **−0.014** | **47.0%** | **+0.308** |

Reading this honestly, in both directions:

* Negative medians are **expected here**: the shuffled null scores −0.125, because ~10–30
  lines per held-out lineage and a 64-d state overfit. The comparison, not the sign, carries
  the information.
* The CCLE-fitted state **does beat the null** (−0.093 vs −0.125, 28% vs 12% positive). So
  cross-protein information genuinely crosses platforms. It is not all artifact.
* But it is **far weaker than within-platform**, and the striking complex-subunit result is
  almost entirely within-platform: **+0.308 from ProCan vs −0.083 from CCLE**, and
  complex subunits are no better than other proteins cross-platform (p = 0.996).
* The cross-platform arm is also attenuated by CCLE's own noise, so it is a lower bound.
  The truth sits between −0.093 and −0.014, and this design cannot pin it down further.

**Conclusion.** Most of what looked like post-transcriptional structure that a protein
embedding captures is variation shared inside a mass-spec run. A smaller, real cross-protein
component survives, but this study cannot size it precisely.

## 8. Limitations
* **The oracle is not a predictor.** The leak-free protein arm still uses protein measured
  in the held-out line. It locates information; it does not forecast protein from RNA.
* **The cross-platform test is underpowered.** 292 lines, 12 folds, and CCLE's own
  measurement error all push it toward the null. It bounds the within-run artifact; it does
  not cleanly estimate the biological component.
* **ProCan and CCLE differ in more than platform** — different cultures, labs and years — so
  their disagreement mixes measurement error with real biological drift. The ceiling of
  R² ≈ 0.14 is therefore a conservative (low) estimate of reproducible variance.
* **R² within a lineage is a hard target.** Protein varies little within one lineage, so
  negative values mean "worse than that lineage's mean", not "no relationship at all".
* **Single split.** Line splits and protein blocks use one seed. Three seeds of the full
  model agreed, but the decomposition was not repeated across seeds.
* **scVI on bulk.** scVI is designed for single cells; 923 bulk lines is a small, unusual
  regime for it, and no scVI-specific tuning was done beyond HVG count and latent size.
* **Associative throughout.** Nothing here is causal.

## 9. Correctness checks

* The batched GPU ridge was first written with a `try/except` around a batched solve. One
  singular protein made the solve raise for the **whole batch**, silently knocking out an α
  for every protein and leaving them all over-regularized (median R² 0.086 instead of
  0.214). Caught by a spot-check against a direct implementation.
* After the fix, **two independent implementations** — per-protein numpy/CPU and batched
  torch/GPU — agree to **1.5e-7** on all arms over 110,534 protein × lineage pairs. The only
  larger difference is the arm whose MLP is refit with a stochastic early-stopping split.
* An early version mis-parsed the ProCan TSV, which has three header rows, giving a junk
  all-NaN line and swapped model IDs. Fixed before any model was trained on it.

## 10. Files

```
src/s1_dist.py        distribution analysis            out/s1/
src/s2_rna_prep.py    matched RNA matrices             out/rna/
src/protvae.py        ProtVAE + NB control
src/train_v2/v3.py    amortized VAE, MCAR/MNAR eval    out/s2v2, out/s3v3
src/train_v4.py       free-latent model (final)        out/s4v4, out/s5fold
src/s3_scvi.py        scVI on RNA                      out/rna/scvi_*
src/s4_map.py         RNA -> protein embedding map     out/s4b/
src/s5c_fast.py       batched per-protein decomposition out/s5c/
src/s5b_decompose.py  independent CPU implementation   out/s5b/
src/s7_leakfree.py    protein-block held-out arm       out/s7/
src/s6_interpret.py   who sits in the gap              out/s6lf/
src/check_s5c.py      solver verification
src/s8_ccle_prep.py   CCLE TMT matrix aligned to ProCan out/ccle/
src/s9_crossplatform.py ceiling + cross-platform state  out/s9/
src/s10_subgroups.py  split by reproducibility/complex out/s10/
src/s11_matched_power.py matched-power + shuffled null out/s11/
src/figures.py        figures                          out/fig/
```

## 11. What I would do next

1. **Model the run explicitly.** ProCan ships 2,376 individual MS runs with batch and
   instrument labels. Putting a run-level factor in the ProtVAE, rather than correcting
   afterwards, would let the within-run component be estimated instead of bounded.
2. **Power the cross-platform test.** 292 shared lines is the binding constraint. CPTAC
   tumours, where RNA and protein come from the *same* sample, would also break the
   different-culture confound that inflates the RNA-side noise.
3. **Report R² as a fraction of the reproducibility ceiling** per protein, with the ceiling
   itself estimated from more than one external platform.
4. **A joint model** with shared and modality-private latents trained end-to-end, so the
   private protein latent is identified by the objective rather than by post-hoc regression.
5. Repeat the decomposition across seeds and report intervals over lineages.
