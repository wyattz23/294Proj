# A VAE for proteomics, and what its embedding says that RNA does not

**CS294 project.** Last updated 2026-12-16 (round 5c).
Working directory: `/scratch/users/xiangz/294Proj`. Paper: `paper/main.pdf`,
pushed to Overleaf. Figures in `out/fig/`, tables in `paper/tab/`.
Every number below is checked against a saved output by `src/audit_paper.py`
(479 checks, 0 failures). The round-2 report, whose numbers three later bug fixes
changed, is kept as `REPORT_round2_superseded.md`.

---

## Summary

1. **ProCan DIA-MS intensities are log-normal, not counts.** Variance grows as
   mean² on the linear scale (log-log slope **2.009**, constant CV ≈ 0.61); after
   the log the mean–spread relation is flat (Spearman −0.17). scVI's negative
   binomial is the wrong family here, and an NB VAE is measurably worse on every
   held-out metric.
2. **Missingness is strongly MNAR**: detection rate vs. abundance Spearman
   **0.715**, logistic slope 2.24 per SD; 38.6 % of entries missing.
3. **ProtVAE** = Student-*t* likelihood on log2 intensity + a not-MIWAE
   self-masking detection head. The head removes the low-abundance bias every
   other model shows (+0.16…+0.28 → **−0.035**) and predicts missingness at
   AUC 0.94. Amortization, not capacity, was the bottleneck: free per-line
   posteriors beat a rank-32 PCA (0.629 vs 0.616) where an encoder VAE did not.
4. **Out of distribution the VAE buys density and calibration, not accuracy.**
   On a second platform (CCLE TMT) a rank-32 PCA matches or beats every VAE on
   point prediction, while the Student-*t*'s held-out log density degrades far
   less than the Gaussian's. Nominal 90 % intervals cover 50–61 %; split
   conformal with **lines** as the exchangeable unit restores 83–90 %, and five
   lines from the target condition reach 89–90 % everywhere.
5. **The RNA→protein embedding map is lineage recognition.** Leave-one-lineage-out,
   the scVI RNA embedding explains **R² = −0.083 (ridge) / −0.039 (MLP)** of the
   protein embedding *within* the held-out lineage, against 0.17–0.21 scored
   globally and 0.31 on a random split.
6. **Per protein, inside a held-out lineage, no RNA arm beats that lineage's
   mean by more than a hair**: own transcript −0.016, own transcript + RNA state
   +0.010, RNA state −0.051. Per-protein transcript selection does not rescue it:
   +0.254 in sample, +0.115 with selection inside the fold, **+0.001** once the
   scored tissue is withheld from selection, against +0.066 for the protein's own
   transcript. The selected transcripts are tissue markers (lineage η² 0.44).
7. **The proteome's own state does predict held-out proteins: +0.199 within
   lineage** (74 % of protein × lineage pairs positive), leak-free — five
   ProtVAEs each blind to one fifth of the proteins, every protein scored by the
   model that never saw it. Self-prediction accounts for only 7 % of it
   (0.214 → 0.199). Blinding a model to the target's **entire complex** costs a
   further 4 % (8 % for CORUM members; the ribosome keeps 98 %), so partners are
   sufficient but not necessary. Run quality is not the explanation either:
   line-level technical covariates alone score −0.039, and with the own
   transcript +0.067.
8. **What the state knows does not survive a change of platform.** On the 292
   lines ProCan and CCLE share, with identical folds: within ProCan +0.136,
   cross-platform −0.078, shuffled null −0.125; for complex subunits **+0.660**
   within platform against −0.073 across. Paired drop 0.38.
9. **Replicate runs say what the inflation is — and it is not run structure.**
   ProCan's 6,864 individual MS runs let a complex partner's message come from
   the same runs (+0.127), other runs of the same lines (+0.119) or the other
   laboratory (+0.013), each against degree-preserving rewired nulls. Re-measuring
   the same material costs 6 %; changing laboratory costs an order of magnitude.
   The advantage is specific to **the sample as one laboratory prepared it**.
   Dropping paralogous (shared-peptide) pairs leaves the within-platform rungs
   intact and makes the cross-laboratory rung marginal.
10. **A ceiling for partner-based prediction: 27 %.** Against a protein's own
    re-measurement (+0.478 in other runs, +0.056 across laboratories) the partner
    message recovers 27 % at both rungs, and 27 % again in the CCLE direction.
    A second round of message passing adds 4 % of what the first adds.
11. **Measured, not borrowed, reliabilities.** Protein split-half within one
    laboratory 0.77 (released line means), against 0.38 for a cross-platform
    correlation; mRNA between two sequencing centres 0.71. The mRNA–protein
    correlation goes 0.36 → 0.43 (MS noise) → **0.54** (both measurements) →
    0.73 (plus platform transfer, an over-correction).
12. **A within-tissue variance budget**: 23.8 % MS noise, 16.2 % explained by the
    protein's own transcript, 20.2 % laboratory-invariant signal mRNA does not
    explain, 39.8 % laboratory-specific. mRNA is 44.5 % of the laboratory-invariant
    signal; 63.5 % of proteins carry more stable non-mRNA signal than mRNA signal.
13. **An orthogonal, platform-independent confirmation.** Copy-number dosage:
    median attenuation 0.53 (ProCan) and 0.33 (CCLE), agreeing at ρ = 0.38 over
    5,395 genes; chaperonin 1.38/1.08, ribosome 1.09/1.15, proteasome 1.07/0.84.
    An errors-in-variables model with abundance-dependent detection (validated on
    36 simulated conditions) puts the corrected within-tissue slope at 0.59
    log2-protein per log2-mRNA, against 0.32 for a complete-case regression;
    CORUM members 0.44 against 0.63 for other proteins.
14. **Practical: how much protein must be measured.** mRNA alone gives
    within-tissue R² = 0.022; plus 100 measured anchor proteins, 0.206 (0.218 if
    chosen greedily) against 0.262 with the whole proteome. A depth-tracking
    panel of the same size reaches 0.073, and anchors measured by the *other*
    laboratory do not help at all.
15. **Predicting buffering without measuring the protein.** Annotation alone
    (sequence, localisation, degree, constraint) predicts the four per-protein
    quantities for held-out proteins at ρ = 0.35–0.48, against 0.79–0.81 when the
    protein is measured. Leaving out a whole family recovers 60–88 % of its shift.
16. **The regulators' expression is not a channel.** E3 ligases, RNA-binding
    proteins, chaperones and proteasome transcripts, added as 20 PCs to a
    protein's own transcript, never beat an expression-matched random gene set.
17. **Pre-specified replication.** The inherited claim that removing small-cell
    lung lines hurts neuroblastoma replicates on 11 lines that analysis never saw
    (R² loss 0.052 vs 0.0002 for random removals, p = 0.005), and the
    tissue-transfer matrix explains it as expression proximity, not lineage.
18. **The RNA map leaves the lineage structure where it found it.** In the full
    64-d space, a line's 15 nearest neighbours share its lineage 51.4 % of the
    time in the protein state and still 44.5 % in the leave-one-lineage-out
    residual, against 9.6 % under shuffled labels. Embed the residual and the
    lineages are still islands (Figure 3). This is the nearest-neighbour form of
    the logistic probe (0.661 vs 0.685, base rate 0.188) and agrees with it.
    Per-line R² also shows the failures are lineage-structured, worst in blood
    and lymphoid lines (−0.82), not scattered.

---

## Corrections

Three bugs were found and fixed on 15–16 December; all three changed numbers and
one changed a conclusion.

1. **Double-logged transcriptome.** Cell Model Passports distributes `tpm`
   already as log2(TPM+1). Median mRNA–protein correlation 0.265 → **0.322**,
   disattenuated 0.479 → 0.579, dosage attenuation 0.477 → 0.534.
2. **A failed RNA library** (SIDM00053, 169k mapped reads, 58 transcripts above
   1 TPM) dropped; 922 paired lines remain. The scVI embedding was *not*
   retrained, which the paper discloses.
3. **Under-trained leak-free fold models.** The early-stopping mask was not
   restricted to in-fold proteins, so all ten fold models stopped at epoch 20.
   After refitting, self-prediction accounts for **7 %** of the protein state's
   advantage, not the 87 % reported earlier, and the matched-power control moved
   from −0.014 to +0.136 within ProCan. The cross-platform collapse is unchanged
   in direction and larger in size.

`src/audit_paper.py` now also checks the RNA matrix's scale and per-library
complexity — the two things it could not have caught before.

---

## Where things are

| What | Where |
|---|---|
| Paper source and PDF | `paper/` (`make` rebuilds `main.pdf`) |
| Overleaf mirror | `/scratch/users/xiangz/overleaf-paper` (push to `main`) |
| Numbers audit | `src/audit_paper.py` |
| Run log and decisions | `NOTES.md` (rounds 1–5), `PLAN.md` |
| Round-2 report (stale numbers) | `REPORT_round2_superseded.md` |

Analysis scripts are numbered in run order: `s1` (data), `s4`/`s17` (model
sweep), `s5c` (decomposition), `s6`/`s7` (leak-free state), `s9`–`s11`
(cross-platform), `s12`–`s14` (determinants, dosage, residual), `s16` (transfer),
`s21` (reliability), `s22`/`s22b` (partner ladder), `s23` (slopes), `s24`
(tissue transfer), `s25`/`s26` (anchors, calibration), `s27` (variance budget),
`s28` (transcript selection), `s29` (proposal sanity checks), `s31` (zero-shot),
`s32` (regulator channel), `s33` (complex-blocked state), `s34` (run quality),
`s35` (dimensionality of the state), `s36` (2-d views and neighbour purity).

A caution on `s36`: the UMAP panels are orientation, not evidence. Every claim
drawn from them is measured in the full 64-d space and audited; the coordinates
themselves are never used for a number.

## What I would do next

1. **Model the run explicitly.** A run-level factor inside ProtVAE would let the
   within-sample component be estimated rather than bounded.
2. **Power the cross-platform test.** 292 shared lines is the binding constraint;
   CPTAC tumours, where RNA and protein come from the same sample, would also
   break the different-culture confound.
3. **Report R² as a fraction of the per-protein reproducibility ceiling**, with
   the ceiling estimated from more than one external platform.
4. **A joint model** with shared and modality-private latents trained end to end.
5. Retrain scVI on the 922-line set and repeat the RNA arms, closing the one
   disclosed inconsistency.
