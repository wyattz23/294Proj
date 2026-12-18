# Overnight plan (started 2026-12-15 evening)
Goal: bridge the original proposal + docx attempt with the current paper.
Not mine, never touch: slurm 5271137 (watch_loop), 5308442 (msg_mist).
Watcher: session cron 2847acdf, every 20 min.

## Gaps (proposal / attempt -> us)
- [ ] G1 RNA reliability (Sanger vs Broad) - we assumed 1.0, named as a limitation
- [ ] G2 MS-run replicate reliability (~6,864 runs) - separates MS noise from culture/platform
- [ ] G3 Graph test, LOLO, 923 lines: partner RNA vs partner protein vs degree-preserving rewired;
        partner protein from the SAME platform vs the OTHER platform (settles attempt vs our audit)
- [ ] G4 Proposal model: errors-in-variables slope + detection, simulation recovery, noise-share scan
- [ ] G5 Tissue A->B transfer; small-cell lung -> neuroblastoma re-test on 923 lines
- [ ] G6 Anchor proteins: measure few, infer the rest (attempt's named next step)
- [ ] G7 Calibration of ProtVAE intervals (named limitation)
- [ ] G8 Paper: integrate, coverage table vs proposal, audit numbers, 8-page main, push to Overleaf

## Rules
Decide metrics/controls before looking; report nulls; every paper number goes in audit_paper.py.
## Jobs (mine)
(none yet)
## Log
- [ ] **G0 (FIRST) RNA double-log bug.** rna_tpm.npy is ALREADY log2(TPM+1); s5*, s12, s13 applied log2(x+1) again.
      Fix -> rerun s5c, (s7 consumers), s12, s13, s14?, s16, figures*, mktables, audit; correct the paper.
      Old outputs kept in out/_doublelog/. Also paper says scVI used 2,000 HVGs; the run used 4,000.
5454385
- [x] G0 code fixed + s5c,s6,s12,s13,s14,s16 rerun (job 5454385 done). Paper/figures/tables/audit NOT yet updated.
      Old->new: r .265->.311; disatt .479->.563; rho(rel) .707->.729; GBM R2 .50->.55; own_rna -.025->-.018;
      own+state -.011->+.003 (so "no RNA arm beats the lineage mean" is FALSE now); atten .48->.53, CCLE .24->.33; ProCan-CCLE rho .40->.38
Data in data/ext: procan replicates (6,864 runs, incl 1,064 HEK293T control runs), DepMap 24Q2 RNA (155 Sanger lines re-sequenced at Broad), CORUM (Enrichr copy)
- [ ] s21_reliability.py (G1+G2) -> out/s21   - [ ] s22_graph.py (G3) -> out/s22
jobs: s21=5454395
jobs: s21=5454396 (replaces cancelled 5454395) s22=5454397 (after s21)
s21/s22 slurm jobs cancelled (queue blocked till 08:00); running LOCALLY on gandalf, nice 10, 4 threads, logs/local_s21.log, logs/local_s22.log
- [x] s21 done (out/s21): RNA cross-lab r .71; MS split-half .63 -> line-mean reliability .77 (matched .79); ProCan-CCLE only .41.
      HEK293T technical partner corr .05 (random .015) vs .21 between lines, .30 CCLE. Same-lab RNA advantage +.016. CCLE 2x2 unusable (29 lines).
      => paper's "half the mismatch is measurement" = cross-PLATFORM disagreement, not MS noise; §7 "shared run" explanation must be rechecked against s22.
- [~] s22 running locally (logs/local_s22.log)   - [ ] s23_slopes.py (G4)
jobs: s23=5454398 (gpu)
- [ ] s24_tissue.py (G5). PRE-SPECIFIED before running (22:0x, 15 Dec):
      Primary: Broad-RNA lines only (none were in the attempt's 389). Hold out the 11 Broad neuroblastomas; drop any line sharing patient_id with a test line
      or with an attempt-cohort SCLC/NB line. Model own RNA + 8 PCs refit per training set. Compare removing the 34 SCLC lines with 200 random removals of 34 other
      lines. Statistic: median over proteins of R2 (and r). Replicates if one-sided p<.05 for R2. Control: 34 random NSCLC lines should not cost extra.
      Secondary: size-matched (15 lines/source) train-on-A test-on-B matrix vs RNA distance, protein distance, germ layer (label-permutation p).
- [ ] s25_anchors.py (G6) written, not yet run locally; s26 calibration: dump job=5454400 -> out/s26, then write s26_calibration.py. s22 restarted on 1,556 annotated proteins.
- [x] G0 figures (figures,figures2,figures4) + tables regenerated into out/fig, paper/tab. Audit: 48 stale numbers in main.tex/appendix.tex (run src/audit_paper.py | grep FAIL). Waiting for s22,s24 before rewriting text.
- [x] s24 part 1: REPLICATED. New lines: excess R2 loss .053 (p=.005, 0/200), r .0021 (p=.005); NSCLC control .001. Attempt cohort: .0185 (they reported .019).
- [x] s24 part 2 done (out/s24). Running s25 locally -> logs/local_s25.log; s26_calibration.py ready for dump job
- [~] **G0b failed library.** MZ1-PC (SIDM00053) dropped from out/rna (now 922 lines; backup out/_with_MZ1PC). scVI not retrained (1 of 923 lines in its training set; say so).
      Rerunning s4b,s5c(gpu),s6,s7(gpu),s12,s13,s14,s16,s21,s22,s24(matrix),s25. Broad-only replication in s24 unaffected.
rerun2=5454414
cancelled my 5454414,5454398; running src/rerun_chain.sh LOCALLY (status: logs/chain.status). Only s26dump=5454400 remains in slurm.
- [x] s22 full + ladder_procan: partner RNA +.0007 but 178/200 rewired >= it (NOT better than null). Partner protein gain: same runs .127, other runs .119, other lab .013
      (rewired max .021/.018/.010; 0/20 each). => §7 "shared run variation" explanation is WRONG: it is sample(culture/lysate)/lab-specific, not run-specific.
- [ ] s22b ceiling: target's OWN measurement in other half / other lab as the message -> out/s22b ; RNA-residual reproducibility
- [x] s26dump done -> run s26_calibration.py out/s26 out/s26
- [x] s26 calibration done (out/s26/calibration.csv). free_t 90% nominal .606 -> conformal .900 (width x1.83, MNAR .832). See csv for shift.
- [x] s22 ALL done. [~] s22b running -> logs/local_s22b.log
- [x] s22b DONE, headline: partners / own re-measurement = 27% within lab (.131/.478) AND 27% across labs (.015/.056; CCLE target .010/.039). RNA-free residual reproduces .64 split-half, .23 across labs (within tissue, CORUM proteins).
- [ ] s27_decompose.py: variance budget per protein (noise / RNA / stable non-RNA / lab-specific) -> out/s27
- [x] s27 budget: noise .238 / RNA .162 / stable non-RNA .202 (ICC assumption; floor .062) / lab-specific .398; n=4,074. Don't submit GPU reruns: would preempt others. 
- [x] s24, s25 rerun done on 922 lines. NEXT: read s25, figures6.py (new figs), then rewrite paper once chain done.
- [x] s25: 100 anchors R2 .022->.218 (all .262), CCLE -.017->.143; random~greedy. [~] s25b controls running -> logs/local_s25b.log, out/s25
- [~] figures6.py (fig14 done; fig15 needs out/s24/null_*.npz: run `S24_PART1=1 python -I src/s24_tissue.py . out/s24 200` -- NB it overwrites s24_report.json, back it up and merge "matrix").
      fig14a needs out/s27/rna_within.csv (protein, rna_rel = within-tissue two-lab RNA r; take `lambda` logic from s23).
- [x] s25b: depth-only .073, 100 anchors other runs .232/.218, OTHER LAB anchors no help (-.044 vs rna -.016; r .395 vs .404). Panel must be read on the same sample.
- chain replaced by src/rerun_chain2.sh (skips s7: no RNA input). Status logs/chain.status. s24 part1 null re-run in progress.
- [~] s28_screened.py (proposal Q1: transcript selection = tissue recognition?) running -> logs/local_s28.log, out/s28. Background agent auditing paper METHODS prose vs code (report arrives as message). scVI section known wrong (4,000 HVG/256 hidden). Refs verified: CORUM 10.1093/nar/gky973, gnomAD, Ghandi, Srivastava, Li, Eraslan MSB, arXiv:2609.24004
- [!] **G0c VERIFIED BUG: leak-free fold models stopped at epoch 20** (early-stop mask included the held-out proteins). "82% leakage", +.214->+.028, all of s7,s9(B),s10,s11, gap (s6lf), gap-correlations are INVALID until refit.
      train_v4.py fixed. Old outputs out/_undertrained. src/s30_refit.sbatch = refit + s7,s9,s11,s10. Then s6,s12,s13,s14,s16,s21(E).
- [x] s28: screened transcripts: in-sample global R2 .254 vs own .106; nested CV .115 vs .097; LOLO .001 vs .066. eta2 selected .44 vs candidates .30.
- [ ] Methods-prose errors from the audit agent (19 items; fix all in main/appendix). Key: MCAR/MNAR drawn from global pool w/ p~1/(1+e^{2.2z}); nu per protein; MC K=1 (8 only amortised OOD); c_n fixed 3x(centred det. rate);
      selected model AdamW lr5e-3 full batch 4000ep patience 400 LINEAR decoder; free rows Table1 d=128 linear; PCA=30-iter soft-impute; amortised OOD early-stop on train loss; CCLE eval: 227/292 lines were ProCan training lines;
      residual is RIDGE map's not MLP; delete scVI alternatives claim; MLP=sklearn 256x256 ReLU L2 1e-3; costs: scVI 1 min, sweeps ~45 min, decomposition 1-2 min, 18 fits OOD, some steps CPU; grids beta{.1,.25,.5,1,2,4} lam{.1,.3,1,3,10};
      exponent filter >=50 obs; OOD LOLO tried 4 lineages, 2 scorable; s11 complex regex, reproducible = r>.4; no mass feature; capacity grid 90 fits incl. 45 reported; NB not worst on every OOD metric; checks section numbers untraceable -> re-measure or delete.
- [~] s30_refit (job: see logs/s30refit_*.log) on jsteinhardt CPU partition: 10 fold models + s7,s9,s11,s10. ~1-2h expected.
- [~] rerun_chain3.sh waits for s5c + refit 5454502, then check_s5c, s6, s12, s13, s14, s16, s21, s22b, s27 (logs/chain3.status).
- [x] s29 sanity (proposal's own checks): secreted NOT confirmed (shift .011 vs .017, p=.69); 5'TOP protein-per-mRNA vs doubling time rho=-.285 (p=2e-17) vs non-TOP +.037 (p=.28), difference -.310 (p=2e-20), strict set -.306 -> mTOR prediction CONFIRMED; batch/tissue Cramer V .178, instrument .099, PC1 eta2 tissue .426 vs batch .006 -> no batch confounding.
- [~] two-hop messages (S22_TWOHOP=1 -> out/s29).
- [x] two-hop: standalone 2-hop protein gain +.0475/+.0424 (null max .0373) vs 1-hop +.106/+.099. STACKED on top of round 1 (base .134): +.0041/+.0035 (0/20 null), rna2 +.0004 (11/20) => round 2 adds ~4% of round 1. out/s29, out/s29stack.
- [x] **REFIT RESULTS (big)**: leak-free prot state +0.199 (was .028 undertrained); leaky .214 -> self-prediction is only 7%, NOT 82%. frac>0 73.6%.
      s11 matched power: within ProCan +.136 (64.9% pos), CCLE -.078 (32.4%), shuffled -.125 (12.1%); complex only +.660/-.073/-.141; reproducible half +.239/-.077/-.156; paired drop .38.
      s6 gap: median +.078, 46.3% >0.1, top = cytosolic ribosome then mitoribosome/proteasome; corr detection .65, abundance .48, degree .35 (partial .32).
      s5c arms: own_rna -.016 (44.4%), own+state +.010 (52.0%), rna_latent -.051, prot_from_rna -.047.
      check_s5c PASS on current outputs: max|dR2| 1.8e-7, median 3.8e-8. Fold models now match full model (mcar r .580-.588 vs .584).
- [x] paper: main rewritten (intro 3rd/4th assumption, data, map + selection + transfer, why + reliability ladder + budget, audit = ladder/ceiling, ood + calibration + anchors, conclusion, limitations); 8 content pages.
      appendix: 10 new sections + proposal table + corrections; sections merged to stay under 26 letters; figures moved out of main; 37 pages total.

## Round 5 close-out (16 Dec, ~01:30)
- [x] All refit-dependent numbers updated in main + appendices; `audit_paper.py` at 396 checks, 0 failures.
- [x] Main text back to 8 pages with one figure (fig16: reliability + partner ladder). Appendix 25 sections, ~31 pages.
- [x] s31 zero-shot (annotation-only prediction of buffering) added as a new appendix section + table.
- [x] Pushed to Overleaf: 44b96a1, 3323b99, da2a69f.
- [ ] s32 regulator channel (E3 / RBP / chaperone expression vs matched random gene sets) running; write up when done.
- [ ] Open for the user: author names and affiliation in main.tex are placeholders; rotate the Overleaf token.
- [x] s32 regulator channel, s33 complex-blocked state, s34 run-quality control: all written up and pushed.
- [x] REPORT.md rewritten for round 5; old one kept as REPORT_round2_superseded.md.
- [x] Overleaf at b58352b. audit_paper.py: 444 checks, 0 failures.
