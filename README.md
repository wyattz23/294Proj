# ProtVAE: a VAE for proteomics, and what its embedding says that RNA does not

CS294 course project. ProtVAE models ProCan DIA-MS proteomics with a Student-*t* likelihood on
log2 intensity and a self-masking (not-MIWAE) detection head for missing-not-at-random values.
It is compared against scVI, PCA and Gaussian/NB VAEs, tested across platforms (CCLE TMT), and used to ask
how much of the protein embedding RNA can predict within a held-out lineage.

Findings and numbers: [`REPORT.md`](REPORT.md). Plan and working notes: [`PLAN.md`](PLAN.md), [`NOTES.md`](NOTES.md).

## Layout

| path | contents |
|---|---|
| `src/` | model (`protvae.py`, `train_*.py`), analysis steps `s1_…`–`s36_…`, figures, tables, `audit_paper.py` (checks every number in the paper against saved outputs), SLURM `*.sbatch` jobs |
| `logs/` | run logs |
| `data/`, `out/` | not tracked (several GB); recreated by the steps below |

## Reproducing

1. Environment: `src/mkenv.sh` (Python 3.11, PyTorch, scvi-tools, scanpy). Paths in the scripts point at the original cluster and need adjusting.
2. Data: `src/download.sh` (ProCan proteomics, Sanger Cell Model Passports RNA/CNV, CCLE proteomics) and `src/download_ext.sh` (ProCan replicates, DepMap 24Q2 RNA, Complex Portal).
3. Analyses: run the `src/s*_*.py` steps in numeric order (outputs land in `out/`), then `figures*.py` and `mktables*.py`.
4. Check: `python src/audit_paper.py`.
