#!/bin/bash
#SBATCH --job-name=s30refit
#SBATCH --partition=jsteinhardt
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/users/xiangz/294Proj/logs/s30refit_%j.log
source /usr/local/linux/miniforge-3.13/etc/profile.d/conda.sh; conda activate /scratch/users/xiangz/conda/envs/pvae
cd /scratch/users/xiangz/294Proj
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
for K in 0 1 2 3 4; do
  python -I src/train_v4.py --outdir out/s5fold --name pf$K --latent 64 --protein_fold $K --n_protein_folds 5 || echo "FAILED pf$K"
  python -I src/train_v4.py --data out/ccle --outdir out/ccle_fold --name cf$K --latent 64 --protein_fold $K --n_protein_folds 5 || echo "FAILED cf$K"
done
python -I src/s7_leakfree.py out/s5fold out/s1 out/rna out/s7 5 || echo "FAILED s7"
python -I src/s9_crossplatform.py out/ccle out/ccle_fold out/s1 out/rna out/s9 || echo "FAILED s9"
python -I src/s11_matched_power.py out/ccle out/s5fold out/ccle_fold out/s1 out/rna out/s11 || echo "FAILED s11"
python -I src/s10_subgroups.py out/s9 out/s7 out/s10 || echo "FAILED s10"
echo "=== REFIT DONE ==="
