#!/bin/bash
#SBATCH --job-name=s33cx
#SBATCH --partition=jsteinhardt
#SBATCH --cpus-per-task=20
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/users/xiangz/294Proj/logs/s33cx_%j.log
source /usr/local/linux/miniforge-3.13/etc/profile.d/conda.sh; conda activate /scratch/users/xiangz/conda/envs/pvae
cd /scratch/users/xiangz/294Proj
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
for K in 0 1 2 3 4; do
  python -I src/train_v4.py --outdir out/s33 --name cx$K --latent 64 --protein_fold $K \
      --n_protein_folds 5 --protein_fold_file out/s5fold/complex_folds.npy > logs/s33_cx$K.log 2>&1 &
done
wait
echo "=== cx DONE ==="
