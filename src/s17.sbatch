#!/bin/bash
#SBATCH --job-name=s17sweep
#SBATCH --partition=yss
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/users/xiangz/294Proj/logs/s17_%j.log
source /usr/local/linux/miniforge-3.13/etc/profile.d/conda.sh
conda activate /scratch/users/xiangz/conda/envs/pvae
cd /scratch/users/xiangz/294Proj
for seed in 0 1 2; do
  for lat in 8 16 32 64 128; do
    out=out/s17/seed${seed}_lat${lat}
    if [ -f "$out/ood_results.csv" ]; then echo "skip $out"; continue; fi
    echo "=== seed=$seed latent=$lat ==="
    S15_SEED=$seed S15_LATENT=$lat S15_SKIP_LOLO=1 \
      python -I src/s15_ood.py out/s1 out/ccle out/s4 "$out" 2>&1 | tail -12
  done
done
echo "=== S17 DONE ==="
