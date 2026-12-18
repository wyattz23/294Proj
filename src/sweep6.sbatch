#!/bin/bash
#SBATCH --job-name=cclefold
#SBATCH --partition=yss
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/users/xiangz/294Proj/logs/sweep6_%j.log
source /usr/local/linux/miniforge-3.13/etc/profile.d/conda.sh
conda activate /scratch/users/xiangz/conda/envs/pvae
cd /scratch/users/xiangz/294Proj
for K in 0 1 2 3 4; do
  python -I src/train_v4.py --data out/ccle --outdir out/ccle_fold --name cf$K \
    --likelihood studentt --detection selfmask --latent 64 \
    --protein_fold $K --n_protein_folds 5 || echo "FAILED $K"
done
echo "===CCLEFOLD DONE"
