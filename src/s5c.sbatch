#!/bin/bash
#SBATCH --job-name=s5c
#SBATCH --partition=yss
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/users/xiangz/294Proj/logs/s5c_%j.log
source /usr/local/linux/miniforge-3.13/etc/profile.d/conda.sh
conda activate /scratch/users/xiangz/conda/envs/pvae
cd /scratch/users/xiangz/294Proj
python -I src/s5c_fast.py out/s4v4/free_tdet_lat64_latent.npy out/s1 out/rna out/s5c
echo "=== S5C DONE ==="
