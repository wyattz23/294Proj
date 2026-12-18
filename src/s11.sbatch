#!/bin/bash
#SBATCH --job-name=s11
#SBATCH --partition=yss
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/users/xiangz/294Proj/logs/s11_%j.log
source /usr/local/linux/miniforge-3.13/etc/profile.d/conda.sh
conda activate /scratch/users/xiangz/conda/envs/pvae
cd /scratch/users/xiangz/294Proj
python -I src/s11_matched_power.py out/ccle out/s5fold out/ccle_fold out/s1 out/rna out/s11
echo "=== S11 DONE ==="
