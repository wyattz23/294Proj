#!/bin/bash
#SBATCH --job-name=s7
#SBATCH --partition=yss
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/users/xiangz/294Proj/logs/s7_%j.log
source /usr/local/linux/miniforge-3.13/etc/profile.d/conda.sh
conda activate /scratch/users/xiangz/conda/envs/pvae
cd /scratch/users/xiangz/294Proj
python -I src/s7_leakfree.py out/s5fold out/s1 out/rna out/s7 5
echo "=== S7 DONE ==="
