#!/bin/bash
#SBATCH --job-name=s15ood
#SBATCH --partition=yss
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/users/xiangz/294Proj/logs/s15_%j.log
source /usr/local/linux/miniforge-3.13/etc/profile.d/conda.sh
conda activate /scratch/users/xiangz/conda/envs/pvae
cd /scratch/users/xiangz/294Proj
python -I src/s15_ood.py out/s1 out/ccle out/s4 ${S15_OUT:-out/s15}
echo "=== S15 DONE ==="
