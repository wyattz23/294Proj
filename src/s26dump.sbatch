#!/bin/bash
#SBATCH --job-name=s26dump
#SBATCH --partition=yss
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/users/xiangz/294Proj/logs/s26dump_%j.log
source /usr/local/linux/miniforge-3.13/etc/profile.d/conda.sh
conda activate /scratch/users/xiangz/conda/envs/pvae
cd /scratch/users/xiangz/294Proj
export S15_DUMP=1 S15_N_LINEAGE=4
python -I src/s15_ood.py out/s1 out/ccle out/s4 out/s26
echo "=== EXIT $? ==="
