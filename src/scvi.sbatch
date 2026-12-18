#!/bin/bash
#SBATCH --job-name=scvi
#SBATCH --partition=yss
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/users/xiangz/294Proj/logs/scvi_%j.log
source /usr/local/linux/miniforge-3.13/etc/profile.d/conda.sh
conda activate /scratch/users/xiangz/conda/envs/pvae
cd /scratch/users/xiangz/294Proj
python -I src/s3_scvi.py out/rna out/rna 32 4000
echo "=== SCVI DONE ==="
