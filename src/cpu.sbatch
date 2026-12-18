#!/bin/bash
#SBATCH --partition=yss
#SBATCH --cpus-per-task=8
#SBATCH --mem=20G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/users/xiangz/294Proj/logs/%x_%j.log
source /usr/local/linux/miniforge-3.13/etc/profile.d/conda.sh
conda activate /scratch/users/xiangz/conda/envs/pvae
cd /scratch/users/xiangz/294Proj
python -I "$@"; echo "=== EXIT $? ==="
