#!/bin/bash
#SBATCH --job-name=rerun2
#SBATCH --partition=yss
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/users/xiangz/294Proj/logs/rerun2_%j.log
source /usr/local/linux/miniforge-3.13/etc/profile.d/conda.sh
conda activate /scratch/users/xiangz/conda/envs/pvae
cd /scratch/users/xiangz/294Proj
python -I src/s5c_fast.py out/s4v4/free_tdet_lat64_latent.npy out/s1 out/rna out/s5c; echo "s5c rc=$?"
python -I src/s7_leakfree.py out/s5fold out/s1 out/rna out/s7 5; echo "s7 rc=$?"
