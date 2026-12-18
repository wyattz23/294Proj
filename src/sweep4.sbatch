#!/bin/bash
#SBATCH --job-name=pvae4
#SBATCH --partition=yss
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/users/xiangz/294Proj/logs/sweep4_%j.log
source /usr/local/linux/miniforge-3.13/etc/profile.d/conda.sh
conda activate /scratch/users/xiangz/conda/envs/pvae
cd /scratch/users/xiangz/294Proj
O=out/s4v4
run () { echo "===RUN $1"; python -I src/train_v4.py --outdir $O --name "$1" "${@:2}" || echo "FAILED $1"; }
for L in 16 32 64 128; do
  run free_g_lat$L   --likelihood gaussian --detection none     --latent $L
  run free_t_lat$L   --likelihood studentt --detection none     --latent $L
  run free_tdet_lat$L --likelihood studentt --detection selfmask --latent $L
done
run free_tdet_mlp   --likelihood studentt --detection selfmask --latent 64 --decoder mlp
for B in 0.1 0.5 2.0; do run free_tdet_beta$B --likelihood studentt --detection selfmask --latent 64 --beta $B; done
for LD in 0.3 3.0; do run free_tdet_lam$LD --likelihood studentt --detection selfmask --latent 64 --lam_det $LD; done
echo "===SWEEP4 DONE"
