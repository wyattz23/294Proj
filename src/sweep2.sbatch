#!/bin/bash
#SBATCH --job-name=pvae2
#SBATCH --partition=yss
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/users/xiangz/294Proj/logs/sweep2_%j.log
source /usr/local/linux/miniforge-3.13/etc/profile.d/conda.sh
conda activate /scratch/users/xiangz/conda/envs/pvae
cd /scratch/users/xiangz/294Proj
O=out/s2v2
run () { echo "===RUN $1"; python -I src/train_v2.py --outdir $O --name "$1" "${@:2}" || echo "FAILED $1"; }

run pca           --likelihood pca --latent 32
run nb            --likelihood nb --detection none
run gauss         --likelihood gaussian --detection none
run gauss_nomask  --likelihood gaussian --detection none --no_mask_input
run t             --likelihood studentt --detection none
run t_det         --likelihood studentt --detection selfmask
run t_det_lin     --likelihood studentt --detection selfmask --decoder linear
run g_det         --likelihood gaussian --detection selfmask
for L in 0.1 0.3 3.0 10.0; do run t_det_lam$L --likelihood studentt --detection selfmask --lam_det $L; done
for D in 8 16 64 128; do run t_det_lat$D --likelihood studentt --detection selfmask --latent $D; done
for B in 0.25 0.5 2.0; do run t_det_beta$B --likelihood studentt --detection selfmask --beta $B; done
for S in 1 2; do run t_det_seed$S --likelihood studentt --detection selfmask --seed $S; done
echo "===SWEEP2 DONE"
