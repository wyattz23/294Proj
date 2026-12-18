#!/bin/bash
#SBATCH --job-name=pvae3
#SBATCH --partition=yss
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/users/xiangz/294Proj/logs/sweep3_%j.log
source /usr/local/linux/miniforge-3.13/etc/profile.d/conda.sh
conda activate /scratch/users/xiangz/conda/envs/pvae
cd /scratch/users/xiangz/294Proj
O=out/s3v3
run () { echo "===RUN $1"; python -I src/train_v3.py --outdir $O --name "$1" "${@:2}" || echo "FAILED $1"; }

# does masking augmentation close the gap to PCA?
for AU in 0.0 0.1 0.25 0.4 0.6; do
  run t_aug$AU      --likelihood studentt --detection none     --mask_aug $AU
  run tdet_aug$AU   --likelihood studentt --detection selfmask --mask_aug $AU
done
# best-guess augmentation, other knobs
for L in 16 32 64 128 256; do run aug_lat$L --likelihood studentt --detection selfmask --mask_aug 0.25 --latent $L; done
for H in 256 1024;      do run aug_h$H   --likelihood studentt --detection selfmask --mask_aug 0.25 --hidden $H; done
for D in 0.0 0.3;       do run aug_do$D  --likelihood studentt --detection selfmask --mask_aug 0.25 --dropout $D; done
for B in 0.25 0.5 2.0;  do run aug_beta$B --likelihood studentt --detection selfmask --mask_aug 0.25 --beta $B; done
run aug_gauss   --likelihood gaussian --detection selfmask --mask_aug 0.25
run aug_nb      --likelihood nb       --detection none     --mask_aug 0.25
run aug_lin     --likelihood studentt --detection selfmask --mask_aug 0.25 --decoder linear
echo "===SWEEP3 DONE"
