#!/bin/bash
#SBATCH --job-name=protvae
#SBATCH --partition=yss
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/users/xiangz/294Proj/logs/sweep_%j.log
set -x
source /usr/local/linux/miniforge-3.13/etc/profile.d/conda.sh
conda activate /scratch/users/xiangz/conda/envs/pvae
cd /scratch/users/xiangz/294Proj
python -c "import torch;print('CUDA',torch.cuda.is_available(),torch.cuda.get_device_name(0))"

EP=3000
run () { echo "=== $1 ==="; python -I src/train_protvae.py --outdir out/s2 --epochs $EP "${@:2}" --name "$1"; }

# --- likelihood ablation (the Stage-1 claim, tested) ---
run nb            --likelihood nb --detection none
run gauss_nodet   --likelihood gaussian --detection none --no_mask_input
run gauss_mask    --likelihood gaussian --detection none
run gauss_det     --likelihood gaussian --detection selfmask
run t_nodet       --likelihood studentt --detection none
run t_det         --likelihood studentt --detection selfmask          # <- full model
run t_det_linear  --likelihood studentt --detection selfmask --decoder linear

# --- capacity ---
for L in 8 16 32 64 128; do run lat$L --likelihood studentt --detection selfmask --latent $L; done

# --- beta ---
for B in 0.25 0.5 2.0 4.0; do run beta$B --likelihood studentt --detection selfmask --beta $B; done

echo "=== SWEEP DONE ==="
