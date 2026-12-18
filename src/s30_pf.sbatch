#!/bin/bash
#SBATCH --job-name=s30pf
#SBATCH --partition=jsteinhardt
#SBATCH --cpus-per-task=20
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/users/xiangz/294Proj/logs/s30pf_%j.log
source /usr/local/linux/miniforge-3.13/etc/profile.d/conda.sh; conda activate /scratch/users/xiangz/conda/envs/pvae
cd /scratch/users/xiangz/294Proj
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
for K in 0 1 2 3 4; do
  python -I src/train_v4.py  --outdir out/s5fold --name pf$K --latent 64 --protein_fold $K --n_protein_folds 5 > logs/s30_pf$K.log 2>&1 &
done
wait
grep -l "mcar_pearson" out/s5fold/pf?_result.json | wc -l
echo "=== pf DONE ==="
