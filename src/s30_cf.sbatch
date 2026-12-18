#!/bin/bash
#SBATCH --job-name=s30cf
#SBATCH --partition=jsteinhardt
#SBATCH --cpus-per-task=20
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/users/xiangz/294Proj/logs/s30cf_%j.log
source /usr/local/linux/miniforge-3.13/etc/profile.d/conda.sh; conda activate /scratch/users/xiangz/conda/envs/pvae
cd /scratch/users/xiangz/294Proj
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
for K in 0 1 2 3 4; do
  python -I src/train_v4.py --data out/ccle --outdir out/ccle_fold --name cf$K --latent 64 --protein_fold $K --n_protein_folds 5 > logs/s30_cf$K.log 2>&1 &
done
wait
grep -l "mcar_pearson" out/ccle_fold/cf?_result.json | wc -l
echo "=== cf DONE ==="
