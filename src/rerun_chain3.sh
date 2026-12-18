#!/bin/bash
# Waits for the decomposition (local) and the fold refit (Slurm job $1), then reruns everything downstream.
source /usr/local/linux/miniforge-3.13/etc/profile.d/conda.sh; conda activate /scratch/users/xiangz/conda/envs/pvae
cd /scratch/users/xiangz/294Proj; export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
JOBS="$@"
r(){ n=$1; shift; nice -n 12 "$@" > logs/chain3_$n.log 2>&1; echo "$(date +%H:%M) $n rc=$?" >> logs/chain3.status; }
while pgrep -u $USER -f "^python -I src/s5c_fast.py" >/dev/null; do sleep 20; done
echo "$(date +%H:%M) s5c gone" >> logs/chain3.status
r check5c python -I src/check_s5c.py out/s4v4/free_tdet_lat64_latent.npy out/s1 out/rna out/s5c
for J in $JOBS; do while squeue -h -j $J -o "%T" | grep -qE "RUNNING|PENDING"; do sleep 60; done; echo "$(date +%H:%M) refit job $J ended" >> logs/chain3.status; done
for J in $JOBS; do grep -q "DONE ===" logs/s30*_$J.log || { echo "REFIT $J INCOMPLETE" >> logs/chain3.status; exit 1; }; done
r s7  python -I src/s7_leakfree.py out/s5fold out/s1 out/rna out/s7 5
r s9  python -I src/s9_crossplatform.py out/ccle out/ccle_fold out/s1 out/rna out/s9
r s11 python -I src/s11_matched_power.py out/ccle out/s5fold out/ccle_fold out/s1 out/rna out/s11
r s10 python -I src/s10_subgroups.py out/s9 out/s7 out/s10
r s6  python -I src/s6_interpret.py out/s5c out/s1 data/raw out/s6lf
r s12 python src/s12_features.py
r s13 python src/s13_cnv.py
r s14 python src/s14_residual.py
r s16 python -I src/s16_transfer.py out/s15 out/s12 out/s13 out/s1 out/s16
r s21 python -I src/s21_reliability.py . out/s21
r s22b python -I src/s22b_ceiling.py . out/s22b
r s27 python -I src/s27_budget.py . out/s27
echo "CHAIN3 DONE" >> logs/chain3.status
