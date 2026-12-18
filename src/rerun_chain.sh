#!/bin/bash
# Full downstream rerun on the cleaned RNA (922 lines). Order matters: s6->s12->s13->s14->s16.
source /usr/local/linux/miniforge-3.13/etc/profile.d/conda.sh; conda activate /scratch/users/xiangz/conda/envs/pvae
cd /scratch/users/xiangz/294Proj; export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
L=out/s4v4/free_tdet_lat64_latent.npy
r(){ n=$1; shift; nice -n 12 "$@" > logs/chain_$n.log 2>&1; echo "$(date +%H:%M) $n rc=$?" >> logs/chain.status; }
: > logs/chain.status
r s4b python -I src/s4_map.py $L out/s1 out/rna out/s4b
r s5c python -I src/s5c_fast.py $L out/s1 out/rna out/s5c
r s7  python -I src/s7_leakfree.py out/s5fold out/s1 out/rna out/s7 5
r s6  python -I src/s6_interpret.py out/s5c out/s1 data/raw out/s6lf
r s12 python src/s12_features.py
r s13 python src/s13_cnv.py
r s14 python src/s14_residual.py
r s16 python -I src/s16_transfer.py out/s15 out/s12 out/s13 out/s1 out/s16
r s23 python -I src/s23_slopes.py . out/s23
echo "CHAIN DONE" >> logs/chain.status
