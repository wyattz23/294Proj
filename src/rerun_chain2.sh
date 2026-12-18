#!/bin/bash
# Continues rerun_chain.sh without s7: s7 uses only protein data, so the failed RNA library cannot affect it.
source /usr/local/linux/miniforge-3.13/etc/profile.d/conda.sh; conda activate /scratch/users/xiangz/conda/envs/pvae
cd /scratch/users/xiangz/294Proj; export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
r(){ n=$1; shift; nice -n 12 "$@" > logs/chain_$n.log 2>&1; echo "$(date +%H:%M) $n rc=$?" >> logs/chain.status; }
r s23 python -I src/s23_slopes.py . out/s23
while pgrep -u $USER -f "^python -I src/s5c_fast.py" >/dev/null; do sleep 10; done
tail -1 logs/chain_s5c.log | grep -q "}" && echo "$(date +%H:%M) s5c finished" >> logs/chain.status || { echo "s5c FAILED" >> logs/chain.status; exit 1; }
r s6  python -I src/s6_interpret.py out/s5c out/s1 data/raw out/s6lf
r s12 python src/s12_features.py
r s13 python src/s13_cnv.py
r s14 python src/s14_residual.py
r s16 python -I src/s16_transfer.py out/s15 out/s12 out/s13 out/s1 out/s16
r s21 python -I src/s21_reliability.py . out/s21
echo "CHAIN DONE" >> logs/chain.status
