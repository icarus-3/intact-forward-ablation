#!/usr/bin/env bash
# Single pre-specified control to measure shrinkage with Z mapped to itself.
set -euo pipefail
cd "$(dirname "$0")/.."
source p0/env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
if [ "$#" = 0 ]; then set -- 3072 3073 3074; fi
for s in "$@";do
    [[ "$s" =~ ^307[234]$ ]]
    until test -s "results/p1/transfer/$s/DB_lin/simulation/far.json";do sleep 60;done
    bash p1/side.sh python p1/self_map.py run "$s"
    CUDA_VISIBLE_DEVICES="" nice -n 10 python p1/self_map.py replay "$s"
    echo "SELF $s $(date -u +%s)"
done
