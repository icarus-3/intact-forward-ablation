#!/usr/bin/env bash
# Precision sensitivity. New files only, the original frozen banks are never edited.
set -euo pipefail
cd "$(dirname "$0")/.."
source p0/env.sh
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
seed=$1
[[ "$seed" == 3073 || "$seed" == 3074 ]]
for g in B D;do
    test -s "results/p1/frozen/$seed/$g/train/frozen.json"
    test -s "results/p1/transfer/$seed/alignment/fit.json"
    echo "START FP32 $seed $g $(date -u +%s)"
    bash p1/side.sh python -u p1/precision_more.py cache "$g" "$seed"
    CUDA_VISIBLE_DEVICES="" nice -n 12 python -u p1/precision_more.py check "$g" "$seed"
done
for g in B D;do
    bash p1/side.sh python -u p1/precision_more.py fit "$g" "$seed"
    bash p1/side.sh python -u p1/precision_more.py score "$g" "$seed"
    CUDA_VISIBLE_DEVICES="" nice -n 10 python -u p1/precision_more.py replay "$g" "$seed"
    echo "VERIFIED FP32 $seed $g $(date -u +%s)"
done
