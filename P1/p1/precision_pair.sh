#!/usr/bin/env bash
# Precision sensitivity. New files only, the original frozen banks are never edited.
set -euo pipefail
cd "$(dirname "$0")/.."
source p0/env.sh
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
for g in B D;do
    test -s "results/p1/frozen/3072/$g/train/frozen.json"
    test -s "results/p1/transfer/3072/alignment/fit.json"
    echo "START FP32 $g $(date -u +%s)"
    bash p1/side.sh python -u p1/precision_fit.py cache "$g"
    CUDA_VISIBLE_DEVICES="" nice -n 12 python -u p1/precision_fit.py check "$g"
done
for g in B D;do
    bash p1/side.sh python -u p1/precision_fit.py fit "$g"
    bash p1/side.sh python -u p1/precision_fit.py score "$g"
    CUDA_VISIBLE_DEVICES="" nice -n 10 python -u p1/precision_fit.py replay "$g"
    echo "VERIFIED FP32 $g $(date -u +%s)"
done
