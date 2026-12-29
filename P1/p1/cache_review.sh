#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source p0/env.sh
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
if [[ $# == 0 ]];then set -- 3072B 3072D 3073D 3073B 3074B 3074D;fi
for c in "$@";do
    [[ "$c" =~ ^307[234][BD]$ ]]
    until [[ -s .cache/p1/cls/$c.json && -s results/p1/transfer/${c:0:4}/alignment/fit.json ]]; do sleep 45;done
    nice -n 14 python p1/cache_review.py run "$c"
done
