#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source p0/env.sh
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 CUDA_VISIBLE_DEVICES="" OMP_WAIT_POLICY=ACTIVE
for cell in "$@";do
    seed=${cell:0:4};group=${cell:4}
    if [[ "$seed" != "3072" ]];then
        until [[ -f results/p1/$seed/$group/train/training.json ]];do sleep 45;done
    fi
    echo "Encode $cell $(date -u +%s)"
    nice -n 10 taskset -c 0,2,4,6,8,10,12,14 python p1/frozen_cache.py "$seed" "$group"
done
