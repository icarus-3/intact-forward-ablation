#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source p0/env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
if [ "$#" = 0 ]; then set -- 3072B 3072D 3072E 3073B 3073D 3073E 3074E 3074D 3074B; fi
for cell in "$@";do
    [[ $cell =~ ^307[234][BDE]$ ]]
    seed=$(echo "$cell"|cut -c1-4)
    g=$(echo "$cell"|cut -c5)
    if [[ "$seed" != "3072" ]]; then
        until [ -s "results/p1/$seed/$g/train/training.json" ];do sleep 40;done
    fi
    if [[ ! -s "results/p1/readout/$seed/$g/intent.json" ]]; then
        bash p1/side.sh python p1/measure_z.py "$cell"
    fi
done
