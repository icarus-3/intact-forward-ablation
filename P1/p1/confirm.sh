#!/usr/bin/env bash
# Recompose all policies and generate matched PushT examples at full simulator resolution.
set -euo pipefail
cd "$(dirname "$0")/.."
source p0/env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
if [[ "$#" == 0 ]];then set -- 3072 3073 3074;fi
for s in "$@";do
    [[ "$s" =~ ^307[234]$ ]]
    d=results/p1
    native="$d/$s"
    if [[ "$s" = 3072 ]];then native="$d/baseline/$s";fi
    declare -a todo=("$native/E/traces/far.json")
    for group in "$d/frozen/$s/B" "$d/frozen/$s/D" "$native/B" "$native/D" "$d/transfer/$s/BD" "$d/transfer/$s/DB" "$d/transfer/$s/BD_lin" "$d/transfer/$s/DB_lin";do
        for test in novel cold far standard short elbow;do todo+=("$group/traces/$test.json");done
    done
    for f in "${todo[@]}";do
        until [ -s "$f" ];do sleep 45;done
    done
    echo "READY $s $(date -u +%s)"
    bash p1/side.sh python p1/witness.py "$s" --frozen
    CUDA_VISIBLE_DEVICES="" nice -n 12 python p1/show_push.py --seeds "$s"
    echo "READY media $s $(date -u +%s)"
done
