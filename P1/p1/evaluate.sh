#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source p0/env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mode=$1;shift
for cell in "$@";do
    [[ "$cell" =~ ^307[234][A-H]$ ]]
    seed=${cell:0:4}
    group=${cell:4}
    if [[ -n "${TESTS:-}" ]];then
        read -r -a tests <<< "$TESTS"
    elif [[ "$group" =~ [BDE] ]];then
        tests=(novel cold far)
    else
        tests=(novel)
    fi
    echo "Checking $mode $cell ${tests[*]} $(date -u +%s)"
    if [[ "$mode" == joint ]];then
        until [[ -f runs/p1/$seed/$group/COMPLETE.json ]];do
            sleep 15
        done
    fi
    if [[ "$mode" == frozen* ]];then
        until [[ -f "results/p1/$mode/$seed/$group/train/frozen.json" ]];do
            sleep 10
        done
    fi
    if [[ "${ONLYREPLAY:-no}" != yes ]];then
        python p1/assess.py "$seed" "$group" "${tests[@]}" --mode "$mode"
    fi
    CUDA_VISIBLE_DEVICES="" nice -n 9 python p1/assess.py "$seed" "$group" "${tests[@]}" --mode "$mode" --replay
    echo "Verified $mode $cell ${tests[*]} $(date -u +%s)"
done
