#!/usr/bin/env bash
# Labelled supplementary experiment only. Never selects or changes the primary direct controller.
set -euo pipefail
cd "$(dirname "$0")/.."
task=$1; phase=$2; shift 2
[[ "$task" == adjust_bottle || "$task" == grab_roller ]]
[[ "$phase" == train || "$phase" == reference || "$phase" == residual ]]
lock=results/p1/robotwin/$task/selection.json
test -s "$lock"
sha256sum "$lock"
src=results/p1/robotwin/guided/$task
if [ "$phase" = train ];then
    source p0/env.sh
    export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
    python p1/rt_prior_data.py "$task" --check
    if [ "$#" = 0 ];then set -- 3072 3073 3074;fi
    for seed in "$@";do
        [[ $seed =~ ^307[234]$ ]]
        for g in B D; do
            bash p1/side.sh python p1/rt_guided_fit.py "$task" "$seed" "$g"
        done
    done
else
    if [ "$phase" = reference ];then
        set -- 0000
    elif [ "$#" = 0 ];then
        set -- 3072 3073 3074
    fi
    for seed in "$@";do
        if [ "$phase" = reference ];then
            cells=0000P
        else
            [[ $seed =~ ^307[234]$ ]]
            cells=${seed}B,${seed}D
            until test -s "$src/residual/$seed/D/fit.json";do sleep 20;done
        fi
        (
          source p1/rt_env.sh
          for ((i=0;i<50;i+=5));do
              nice -n 9 python -m rt_guided_roll "$task" "$phase" "$cells" test --lo "$i" --hi "$((i+5))"
          done
          nice -n 9 python -m rt_guided_roll "$task" "$phase" "$cells" test --audit
        )
        echo "COMPLETE $task $cells $phase $(date -u +%s)"
    done
fi
