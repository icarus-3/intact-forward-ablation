#!/usr/bin/env bash
# Finite set of autonomous evaluations, each followed by an independent replay.
set -euo pipefail
cd "$(dirname "$0")/.."
task=$1
mode=$2
shift 2
[[ "$task" == adjust_bottle || "$task" == grab_roller ]]
[[ "$mode" == test || "$mode" == approach || "$mode" == pinch || "$mode" == held ]]
if [ "$#" = 0 ];then set -- 3072 3073 3074;fi
lock=results/p1/robotwin/$task/selection.json
test -s "$lock"
sha256sum "$lock"
for seed in "$@"; do
    [[ $seed =~ ^307[234]$ ]]
    cells=${seed}B,${seed}D
    for group in B D;do
        until [[ -s results/p1/robotwin/$task/clean/$seed/$group/fit.json ]];do sleep 15;done
    done
    echo "START $task $cells $mode $(date -u +%s)"
    bash p1/rt_play.sh "$task" clean "$cells" "$mode"
    (
        source p1/rt_env.sh
        nice -n 8 python -m rt_audit "$task" clean "$cells" "$mode"
        if [[ "$mode" == test ]];then
            nice -n 8 python -m rt_teacher "$task" clean "$cells"
        fi
    )
    echo "COMPLETE $task $cells $mode $(date -u +%s)"
done
