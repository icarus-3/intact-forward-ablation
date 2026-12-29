#!/usr/bin/env bash
# Run only after the corresponding main evaluation. The CPU renderer, sensors, physics and policy are identical.
set -euo pipefail
cd "$(dirname "$0")/.."
task=$1
[[ "$task" == grab_roller || "$task" == adjust_bottle ]]
source p1/rt_env.sh
if [[ ${2:-} == fixture ]];then
    nice -n 10 python -m rt_still "$task" 3072 --fixture
    nice -n 10 python -m rt_still "$task" 3072 --fixture --audit
    exit
fi
for seed in 3072 3073 3074;do
    for group in B D;do
        test -s "$ROOT/results/p1/robotwin/$task/clean/$seed/$group/audit_test.json"
    done
    for ((i=0;i<50;i+=5));do
        nice -n 10 python -m rt_still "$task" "$seed" --lo "$i" --hi "$((i+5))"
    done
    nice -n 10 python -m rt_still "$task" "$seed" --audit
    echo "COMPLETE $task still $seed $(date -u +%s)"
done
