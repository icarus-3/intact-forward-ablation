#!/usr/bin/env bash
# Reproduce the direct and assisted runs on the originally locked scenes. Use a fresh workspace.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ ! -e SHA256SUMS && ! -e results/p1/summary/robotwin/adjust_bottle_clean_test.json ]] || {
    echo 'Use bash p1/fresh.sh NEW_DIRECTORY and run this script there.' >&2;exit 1
}
bash p1/setup_rt.sh
source p0/env.sh
for task in adjust_bottle grab_roller;do
    folder=results/p1/robotwin/$task
    test -s "$folder/selection.json"
    variants=(pilot)
    if test -d "$folder/pilotabs";then variants+=(pilotabs);fi
    python p1/rt_select.py "$task" "${variants[@]}"
    python p1/rt_prior_data.py "$task"
    (
        source p1/rt_env.sh
        python -m rt_guided_roll "$task" reference 0000P dev
        python -m rt_guided_roll "$task" reference 0000P dev --audit
    )
    bash p1/rt_primary.sh "$task"
    bash p1/rt_formal.sh "$task" test
    bash p1/rt_guided.sh "$task" train
    bash p1/rt_guided.sh "$task" reference
    bash p1/rt_guided.sh "$task" residual
    for test in held approach pinch;do bash p1/rt_formal.sh "$task" "$test";done
    bash p1/rt_still.sh "$task"
done
bash p1/recount.sh robot
