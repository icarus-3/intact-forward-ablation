#!/usr/bin/env bash
# Recompute the tables from raw, paired evidence. No GPU, downloads or robot simulator.
set -euo pipefail
cd "$(dirname "$0")/.."
part=${1:-all}
case "$part" in push|robot|all) ;; *) echo 'Use all, push or robot' >&2;exit 2;;esac
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=2 OMP_NUM_THREADS=1
python -c 'import numpy,sys; assert __debug__ and sys.version_info[:2] >= (3,10)'
if [ "$part" != robot ];then
    python p1/p0_anchor.py
    python p1/metrics.py
    python p1/same_cases.py
    python p1/training_table.py
    if [[ -f results/p1/runtime/restart-3073A.json ]];then python p1/restart_check.py;fi
    python p1/cache_review.py check
    python p1/precision_check.py
    python p1/check_witness.py
    python p1/self_map.py check
    python p1/progress.py
    python p1/commands.py
    python p1/analyze_z.py
    python p1/map_readout.py
fi
if [ "$part" != push ];then
    python p1/rt_history.py
    guided=()
    for task in adjust_bottle grab_roller;do
        base=results/p1/robotwin
        d=$base/$task
        test -s "$d/selection.json"
        variants=(pilot)
        if test -e "$d/pilotabs";then variants+=(pilotabs);fi
        for name in "${variants[@]}";do
            python p1/rt_tables.py "$task" "$name" dev --seeds 4002
        done
        python p1/rt_select.py "$task" "${variants[@]}"
        python p1/rt_tables.py "$task" clean test
        python p1/rt_teacher_tables.py "$task" clean
        python p1/rt_flow.py "$task"
        if test -s "$base/still/$task/3074/D/audit_test.json";then
            python p1/rt_still_tables.py "$task"
        fi
        for split in held approach pinch;do
            if [ -d "$d/clean/3072/B/runs/$split" ];then python p1/rt_tables.py "$task" clean "$split";fi
        done
        if [ -d "$d/clean/3072/B/runs/held" ];then python p1/rt_prefix_check.py "$task";fi
        aux="$base/guided/$task"
        if [[ -s "$aux/reference/0000/P/audit_dev.json" ]];then
            python p1/rt_guided_tables.py "$task" dev --reference-only
        fi
        if test -e "$aux/residual";then
            python p1/rt_guided_tables.py "$task" test
            guided+=("$task")
        fi
    done
    python p1/show_robot.py --guided "${guided[@]}"
fi
if [ "$part" = all ]; then
    python p1/quick_tables.py
    python p1/check_tables.py
    python p1report/build.py INTACT-P1-checked.html --decode
    python p1report/brief.py INTACT-P1-checked-brief.html
fi
