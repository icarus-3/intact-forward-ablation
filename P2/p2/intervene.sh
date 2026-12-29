#!/usr/bin/env bash
# Fixed jobs only. No scheduler and no live rollout to any hardware.
set -euo pipefail
cd "$(dirname "$0")/.."
export P2_PORTABLE=1
phase=$1
tag=${2:-act_img_rel64}
kind=${3:-all}
case "$tag" in act_img_rel64|extra_clean|extra_recovery) ;;*)exit 2;;esac
case "$kind" in all|clean|move|bump|slip) ;;*)exit 2;;esac
mkdir -p .cache/p2/intervention
exec 8>".cache/p2/intervention/${phase}_${tag}_${kind}.lock"
flock 8
run_sim() {
 python -I "$BASE2/p2/local_slot.py" nice -n 10 python -m recovery "$@"
}
case "$phase" in
 scenes)
  source p2/env.sh sim
  run_sim train act_img_rel64 --plan
  run_sim test act_img_rel64 --plan
  ;;
 collect)
  test "$tag" = act_img_rel64
  test -s results/p2/recovery/scenes_train.json
  source p2/env.sh sim
  kinds=(move bump slip)
  if [[ "$kind" != all ]];then kinds=("$kind"); fi
  for k in "${kinds[@]}";do
   [[ "$k" != clean ]]
   for i in 0 6 12 18;do
    if [[ -d "$BASE2/results/p2/recovery/train/$tag/$k" ]];then
     count=$(grep -sh '"correction": true' "$BASE2"/results/p2/recovery/train/"$tag"/"$k"/[0-9]*.json |wc -l || true)
     if ((count>=12));then break;fi
    fi
    run_sim train "$tag" --teacher --kind "$k" --start "$i" --stop "$((i+6))"
   done
  done
  ;;
 fit)
  source p2/env.sh train
  if [[ ! -f data/p2/corrected/data.json ]]; then
   python -m aggregate
  fi
  python -m check_corrections
  python -m extra clean
  python -m extra mix
  ;;
 test)
  test -s results/p2/recovery/scenes_test.json
  source p2/env.sh sim
  kinds=(clean move bump slip)
  if [[ "$kind" != all ]];then kinds=("$kind");fi
  for k in "${kinds[@]}";do
   for i in 0 6 12;do
    run_sim test "$tag" --kind "$k" --start "$i" --stop "$((i+6))"
   done
  done
  ;;
 *)echo 'Usage: bash p2/intervene.sh {scenes|collect|fit|test} [tag] [all|clean|move|bump|slip]' >&2;exit 2;;
esac
