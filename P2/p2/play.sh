#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
tag=$1;seed=$2;split=$3;workers=${4:-4}
case $split in dev) n=8;;test) n=50;;held) n=10;;fixture)n=1;;training)n=4;;*)exit 2;;esac
[[ "$tag" =~ ^[a-zA-Z0-9_]+$ && "$seed" =~ ^[0-9]+$ && "$workers" =~ ^[1-9][0-9]*$ ]]
mkdir -p .cache/p2/evaluation
exec 9>".cache/p2/evaluation/${tag}_${seed}_${split}.lock"
flock 9
source p2/env.sh sim
if [[ "$split" == test && -s "$BASE2/results/p2/fit/$tag/$seed/audit_test.json" ]];then
  python -m resume_eval "$tag" "$seed"
  exit 0
fi
play_shard() {
  local lo=$1
  local stride=$workers
  for ((a=lo; a<n; a+=6*stride));do
    b=$((a+6*stride)); if ((b>n));then b=$n;fi
    python -I "$BASE2/p2/local_slot.py" nice -n 10 python -m evaluate "$tag" "$seed" "$split" --lo "$a" --hi "$b" --stride "$stride" || return $?
  done
}
children=()
for ((w=0;w<workers && w<n;w++));do play_shard "$w" & children+=("$!");done
rc=0;for child in "${children[@]}";do wait "$child" || rc=1;done
if ((rc));then exit "$rc";fi
if [[ "$split" == test || "$split" == held ]];then
  python -I "$BASE2/p2/local_slot.py" nice -n 9 python -m evaluate "$tag" "$seed" "$split" --audit
fi
echo "CHECKED $tag $seed $split"
