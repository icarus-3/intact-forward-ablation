#!/usr/bin/env bash
# A finite B/D pair. Run from the experiment root. Each parameter choice is shared by B and D.
set -euo pipefail
cd "$(dirname "$0")/.."
source p0/env.sh
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
task=$1; exp=$2; seed=$3; kind=$4; batch=$5; steps=$6
[[ "$task" == adjust_bottle || "$task" == grab_roller ]]
[[ "$exp" =~ ^[a-zA-Z0-9_]+$ && "$seed" =~ ^(307[234]|4002)$ ]]
[[ "$kind" == absolute || "$kind" == relative ]]
for group in B D; do
    bash p1/side.sh python p1/rt_joint.py "$task" "$seed" "$group" --exp "$exp" --kind "$kind" --batch "$batch" --steps "$steps" --cap 0.094
done
