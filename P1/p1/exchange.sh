#!/usr/bin/env bash
# One seed, six fixed conditions. No parameter training. Run after native B and D exist.
set -euo pipefail
cd "$(dirname "$0")/.."
source p0/env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
seed=$1;shift
[[ "$seed" =~ ^307[234]$ ]]
if [ "$#" -eq 0 ];then
    set -- BB DD BD DB fit BD_lin DB_lin
fi
for pair in "$@";do
   echo "BEGIN exchange $seed $pair $(date -u +%s)"
   if [ "$pair" = fit ];then
       test -f results/p1/transfer/split.json
       python p1/exchange.py "$seed" fit
   else
       python p1/exchange.py "$seed" "$pair"
       CUDA_VISIBLE_DEVICES="" nice -n 9 python p1/exchange.py "$seed" "$pair" --replay
   fi
   echo "VERIFIED exchange $seed $pair $(date -u +%s)"
done
