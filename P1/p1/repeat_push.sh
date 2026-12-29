#!/usr/bin/env bash
# Reference sequential recipe. Match the original training budgets and share the archived 3072 weights.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ ! -e SHA256SUMS && ! -e results/p1/summary/push.json ]] || {
    echo 'Use bash p1/fresh.sh NEW_DIRECTORY and run this script there.' >&2;exit 1
}
if [ ! -s hf/datasets/pusht_expert_train.h5 ];then
    bash p0/prepare.sh
elif [ ! -x .venv/bin/python ];then
    bash p0/prepare.sh --inference
fi
source p0/env.sh
if [ ! -s grouped/train.h5 ];then python p0/group_split.py;fi
cmp grouped/episodes.json results/a8/protocol/episodes.json
bash p1/evaluate.sh baseline 3072B 3072D 3072E 3072A 3072C 3072F 3072G 3072H
first=(3073B 3073D 3073E 3074E 3074D 3074B)
later=(3073C 3074C 3074A 3073A 3073G 3074G 3074H 3073H 3073F 3074F)
bash p1/train.sh "${first[@]}"
bash p1/evaluate.sh joint "${first[@]}"
python p1/align_frames.py
for s in 3072 3073 3074;do
    bash p1/exchange.sh "$s"
done
bash p1/self_map.sh
python p1/measure_z.py prepare
bash p1/readouts.sh
CUDA_VISIBLE_DEVICES="" python p1/frozen.py --check
bash p1/cache.sh 3072B 3072D 3073D 3073B 3074B 3074D
bash p1/cache_review.sh
bash p1/refit.sh
bash p1/confirm.sh
bash p1/precision_pair.sh
bash p1/precision_more.sh 3073
bash p1/precision_more.sh 3074
bash p1/train.sh "${later[@]}"
bash p1/evaluate.sh joint "${later[@]}"
bash p1/recount.sh push
