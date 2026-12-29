#!/usr/bin/env bash
# Use the same device and seed as the third full run. Keep the other loss weights fixed.
set -euo pipefail
source "$(dirname "$0")/env.sh"
seed=3074
base="INTACT_PUSHT_S$seed"
[[ -s "runs/$base/COMPLETE.json" ]]
bash p0/run_one.sh "$seed" off
python p0/check_train.py "$base-noSADL"
python p0/check_eval.py "$base-noSADL"
python - <<'PY'
from pathlib import Path
import json, numpy as np
p=Path('runs/INTACT_PUSHT_S3074')
q=Path('runs/INTACT_PUSHT_S3074-noSADL')
c1,c2=[json.loads((f/'contract.json').read_text()) for f in [p,q]]
assert [k for k in c1 if c1[k]!=c2[k]]==['sadl_weight']
for n in ['splits/pusht_train.npy','splits/pusht_val.npy','global_order.npy']:
 assert np.array_equal(np.load(p/n),np.load(q/n))
print("Verified same windows and order, only SADL weight changed.")
PY
