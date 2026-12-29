#!/usr/bin/env bash
# Recreate the pinned public source trees in a fresh P0 directory using Python 3.10 and uv.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-full}
case "$mode" in
    full) ;;
    --inference) [[ -s model/pusht/weights_epoch_1.pt && -s evidence/example.npz ]] || {
        echo "Run --inference in the unpacked experiment bundle." >&2
        exit 2
    };;
    *) echo "usage: bash p0/prepare.sh [--inference]" >&2; exit 2 ;;
esac
rev=193a50621ddfc47a5a5f07c5a93c700b2b22fefc
pre=dc19e23622091251d84ce31cf69b6f8c9e5c493c
if [[ ! -d SADL ]]; then
    git clone --no-checkout https://github.com/zju3dv/SADL.git SADL
    git -C SADL checkout --detach "$rev"
fi
sha256sum --quiet -c p0/SADL.sha256
if [[ "$mode" = full && ! -d SADL-dc19e23 ]]; then
    [[ -d SADL/.git ]] || { echo 'Copy the SADL-dc19e23 directory from the bundle.' >&2; exit 2; }
    if ! git -C SADL cat-file -e "$pre^{commit}" 2>/dev/null; then git -C SADL fetch origin "$pre"; fi
    mkdir -p SADL-dc19e23
    git -C SADL archive "$pre" -- eval evaluate.py src/model LICENSE NOTICE.md third_party | tar -x -C SADL-dc19e23
fi
if [[ "$mode" = full ]]; then sha256sum --quiet -c p0/SADL-dc19e23.sha256; fi
[[ -x .venv/bin/python ]] || uv venv --python 3.10 .venv
source p0/env.sh
uv pip install --python .venv/bin/python torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python -r p0/packages.txt
# Dependencies can also bring pygame-ce. Restore the exact renderer named in SADL/requirements.txt last.
uv pip install --python .venv/bin/python --reinstall-package pygame --no-deps pygame==2.6.1
uv pip check --python .venv/bin/python
if [[ "$mode" = --inference ]]; then
    python p0/predict.py --device cpu
    exit 0
fi
python -c "import torch,pygame; assert pygame.version.ver=='2.6.1' and torch.cuda.is_bf16_supported();print(torch.__version__,torch.cuda.get_device_name())"
(cd SADL && python -m pytest -q tests) | tee logs/pytest.log
python p0/fetch_ref.py
python p0/get_data.py | tee logs/download-win.log
