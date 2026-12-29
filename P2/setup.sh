#!/usr/bin/env bash
# Source-based Linux setup for the public release. Run in a clean training clone.
set -euo pipefail
cd "$(dirname "$0")"
[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || { echo "Use Linux x86-64.";exit 1; }
case "${1:-train}" in
    train) env=.venv; ver=3.12; spec=env312; channel=cu128 ;;
    sim) env=robot/.venv; ver=3.10; spec=env310; channel=cpu ;;
    *) echo 'Usage: bash P2/setup.sh train|sim'; exit 2 ;;
esac
test -f "results/p2/$spec.txt" || { echo 'First run python3 fetch.py train';exit 1; }
test -x "$env/bin/python" || uv venv --python "$ver" "$env"
py="$PWD/$env/bin/python"
uv pip install --python "$py" --index-url "https://download.pytorch.org/whl/$channel" torch==2.9.1 torchvision==0.24.1
mkdir -p .cache
grep -Ev '^(torch==|torchvision==|nvidia-|triton==)' "results/p2/$spec.txt" > ".cache/$spec.txt"
uv pip install --python "$py" --no-deps -r ".cache/$spec.txt"
"$py" vendor.py
if [[ $channel == cu128 ]];then
    "$py" -c 'import cv2,torch,torchvision,transformers,hydra; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.__version__,torch.cuda.get_device_name(0))'
    exit
fi
uv pip install --python "$py" --reinstall-package opencv-python --no-deps opencv-python==4.11.0.86
test -s /usr/share/vulkan/icd.d/lvp_icd.json && test -s /usr/share/glvnd/egl_vendor.d/50_mesa.json || { echo "Install Mesa Lavapipe and EGL first."; exit 1; }
rev=11702113eb0ef07d57222e2de88770d020b925c5
cd robot
if [[ ! -d upstream/.git ]];then
    git clone --no-checkout https://github.com/RoboTwin-Platform/RoboTwin.git upstream
fi
git -C upstream archive "$rev" envs env_cfg data/decode_image_bit.py | tar -xf - -C RoboTwin
"$py" ../../P1/p1/assets.py embodiments.zip dataset/grab_roller/demo_clean.zip
"$py" ../../P1/p1/objects.py
"$py" -c 'import torch,cv2,sapien,mplib; print(torch.__version__,cv2.__version__,sapien.__version__)'
