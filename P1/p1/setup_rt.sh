#!/usr/bin/env bash
# Recreate the two clean RoboTwin tasks on Linux x86_64. Run in a fresh P1 bundle.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-install}" in install|--check) ;; *) echo "Use bash p1/setup_rt.sh [--check]" >&2;exit 2;; esac
rev=11702113eb0ef07d57222e2de88770d020b925c5
test -s results/p1/runtime/robotwin.json
if [ "${1:-install}" = install ]; then
    for command in uv git curl; do command -v "$command" >/dev/null;done
    [[ -x .venv/bin/python ]] || bash p0/prepare.sh --inference
    mkdir -p robot
    if [ ! -d robot/RoboTwin ]; then
        git clone --no-checkout https://github.com/RoboTwin-Platform/RoboTwin.git robot/RoboTwin
        git -C robot/RoboTwin checkout --detach "$rev"
    fi
    test "$(git -C robot/RoboTwin rev-parse HEAD)" = "$rev"
    git -C robot/RoboTwin diff --quiet HEAD
    [[ -x robot/.venv/bin/python ]] || uv venv --python "$PWD/.venv/bin/python" robot/.venv
    py="$PWD/robot/.venv/bin/python"
    "$py" -c 'import sys; assert sys.version_info[:2]==(3,10)'
    uv pip install --python "$py" --no-deps -r results/p1/runtime/rt-base.txt
    # The two cv2 distributions overlap. Reinstall the active binaries last.
    uv pip install --python "$py" --reinstall-package opencv-python --no-deps opencv-python==4.11.0.86
    if [ ! -d robot/render3/sapien ];then
        uv pip install --python "$py" --target robot/render3 --no-deps sapien==3.0.3
    fi
    printf '%s\n' "$PWD/.venv/lib/python3.10/site-packages" >robot/.venv/lib/python3.10/site-packages/zz_p0.pth
    (
        cd robot
        "$py" ../p1/assets.py embodiments.zip dataset/adjust_bottle/demo_clean.zip dataset/grab_roller/demo_clean.zip
        "$py" ../p1/objects.py
    )
fi
test "$(git -C robot/RoboTwin rev-parse HEAD)" = "$rev"
git -C robot/RoboTwin diff --quiet HEAD
source p1/rt_env.sh
test -s "$VK_ICD_FILENAMES" && test -s "$__EGL_VENDOR_LIBRARY_FILENAMES" || {
    echo "Missing Mesa Lavapipe or EGL. See README-P1.md" >&2; exit 1
}
python - <<'PY'
from runtime import ROOT, OUT, digest, versions
import json, cv2, torch, sapien
ref=json.loads((OUT/'robotwin.json').read_text())
libs=dict(ref['packages'])
assert libs.pop('cv2_active')==cv2.__version__
assert versions(libs.keys())==libs
assert str(ROOT/'robot/render3') in sapien.__file__
for name, expected in ref['hashes'].items():
    assert digest(ROOT/'robot'/name)==expected, name
print('Verified',len(ref['hashes']),'RoboTwin sources, assets and demonstration files',libs['sapien'],cv2.__version__,torch.__version__)
PY
