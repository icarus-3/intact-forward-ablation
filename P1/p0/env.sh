# Source this from any directory in the WSL experiment.
export P0="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$P0" || return 1
export PATH="$P0/.venv/bin:$PATH" VIRTUAL_ENV="$P0/.venv"
export WANDB_MODE=disabled HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=4
export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0
export INTACT_HDF5_STRIDED_READ=1 INTACT_SKIP_UNUSED_PATCH_MEAN=1
export TORCHINDUCTOR_CACHE_DIR="$P0/.cache/inductor" TRITON_CACHE_DIR="$P0/.cache/triton" MPLCONFIGDIR="$P0/.cache/matplotlib"
export TORCHINDUCTOR_COMPILE_THREADS=4
export P0_CELL=INTACT_PUSHT_S3072
export P0_OFFICIAL="$P0/hf/checkpoints/intact/single_task/seed3072/pusht"
mkdir -p logs runs results
ulimit -c 0
