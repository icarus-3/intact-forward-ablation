# Run from the root experiment folder, after sourcing p0/env.sh.
export A8_CACHE="${A8_CACHE:-/dev/shm/intact-p0-20261224/a8}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p "$A8_CACHE" results/a8/protocol
