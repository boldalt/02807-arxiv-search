# Shared setup, sourced by every job script in hpc/. Submit jobs from the repo root.
set -euo pipefail
cd "${LS_SUBCWD:-$PWD}"                  # LSF starts the job where bsub was run
if [ ! -f pyproject.toml ]; then
    echo "submit from the repo root (no pyproject.toml in $PWD)" >&2
    exit 1
fi
export PATH="$HOME/.local/bin:$PATH"     # where the uv installer puts uv
source .venv/bin/activate                # made once by `uv sync` on the login node
export PYTHONUNBUFFERED=1
export KAGGLEHUB_CACHE="${KAGGLEHUB_CACHE:-$PWD/data/kagglehub}"   # keep the 1.9 GB download next to data/
# the same number of BLAS/OpenMP threads as cores reserved with -n
THREADS="${LSB_DJOB_NUMPROC:-8}"
export OMP_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
echo "job ${LSB_JOBID:-local} on $(hostname), $THREADS threads, $(lscpu 2>/dev/null | grep 'Model name' | sed 's/ \+/ /g')"
