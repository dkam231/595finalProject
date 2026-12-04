#!/usr/bin/env bash
#SBATCH --account=cse595f26_class
#SBATCH --job-name=595-router
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=artifacts/logs/%x-%j.out
#SBATCH --error=artifacts/logs/%x-%j.err

set -euo pipefail

usage() {
    cat <<'HELP'
Usage: sbatch [slurm flags] train_router.sh [train_router.py options]
       bash train_router.sh [train_router.py options]

Trains the prompt router and writes artifacts/router/ (weights, oof predictions, metrics).
Before the first sbatch submission run: mkdir -p artifacts/logs

Defaults:
  --qa        data/raw/QA.json, else ollama_pipeline/data/QA.json
  Python      $ROUTER_PYTHON, else .venv/bin/python, else python3
  Threads     $ROUTER_THREADS, else Slurm's --cpus-per-task, else 2 (BLAS threads are capped:
              uncapped BLAS on a shared node starts ~100 threads and runs many times slower)

Options for train_router.py:
  --qa PATH  --out DIR  --seed N  --test-size F  --source-recall F
  --type-min-confidence F  --no-joblib
HELP
}
for arg in "$@"; do [[ "$arg" == "-h" || "$arg" == "--help" ]] && { usage; exit 0; }; done

if [[ -n "${FINANCIAL_PROJECT:-}" ]]; then
    project=$FINANCIAL_PROJECT
elif [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "$SLURM_SUBMIT_DIR/scripts/train_router.py" ]]; then
    project=$SLURM_SUBMIT_DIR
else
    project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
fi
cd -- "$project"
[[ -f scripts/train_router.py ]] || { echo "Cannot find scripts/train_router.py in $project" >&2; exit 2; }

python_bin=${ROUTER_PYTHON:-}
if [[ -z "$python_bin" ]]; then
    if [[ -x .venv/bin/python ]]; then python_bin=.venv/bin/python; else python_bin=python3; fi
fi
"$python_bin" -c "import sklearn, scipy, numpy" 2>/dev/null ||
    { echo "$python_bin lacks scikit-learn/scipy/numpy. Install: $python_bin -m pip install -r requirements.txt" >&2; exit 2; }

args=("$@")
if [[ " ${args[*]-} " != *" --qa "* && " ${args[*]-} " != *" --qa="* ]]; then
    if [[ -f data/raw/QA.json ]]; then
        args=(--qa data/raw/QA.json "${args[@]}")
    elif [[ -f ollama_pipeline/data/QA.json ]]; then
        args=(--qa ollama_pipeline/data/QA.json "${args[@]}")
    else
        echo "No QA.json in data/raw/ or ollama_pipeline/data/; pass --qa PATH" >&2; exit 2
    fi
fi

prefix=()
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    threads=${ROUTER_THREADS:-${SLURM_CPUS_PER_TASK:-2}}
else
    threads=${ROUTER_THREADS:-2}
    prefix=(nice -n 10)
    echo "Not in a Slurm job: running with $threads threads at low priority. Prefer: sbatch train_router.sh"
fi
export OMP_NUM_THREADS=$threads OPENBLAS_NUM_THREADS=$threads MKL_NUM_THREADS=$threads
export NUMEXPR_NUM_THREADS=$threads VECLIB_MAXIMUM_THREADS=$threads PYTHONUNBUFFERED=1

mkdir -p artifacts/logs
log=artifacts/logs/router-$(date +%Y%m%d-%H%M%S)${SLURM_JOB_ID:+-$SLURM_JOB_ID}.log
echo "Project: $project | Python: $python_bin | Threads: $threads | Log: $log"
echo "Command: $python_bin -W ignore scripts/train_router.py ${args[*]}"
start=$SECONDS
set +e
"${prefix[@]}" "$python_bin" -W ignore scripts/train_router.py "${args[@]}" 2>&1 | tee "$log"
status=${PIPESTATUS[0]}
set -e
echo "Finished with exit code $status in $(( (SECONDS - start) / 60 ))m $(( (SECONDS - start) % 60 ))s" | tee -a "$log"
exit "$status"
