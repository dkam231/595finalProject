#!/bin/bash -l
#SBATCH --job-name=595-baseline
#SBATCH --account=cse595f26_class
#SBATCH --partition=gpu
#SBATCH --qos=class
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:v100:1
#SBATCH --time=1-00:00:00
#SBATCH --output=artifacts/logs/%x-%j.out
#SBATCH --error=artifacts/logs/%x-%j.err

# Submit manually from the project directory:
#   mkdir -p artifacts/logs
#   sbatch baseline.slurm
# Defaults: all three models, all selected questions, a NEW numbered run.
# Local config enables Qwen thinking and requires full GPU layer offload.
# Small validation run: sbatch baseline.slurm --model qwen --limit 10
# Resume only a run created with this version: sbatch baseline.slurm --resume run_NNNN
# Slurm resource overrides go BEFORE the filename, e.g. sbatch --time=04:00:00 baseline.slurm
set -euo pipefail

export FINANCIAL_PROJECT=/path/to/595finalProject
export BASELINE_PYTHON="${BASELINE_PYTHON:-$HOME/.conda/envs/finalProject/bin/python}"
export CUDA_MODULE="${CUDA_MODULE-cuda/12.8.2}"
[[ -x "$BASELINE_PYTHON" ]] || { printf 'Missing project Python: %s\n' "$BASELINE_PYTHON" >&2; exit 2; }
cd -- "$FINANCIAL_PROJECT"

# train.sh owns run numbering, the lock, config snapshot, logs, GPU checks,
# per-model baseline generation, evaluation/reporting, and backend cleanup.
exec bash "$FINANCIAL_PROJECT/train.sh" "$@"
