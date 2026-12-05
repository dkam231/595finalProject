#!/bin/bash -l
#SBATCH --job-name=595-baseline
#SBATCH --account=eecs542f26s001_class
#SBATCH --partition=spgpu
#SBATCH --qos=class
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=artifacts/logs/%x-%j.out
#SBATCH --error=artifacts/logs/%x-%j.err

# Submit manually from the project directory:
#   mkdir -p artifacts/logs
#   sbatch baseline.slurm
# Defaults: A40, all three models and questions, lexical retrieval, 32K context.
# Local config enables Qwen thinking and requires full GPU layer offload.
# Small validation run: sbatch baseline.slurm --model qwen --limit 10
# Run one model per task: sbatch --array=0-2%1 baseline.slurm
# Resume only a run created with this version: sbatch baseline.slurm --resume run_NNNN
# Slurm resource overrides go before the filename, e.g. sbatch --time=01:00:00 baseline.slurm
set -euo pipefail

export FINANCIAL_PROJECT="${FINANCIAL_PROJECT:-$PWD}"
export FINANCIAL_SYSTEM=baseline
export FINANCIAL_CONTEXT_SIZE=32768
export FINANCIAL_MAX_NEW_TOKENS=auto
export FINANCIAL_RETRIEVAL_MODE=lexical
export BASELINE_PYTHON="${BASELINE_PYTHON:-$HOME/.conda/envs/finalProject/bin/python}"
export CUDA_MODULE="${CUDA_MODULE-cuda/12.8.2}"
[[ -x "$BASELINE_PYTHON" ]] || { printf 'Missing project Python: %s\n' "$BASELINE_PYTHON" >&2; exit 2; }
cd -- "$FINANCIAL_PROJECT"

# train.sh owns run numbering, the lock, config snapshot, logs, GPU checks,
# per-model baseline generation, evaluation/reporting, and backend cleanup.
exec bash "$FINANCIAL_PROJECT/train.sh" "$@"
