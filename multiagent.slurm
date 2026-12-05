#!/bin/bash -l
#SBATCH --job-name=595-multiagent
#SBATCH --account=cse595f26_class
#SBATCH --partition=spgpu
#SBATCH --qos=class
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=artifacts/logs/%x-%j.out
#SBATCH --error=artifacts/logs/%x-%j.err

# From the project directory: mkdir -p artifacts/logs, then sbatch multiagent.slurm.
# Defaults: A40, all three models and questions, lexical retrieval, 32K context.
# Small validation run: sbatch multiagent.slurm --limit 10
# Run one model per task: sbatch --array=0-2%1 multiagent.slurm
# Continue a C3 run: sbatch multiagent.slurm --resume run_NNNN
set -euo pipefail

export FINANCIAL_PROJECT="${FINANCIAL_PROJECT:-$PWD}"
export FINANCIAL_SYSTEM=multiagent
export FINANCIAL_CONTEXT_SIZE=32768
export FINANCIAL_MAX_NEW_TOKENS=auto
export FINANCIAL_RETRIEVAL_MODE=lexical
export BASELINE_PYTHON="${BASELINE_PYTHON:-$HOME/.conda/envs/finalProject/bin/python}"
export CUDA_MODULE="${CUDA_MODULE-cuda/12.8.2}"
[[ -x "$BASELINE_PYTHON" ]] || { printf 'Missing project Python: %s\n' "$BASELINE_PYTHON" >&2; exit 2; }
cd -- "$FINANCIAL_PROJECT"

exec bash "$FINANCIAL_PROJECT/train.sh" "$@"
