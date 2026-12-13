#!/bin/bash -l
#SBATCH --job-name=595-routing-full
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
#SBATCH --output=artifacts/logs/%x-%A_%a.out
#SBATCH --error=artifacts/logs/%x-%A_%a.err

set -euo pipefail

: "${FULL_RUN_ROOT:?Provide the absolute path to the frozen run directory}"
: "${SLURM_ARRAY_TASK_ID:?Select array task 0 (Qwen), 1 (Phi), or 2 (Llama)}"
export FINANCIAL_PROJECT="$FULL_RUN_ROOT/source"
export FINANCIAL_SYSTEM="${FINANCIAL_SYSTEM:-all}"  # baseline for a C1-only pilot
export BASELINE_PYTHON="${BASELINE_PYTHON:-$HOME/.conda/envs/finalProject/bin/python}"
unset FINANCIAL_CONTEXT_SIZE FINANCIAL_MAX_NEW_TOKENS FINANCIAL_RETRIEVAL_MODE

# Optional RUN_LIMIT=N runs only the first N records (pilots); unset runs every record.
exec bash "$FINANCIAL_PROJECT/train.sh" --config "$FINANCIAL_PROJECT/config.yaml" \
    --output "$FULL_RUN_ROOT" --skip-prepare --retry-errors ${RUN_LIMIT:+--limit "$RUN_LIMIT"}
