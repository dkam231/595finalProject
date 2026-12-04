#!/usr/bin/env bash
#SBATCH --job-name=595-benchmark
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
#SBATCH --mail-type=BEGIN,END,FAIL

set -euo pipefail

export FINANCIAL_PROJECT="${FINANCIAL_PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export FINANCIAL_SYSTEM="${FINANCIAL_SYSTEM:-baseline}"
export FINANCIAL_CONTEXT_SIZE=32768
export FINANCIAL_MAX_NEW_TOKENS=auto
export FINANCIAL_RETRIEVAL_MODE=lexical
export BASELINE_PYTHON="${BASELINE_PYTHON:-$FINANCIAL_PROJECT/.venv/bin/python}"
export LLAMA_SERVER="${LLAMA_SERVER:-$HOME/.local/src/llama.cpp-b9148/build-a40/bin/llama-server}"
export CUDA_MODULE="${CUDA_MODULE-cuda/12.8.2}"
export LD_LIBRARY_PATH="/sw/pkgs/arc/gcc/13.2.0/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

cd -- "$FINANCIAL_PROJECT"
[[ -x "$BASELINE_PYTHON" ]] || { echo "Missing project Python: $BASELINE_PYTHON" >&2; exit 2; }
[[ -x "$LLAMA_SERVER" ]] || { echo "Missing llama-server: $LLAMA_SERVER (run scripts/build_llama_server.sh)" >&2; exit 2; }
exec bash "$FINANCIAL_PROJECT/train.sh" "$@"
