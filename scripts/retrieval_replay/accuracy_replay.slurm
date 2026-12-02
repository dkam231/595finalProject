#!/bin/bash -l
#SBATCH --job-name=595-accuracy-replay
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:30:00
#SBATCH --output=artifacts/logs/%x-%j.out
#SBATCH --error=artifacts/logs/%x-%j.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit from the project root}"
source_run="${REPLAY_RUN:-artifacts/runs/focused-pilot-ph29Rt/run_0001}"
output="${REPLAY_OUTPUT:-artifacts/runs/accuracy-replay-596-${SLURM_JOB_ID:?Run in a Slurm allocation}}"
project_dir="${REPLAY_PROJECT:-$PWD}"
python_bin="${BASELINE_PYTHON:-$HOME/.conda/envs/finalProject/bin/python}"
test -f "$source_run/config.yaml"
test -x "$python_bin"
mkdir -p "$output"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
exec "$python_bin" "$project_dir/scripts/retrieval_replay/run_accuracy_replay.py" \
    --source-run "$source_run" --output "$output" --suite "${REPLAY_SUITE:-accuracy}"
