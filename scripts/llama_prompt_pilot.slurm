#!/bin/bash -l
#SBATCH --job-name=595-llama-prompts
#SBATCH --account=cse595f26_class
#SBATCH --partition=spgpu
#SBATCH --qos=class
#SBATCH --array=0-1%1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=artifacts/logs/%x-%A_%a.out
#SBATCH --error=artifacts/logs/%x-%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the project root}"
pilot_root="${LLAMA_PILOT_ROOT:?Provide the frozen pilot folder}"
pilot_model="${LLAMA_PILOT_MODEL:-llama}"
systems=(baseline multiagent)
system="${systems[${SLURM_ARRAY_TASK_ID:?Submit as an array}]}"
output="$pilot_root/${LLAMA_PILOT_MODEL:+$pilot_model/}$system"
source="$(realpath artifacts/runs/focused-pilot-ph29Rt/run_0001)"
py="${BASELINE_PYTHON:-$HOME/.conda/envs/finalProject/bin/python}"
module load cuda/12.8.2
mkdir -p "$output/logs"
export FINANCIAL_BACKEND_LOG_DIR="$output/logs"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
unset LLAMA_SERVER
runner="$pilot_root/source/scripts/llama_prompt_pilot.py"
arm=()
if [[ -n "${LLAMA_PILOT_ARM:-}" ]]; then
    arm=(--arm "$LLAMA_PILOT_ARM")
fi
rc=0
"$py" "$runner" generate --source "$source" --output "$output" --inputs "$pilot_root/inputs.jsonl" \
    --model "$pilot_model" --system "$system" "${arm[@]}" || rc=$?
if [[ -f "$output/responses.jsonl" ]]; then
    "$py" "$runner" grade --source "$source" --output "$output" || rc=$?
fi
exit "$rc"
