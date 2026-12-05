#!/bin/bash -l
# Judge pass over the full routing comparison: freeze -> grade (rules, then a blind judge) -> report.
#
# Submit from the project root:
#   sbatch scripts/judge_grading.slurm
# Rerun the same command after Qwen's C3 pass finishes. Finished judge calls are read back from
# artifacts/cache/generations, so a rerun judges only the new answers.
#
# The judge is Qwen3.5-4B with thinking off. With thinking on, a 1,024-token judge cap is usually
# exhausted before the verdict. The judge must pass grading.py's 10 contract cases first, or grade stops.
#SBATCH --job-name=595-judge-grading
#SBATCH --account=cse595f26_class
#SBATCH --partition=spgpu
#SBATCH --qos=class
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=artifacts/logs/%x-%j.out
#SBATCH --error=artifacts/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit with sbatch}"
cd -- "$SLURM_SUBMIT_DIR"
[[ -f grading.py ]] || { printf 'Submit from the 595finalProject root.\n' >&2; exit 2; }

full_run="${FULL_RUN_ROOT:-$PWD/artifacts/runs/routing-full-bw4trdi4}"
runs=(--run "$full_run/all-array-66926667/qwen/run_0001"
      --run "$full_run/all-array-66926668/phi/run_0001"
      --run "$full_run/all-array-66926668/llama/run_0001")
judge=(--judge-family "${JUDGE_FAMILY:-qwen}" --judge-thinking "${JUDGE_THINKING:-off}")
out=(--out "$full_run/grading")
py="${BASELINE_PYTHON:-$HOME/.conda/envs/finalProject/bin/python}"

cuda_module="${CUDA_MODULE-cuda/12.8.2}"
if [[ -n "$cuda_module" ]]; then module load "$cuda_module"; fi
a40_server="$HOME/.local/src/llama.cpp-b9148/build-a40/bin/llama-server"
if [[ "${SLURM_JOB_PARTITION:-}" == spgpu && -z "${LLAMA_SERVER:-}" && -x "$a40_server" ]]; then
    export LLAMA_SERVER="$a40_server"
fi
# Stop judging 35 minutes before the wall-time limit: one native request timeout plus cleanup.
: "${SLURM_JOB_END_TIME:?Slurm did not provide the job end time}"
export FINANCIAL_STOP_AT=$(( SLURM_JOB_END_TIME - 35 * 60 ))
export PYTHONUNBUFFERED=1

printf '== %s judge grading, job %s, restart %s\n' "$(date -Is)" "$SLURM_JOB_ID" "${SLURM_RESTART_COUNT:-0}"
"$py" grading.py freeze "${runs[@]}" "${out[@]}"
status=0
"$py" grading.py grade "${runs[@]}" "${out[@]}" "${judge[@]}" || status=$?
if (( status == 75 )); then
    printf 'Allocation deadline reached; requeueing job %s.\n' "$SLURM_JOB_ID"
    scontrol requeue "$SLURM_JOB_ID" && exit 0
    printf 'Slurm rejected requeue. Resubmit; cached judge calls are reused.\n' >&2
    exit 75
fi
(( status == 0 )) || exit "$status"
"$py" grading.py report "${runs[@]}" "${out[@]}" "${judge[@]}"
