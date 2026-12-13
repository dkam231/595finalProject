#!/bin/bash -l
# Second opinion on the judge's verdicts: xVerify re-checks every answer the Qwen judge graded, and a
# verdict stands only when both agree (disagreements go to needs_review). Then writes the report.
#
# Submit from the project root:
#   sbatch scripts/verify_grading.slurm               # second opinion on the Qwen judge's verdicts
#   sbatch scripts/verify_grading.slurm verify-all    # refreeze, then xVerify grades every answer
# Grades artifacts/runs/notask-full-y6wzt4qr by default; set FULL_RUN_ROOT for another full run.
# Reads the saved Qwen verdicts (FIRST_JUDGE_ID) and does not re-run the Qwen judge. xVerify must pass
# grading.py's VERIFIER_CONTRACT first, or nothing is written. Verifier calls are cached, so a requeue
# replays finished calls from disk.
#SBATCH --job-name=595-verify-grading
#SBATCH --account=cse595f26_class
#SBATCH --partition=spgpu
#SBATCH --qos=class
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=artifacts/logs/%x-%j.out
#SBATCH --error=artifacts/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit with sbatch}"
cd -- "$SLURM_SUBMIT_DIR"
[[ -f grading.py ]] || { printf 'Submit from the 595finalProject root.\n' >&2; exit 2; }

mode="${1:-second-opinion}"
[[ "$mode" == second-opinion || "$mode" == verify-all ]] || { printf 'Unknown mode: %s\n' "$mode" >&2; exit 2; }
full_run="${FULL_RUN_ROOT:-$PWD/artifacts/runs/notask-full-y6wzt4qr}"
# Each model's run sits in an array folder named after its Slurm job (<system>-array-<job>/<model>/run_0001; system all, or baseline for a C1-only pilot).
runs=()
for model in qwen phi llama; do
    found=("$full_run"/*-array-*/"$model"/run_0001)
    if (( ${#found[@]} != 1 )) || [[ ! -d "${found[0]}" ]]; then
        printf 'Expected exactly one %s run under %s, found: %s\n' "$model" "$full_run" "${found[*]}" >&2
        exit 2
    fi
    runs+=(--run "${found[0]}")
done
runs+=(--out "$full_run/grading")
args=("${runs[@]}" --verifier-path "${VERIFIER_PATH:-$HOME/models/verifiers/xVerify-3B-Ib/gguf/xVerify-3B-Ib-Q8_0.gguf}")
if [[ "$mode" == second-opinion ]]; then args+=(--first-judge-id "${FIRST_JUDGE_ID:-772b356a479f87fc}"); fi
py="${BASELINE_PYTHON:-$HOME/.conda/envs/finalProject/bin/python}"

cuda_module="${CUDA_MODULE-cuda/12.8.2}"
if [[ -n "$cuda_module" ]]; then module load "$cuda_module"; fi
a40_server="$HOME/.local/src/llama.cpp-b9148/build-a40/bin/llama-server"
if [[ "${SLURM_JOB_PARTITION:-}" == spgpu && -z "${LLAMA_SERVER:-}" && -x "$a40_server" ]]; then
    export LLAMA_SERVER="$a40_server"
fi
# Stop 35 minutes before the wall-time limit: one native request timeout plus cleanup.
: "${SLURM_JOB_END_TIME:?Slurm did not provide the job end time}"
export FINANCIAL_STOP_AT=$(( SLURM_JOB_END_TIME - 35 * 60 ))
export PYTHONUNBUFFERED=1

printf '== %s verifier grading (%s), job %s, restart %s\n' "$(date -Is)" "$mode" "$SLURM_JOB_ID" "${SLURM_RESTART_COUNT:-0}"
if [[ "$mode" == verify-all ]]; then "$py" grading.py freeze "${runs[@]}"; fi
status=0
"$py" grading.py "$mode" "${args[@]}" || status=$?
if (( status == 75 )); then
    printf 'Allocation deadline reached; requeueing job %s.\n' "$SLURM_JOB_ID"
    scontrol requeue "$SLURM_JOB_ID" && exit 0
    printf 'Slurm rejected requeue. Resubmit; cached verifier calls are reused.\n' >&2
    exit 75
fi
(( status == 0 )) || exit "$status"
"$py" grading.py report "${args[@]}"
