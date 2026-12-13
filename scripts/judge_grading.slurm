#!/bin/bash -l
# Judge pass over the full routing comparison: freeze -> grade (rules, then a blind judge) -> report.
#
# Submit from the project root:
#   sbatch scripts/judge_grading.slurm
# Grades artifacts/runs/notask-full-y6wzt4qr by default; set FULL_RUN_ROOT to grade another full run
# (e.g. FULL_RUN_ROOT=$PWD/artifacts/runs/routing-full-bw4trdi4). Finished judge calls are read back from
# artifacts/cache/generations, so a rerun judges only the new answers.
#
# The judge is Qwen3.5-4B. It must pass grading.py's 10 contract cases before it grades anything.
# JUDGE_THINKING lists the settings to try in order (default "off on"): thinking off is fast; thinking on
# gets a JUDGE_THINKING_TOKENS cap (default 4096) because 1,024 tokens is usually used up before the verdict.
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

requeue_or_exit() {
    local status=$1
    if (( status == 75 )); then
        printf 'Allocation deadline reached; requeueing job %s.\n' "$SLURM_JOB_ID"
        scontrol requeue "$SLURM_JOB_ID" && exit 0
        printf 'Slurm rejected requeue. Resubmit; cached judge calls are reused.\n' >&2
    fi
    exit "$status"
}

printf '== %s judge grading, job %s, restart %s\n' "$(date -Is)" "$SLURM_JOB_ID" "${SLURM_RESTART_COUNT:-0}"
"$py" grading.py freeze "${runs[@]}" "${out[@]}"

# Contract calls are cached, so after a requeue this replays from disk and picks the same setting.
judge=()
for mode in ${JUDGE_THINKING:-off on}; do
    tokens=1024; [[ "$mode" == on ]] && tokens="${JUDGE_THINKING_TOKENS:-4096}"
    candidate=(--judge-family "${JUDGE_FAMILY:-qwen}" --judge-thinking "$mode" --judge-max-new-tokens "$tokens")
    printf '== %s contract check: thinking %s, %s tokens\n' "$(date -Is)" "$mode" "$tokens"
    status=0
    "$py" grading.py validate-judge "${runs[@]}" "${out[@]}" "${candidate[@]}" || status=$?
    if (( status == 0 )); then judge=("${candidate[@]}"); break; fi
    (( status == 1 )) || requeue_or_exit "$status"
done
if (( ${#judge[@]} == 0 )); then
    printf 'No judge setting passed the contract; nothing was graded. See %s/judge_contract.\n' "$full_run/grading" >&2
    exit 1
fi
printf '== %s grading with: %s\n' "$(date -Is)" "${judge[*]}"
status=0
"$py" grading.py grade "${runs[@]}" "${out[@]}" "${judge[@]}" || status=$?
(( status == 0 )) || requeue_or_exit "$status"
"$py" grading.py report "${runs[@]}" "${out[@]}" "${judge[@]}"
