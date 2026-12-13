#!/bin/bash -l
# Retrieval with no question type (task 0), the predicted type (1) or the benchmark label (2), CPU only.
#
# Submit from the project root:
#   sbatch --array=0-2 --export=ALL,CLASSIFIER=<classifier id> scripts/task_classifier/check_retrieval.slurm
# Writes artifacts/task_classifier/<id>/retrieval_check/<mode>/{retrieval.jsonl,summary.json}.
#SBATCH --job-name=595-retrieval-check
#SBATCH --account=cse592f26_class  # CPU jobs go on the 592 account (user, 2026-12-08)
#SBATCH --partition=standard
#SBATCH --qos=class
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=artifacts/logs/%x-%A_%a.out
#SBATCH --error=artifacts/logs/%x-%A_%a.err

set -euo pipefail
: "${SLURM_ARRAY_TASK_ID:?Submit with --array=0-2}"
: "${CLASSIFIER:?Set CLASSIFIER to the classifier id under artifacts/task_classifier}"
cd -- "$SLURM_SUBMIT_DIR"
[[ -f main.py ]] || { printf 'Submit from the 595finalProject root.\n' >&2; exit 2; }
py="${BASELINE_PYTHON:-$HOME/.conda/envs/finalProject/bin/python}"
clf="$PWD/artifacts/task_classifier/$CLASSIFIER"
config="${CHECK_CONFIG:-$PWD/artifacts/runs/notask-full-y6wzt4qr/source/config.yaml}"

case "$SLURM_ARRAY_TASK_ID" in
    0) mode=none
       reference=("$PWD"/artifacts/runs/notask-full-y6wzt4qr/all-array-*/qwen/run_0001/results/baseline/qwen/*.jsonl) ;;
    1) mode=predicted; reference=() ;;
    2) mode=label
       reference=("$PWD"/artifacts/runs/routing-full-bw4trdi4/all-array-*/llama/run_0001/results/baseline/llama/*.jsonl) ;;
    *) printf 'Array task must be 0, 1 or 2.\n' >&2; exit 2 ;;
esac
ref_args=()
if (( ${#reference[@]} )); then
    (( ${#reference[@]} == 1 )) && [[ -f "${reference[0]}" ]] || { printf 'Expected one reference file: %s\n' "${reference[*]}" >&2; exit 2; }
    ref_args=(--reference "${reference[0]}")
fi

printf '== %s retrieval check (%s), job %s_%s\n' "$(date -Is)" "$mode" "$SLURM_ARRAY_JOB_ID" "$SLURM_ARRAY_TASK_ID"
"$py" scripts/task_classifier/check_retrieval.py --config "$config" --predictions "$clf/predictions.jsonl" \
    --mode "$mode" "${ref_args[@]}" --out "$clf/retrieval_check"
