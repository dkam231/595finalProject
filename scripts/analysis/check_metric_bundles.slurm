#!/bin/bash -l
# Full-corpus retrieval check of retrieval.metric_bundles, CPU only: task 0 = off (the calcrules run's own
# config; must reproduce that run's packed evidence), task 1 = on (same config plus metric_bundles: true).
#
# Submit from the project root:
#   sbatch --array=0-1 scripts/analysis/check_metric_bundles.slurm
# Writes artifacts/analysis/metric_bundles-check/{off,on}/predicted/{retrieval.jsonl,summary.json}.
#SBATCH --job-name=595-bundles-check
#SBATCH --account=cse592f26_class  # CPU jobs go on the 592 account (user, 2026-12-08)
#SBATCH --partition=standard
#SBATCH --qos=class
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=artifacts/logs/%x-%A_%a.out
#SBATCH --error=artifacts/logs/%x-%A_%a.err

set -euo pipefail
: "${SLURM_ARRAY_TASK_ID:?Submit with --array=0-1}"
cd -- "$SLURM_SUBMIT_DIR"
[[ -f main.py ]] || { printf 'Submit from the 595finalProject root.\n' >&2; exit 2; }
py="${BASELINE_PYTHON:-$HOME/.conda/envs/finalProject/bin/python}"
run="$PWD/artifacts/runs/${BUNDLES_RUN:-calcrules-full-SjCv7juX}"
out="$PWD/artifacts/analysis/metric_bundles-check"
config="$run/source/config.yaml"
predictions="$run/source/task_classifier/predictions.jsonl"
reference=("$run"/all-array-*/qwen/run_0001/results/baseline/qwen/*.jsonl)
(( ${#reference[@]} == 1 )) && [[ -f "${reference[0]}" ]] || { printf 'Expected one reference file: %s\n' "${reference[*]}" >&2; exit 2; }

case "$SLURM_ARRAY_TASK_ID" in
    0) arm=off; arm_args=(--reference "${reference[0]}") ;;
    1) arm=on; arm_args=(--metric-bundles) ;;
    *) printf 'Array task must be 0 or 1.\n' >&2; exit 2 ;;
esac
[[ -f "$config" && -f "$predictions" ]] || { printf 'Missing %s or %s\n' "$config" "$predictions" >&2; exit 2; }

printf '== %s metric_bundles %s, job %s_%s\n' "$(date -Is)" "$arm" "$SLURM_ARRAY_JOB_ID" "$SLURM_ARRAY_TASK_ID"
"$py" scripts/task_classifier/check_retrieval.py --config "$config" --predictions "$predictions" \
    --mode predicted "${arm_args[@]}" --out "$out/$arm"
