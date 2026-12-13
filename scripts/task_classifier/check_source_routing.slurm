#!/bin/bash -l
# Full-corpus retrieval check of routing by the source classifier, CPU only (no model loaded), on the current
# production retrieval config (aggdirect-full-Db7xrzM5: task classifier + metric bundles):
#   task 0 = current routing (predicted task); must reproduce that run's packed evidence question for question
#   task 1 = sources-replace (the source class alone routes retrieval; multi = prices + financial statements)
#   task 2 = sources-union   (current routing, plus both sources when the source class is multi)
#
# Submit from the project root:
#   sbatch --array=0-2 --export=ALL,SOURCE_CLASSIFIER=<id> scripts/task_classifier/check_source_routing.slurm
# Writes artifacts/task_classifier/<id>/retrieval_check/{predicted,sources-replace,sources-union}/;
# compare with scripts/task_classifier/compare_source_routing.py (login node).
#SBATCH --job-name=595-source-routing-check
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
: "${SLURM_ARRAY_TASK_ID:?Submit with --array=0-2}"
: "${SOURCE_CLASSIFIER:?Set SOURCE_CLASSIFIER to the classifier id under artifacts/task_classifier}"
cd -- "$SLURM_SUBMIT_DIR"
[[ -f main.py ]] || { printf 'Submit from the 595finalProject root.\n' >&2; exit 2; }
py="${BASELINE_PYTHON:-$HOME/.conda/envs/finalProject/bin/python}"
run="$PWD/artifacts/runs/${CHECK_RUN:-aggdirect-full-Db7xrzM5}"
clf="$PWD/artifacts/task_classifier/$SOURCE_CLASSIFIER"
config="$run/source/config.yaml"
predictions="$run/source/task_classifier/predictions.jsonl"
sources="$clf/predictions.jsonl"
reference=("$run"/all-array-*/qwen/run_0001/results/baseline/qwen/*.jsonl)
(( ${#reference[@]} == 1 )) && [[ -f "${reference[0]}" ]] || { printf 'Expected one reference file: %s\n' "${reference[*]}" >&2; exit 2; }
for f in "$config" "$predictions" "$sources"; do [[ -f "$f" ]] || { printf 'Missing %s\n' "$f" >&2; exit 2; }; done

case "$SLURM_ARRAY_TASK_ID" in
    0) arm=(--mode predicted --reference "${reference[0]}") ;;
    1) arm=(--mode sources --source-predictions "$sources" --source-policy replace) ;;
    2) arm=(--mode sources --source-predictions "$sources" --source-policy union) ;;
    *) printf 'Array task must be 0, 1 or 2.\n' >&2; exit 2 ;;
esac

printf '== %s source routing check %s, job %s_%s\n' "$(date -Is)" "${arm[*]}" "$SLURM_ARRAY_JOB_ID" "$SLURM_ARRAY_TASK_ID"
"$py" scripts/task_classifier/check_retrieval.py --config "$config" --predictions "$predictions" \
    "${arm[@]}" --out "$clf/retrieval_check"
