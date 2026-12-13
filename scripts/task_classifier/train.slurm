#!/bin/bash -l
# Train the question-type classifier (CPU only) and write held-out predictions for every eligible question.
#
# Submit from the project root:
#   sbatch scripts/task_classifier/train.slurm
#   sbatch --array=0-1 --time=02:30:00 --mem=24G scripts/task_classifier/train.slurm compare
# EXAMPLES selects the prepared examples (default: the data the full runs use).
#SBATCH --job-name=595-task-classifier
#SBATCH --account=cse592f26_class  # CPU jobs go on the 592 account (user, 2026-12-08)
#SBATCH --partition=standard
#SBATCH --qos=class
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=artifacts/logs/%x-%j.out
#SBATCH --error=artifacts/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit with sbatch}"
cd -- "$SLURM_SUBMIT_DIR"
[[ -f main.py ]] || { printf 'Submit from the 595finalProject root.\n' >&2; exit 2; }
py="${BASELINE_PYTHON:-$HOME/.conda/envs/finalProject/bin/python}"
examples="${EXAMPLES:-$PWD/artifacts/runs/routing-full-bw4trdi4/data/processed/examples.jsonl}"

printf '== %s task classifier, job %s\n' "$(date -Is)" "$SLURM_JOB_ID"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
out="$PWD/artifacts/task_classifier"
features=tfidf
if [[ "${1:-}" == compare ]]; then
    case "${SLURM_ARRAY_TASK_ID:?Submit with --array=0-1}" in
        0) features=tfidf ;;
        1) features=embedding ;;
        *) printf 'Expected array task 0 or 1.\n' >&2; exit 2 ;;
    esac
    out="$out/comparison-$SLURM_ARRAY_JOB_ID"
fi
"$py" scripts/task_classifier/train_task_classifier.py --examples "$examples" --out "$out" --features "$features"
if [[ "${1:-}" == compare ]]; then
    predictions=("$out"/"$features"-lr-*/predictions.jsonl)
    (( ${#predictions[@]} == 1 )) && [[ -f "${predictions[0]}" ]] || exit 2
    config="${CHECK_CONFIG:-$PWD/artifacts/runs/notask-full-y6wzt4qr/source/config.yaml}"
    "$py" scripts/task_classifier/check_retrieval.py --config "$config" --predictions "${predictions[0]}" \
        --mode predicted --out "${predictions[0]%/*}/retrieval_check"
fi
