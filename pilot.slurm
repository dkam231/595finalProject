#!/bin/bash -l
#SBATCH --job-name=595-r2-pilot
#SBATCH --account=cse595f26_class
#SBATCH --partition=spgpu
#SBATCH --qos=class
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
#SBATCH --output=artifacts/logs/%x-%j.out
#SBATCH --error=artifacts/logs/%x-%j.err

# Frozen-code pilot with the same settings as bm25-pilot-sTvvFR (BM25, top 12, 30-parent pool,
# 12k evidence chars, 128K context, 8K output caps, C1 + C3, all three models).
# Submit from the checkout root with artifacts/logs in place.
#   root=$(mktemp -d artifacts/runs/r2-pilot-XXXXXX); copy the code and config into $root/source
#   PILOT_ROOT=$root sbatch pilot.slurm            # PILOT_LIMIT defaults to the first 10 records
# Set PILOT_PREVIOUS_RUN to compare against a different saved BM25 run.
# Afterwards: grading.py on this run and on the previous BM25 pilot (written inside this run),
# plus a CPU retrieval replay on the fresh seed-596 sample. Nothing in older runs is modified.
set -euo pipefail

root="$(realpath "${PILOT_ROOT:?Set PILOT_ROOT to the pilot folder that contains source/}")"
src="$root/source"
py="${BASELINE_PYTHON:-$HOME/.conda/envs/finalProject/bin/python}"
previous="$(realpath "${PILOT_PREVIOUS_RUN:-$PWD/artifacts/runs/bm25-pilot-sTvvFR/run_0001}")"
[[ -f "$src/main.py" && -f "$src/config.yaml" && -x "$py" ]] || { echo "Missing frozen code, config or Python" >&2; exit 2; }

export FINANCIAL_PROJECT="$src" FINANCIAL_SYSTEM=all BASELINE_PYTHON="$py"
export LLAMA_SERVER="${LLAMA_SERVER:-$HOME/.local/src/llama.cpp-b9148/build-a40/bin/llama-server}"
unset FINANCIAL_CONTEXT_SIZE FINANCIAL_MAX_NEW_TOKENS FINANCIAL_RETRIEVAL_MODE

rc=0
bash "$src/train.sh" --limit "${PILOT_LIMIT:-10}" --config "$src/config.yaml" --output "$root" --skip-prepare || rc=$?

run="$(ls -d "$root"/run_* | tail -1)"
cd "$src"
echo "== post-run grading: $run"
for step in freeze grade report; do "$py" grading.py "$step" --run "$run" || rc=$?; done
echo "== same scorer on the previous BM25 pilot (written into this run)"
for step in freeze grade report; do
    "$py" grading.py "$step" --run "$previous" --out "$run/results/grading/previous-bm25-pilot" || rc=$?
done
echo "== CPU replay of production routing on the fresh seed-596 sample"
mkdir -p "$run/results/grading/replay"
REPLAY_RUN="$previous" OMP_NUM_THREADS=4 "$py" scripts/retrieval_replay/run_replay.py \
    "$run/results/grading/replay/confirm596.jsonl" confirm 40 596 B0_bm25_pilot || rc=$?
exit "$rc"
