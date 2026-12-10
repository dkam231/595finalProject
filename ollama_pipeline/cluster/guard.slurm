#!/bin/bash -l
#SBATCH --job-name=595-guard
#SBATCH --account=cse595f26_class
#SBATCH --partition=spgpu
#SBATCH --qos=class
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --array=0-2
#SBATCH --open-mode=append
#SBATCH --output=cluster/logs/%x-%A_%a.out
#SBATCH --error=cluster/logs/%x-%A_%a.err

# baseline+guard (Config 2) on the A40: one array task per model (0 qwen, 1 phi, 2 llama).
# Submit from the ollama_pipeline folder (see cluster/README.md):
#     mkdir -p cluster/logs
#     sbatch --export=ALL,MODE=dry-run,BASELINE_ROOT=<unpacked export> cluster/guard.slurm
#     sbatch --export=ALL,MODE=align,BASELINE_ROOT=...,CLUSTER_CONFIG=... --time=01:00:00 cluster/guard.slurm
#     sbatch --export=ALL,MODE=full,BASELINE_ROOT=...,CLUSTER_CONFIG=... cluster/guard.slurm
# One model only: add --array=1 (phi). A rerun of MODE=full resumes where it stopped.
#
# MODE            dry-run (detection only, no llama-server) | align (regenerate N baseline
#                 answers and compare) | full (Config 2) | grade-check (regrade N C1 answers with
#                 our judge and xVerify, compare with the export) | grade (grade the guard results;
#                 submit with --array=0, it grades every model). Default: full.
# VERIFIER_PATH   xVerify GGUF for grade/grade-check (default: the path prepare_xverify.sh writes).
# RUN_ROOT        the final run folder, e.g. artifacts/runs/calcrules-full-SjCv7juX: each model's
#                 results are found at all-array-*/<family>/run_0001/results.
# BASELINE_ROOT   instead of RUN_ROOT: the unpacked export zip (records/<family>/C1.jsonl), or a
#                 results folder holding baseline/<family>/<cohort>.jsonl; {family} in it is
#                 replaced by the task's model (qwen, phi, llama).
# CLUSTER_CONFIG  config written by cluster/cluster_config.py (align and full).
# OUT_DIR         default outputs/external.   LIMIT  first N questions (dry-run, full).
# N               questions per model for align (default 10). SAMPLE=random picks them at random (SEED).
# GUARD_PYTHON    default ~/venvs/guard595/bin/python.   CUDA_MODULE  default cuda/12.8.2.
# DETECT_SCOPE    dry-run, full: claim (default, C2 as first run) or answer (check the answer field only).
# CALC_CHECK      dry-run, full: set to 1 to clear flagged spans whose numbers the answer accounts for.
#                 C2 v2 = DETECT_SCOPE=answer CALC_CHECK=1, with its own OUT_DIR (e.g. outputs/external/v2).
# FORMAT_CHECK    dry-run, full: set to 1 to retry answers the graders cannot read (C2 v3 = v2 + FORMAT_CHECK=1).
# CHALLENGE       dry-run, full: set to 1 to give attempt-1 abstentions one checked retry (with DETECT_SCOPE=answer).
# REDO_INVALID    full: set to 1 to first redo the answers an unusable retry replaced (run_guard.py
#                 --redo-invalid-retries; for files written before that rule).
# USE_MPS         1 (default): run an MPS daemon so LettuceDetect and llama-server share the GPU.
# GCC_MODULE      gcc module llama-server was built with, if <server dir>/runtime_modules is missing.
set -euo pipefail

MODE="${MODE:-full}"
families=(qwen phi llama)
family="${FAMILY:-${families[${SLURM_ARRAY_TASK_ID:-0}]}}"
OUT_DIR="${OUT_DIR:-outputs/external}"
GUARD_PYTHON="${GUARD_PYTHON:-$HOME/venvs/guard595/bin/python}"
CUDA_MODULE="${CUDA_MODULE-cuda/12.8.2}"
VERIFIER_PATH="${VERIFIER_PATH:-$HOME/models/verifiers/xVerify-3B-Ib/gguf/xVerify-3B-Ib-Q8_0.gguf}"
cd -- "${SLURM_SUBMIT_DIR:-$PWD}"
if [[ -n "${RUN_ROOT:-}" ]]; then
    shopt -s nullglob
    found=("$RUN_ROOT"/all-array-*/"$family"/run_0001/results)
    shopt -u nullglob
    (( ${#found[@]} == 1 )) || { echo "Expected one $RUN_ROOT/all-array-*/$family/run_0001/results, found ${#found[@]}" >&2; exit 2; }
    BASELINE_ROOT="${found[0]}"
fi
: "${BASELINE_ROOT:?Set RUN_ROOT (or BASELINE_ROOT) to the baseline run.}"
BASELINE_ROOT="${BASELINE_ROOT//\{family\}/$family}"
[[ -f run_guard.py ]] || { echo "Submit from the ollama_pipeline folder." >&2; exit 2; }
[[ -x "$GUARD_PYTHON" ]] || { echo "Missing Python: $GUARD_PYTHON (run cluster/setup_env.sh)" >&2; exit 2; }
[[ -d "$BASELINE_ROOT/baseline/$family" || -f "$BASELINE_ROOT/records/$family/C1.jsonl" ]] ||
    { echo "No baseline/$family/ or records/$family/C1.jsonl under $BASELINE_ROOT" >&2; exit 2; }
if [[ "$MODE" != dry-run ]]; then
    : "${CLUSTER_CONFIG:?Set CLUSTER_CONFIG (cluster/cluster_config.py writes it).}"
    [[ -f "$CLUSTER_CONFIG" ]] || { echo "Missing config: $CLUSTER_CONFIG" >&2; exit 2; }
    unset LLAMA_SERVER        # the server comes from CLUSTER_CONFIG, not the login environment
fi

[[ -n "$CUDA_MODULE" ]] && module load "$CUDA_MODULE"
# The venv's python needs the Python module it was built with (cluster/setup_env.sh saved its name).
py_module_file="$(dirname -- "$(dirname -- "$GUARD_PYTHON")")/python_module"
[[ -s "$py_module_file" ]] && module load "$(cat "$py_module_file")"
if [[ "$MODE" != dry-run && "${USE_MPS:-1}" == 1 ]]; then
    # Great Lakes GPUs run in EXCLUSIVE_PROCESS mode: once LettuceDetect (torch, this Python process)
    # holds the GPU, llama-server cannot open it ("CUDA-capable device(s) is/are busy or
    # unavailable"). An MPS daemon lets both processes share the GPU. USE_MPS=0 turns it off.
    export CUDA_MPS_PIPE_DIRECTORY="${TMPDIR:-/tmp}/mps-pipe-${SLURM_JOB_ID:-$$}"
    export CUDA_MPS_LOG_DIRECTORY="${TMPDIR:-/tmp}/mps-log-${SLURM_JOB_ID:-$$}"
    mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
    nvidia-cuda-mps-control -d
    trap 'echo quit | nvidia-cuda-mps-control >/dev/null 2>&1 || true' EXIT
    echo "MPS daemon started ($CUDA_MPS_PIPE_DIRECTORY)"
fi
if [[ "$MODE" != dry-run ]]; then
    # llama-server needs the libstdc++ of the gcc it was built with (build_llama_server.sh saved the module).
    server="$("$GUARD_PYTHON" -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))["models"]["gguf"]["server_path"])' "$CLUSTER_CONFIG")"
    # Its shared libraries (libllama.so, libggml*.so) sit next to it; a build copied from another
    # folder still points at its old build folder, so let the loader look here too.
    export LD_LIBRARY_PATH="$(dirname -- "$server")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    runtime="$(dirname -- "$server")/runtime_modules"
    if [[ -s "$runtime" ]]; then
        while read -r m; do [[ -n "$m" ]] && module load "$m"; done < "$runtime"
    elif [[ -n "${GCC_MODULE:-}" ]]; then
        module load "$GCC_MODULE"
    fi
    "$server" --version 2>&1 | tail -2
fi
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

echo "== $(date -Is) job ${SLURM_JOB_ID:-local} task ${SLURM_ARRAY_TASK_ID:-} mode=$MODE family=$family"
echo "baseline: $BASELINE_ROOT"
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_mode --format=csv
"$GUARD_PYTHON" --version
git log -1 --oneline 2>/dev/null || true

limit=()
[[ -n "${LIMIT:-}" ]] && limit=(--limit "$LIMIT")
v2=(--detect-scope "${DETECT_SCOPE:-claim}")
[[ "${CALC_CHECK:-0}" == 1 ]] && v2+=(--calc-check)
[[ "${FORMAT_CHECK:-0}" == 1 ]] && v2+=(--format-check)
[[ "${CHALLENGE:-0}" == 1 ]] && v2+=(--challenge-abstentions)
echo "guard options: ${v2[*]}  out: $OUT_DIR"
case "$MODE" in
    dry-run)
        "$GUARD_PYTHON" run_guard.py --baseline-root "$BASELINE_ROOT" --models "$family" \
            --out-dir "$OUT_DIR" --dry-run "${limit[@]}" "${v2[@]}" ;;
    align)
        "$GUARD_PYTHON" tests/check_alignment.py --baseline-root "$BASELINE_ROOT" \
            --config "$CLUSTER_CONFIG" --models "$family" --n "${N:-10}" --out-dir "$OUT_DIR" \
            --sample "${SAMPLE:-first}" --seed "${SEED:-0}" ;;
    full)
        "$GUARD_PYTHON" run_guard.py --baseline-root "$BASELINE_ROOT" --config "$CLUSTER_CONFIG" \
            --models "$family" --out-dir "$OUT_DIR" "${limit[@]}" "${v2[@]}" ${REDO_INVALID:+--redo-invalid-retries} ;;
    grade-check)
        "$GUARD_PYTHON" grade_guard.py --export "$BASELINE_ROOT" --config "$CLUSTER_CONFIG" \
            --verifier-path "$VERIFIER_PATH" --check "${N:-30}" --out-dir "$OUT_DIR" ;;
    grade)
        "$GUARD_PYTHON" grade_guard.py --guard-root "$OUT_DIR" --export "$BASELINE_ROOT" --config "$CLUSTER_CONFIG" \
            --verifier-path "$VERIFIER_PATH" --out-dir "$OUT_DIR" ;;
    *)
        echo "MODE must be dry-run, align, full, grade-check or grade (got $MODE)" >&2; exit 2 ;;
esac
echo "== $(date -Is) done"
