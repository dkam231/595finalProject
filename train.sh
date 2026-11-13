#!/usr/bin/env bash
#SBATCH --job-name=595-baseline
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=artifacts/logs/%x-%j.out
#SBATCH --error=artifacts/logs/%x-%j.err

# Frozen baseline experiments. Each launch gets run_NNNN; resume is explicit.
# bash train.sh --limit 10
# bash train.sh --resume run_0001
# Before sbatch submission, create artifacts/logs for scheduler bootstrap logs.
set -euo pipefail

usage() {
    cat <<'HELP'
Usage: bash train.sh [options]                    # Existing Slurm GPU allocation
       sbatch [allocation flags] train.sh [options]

New launches allocate artifacts/runs/run_0001, run_0002, etc., without overwrites.
Each run saves config, model outputs, reports and numbered per-model attempt logs.
Runs inspect -> prepare -> index -> Qwen/Phi/Llama baseline -> evaluate/report.
Uses existing local models/raw data; performs no installs or downloads.

Options:
  --model qwen|phi|llama|all   Model family (default: all three)
  --limit N|all               Selected records including exclusions (default: all)
  --output ROOT               Parent of numbered runs (default: artifacts/runs)
  --resume run_NNNN           Continue a named run with its SAVED settings
  --config PATH              Source YAML for NEW runs (default: config.yaml)
  --seed N                   Seed override for a new run
  --max-new-tokens N          Output budget override for a new run
  --gpu-layers N             GGUF GPU layers; -1 offloads all (default: -1)
  --skip-prepare             Reuse already prepared, validated data
  --retry-errors             Retry failed records (enabled automatically on resume)
  --no-cache                 Separate uncached timing run; cannot be resumed
  -h, --help                Show help without requiring an allocation

Resume accepts --output, --skip-prepare and --retry-errors, but no model/config/
generation overrides. Use a new run number for a changed experiment condition.

Optional environment:
  FINANCIAL_PROJECT         Exact checkout, useful for sbatch from elsewhere
  BASELINE_PYTHON            Experiment Python (default: python in active environment)
  CONDA_ENV                 Existing Conda environment to activate
  CUDA_MODULE               CUDA module (default: cuda/12.8.2; set empty to skip)
  LLAMA_SERVER              Existing native backend executable override
  MODEL_ROOT                Existing model root (must stay identical on resume)

Choose account/partition at submission. No scheduler polling/background service.
HELP
}
die() { printf 'Error: %s\n' "$*" >&2; exit 2; }
need_value() { [[ $# -ge 2 && -n ${2-} ]] || die "$1 requires a value"; }

model=all
limit=all
output_root=artifacts/runs
resume_id=""
source_config=config.yaml
seed_override=""
token_override=""
gpu_layers=-1
skip_prepare=0
retry_errors=0
no_cache=0
condition_override=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --model) need_value "$@"; model=$2; condition_override=1; shift 2 ;;
        --limit) need_value "$@"; limit=$2; condition_override=1; shift 2 ;;
        --output) need_value "$@"; output_root=$2; shift 2 ;;
        --resume) need_value "$@"; resume_id=$2; shift 2 ;;
        --config) need_value "$@"; source_config=$2; condition_override=1; shift 2 ;;
        --seed) need_value "$@"; seed_override=$2; condition_override=1; shift 2 ;;
        --max-new-tokens) need_value "$@"; token_override=$2; condition_override=1; shift 2 ;;
        --gpu-layers) need_value "$@"; gpu_layers=$2; condition_override=1; shift 2 ;;
        --skip-prepare) skip_prepare=1; shift ;;
        --retry-errors) retry_errors=1; shift ;;
        --no-cache) no_cache=1; condition_override=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) die "Unknown option: $1. Use --help." ;;
    esac
done
case "$model" in qwen|phi|llama|all) ;; *) die 'Invalid --model' ;; esac
[[ "$limit" == all || "$limit" =~ ^[1-9][0-9]*$ ]] || die '--limit must be positive or all'
[[ "$gpu_layers" == -1 || "$gpu_layers" =~ ^[1-9][0-9]*$ ]] || die '--gpu-layers must be -1 or positive'
[[ -z "$seed_override" || "$seed_override" =~ ^[0-9]+$ ]] || die '--seed must be nonnegative'
[[ -z "$token_override" || "$token_override" =~ ^[1-9][0-9]*$ ]] || die '--max-new-tokens must be positive'
if [[ -n "$resume_id" && "$condition_override" -eq 1 ]]; then
    die 'Resume restores saved settings. Use only --resume, --output, --skip-prepare and --retry-errors.'
fi
: "${SLURM_JOB_ID:?Run in an allocated Slurm GPU terminal, or submit with sbatch}"

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${FINANCIAL_PROJECT:-}" ]]; then
    project_dir="$FINANCIAL_PROJECT"
elif [[ -f "$script_dir/main.py" && -f "$script_dir/config.yaml" ]]; then
    project_dir="$script_dir"
elif [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "$SLURM_SUBMIT_DIR/main.py" && -f "$SLURM_SUBMIT_DIR/config.yaml" ]]; then
    project_dir="$SLURM_SUBMIT_DIR"
else
    die 'Set FINANCIAL_PROJECT to the exact 595finalProject checkout.'
fi
cd -- "$project_dir"
project_dir="$PWD"
command -v flock >/dev/null || die 'The flock utility is required for exclusive run ownership.'
# Reserve folders using stdlib-only Python before optional Conda activation.
bootstrap_python="$(command -v "${BASELINE_PYTHON:-python3}")" || die 'Python 3 is required to allocate run folders.'
[[ "$output_root" = /* ]] || output_root="$project_dir/$output_root"
[[ "$source_config" = /* ]] || source_config="$project_dir/$source_config"
if [[ -z "$resume_id" ]]; then [[ -f "$source_config" ]] || die "Missing config: $source_config"; fi
allocated_threads="${SLURM_CPUS_PER_TASK:-4}"

run_dir="$("$bootstrap_python" - "$output_root" "$resume_id" <<'PY'
import sys
from pathlib import Path
from utils import reserve_numbered_run
print(reserve_numbered_run(Path(sys.argv[1]), sys.argv[2] or None))
PY
)"
# An active run cannot be resumed by another process/job.
exec {run_lock_fd}>"$run_dir/.run.lock"
flock -n "$run_lock_fd" || die "Run already active: $run_dir"

attempt_dir="$("$bootstrap_python" - "$run_dir" "$resume_id" "$model" "$limit" "$source_config" "$seed_override" "$token_override" "$gpu_layers" "$allocated_threads" "$no_cache" "$SLURM_JOB_ID" <<'PY'
import sys
from pathlib import Path
from utils import begin_run_attempt, file_hash
run, resume, model, limit, source, seed, tokens, layers, threads, no_cache, job = sys.argv[1:]
request = None if resume else {
    "model": model, "limit": limit, "source_config": source,
    "source_sha256": file_hash(Path(source)), "seed_override": seed,
    "token_override": tokens, "gpu_layers": int(layers), "threads": int(threads),
    "no_cache": no_cache == "1",
}
print(begin_run_attempt(Path(run), request, job))
PY
)"
attempt_id="${attempt_dir##*/}"
status_log="$attempt_dir/status.log"
finish() {
    local rc=$?
    trap - EXIT INT TERM
    if ! "$bootstrap_python" - "$run_dir" "$attempt_id" "$rc" <<'PY'
import sys
from pathlib import Path
from utils import finish_run_attempt
finish_run_attempt(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
PY
    then
        printf 'Failed to update run metadata; inspect %s\n' "$run_dir/run.json" >&2
        if [[ "$rc" -eq 0 ]]; then rc=1; fi
    fi
    printf '\nRun: %s\nAttempt: %s\nExit status: %s\n' "$run_dir" "$attempt_id" "$rc" | tee -a "$status_log"
    exit "$rc"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

settings="$("$bootstrap_python" - "$run_dir" <<'PY'
import json
import sys
from pathlib import Path
m = json.loads((Path(sys.argv[1]) / "run.json").read_text())
r = m["request"]
print(r["model"], r["limit"], r["threads"], int(bool(m.get("dataset_version"))), int(r["no_cache"]))
PY
)"
read -r model limit task_threads dataset_saved no_cache <<< "$settings"
if (( allocated_threads < task_threads )); then
    die "Resume needs at least $task_threads allocated CPUs, or start a new run with new settings."
fi
if [[ -n "$resume_id" ]]; then
    retry_errors=1
    if [[ "$dataset_saved" -eq 1 ]]; then skip_prepare=1; fi
fi
printf 'Run folder: %s\nAttempt logs: %s\nModels: %s\nSelected records: %s\n' "$run_dir" "$attempt_dir" "$model" "$limit" | tee -a "$status_log"

# Retain convenient links to default Slurm bootstrap logs when those files exist.
"$bootstrap_python" - "$attempt_dir" <<'PY'
import os
import sys
from pathlib import Path
dest = Path(sys.argv[1])
submit = os.environ.get("SLURM_SUBMIT_DIR")
name, job = os.environ.get("SLURM_JOB_NAME"), os.environ.get("SLURM_JOB_ID")
if submit and name and job:
    for suffix in ("out", "err"):
        source = Path(submit) / "artifacts/logs" / f"{name}-{job}.{suffix}"
        if source.is_file():
            (dest / f"slurm.{suffix}").symlink_to(source.resolve())
PY

# Brace redirection keeps environment changes in THIS shell and captures failures.
{
    if [[ -n "${CONDA_ENV:-}" ]]; then
        command -v conda >/dev/null || die 'CONDA_ENV is set but conda is unavailable.'
        conda_base="$(conda info --base)"
        source "$conda_base/etc/profile.d/conda.sh"
        conda activate "$CONDA_ENV"
    fi
    cuda_module="${CUDA_MODULE-cuda/12.8.2}"
    if [[ -n "$cuda_module" ]]; then
        type module >/dev/null 2>&1 || die 'The CUDA module command is unavailable; set CUDA_MODULE empty only if CUDA is already configured.'
        module load "$cuda_module"
    fi
    python_bin="${BASELINE_PYTHON:-python}"
    command -v "$python_bin" >/dev/null || die "Python not found: $python_bin"
    command -v nvidia-smi >/dev/null || die 'Allocate an NVIDIA GPU and load the required environment.'
    case "${CUDA_VISIBLE_DEVICES-unset}" in
        ''|-1|NoDevFiles) die 'CUDA_VISIBLE_DEVICES exposes no GPU.' ;;
    esac
    nvidia-smi --query-gpu=name,memory.total --format=csv
    "$python_bin" --version
} >"$attempt_dir/shared/00_environment.log" 2>&1
cat "$attempt_dir/shared/00_environment.log"

export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="$task_threads" OPENBLAS_NUM_THREADS="$task_threads" MKL_NUM_THREADS="$task_threads"

run_logged() {
    local scope=$1 stage=$2 rc=0
    shift 2
    local log="$attempt_dir/$scope/$stage.log"
    printf '\n[%s/%s] Log: %s\n' "$scope" "$stage" "$log" | tee -a "$status_log"
    "$@" 2>&1 | tee "$log" || rc=$?
    printf '[%s/%s] Exit status: %s\n' "$scope" "$stage" "$rc" | tee -a "$status_log"
    return "$rc"
}

runtime_config="$run_dir/config.yaml"
run_logged shared 01_preflight "$python_bin" - "$run_dir" "$skip_prepare" <<'PY'
import json
import os
import shutil
import sys
from pathlib import Path
import yaml
from models import check_gguf_runtime, discover_checkpoints, resolve_checkpoint
from utils import file_hash, load_config, manifest, stable_hash, write_json

run = Path(sys.argv[1])
meta = json.loads((run / "run.json").read_text())
request = meta["request"]
snapshot = run / "config.yaml"
if snapshot.exists():
    if file_hash(snapshot) != meta.get("config_sha256"):
        raise SystemExit("Saved run config changed; start a new numbered run.")
else:
    source = Path(request["source_config"])
    if file_hash(source) != request["source_sha256"]:
        raise SystemExit("Source config changed before it was saved; start a new numbered run.")
    cfg = yaml.safe_load(source.read_text())
    if cfg.get("project", {}).get("name") != "595finalProject":
        raise SystemExit("Wrong source config: expected project.name=595finalProject.")
    cfg["models"]["gguf"].update(n_gpu_layers=request["gpu_layers"], n_threads=request["threads"])
    if request["seed_override"]:
        cfg["project"]["seed"] = int(request["seed_override"])
    if request["token_override"]:
        cfg["generation"]["max_new_tokens"] = int(request["token_override"])
    for key, value in list(cfg["paths"].items()):
        p = Path(os.environ.get("MODEL_ROOT", value) if key == "models" else value).expanduser()
        cfg["paths"][key] = str(p.resolve())
    # Prepared data belongs to this run; raw downloads remain external and read-only.
    source_data = Path(cfg["paths"]["data"])
    if not (source_data / "raw").is_dir():
        raise SystemExit("Raw data is absent. Download it explicitly before launching this offline script.")
    run_data = run / "data"
    run_data.mkdir(exist_ok=True)
    raw_link = run_data / "raw"
    if not raw_link.exists():
        raw_link.symlink_to(source_data / "raw", target_is_directory=True)
    meta["source_data_root"] = str(source_data)
    cfg["paths"]["data"] = str(run_data)
    cfg["paths"]["artifacts"] = str(run)
    if request["model"] == "all":
        cfg["models"]["enabled"] = ["qwen", "phi", "llama"]
    # Record the hash before atomic publication, so an interrupted initial save
    # cannot leave a partial config or a published config with no matching hash.
    pending = run / "config.yaml.pending"
    pending.write_text(yaml.safe_dump(cfg, sort_keys=False))
    meta["config_sha256"] = file_hash(pending)
    write_json(run / "run.json", meta)
    pending.replace(snapshot)
cfg = load_config(snapshot)
if sys.argv[2] == "1" and not (Path(cfg["paths"]["data"]) / "processed/dataset_report.json").exists():
    original = Path(meta["source_data_root"]) / "processed"
    report = json.loads((original / "dataset_report.json").read_text())
    if not report.get("eligible"):
        raise SystemExit("--skip-prepare requires an eligible source preparation. Omit it to prepare this run's data.")
    target = Path(cfg["paths"]["data"]) / "processed"
    target.mkdir(exist_ok=True)
    # Hard links retain the prior inode when the shared preparer atomically replaces files.
    # A different filesystem needs a local copy; neither mode modifies the source.
    for name in ("examples.jsonl", "documents.jsonl", "invalid_examples.jsonl", "dataset_report.json"):
        dest = target / name
        if not dest.exists():
            try:
                os.link(original / name, dest)
            except OSError:
                shutil.copy2(original / name, dest)
families = ["qwen", "phi", "llama"] if request["model"] == "all" else [request["model"]]
backends = set()
for family in families:
    try:
        checkpoint = resolve_checkpoint(cfg, family)
    except (ValueError, FileNotFoundError) as exc:
        print(f"Preflight {family}: unavailable ({exc})", flush=True)
        continue
    print(f"Preflight {family}: {checkpoint['path']}", flush=True)
    backends.add(checkpoint["backend"])
if not backends:
    raise SystemExit("No requested local models available.")
runtime = None
if "gguf" in backends:
    runtime = check_gguf_runtime(cfg, require_gpu=True)
    print("595 GGUF runtime:", runtime["kind"], runtime.get("path", "Python bindings"), flush=True)
    if runtime.get("devices"):
        print(runtime["devices"], flush=True)
condition = manifest(cfg, {"inventory": discover_checkpoints(cfg["paths"]["models"], cfg["models"]["discovery_depth"]),
                           "gguf_runtime": {k: v for k, v in (runtime or {}).items() if k != "devices"}})
condition.pop("created_utc")
signature = stable_hash(condition)
if meta.get("condition_signature") not in (None, signature):
    raise SystemExit("Code, environment, models or settings changed. Start a new numbered run instead of mixing conditions.")
meta["condition_signature"] = signature
write_json(run / "run.json", meta)
if not (run / "environment.json").exists():
    write_json(run / "environment.json", condition)
if "hf" in backends:
    import torch
    if not torch.cuda.is_available() or cfg["models"]["device"] == "cpu":
        raise SystemExit("HF inference requires visible CUDA and models.device=auto/cuda.")
print(f"Frozen run config: {snapshot}", flush=True)
PY

common=(--config "$runtime_config" --output "$run_dir")
run_logged shared 02_inspect "$python_bin" main.py inspect "${common[@]}"
if [[ "$skip_prepare" -eq 0 ]]; then
    run_logged shared 03_prepare "$python_bin" main.py prepare "${common[@]}"
fi
run_logged shared 04_dataset "$python_bin" - "$run_dir" <<'PY'
import json
import sys
from pathlib import Path
from utils import load_config, write_json
run = Path(sys.argv[1])
cfg = load_config(run / "config.yaml")
data = Path(cfg["paths"]["data"])
report = json.loads((data / "processed/dataset_report.json").read_text())
examples = data / "processed/examples.jsonl"
if not report.get("eligible") or not examples.is_file() or not examples.stat().st_size:
    raise SystemExit("No eligible prepared data. Re-run with preparation enabled after fixing the data schema.")
meta = json.loads((run / "run.json").read_text())
if meta.get("dataset_version") not in (None, report["dataset_version"]):
    raise SystemExit("Prepared dataset version changed. Restore matching data or start a new numbered run.")
meta["dataset_version"] = report["dataset_version"]
write_json(run / "run.json", meta)
if not (run / "dataset_report.json").exists():
    write_json(run / "dataset_report.json", report)
download = data / "raw/download_manifest.json"
if download.is_file() and not (run / "download_manifest.json").exists():
    write_json(run / "download_manifest.json", json.loads(download.read_text()))
print("Dataset version:", report["dataset_version"], "| Eligible:", report["eligible"])
PY
run_logged shared 05_index "$python_bin" main.py index "${common[@]}"

selection=()
if [[ "$limit" != all ]]; then selection=(--limit "$limit"); fi
run_options=()
if [[ "$retry_errors" -eq 1 ]]; then run_options+=(--retry-errors); fi
if [[ "$no_cache" -eq 1 ]]; then run_options+=(--no-cache); fi
families=("$model")
if [[ "$model" == all ]]; then families=(qwen phi llama); fi

model_state() {
    "$bootstrap_python" - "$run_dir" "$1" "$2" "$attempt_id" <<'PY'
import sys
from pathlib import Path
from utils import update_run_model
run, family, state, attempt = sys.argv[1:]
update_run_model(Path(run), family, status=state, attempt_id=attempt, logs=f"logs/{attempt}/{family}")
PY
}
any_failed=0
for family in "${families[@]}"; do
    family_failed=0
    model_state "$family" running
    if ! run_logged "$family" 01_generate env "FINANCIAL_BACKEND_LOG_DIR=$attempt_dir/$family" "$python_bin" main.py run --model "$family" --system baseline "${selection[@]}" "${common[@]}" "${run_options[@]}"; then
        family_failed=1
    fi
    if ! run_logged "$family" 02_evaluate "$python_bin" main.py evaluate --model "$family" "${common[@]}"; then
        family_failed=1
    fi
    if ! run_logged "$family" 03_report "$python_bin" main.py report --model "$family" "${common[@]}"; then
        family_failed=1
    fi
    if ! run_logged "$family" 04_check "$bootstrap_python" - "$run_dir" "$family" "$attempt_id" <<'PY'
import json
import re
import sys
from pathlib import Path
from utils import update_run_model
run, family, attempt = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
log = run / "logs" / attempt / family / "01_generate.log"
text = log.read_text()
receipt = None
for match in reversed(list(re.finditer(r"(?m)^\{", text))):
    try:
        obj = json.loads(text[match.start():])
    except json.JSONDecodeError:
        continue
    if isinstance(obj, dict) and "runs" in obj:
        receipt = obj
        break
if receipt is None:
    raise SystemExit("No final generation receipt; inspect this attempt's generation log.")
entries = [r for r in receipt["runs"] if r["model"] == family]
counts = {}
for entry in entries:
    for status, count in entry.get("status_counts", {}).items():
        counts[status] = counts.get(status, 0) + count
cohorts = [r["cohort_id"] for r in entries if r.get("cohort_id")]
update_run_model(run, family, status_counts=counts, cohort_ids=cohorts)
print(f"{family} baseline:", json.dumps(counts))
if not counts.get("ok") or any(count for state, count in counts.items() if state not in {"ok", "excluded", "invalid"}):
    raise SystemExit("No completed answers or eligible examples failed; reports and logs remain saved.")
PY
    then
        family_failed=1
    fi
    if [[ "$family_failed" -eq 0 ]]; then
        model_state "$family" completed
    else
        model_state "$family" failed
        any_failed=1
    fi
done

if [[ "$model" == all ]]; then
    if ! run_logged shared 06_evaluate_all "$python_bin" main.py evaluate --model all "${common[@]}"; then any_failed=1; fi
    if ! run_logged shared 07_report_all "$python_bin" main.py report --model all "${common[@]}"; then any_failed=1; fi
fi
printf '\nSaved outputs: %s\nRun status: %s/run.json\nNotebook: %s/baseline_summary.ipynb\n' "$run_dir" "$run_dir" "$project_dir" | tee -a "$status_log"
if [[ "$any_failed" -ne 0 ]]; then exit 1; fi
