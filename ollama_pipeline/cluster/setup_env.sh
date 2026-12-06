#!/bin/bash -l
# One-time Python environment for run_guard.py on Great Lakes.
# Run on a login node from the ollama_pipeline folder:
#     bash cluster/setup_env.sh
# Overrides: VENV, PY_MODULE, TORCH_INDEX.
set -euo pipefail

VENV="${VENV:-$HOME/venvs/guard595}"
PY_MODULE="${PY_MODULE:-python}"                      # `module avail python` lists versions
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu126}"

[[ -f run_guard.py ]] || { echo "Run this from the ollama_pipeline folder." >&2; exit 2; }
module load "$PY_MODULE"
python3 - <<'PY'
import sys
if sys.version_info < (3, 10):
    sys.exit(f"Python {sys.version.split()[0]} is too old; load a python module >= 3.10 (PY_MODULE=...).")
PY

[[ -x "$VENV/bin/python" ]] || python3 -m venv "$VENV"
# The venv's python links to the module's libpython, so every later use must load the same module.
# Save its exact name (with version); guard.slurm and fetch_gguf.sh load it from this file.
module -t list 2>&1 | grep -iE '^python[^/]*/' | head -1 > "$VENV/python_module"
[[ -s "$VENV/python_module" ]] || echo "$PY_MODULE" > "$VENV/python_module"
echo "Python module for this venv: $(cat "$VENV/python_module")"
"$VENV/bin/python" -m pip install --upgrade pip
"$VENV/bin/python" -m pip install torch --index-url "$TORCH_INDEX"
"$VENV/bin/python" -m pip install -r requirements.txt -r ../requirements.txt

# Download the LettuceDetect model now: the Slurm job runs with HF_HUB_OFFLINE=1.
"$VENV/bin/python" - <<'PY'
from huggingface_hub import snapshot_download
from guard import DETECTOR_MODEL
print("cached", DETECTOR_MODEL, "at", snapshot_download(DETECTOR_MODEL))
PY

"$VENV/bin/python" tests/test_run_guard.py
echo "Environment ready: $VENV"
echo "Before using it by hand in a new shell: module load $(cat "$VENV/python_module")"
