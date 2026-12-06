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
"$VENV/bin/python" -m pip install --upgrade pip
"$VENV/bin/python" -m pip install torch --index-url "$TORCH_INDEX"
"$VENV/bin/python" -m pip install -r requirements.txt -r ../requirements.txt

# Download the LettuceDetect model now: the Slurm job runs with HF_HUB_OFFLINE=1.
"$VENV/bin/python" - <<'PY'
from huggingface_hub import snapshot_download
from guard import DETECTOR_MODEL
print("cached", DETECTOR_MODEL, "at", snapshot_download(DETECTOR_MODEL))
PY

"$VENV/bin/python" -m pytest -q tests/test_run_guard.py
echo "Environment ready: $VENV"
