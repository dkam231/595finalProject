#!/bin/bash -l
# xVerify-3B-Ib as a Q8_0 GGUF, the grader the baseline used (grading.py, verify_grading.slurm).
# The baseline converted IAAR-Shanghai/xVerify-3B-Ib (safetensors) itself; this does the same with
# the baseline's llama.cpp version (b9148, already cloned by build_llama_server.sh). Run on a login
# node from the ollama_pipeline folder:
#     bash cluster/prepare_xverify.sh
# Overrides: VENV, SRC, DEST, REVISION.
set -euo pipefail

VENV="${VENV:-$HOME/venvs/guard595}"
SRC="${SRC:-$HOME/.local/src/llama.cpp-b9148}"
DEST="${DEST:-$HOME/models/verifiers/xVerify-3B-Ib}"
REVISION="${REVISION:-main}"

[[ -s "$VENV/python_module" ]] && module load "$(cat "$VENV/python_module")"
[[ -f "$SRC/convert_hf_to_gguf.py" ]] || { echo "No llama.cpp source at $SRC (run build_llama_server.sh)." >&2; exit 2; }

# The converter imports the llama.cpp checkout's own gguf-py; it needs these packages besides torch.
"$VENV/bin/python" -m pip install --quiet sentencepiece protobuf "numpy<3"

"$VENV/bin/python" - "$DEST/hf" "$REVISION" <<'PY'
import sys
from huggingface_hub import snapshot_download
path = snapshot_download("IAAR-Shanghai/xVerify-3B-Ib", revision=sys.argv[2], local_dir=sys.argv[1])
print("downloaded to", path)
PY

mkdir -p "$DEST/gguf"
out="$DEST/gguf/xVerify-3B-Ib-Q8_0.gguf"
"$VENV/bin/python" "$SRC/convert_hf_to_gguf.py" "$DEST/hf" --outtype q8_0 --outfile "$out"
sha256sum "$out"
echo "xVerify: $out"
