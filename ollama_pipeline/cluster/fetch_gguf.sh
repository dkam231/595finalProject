#!/bin/bash -l
# Download one GGUF from Hugging Face and check it against the baseline's SHA256.
#     bash cluster/fetch_gguf.sh <hf-repo> <file-in-repo> <sha256> <dest-dir>
# Example:
#     bash cluster/fetch_gguf.sh <org>/<Model>-GGUF <Model>-Q4_K_M.gguf <sha256> ~/gguf/qwen
# Uses the guard environment's Python (VENV) for huggingface_hub.
set -euo pipefail
(( $# == 4 )) || { sed -n 2,6p "$0" >&2; exit 2; }
repo=$1 file=$2 expected=$3 dest=$4
VENV="${VENV:-$HOME/venvs/guard595}"
# The venv's python needs the Python module it was built with (cluster/setup_env.sh saved its name).
[[ -s "$VENV/python_module" ]] && module load "$(cat "$VENV/python_module")"

mkdir -p "$dest"
path="$("$VENV/bin/python" - "$repo" "$file" "$dest" <<'PY'
import sys
from huggingface_hub import hf_hub_download
repo, file, dest = sys.argv[1:]
print(hf_hub_download(repo_id=repo, filename=file, local_dir=dest))
PY
)"
actual="$(sha256sum "$path" | cut -d' ' -f1)"
if [[ "$actual" != "${expected,,}" ]]; then
    echo "SHA256 MISMATCH for $path" >&2
    echo "  expected $expected" >&2
    echo "  actual   $actual" >&2
    exit 1
fi
echo "OK $path"
