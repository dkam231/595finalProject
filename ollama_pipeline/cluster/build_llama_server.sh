#!/bin/bash -l
# Build llama-server at the baseline's llama.cpp version for the A40 (spgpu).
#     bash cluster/build_llama_server.sh
# The baseline run used b9148 (`llama-server --version` → 9148 (42532afff)).
# MATCH THE BASELINE BUILD: set CUDA_ARCHS and EXTRA_CMAKE_FLAGS to the flags it was built with.
# Overrides: TAG, SRC, BUILD, CUDA_ARCHS, CUDA_MODULE, BUILD_MODULES, EXTRA_CMAKE_FLAGS, JOBS.
set -euo pipefail

TAG="${TAG:-b9148}"
SRC="${SRC:-$HOME/.local/src/llama.cpp-$TAG}"
BUILD="${BUILD:-build-a40}"
CUDA_ARCHS="${CUDA_ARCHS:-86}"                        # A40 = compute capability 8.6
CUDA_MODULE="${CUDA_MODULE-cuda/12.8.2}"              # same module the baseline loads
BUILD_MODULES="${BUILD_MODULES-gcc cmake}"
EXTRA_CMAKE_FLAGS="${EXTRA_CMAKE_FLAGS:-}"
JOBS="${JOBS:-8}"

for m in $CUDA_MODULE $BUILD_MODULES; do module load "$m"; done
command -v nvcc >/dev/null || { echo "nvcc not found; check CUDA_MODULE." >&2; exit 2; }
# CUDA 12.8 accepts gcc 14 at most; the default gcc module can be newer.
gcc_major="$(gcc -dumpversion | cut -d. -f1)"
if (( gcc_major > 14 )); then
    echo "gcc $(gcc -dumpversion) is too new for nvcc $(nvcc --version | grep -o 'release [0-9.]*')." >&2
    echo "Pick gcc 14 or older from 'module avail gcc', e.g. BUILD_MODULES=\"gcc/13.2.0 cmake\" bash $0" >&2
    exit 2
fi

# A failed configure leaves its compiler choice cached; start that build folder over.
if [[ -f "$SRC/$BUILD/CMakeCache.txt" && ! -x "$SRC/$BUILD/bin/llama-server" ]]; then
    rm -rf -- "$SRC/$BUILD"
fi
if [[ ! -d "$SRC" ]]; then
    git clone --depth 1 --branch "$TAG" https://github.com/ggml-org/llama.cpp "$SRC"
fi
# shellcheck disable=SC2086
# GGML_NATIVE=OFF: the default -march=native targets the build node's CPU, and spgpu nodes differ
# (a build from one node died with "Illegal instruction" on another). OFF still enables AVX, AVX2,
# FMA and F16C. The model runs on the GPU, so this only affects the little work left on the CPU.
cmake -S "$SRC" -B "$SRC/$BUILD" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_NATIVE=OFF \
      -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCHS" -DLLAMA_BUILD_TESTS=OFF $EXTRA_CMAKE_FLAGS
cmake --build "$SRC/$BUILD" --target llama-server -j "$JOBS"

"$SRC/$BUILD/bin/llama-server" --version
# llama-server needs the compiler's libstdc++ at run time: guard.slurm loads the modules saved here.
module -t list 2>&1 | grep -E '^gcc[^/]*/' > "$SRC/$BUILD/bin/runtime_modules" || true
echo "Run-time modules: $(cat "$SRC/$BUILD/bin/runtime_modules")"
echo "llama-server: $SRC/$BUILD/bin/llama-server"
