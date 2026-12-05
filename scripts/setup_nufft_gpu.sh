#!/usr/bin/env bash

# Install Kine and build jax-finufft with GPU support
set -euo pipefail

repo_dir="${1:-$(cd "$(dirname "$0")/.." && pwd)}"
python_bin="${PYTHON:-python}"
cuda_compiler="${CUDACXX:-nvcc}"

# 1) Check if CUDA 12 or 13 compiler is available
if ! command -v "$cuda_compiler" >/dev/null; then
    echo "CUDA compiler not found. Load CUDA and rerun." >&2
    exit 1
fi
export CUDACXX="$(command -v "$cuda_compiler")"
export PATH="$(dirname "$CUDACXX"):$PATH"

cuda_major=$("$CUDACXX" --version | sed -n 's/.*release \([0-9]*\)\..*/\1/p')
case "$cuda_major" in
    12|13) ;;
    *) echo "Use a CUDA 12 or 13 compiler." >&2; exit 1 ;;
esac

# 2) Detect GPUs and check CUDA compatibility
cuda_arch=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | tr -d '. ' | sort -u | paste -sd ';' -)

# Older GPUs need CUDA 12
if [[ "$cuda_major" == 13 ]]; then
    for arch in ${cuda_arch//;/ }; do
        if (( arch < 75 )); then
            echo "CUDA 13 does not support this GPU. Use CUDA 12." >&2
            exit 1
        fi
    done
fi
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-2}"

# 3) Install JAX and build tools before building jax-finufft
"$python_bin" -m pip install -q -c "$repo_dir/requirements.txt" \
    "jax[cuda${cuda_major}]" cmake ninja scikit-build-core nanobind setuptools-scm

# 4) Rebuild with CUDA enabled
nufft_requirement=$(sed -n '/^jax-finufft==/p' "$repo_dir/requirements.txt")
"$python_bin" -m pip install --force-reinstall --no-build-isolation --no-cache-dir --no-deps \
    --no-binary=jax-finufft \
    -Ccmake.define.JAX_FINUFFT_USE_CUDA=ON \
    "-Ccmake.define.CMAKE_CUDA_COMPILER=$CUDACXX" \
    "-Ccmake.define.CMAKE_CUDA_ARCHITECTURES=$cuda_arch" \
    "$nufft_requirement"

# 5) Install remaining dependencies and Kine
"$python_bin" -m pip install -q -r "$repo_dir/requirements.txt"
"$python_bin" -m pip install -q --no-deps -e "$repo_dir"

# 6) Check NUFFT forward and backward passes on GPU
"$python_bin" "$repo_dir/scripts/check_nufft_gpu.py"
