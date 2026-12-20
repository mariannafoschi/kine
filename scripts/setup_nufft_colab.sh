#!/usr/bin/env bash

# Run in a Colab GPU runtime, then restart the notebook session
set -euo pipefail

repo_dir="${1:-$(cd "$(dirname "$0")/.." && pwd)}"

# 1) Install FFTW before building jax-finufft
apt-get -qq update
apt-get -qq install -y libfftw3-dev

# 2) Install Jedi (required by Colab's IPython)
"${PYTHON:-python}" -m pip install -q jedi==0.20.1

# 3) Run GPU setup
bash "$repo_dir/scripts/setup_nufft_gpu.sh" "$repo_dir"

echo "Setup complete. Restart the notebook session before importing Kine."
