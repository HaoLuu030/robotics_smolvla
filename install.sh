#!/usr/bin/env bash

set -euo pipefail

# Define environment location
ENV_PATH="${SO101_ISAAC_PREFIX:-$HOME/miniconda3/envs/so101-isaac}"
cd -- "$(dirname -- "$0")"

# Check prerequisites
command -v conda >/dev/null || {
    echo "Error: Conda is not installed or not accessible."
    exit 1
}

command -v git >/dev/null || {
    echo "Error: Git is not installed."
    exit 1
}

git lfs version >/dev/null || {
    echo "Install git-lfs and run git lfs install before continuing." >&2
    exit 1
}

# Protect existing environments
if [ -e "$ENV_PATH" ]; then
    echo "Environment already exists: $ENV_PATH"
    echo "Installation stopped to protect the existing environment."
    exit 1
fi

echo "[1/6] Initializing Git submodules..."

git submodule update --init --recursive
git -C so101-tabletop-isaac lfs pull
model="so101-tabletop-isaac/so101_new_calib/configuration/so101_new_calib_base.usd"
if [[ ! -s "$model" ]] || grep -aq '^version https://git-lfs.github.com/spec/' "$model"; then
    echo "The robot model is missing. Check Git LFS access to the simulation submodule." >&2
    exit 1
fi

echo "[2/6] Creating Conda environment..."

conda env create \
    --prefix "$ENV_PATH" \
    --file environment.yml

echo "[3/6] Installing PyTorch with CUDA 13.0..."

conda run --no-capture-output --prefix "$ENV_PATH" \
    python -m pip install --upgrade pip

conda run --no-capture-output --prefix "$ENV_PATH" \
    python -m pip install \
    torch==2.11.0 \
    torchvision==0.26.0 \
    torchaudio==2.11.0 \
    --index-url https://download.pytorch.org/whl/cu130

echo "[4/6] Installing project dependencies..."

conda run --no-capture-output --prefix "$ENV_PATH" \
    python -m pip install -r requirements.txt

echo "[5/6] Checking dependency consistency..."

conda run --prefix "$ENV_PATH" \
    python -m pip check

echo "[6/6] Checking GPU accessibility..."

conda run --prefix "$ENV_PATH" python -c "
import torch

print('PyTorch:', torch.__version__)
print('CUDA:', torch.version.cuda)
print('GPU available:', torch.cuda.is_available())

assert torch.version.cuda == '13.0', 'Incorrect CUDA build'
assert torch.cuda.is_available(), 'GPU is not accessible'
"

echo "Installation completed successfully."
echo "Activate the environment with:"
echo "conda activate \"$ENV_PATH\""
