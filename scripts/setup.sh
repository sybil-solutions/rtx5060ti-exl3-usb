#!/usr/bin/env bash
set -euo pipefail

# Sets up the Chestnut ASM2464 USB4 + tinygrad environment for RTX 5060 Ti 16GB on Apple Silicon macOS.
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

if [ ! -d tinygrad ]; then
  git clone --depth 1 https://github.com/tinygrad/tinygrad.git
fi
pip install -e ./tinygrad
python3 patch_tg_b5060.py ./tinygrad
python3 patch_ip_b5060.py ./tinygrad

echo "Setup complete. Activate with: source .venv/bin/activate && DEV=USB+NV PYTHONPATH=./tinygrad:. python3 serve_5060ti.py ..."
