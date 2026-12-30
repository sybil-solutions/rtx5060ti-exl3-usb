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

if [ "$(uname -s)" = "Darwin" ] && command -v clang++ >/dev/null 2>&1; then
  clang++ -O3 -mcpu=native -std=c++17 -shared -fPIC -o host/libqwen4_host.dylib host/qwen4_host.cpp
  clang++ -O3 -mcpu=native -std=c++17 -shared -fPIC -o host/libinkling2_host.dylib host/inkling2_host.cpp
  clang++ -O3 -mcpu=native -std=c++17 -shared -fPIC -o host/libcascade3_host.dylib host/cascade3_host.cpp
fi

echo "Setup complete. Activate with: source .venv/bin/activate && DEV=USB+NV PYTHONPATH=./tinygrad:. python3 serve_5060ti.py ..."
