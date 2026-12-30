#!/usr/bin/env bash
set -euo pipefail
source "$HOME/.chestnut_env"
export PATH="$HOME/.local/bin:$HOME/.local/node/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"
export DEV="USB+NV"
export TGCU_CODE_MIB=24
export TGCU_MAPPED_MIB=4
export TGCU_POKE1=15
export TGCU_TS_G=64
export TGCU_TS_C=64
export PYTHONPATH="$HOME/tg-strata-b5060:$HOME/rtx5060ti-exl3-usb"
TS_IP="$("$HOME/.local/bin/tailscale" ip -4 | head -n1)"
export TAILNET_IP="$TS_IP"

"$HOME/.local/node/bin/node" "$HOME/rtx5060ti-exl3-usb/tailnet_proxy.mjs" &
PROXY_PID=$!
trap 'kill "$PROXY_PID" 2>/dev/null || true' EXIT INT TERM

"$HOME/tinygrad/.venv/bin/python" -u "$HOME/rtx5060ti-exl3-usb/serve_5060ti.py" \
  --model cascade-3 \
  --model-dir "$HOME/models/nemotron-cascade-3-30b-a3b-exl3-sc3.0bpw" \
  --draft-dir "$HOME/models/nemotron-cascade-3-30b-a3b-dflash2-exl3-8bpw" \
  --served-name nemotron-cascade-3-30b-a3b \
  --kv q4 \
  --max-ctx 1048576 \
  --host 127.0.0.1 \
  --port 18080
