# rtx5060ti-exl3-usb

Bare-metal Blackwell (`sm_120`) EXL3 inference runner for a single **NVIDIA GeForce RTX 5060 Ti 16GB** connected to an Apple-silicon **Mac mini M4** over a **tinygrad Chestnut ASM2464 USB4 dock** (`DEV=USB+NV`, no NVIDIA macOS kernel driver).

All 9 custom CUDA 13.0 `sm_120` cubins ship precompiled in [`cubins/`](./cubins/) alongside full CUDA sources in [`kernels/`](./kernels/) — every kernel compiles with **0 bytes register spill**.

## Supported Models & Verified V3 Maxed-Out Benchmarks

Measured live on **Mac mini M4 (16 GB RAM)** + **Chestnut ASM2464 USB4** + **PNY GeForce RTX 5060 Ti 16GB** (`GB206`, 36 SMs, `2541.4 MHz`, **`432.7 GB/s` measured GDDR7 = 96.6% of 448 GB/s peak**, `15.65 GiB` usable VRAM).

### 1. `meta-models/Muse-Glimmer-1.5-30B` (EXL3 3.0bpw) + `DFlash-2` (EXL3 2.8bpw)
- **Pinned target:** `Honkware/Muse-Glimmer-1.5-30B-exl3-3.0bpw@2600ac8401df57be7d25137731a1b27251adedd6` (`9.75 GiB` VRAM; embeddings mmap'd in Mac RAM)
- **Pinned drafter:** `Honkware/Muse-Glimmer-1.5-30B-assistant-exl3-2.8bpw@9215c93162615cad34573c56b4492fe22f1e6542` (`1.08 GiB` VRAM incl. 40 MiB SWA; rank-256 selector codebooks mmap'd in Mac RAM)
- **Lossless gate:** `128/128` 100% bit-exact match vs `M=1` baseline
- **Short context (DFlash-2 `K=16`, `draft=10.95 ms`, `verify16=47.71 ms`, `kv_upd=1.89 ms`):**
  - Base `M=1`: **`24.62 tok/s`**
  - Math: **`69.01 tok/s`** (`avg_acc=4.29`, `3.29×` vs V1)
  - Code: **`59.52 tok/s`** (128t) / **`55.87 tok/s`** (160t, `avg_acc=3.38`)
  - Prose: **`35.39 tok/s`** (`avg_acc=2.18`)
- **Live 200,000-token context (`paged_attn_tc_h32_warp8_ind`, 0 spill):**
  - **200K `Q4`** (`11.75 / 15.65 GiB`): `M=1=22.12`, `pf16=234.3`, Math **`52.59`**, Code **`41.49`**, Prose **`26.71 tok/s`**
  - **200K `K3V2`** (`11.52 / 15.65 GiB`): `M=1=22.24`, `pf16=236.5`, Math **`52.92`**, Code **`41.75`**, Prose **`26.88 tok/s`**
- **Live 1,000,000-token (`1M`) context (`K3V2`, `13.38 / 15.65 GiB`):**
  - `M=1=15.75`, `pf16=105.6`, Math **`26.04`**, Code **`20.53`**, Prose **`13.23 tok/s`**

### 2. `thinkingmachines/Inkling-2-Mini` (EXL3 3.60bpw) + Bundled 3-Layer `MTP/DFlare` + `MarkovHead`
- **Pinned weights:** `turboderp/Inkling-2-Mini-exl3@91947fcbe5fc5a5486ca85f23979d39808a4d58f` (`10.90 GiB` target + `0.16 GiB` SWA + `0.46 GiB` bundled MTP & L1 200K K3V2 KV; mul1 embeddings mmap'd in Mac RAM)
- **Key V3 kernels:** Grouped MoE (`inkling_moe_group_slots` + `exl3_moe_grouped_splitk_kernel`, 0 spill, `maxerr=0.0`), parallel `MessageGate` + NaN-guarded parallel `Router` (`64/64` exact), TC-SWA, `inkling_paged_attn_tc_h32_rel_b8_ind` (0 spill, `maxerr=0.0`), exact `CausalConv` rollback (`<10 µs`), optimal `verify_K=5`
- **Real 2,696-token NIAH (`Hybrid-Pass` + MTP `K=5`):** **`PASS` (`4.738°C`)** at **`97.05 tok/s`** decode (`avg_acc=3.94`, `prefill=190.7 tok/s`)
- **Short context (`K=5`, `draft=6.50 ms`, `verify5=28.90 ms`, `commit+kv=1.13 ms`):**
  - Base `M=1`: **`60.96 tok/s`** (`+76.3%` vs V1)
  - Code: **`94.55 tok/s`** (`avg_acc=3.52`, `2.73×` vs V1)
  - Math: **`77.33 tok/s`** (`avg_acc=2.88`)
  - Prose: **`69.71 tok/s`** (`avg_acc=2.67`)
- **Live 200,000-token context (`rel_b8_ind` + Grouped MoE + 200K MTP L1 KV):**
  - **200K `Q4`** (`13.39 / 15.65 GiB`): `M=1=38.79`, `pf8=189.0`, Code **`67.86`**, Math **`55.52`**, Prose **`51.47 tok/s`**
  - **200K `K3V2`** (`12.82 / 15.65 GiB`): `M=1=40.13`, `pf8=188.2`, Code **`67.42`**, Math **`55.16`**, Prose **`51.14 tok/s`**
  - **200K `Hybrid-Pass`** (`12.97 / 15.65 GiB`, Q4 outer L5/L23 + K3V2 looped L11/L17, `cos=0.9927`): `M=1=39.89`, `pf8=140.1`, Code **`57.89`**, Math **`47.36`**, Prose **`43.91 tok/s`**

## Quick Start

```bash
./scripts/setup.sh
source .venv/bin/activate

# Muse-Glimmer-1.5-30B (EXL3 3.0bpw) + DFlash-2 up to 1M ctx (K3V2)
DEV=USB+NV PYTHONPATH=./tinygrad:. python3 serve_5060ti.py \
  --model muse-glimmer \
  --model-dir data/model \
  --draft-dir data/dflash2 \
  --served-name muse-glimmer-1.5-30b \
  --kv k3v2 \
  --max-ctx 1048576 \
  --host 127.0.0.1 --port 8080

# Inkling-2-Mini (EXL3 3.60bpw) + bundled 3-layer MTP/DFlare at 200K ctx (Q4)
DEV=USB+NV PYTHONPATH=./tinygrad:. python3 serve_5060ti.py \
  --model inkling-2-mini \
  --model-dir data/model \
  --served-name inkling-2-mini \
  --kv q4 \
  --max-ctx 204800 \
  --verify-k 5 \
  --host 127.0.0.1 --port 8080
```

## Benchmarks & Evidence
- [`muse_v3_max_results.json`](./muse_v3_max_results.json) — Live V3 maxed Muse-Glimmer-1.5-30B + DFlash-2 measurements
- [`inkling2_v3_max_results.json`](./inkling2_v3_max_results.json) — Live V3 maxed Inkling-2-Mini + bundled 3-layer MTP/DFlare measurements
- [`bench_muse_v3_max.py`](./bench_muse_v3_max.py) & [`bench_inkling2_v3_max.py`](./bench_inkling2_v3_max.py) — Exact benchmark harnesses
