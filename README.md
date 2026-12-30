# rtx5060ti-exl3-usb

Bare-metal Blackwell (`sm_120`) EXL3 inference runner for a single **NVIDIA GeForce RTX 5060 Ti 16GB** connected to an Apple-silicon **Mac mini M4** over a **tinygrad Chestnut ASM2464 USB4 dock** (`DEV=USB+NV`, no NVIDIA macOS kernel driver).

All 11 custom CUDA 13.0 `sm_120` cubins ship precompiled in [`cubins/`](./cubins/) alongside full CUDA sources in [`kernels/`](./kernels/) — every kernel compiles with **0 bytes stack frame and 0 bytes register spill**.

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

### 3. `Qwen4-35B-A3B` (EXL3 3.17bpw) + `DFlash-2` (W8A8 INT8, `BLK=8`) + Mac mini NEON Engram (200K Sparse QSA)
- **Pinned target:** `turboderp/Qwen4-35B-A3B-exl3@3.17bpw_h4_ng8` (`13.18 GiB` VRAM, 100% resident, 0 expert offload; K=6 `embed_tokens` + 19.37 GiB `F_NOCACHE=1` Engram w/ 2 GiB 4-way RAM cache on Apple M4 NEON in [`host/qwen4_host.cpp`](./host/qwen4_host.cpp))
- **Pinned drafter:** `RadixArk/Qwen4-35B-A3B-Dflash2` (`266.4 MiB` W8A8 INT8 + SWA-2048 VRAM; 242.5 MiB bilinear selector codebooks mmap'd in Mac RAM)
- **Total VRAM:** **`14.87 GiB / 15.55 GiB`** (`15.02 GiB` with 2-slot 75.6 MiB GPU-to-GPU prefix cache) including **200K (`204,800`) Q4 Block-4 Sparse QSA KV** + FP32 GDN recurrent state
- **Key kernels (0 bytes stack, 0 bytes spill):** Zero-LUT FP16x2 128-thread parallel-softmax QSA FlashDecoding, Tensor-Core `mma.m16n8k16` Shared-K-Pool Block-4 indexer + vectorized `uint4` Radix Top-512, `M_TILE=64` 7-bit dense EXL3 prefill, `TN=256` deterministic Grouped Split-K MoE, `M32xN32` / `N16` W8A8 INT8 TC GEMMs + `D_TILE=32` HC up-mix, fused `h2d_pre`/`d2h_collect` zero-round-trip USB4 pipelining (`TGCU_POKE1=15 TGCU_TS_G=64 TGCU_TS_C=64`)
- **Lossless gate:** **6/6 prompts `128/128` 100% bit-exact match** vs `M=1` baseline
- **Short context (DFlash-2 `BLK=8`, `verify8=15.41 ms` GPU, `commit_draft=2.50 ms` GPU, `20.6–21.6 ms/round` wall):**
  - Base `M=1`: **`83.9 tok/s`** (`+44.7%` vs `58.0` baseline)
  - Fib-Code: **`255.1 tok/s`** (`AL=5.61`, `128/128` exact)
  - Math-Think: **`203.4 tok/s`** (`AL=4.62`, `128/128` exact)
  - Fib-Think: **`189.3 tok/s`** (`AL=4.13`, `128/128` exact)
  - Prose-Think: **`161.9 tok/s`** (`AL=3.46`, `128/128` exact)
  - Prose-Fast: **`106.5 tok/s`** (`AL=2.19`, `128/128` exact)
- **Prefill & Live 200,000-Token NIAH (`Q4` Sparse QSA):**
  - Warm Prefill: **1K `1,957 tok/s`** | **4K `1,802 tok/s`** | **16K `1,705 tok/s`** | **200K `1,652 tok/s` (`121.1s`)**
  - **200,000-Token NIAH:** **`PASS` (`EMERALD-FALCON-9472` verbatim)**
  - **Sustained Decode @ 200,000 tokens:** **`206.9 tok/s`** (`25.58 ms/rnd`, `AL=5.50`)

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
# Qwen4-35B-A3B (EXL3 3.17bpw) + DFlash-2 + Mac mini NEON Engram at 200K ctx (Q4)
clang++ -O3 -mcpu=apple-m4 -std=c++17 -shared -fPIC -o host/libqwen4_host.dylib host/qwen4_host.cpp
DEV=USB+NV TGCU_POKE1=15 TGCU_TS_G=64 TGCU_TS_C=64 PYTHONPATH=./tinygrad:. python3 serve_5060ti.py \
  --model qwen4-35b-a3b \
  --model-dir ~/models/qwen4-35b-a3b-exl3-3.17bpw \
  --draft-dir ~/models/qwen4-35b-a3b-dflash2 \
  --served-name qwen4-35b-a3b \
  --kv q4 \
  --max-ctx 204800 \
  --host 127.0.0.1 --port 8080
```

## Benchmarks & Evidence
- [`qwen4_wave3_results.json`](./qwen4_wave3_results.json) — Live Wave 3.2 Qwen4-35B-A3B + DFlash-2 + 200K NIAH measurements
- [`muse_v3_max_results.json`](./muse_v3_max_results.json) — Live V3 maxed Muse-Glimmer-1.5-30B + DFlash-2 measurements
- [`inkling2_v3_max_results.json`](./inkling2_v3_max_results.json) — Live V3 maxed Inkling-2-Mini + bundled 3-layer MTP/DFlare measurements
- [`bench_muse_v3_max.py`](./bench_muse_v3_max.py) & [`bench_inkling2_v3_max.py`](./bench_inkling2_v3_max.py) — Exact benchmark harnesses
