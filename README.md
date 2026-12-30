# rtx5060ti-exl3-usb

Bare-metal Blackwell (`sm_120`) EXL3 inference runner for a single **NVIDIA GeForce RTX 5060 Ti 16GB** connected to an Apple-silicon **Mac mini M4** over a **tinygrad Chestnut ASM2464 USB4 dock** (`DEV=USB+NV`, no NVIDIA macOS kernel driver).

All 16 custom CUDA 13.0 `sm_120` cubins ship precompiled in [`cubins/`](./cubins/) alongside full CUDA sources in [`kernels/`](./kernels/) and Apple M4 ARM64 NEON host libraries in [`host/`](./host/).

## Supported Models & Verified Benchmarks

Measured live on **Mac mini M4 (16 GB RAM)** + **Chestnut ASM2464 USB4** + **PNY GeForce RTX 5060 Ti 16GB** (`GB206`, 36 SMs, `2541.4 MHz`, **`432.7 GB/s` measured GDDR7 = 96.6% of 448 GB/s peak**, `15.55 GiB` usable VRAM).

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

### 2. `thinkingmachines/Inkling-2-Mini` (EXL3 3.60bpw) + Bundled 3-Layer `MTP/DFlare` + `MarkovHead` (Wave 4.1 · 262K / 256K ctx)
- **Pinned weights:** `turboderp/Inkling-2-Mini-exl3@91947fcbe5fc5a5486ca85f23979d39808a4d58f` (`10.898 GiB` target + `0.311 GiB` MTP + `0.164 GiB` 42× SWA + `2.250 GiB` 262K Q4 LMCubic KV + `0.188 GiB` 262K MTP L1 K3V2 KV + `0.296 GiB` 1-bit POPC/INT4 draft head = **`14.106 GiB / 15.55 GiB`** resident; mul1 embeddings decoded on Apple M4 NEON in [`host/inkling2_host.cpp`](./host/inkling2_host.cpp), `0.029 ms` for `M=5`)
- **Key Wave 4.1 kernels (0 bytes stack, 0 bytes spill in `inkling2_exl3_sm120.cubin` & `inkling2_fast_kv_sm120.cubin`):**
  - `TN=384` Dual Gate+Up + Down 3.5-bit Grouped MoE (`360.5 GB/s`, `-34.9 ms` at `M=128`), `M=64/128` 7-bit dense EXL3 prefill, exact looped cross-pass restart (`stack[5]=stack[3], stack[6]=stack[0], stack[0]=stack[2]`)
  - Wave 1.5 Quarter-Warp Softmax + `tid^4` Paired-V `sh_vp` 262K Global KV (`300 GB/s`, `2.73×` faster) & 40× SWA-1024 (`0.79 ms`, `3.63×` faster), Fused Q/K/R/V Norm+Clip (`-144` launches/step)
  - 1-Bit Per-32-Dim-Word 5-Bit `__popc()` Full-200K Draft Screener (`0.156 ms`, `370 GB/s`) + Group-32 INT4 Re-rank (`0.035 ms`, `4.09×` faster than 5-bit EXL3 unembed) with online top-1 softmax confidence for self-calibrating adaptive `verify_K ∈ {2..6}` (capped `≤ 5` for `pos ≥ 16K` so 262K KV stays single-pass)
  - Fused 2-sync `commit_and_draft` (`draft_k ∈ {3, 6}`), exact official `chat_template.jinja` (`<|content_thinking|>`, `<|content_invoke_tool_json|>`, EOS `200006`), and 2-slot GPU-to-GPU VRAM prefix cache
- **Short-context decode (Base `M=1` = `66.2 tok/s`):**
  - Tools (`get_weather`): **`149.06 tok/s`** (`acc=4.00`, `ver=22.16 ms`, `cmd=4.33 ms`)
  - Reasoning (`130`): **`145.18 tok/s`** (`acc=3.80`, `ver=21.48 ms`, `cmd=4.30 ms`)
  - Code (Dijkstra): **`120.11 tok/s`** (`acc=3.02`, `ver=20.83 ms`, `cmd=4.27 ms`, `+27.0%` vs V3 Max)
  - Math (Train): **`101.33 tok/s`** (`acc=2.49`, `ver=20.26 ms`, `cmd=4.28 ms`, `+31.0%` vs V3 Max)
  - Prose (Hydrothermal): **`80.75 tok/s`** (`acc=1.82`, `ver=18.60 ms`, `cmd=3.98 ms`)
  - Lighthouse (1024t creative fiction): **`71.01 tok/s`** (`acc=1.57`, `ver=18.12 ms`, `cmd=3.91 ms`)
- **Warm `M=128` Prefill & Live 262,144-Token (`256K`) Needle-in-a-Haystack:**
  - Warm Prefill: **1K `1,359.0 tok/s`** | **4K `1,365.7 tok/s`** | **16K `1,303.9 tok/s`** (**7.2×** faster than V3 Max `189 tok/s`!)
  - **Live 262,144-Token NIAH (`261,600` prompt tokens, needle at `pos=78,462`, `183,138` tokens back):** **`PASS` (`38.417 PSU` verbatim)** · **`606.1 tok/s`** prefill (`431.6s`) · **`80.92 tok/s`** sustained spec decode (`acc=2.93`, `ver=30.12 ms`, `cmd=6.03 ms`) · **`41.86 tok/s`** Base `M=1`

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

### 4. `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` (EXL3 SC-3.0bpw-H5) + Causal `DFlash-2` (EXL3 8.0bpw, `BLK=8`, **1,048,576 / 1M Native Context**)
- **Pinned target:** `Honkware/Nemotron-Labs-Cascade-3-30B-A3B-exl3-SC-3.0bpw-H5@b14ffa843c16c0681eb40739306cb5d0ae624e70` (`12.066 GiB` VRAM, 100% resident including all 52 layers: 23 Mamba-2 + 23 128E top-6 ReLU² MoE [5,888 routed experts at 2.0/2.5/3.0/3.5 bpw] + 6 NoPE GQA Attention + GPU-resident BF16 embeddings `672 MiB`, `kl_div=0.0423`, `ppl=8.616` vs `8.359` FP16)
- **Pinned drafter:** `leventct/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2-EXL3-8.0bpw@1db54525569d42d426526d58fb274b5eda44338e` (`453.7 MiB` VRAM incl. 5× SWA-2048 causal rings; 128 MiB rank-256 bilinear selector codebooks on Apple M4 NEON in [`host/cascade3_host.cpp`](./host/cascade3_host.cpp))
- **Total VRAM:** **`14.350 GiB / 15.55 GiB`** (`14.46 GiB` with 2-slot 57.7 MiB 32-token GPU-to-GPU prefix cache) including **full 1,048,576-token (`1M`) Q4 Paged Hadamard-32 NoPE KV** + all 23 FP32 Mamba-2 recurrent states (`47.7 MiB`)
- **Key Wave 3 kernels (0 bytes stack, 0 bytes spill in `cascade3_ops_sm120.cubin`, `cascade3_moe_gemv_sm120.cubin`, `cascade3_moe_sm120.cubin`):**
  - Register-streaming & 2-k-row batched `cp.async` Blackwell FP32 MoE GEMV across all 4 mixed bitwidths (`2.0/2.5/3.0/3.5` bpw `mul1`) with fused `ReLU²` + pad-zero (`52–64` regs, `0` spills; `M=1` `ks=2` = `1.72 ms`, `297 GB/s`) + Hybrid Verify (`cnt==1` singletons in FP32 MoE GEMV, `cnt>=2` shared experts in Tensor Core Grouped MMA)
  - Register-resident Mamba-2 selective scan (`8` FP32 state regs/thr, `0.25 ms` across 23L) + fused all-23-layer Mamba-2 commit (`0.256 ms`, `359 GB/s`) + 32-CTA parallel split-expert top-6 router (`0.21 ms`) + fused residual-add RMSNorm
  - **1-Roundtrip Fused `verify + commit + draft` CUDA graphs** with GPU-resident BF16 embeddings and zero-`h2d` BAR1 `mapped_mv` + `d2h_arm` pipelining (cuts USB4 overhead by `0.80 ms/step`)
  - Adaptive cumulative stopping (`tau=0.35`) + low-acceptance M=1 fast-lane + official `chat_template.jinja` (`<think>` + XML `<tool_call>`) + 32-token-aligned 2-slot GPU prefix cache
- **Decode Speed (Full 1M KV allocated, `59.2s` cold load):**
  - Base `M=1`: **`128.4 tok/s`** (`+64.2%` vs `78.2` baseline)
  - Reasoning (`thinking=True`, `cum:0.35`): **`251.5–252.0 tok/s`** (`1.96×`, `4.68 tok/rnd`, **`160/160` bit-exact parity**; `fix:7`: **`252.1 tok/s`**, `5.48 tok/rnd`)
  - Math (`thinking=True`): **`209.5 tok/s`** (`1.64×`, `3.90 tok/rnd`) | Math (direct): **`167.9 tok/s`** (`1.31×`, `2.96 tok/rnd`)
  - Code (direct): **`148.0–156.5 tok/s`** (`2.51–2.61 tok/rnd`) | Code (`thinking=True`): **`135.5 tok/s`**
  - Prose (direct): **`115.8–122.5 tok/s`** (with adaptive M=1 fast-lane)
- **Warm `M=128` Prefill & Live Long-Context Needle-in-a-Haystack (`Q4` Hadamard-32 NoPE KV):**
  - Warm Prefill: **1K `1,781.6 tok/s`** | **4K `1,893.7 tok/s`** | **16K `1,879.0 tok/s`** | **64K `1,637.4 tok/s`**
  - **131,072-Token (`128K`) NIAH:** **`PASS` (`TITANIUM-PHOENIX-8492` verbatim)** @ **`1,389.4 tok/s`** prefill (`94.3s`)
  - **262,140-Token (`256K`) NIAH:** **`PASS` (`TITANIUM-PHOENIX-8492` verbatim)** @ **`1,043.6 tok/s`** prefill (`251.2s`)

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

# Inkling-2-Mini (EXL3 3.60bpw) + bundled 3-layer MTP/DFlare at 262K (256K) ctx (Q4, adaptive verify_K in 2..6)
clang++ -O3 -mcpu=apple-m4 -std=c++17 -shared -fPIC -o host/libinkling2_host.dylib host/inkling2_host.cpp
DEV=USB+NV TGCU_POKE1=15 TGCU_TS_G=64 TGCU_TS_C=64 PYTHONPATH=./tinygrad:. python3 serve_5060ti.py \
  --model inkling-2-mini \
  --model-dir data/model \
  --served-name inkling-2-mini \
  --kv q4 \
  --max-ctx 262144 \
  --verify-k 6 \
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
# Nemotron-Labs-Cascade-3-30B-A3B (EXL3 SC-3.0bpw-H5) + Causal DFlash-2 (EXL3 8.0bpw) at full 1M ctx (Q4)
clang++ -O3 -mcpu=apple-m4 -std=c++17 -shared -fPIC -o host/libcascade3_host.dylib host/cascade3_host.cpp
DEV=USB+NV TGCU_CODE_MIB=24 TGCU_MAPPED_MIB=4 TGCU_POKE1=15 TGCU_TS_G=64 TGCU_TS_C=64 PYTHONPATH=./tinygrad:. python3 serve_5060ti.py \
  --model cascade-3 \
  --model-dir ~/models/nemotron-cascade-3-30b-a3b-exl3-sc3.0bpw \
  --draft-dir ~/models/nemotron-cascade-3-30b-a3b-dflash2-exl3-8bpw \
  --served-name nemotron-cascade-3-30b-a3b \
  --kv q4 \
  --max-ctx 1048576 \
  --host 127.0.0.1 --port 8080
```

## Benchmarks & Evidence
- [`cascade3_wave3_results.json`](./cascade3_wave3_results.json) — Live Wave 3 Nemotron-Labs-Cascade-3-30B-A3B + Causal DFlash-2 + 1M-ctx / 262K NIAH measurements
- [`inkling2_wave4_results.json`](./inkling2_wave4_results.json) — Live Wave 4.1 Inkling-2-Mini + Adaptive MTP + 262K NIAH measurements
- [`qwen4_wave3_results.json`](./qwen4_wave3_results.json) — Live Wave 3.2 Qwen4-35B-A3B + DFlash-2 + 200K NIAH measurements
- [`muse_v3_max_results.json`](./muse_v3_max_results.json) — Live V3 maxed Muse-Glimmer-1.5-30B + DFlash-2 measurements
- [`inkling2_v3_max_results.json`](./inkling2_v3_max_results.json) — Live V3 maxed Inkling-2-Mini + bundled 3-layer MTP/DFlare measurements
- [`bench_inkling2_wave4.py`](./bench_inkling2_wave4.py), [`bench_muse_v3_max.py`](./bench_muse_v3_max.py), [`bench_inkling2_v3_max.py`](./bench_inkling2_v3_max.py) — Exact benchmark harnesses
