#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <stddef.h>
#define CEIL_DIVIDE(x, size) (((x) + (size) - 1) / (size))
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#include "exllamav3_ext/util.cuh"
#include "exl3_moe_splitk.cuh"
#include "qwen4_moe_grouped_splitk.cuh"

// Pack up to 1024 routed slots (M <= 128 x top6 = 768) across 128 experts into <= 384 groups of <= 16 tokens each!
// Grid: (1, 1, 1), Block: (128, 1, 1) -> takes ~2 us!
extern "C" __global__ void cas_moe_group_slots_128(
    const int32_t* __restrict__ topk_ids,
    int32_t*       __restrict__ grp_meta,
    int n_slots)
{
  __shared__ int32_t sh_ids[1024];
  __shared__ int32_t sh_cnt[128];
  __shared__ int32_t sh_off[128];
  const int tid = threadIdx.x; // 0..127
  for (int i = tid; i < n_slots; i += 128) sh_ids[i] = topk_ids[i];
  sh_cnt[tid] = 0;
  __syncthreads();

  int cnt = 0;
  for (int i = 0; i < n_slots; ++i) if (sh_ids[i] == tid) cnt++;
  sh_cnt[tid] = cnt;
  __syncthreads();

  if (tid == 0) {
    int u = 0, off = 0;
    for (int ex = 0; ex < 128; ++ex) {
      int c = sh_cnt[ex];
      sh_off[ex] = off;
      if (c > 0) {
        int rem = c, cur_off = off;
        while (rem > 0) {
          int take = (rem > 16) ? 16 : rem;
          grp_meta[1 + u] = ex;
          grp_meta[1 + QW4_MAX_GRPS + u] = cur_off;
          grp_meta[1 + 2 * QW4_MAX_GRPS + u] = take;
          cur_off += take;
          rem -= take;
          u++;
        }
        off += c;
      }
    }
    grp_meta[0] = u;
  }
  __syncthreads();

  if (cnt > 0) {
    int p = sh_off[tid];
    int32_t* perm = grp_meta + (1 + 3 * QW4_MAX_GRPS);
    for (int i = 0; i < n_slots; ++i) if (sh_ids[i] == tid) perm[p++] = i;
  }
}

// MoE 2.0, 2.5, 3.0, 3.5 bpw (cb=2, mul1=0x83dcd12d) for SC-3.0bpw-H5 routed experts
#define INST_CAS_MOE(B, HK, FP32, TN, STG, TH, MB) \
  template __global__ void exl3_moe_splitk_kernel<B, HK, FP32, 2, TN, 4, STG, TH, MB>( \
    const half*, const uint16_t*, void*, const int32_t*, int, int, int, int, uint64_t, int*, const half*, const half*); \
  template __global__ void qwen4_moe_grouped_splitk_kernel<B, HK, FP32, 2, TN, 4, STG, TH, MB>( \
    const half*, const uint16_t*, void*, const int32_t*, int, int, int, int, uint64_t, int*, const half*, const half*);

// 2.0 bpw
INST_CAS_MOE(2, false, false, 128, 3, 128, 4)
INST_CAS_MOE(2, false, true,  128, 3, 128, 4)
INST_CAS_MOE(2, false, true,  256, 3, 128, 3)
// 2.5 bpw
INST_CAS_MOE(2, true,  false, 128, 3, 128, 4)
INST_CAS_MOE(2, true,  true,  128, 3, 128, 4)
INST_CAS_MOE(2, true,  true,  256, 3, 128, 3)
// 3.0 bpw
INST_CAS_MOE(3, false, false, 128, 3, 128, 4)
INST_CAS_MOE(3, false, true,  128, 3, 128, 4)
INST_CAS_MOE(3, false, true,  256, 3, 128, 3)
// 3.5 bpw
INST_CAS_MOE(3, true,  false, 128, 3, 128, 4)
INST_CAS_MOE(3, true,  true,  128, 3, 128, 4)
INST_CAS_MOE(3, true,  true,  256, 3, 128, 3)

// Multi-M-tile Dense EXL3 (M_TILE=16) for 3, 4, 5, 6, 7, 8 bpw (shared experts, Mamba2, Attn, lm_head, DFlash2)
#define INST_CAS_DENSE(B, FP32, TN, STG, TH, MB) \
  template __global__ void qwen4_dense_mtile_splitk_kernel<B, false, FP32, 2, TN, 4, STG, TH, MB>( \
    const half*, const uint16_t*, void*, int, int, int, int*, const half*, const half*);

INST_CAS_DENSE(3, false, 128, 3, 128, 4)
INST_CAS_DENSE(3, true,  128, 3, 128, 4)
INST_CAS_DENSE(4, false, 128, 3, 128, 4)
INST_CAS_DENSE(4, true,  128, 3, 128, 4)
INST_CAS_DENSE(5, false, 128, 3, 128, 3)
INST_CAS_DENSE(5, true,  128, 3, 128, 3)
INST_CAS_DENSE(5, true,  256, 2, 128, 2)
INST_CAS_DENSE(6, false, 128, 3, 128, 3)
INST_CAS_DENSE(6, true,  128, 3, 128, 3)
INST_CAS_DENSE(7, false, 128, 3, 128, 3)
INST_CAS_DENSE(7, true,  128, 3, 128, 3)
INST_CAS_DENSE(8, false, 128, 2, 128, 3)
INST_CAS_DENSE(8, true,  128, 2, 128, 3)

// High-Throughput M_TILE=64 Dense EXL3 Prefill (4x weight & dequant reuse for M >= 32!)
#define INST_CAS_DENSE_M64(B, FP32, STG, MB) \
  template __global__ void qwen4_dense_m64_kernel<B, false, FP32, 2, STG, MB>( \
    const half*, const uint16_t*, void*, int, int, int, const half*, const half*);

INST_CAS_DENSE_M64(3, false, 2, 2)
INST_CAS_DENSE_M64(3, true,  2, 2)
INST_CAS_DENSE_M64(4, false, 2, 2)
INST_CAS_DENSE_M64(4, true,  2, 2)
INST_CAS_DENSE_M64(5, false, 2, 2)
INST_CAS_DENSE_M64(5, true,  2, 2)
INST_CAS_DENSE_M64(6, false, 2, 2)
INST_CAS_DENSE_M64(6, true,  2, 2)
INST_CAS_DENSE_M64(7, false, 2, 2)
INST_CAS_DENSE_M64(7, true,  2, 2)
INST_CAS_DENSE_M64(8, false, 2, 2)
INST_CAS_DENSE_M64(8, true,  2, 2)
