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

// Pack up to 1024 routed slots (M <= 128 x top8) across 256 experts into <= 384 groups of <= 16 tokens each!
// Grid: (1, 1, 1), Block: (256, 1, 1) -> takes ~3 us!
extern "C" __global__ void qwen4_moe_group_slots_256(
    const int32_t* __restrict__ topk_ids,
    int32_t*       __restrict__ grp_meta,
    int n_slots)
{
  __shared__ int32_t sh_ids[1024];
  __shared__ int32_t sh_cnt[256];
  __shared__ int32_t sh_off[256];
  const int tid = threadIdx.x; // 0..255
  for (int i = tid; i < n_slots; i += 256) sh_ids[i] = topk_ids[i];
  sh_cnt[tid] = 0;
  __syncthreads();

  int cnt = 0;
  for (int i = 0; i < n_slots; ++i) if (sh_ids[i] == tid) cnt++;
  sh_cnt[tid] = cnt;
  __syncthreads();

  if (tid == 0) {
    int u = 0, off = 0;
    for (int ex = 0; ex < 256; ++ex) {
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

// MoE 3-bit & 4-bit (cb=2, mul1=0x83dcd12d)
#define INST_QW4_MOE(B, HK, FP32, TN, STG, TH, MB) \
  template __global__ void exl3_moe_splitk_kernel<B, HK, FP32, 2, TN, 4, STG, TH, MB>( \
    const half*, const uint16_t*, void*, const int32_t*, int, int, int, int, uint64_t, int*, const half*, const half*); \
  template __global__ void qwen4_moe_grouped_splitk_kernel<B, HK, FP32, 2, TN, 4, STG, TH, MB>( \
    const half*, const uint16_t*, void*, const int32_t*, int, int, int, int, uint64_t, int*, const half*, const half*);

INST_QW4_MOE(3, false, false, 128, 3, 128, 4)
INST_QW4_MOE(3, false, false, 256, 3, 128, 3)
INST_QW4_MOE(3, false, true,  128, 3, 128, 4)
INST_QW4_MOE(3, false, true,  256, 3, 128, 3)
INST_QW4_MOE(4, false, false, 128, 3, 128, 4)
INST_QW4_MOE(4, false, true,  128, 3, 128, 4)

// Multi-M-tile Dense EXL3 for fast M=1..256 prefill (7-bit dense + 4-bit lm_head, cb=2)!
#define INST_QW4_DENSE(B, FP32, TN, STG, TH, MB) \
  template __global__ void qwen4_dense_mtile_splitk_kernel<B, false, FP32, 2, TN, 4, STG, TH, MB>( \
    const half*, const uint16_t*, void*, int, int, int, int*, const half*, const half*);

INST_QW4_DENSE(7, false, 128, 3, 128, 3)
INST_QW4_DENSE(7, true,  128, 3, 128, 3)
INST_QW4_DENSE(7, true,  256, 2, 128, 2)
INST_QW4_DENSE(4, true,  128, 3, 128, 4)
INST_QW4_DENSE(4, true,  256, 3, 128, 3)

// High-Throughput M_TILE=64 Dense EXL3 Prefill (4x weight & dequant reuse on M>=32!)
#define INST_QW4_DENSE_M64(B, FP32, STG, MB) \
  template __global__ void qwen4_dense_m64_kernel<B, false, FP32, 2, STG, MB>( \
    const half*, const uint16_t*, void*, int, int, int, const half*, const half*);

INST_QW4_DENSE_M64(7, false, 2, 2)
INST_QW4_DENSE_M64(7, true,  2, 2)
