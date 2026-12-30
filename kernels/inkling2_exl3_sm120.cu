#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <stddef.h>
#define CEIL_DIVIDE(x, size) (((x) + (size) - 1) / (size))
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#include "exllamav3_ext/util.cuh"
#include "qwen4_moe_grouped_splitk.cuh"
#include "inkling2_moe_grouped_splitk.cuh"

// Pack up to 1024 routed slots (M <= 128 x top8) across 128 experts into <= 384 groups of <= 16 tokens each!
// Grid: (1, 1, 1), Block: (128, 1, 1) -> takes ~2 us!
extern "C" __global__ void inkling2_moe_group_slots_128(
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
          grp_meta[1 + INK_MAX_GRPS + u] = cur_off;
          grp_meta[1 + 2 * INK_MAX_GRPS + u] = take;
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
    int32_t* perm = grp_meta + (1 + 3 * INK_MAX_GRPS);
    for (int i = 0; i < n_slots; ++i) if (sh_ids[i] == tid) perm[p++] = i;
  }
}

// 3.5-bit Grouped MoE (gate/up: A_PER_SLOT=false FP16; down: A_PER_SLOT=true FP32)
#define INST_INK_MOE(FP32, TN, STG, TH, MB, APS) \
  template __global__ void inkling2_moe_grouped_splitk_kernel<3, true, FP32, 2, TN, 4, STG, TH, MB, APS>( \
    const half*, const uint16_t*, void*, const int32_t*, int, int, uint64_t, int*, const half*, const half*);

INST_INK_MOE(false, 128, 3, 128, 4, false)
INST_INK_MOE(false, 128, 2, 128, 5, false)
INST_INK_MOE(true,  128, 3, 128, 4, true)
INST_INK_MOE(true,  256, 3, 128, 3, true)
INST_INK_MOE(true,  256, 2, 128, 3, true)
INST_INK_MOE(true,  256, 3, 256, 2, true)
INST_INK_MOE(true,  384, 2, 256, 2, true)
INST_INK_MOE(true,  384, 3, 256, 2, true)

// Dual Gate+Up single-launch 3.5-bit Grouped MoE!
template __global__ void inkling2_moe_dual_gu_grouped_kernel<3, true, 2, 128, 4, 3, 128, 4>(
  const half*, const uint16_t*, const uint16_t*, half*, half*, const int32_t*, int, int, uint64_t, int*,
  const half*, const half*, const half*, const half*);
template __global__ void inkling2_moe_dual_gu_grouped_kernel<3, true, 2, 128, 4, 2, 128, 5>(
  const half*, const uint16_t*, const uint16_t*, half*, half*, const int32_t*, int, int, uint64_t, int*,
  const half*, const half*, const half*, const half*);
template __global__ void inkling2_moe_dual_gu_grouped_kernel<3, true, 2, 384, 4, 2, 256, 2>(
  const half*, const uint16_t*, const uint16_t*, half*, half*, const int32_t*, int, int, uint64_t, int*,
  const half*, const half*, const half*, const half*);
template __global__ void inkling2_moe_dual_gu_grouped_kernel<3, true, 2, 384, 4, 3, 256, 2>(
  const half*, const uint16_t*, const uint16_t*, half*, half*, const int32_t*, int, int, uint64_t, int*,
  const half*, const half*, const half*, const half*);

// Multi-M-tile & M_TILE=64 Dense EXL3 for blazing M=64/128 prefill (7-bit Inkling2 dense + 8-bit MTP ctx + 5-bit unembed)!
#define INST_INK_DENSE(B, FP32, TN, STG, TH, MB) \
  template __global__ void qwen4_dense_mtile_splitk_kernel<B, false, FP32, 2, TN, 4, STG, TH, MB>( \
    const half*, const uint16_t*, void*, int, int, int, int*, const half*, const half*);

INST_INK_DENSE(7, false, 128, 3, 128, 3)
INST_INK_DENSE(7, true,  128, 3, 128, 3)
INST_INK_DENSE(7, false, 256, 2, 128, 2)
INST_INK_DENSE(7, true,  256, 2, 128, 2)
INST_INK_DENSE(8, false, 128, 2, 128, 3)
INST_INK_DENSE(5, true,  128, 3, 128, 4)

// High-Throughput M_TILE=64 Dense EXL3 Prefill (4x weight & dequant reuse!)
#define INST_INK_DENSE_M64(B, FP32, STG, MB) \
  template __global__ void qwen4_dense_m64_kernel<B, false, FP32, 2, STG, MB>( \
    const half*, const uint16_t*, void*, int, int, int, const half*, const half*);

INST_INK_DENSE_M64(7, false, 2, 2)
INST_INK_DENSE_M64(7, true,  2, 2)
INST_INK_DENSE_M64(8, false, 2, 2)
INST_INK_DENSE_M64(5, true,  2, 2)

// Also expose EXL3 5-bit row dequantizer for building 1-bit screener + INT4 re-rank directly on GPU!
// Runs 5-bit unembed on an identity-or-tile? Even simpler: direct 5-bit trellis reconstruct -> FP16 [N_chunk, K] -> pack 1-bit + INT4!
// Wait: we can simply run qwen4_dense_m64_kernel or standard splitk on 2304 identity basis vectors (36 calls of M=64)!
// 36 calls of M=64 on 5-bit unembed takes only ~40 ms total and uses the EXACT existing EXL3 math with ZERO new trellis math!
