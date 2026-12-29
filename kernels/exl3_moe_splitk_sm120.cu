#include <cuda_fp16.h>
#include <stdint.h>
#define CEIL_DIVIDE(x, size) (((x) + (size) - 1) / (size))
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#include "/home/ser/exllamav3/exllamav3/exllamav3_ext/util.cuh"
#include "/home/ser/b5060_build/exl3_moe_splitk.cuh"
#include "/home/ser/b5060_build/exl3_moe_grouped_splitk.cuh"

// Group up to 128 routed slots (M<=16 x top8) across 128 experts in <2us!
// Grid: (1, 1, 1), Block: (128, 1, 1)
// grp_meta: [0]=U, [1..64]=exp_id, [65..128]=off, [129..192]=cnt, [193..320]=perm_slots
extern "C" __global__ void inkling_moe_group_slots(
    const int32_t* __restrict__ topk_ids,
    int32_t*       __restrict__ grp_meta,
    int n_slots)
{
  __shared__ int32_t sh_ids[128];
  __shared__ int32_t sh_cnt[128];
  const int e = threadIdx.x; // 0..127
  if (e < n_slots) sh_ids[e] = topk_ids[e];
  __syncthreads();
  int cnt = 0;
  for (int i = 0; i < n_slots; ++i) if (sh_ids[i] == e) cnt++;
  sh_cnt[e] = cnt;
  __syncthreads();
  if (e == 0) {
    int u = 0, off = 0;
    for (int ex = 0; ex < 128; ++ex) {
      int c = sh_cnt[ex];
      if (c > 0) {
        grp_meta[1 + u] = ex;
        grp_meta[65 + u] = off;
        grp_meta[129 + u] = c;
        int p = off;
        for (int i = 0; i < n_slots; ++i) if (sh_ids[i] == ex) grp_meta[193 + p++] = i;
        off += c;
        u++;
      }
    }
    grp_meta[0] = u;
  }
}

#define INST_MOE(B, HK, FP32, TN, TH) \
  template __global__ void exl3_moe_splitk_kernel<B, HK, FP32, 2, TN, 4, 3, TH, 4>( \
    const half*, const uint16_t*, void*, const int32_t*, int, int, int, int, uint64_t, int*, const half*, const half*); \
  template __global__ void exl3_moe_grouped_splitk_kernel<B, HK, FP32, 2, TN, 4, 3, TH, 4>( \
    const half*, const uint16_t*, void*, const int32_t*, int, int, int, int, uint64_t, int*, const half*, const half*);

INST_MOE(3, true,  false, 128, 128)
INST_MOE(3, true,  true,  128, 128)
INST_MOE(3, false, false, 128, 128)
INST_MOE(3, false, true,  128, 128)
INST_MOE(4, false, false, 128, 128)
INST_MOE(4, false, true,  128, 128)
