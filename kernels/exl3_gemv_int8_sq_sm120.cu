#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <stddef.h>
#define CEIL_DIVIDE(x, y) (((x) + (y) - 1) / (y))
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#include "/home/ser/exllamav3/exllamav3/exllamav3_ext/quant/exl3_gemv_int8_kernel.cuh"

// Non-cooperative per-slice-scale INT8-activation GEMV (M=1,2; integer & half-integer mul1)
#define INST_SQ(BITS, HALF, M, RES) \
  template __global__ void exl3_gemv_int8_sq_kernel<BITS, M, false, RES, HALF>(const half*, const uint16_t*, void*, const int, const int, const int, int*, const half*, half*, const half*); \
  template __global__ void exl3_gemv_int8_sq_kernel<BITS, M, true,  RES, HALF>(const half*, const uint16_t*, void*, const int, const int, const int, int*, const half*, half*, const half*);

// 2.5 bpw (Muse-Glimmer MLP!) - both residual=true (exact ~16b) and residual=false (plain int8)
INST_SQ(2, true,  1, true)
INST_SQ(2, true,  1, false)
INST_SQ(2, true,  2, true)
// 3.5 bpw (Inkling-2-Mini MoE!)
INST_SQ(3, true,  1, true)
// Integer K=2..6 (residual=true)
INST_SQ(2, false, 1, true)
INST_SQ(3, false, 1, true)
INST_SQ(4, false, 1, true)
INST_SQ(5, false, 1, true)
INST_SQ(6, false, 1, true)
