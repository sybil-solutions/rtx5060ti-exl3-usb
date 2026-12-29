#include <cuda_fp16.h>
#include <stdint.h>
#include <stddef.h>
#define CEIL_DIVIDE(x, y) (((x) + (y) - 1) / (y))
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#include "/home/ser/exllamav3/exllamav3/exllamav3_ext/util.cuh"
#include "/home/ser/exllamav3/exllamav3/exllamav3_ext/quant/exl3_gemm_splitk.cuh"

#define INST_PAIR(BITS, HALF) \
  template __global__ void exl3_gemm_splitk_kernel<BITS, HALF, false, 2, 128, 4, 3, 128, 4>(EXL3_GEMM_ARGS); \
  template __global__ void exl3_gemm_splitk_kernel<BITS, HALF, true,  2, 128, 4, 3, 128, 4>(EXL3_GEMM_ARGS); \
  template __global__ void exl3_gemm_splitk_kernel<BITS, HALF, false, 2, 256, 4, (BITS <= 4 ? 3 : 2), 128, 3>(EXL3_GEMM_ARGS); \
  template __global__ void exl3_gemm_splitk_kernel<BITS, HALF, true,  2, 256, 4, (BITS <= 4 ? 3 : 2), 128, 3>(EXL3_GEMM_ARGS); \
  template __global__ void exl3_gemm_splitk_kernel<BITS, HALF, false, 2, 256, 4, (BITS <= 4 ? 3 : 2), 256, 2>(EXL3_GEMM_ARGS); \
  template __global__ void exl3_gemm_splitk_kernel<BITS, HALF, true,  2, 256, 4, (BITS <= 4 ? 3 : 2), 256, 2>(EXL3_GEMM_ARGS);

INST_PAIR(2, false)
INST_PAIR(2, true)
INST_PAIR(3, false)
INST_PAIR(3, true)
INST_PAIR(4, false)
INST_PAIR(5, false)
INST_PAIR(6, false)
INST_PAIR(7, false)
INST_PAIR(8, false)
