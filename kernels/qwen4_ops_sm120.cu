// qwen4_ops_sm120.cu - Native Blackwell sm_120 CUDA kernel suite for Qwen4-35B-A3B + DFlash-2 + 200K H32-LMCubic KV
// Zero-spill, CUDA-Graph-friendly (indirect d_state pointers), INT8 Tensor Core (mma.m16n8k32) for HC & DFlash-2,
// BF16-stored/FP32-computed in-register GDN DeltaNet, and 4-token-block sparse Q4/K3V2 QSA attention.

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>
#include "exllamav3_ext/cache/lmq.cuh"

static constexpr int H_DIM    = 2048;
static constexpr int FF_DIM   = 512;
static constexpr int HC_M     = 4;
static constexpr int HC_DIM   = 8192;
static constexpr int HC_R     = 256;
static constexpr int GDN_KH   = 16;
static constexpr int GDN_VH   = 32;
static constexpr int GDN_QKV  = 8192;
static constexpr int GDN_V    = 4096;
static constexpr int QSA_QH   = 16;
static constexpr int QSA_KVH  = 2;
static constexpr int QSA_HD   = 256;
static constexpr int QSA_QG   = 8192;
static constexpr int QSA_Q    = 4096;
static constexpr int QSA_KV   = 512;
static constexpr int IDX_QH   = 4;
static constexpr int IDX_HD   = 128;
static constexpr int IDX_QK   = 640;

static constexpr float R_SCALE  = 0.08838834764831845f; // 1/sqrt(128)
static constexpr float INV_H256 = 0.0625f;              // 1/sqrt(256)
static constexpr float PLE_GSC  = 0.02209708691207961f; // 1/sqrt(2048)
static constexpr float LOG2E    = 1.4426950408889634f;
static constexpr float LN2      = 0.6931471805599453f;

// ============================================================================
// Common warp & H32 helpers
// ============================================================================
__device__ __forceinline__ float wsum32(float v) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float wmax32(float v) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

__device__ __forceinline__ int wsum32_i(int v) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ int wscan_excl_i(int v, int lane) {
  int x = v;
  #pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    int n = __shfl_up_sync(0xffffffffu, x, o);
    if (lane >= o) x += n;
  }
  return x - v;
}

__device__ __forceinline__ void had4_reg(float& v0, float& v1, float& v2, float& v3) {
  float s0 = v0 + v1, d0 = v0 - v1;
  float s1 = v2 + v3, d1 = v2 - v3;
  v0 = s0 + s1; v1 = d0 + d1; v2 = s0 - s1; v3 = d0 - d1;
}

__device__ __forceinline__ void had8_sub(float& v0, float& v1, float& v2, float& v3, int lane) {
  #pragma unroll
  for (int i = 1; i < 8; i <<= 1) {
    float o0 = __shfl_xor_sync(0xffffffffu, v0, i);
    float o1 = __shfl_xor_sync(0xffffffffu, v1, i);
    float o2 = __shfl_xor_sync(0xffffffffu, v2, i);
    float o3 = __shfl_xor_sync(0xffffffffu, v3, i);
    float sgn = (lane & i) ? -1.0f : 1.0f;
    v0 = fmaf(v0, sgn, o0); v1 = fmaf(v1, sgn, o1);
    v2 = fmaf(v2, sgn, o2); v3 = fmaf(v3, sgn, o3);
  }
}

__device__ __forceinline__ void had32_128(float& v0, float& v1, float& v2, float& v3, int lane) {
  constexpr float r32 = 0.17677669529663688110f;
  had4_reg(v0, v1, v2, v3);
  had8_sub(v0, v1, v2, v3, lane);
  v0 *= r32; v1 *= r32; v2 *= r32; v3 *= r32;
}

__device__ __forceinline__ void mma_m16n8k32_s32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
  asm volatile(
    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
    : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
  asm volatile(
    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// ============================================================================
// 1. Streams Init & Hyper-Connection (HC) Norms + W8A8 INT8 Tensor Cores
// ============================================================================

// Broadcast emb_f16[M, 2048] -> streams[M, 4, 2048] FP32. Grid: (16, M, 1), Block: (128, 1, 1)
extern "C" __global__ void qw4_init_streams_f16(
    const half* __restrict__ emb_f16, float* __restrict__ streams, int M)
{
  int d = blockIdx.x * blockDim.x + threadIdx.x;
  int m = blockIdx.y;
  if (d >= H_DIM || m >= M) return;
  float v = __half2float(emb_f16[(size_t)m * H_DIM + d]);
  float* dst = streams + (size_t)m * HC_DIM;
  dst[0 * H_DIM + d] = v;
  dst[1 * H_DIM + d] = v;
  dst[2 * H_DIM + d] = v;
  dst[3 * H_DIM + d] = v;
}

// HC RMSNorm (1 + w) + fused per-row INT8 quantization + OPTIONAL fused hc_inject_w [4, 8192] -> post4_out[M, 4]!
// Optional residual apply: if y_f32 != nullptr, first updates streams[m, h, d] += post4_in[m, h] * y_f32[m, d]!
// Safe to pass post4_out == post4_in (post4_in is read at entry before __syncthreads, post4_out written at exit).
// Grid: (1, M, 1), Block: (256, 1, 1) -> 64 threads (2 warps) per stream h in 0..3!
extern "C" __global__ void qw4_gr_apply_rmsnorm_i8(
    float*       __restrict__ streams,
    const float* __restrict__ y_f32,     // NULL if no residual add
    const float* __restrict__ post4_in,  // NULL if no residual add
    const half*  __restrict__ hc_norm_w, // [8192] FP16 (uses 1.0 + w)
    const half*  __restrict__ hc_inj_w,  // [4, 8192] FP16 or NULL (for final_hc)
    float*       __restrict__ post4_out, // [M, 4] FP32 or NULL
    half*        __restrict__ normed_f16,// [M, 8192]
    int8_t*      __restrict__ normed_i8, // [M, 8192]
    float*       __restrict__ normed_xsc,// [M]
    int M)
{
  const int m = blockIdx.y;
  if (m >= M) return;
  const int tid = threadIdx.x;
  const int h = tid >> 6;         // 0..3
  const int lt = tid & 63;        // 0..63 within stream
  const int lane = tid & 31;
  const int wid = tid >> 5;       // 0..7
  const int sw = (tid >> 5) & 1;  // 0..1 within stream

  float* sp = streams + (size_t)m * HC_DIM + h * H_DIM;
  const half* wp = hc_norm_w + h * H_DIM;
  half* op = normed_f16 + (size_t)m * HC_DIM + h * H_DIM;
  int8_t* qp = normed_i8 + (size_t)m * HC_DIM + h * H_DIM;

  float ph = (y_f32 != nullptr) ? post4_in[(size_t)m * HC_M + h] : 0.0f;
  const float* yp = (y_f32 != nullptr) ? (y_f32 + (size_t)m * H_DIM) : nullptr;

  float ss = 0.0f;
  float reg[32];
  #pragma unroll
  for (int it = 0; it < 8; ++it) {
    int d = (it * 64 + lt) * 4;
    float4 v = *reinterpret_cast<const float4*>(sp + d);
    if (yp != nullptr) {
      float4 yv = *reinterpret_cast<const float4*>(yp + d);
      v.x = fmaf(ph, yv.x, v.x); v.y = fmaf(ph, yv.y, v.y);
      v.z = fmaf(ph, yv.z, v.z); v.w = fmaf(ph, yv.w, v.w);
      *reinterpret_cast<float4*>(sp + d) = v;
    }
    ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
    reg[it*4 + 0] = v.x; reg[it*4 + 1] = v.y; reg[it*4 + 2] = v.z; reg[it*4 + 3] = v.w;
  }

  ss = wsum32(ss);
  __shared__ float sm_ss[4][2];
  if (lane == 0) sm_ss[h][sw] = ss;
  __syncthreads();
  float rstd = rsqrtf((sm_ss[h][0] + sm_ss[h][1]) * (1.0f / 2048.0f) + 1e-6f);

  float amax = 0.0f;
  float inj0 = 0.0f, inj1 = 0.0f, inj2 = 0.0f, inj3 = 0.0f;
  const half* iw0 = (hc_inj_w != nullptr) ? (hc_inj_w + 0 * HC_DIM + h * H_DIM) : nullptr;
  const half* iw1 = (hc_inj_w != nullptr) ? (hc_inj_w + 1 * HC_DIM + h * H_DIM) : nullptr;
  const half* iw2 = (hc_inj_w != nullptr) ? (hc_inj_w + 2 * HC_DIM + h * H_DIM) : nullptr;
  const half* iw3 = (hc_inj_w != nullptr) ? (hc_inj_w + 3 * HC_DIM + h * H_DIM) : nullptr;

  #pragma unroll
  for (int it = 0; it < 8; ++it) {
    int d = (it * 64 + lt) * 4;
    half2 w01 = *reinterpret_cast<const half2*>(wp + d);
    half2 w23 = *reinterpret_cast<const half2*>(wp + d + 2);
    float o0 = reg[it*4 + 0] * rstd * (1.0f + __half2float(__low2half(w01)));
    float o1 = reg[it*4 + 1] * rstd * (1.0f + __half2float(__high2half(w01)));
    float o2 = reg[it*4 + 2] * rstd * (1.0f + __half2float(__low2half(w23)));
    float o3 = reg[it*4 + 3] * rstd * (1.0f + __half2float(__high2half(w23)));
    reg[it*4 + 0] = o0; reg[it*4 + 1] = o1; reg[it*4 + 2] = o2; reg[it*4 + 3] = o3;
    half2 h01 = __floats2half2_rn(o0, o1);
    half2 h23 = __floats2half2_rn(o2, o3);
    *reinterpret_cast<half2*>(op + d)     = h01;
    *reinterpret_cast<half2*>(op + d + 2) = h23;
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(o0), fabsf(o1)), fmaxf(fabsf(o2), fabsf(o3))));
    if (iw0 != nullptr) {
      float f0 = __half2float(__low2half(h01)), f1 = __half2float(__high2half(h01));
      float f2 = __half2float(__low2half(h23)), f3 = __half2float(__high2half(h23));
      auto dot4 = [&](const half* p) -> float {
        half2 a = __ldg(reinterpret_cast<const half2*>(p + d));
        half2 b = __ldg(reinterpret_cast<const half2*>(p + d + 2));
        return fmaf(f0, __half2float(__low2half(a)), fmaf(f1, __half2float(__high2half(a)),
               fmaf(f2, __half2float(__low2half(b)), f3 * __half2float(__high2half(b)))));
      };
      inj0 += dot4(iw0); inj1 += dot4(iw1); inj2 += dot4(iw2); inj3 += dot4(iw3);
    }
  }

  amax = wmax32(amax);
  __shared__ float sm_am[8];
  __shared__ float sm_inj[8][4];
  if (lane == 0) sm_am[wid] = amax;
  if (iw0 != nullptr) {
    inj0 = wsum32(inj0); inj1 = wsum32(inj1); inj2 = wsum32(inj2); inj3 = wsum32(inj3);
    if (lane == 0) {
      sm_inj[wid][0] = inj0; sm_inj[wid][1] = inj1;
      sm_inj[wid][2] = inj2; sm_inj[wid][3] = inj3;
    }
  }
  __syncthreads();
  float row_am = fmaxf(fmaxf(fmaxf(sm_am[0], sm_am[1]), fmaxf(sm_am[2], sm_am[3])),
                       fmaxf(fmaxf(sm_am[4], sm_am[5]), fmaxf(sm_am[6], sm_am[7])));
  float sc = (row_am > 1e-12f) ? (row_am * (1.0f / 127.0f)) : 0.0f;
  float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  if (tid == 0) normed_xsc[m] = sc;
  if (iw0 != nullptr && tid < 4) {
    float tot = sm_inj[0][tid] + sm_inj[1][tid] + sm_inj[2][tid] + sm_inj[3][tid]
              + sm_inj[4][tid] + sm_inj[5][tid] + sm_inj[6][tid] + sm_inj[7][tid];
    post4_out[(size_t)m * HC_M + tid] = 2.0f / (1.0f + expf(-tot * 0.25f));
  }

  #pragma unroll
  for (int it = 0; it < 8; ++it) {
    int d = (it * 64 + lt) * 4;
    char4 q4;
    q4.x = (int8_t)max(-127, min(127, __float2int_rn(reg[it*4 + 0] * inv)));
    q4.y = (int8_t)max(-127, min(127, __float2int_rn(reg[it*4 + 1] * inv)));
    q4.z = (int8_t)max(-127, min(127, __float2int_rn(reg[it*4 + 2] * inv)));
    q4.w = (int8_t)max(-127, min(127, __float2int_rn(reg[it*4 + 3] * inv)));
    *reinterpret_cast<char4*>(qp + d) = q4;
  }
}

// Per-row FP32 -> INT8 quantization. Grid: (1, M, 1), Block: (256, 1, 1)
extern "C" __global__ void qw4_quant_f32_to_i8(
    const float* __restrict__ src, int8_t* __restrict__ dst_i8, float* __restrict__ dst_sc, int M, int K)
{
  int m = blockIdx.y, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  if (m >= M) return;
  const float* sr = src + (size_t)m * K;
  int8_t* dr = dst_i8 + (size_t)m * K;
  float am = 0.0f;
  for (int i = tid; i < K; i += 256) am = fmaxf(am, fabsf(sr[i]));
  am = wmax32(am);
  __shared__ float sm[8];
  if (lane == 0) sm[wid] = am;
  __syncthreads();
  float ram = fmaxf(fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3])),
                    fmaxf(fmaxf(sm[4], sm[5]), fmaxf(sm[6], sm[7])));
  float sc = (ram > 1e-12f) ? (ram * (1.0f / 127.0f)) : 0.0f;
  float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  if (tid == 0) dst_sc[m] = sc;
  for (int i = tid; i < K; i += 256)
    dr[i] = (int8_t)max(-127, min(127, __float2int_rn(sr[i] * inv)));
}

// Per-row FP16 -> INT8 quantization. Grid: (1, M, 1), Block: (256, 1, 1)
extern "C" __global__ void qw4_quant_f16_to_i8(
    const half* __restrict__ src, int8_t* __restrict__ dst_i8, float* __restrict__ dst_sc, int M, int K)
{
  int m = blockIdx.y, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  if (m >= M) return;
  const half* sr = src + (size_t)m * K;
  int8_t* dr = dst_i8 + (size_t)m * K;
  float am = 0.0f;
  for (int i = tid; i < K; i += 256) am = fmaxf(am, fabsf(__half2float(sr[i])));
  am = wmax32(am);
  __shared__ float sm[8];
  if (lane == 0) sm[wid] = am;
  __syncthreads();
  float ram = fmaxf(fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3])),
                    fmaxf(fmaxf(sm[4], sm[5]), fmaxf(sm[6], sm[7])));
  float sc = (ram > 1e-12f) ? (ram * (1.0f / 127.0f)) : 0.0f;
  float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  if (tid == 0) dst_sc[m] = sc;
  for (int i = tid; i < K; i += 256)
    dr[i] = (int8_t)max(-127, min(127, __float2int_rn(__half2float(sr[i]) * inv)));
}

// Generalized Blackwell W8A8 INT8 Tensor Core GEMM (mma.m16n8k32, 4 K-warps per 8 N-cols, ZERO sync inside K-loop!)
// Supports Split-K via gridDim.z > 1:
//   - gridDim.z == 1: writes final C[M, N] = act(scale * (X_i8 @ W_i8^T) * x_sc[m] * w_sc[n])
//   - gridDim.z  > 1: writes FP32 partial C[slice, M, N] = (X_i8_slice @ W_i8_slice^T) * x_sc[m] * w_sc[n] (caller sums & activates!)
// Grid: (N / 8, ceil(M / 16), k_slices), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 6)
void qw4_w8a8_gemm_tc_sm120(
    const int8_t* __restrict__ X_i8,
    const float*  __restrict__ x_sc,
    const int8_t* __restrict__ W_i8,
    const half*   __restrict__ w_sc,
    void*         __restrict__ C_out,
    int M, int K, int N, float scale, int act_mode, int out_is_f16)
{
  const int tid = threadIdx.x;
  const int wid = tid >> 5;       // 0..3 K-quarter within slice
  const int lane = tid & 31;
  const int gid = lane >> 2;      // 0..7
  const int t4 = lane & 3;        // 0..3
  const int n_base = blockIdx.x * 8;
  const int m_base = blockIdx.y * 16;
  const int slice = blockIdx.z;
  const int k_slices = gridDim.z;
  const int col = n_base + gid;

  const int total_kt = K >> 5;
  const int s_kt0 = (total_kt * slice) / k_slices;
  const int s_kt1 = (total_kt * (slice + 1)) / k_slices;
  const int s_kts = s_kt1 - s_kt0;
  const int kt0 = s_kt0 + ((s_kts * wid) >> 2);
  const int kt1 = s_kt0 + ((s_kts * (wid + 1)) >> 2);

  __shared__ int8_t sh_a[4][16][32]; // 2 KB total!
  int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;

  const int ar = lane >> 1;          // 0..15 (2 lanes per row -> 32 bytes!)
  const int ac = (lane & 1) << 4;    // 0 or 16
  const int8_t* wrow = (col < N) ? (W_i8 + (size_t)col * K) : nullptr;

  for (int kt = kt0; kt < kt1; ++kt) {
    const int kb = kt << 5;
    uint4 av = (m_base + ar < M)
      ? __ldg(reinterpret_cast<const uint4*>(X_i8 + (size_t)(m_base + ar) * K + kb + ac))
      : make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(&sh_a[wid][ar][ac]) = av;
    __syncwarp();

    if (wrow != nullptr) {
      uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_a[wid][gid    ][t4 * 4]);
      uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_a[wid][gid + 8][t4 * 4]);
      uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_a[wid][gid    ][16 + t4 * 4]);
      uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_a[wid][gid + 8][16 + t4 * 4]);
      uint32_t b0 = __ldg(reinterpret_cast<const uint32_t*>(wrow + kb + t4 * 4));
      uint32_t b1 = __ldg(reinterpret_cast<const uint32_t*>(wrow + kb + 16 + t4 * 4));
      mma_m16n8k32_s32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    }
    __syncwarp();
  }

  __shared__ int32_t sh_c[4][16][8];
  sh_c[wid][gid    ][t4 * 2 + 0] = d0;
  sh_c[wid][gid    ][t4 * 2 + 1] = d1;
  sh_c[wid][gid + 8][t4 * 2 + 0] = d2;
  sh_c[wid][gid + 8][t4 * 2 + 1] = d3;
  __syncthreads();

  const int rm = tid >> 3;  // 0..15
  const int cn = tid & 7;   // 0..7
  const int gm = m_base + rm;
  const int gn = n_base + cn;
  if (gm < M && gn < N) {
    int32_t acc = sh_c[0][rm][cn] + sh_c[1][rm][cn] + sh_c[2][rm][cn] + sh_c[3][rm][cn];
    if (k_slices > 1) {
      float v = (float)acc * (x_sc[gm] * __half2float(w_sc[gn]));
      reinterpret_cast<float*>(C_out)[((size_t)slice * M + gm) * N + gn] = v;
    } else {
      float v = (float)acc * (x_sc[gm] * __half2float(w_sc[gn]) * scale);
      if (act_mode == 1)      v = v / (1.0f + expf(-v));
      else if (act_mode == 2) v = 1.0f / (1.0f + expf(-v));
      if (out_is_f16)
        reinterpret_cast<half*>(C_out)[(size_t)gm * N + gn] = __float2half_rn(v);
      else
        reinterpret_cast<float*>(C_out)[(size_t)gm * N + gn] = v;
    }
  }
}

// High-Efficiency N_TILE=16 Blackwell W8A8 INT8 TC GEMM (for M<=16: 2x X_i8 reuse per warp, Split-K capable!)
// Grid: (N / 16, ceil(M / 16), k_slices), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 6)
void qw4_w8a8_gemm_n16_sm120(
    const int8_t* __restrict__ X_i8,
    const float*  __restrict__ x_sc,
    const int8_t* __restrict__ W_i8,
    const half*   __restrict__ w_sc,
    void*         __restrict__ C_out,
    int M, int K, int N, float scale, int act_mode, int out_is_f16)
{
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int t4 = lane & 3;
  const int n_base = blockIdx.x * 16;
  const int m_base = blockIdx.y * 16;
  const int slice = blockIdx.z;
  const int k_slices = gridDim.z;

  const int total_kt = K >> 5;
  const int s_kt0 = (total_kt * slice) / k_slices;
  const int s_kt1 = (total_kt * (slice + 1)) / k_slices;
  const int s_kts = s_kt1 - s_kt0;
  const int kt0 = s_kt0 + ((s_kts * wid) >> 2);
  const int kt1 = s_kt0 + ((s_kts * (wid + 1)) >> 2);

  __shared__ int8_t sh_a[4][16][32];
  int32_t dA0 = 0, dA1 = 0, dA2 = 0, dA3 = 0;
  int32_t dB0 = 0, dB1 = 0, dB2 = 0, dB3 = 0;

  const int ar = lane >> 1;
  const int ac = (lane & 1) << 4;
  const int colA = n_base + gid;
  const int colB = n_base + 8 + gid;
  const int8_t* wrowA = (colA < N) ? (W_i8 + (size_t)colA * K) : nullptr;
  const int8_t* wrowB = (colB < N) ? (W_i8 + (size_t)colB * K) : nullptr;

  for (int kt = kt0; kt < kt1; ++kt) {
    const int kb = kt << 5;
    uint4 av = (m_base + ar < M)
      ? __ldg(reinterpret_cast<const uint4*>(X_i8 + (size_t)(m_base + ar) * K + kb + ac))
      : make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(&sh_a[wid][ar][ac]) = av;
    __syncwarp();

    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_a[wid][gid    ][t4 * 4]);
    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_a[wid][gid + 8][t4 * 4]);
    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_a[wid][gid    ][16 + t4 * 4]);
    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_a[wid][gid + 8][16 + t4 * 4]);
    if (wrowA != nullptr) {
      uint32_t b0 = __ldg(reinterpret_cast<const uint32_t*>(wrowA + kb + t4 * 4));
      uint32_t b1 = __ldg(reinterpret_cast<const uint32_t*>(wrowA + kb + 16 + t4 * 4));
      mma_m16n8k32_s32_s8(dA0, dA1, dA2, dA3, a0, a1, a2, a3, b0, b1);
    }
    if (wrowB != nullptr) {
      uint32_t b0 = __ldg(reinterpret_cast<const uint32_t*>(wrowB + kb + t4 * 4));
      uint32_t b1 = __ldg(reinterpret_cast<const uint32_t*>(wrowB + kb + 16 + t4 * 4));
      mma_m16n8k32_s32_s8(dB0, dB1, dB2, dB3, a0, a1, a2, a3, b0, b1);
    }
    __syncwarp();
  }

  __shared__ int32_t sh_c[4][16][16];
  sh_c[wid][gid    ][t4 * 2 + 0]     = dA0;
  sh_c[wid][gid    ][t4 * 2 + 1]     = dA1;
  sh_c[wid][gid + 8][t4 * 2 + 0]     = dA2;
  sh_c[wid][gid + 8][t4 * 2 + 1]     = dA3;
  sh_c[wid][gid    ][8 + t4 * 2 + 0] = dB0;
  sh_c[wid][gid    ][8 + t4 * 2 + 1] = dB1;
  sh_c[wid][gid + 8][8 + t4 * 2 + 0] = dB2;
  sh_c[wid][gid + 8][8 + t4 * 2 + 1] = dB3;
  __syncthreads();

  #pragma unroll
  for (int it = 0; it < 2; ++it) {
    int idx = it * 128 + tid;
    int rm = idx >> 4;
    int cn = idx & 15;
    int gm = m_base + rm;
    int gn = n_base + cn;
    if (gm < M && gn < N) {
      int32_t acc = sh_c[0][rm][cn] + sh_c[1][rm][cn] + sh_c[2][rm][cn] + sh_c[3][rm][cn];
      if (k_slices > 1) {
        float v = (float)acc * (x_sc[gm] * __half2float(w_sc[gn]));
        reinterpret_cast<float*>(C_out)[((size_t)slice * M + gm) * N + gn] = v;
      } else {
        float v = (float)acc * (x_sc[gm] * __half2float(w_sc[gn]) * scale);
        if (act_mode == 1)      v = v / (1.0f + expf(-v));
        else if (act_mode == 2) v = 1.0f / (1.0f + expf(-v));
        if (out_is_f16)
          reinterpret_cast<half*>(C_out)[(size_t)gm * N + gn] = __float2half_rn(v);
        else
          reinterpret_cast<float*>(C_out)[(size_t)gm * N + gn] = v;
      }
    }
  }
}

// High-Throughput M_TILE=32 x N_TILE=32 x K_STEP=64 Blackwell W8A8 INT8 TC GEMM (16x arithmetic intensity for M>=17!)
// 100% coalesced uint4 loads, 5 KB SMEM, zero epilogue SMEM!
// Grid: (ceil(N / 32), ceil(M / 32), k_slices), Block: (128, 1, 1) -> 2x2 warp grid!
extern "C" __global__ __launch_bounds__(128, 6)
void qw4_w8a8_gemm_m32n32_sm120(
    const int8_t* __restrict__ X_i8,
    const float*  __restrict__ x_sc,
    const int8_t* __restrict__ W_i8,
    const half*   __restrict__ w_sc,
    void*         __restrict__ C_out,
    int M, int K, int N, float scale, int act_mode, int out_is_f16)
{
  const int tid = threadIdx.x;
  const int wid = tid >> 5;       // 0..3
  const int wm = wid >> 1;        // 0..1 (16 M-rows each)
  const int wn = wid & 1;         // 0..1 (16 N-cols each)
  const int lane = tid & 31;
  const int gid = lane >> 2;      // 0..7
  const int t4 = lane & 3;        // 0..3
  const int n_base = blockIdx.x * 32;
  const int m_base = blockIdx.y * 32;
  const int slice = blockIdx.z;
  const int k_slices = gridDim.z;

  const int total_kt = K >> 6; // K is always mult of 64!
  const int kt0 = (total_kt * slice) / k_slices;
  const int kt1 = (total_kt * (slice + 1)) / k_slices;

  __shared__ int8_t sh_a[32][80]; // +16B pad -> uint4-aligned + low bank conflicts!
  __shared__ int8_t sh_b[32][80];

  int32_t dA0 = 0, dA1 = 0, dA2 = 0, dA3 = 0;
  int32_t dB0 = 0, dB1 = 0, dB2 = 0, dB3 = 0;

  const int ld_r = tid >> 2;         // 0..31
  const int ld_c = (tid & 3) << 4;   // 0, 16, 32, 48
  const int gm_ld = m_base + ld_r;
  const int gn_ld = n_base + ld_r;
  const int8_t* x_ptr = (gm_ld < M) ? (X_i8 + (size_t)gm_ld * K + ld_c) : nullptr;
  const int8_t* w_ptr = (gn_ld < N) ? (W_i8 + (size_t)gn_ld * K + ld_c) : nullptr;

  for (int kt = kt0; kt < kt1; ++kt) {
    const int kb = kt << 6;
    *reinterpret_cast<uint4*>(&sh_a[ld_r][ld_c]) = (x_ptr != nullptr)
      ? __ldg(reinterpret_cast<const uint4*>(x_ptr + kb)) : make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(&sh_b[ld_r][ld_c]) = (w_ptr != nullptr)
      ? __ldg(reinterpret_cast<const uint4*>(w_ptr + kb)) : make_uint4(0u, 0u, 0u, 0u);
    __syncthreads();

    #pragma unroll
    for (int kk = 0; kk < 64; kk += 32) {
      uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_a[wm * 16 + gid    ][kk + t4 * 4]);
      uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_a[wm * 16 + gid + 8][kk + t4 * 4]);
      uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_a[wm * 16 + gid    ][kk + 16 + t4 * 4]);
      uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_a[wm * 16 + gid + 8][kk + 16 + t4 * 4]);
      uint32_t bA0 = *reinterpret_cast<const uint32_t*>(&sh_b[wn * 16 + gid    ][kk + t4 * 4]);
      uint32_t bA1 = *reinterpret_cast<const uint32_t*>(&sh_b[wn * 16 + gid    ][kk + 16 + t4 * 4]);
      mma_m16n8k32_s32_s8(dA0, dA1, dA2, dA3, a0, a1, a2, a3, bA0, bA1);
      uint32_t bB0 = *reinterpret_cast<const uint32_t*>(&sh_b[wn * 16 + 8 + gid][kk + t4 * 4]);
      uint32_t bB1 = *reinterpret_cast<const uint32_t*>(&sh_b[wn * 16 + 8 + gid][kk + 16 + t4 * 4]);
      mma_m16n8k32_s32_s8(dB0, dB1, dB2, dB3, a0, a1, a2, a3, bB0, bB1);
    }
    __syncthreads();
  }

  auto emit = [&](int gm, int gn, int32_t acc) {
    if (gm < M && gn < N) {
      if (k_slices > 1) {
        float v = (float)acc * (x_sc[gm] * __half2float(w_sc[gn]));
        reinterpret_cast<float*>(C_out)[((size_t)slice * M + gm) * N + gn] = v;
      } else {
        float v = (float)acc * (x_sc[gm] * __half2float(w_sc[gn]) * scale);
        if (act_mode == 1)      v = v / (1.0f + expf(-v));
        else if (act_mode == 2) v = 1.0f / (1.0f + expf(-v));
        if (out_is_f16) reinterpret_cast<half*>(C_out)[(size_t)gm * N + gn] = __float2half_rn(v);
        else            reinterpret_cast<float*>(C_out)[(size_t)gm * N + gn] = v;
      }
    }
  };
  const int r0 = m_base + wm * 16 + gid, r1 = r0 + 8;
  const int cA0 = n_base + wn * 16 + t4 * 2, cA1 = cA0 + 1;
  const int cB0 = cA0 + 8, cB1 = cA1 + 8;
  emit(r0, cA0, dA0); emit(r0, cA1, dA1); emit(r1, cA0, dA2); emit(r1, cA1, dA3);
  emit(r0, cB0, dB0); emit(r0, cB1, dB1); emit(r1, cB0, dB2); emit(r1, cB1, dB3);
}

// FUSED HC t256 Split-K Reduce + SiLU(0.25*x) + INT8 Quant + Up-Projection (D_TILE=32 W8A8 TC!) + Sigmoid + 4-Stream Mix!
// Grid: (2048 / 32 = 64, ceil(M / 16), 1), Block: (128, 1, 1) -> 4 warps = 4 HC streams, 4x less t256 work!
extern "C" __global__ __launch_bounds__(128, 5)
void qw4_gr_up_mix_w8_tc_sm120(
    const int8_t* __restrict__ W_up_i8,    // [8192, 256]
    const half*   __restrict__ w_up_sc,    // [8192]
    const float*  __restrict__ t256_f32,   // [k_slices, M, 256] FP32 from hc.down!
    const half*   __restrict__ normed_f16, // [M, 8192]
    half*         __restrict__ mixed_f16,  // [M, 2048]
    int M, int k_slices)
{
  const int tid = threadIdx.x;
  const int h = tid >> 5;        // stream 0..3
  const int lane = tid & 31;
  const int gid = lane >> 2;     // 0..7
  const int t4 = lane & 3;       // 0..3
  const int d_base = blockIdx.x * 32;
  const int m_base = blockIdx.y * 16;

  __shared__ int8_t sh_t[16][256];
  __shared__ float  sh_tsc[16];
  const size_t slice_stride = (size_t)M * HC_R;
  #pragma unroll
  for (int k = 0; k < 4; ++k) {
    int r = h + k * 4;
    if (m_base + r < M) {
      const float* tr = t256_f32 + (size_t)(m_base + r) * HC_R;
      float4 v0 = __ldg(reinterpret_cast<const float4*>(tr + lane * 4));
      float4 v1 = __ldg(reinterpret_cast<const float4*>(tr + 128 + lane * 4));
      if (k_slices > 1) {
        for (int sl = 1; sl < k_slices; ++sl) {
          float4 a0 = __ldg(reinterpret_cast<const float4*>(tr + (size_t)sl * slice_stride + lane * 4));
          float4 a1 = __ldg(reinterpret_cast<const float4*>(tr + (size_t)sl * slice_stride + 128 + lane * 4));
          v0.x += a0.x; v0.y += a0.y; v0.z += a0.z; v0.w += a0.w;
          v1.x += a1.x; v1.y += a1.y; v1.z += a1.z; v1.w += a1.w;
        }
        auto silu025 = [](float x) { float s = x * 0.25f; return s / (1.0f + expf(-s)); };
        v0.x = silu025(v0.x); v0.y = silu025(v0.y); v0.z = silu025(v0.z); v0.w = silu025(v0.w);
        v1.x = silu025(v1.x); v1.y = silu025(v1.y); v1.z = silu025(v1.z); v1.w = silu025(v1.w);
      }
      float am = fmaxf(fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))),
                       fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
      am = wmax32(am);
      float sc = (am > 1e-12f) ? (am * (1.0f / 127.0f)) : 0.0f;
      float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
      if (lane == 0) sh_tsc[r] = sc;
      char4 q0, q1;
      q0.x = (int8_t)max(-127, min(127, __float2int_rn(v0.x * inv)));
      q0.y = (int8_t)max(-127, min(127, __float2int_rn(v0.y * inv)));
      q0.z = (int8_t)max(-127, min(127, __float2int_rn(v0.z * inv)));
      q0.w = (int8_t)max(-127, min(127, __float2int_rn(v0.w * inv)));
      q1.x = (int8_t)max(-127, min(127, __float2int_rn(v1.x * inv)));
      q1.y = (int8_t)max(-127, min(127, __float2int_rn(v1.y * inv)));
      q1.z = (int8_t)max(-127, min(127, __float2int_rn(v1.z * inv)));
      q1.w = (int8_t)max(-127, min(127, __float2int_rn(v1.w * inv)));
      *reinterpret_cast<char4*>(&sh_t[r][lane * 4])       = q0;
      *reinterpret_cast<char4*>(&sh_t[r][128 + lane * 4]) = q1;
    } else {
      if (lane == 0) sh_tsc[r] = 0.0f;
      *reinterpret_cast<uint32_t*>(&sh_t[r][lane * 4])       = 0u;
      *reinterpret_cast<uint32_t*>(&sh_t[r][128 + lane * 4]) = 0u;
    }
  }
  __syncthreads();

  __shared__ float sh_acc[4][16][32];
  const int c0 = t4 * 2, c1 = t4 * 2 + 1;
  #pragma unroll
  for (int dt = 0; dt < 4; ++dt) {
    const int dc = d_base + dt * 8;
    const int8_t* wrow = W_up_i8 + (size_t)(h * H_DIM + dc + gid) * HC_R;
    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      int kb = kt << 5;
      uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_t[gid    ][kb + t4 * 4]);
      uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_t[gid + 8][kb + t4 * 4]);
      uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_t[gid    ][kb + 16 + t4 * 4]);
      uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_t[gid + 8][kb + 16 + t4 * 4]);
      uint32_t b0 = __ldg(reinterpret_cast<const uint32_t*>(wrow + kb + t4 * 4));
      uint32_t b1 = __ldg(reinterpret_cast<const uint32_t*>(wrow + kb + 16 + t4 * 4));
      mma_m16n8k32_s32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    }
    float ws0 = __half2float(w_up_sc[h * H_DIM + dc + c0]);
    float ws1 = __half2float(w_up_sc[h * H_DIM + dc + c1]);
    if (m_base + gid < M) {
      float ts = sh_tsc[gid];
      float g0 = 1.0f / (1.0f + expf(-(float)d0 * ts * ws0));
      float g1 = 1.0f / (1.0f + expf(-(float)d1 * ts * ws1));
      const half* np = normed_f16 + (size_t)(m_base + gid) * HC_DIM + h * H_DIM + dc;
      sh_acc[h][gid][dt * 8 + c0] = g0 * __half2float(np[c0]);
      sh_acc[h][gid][dt * 8 + c1] = g1 * __half2float(np[c1]);
    }
    if (m_base + gid + 8 < M) {
      float ts = sh_tsc[gid + 8];
      float g2 = 1.0f / (1.0f + expf(-(float)d2 * ts * ws0));
      float g3 = 1.0f / (1.0f + expf(-(float)d3 * ts * ws1));
      const half* np = normed_f16 + (size_t)(m_base + gid + 8) * HC_DIM + h * H_DIM + dc;
      sh_acc[h][gid + 8][dt * 8 + c0] = g2 * __half2float(np[c0]);
      sh_acc[h][gid + 8][dt * 8 + c1] = g3 * __half2float(np[c1]);
    }
  }
  __syncthreads();

  const int rm = tid >> 3; // 0..15
  const int cn = tid & 7;  // 0..7
  if (m_base + rm < M) {
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
      int cc = dt * 8 + cn;
      float s = sh_acc[0][rm][cc] + sh_acc[1][rm][cc] + sh_acc[2][rm][cc] + sh_acc[3][rm][cc];
      mixed_f16[(size_t)(m_base + rm) * H_DIM + d_base + cc] = __float2half_rn(s * 0.25f);
    }
  }
}

// Small unquantized FP16 GEMM (hc.inject [4,8192], gdn a/b [32,2048], router [256,2048], sh_gate [1,2048], sel_hproj [256,2048])
// Grid: (N, ceil(M / 8), 1), Block: (128, 1, 1) -> loads W[row, K] ONCE for up to 8 rows M!
// act_mode: 0=none, 1=silu, 2=sigmoid, 3=2*sigmoid; out_is_f16: 0=float*, 1=half*
extern "C" __global__ void qw4_f16_gemm_act(
    const half* __restrict__ W,
    const half* __restrict__ X,
    void*       __restrict__ Y,
    int M, int K, int N, float scale, int act_mode, int out_is_f16)
{
  const int row = blockIdx.x;
  const int m0 = blockIdx.y * 8;
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  if (row >= N) return;
  const int mb = min(8, M - m0);
  if (mb <= 0) return;

  const half2* wp = reinterpret_cast<const half2*>(W + (size_t)row * K);
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  const int K2 = K >> 1;
  for (int i = tid; i < K2; i += 128) {
    half2 wv = __ldg(&wp[i]);
    float w0 = __half2float(__low2half(wv)), w1 = __half2float(__high2half(wv));
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      if (j < mb) {
        half2 xv = __ldg(&reinterpret_cast<const half2*>(X + (size_t)(m0 + j) * K)[i]);
        acc[j] = fmaf(__half2float(__low2half(xv)), w0, fmaf(__half2float(__high2half(xv)), w1, acc[j]));
      }
    }
  }

  __shared__ float sm[4][8];
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    if (j < mb) {
      float s = wsum32(acc[j]);
      if (lane == 0) sm[wid][j] = s;
    }
  }
  __syncthreads();
  if (tid < mb) {
    float v = (sm[0][tid] + sm[1][tid] + sm[2][tid] + sm[3][tid]) * scale;
    if (act_mode == 1)      v = v / (1.0f + expf(-v));
    else if (act_mode == 2) v = 1.0f / (1.0f + expf(-v));
    else if (act_mode == 3) v = 2.0f / (1.0f + expf(-v));
    size_t idx = (size_t)(m0 + tid) * N + row;
    if (out_is_f16) reinterpret_cast<half*>(Y)[idx] = __float2half_rn(v);
    else            reinterpret_cast<float*>(Y)[idx] = v;
  }
}

// Fused Router [256, 2048] + Shared-Expert Gate [1, 2048] (sigmoid) -> eliminates 40 1-CTA launches!
// Grid: (257, ceil(M / 8), 1), Block: (128, 1, 1)
extern "C" __global__ void qw4_router_and_shgate_f16(
    const half* __restrict__ W_rt,
    const half* __restrict__ W_shg,
    const half* __restrict__ X,
    float*      __restrict__ rt_out,
    float*      __restrict__ shg_out,
    int M)
{
  const int row = blockIdx.x;
  const int m0 = blockIdx.y * 8;
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int mb = min(8, M - m0);
  if (row > 256 || mb <= 0) return;
  const half2* wp = reinterpret_cast<const half2*>(row < 256 ? (W_rt + (size_t)row * H_DIM) : W_shg);
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int i = tid; i < (H_DIM >> 1); i += 128) {
    half2 wv = __ldg(&wp[i]);
    float w0 = __half2float(__low2half(wv)), w1 = __half2float(__high2half(wv));
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      if (j < mb) {
        half2 xv = __ldg(&reinterpret_cast<const half2*>(X + (size_t)(m0 + j) * H_DIM)[i]);
        acc[j] = fmaf(__half2float(__low2half(xv)), w0, fmaf(__half2float(__high2half(xv)), w1, acc[j]));
      }
    }
  }
  __shared__ float sm[4][8];
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    if (j < mb) { float s = wsum32(acc[j]); if (lane == 0) sm[wid][j] = s; }
  }
  __syncthreads();
  if (tid < mb) {
    float v = sm[0][tid] + sm[1][tid] + sm[2][tid] + sm[3][tid];
    if (row < 256) rt_out[(size_t)(m0 + tid) * 256 + row] = v;
    else           shg_out[m0 + tid] = 1.0f / (1.0f + expf(-v));
  }
}

// Fused GDN a [32, 2048] + b [32, 2048] -> eliminates 30 launches + doubles SM utilization!
// Grid: (64, ceil(M / 8), 1), Block: (128, 1, 1)
extern "C" __global__ void qw4_gdn_ab_f16(
    const half* __restrict__ W_a,
    const half* __restrict__ W_b,
    const half* __restrict__ X,
    float*      __restrict__ a_out,
    float*      __restrict__ b_out,
    int M)
{
  const int row = blockIdx.x;
  const int m0 = blockIdx.y * 8;
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int mb = min(8, M - m0);
  if (row >= 64 || mb <= 0) return;
  const bool is_b = (row >= 32);
  const int r = is_b ? (row - 32) : row;
  const half2* wp = reinterpret_cast<const half2*>((is_b ? W_b : W_a) + (size_t)r * H_DIM);
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int i = tid; i < (H_DIM >> 1); i += 128) {
    half2 wv = __ldg(&wp[i]);
    float w0 = __half2float(__low2half(wv)), w1 = __half2float(__high2half(wv));
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      if (j < mb) {
        half2 xv = __ldg(&reinterpret_cast<const half2*>(X + (size_t)(m0 + j) * H_DIM)[i]);
        acc[j] = fmaf(__half2float(__low2half(xv)), w0, fmaf(__half2float(__high2half(xv)), w1, acc[j]));
      }
    }
  }
  __shared__ float sm[4][8];
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    if (j < mb) { float s = wsum32(acc[j]); if (lane == 0) sm[wid][j] = s; }
  }
  __syncthreads();
  if (tid < mb) {
    float v = sm[0][tid] + sm[1][tid] + sm[2][tid] + sm[3][tid];
    (is_b ? b_out : a_out)[(size_t)(m0 + tid) * GDN_VH + r] = v;
  }
}

// ============================================================================
// 2. Layer 1 PLE (Engram Fusion + Dilated Causal Conv1d + Speculative Commit)
// ============================================================================

// Grid: (HC_M=4, M, 1), Block: (32, 1, 1)
extern "C" __global__ void qw4_ple_gate_norm(
    const float*        __restrict__ streams,
    const float*        __restrict__ ple_key,
    const float*        __restrict__ ple_val,
    const __nv_bfloat16* __restrict__ norm_key_bf16,
    const __nv_bfloat16* __restrict__ norm_query_bf16,
    const __nv_bfloat16* __restrict__ norm_conv_bf16,
    float*              __restrict__ gated_out,
    float*              __restrict__ normed_c_out,
    int M)
{
  int lane = threadIdx.x, h = blockIdx.x, m = blockIdx.y;
  if (m >= M) return;
  const float* kp = ple_key + (size_t)m * HC_DIM + h * H_DIM;
  const float* sp = streams + (size_t)m * HC_DIM + h * H_DIM;
  const float* vp = ple_val + (size_t)m * H_DIM;
  const __nv_bfloat16* nkw = norm_key_bf16 + h * H_DIM;
  const __nv_bfloat16* nqw = norm_query_bf16 + h * H_DIM;
  const __nv_bfloat16* ncw = norm_conv_bf16 + h * H_DIM;

  float sk = 0.0f, sq = 0.0f;
  for (int i = lane * 4; i < H_DIM; i += 128) {
    float4 kv = *reinterpret_cast<const float4*>(kp + i);
    float4 sv = *reinterpret_cast<const float4*>(sp + i);
    sk += kv.x*kv.x + kv.y*kv.y + kv.z*kv.z + kv.w*kv.w;
    sq += sv.x*sv.x + sv.y*sv.y + sv.z*sv.z + sv.w*sv.w;
  }
  float rk = rsqrtf(wsum32(sk) * (1.0f / 2048.0f) + 1e-6f);
  float rq = rsqrtf(wsum32(sq) * (1.0f / 2048.0f) + 1e-6f);

  float dsum = 0.0f;
  for (int i = lane * 4; i < H_DIM; i += 128) {
    float4 kv = *reinterpret_cast<const float4*>(kp + i);
    float4 sv = *reinterpret_cast<const float4*>(sp + i);
    float kw0 = __bfloat162float(nkw[i+0]) + 1.0f, kw1 = __bfloat162float(nkw[i+1]) + 1.0f;
    float kw2 = __bfloat162float(nkw[i+2]) + 1.0f, kw3 = __bfloat162float(nkw[i+3]) + 1.0f;
    float qw0 = __bfloat162float(nqw[i+0]) + 1.0f, qw1 = __bfloat162float(nqw[i+1]) + 1.0f;
    float qw2 = __bfloat162float(nqw[i+2]) + 1.0f, qw3 = __bfloat162float(nqw[i+3]) + 1.0f;
    dsum += (sv.x * rq * qw0) * (kv.x * rk * kw0) + (sv.y * rq * qw1) * (kv.y * rk * kw1)
          + (sv.z * rq * qw2) * (kv.z * rk * kw2) + (sv.w * rq * qw3) * (kv.w * rk * kw3);
  }
  float g = wsum32(dsum) * PLE_GSC;
  float a = sqrtf(fmaxf(fabsf(g), 1e-6f));
  float ss = (g > 0.0f) ? a : ((g < 0.0f) ? -a : 0.0f);
  float sg = 1.0f / (1.0f + expf(-ss));

  float s2 = 0.0f;
  float* gp = gated_out + (size_t)m * HC_DIM + h * H_DIM;
  for (int i = lane * 4; i < H_DIM; i += 128) {
    float4 vv = *reinterpret_cast<const float4*>(vp + i);
    float4 gv = make_float4(__half2float(__float2half_rn(vv.x)) * sg,
                            __half2float(__float2half_rn(vv.y)) * sg,
                            __half2float(__float2half_rn(vv.z)) * sg,
                            __half2float(__float2half_rn(vv.w)) * sg);
    *reinterpret_cast<float4*>(gp + i) = gv;
    s2 += gv.x*gv.x + gv.y*gv.y + gv.z*gv.z + gv.w*gv.w;
  }
  float rc = rsqrtf(wsum32(s2) * (1.0f / 2048.0f) + 1e-6f);
  float* nc = normed_c_out + (size_t)m * HC_DIM + h * H_DIM;
  for (int i = lane * 4; i < H_DIM; i += 128) {
    float4 gv = *reinterpret_cast<const float4*>(gp + i);
    float cw0 = __bfloat162float(ncw[i+0]) + 1.0f, cw1 = __bfloat162float(ncw[i+1]) + 1.0f;
    float cw2 = __bfloat162float(ncw[i+2]) + 1.0f, cw3 = __bfloat162float(ncw[i+3]) + 1.0f;
    float4 out4 = make_float4(__half2float(__float2half_rn(gv.x * rc * cw0)),
                              __half2float(__float2half_rn(gv.y * rc * cw1)),
                              __half2float(__float2half_rn(gv.z * rc * cw2)),
                              __half2float(__float2half_rn(gv.w * rc * cw3)));
    *reinterpret_cast<float4*>(nc + i) = out4;
  }
}

// Grid: (HC_DIM / 128 = 64, 1, 1), Block: (128, 1, 1)
extern "C" __global__ void qw4_ple_dilated_conv_add(
    const float* __restrict__ gated_m,
    const float* __restrict__ normed_c_m,
    float*       __restrict__ conv_state, // [9, 8192]
    const half*  __restrict__ conv_w,     // [8192, 4]
    float*       __restrict__ streams_m,
    int M, int write_cs)
{
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= HC_DIM) return;
  const half* w = conv_w + c * 4;
  float w0 = __half2float(w[0]), w1 = __half2float(w[1]), w2 = __half2float(w[2]), w3 = __half2float(w[3]);
  float s0 = conv_state[0 * HC_DIM + c], s1 = conv_state[1 * HC_DIM + c], s2 = conv_state[2 * HC_DIM + c];
  float s3 = conv_state[3 * HC_DIM + c], s4 = conv_state[4 * HC_DIM + c], s5 = conv_state[5 * HC_DIM + c];
  float s6 = conv_state[6 * HC_DIM + c], s7 = conv_state[7 * HC_DIM + c], s8 = conv_state[8 * HC_DIM + c];
  for (int m = 0; m < M; ++m) {
    size_t idx = (size_t)m * HC_DIM + c;
    float x3 = normed_c_m[idx];
    float y = fmaf(s0, w0, fmaf(s3, w1, fmaf(s6, w2, x3 * w3)));
    streams_m[idx] += gated_m[idx] + y / (1.0f + expf(-y));
    s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5; s5 = s6; s6 = s7; s7 = s8; s8 = x3;
  }
  if (write_cs) {
    conv_state[0 * HC_DIM + c] = s0; conv_state[1 * HC_DIM + c] = s1; conv_state[2 * HC_DIM + c] = s2;
    conv_state[3 * HC_DIM + c] = s3; conv_state[4 * HC_DIM + c] = s4; conv_state[5 * HC_DIM + c] = s5;
    conv_state[6 * HC_DIM + c] = s6; conv_state[7 * HC_DIM + c] = s7; conv_state[8 * HC_DIM + c] = s8;
  }
}

// Replay n_acc = d_state[2] frames from rep_nc into PLE conv_state. Grid: (64, 1, 1), Block: (128, 1, 1)
extern "C" __global__ void qw4_ple_conv_commit_ind(
    const float*   __restrict__ rep_nc,
    float*         __restrict__ conv_state,
    const int32_t* __restrict__ d_state)
{
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  int n_acc = d_state[2];
  if (c >= HC_DIM || n_acc <= 0) return;
  float s0 = conv_state[0 * HC_DIM + c], s1 = conv_state[1 * HC_DIM + c], s2 = conv_state[2 * HC_DIM + c];
  float s3 = conv_state[3 * HC_DIM + c], s4 = conv_state[4 * HC_DIM + c], s5 = conv_state[5 * HC_DIM + c];
  float s6 = conv_state[6 * HC_DIM + c], s7 = conv_state[7 * HC_DIM + c], s8 = conv_state[8 * HC_DIM + c];
  for (int m = 0; m < n_acc; ++m) {
    s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5; s5 = s6; s6 = s7; s7 = s8;
    s8 = rep_nc[(size_t)m * HC_DIM + c];
  }
  conv_state[0 * HC_DIM + c] = s0; conv_state[1 * HC_DIM + c] = s1; conv_state[2 * HC_DIM + c] = s2;
  conv_state[3 * HC_DIM + c] = s3; conv_state[4 * HC_DIM + c] = s4; conv_state[5 * HC_DIM + c] = s5;
  conv_state[6 * HC_DIM + c] = s6; conv_state[7 * HC_DIM + c] = s7; conv_state[8 * HC_DIM + c] = s8;
}

// ============================================================================
// 3. GDN Linear Attention (30 Layers, BF16 State / FP32 Compute, In-Register!)
// ============================================================================

// Causal conv1d (k=4, BF16 weights) + SiLU. Optionally saves raw qkv_in to rep_qkv when write_cs == 0!
// Grid: (GDN_QKV / 128 = 64, 1, 1), Block: (128, 1, 1)
extern "C" __global__ void qw4_gdn_conv_silu(
    const float*         __restrict__ qkv_in,
    float*               __restrict__ conv_state, // [3, 8192]
    const __nv_bfloat16* __restrict__ conv_w,     // [8192, 4]
    float*               __restrict__ qkv_out,
    float*               __restrict__ rep_qkv,    // NULL or [M, 8192]
    int M, int write_cs)
{
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= GDN_QKV) return;
  const __nv_bfloat16* w = conv_w + c * 4;
  float w0 = __bfloat162float(w[0]), w1 = __bfloat162float(w[1]);
  float w2 = __bfloat162float(w[2]), w3 = __bfloat162float(w[3]);
  float s0 = conv_state[0 * GDN_QKV + c];
  float s1 = conv_state[1 * GDN_QKV + c];
  float s2 = conv_state[2 * GDN_QKV + c];
  for (int m = 0; m < M; ++m) {
    size_t idx = (size_t)m * GDN_QKV + c;
    float s3 = qkv_in[idx];
    if (rep_qkv != nullptr) rep_qkv[idx] = s3;
    float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, s3 * w3)));
    qkv_out[idx] = y / (1.0f + expf(-y));
    s0 = s1; s1 = s2; s2 = s3;
  }
  if (write_cs) {
    conv_state[0 * GDN_QKV + c] = s0;
    conv_state[1 * GDN_QKV + c] = s1;
    conv_state[2 * GDN_QKV + c] = s2;
  }
}

// Advance 3-frame GDN conv_state by n_acc = d_state[2] from rep_qkv. Grid: (64, 1, 1), Block: (128, 1, 1)
extern "C" __global__ void qw4_gdn_conv_commit_ind(
    const float*   __restrict__ rep_qkv,
    float*         __restrict__ conv_state,
    const int32_t* __restrict__ d_state)
{
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  int n_acc = d_state[2];
  if (c >= GDN_QKV || n_acc <= 0) return;
  float s0 = conv_state[0 * GDN_QKV + c];
  float s1 = conv_state[1 * GDN_QKV + c];
  float s2 = conv_state[2 * GDN_QKV + c];
  for (int m = 0; m < n_acc; ++m) {
    s0 = s1; s1 = s2; s2 = rep_qkv[(size_t)m * GDN_QKV + c];
  }
  conv_state[0 * GDN_QKV + c] = s0;
  conv_state[1 * GDN_QKV + c] = s1;
  conv_state[2 * GDN_QKV + c] = s2;
}

// In-Register FP32-State / FP32-Compute GDN DeltaNet (matches config.json mamba_ssm_dtype="float32" -> 0-ULP M=1/M=8/M=64!)
// Grid: (GDN_VH=32, 4, 1) -> 128 CTAs; Block: (128, 1, 1) -> 4 warps x 32 lanes!
// Each thread holds 32 FP32 rows of S[128][32] in registers -> loads S ONCE, loops M tokens in-register, writes S ONCE (if write_s)!
extern "C" __global__ __launch_bounds__(128, 4)
void qw4_gdn_delta_bf16(
    const float*         __restrict__ qkv_m,     // [M, 8192] (post conv+silu)
    const float*         __restrict__ b_in_m,    // [M, 32]
    const float*         __restrict__ a_in_m,    // [M, 32]
    const __nv_bfloat16* __restrict__ dt_bias,   // [32]
    const __nv_bfloat16* __restrict__ a_log,     // [32]
    float*               __restrict__ S_all,     // [32, 128, 128] FP32
    float*               __restrict__ out_raw_m, // [M, 4096] (NULL if commit-only)
    int M, int write_s)
{
  const int vh = blockIdx.x;
  const int cb = blockIdx.y;       // 0..3 -> 32 columns j = cb*32 + lane
  const int kh = vh >> 1;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;        // 0..3 -> owns 32 rows r0 = wid*32 .. wid*32+31
  const int lane = tid & 31;
  const int j = cb * 32 + lane;
  const int r0 = wid * 32;

  float* Sp = S_all + (size_t)vh * 16384ULL;
  float s_reg[32];
  #pragma unroll
  for (int r = 0; r < 32; ++r)
    s_reg[r] = Sp[(r0 + r) * 128 + j];

  const float dt_b = __bfloat162float(dt_bias[vh]);
  const float ea   = expf(__bfloat162float(a_log[vh]));

  __shared__ float sh_q[128], sh_k[128];
  __shared__ float sh_pred[4][32], sh_out[4][32];

  for (int m = 0; m < M; ++m) {
    const float* qkv = qkv_m + (size_t)m * GDN_QKV;
    if (wid == 0) {
      float4 qv = *reinterpret_cast<const float4*>(qkv + kh * 128 + lane * 4);
      float inv = rsqrtf(wsum32(qv.x*qv.x + qv.y*qv.y + qv.z*qv.z + qv.w*qv.w) + 1e-6f);
      *reinterpret_cast<float4*>(sh_q + lane * 4) = make_float4(qv.x*inv, qv.y*inv, qv.z*inv, qv.w*inv);
    } else if (wid == 1) {
      float4 kv = *reinterpret_cast<const float4*>(qkv + 2048 + kh * 128 + lane * 4);
      float inv = rsqrtf(wsum32(kv.x*kv.x + kv.y*kv.y + kv.z*kv.z + kv.w*kv.w) + 1e-6f);
      *reinterpret_cast<float4*>(sh_k + lane * 4) = make_float4(kv.x*inv, kv.y*inv, kv.z*inv, kv.w*inv);
    }
    __syncthreads();

    float beta_h = 1.0f / (1.0f + expf(-b_in_m[(size_t)m * GDN_VH + vh]));
    float av = a_in_m[(size_t)m * GDN_VH + vh] + dt_b;
    float sp = (av > 20.0f) ? av : log1pf(expf(av));
    float g_h = expf(-sp * ea);

    float pred = 0.0f;
    #pragma unroll
    for (int r = 0; r < 32; ++r) pred = fmaf(sh_k[r0 + r], s_reg[r], pred);
    sh_pred[wid][lane] = pred;
    __syncthreads();

    float pred_tot = sh_pred[0][lane] + sh_pred[1][lane] + sh_pred[2][lane] + sh_pred[3][lane];
    float vv = qkv[4096 + vh * 128 + j];
    float v_delta = (vv - pred_tot * g_h) * beta_h;

    float out_p = 0.0f;
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
      float s_new = fmaf(s_reg[r], g_h, sh_k[r0 + r] * v_delta);
      s_reg[r] = s_new;
      out_p = fmaf(sh_q[r0 + r], s_new, out_p);
    }
    if (out_raw_m != nullptr) {
      sh_out[wid][lane] = out_p;
      __syncthreads();
      if (wid == 0) {
        float out_tot = sh_out[0][lane] + sh_out[1][lane] + sh_out[2][lane] + sh_out[3][lane];
        out_raw_m[(size_t)m * GDN_V + vh * 128 + j] = out_tot * R_SCALE;
      }
    }
    __syncthreads();
  }

  if (write_s) {
    #pragma unroll
    for (int r = 0; r < 32; ++r)
      Sp[(r0 + r) * 128 + j] = s_reg[r];
  }
}

// Indirect commit wrapper (reads M = d_state[2] = n_acc) -> advances FP32 S in-place!
extern "C" __global__ __launch_bounds__(128, 4)
void qw4_gdn_delta_commit_bf16_ind(
    const float*         __restrict__ qkv_m,
    const float*         __restrict__ b_in_m,
    const float*         __restrict__ a_in_m,
    const __nv_bfloat16* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ a_log,
    float*               __restrict__ S_all,
    const int32_t*       __restrict__ d_state)
{
  const int n_acc = d_state[2];
  if (n_acc <= 0) return;
  const int vh = blockIdx.x, cb = blockIdx.y, kh = vh >> 1;
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int j = cb * 32 + lane, r0 = wid * 32;

  float* Sp = S_all + (size_t)vh * 16384ULL;
  float s_reg[32];
  #pragma unroll
  for (int r = 0; r < 32; ++r) s_reg[r] = Sp[(r0 + r) * 128 + j];

  const float dt_b = __bfloat162float(dt_bias[vh]);
  const float ea   = expf(__bfloat162float(a_log[vh]));
  __shared__ float sh_k[128], sh_pred[4][32];

  for (int m = 0; m < n_acc; ++m) {
    const float* qkv = qkv_m + (size_t)m * GDN_QKV;
    if (wid == 0) {
      float4 kv = *reinterpret_cast<const float4*>(qkv + 2048 + kh * 128 + lane * 4);
      float inv = rsqrtf(wsum32(kv.x*kv.x + kv.y*kv.y + kv.z*kv.z + kv.w*kv.w) + 1e-6f);
      *reinterpret_cast<float4*>(sh_k + lane * 4) = make_float4(kv.x*inv, kv.y*inv, kv.z*inv, kv.w*inv);
    }
    __syncthreads();
    float beta_h = 1.0f / (1.0f + expf(-b_in_m[(size_t)m * GDN_VH + vh]));
    float av = a_in_m[(size_t)m * GDN_VH + vh] + dt_b;
    float sp = (av > 20.0f) ? av : log1pf(expf(av));
    float g_h = expf(-sp * ea);

    float pred = 0.0f;
    #pragma unroll
    for (int r = 0; r < 32; ++r) pred = fmaf(sh_k[r0 + r], s_reg[r], pred);
    sh_pred[wid][lane] = pred;
    __syncthreads();
    float pred_tot = sh_pred[0][lane] + sh_pred[1][lane] + sh_pred[2][lane] + sh_pred[3][lane];
    float v_delta = (qkv[4096 + vh * 128 + j] - pred_tot * g_h) * beta_h;
    #pragma unroll
    for (int r = 0; r < 32; ++r) s_reg[r] = fmaf(s_reg[r], g_h, sh_k[r0 + r] * v_delta);
    __syncthreads();
  }
  #pragma unroll
  for (int r = 0; r < 32; ++r) Sp[(r0 + r) * 128 + j] = s_reg[r];
}

// GDN Output RMSNorm (PLAIN BF16 weight — NO +1.0!) * sigmoid(z) -> FP16 [M, 4096]
// Grid: (GDN_VH=32, M, 1), Block: (32, 1, 1)
extern "C" __global__ void qw4_gdn_rmsnorm_gate(
    const float*         __restrict__ out_raw_m,
    const float*         __restrict__ z_in_m,
    const __nv_bfloat16* __restrict__ norm_w_bf16, // [128] PLAIN weight!
    half*                __restrict__ out_fp16_m,
    int M)
{
  int lane = threadIdx.x, vh = blockIdx.x, m = blockIdx.y;
  if (m >= M) return;
  size_t off = (size_t)m * GDN_V + vh * 128 + lane * 4;
  float4 v = *reinterpret_cast<const float4*>(out_raw_m + off);
  float rstd = rsqrtf(wsum32(v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w) * (1.0f / 128.0f) + 1e-6f);
  float4 zv = *reinterpret_cast<const float4*>(z_in_m + off);
  float w0 = __bfloat162float(norm_w_bf16[lane*4 + 0]);
  float w1 = __bfloat162float(norm_w_bf16[lane*4 + 1]);
  float w2 = __bfloat162float(norm_w_bf16[lane*4 + 2]);
  float w3 = __bfloat162float(norm_w_bf16[lane*4 + 3]);
  half* dst = out_fp16_m + off;
  *reinterpret_cast<half2*>(dst)     = __floats2half2_rn(v.x * rstd * w0 / (1.0f + expf(-zv.x)),
                                                         v.y * rstd * w1 / (1.0f + expf(-zv.y)));
  *reinterpret_cast<half2*>(dst + 2) = __floats2half2_rn(v.z * rstd * w2 / (1.0f + expf(-zv.z)),
                                                         v.w * rstd * w3 / (1.0f + expf(-zv.w)));
}

// ============================================================================
// 4. QSA Full Attention + Block-4 Sparse Indexer + 200K H32-LMCubic KV Cache!
// ============================================================================
// 4-token-block-contiguous H32-LMCubic KV layout for HD=256 (8 subgroups of 32 dims/token):
//   Per 4-token block for 1 KV head:
//     uint32_t q_words[4 * 8 * BITS]  (= 128 * BITS bytes)
//     half     scales [4 * 8]         (= 64 bytes)
//   Total block bytes:
//     BITS=4 -> 512 + 64 = 576 B (64B aligned! 144 B/tok-head -> 1.10 GiB for 204,800 toks x 10 layers!)
//     BITS=3 -> 384 + 64 = 448 B (64B aligned!)
//     BITS=2 -> 256 + 64 = 320 B (64B aligned! K3V2 = 0.73 GiB for 204,800 toks x 10 layers!)

template <int BITS>
__device__ __forceinline__ constexpr size_t blk4_bytes() {
  return (size_t)(4 * 8 * BITS * 4 + 4 * 8 * 2);
}

template <int BITS>
__device__ __forceinline__ float qsa_decode_level(int q, float compand_a) {
  constexpr float inv_n = 1.0f / (float)(1 << BITS);
  float t = fmaf(2.0f * q + 1.0f, inv_n, -1.0f);
  if (compand_a > 0.0f) return t * fmaf(t * t, 1.0f - compand_a, compand_a);
  return t;
}

template <int BITS>
__device__ __forceinline__ void qsa_pack_h32_128(
    float v0, float v1, float v2, float v3,
    uint32_t* __restrict__ out_u32,
    half*     __restrict__ out_scales,
    uint32_t* __restrict__ sh_pack,
    int lane, float compand_a)
{
  const int sg = lane >> 3; // 0..3
  const int sl = lane & 7;  // 0..7
  if (lane < 4 * BITS) sh_pack[lane] = 0;
  __syncwarp();

  float s = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))) + 1e-10f;
  #pragma unroll
  for (int o = 1; o < 8; o <<= 1) s = fmaxf(s, __shfl_xor_sync(0xffffffffu, s, o));
  float inv_s = 1.0f / s;

  uint32_t q0, q1, q2, q3;
  if (compand_a > 0.0f) {
    LMCubic<BITS> lm(compand_a);
    auto cl = [](float x) { return fmaxf(-1.0f, fminf(1.0f, x)); };
    q0 = lm.encode(cl(v0 * inv_s)); q1 = lm.encode(cl(v1 * inv_s));
    q2 = lm.encode(cl(v2 * inv_s)); q3 = lm.encode(cl(v3 * inv_s));
  } else {
    constexpr float mf = (float)(1 << (BITS - 1));
    constexpr int qmax = (1 << BITS) - 1;
    auto qf = [&](float v) -> uint32_t {
      return (uint32_t)max(0, min(qmax, __float2int_rd(fmaf(v * inv_s, mf, mf))));
    };
    q0 = qf(v0); q1 = qf(v1); q2 = qf(v2); q3 = qf(v3);
  }

  uint32_t packed = q0 | (q1 << BITS) | (q2 << (2 * BITS)) | (q3 << (3 * BITS));
  int bit_pos = sl * 4 * BITS;
  int widx = bit_pos >> 5;
  int boff = bit_pos & 31;
  uint32_t lo = packed << boff;
  uint32_t hi = (boff == 0) ? 0u : (packed >> (32 - boff));
  if (lo) atomicOr(&sh_pack[sg * BITS + widx], lo);
  if (hi && (widx + 1 < BITS)) atomicOr(&sh_pack[sg * BITS + widx + 1], hi);
  __syncwarp();

  if (lane < 4 * BITS) out_u32[lane] = sh_pack[lane];
  if (sl == 0) out_scales[sg] = __float2half_rn(s);
}

// QSA QK RMSNorm (1+w) + Partial 64-dim RoPE (theta=10M) + H32 Transform + Block-4 LMCubic KV Store + Sinks/Recent!
// Note: q_out_h32 is H32-rotated so Q.K = (Q*H32).(K*H32) directly! Gate is copied to g_out_f16!
// Grid: (QSA_QH + QSA_KVH = 18, M, 1), Block: (32, 1, 1)
template <int K_BITS, int V_BITS>
__device__ __forceinline__ void qsa_store_impl(
    const float*         __restrict__ qg_in_m,
    const float*         __restrict__ k_in_m,
    const float*         __restrict__ v_in_m,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    half*                __restrict__ q_out_h32,
    half*                __restrict__ g_out_f16,
    uint8_t*             __restrict__ k_blocks,
    uint8_t*             __restrict__ v_blocks,
    half*                __restrict__ k_sink,
    half*                __restrict__ v_sink,
    half*                __restrict__ k_recent,
    half*                __restrict__ v_recent,
    const int32_t*       __restrict__ d_state,
    int M, int n_sinks, int n_recent, float compand_a)
{
  const int lane = threadIdx.x;
  const int grp = blockIdx.x;
  const int m = blockIdx.y;
  if (m >= M) return;
  const int pos = d_state[0] + m;
  const bool is_q = (grp < QSA_QH);
  const int h = is_q ? grp : (grp - QSA_QH);

  const float* src = is_q ? (qg_in_m + (size_t)m * QSA_QG + h * 512)
                          : (k_in_m  + (size_t)m * QSA_KV + h * 256);
  const __nv_bfloat16* nw = is_q ? q_norm_w : k_norm_w;

  float v[8];
  float ss = 0.0f;
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    v[k] = src[k * 32 + lane];
    ss = fmaf(v[k], v[k], ss);
  }
  float rstd = rsqrtf(wsum32(ss) * (1.0f / 256.0f) + 1e-6f);
  #pragma unroll
  for (int k = 0; k < 8; ++k)
    v[k] = v[k] * rstd * (1.0f + __bfloat162float(nw[k * 32 + lane]));

  float inv_freq = powf(10000000.0f, -((float)(2 * lane) / 64.0f));
  float ang = (float)pos * inv_freq;
  float ca, sa; __sincosf(ang, &sa, &ca);
  float r0 = v[0] * ca - v[1] * sa;
  float r1 = v[1] * ca + v[0] * sa;
  v[0] = r0; v[1] = r1;

  __shared__ float sh_tmp[256];
  __shared__ uint32_t sh_pack[32];
  #pragma unroll
  for (int k = 0; k < 8; ++k) sh_tmp[k * 32 + lane] = v[k];
  __syncwarp();

  float a0 = sh_tmp[lane*4 + 0], a1 = sh_tmp[lane*4 + 1], a2 = sh_tmp[lane*4 + 2], a3 = sh_tmp[lane*4 + 3];
  float b0 = sh_tmp[128 + lane*4 + 0], b1 = sh_tmp[128 + lane*4 + 1], b2 = sh_tmp[128 + lane*4 + 2], b3 = sh_tmp[128 + lane*4 + 3];
  had32_128(a0, a1, a2, a3, lane);
  had32_128(b0, b1, b2, b3, lane);

  if (is_q) {
    half* qd = q_out_h32 + ((size_t)m * QSA_QH + h) * 256;
    *reinterpret_cast<half2*>(qd + lane*4 + 0)       = __floats2half2_rn(a0, a1);
    *reinterpret_cast<half2*>(qd + lane*4 + 2)       = __floats2half2_rn(a2, a3);
    *reinterpret_cast<half2*>(qd + 128 + lane*4 + 0) = __floats2half2_rn(b0, b1);
    *reinterpret_cast<half2*>(qd + 128 + lane*4 + 2) = __floats2half2_rn(b2, b3);
    const float* gp = qg_in_m + (size_t)m * QSA_QG + h * 512 + 256;
    half* gd = g_out_f16 + ((size_t)m * QSA_QH + h) * 256;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      int idx = k * 64 + lane * 2;
      *reinterpret_cast<half2*>(gd + idx) = __floats2half2_rn(gp[idx], gp[idx + 1]);
    }
  } else {
    const int blk = pos >> 2;
    const int sub = pos & 3;
    const size_t b_idx = (size_t)blk * QSA_KVH + h;
    if (pos < n_sinks && k_sink != nullptr) {
      half* sp = k_sink + ((size_t)pos * QSA_KVH + h) * 256;
      *reinterpret_cast<half2*>(sp + lane*4 + 0)       = __floats2half2_rn(a0, a1);
      *reinterpret_cast<half2*>(sp + lane*4 + 2)       = __floats2half2_rn(a2, a3);
      *reinterpret_cast<half2*>(sp + 128 + lane*4 + 0) = __floats2half2_rn(b0, b1);
      *reinterpret_cast<half2*>(sp + 128 + lane*4 + 2) = __floats2half2_rn(b2, b3);
    }
    if (n_recent > 0 && k_recent != nullptr) {
      half* rp = k_recent + ((size_t)(pos & 255) * QSA_KVH + h) * 256;
      *reinterpret_cast<half2*>(rp + lane*4 + 0)       = __floats2half2_rn(a0, a1);
      *reinterpret_cast<half2*>(rp + lane*4 + 2)       = __floats2half2_rn(a2, a3);
      *reinterpret_cast<half2*>(rp + 128 + lane*4 + 0) = __floats2half2_rn(b0, b1);
      *reinterpret_cast<half2*>(rp + 128 + lane*4 + 2) = __floats2half2_rn(b2, b3);
    }
    uint8_t* kbp = k_blocks + b_idx * blk4_bytes<K_BITS>();
    uint32_t* kq = reinterpret_cast<uint32_t*>(kbp);
    half* ksc = reinterpret_cast<half*>(kbp + 4 * 8 * K_BITS * 4);
    qsa_pack_h32_128<K_BITS>(a0, a1, a2, a3, kq + (sub * 8 + 0) * K_BITS, ksc + sub * 8 + 0, sh_pack, lane, compand_a);
    qsa_pack_h32_128<K_BITS>(b0, b1, b2, b3, kq + (sub * 8 + 4) * K_BITS, ksc + sub * 8 + 4, sh_pack, lane, compand_a);

    const float* vp = v_in_m + (size_t)m * QSA_KV + h * 256;
    float4 va = *reinterpret_cast<const float4*>(vp + lane * 4);
    float4 vb = *reinterpret_cast<const float4*>(vp + 128 + lane * 4);
    had32_128(va.x, va.y, va.z, va.w, lane);
    had32_128(vb.x, vb.y, vb.z, vb.w, lane);

    if (pos < n_sinks && v_sink != nullptr) {
      half* sp = v_sink + ((size_t)pos * QSA_KVH + h) * 256;
      *reinterpret_cast<half2*>(sp + lane*4 + 0)       = __floats2half2_rn(va.x, va.y);
      *reinterpret_cast<half2*>(sp + lane*4 + 2)       = __floats2half2_rn(va.z, va.w);
      *reinterpret_cast<half2*>(sp + 128 + lane*4 + 0) = __floats2half2_rn(vb.x, vb.y);
      *reinterpret_cast<half2*>(sp + 128 + lane*4 + 2) = __floats2half2_rn(vb.z, vb.w);
    }
    if (n_recent > 0 && v_recent != nullptr) {
      half* rp = v_recent + ((size_t)(pos & 255) * QSA_KVH + h) * 256;
      *reinterpret_cast<half2*>(rp + lane*4 + 0)       = __floats2half2_rn(va.x, va.y);
      *reinterpret_cast<half2*>(rp + lane*4 + 2)       = __floats2half2_rn(va.z, va.w);
      *reinterpret_cast<half2*>(rp + 128 + lane*4 + 0) = __floats2half2_rn(vb.x, vb.y);
      *reinterpret_cast<half2*>(rp + 128 + lane*4 + 2) = __floats2half2_rn(vb.z, vb.w);
    }
    uint8_t* vbp = v_blocks + b_idx * blk4_bytes<V_BITS>();
    uint32_t* vq = reinterpret_cast<uint32_t*>(vbp);
    half* vsc = reinterpret_cast<half*>(vbp + 4 * 8 * V_BITS * 4);
    qsa_pack_h32_128<V_BITS>(va.x, va.y, va.z, va.w, vq + (sub * 8 + 0) * V_BITS, vsc + sub * 8 + 0, sh_pack, lane, compand_a);
    qsa_pack_h32_128<V_BITS>(vb.x, vb.y, vb.z, vb.w, vq + (sub * 8 + 4) * V_BITS, vsc + sub * 8 + 4, sh_pack, lane, compand_a);
  }
}

extern "C" __global__ void qw4_qsa_store_q4_ind(
    const float* qg, const float* k, const float* v,
    const __nv_bfloat16* qnw, const __nv_bfloat16* knw,
    half* qh32, half* gf16, uint8_t* kb, uint8_t* vb,
    half* ks, half* vs, half* kr, half* vr,
    const int32_t* ds, int M, int ns, int nr, float ca) {
  qsa_store_impl<4, 4>(qg, k, v, qnw, knw, qh32, gf16, kb, vb, ks, vs, kr, vr, ds, M, ns, nr, ca);
}

extern "C" __global__ void qw4_qsa_store_k3v2_ind(
    const float* qg, const float* k, const float* v,
    const __nv_bfloat16* qnw, const __nv_bfloat16* knw,
    half* qh32, half* gf16, uint8_t* kb, uint8_t* vb,
    half* ks, half* vs, half* kr, half* vr,
    const int32_t* ds, int M, int ns, int nr, float ca) {
  qsa_store_impl<3, 2>(qg, k, v, qnw, knw, qh32, gf16, kb, vb, ks, vs, kr, vr, ds, M, ns, nr, ca);
}

// QSA Sparse Indexer Step 1: Q RMSNorm (1+w) + Partial 64-dim RoPE -> idx_q[M, 4, 128]; raw K -> idx_raw_k_ring[1024, 128]
// Grid: (5, M, 1), Block: (32, 1, 1)
extern "C" __global__ void qw4_qsa_idx_qk_update_ind(
    const float*         __restrict__ idx_qk_m,       // [M, 640]
    const __nv_bfloat16* __restrict__ q_ln_w,         // [128] (1+w)
    half*                __restrict__ idx_q_out_m,    // [M, 4, 128]
    half*                __restrict__ idx_raw_k_ring, // [1024, 128]
    const int32_t*       __restrict__ d_state,
    int M)
{
  int lane = threadIdx.x, grp = blockIdx.x, m = blockIdx.y;
  if (m >= M) return;
  int seq_pos = d_state[0] + m;
  if (grp < IDX_QH) {
    const float* src = idx_qk_m + (size_t)m * IDX_QK + grp * 128;
    float v0 = src[lane], v1 = src[32 + lane], v2 = src[64 + lane], v3 = src[96 + lane];
    float rstd = rsqrtf(wsum32(v0*v0 + v1*v1 + v2*v2 + v3*v3) * (1.0f / 128.0f) + 1e-6f);
    v0 *= rstd * (1.0f + __bfloat162float(q_ln_w[lane]));
    v1 *= rstd * (1.0f + __bfloat162float(q_ln_w[32 + lane]));
    v2 *= rstd * (1.0f + __bfloat162float(q_ln_w[64 + lane]));
    v3 *= rstd * (1.0f + __bfloat162float(q_ln_w[96 + lane]));
    float ang = (float)seq_pos * powf(10000000.0f, -((float)(2 * lane) / 64.0f));
    float ca, sa; __sincosf(ang, &sa, &ca);
    half* dst = idx_q_out_m + ((size_t)m * IDX_QH + grp) * 128;
    dst[lane]      = __float2half_rn(v0 * ca - v1 * sa);
    dst[32 + lane] = __float2half_rn(v1 * ca + v0 * sa);
    dst[64 + lane] = __float2half_rn(v2);
    dst[96 + lane] = __float2half_rn(v3);
  } else {
    const float* kp = idx_qk_m + (size_t)m * IDX_QK + 512;
    half* dst = idx_raw_k_ring + (size_t)(seq_pos & 1023) * 128;
    dst[lane]      = __float2half_rn(kp[lane]);
    dst[32 + lane] = __float2half_rn(kp[32 + lane]);
    dst[64 + lane] = __float2half_rn(kp[64 + lane]);
    dst[96 + lane] = __float2half_rn(kp[96 + lane]);
  }
}

// QSA Sparse Indexer Step 2: Pool newly completed 4-token blocks -> idx_k_pool[b, 128]
// Grid: (max_new_blocks = ceil((M + 3)/4), 1, 1), Block: (32, 1, 1)
extern "C" __global__ void qw4_qsa_idx_pool_blocks_ind(
    const half*          __restrict__ idx_raw_k_ring,
    const __nv_bfloat16* __restrict__ k_ln_w,
    half*                __restrict__ idx_k_pool,
    const int32_t*       __restrict__ d_state,
    int M)
{
  int lane = threadIdx.x;
  int pos0 = d_state[0];
  int b0 = pos0 >> 2;
  int b1 = (pos0 + M) >> 2;
  int b = b0 + blockIdx.x;
  if (b >= b1) return;
  int t0 = b * 4;
  float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
  #pragma unroll
  for (int dt = 0; dt < 4; ++dt) {
    const half* rk = idx_raw_k_ring + (size_t)((t0 + dt) & 1023) * 128;
    v0 += __half2float(rk[lane]); v1 += __half2float(rk[32 + lane]);
    v2 += __half2float(rk[64 + lane]); v3 += __half2float(rk[96 + lane]);
  }
  v0 = __half2float(__float2half_rn(v0 * 0.25f));
  v1 = __half2float(__float2half_rn(v1 * 0.25f));
  v2 = __half2float(__float2half_rn(v2 * 0.25f));
  v3 = __half2float(__float2half_rn(v3 * 0.25f));
  float rstd = rsqrtf(wsum32(v0*v0 + v1*v1 + v2*v2 + v3*v3) * (1.0f / 128.0f) + 1e-6f);
  v0 *= rstd * (1.0f + __bfloat162float(k_ln_w[lane]));
  v1 *= rstd * (1.0f + __bfloat162float(k_ln_w[32 + lane]));
  v2 *= rstd * (1.0f + __bfloat162float(k_ln_w[64 + lane]));
  v3 *= rstd * (1.0f + __bfloat162float(k_ln_w[96 + lane]));
  float ang = (float)t0 * powf(10000000.0f, -((float)(2 * lane) / 64.0f));
  float ca, sa; __sincosf(ang, &sa, &ca);
  half* dst = idx_k_pool + (size_t)b * 128;
  dst[lane]      = __float2half_rn(v0 * ca - v1 * sa);
  dst[32 + lane] = __float2half_rn(v1 * ca + v0 * sa);
  dst[64 + lane] = __float2half_rn(v2);
  dst[96 + lane] = __float2half_rn(v3);
}

// QSA Sparse Indexer Step 3: BLACKWELL TENSOR-CORE (mma.m16n8k16) Shared-K-Pool Block Scorer!
// Each CTA handles M_TILE=8 tokens (= 32 query vectors = 2 m=16 MMA tiles!) reading K_pool ONCE for all 8 tokens!
// Grid: (72 for M<=8 else 36, ceil(M / 8), 1), Block: (128, 1, 1) -> 4 warps x 8 blocks = 32 blocks/step!
extern "C" __global__ __launch_bounds__(128, 6)
void qw4_qsa_idx_score_blocks_ind(
    const half*    __restrict__ idx_q_m,      // [M, 4, 128]
    const half*    __restrict__ idx_k_pool,   // [max_blocks, 128]
    half*          __restrict__ scores_f16_m, // [M, max_blocks]
    const int32_t* __restrict__ d_state,
    int M, int max_blocks)
{
  const int m0 = blockIdx.y * 8;
  if (m0 >= M) return;
  const int m_end = min(M, m0 + 8);
  const int max_n_blk = (d_state[0] + m_end - 1) >> 2;
  if (max_n_blk <= 512) return;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;   // 0..3
  const int lane = tid & 31;
  const int gid = lane >> 2;  // 0..7
  const int t4  = lane & 3;   // 0..3
  const int pos0 = d_state[0];
  const bool has_hi = (m0 + 4 < M);

  // Load up to 8 tokens x 4 heads = 32 query vectors [32, 128] into SMEM ONCE (+8 half pad -> zero bank conflicts!)
  __shared__ half sh_q[32][136];
  __shared__ half sh_k[32][136];
  #pragma unroll
  for (int it = 0; it < 4; ++it) {
    int idx = it * 128 + tid;  // 0..511 uint4s (32 rows x 16 uint4s/row)
    int qr = idx >> 4;         // 0..31
    int qc = (idx & 15) << 3;  // 0..120 step 8
    int tm = m0 + (qr >> 2);
    uint4 v = (tm < M)
      ? __ldg(reinterpret_cast<const uint4*>(idx_q_m + (size_t)tm * 512 + (size_t)(qr & 3) * 128 + qc))
      : make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(&sh_q[qr][qc]) = v;
  }
  __syncthreads();

  const int step_b = gridDim.x * 32;
  for (int b_base = blockIdx.x * 32; b_base < max_n_blk; b_base += step_b) {
    // Cooperatively load 32 K_pool blocks [b_base..b_base+31, 0..127] via uint4 (coalesced 128B!)
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
      int idx = it * 128 + tid;
      int kr = idx >> 4;
      int kc = (idx & 15) << 3;
      int gb = b_base + kr;
      uint4 v = (gb < max_n_blk)
        ? __ldg(reinterpret_cast<const uint4*>(idx_k_pool + (size_t)gb * 128 + kc))
        : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&sh_k[kr][kc]) = v;
    }
    __syncthreads();

    float a0_d = 0.0f, a1_d = 0.0f, a2_d = 0.0f, a3_d = 0.0f;
    float b0_d = 0.0f, b1_d = 0.0f, b2_d = 0.0f, b3_d = 0.0f;
    const int kw = wid * 8 + gid;

    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      int kb = kt << 4;
      uint32_t kb0 = *reinterpret_cast<const uint32_t*>(&sh_k[kw][kb + t4 * 2]);
      uint32_t kb1 = *reinterpret_cast<const uint32_t*>(&sh_k[kw][kb + 8 + t4 * 2]);
      uint32_t qa0 = *reinterpret_cast<const uint32_t*>(&sh_q[gid    ][kb + t4 * 2]);
      uint32_t qa1 = *reinterpret_cast<const uint32_t*>(&sh_q[gid + 8][kb + t4 * 2]);
      uint32_t qa2 = *reinterpret_cast<const uint32_t*>(&sh_q[gid    ][kb + 8 + t4 * 2]);
      uint32_t qa3 = *reinterpret_cast<const uint32_t*>(&sh_q[gid + 8][kb + 8 + t4 * 2]);
      mma_m16n8k16_f32_f16(a0_d, a1_d, a2_d, a3_d, qa0, qa1, qa2, qa3, kb0, kb1);
      if (has_hi) {
        uint32_t qb0 = *reinterpret_cast<const uint32_t*>(&sh_q[16 + gid    ][kb + t4 * 2]);
        uint32_t qb1 = *reinterpret_cast<const uint32_t*>(&sh_q[16 + gid + 8][kb + t4 * 2]);
        uint32_t qb2 = *reinterpret_cast<const uint32_t*>(&sh_q[16 + gid    ][kb + 8 + t4 * 2]);
        uint32_t qb3 = *reinterpret_cast<const uint32_t*>(&sh_q[16 + gid + 8][kb + 8 + t4 * 2]);
        mma_m16n8k16_f32_f16(b0_d, b1_d, b2_d, b3_d, qb0, qb1, qb2, qb3, kb0, kb1);
      }
    }

    auto relu_sum4 = [&](float v) -> float {
      v = fmaxf(0.0f, v);
      v += __shfl_xor_sync(0xffffffffu, v, 4);
      v += __shfl_xor_sync(0xffffffffu, v, 8);
      return v;
    };
    a0_d = relu_sum4(a0_d); a1_d = relu_sum4(a1_d);
    a2_d = relu_sum4(a2_d); a3_d = relu_sum4(a3_d);
    if (has_hi) {
      b0_d = relu_sum4(b0_d); b1_d = relu_sum4(b1_d);
      b2_d = relu_sum4(b2_d); b3_d = relu_sum4(b3_d);
    }

    // gid==0 holds tok (m0+0) in a0/a1 and tok (m0+2) in a2/a3; gid==4 holds tok (m0+1) in a0/a1 and tok (m0+3) in a2/a3!
    if ((gid & 3) == 0) {
      const int sub_tok = gid >> 2; // 0 or 1
      const int col0 = b_base + wid * 8 + t4 * 2;
      const int col1 = col0 + 1;
      auto store_pair = [&](int tm, float s0, float s1) {
        if (tm < M) {
          int nb = (pos0 + tm) >> 2;
          if (nb > 512) {
            half* out = scores_f16_m + (size_t)tm * max_blocks;
            if (col0 < nb) out[col0] = __float2half_rn(fminf(s0 * R_SCALE, 65000.0f));
            if (col1 < nb) out[col1] = __float2half_rn(fminf(s1 * R_SCALE, 65000.0f));
          }
        }
      };
      store_pair(m0 + sub_tok,     a0_d, a1_d);
      store_pair(m0 + sub_tok + 2, a2_d, a3_d);
      if (has_hi) {
        store_pair(m0 + sub_tok + 4, b0_d, b1_d);
        store_pair(m0 + sub_tok + 6, b2_d, b3_d);
      }
    }
    __syncthreads();
  }
}

// QSA Sparse Indexer Step 4: ULTRA-FAST 256-Thread Vectorized (uint4 = 8 halfs/thr) 8-Warp Radix Top-512!
// Grid: (M, 1, 1), Block: (256, 1, 1) -> 2,048 blocks per loop step (40x faster than 1-warp scalar!)
extern "C" __global__ __launch_bounds__(256, 1)
void qw4_qsa_idx_select_top512_ind(
    const uint16_t* __restrict__ scores_f16_m,
    int32_t*        __restrict__ sel_blocks_m, // [M, 512]
    const int32_t*  __restrict__ d_state,
    int M, int max_blocks)
{
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int m = blockIdx.x;
  if (m >= M) return;
  const int n_blk = (d_state[0] + m) >> 2;
  if (n_blk <= 512) return;
  const uint16_t* sc = scores_f16_m + (size_t)m * max_blocks;
  int32_t* out = sel_blocks_m + (size_t)m * 512;

  __shared__ int sh_w[8][15];
  __shared__ int sh_bcast[3];
  int lo = 0, hi = 4096, n_gt_hi = 0;

  const int n_vec = n_blk >> 3; // full groups of 8 uint16 (128-bit uint4 aligned because max_blocks is mult of 8!)
  const uint4* sc4 = reinterpret_cast<const uint4*>(sc);

  for (int it = 0; it < 3; ++it) {
    int step = (hi - lo) >> 4;
    int p1=lo+1*step, p2=lo+2*step, p3=lo+3*step, p4=lo+4*step, p5=lo+5*step, p6=lo+6*step, p7=lo+7*step, p8=lo+8*step;
    int p9=lo+9*step, p10=lo+10*step, p11=lo+11*step, p12=lo+12*step, p13=lo+13*step, p14=lo+14*step, p15=lo+15*step;
    int c1=0,c2=0,c3=0,c4=0,c5=0,c6=0,c7=0,c8=0,c9=0,c10=0,c11=0,c12=0,c13=0,c14=0,c15=0;

    auto tally = [&](uint16_t r) {
      int v = (r & 0x8000u) ? 0 : (int)(r >> 3);
      if (v >= p8) {
        c8++;
        if (v >= p12) { c12++; if (v >= p14) { c14++; if (v >= p15) c15++; } else if (v >= p13) c13++; }
        else if (v >= p10) { c10++; if (v >= p11) c11++; }
        else if (v >= p9) c9++;
      } else if (v >= p4) {
        c4++;
        if (v >= p6) { c6++; if (v >= p7) c7++; }
        else if (v >= p5) c5++;
      } else if (v >= p2) {
        c2++; if (v >= p3) c3++;
      } else if (v >= p1) {
        c1++;
      }
    };

    for (int vi = tid; vi < n_vec; vi += 256) {
      uint4 d = __ldg(&sc4[vi]);
      tally((uint16_t)(d.x & 0xffffu)); tally((uint16_t)(d.x >> 16));
      tally((uint16_t)(d.y & 0xffffu)); tally((uint16_t)(d.y >> 16));
      tally((uint16_t)(d.z & 0xffffu)); tally((uint16_t)(d.z >> 16));
      tally((uint16_t)(d.w & 0xffffu)); tally((uint16_t)(d.w >> 16));
    }
    int tail_b = (n_vec << 3) + tid;
    if (tail_b < n_blk) tally(__ldg(&sc[tail_b]));

    int wc[15] = {
      wsum32_i(c1),  wsum32_i(c2),  wsum32_i(c3),  wsum32_i(c4),  wsum32_i(c5),
      wsum32_i(c6),  wsum32_i(c7),  wsum32_i(c8),  wsum32_i(c9),  wsum32_i(c10),
      wsum32_i(c11), wsum32_i(c12), wsum32_i(c13), wsum32_i(c14), wsum32_i(c15)
    };
    if (lane == 0) {
      #pragma unroll
      for (int k = 0; k < 15; ++k) sh_w[wid][k] = wc[k];
    }
    __syncthreads();

    if (tid == 0) {
      int s[15];
      #pragma unroll
      for (int k = 0; k < 15; ++k)
        s[k] = sh_w[0][k] + sh_w[1][k] + sh_w[2][k] + sh_w[3][k]
             + sh_w[4][k] + sh_w[5][k] + sh_w[6][k] + sh_w[7][k];
      int t15 = s[14], t14 = s[13], t13 = t14 + s[12], t12 = s[11];
      int t11 = t12 + s[10], t10 = t12 + s[9], t9 = t10 + s[8], t8 = s[7];
      int t7 = t8 + s[6], t6 = t8 + s[5], t5 = t6 + s[4], t4 = t8 + s[3];
      int t3 = t4 + s[2], t2 = t4 + s[1], t1 = t2 + s[0];
      if      (t15 > 512) { lo = p15; }
      else if (t14 > 512) { lo = p14; hi = p15; n_gt_hi = t15; }
      else if (t13 > 512) { lo = p13; hi = p14; n_gt_hi = t14; }
      else if (t12 > 512) { lo = p12; hi = p13; n_gt_hi = t13; }
      else if (t11 > 512) { lo = p11; hi = p12; n_gt_hi = t12; }
      else if (t10 > 512) { lo = p10; hi = p11; n_gt_hi = t11; }
      else if (t9  > 512) { lo = p9;  hi = p10; n_gt_hi = t10; }
      else if (t8  > 512) { lo = p8;  hi = p9;  n_gt_hi = t9;  }
      else if (t7  > 512) { lo = p7;  hi = p8;  n_gt_hi = t8;  }
      else if (t6  > 512) { lo = p6;  hi = p7;  n_gt_hi = t7;  }
      else if (t5  > 512) { lo = p5;  hi = p6;  n_gt_hi = t6;  }
      else if (t4  > 512) { lo = p4;  hi = p5;  n_gt_hi = t5;  }
      else if (t3  > 512) { lo = p3;  hi = p4;  n_gt_hi = t4;  }
      else if (t2  > 512) { lo = p2;  hi = p3;  n_gt_hi = t3;  }
      else if (t1  > 512) { lo = p1;  hi = p2;  n_gt_hi = t2;  }
      else                {           hi = p1;  n_gt_hi = t1;  }
      sh_bcast[0] = lo; sh_bcast[1] = hi; sh_bcast[2] = n_gt_hi;
    }
    __syncthreads();
    lo = sh_bcast[0]; hi = sh_bcast[1]; n_gt_hi = sh_bcast[2];
  }

  // Vectorized uint4 (8 halfs/thr = 2,048 blocks/iter!) 8-warp 2-level scan emit pass!
  __shared__ int sh_hi_off[9], sh_eq_off[9];
  int n_hi = 0, n_eq = 0;
  const int eq_need = 512 - n_gt_hi;
  const int n_vec_tot = (n_blk + 7) >> 3;
  for (int v0 = 0; v0 < n_vec_tot; v0 += 256) {
    int vi = v0 + tid;
    int b_base = vi << 3;
    uint32_t m_hi = 0u, m_eq = 0u;
    int c_hi = 0, c_eq = 0;
    if (b_base + 7 < n_blk) {
      uint4 d = __ldg(&sc4[vi]);
      auto chk = [&](uint16_t r, int j) {
        int v = (r & 0x8000u) ? 0 : (int)(r >> 3);
        if (v >= hi && n_hi < n_gt_hi) { m_hi |= (1u << j); c_hi++; }
        else if (v >= lo && v < hi && n_eq < eq_need) { m_eq |= (1u << j); c_eq++; }
      };
      chk((uint16_t)(d.x & 0xffffu), 0); chk((uint16_t)(d.x >> 16), 1);
      chk((uint16_t)(d.y & 0xffffu), 2); chk((uint16_t)(d.y >> 16), 3);
      chk((uint16_t)(d.z & 0xffffu), 4); chk((uint16_t)(d.z >> 16), 5);
      chk((uint16_t)(d.w & 0xffffu), 6); chk((uint16_t)(d.w >> 16), 7);
    } else if (b_base < n_blk) {
      for (int j = 0; j < 8 && b_base + j < n_blk; ++j) {
        uint16_t r = __ldg(&sc[b_base + j]);
        int v = (r & 0x8000u) ? 0 : (int)(r >> 3);
        if (v >= hi && n_hi < n_gt_hi) { m_hi |= (1u << j); c_hi++; }
        else if (v >= lo && v < hi && n_eq < eq_need) { m_eq |= (1u << j); c_eq++; }
      }
    }
    int gp = wscan_excl_i(c_hi, lane);
    int ep = wscan_excl_i(c_eq, lane);
    if (lane == 31) {
      sh_hi_off[wid] = gp + c_hi;
      sh_eq_off[wid] = ep + c_eq;
    }
    __syncthreads();
    if (tid == 0) {
      int ah = 0, ae = 0;
      #pragma unroll
      for (int w = 0; w < 8; ++w) {
        int ch = sh_hi_off[w], ce = sh_eq_off[w];
        sh_hi_off[w] = ah; sh_eq_off[w] = ae;
        ah += ch; ae += ce;
      }
      sh_hi_off[8] = ah; sh_eq_off[8] = ae;
    }
    __syncthreads();
    if (m_hi) {
      int idx = n_hi + sh_hi_off[wid] + gp;
      while (m_hi) {
        int j = __ffs(m_hi) - 1;
        if (idx < n_gt_hi) out[idx] = b_base + j;
        idx++;
        m_hi &= m_hi - 1u;
      }
    }
    if (m_eq) {
      int idx = n_eq + sh_eq_off[wid] + ep;
      while (m_eq) {
        int j = __ffs(m_eq) - 1;
        if (idx < eq_need) out[n_gt_hi + idx] = b_base + j;
        idx++;
        m_eq &= m_eq - 1u;
      }
    }
    n_hi += sh_hi_off[8];
    n_eq += sh_eq_off[8];
    __syncthreads();
    if (n_hi >= n_gt_hi && n_eq >= eq_need) break;
  }
}

// ZERO-SMEM, ZERO-BANK-CONFLICT FP16x2 Algebraic LMCubic Decode for 4/3/2-bit Block-4 KV!
// Uses IEEE-754 FP16 magic-bias (0x6400 | q = 1024.0 + q exact!) -> pure 128-wide HFMA2 pipe, ZERO LUT SMEM!
template <int BITS, int STRIDE_H = 264>
__device__ __forceinline__ void qsa_decode_blk4_warp(
    const uint8_t* __restrict__ blk_ptr,
    half*          __restrict__ sh_out, // [4][STRIDE_H]
    int lane, float compand_a) // 0..31 -> sub = lane>>3 (0..3), sg = lane&7 (0..7)
{
  const uint32_t* q = reinterpret_cast<const uint32_t*>(blk_ptr);
  const half* sc = reinterpret_cast<const half*>(blk_ptr + 4 * 8 * BITS * 4);
  const half2 s2 = __half2half2(__ldg(&sc[lane]));
  const int sub = lane >> 3, sg = lane & 7;
  half2* dst = reinterpret_cast<half2*>(sh_out + sub * STRIDE_H + sg * 32);

  const half2 c_1024 = __float2half2_rn(1024.0f);
  const half2 c_a    = __float2half2_rn(compand_a > 0.0f ? compand_a : 1.0f);
  const half2 c_oma  = __float2half2_rn(compand_a > 0.0f ? (1.0f - compand_a) : 0.0f);

  if constexpr (BITS == 4) {
    const half2 c_step = __float2half2_rn(0.125f);
    const half2 c_bias = __float2half2_rn(-0.9375f);
    auto dec4_pair = [&](uint32_t bv) -> half2 {
      uint32_t u = 0x64006400u | (bv & 0x0Fu) | ((bv & 0xF0u) << 12);
      half2 q2 = __hsub2(*reinterpret_cast<const half2*>(&u), c_1024);
      half2 t  = __hfma2(q2, c_step, c_bias);
      return __hmul2(__hmul2(t, __hfma2(__hmul2(t, t), c_oma, c_a)), s2);
    };
    uint4 d = __ldg(&reinterpret_cast<const uint4*>(q)[lane]);
    uint32_t ws[4] = {d.x, d.y, d.z, d.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint32_t w = ws[i];
      dst[i*4 + 0] = dec4_pair(w & 0xffu);
      dst[i*4 + 1] = dec4_pair((w >> 8) & 0xffu);
      dst[i*4 + 2] = dec4_pair((w >> 16) & 0xffu);
      dst[i*4 + 3] = dec4_pair(w >> 24);
    }
  } else if constexpr (BITS == 3) {
    const half2 c_step = __float2half2_rn(0.25f);
    const half2 c_bias = __float2half2_rn(-0.875f);
    auto dec3_pair = [&](uint32_t p6) -> half2 {
      uint32_t u = 0x64006400u | (p6 & 7u) | ((p6 & 0x38u) << 13);
      half2 q2 = __hsub2(*reinterpret_cast<const half2*>(&u), c_1024);
      half2 t  = __hfma2(q2, c_step, c_bias);
      return __hmul2(__hmul2(t, __hfma2(__hmul2(t, t), c_oma, c_a)), s2);
    };
    uint32_t w0 = __ldg(&q[lane * 3 + 0]);
    uint32_t w1 = __ldg(&q[lane * 3 + 1]);
    uint32_t w2 = __ldg(&q[lane * 3 + 2]);
    dst[ 0] = dec3_pair((w0      ) & 63u);
    dst[ 1] = dec3_pair((w0 >>  6) & 63u);
    dst[ 2] = dec3_pair((w0 >> 12) & 63u);
    dst[ 3] = dec3_pair((w0 >> 18) & 63u);
    dst[ 4] = dec3_pair((w0 >> 24) & 63u);
    dst[ 5] = dec3_pair(((w0 >> 30) | ((w1 & 15u) << 2)) & 63u);
    dst[ 6] = dec3_pair((w1 >>  4) & 63u);
    dst[ 7] = dec3_pair((w1 >> 10) & 63u);
    dst[ 8] = dec3_pair((w1 >> 16) & 63u);
    dst[ 9] = dec3_pair((w1 >> 22) & 63u);
    dst[10] = dec3_pair(((w1 >> 28) | ((w2 &  3u) << 4)) & 63u);
    dst[11] = dec3_pair((w2 >>  2) & 63u);
    dst[12] = dec3_pair((w2 >>  8) & 63u);
    dst[13] = dec3_pair((w2 >> 14) & 63u);
    dst[14] = dec3_pair((w2 >> 20) & 63u);
    dst[15] = dec3_pair((w2 >> 26) & 63u);
  } else if constexpr (BITS == 2) {
    const half2 c_step = __float2half2_rn(0.5f);
    const half2 c_bias = __float2half2_rn(-0.75f);
    auto dec2_pair = [&](uint32_t n4) -> half2 {
      uint32_t u = 0x64006400u | (n4 & 3u) | ((n4 & 0xCu) << 14);
      half2 q2 = __hsub2(*reinterpret_cast<const half2*>(&u), c_1024);
      half2 t  = __hfma2(q2, c_step, c_bias);
      return __hmul2(__hmul2(t, __hfma2(__hmul2(t, t), c_oma, c_a)), s2);
    };
    uint2 d = __ldg(&reinterpret_cast<const uint2*>(q)[lane]);
    uint32_t ws[2] = {d.x, d.y};
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      uint32_t w = ws[i];
      #pragma unroll
      for (int j = 0; j < 8; ++j)
        dst[i*8 + j] = dec2_pair((w >> (j * 4)) & 0xfu);
    }
  }
}

// BLACKWELL TENSOR-CORE (mma.m16n8k16) ZERO-STACK, ZERO-LUT, 128-THREAD PARALLEL SOFTMAX QSA FlashDecoding!
// Grid: (QSA_KVH=2, M, num_splits), Block: (128, 1, 1) -> 4 warps!
//   - 0 bytes stack frame, 0 bytes register spill, 0 SMEM LUT bank conflicts!
//   - 128-thread parallel softmax (16-lane half-warp per Q head: 1 exp2f/thr!) + 4-warp parallel FP16x2 V-decode!
template <int K_BITS, int V_BITS>
__device__ __forceinline__ void qsa_attn_h32_split_impl(
    const half*    __restrict__ q_h32,       // [M, 16, 256]
    const uint8_t* __restrict__ k_blocks,
    const uint8_t* __restrict__ v_blocks,
    const half*    __restrict__ k_sink,
    const half*    __restrict__ v_sink,
    const half*    __restrict__ k_recent,
    const half*    __restrict__ v_recent,
    const int32_t* __restrict__ sel_blocks_m,// [M, 512]
    float*         __restrict__ part_o,      // [M, 16, num_splits, 256]
    float*         __restrict__ part_ml,     // [M, 16, num_splits, 2]
    const int32_t* __restrict__ d_state,     // pos0 = d_state[0]
    int M, int num_splits, int n_sinks, int n_recent, float compand_a, int use_sparse)
{
  const int kvh = blockIdx.x, m = blockIdx.y, split = blockIdx.z;
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int gid = lane >> 2, t4 = lane & 3;
  if (m >= M) return;

  const int pos = d_state[0] + m;
  const int n_full_blks = pos >> 2;
  const bool is_sp = (use_sparse != 0 && n_full_blks > 512);
  const int n_body_blks = is_sp ? 512 : n_full_blks;
  const int tot_blks = n_body_blks + 1;

  const int b_per = (tot_blks + num_splits - 1) / num_splits;
  const int b0 = split * b_per;
  const int b1 = min(tot_blks, b0 + b_per);

  if (b0 >= b1) {
    if (tid < 8) {
      int qh = kvh * 8 + tid;
      size_t ml_off = (((size_t)m * QSA_QH + qh) * num_splits + split) * 2;
      part_ml[ml_off] = -1e30f; part_ml[ml_off + 1] = 0.0f;
    }
    return;
  }

  __shared__ half  sh_q[8][264];
  __shared__ half  sh_kv[16][264]; // Union SMEM: K[16][264] then V[16][264]!
  __shared__ float sh_s[4][8][16];
  __shared__ half  sh_p[8][16];
  __shared__ float sh_alpha[8];
  __shared__ float sh_m[8];
  __shared__ float sh_l[8];

  #pragma unroll
  for (int it = 0; it < 2; ++it) {
    int idx = it * 128 + tid;
    int qr = idx >> 5;
    int qc = (idx & 31) << 3;
    *reinterpret_cast<uint4*>(&sh_q[qr][qc]) = __ldg(
      reinterpret_cast<const uint4*>(q_h32 + ((size_t)m * QSA_QH + kvh * 8 + qr) * 256 + qc));
  }
  if (tid < 8) { sh_m[tid] = -1e30f; sh_l[tid] = 0.0f; }
  __syncthreads();

  float ov[8][2] = {{0,0},{0,0},{0,0},{0,0},{0,0},{0,0},{0,0},{0,0}};
  const float QSC = INV_H256 * LOG2E;
  const int32_t* sb = sel_blocks_m + (size_t)m * 512;
  // Exact per-token FP16 recent window [pos - n_recent + 1 .. pos] inside 256-slot ring -> 100% bit-exact M=1 == M=8 == M=128!
  const int recent_min = (n_recent > 0) ? max(0, pos - n_recent + 1) : 2147483647;
  const int sm_qh = tid >> 4; // 0..7 (for 128-thr parallel softmax!)
  const int sm_t  = tid & 15; // 0..15

  for (int bi = b0; bi < b1; bi += 4) {
    const int nb_step = min(4, b1 - bi);
    const bool has_tl = (bi + nb_step - 1 == n_body_blks);
    const int valid_tot = has_tl ? ((nb_step - 1) * 4 + (pos & 3) + 1) : (nb_step * 4);

    // Pure scalar per-warp metadata -> ZERO stack frame, ZERO local memory!
    int my_bid = -1, my_t0 = 0, my_vc = 0;
    bool my_ov = false;
    if (wid < nb_step) {
      bool is_tl = (bi + wid == n_body_blks);
      my_bid = is_tl ? n_full_blks : (is_sp ? __ldg(&sb[bi + wid]) : (bi + wid));
      my_t0  = my_bid * 4;
      my_vc  = is_tl ? ((pos & 3) + 1) : 4;
      my_ov  = (my_t0 < n_sinks || my_t0 + 3 >= recent_min);
    }

    // --- Step 1: All 4 warps decode 4 K-blocks (16 tokens) IN PARALLEL via ZERO-LUT FP16x2 ---
    if (wid < nb_step) {
      size_t kv_b = (size_t)my_bid * QSA_KVH + kvh;
      qsa_decode_blk4_warp<K_BITS, 264>(k_blocks + kv_b * blk4_bytes<K_BITS>(), &sh_kv[wid * 4][0], lane, compand_a);
      if (my_ov) {
        for (int dt = 0; dt < my_vc; ++dt) {
          int t = my_t0 + dt;
          const half* ks_src = nullptr;
          if (t < n_sinks && k_sink != nullptr) ks_src = k_sink + ((size_t)t * QSA_KVH + kvh) * 256;
          else if (t >= recent_min && k_recent != nullptr) ks_src = k_recent + ((size_t)(t & 255) * QSA_KVH + kvh) * 256;
          if (ks_src != nullptr)
            *reinterpret_cast<uint4*>(&sh_kv[wid * 4 + dt][lane * 8]) = __ldg(reinterpret_cast<const uint4*>(ks_src + lane * 8));
        }
      }
      if (my_vc < 4) {
        for (int dt = my_vc; dt < 4; ++dt)
          *reinterpret_cast<uint4*>(&sh_kv[wid * 4 + dt][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
      }
    } else {
      #pragma unroll
      for (int dt = 0; dt < 4; ++dt)
        *reinterpret_cast<uint4*>(&sh_kv[wid * 4 + dt][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    // --- Step 2: Q[8, 256] @ K[16, 256]^T in 8 mma.m16n8k16/warp ---
    float sA0 = 0.0f, sA1 = 0.0f, sA2 = 0.0f, sA3 = 0.0f;
    float sB0 = 0.0f, sB1 = 0.0f, sB2 = 0.0f, sB3 = 0.0f;
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      int kb = wid * 64 + kt * 16;
      uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_q[gid][kb + t4 * 2]);
      uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_q[gid][kb + 8 + t4 * 2]);
      uint32_t bA0 = *reinterpret_cast<const uint32_t*>(&sh_kv[gid][kb + t4 * 2]);
      uint32_t bA1 = *reinterpret_cast<const uint32_t*>(&sh_kv[gid][kb + 8 + t4 * 2]);
      mma_m16n8k16_f32_f16(sA0, sA1, sA2, sA3, a0, 0u, a2, 0u, bA0, bA1);
      if (valid_tot > 8) {
        uint32_t bB0 = *reinterpret_cast<const uint32_t*>(&sh_kv[8 + gid][kb + t4 * 2]);
        uint32_t bB1 = *reinterpret_cast<const uint32_t*>(&sh_kv[8 + gid][kb + 8 + t4 * 2]);
        mma_m16n8k16_f32_f16(sB0, sB1, sB2, sB3, a0, 0u, a2, 0u, bB0, bB1);
      }
    }
    sh_s[wid][gid][t4 * 2 + 0]     = sA0;
    sh_s[wid][gid][t4 * 2 + 1]     = sA1;
    sh_s[wid][gid][8 + t4 * 2 + 0] = sB0;
    sh_s[wid][gid][8 + t4 * 2 + 1] = sB1;
    __syncthreads();

    // --- Step 3a: 128-Thread Parallel Half-Warp Online Softmax (1 exp2f per thread!) ---
    {
      float d = (sm_t < valid_tot)
        ? ((sh_s[0][sm_qh][sm_t] + sh_s[1][sm_qh][sm_t] + sh_s[2][sm_qh][sm_t] + sh_s[3][sm_qh][sm_t]) * QSC)
        : -1e30f;
      float mb = d;
      #pragma unroll
      for (int o = 8; o > 0; o >>= 1) mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, o));
      float m_old = sh_m[sm_qh];
      float m_new = fmaxf(m_old, mb);
      float p = (sm_t < valid_tot) ? exp2f(d - m_new) : 0.0f;
      sh_p[sm_qh][sm_t] = __float2half_rn(p);
      float l_add = p;
      #pragma unroll
      for (int o = 8; o > 0; o >>= 1) l_add += __shfl_xor_sync(0xffffffffu, l_add, o);
      if (sm_t == 0) {
        float alpha = exp2f(m_old - m_new);
        sh_m[sm_qh] = m_new;
        sh_l[sm_qh] = fmaf(sh_l[sm_qh], alpha, l_add);
        sh_alpha[sm_qh] = alpha;
      }
    }
    // --- Step 3b: All 4 warps decode 4 V-blocks into sh_kv (no extra sync needed!) ---
    if (wid < nb_step) {
      size_t kv_b = (size_t)my_bid * QSA_KVH + kvh;
      qsa_decode_blk4_warp<V_BITS, 264>(v_blocks + kv_b * blk4_bytes<V_BITS>(), &sh_kv[wid * 4][0], lane, compand_a);
      if (my_ov) {
        for (int dt = 0; dt < my_vc; ++dt) {
          int t = my_t0 + dt;
          const half* vs_src = nullptr;
          if (t < n_sinks && v_sink != nullptr) vs_src = v_sink + ((size_t)t * QSA_KVH + kvh) * 256;
          else if (t >= recent_min && v_recent != nullptr) vs_src = v_recent + ((size_t)(t & 255) * QSA_KVH + kvh) * 256;
          if (vs_src != nullptr)
            *reinterpret_cast<uint4*>(&sh_kv[wid * 4 + dt][lane * 8]) = __ldg(reinterpret_cast<const uint4*>(vs_src + lane * 8));
        }
      }
      if (my_vc < 4) {
        for (int dt = my_vc; dt < 4; ++dt)
          *reinterpret_cast<uint4*>(&sh_kv[wid * 4 + dt][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
      }
    } else {
      #pragma unroll
      for (int dt = 0; dt < 4; ++dt)
        *reinterpret_cast<uint4*>(&sh_kv[wid * 4 + dt][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    // --- Step 4: Rescale + FULL k=16 P[8, 16] @ V[16, 256] in ONLY 8 mma.m16n8k16/warp! ---
    const float a_qh = sh_alpha[gid];
    const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&sh_p[gid][t4 * 2]);
    const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&sh_p[gid][8 + t4 * 2]);
    const int t_lo = t4 * 2, t_hi = t4 * 2 + 1;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      ov[nt][0] *= a_qh;
      ov[nt][1] *= a_qh;
      int col = wid * 64 + nt * 8 + gid;
      half2 vh0 = __halves2half2(sh_kv[t_lo][col],     sh_kv[t_hi][col]);
      half2 vh1 = __halves2half2(sh_kv[8 + t_lo][col], sh_kv[8 + t_hi][col]);
      uint32_t vb0 = *reinterpret_cast<const uint32_t*>(&vh0);
      uint32_t vb1 = *reinterpret_cast<const uint32_t*>(&vh1);
      float d2 = 0.0f, d3 = 0.0f;
      mma_m16n8k16_f32_f16(ov[nt][0], ov[nt][1], d2, d3, pa0, 0u, pa2, 0u, vb0, vb1);
    }
    __syncthreads();
  }

  const int qh = kvh * 8 + gid;
  float* op = part_o + (((size_t)m * QSA_QH + qh) * num_splits + split) * 256;
  #pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    int c0 = wid * 64 + nt * 8 + t4 * 2;
    op[c0 + 0] = ov[nt][0];
    op[c0 + 1] = ov[nt][1];
  }
  if (tid < 8) {
    int qh_l = kvh * 8 + tid;
    size_t ml_off = (((size_t)m * QSA_QH + qh_l) * num_splits + split) * 2;
    part_ml[ml_off + 0] = sh_m[tid] * LN2;
    part_ml[ml_off + 1] = sh_l[tid];
  }
}

extern "C" __global__ __launch_bounds__(128, 5)
void qw4_qsa_attn_q4_split_ind(
    const half* qh32, const uint8_t* kb, const uint8_t* vb,
    const half* ks, const half* vs, const half* kr, const half* vr,
    const int32_t* sb, float* po, float* pml, const int32_t* ds,
    int M, int ns_sp, int n_sinks, int n_recent, float ca, int use_sp) {
  qsa_attn_h32_split_impl<4, 4>(qh32, kb, vb, ks, vs, kr, vr, sb, po, pml, ds, M, ns_sp, n_sinks, n_recent, ca, use_sp);
}

extern "C" __global__ __launch_bounds__(128, 5)
void qw4_qsa_attn_k3v2_split_ind(
    const half* qh32, const uint8_t* kb, const uint8_t* vb,
    const half* ks, const half* vs, const half* kr, const half* vr,
    const int32_t* sb, float* po, float* pml, const int32_t* ds,
    int M, int ns_sp, int n_sinks, int n_recent, float ca, int use_sp) {
  qsa_attn_h32_split_impl<3, 2>(qh32, kb, vb, ks, vs, kr, vr, sb, po, pml, ds, M, ns_sp, n_sinks, n_recent, ca, use_sp);
}

// Reduce Split-K QSA outputs + Inverse H32 (on both 128-dim halves!) + Output Gate sigmoid(gate) -> FP16 [M, 4096]
// Grid: (QSA_QH=16, M, 1), Block: (32, 1, 1)
extern "C" __global__ void qw4_qsa_attn_reduce_gate(
    const float* __restrict__ part_o,
    const float* __restrict__ part_ml,
    const half*  __restrict__ gate_f16, // [M, 16, 256]
    half*        __restrict__ out_f16,  // [M, 16, 256]
    int M, int num_splits)
{
  int qh = blockIdx.x, m = blockIdx.y, lane = threadIdx.x;
  if (m >= M) return;
  const size_t base_ml = ((size_t)m * QSA_QH + qh) * num_splits * 2;
  const size_t base_o  = ((size_t)m * QSA_QH + qh) * num_splits * 256;

  float m_all = -1e30f;
  for (int s = 0; s < num_splits; ++s) m_all = fmaxf(m_all, part_ml[base_ml + s * 2]);
  float l_all = 0.0f;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
  for (int s = 0; s < num_splits; ++s) {
    float ms = part_ml[base_ml + s * 2], ls = part_ml[base_ml + s * 2 + 1];
    if (ls > 0.0f) {
      float w = expf(ms - m_all);
      l_all = fmaf(ls, w, l_all);
      const float* po = part_o + base_o + s * 256;
      a0 = fmaf(po[lane*4 + 0], w, a0); a1 = fmaf(po[lane*4 + 1], w, a1);
      a2 = fmaf(po[lane*4 + 2], w, a2); a3 = fmaf(po[lane*4 + 3], w, a3);
      b0 = fmaf(po[128 + lane*4 + 0], w, b0); b1 = fmaf(po[128 + lane*4 + 1], w, b1);
      b2 = fmaf(po[128 + lane*4 + 2], w, b2); b3 = fmaf(po[128 + lane*4 + 3], w, b3);
    }
  }
  float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
  a0 *= inv_l; a1 *= inv_l; a2 *= inv_l; a3 *= inv_l;
  b0 *= inv_l; b1 *= inv_l; b2 *= inv_l; b3 *= inv_l;

  // Inverse H32 on both 128-dim halves (H32 is orthogonal & symmetric: H32^-1 = H32!)
  had32_128(a0, a1, a2, a3, lane);
  had32_128(b0, b1, b2, b3, lane);

  const half* gp = gate_f16 + ((size_t)m * QSA_QH + qh) * 256;
  half* op = out_f16 + ((size_t)m * QSA_QH + qh) * 256;
  auto sg = [](half h) { return 1.0f / (1.0f + expf(-__half2float(h))); };
  *reinterpret_cast<half2*>(op + lane*4 + 0)       = __floats2half2_rn(a0 * sg(gp[lane*4 + 0]), a1 * sg(gp[lane*4 + 1]));
  *reinterpret_cast<half2*>(op + lane*4 + 2)       = __floats2half2_rn(a2 * sg(gp[lane*4 + 2]), a3 * sg(gp[lane*4 + 3]));
  *reinterpret_cast<half2*>(op + 128 + lane*4 + 0) = __floats2half2_rn(b0 * sg(gp[128 + lane*4 + 0]), b1 * sg(gp[128 + lane*4 + 1]));
  *reinterpret_cast<half2*>(op + 128 + lane*4 + 2) = __floats2half2_rn(b2 * sg(gp[128 + lane*4 + 2]), b3 * sg(gp[128 + lane*4 + 3]));
}

// ============================================================================
// 5. MoE Router Top-8, SwiGLU, Shared + Routed Combine, Argmax & TopK-32
// ============================================================================

// Exact Top-8 + Renormalized Softmax over 256 experts! Grid: (M, 1, 1), Block: (32, 1, 1)
extern "C" __global__ void qw4_router_topk8_f32(
    const float* __restrict__ router_logits, // [M, 256]
    int32_t*     __restrict__ top_ids,       // [M, 8]
    float*       __restrict__ top_ws,        // [M, 8]
    int M)
{
  int m = blockIdx.x, lane = threadIdx.x;
  if (m >= M) return;
  const float* rl = router_logits + (size_t)m * 256;
  float l[8];
  #pragma unroll
  for (int b = 0; b < 8; ++b) l[b] = rl[b * 32 + lane];

  float max_v = 0.0f, sum_e = 0.0f;
  int32_t* o_ids = top_ids + (size_t)m * 8;
  float*   o_ws  = top_ws  + (size_t)m * 8;

  for (int k = 0; k < 8; ++k) {
    float mv = l[0]; int mi = lane;
    #pragma unroll
    for (int b = 1; b < 8; ++b) {
      if (l[b] > mv) { mv = l[b]; mi = b * 32 + lane; }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, mv, o);
      int   oi = __shfl_xor_sync(0xffffffffu, mi, o);
      if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
    }
    if (k == 0) max_v = mv;
    if (lane == 0) {
      float e = expf(mv - max_v);
      o_ids[k] = mi; o_ws[k] = e; sum_e += e;
    }
    if ((mi & 31) == lane) l[mi >> 5] = -1e30f;
  }
  if (lane == 0) {
    float inv_s = 1.0f / (sum_e + 1e-20f);
    for (int k = 0; k < 8; ++k) o_ws[k] *= inv_s;
  }
}

// SwiGLU: out[i] = silu(gate[i]) * up[i] (FP16 -> FP16). Grid: (ceil(N/256), 1, 1), Block: (256, 1, 1)
extern "C" __global__ void qw4_swiglu_f16(
    const half* __restrict__ g, const half* __restrict__ u, half* __restrict__ out, int N)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  float gv = __half2float(g[i]), uv = __half2float(u[i]);
  out[i] = __float2half_rn((gv / (1.0f + expf(-gv))) * uv);
}

// Combine 8 routed experts + gated shared expert -> y_mlp[M, 2048] FP32 (and optionally add to streams!)
// Grid: (H_DIM / 128 = 16, M, 1), Block: (128, 1, 1)
extern "C" __global__ void qw4_moe_combine_shared_f32(
    const float* __restrict__ y_exp,    // [M * 8, 2048]
    const float* __restrict__ top_ws,   // [M, 8]
    const float* __restrict__ y_sh,     // [M, 2048]
    const float* __restrict__ sh_gate,  // [M] (already sigmoid-activated!)
    float*       __restrict__ y_out,    // [M, 2048] (or NULL if streams != NULL)
    float*       __restrict__ streams,  // [M, 8192] (or NULL)
    const float* __restrict__ post4,    // [M, 4]    (or NULL)
    int M)
{
  int d = blockIdx.x * blockDim.x + threadIdx.x;
  int m = blockIdx.y;
  if (d >= H_DIM || m >= M) return;
  float tot = y_sh[(size_t)m * H_DIM + d] * sh_gate[m];
  const float* ws = top_ws + (size_t)m * 8;
  const float* ye = y_exp + (size_t)m * 8 * H_DIM + d;
  #pragma unroll
  for (int k = 0; k < 8; ++k) tot = fmaf(ws[k], ye[(size_t)k * H_DIM], tot);
  if (y_out != nullptr) y_out[(size_t)m * H_DIM + d] = tot;
  if (streams != nullptr) {
    float* sp = streams + (size_t)m * HC_DIM + d;
    const float* p4 = post4 + (size_t)m * HC_M;
    sp[0 * H_DIM] = fmaf(p4[0], tot, sp[0 * H_DIM]);
    sp[1 * H_DIM] = fmaf(p4[1], tot, sp[1 * H_DIM]);
    sp[2 * H_DIM] = fmaf(p4[2], tot, sp[2 * H_DIM]);
    sp[3 * H_DIM] = fmaf(p4[3], tot, sp[3 * H_DIM]);
  }
}

// Exact Argmax over vocab (248,320) FP32 logits (NO softcap!). Grid: (M, 1, 1), Block: (512, 1, 1)
extern "C" __global__ void qw4_argmax_f32(
    const float* __restrict__ logits, int32_t* __restrict__ out_ids, int M, int vocab)
{
  int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  if (row >= M) return;
  const float* lr = logits + (size_t)row * vocab;
  float bv = -1e30f; int bi = 0;
  for (int i = tid; i < vocab; i += 512) {
    float v = lr[i];
    if (v > bv) { bv = v; bi = i; }
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, bv, o);
    int   oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  __shared__ float sv[16]; __shared__ int si[16];
  if (lane == 0) { sv[wid] = bv; si[wid] = bi; }
  __syncthreads();
  if (wid == 0) {
    bv = (lane < 16) ? sv[lane] : -1e30f;
    bi = (lane < 16) ? si[lane] : 0;
    #pragma unroll
    for (int o = 8; o > 0; o >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      int   oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) out_ids[row] = bi;
  }
}

// Exact Top-32 logits + IDs for stochastic sampling! Grid: (M, 1, 1), Block: (512, 1, 1)
extern "C" __global__ void qw4_topk32_f32(
    const float* __restrict__ logits, float* __restrict__ out_vals, int32_t* __restrict__ out_ids,
    int M, int vocab)
{
  int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  if (row >= M) return;
  const float* lr = logits + (size_t)row * vocab;
  float tv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
  int   ti[4] = {0, 0, 0, 0};
  for (int i = tid; i < vocab; i += 512) {
    float v = lr[i];
    if (v > tv[3]) {
      tv[3] = v; ti[3] = i;
      if (tv[3] > tv[2]) { float t=tv[2]; tv[2]=tv[3]; tv[3]=t; int k=ti[2]; ti[2]=ti[3]; ti[3]=k; }
      if (tv[2] > tv[1]) { float t=tv[1]; tv[1]=tv[2]; tv[2]=t; int k=ti[1]; ti[1]=ti[2]; ti[2]=k; }
      if (tv[1] > tv[0]) { float t=tv[0]; tv[0]=tv[1]; tv[1]=t; int k=ti[0]; ti[0]=ti[1]; ti[1]=k; }
    }
  }
  __shared__ float sv[2048]; __shared__ int si[2048];
  #pragma unroll
  for (int j = 0; j < 4; ++j) { sv[tid*4 + j] = tv[j]; si[tid*4 + j] = ti[j]; }
  __syncthreads();
  __shared__ float wv[16]; __shared__ int wi[16];
  for (int k = 0; k < 32; ++k) {
    float bv = -1e30f; int bi = -1;
    for (int i = tid; i < 2048; i += 512) if (sv[i] > bv) { bv = sv[i]; bi = i; }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, bv, o); int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv) { bv = ov; bi = oi; }
    }
    if (lane == 0) { wv[wid] = bv; wi[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
      bv = (lane < 16) ? wv[lane] : -1e30f; bi = (lane < 16) ? wi[lane] : -1;
      #pragma unroll
      for (int o = 8; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, o); int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv) { bv = ov; bi = oi; }
      }
      if (lane == 0) {
        out_vals[(size_t)row * 32 + k] = bv;
        out_ids[(size_t)row * 32 + k]  = (bi >= 0) ? si[bi] : 0;
        if (bi >= 0) sv[bi] = -1e30f;
      }
    }
    __syncthreads();
  }
}

// ============================================================================
// 6. DFlash-2 (RadixArk/Qwen4-35B-A3B-Dflash2: 5 layers, H=2048, I=6144, QH=16, KVH=2, D=128, CAUSAL SWA-2048!)
// ============================================================================

// Capture x_mixed[M, 2048] FP16 into d_df2_taps[M, 5 * 2048] at tap_idx! Grid: (16, M, 1), Block: (128, 1, 1)
extern "C" __global__ void qw4_df2_capture_tap_f16(
    const half* __restrict__ src_x, half* __restrict__ dst_taps, int M, int tap_idx)
{
  int d = blockIdx.x * blockDim.x + threadIdx.x, m = blockIdx.y;
  if (d >= H_DIM || m >= M) return;
  dst_taps[(size_t)m * (5 * H_DIM) + (size_t)tap_idx * H_DIM + d] = src_x[(size_t)m * H_DIM + d];
}

// Init df2_res[M, 2048] FP32 from emb_f16[M, 2048]. Grid: (16, M, 1), Block: (128, 1, 1)
extern "C" __global__ void qw4_df2_f16_to_f32(const half* __restrict__ src, float* __restrict__ dst, int M) {
  int d = blockIdx.x * blockDim.x + threadIdx.x, m = blockIdx.y;
  if (d >= H_DIM || m >= M) return;
  dst[(size_t)m * H_DIM + d] = __half2float(src[(size_t)m * H_DIM + d]);
}

// DFlash-2 PLAIN RMSNorm (NO +1.0!) reading FP32 or FP16 -> outputs FP16 + INT8 + x_sc!
// Grid: (1, M, 1), Block: (256, 1, 1)
extern "C" __global__ void qw4_df2_rmsnorm_i8(
    const void* __restrict__ x_in,
    const half* __restrict__ w_f16,
    half*       __restrict__ out_f16,
    int8_t*     __restrict__ out_i8,
    float*      __restrict__ out_xsc,
    int M, int x_is_f32)
{
  int m = blockIdx.y, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  if (m >= M) return;
  float reg[8], ss = 0.0f;
  for (int it = 0; it < 8; ++it) {
    int c = it * 256 + tid;
    float v = x_is_f32 ? reinterpret_cast<const float*>(x_in)[(size_t)m * H_DIM + c]
                       : __half2float(reinterpret_cast<const half*>(x_in)[(size_t)m * H_DIM + c]);
    reg[it] = v;
    ss = fmaf(v, v, ss);
  }
  ss = wsum32(ss);
  __shared__ float sm_ss[8], sm_am[8];
  if (lane == 0) sm_ss[wid] = ss;
  __syncthreads();
  float tot_ss = sm_ss[0] + sm_ss[1] + sm_ss[2] + sm_ss[3] + sm_ss[4] + sm_ss[5] + sm_ss[6] + sm_ss[7];
  float rstd = rsqrtf(tot_ss * (1.0f / 2048.0f) + 1e-6f);

  float am = 0.0f;
  half* op = out_f16 + (size_t)m * H_DIM;
  for (int it = 0; it < 8; ++it) {
    int c = it * 256 + tid;
    float y = reg[it] * rstd * __half2float(w_f16[c]);
    reg[it] = y;
    op[c] = __float2half_rn(y);
    am = fmaxf(am, fabsf(y));
  }
  am = wmax32(am);
  if (lane == 0) sm_am[wid] = am;
  __syncthreads();
  float ram = fmaxf(fmaxf(fmaxf(sm_am[0], sm_am[1]), fmaxf(sm_am[2], sm_am[3])),
                    fmaxf(fmaxf(sm_am[4], sm_am[5]), fmaxf(sm_am[6], sm_am[7])));
  float sc = (ram > 1e-12f) ? (ram * (1.0f / 127.0f)) : 0.0f;
  float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  if (tid == 0) out_xsc[m] = sc;
  if (out_i8 != nullptr) {
    int8_t* qp = out_i8 + (size_t)m * H_DIM;
    for (int it = 0; it < 8; ++it)
      qp[it * 256 + tid] = (int8_t)max(-127, min(127, __float2int_rn(reg[it] * inv)));
  }
}

// DFlash-2 Dynamic Grouped Causal Conv Prep (side=0, group_size=16) -> FP16 + INT8 + x_sc!
// Grid: (1, M, 1), Block: (256, 1, 1)
extern "C" __global__ void qw4_df2_dynconv_prep_i8(
    const half*  __restrict__ x_f16,  // [M, 2048]
    const float* __restrict__ coef,   // [M, 512] = [M, 2(side), 2(tap), 128(groups)]
    const half*  __restrict__ base_k, // [2, 2, 2048]
    half*        __restrict__ out_f16,
    int8_t*      __restrict__ out_i8,
    float*       __restrict__ out_xsc,
    int M)
{
  int m = blockIdx.y, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  if (m >= M) return;
  float reg[8], am = 0.0f;
  const float* cp = coef + (size_t)m * 512;
  for (int it = 0; it < 8; ++it) {
    int c = it * 256 + tid;
    int g = c >> 4;
    float w0 = __half2float(base_k[0 * H_DIM + c]) + cp[0 * 128 + g];
    float y = w0 * __half2float(x_f16[(size_t)m * H_DIM + c]);
    if (m > 0) {
      float w1 = __half2float(base_k[1 * H_DIM + c]) + cp[1 * 128 + g];
      y = fmaf(w1, __half2float(x_f16[(size_t)(m - 1) * H_DIM + c]), y);
    }
    reg[it] = y;
    out_f16[(size_t)m * H_DIM + c] = __float2half_rn(y);
    am = fmaxf(am, fabsf(y));
  }
  am = wmax32(am);
  __shared__ float sm[8];
  if (lane == 0) sm[wid] = am;
  __syncthreads();
  float ram = fmaxf(fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3])),
                    fmaxf(fmaxf(sm[4], sm[5]), fmaxf(sm[6], sm[7])));
  float sc = (ram > 1e-12f) ? (ram * (1.0f / 127.0f)) : 0.0f;
  float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  if (tid == 0) out_xsc[m] = sc;
  int8_t* qp = out_i8 + (size_t)m * H_DIM;
  for (int it = 0; it < 8; ++it)
    qp[it * 256 + tid] = (int8_t)max(-127, min(127, __float2int_rn(reg[it] * inv)));
}

// DFlash-2 Dynamic Grouped Causal Conv Finish (side=1, FP32 input!) + Residual Add to FP32 df2_res!
// Grid: (16, M, 1), Block: (128, 1, 1)
extern "C" __global__ void qw4_df2_dynconv_fin_add_f32(
    const float* __restrict__ x_f32,  // [M, 2048]
    const float* __restrict__ coef,   // [M, 512]
    const half*  __restrict__ base_k, // [2, 2, 2048]
    float*       __restrict__ resid,  // [M, 2048] FP32 (CRITICAL: L0 MLP finish > 65504!)
    int M)
{
  int c = blockIdx.x * blockDim.x + threadIdx.x, m = blockIdx.y;
  if (c >= H_DIM || m >= M) return;
  int g = c >> 4;
  const float* cp = coef + (size_t)m * 512 + 256; // side=1 starts at +256
  float w0 = __half2float(base_k[2 * H_DIM + c]) + cp[0 * 128 + g];
  float y = w0 * x_f32[(size_t)m * H_DIM + c];
  if (m > 0) {
    float w1 = __half2float(base_k[3 * H_DIM + c]) + cp[1 * 128 + g];
    y = fmaf(w1, x_f32[(size_t)(m - 1) * H_DIM + c], y);
  }
  resid[(size_t)m * H_DIM + c] += y;
}

// DFlash-2 PLAIN QK RMSNorm + Full 128-dim NeoX RoPE (theta=10M) + FP16 KV Store!
// mode==0 (ctx append into SWA-2048 ring, pos = d_state[1] + m): Grid: (2, M, 1), Block: (32, 1, 1)
// mode==1 (draft block M=8, pos = d_state[0] + m):               Grid: (18, M, 1), Block: (32, 1, 1)
extern "C" __global__ void qw4_df2_qk_norm_rope_kv_ind(
    const float*   __restrict__ q_in,
    const float*   __restrict__ k_in,
    const float*   __restrict__ v_in,
    const half*    __restrict__ q_norm_w,
    const half*    __restrict__ k_norm_w,
    float*         __restrict__ q_out,
    half*          __restrict__ k_dst,
    half*          __restrict__ v_dst,
    const int32_t* __restrict__ d_state,
    int M, int mode)
{
  int lane = threadIdx.x, grp = blockIdx.x, m = blockIdx.y;
  int eff_M = (mode == 0 && M <= 0) ? d_state[2] : M;
  if (m >= eff_M) return;
  int seq_pos = ((mode == 0) ? d_state[1] : d_state[0]) + m;
  bool is_q = (mode == 1 && grp < 16);
  int h = is_q ? grp : ((mode == 1) ? (grp - 16) : grp);
  const float* src = is_q ? (q_in + ((size_t)m * 16 + h) * 128) : (k_in + ((size_t)m * 2 + h) * 128);
  const half* nw = is_q ? q_norm_w : k_norm_w;

  float v0 = src[lane], v1 = src[32 + lane], v2 = src[64 + lane], v3 = src[96 + lane];
  float rstd = rsqrtf(wsum32(v0*v0 + v1*v1 + v2*v2 + v3*v3) * (1.0f / 128.0f) + 1e-6f);
  v0 *= rstd * __half2float(nw[lane]);
  v1 *= rstd * __half2float(nw[32 + lane]);
  v2 *= rstd * __half2float(nw[64 + lane]);
  v3 *= rstd * __half2float(nw[96 + lane]);

  float ang_a = (float)seq_pos * powf(10000000.0f, -((float)(2 * lane) / 128.0f));
  float ang_b = (float)seq_pos * powf(10000000.0f, -((float)(2 * (32 + lane)) / 128.0f));
  float ca, sa, cb, sb; __sincosf(ang_a, &sa, &ca); __sincosf(ang_b, &sb, &cb);
  float r0 = v0 * ca - v2 * sa, r2 = v2 * ca + v0 * sa;
  float r1 = v1 * cb - v3 * sb, r3 = v3 * cb + v1 * sb;

  if (is_q) {
    float* qd = q_out + ((size_t)m * 16 + h) * 128;
    qd[lane] = r0; qd[32 + lane] = r1; qd[64 + lane] = r2; qd[96 + lane] = r3;
  } else {
    size_t slot = (mode == 0) ? (size_t)(seq_pos & 2047) : (size_t)m;
    size_t off = (slot * 2 + h) * 128;
    half* kd = k_dst + off; half* vd = v_dst + off;
    const float* vp = v_in + ((size_t)m * 2 + h) * 128;
    kd[lane] = __float2half_rn(r0); kd[32 + lane] = __float2half_rn(r1);
    kd[64 + lane] = __float2half_rn(r2); kd[96 + lane] = __float2half_rn(r3);
    vd[lane] = __float2half_rn(vp[lane]); vd[32 + lane] = __float2half_rn(vp[32 + lane]);
    vd[64 + lane] = __float2half_rn(vp[64 + lane]); vd[96 + lane] = __float2half_rn(vp[96 + lane]);
  }
}

// DFlash-2 BLACKWELL TENSOR-CORE (mma.m16n8k16) CAUSAL SWA-2048 Attention (GQA=8: 16 Q / 2 KV, D=128)!
// Grid: (2, M, num_splits), Block: (128, 1, 1) -> 4 warps, 16 KV tokens/step, ONLY 8 MMAs/warp per 16 tokens!
extern "C" __global__ __launch_bounds__(128, 6)
void qw4_df2_swa_attn_causal_split_ind(
    const float*   __restrict__ q_in,    // [M, 16, 128]
    const half*    __restrict__ k_ring,  // [2048, 2, 128]
    const half*    __restrict__ v_ring,  // [2048, 2, 128]
    const half*    __restrict__ k_blk,   // [M, 2, 128]
    const half*    __restrict__ v_blk,   // [M, 2, 128]
    float*         __restrict__ part_o,  // [M, 16, num_splits, 128]
    float*         __restrict__ part_ml, // [M, 16, num_splits, 2]
    const int32_t* __restrict__ d_state, // ctx_len = d_state[0]
    int M, int num_splits)
{
  const int kvh = blockIdx.x, m = blockIdx.y, split = blockIdx.z;
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int gid = lane >> 2, t4 = lane & 3;
  if (m >= M) return;

  const int P = d_state[0];
  const int c_start = max(0, P + m - 2047);
  const int n_ctx = max(0, P - c_start);
  const int n_steps = n_ctx + m + 1; // STRICTLY CAUSAL!

  const int si0 = (n_steps * split) / num_splits;
  const int si1 = (n_steps * (split + 1)) / num_splits;
  if (si0 >= si1) {
    if (tid < 8) {
      int qh = kvh * 8 + tid;
      size_t ml_off = (((size_t)m * 16 + qh) * num_splits + split) * 2;
      part_ml[ml_off] = -1e30f; part_ml[ml_off + 1] = 0.0f;
    }
    return;
  }

  __shared__ half  sh_q[8][136];
  __shared__ half  sh_k[16][136];
  __shared__ half  sh_v[16][136];
  __shared__ float sh_s[4][8][16];
  __shared__ half  sh_p[8][16];
  __shared__ float sh_alpha[8];
  __shared__ float sh_m[8];
  __shared__ float sh_l[8];

  // Load 8 Q heads [8, 128] FP32 -> FP16 into sh_q[8][136] (1024 floats -> 8 floats/thr!)
  #pragma unroll
  for (int it = 0; it < 2; ++it) {
    int idx = it * 128 + tid; // 0..255 float4s
    int qr = idx >> 5;        // 0..7
    int qc = (idx & 31) << 2; // 0..124 step 4
    float4 qv = __ldg(reinterpret_cast<const float4*>(q_in + ((size_t)m * 16 + kvh * 8 + qr) * 128 + qc));
    *reinterpret_cast<half2*>(&sh_q[qr][qc + 0]) = __floats2half2_rn(qv.x, qv.y);
    *reinterpret_cast<half2*>(&sh_q[qr][qc + 2]) = __floats2half2_rn(qv.z, qv.w);
  }
  if (tid < 8) { sh_m[tid] = -1e30f; sh_l[tid] = 0.0f; }
  __syncthreads();

  float ov[4][2] = {{0,0},{0,0},{0,0},{0,0}};
  const float QSC = R_SCALE * LOG2E;

  for (int sb = si0; sb < si1; sb += 16) {
    const int valid_tot = min(16, si1 - sb);
    // Load 16 K + 16 V tokens via uint4 (256 uint4s -> 2 uint4s/thr each!)
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
      int idx = it * 128 + tid; // 0..255
      int tr = idx >> 4;        // 0..15
      int tc = (idx & 15) << 3; // 0..120 step 8
      if (tr < valid_tot) {
        int si = sb + tr;
        size_t off = (si < n_ctx)
          ? (((size_t)((c_start + si) & 2047) * 2 + kvh) * 128 + tc)
          : (((size_t)(si - n_ctx) * 2 + kvh) * 128 + tc);
        const half* kp = (si < n_ctx) ? (k_ring + off) : (k_blk + off);
        const half* vp = (si < n_ctx) ? (v_ring + off) : (v_blk + off);
        *reinterpret_cast<uint4*>(&sh_k[tr][tc]) = __ldg(reinterpret_cast<const uint4*>(kp));
        *reinterpret_cast<uint4*>(&sh_v[tr][tc]) = __ldg(reinterpret_cast<const uint4*>(vp));
      } else {
        *reinterpret_cast<uint4*>(&sh_k[tr][tc]) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&sh_v[tr][tc]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    // Pass 1: Q[8, 128] @ K[16, 128]^T in 4 mma.m16n8k16/warp (32 dims/warp x 2 n=8 tiles!)
    float sA0 = 0.0f, sA1 = 0.0f, sA2 = 0.0f, sA3 = 0.0f;
    float sB0 = 0.0f, sB1 = 0.0f, sB2 = 0.0f, sB3 = 0.0f;
    #pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      int kb = wid * 32 + kt * 16;
      uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_q[gid][kb + t4 * 2]);
      uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_q[gid][kb + 8 + t4 * 2]);
      uint32_t bA0 = *reinterpret_cast<const uint32_t*>(&sh_k[gid][kb + t4 * 2]);
      uint32_t bA1 = *reinterpret_cast<const uint32_t*>(&sh_k[gid][kb + 8 + t4 * 2]);
      mma_m16n8k16_f32_f16(sA0, sA1, sA2, sA3, a0, 0u, a2, 0u, bA0, bA1);
      if (valid_tot > 8) {
        uint32_t bB0 = *reinterpret_cast<const uint32_t*>(&sh_k[8 + gid][kb + t4 * 2]);
        uint32_t bB1 = *reinterpret_cast<const uint32_t*>(&sh_k[8 + gid][kb + 8 + t4 * 2]);
        mma_m16n8k16_f32_f16(sB0, sB1, sB2, sB3, a0, 0u, a2, 0u, bB0, bB1);
      }
    }
    sh_s[wid][gid][t4 * 2 + 0]     = sA0;
    sh_s[wid][gid][t4 * 2 + 1]     = sA1;
    sh_s[wid][gid][8 + t4 * 2 + 0] = sB0;
    sh_s[wid][gid][8 + t4 * 2 + 1] = sB1;
    __syncthreads();

    // Pass 2: Online Softmax across 16 tokens (8 lanes of Warp 0!)
    if (tid < 8) {
      const int qh_l = tid;
      float dots[16];
      float m_blk = -1e30f;
      #pragma unroll
      for (int t = 0; t < 16; ++t) {
        float d = (t < valid_tot) ? ((sh_s[0][qh_l][t] + sh_s[1][qh_l][t] + sh_s[2][qh_l][t] + sh_s[3][qh_l][t]) * QSC) : -1e30f;
        dots[t] = d;
        m_blk = fmaxf(m_blk, d);
      }
      float m_old = sh_m[qh_l];
      float m_new = fmaxf(m_old, m_blk);
      float alpha = exp2f(m_old - m_new);
      float l_add = 0.0f;
      #pragma unroll
      for (int t = 0; t < 16; ++t) {
        float p = (t < valid_tot) ? exp2f(dots[t] - m_new) : 0.0f;
        sh_p[qh_l][t] = __float2half_rn(p);
        l_add += p;
      }
      sh_m[qh_l] = m_new;
      sh_l[qh_l] = fmaf(sh_l[qh_l], alpha, l_add);
      sh_alpha[qh_l] = alpha;
    }
    __syncthreads();

    // Pass 3: Rescale + FULL k=16 P[8, 16] @ V[16, 128] in ONLY 4 mma.m16n8k16/warp!
    const float a_qh = sh_alpha[gid];
    const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&sh_p[gid][t4 * 2]);
    const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&sh_p[gid][8 + t4 * 2]);
    const int t_lo = t4 * 2, t_hi = t4 * 2 + 1;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      ov[nt][0] *= a_qh;
      ov[nt][1] *= a_qh;
      int col = wid * 32 + nt * 8 + gid;
      half2 vh0 = __halves2half2(sh_v[t_lo][col],     sh_v[t_hi][col]);
      half2 vh1 = __halves2half2(sh_v[8 + t_lo][col], sh_v[8 + t_hi][col]);
      uint32_t vb0 = *reinterpret_cast<const uint32_t*>(&vh0);
      uint32_t vb1 = *reinterpret_cast<const uint32_t*>(&vh1);
      float d2 = 0.0f, d3 = 0.0f;
      mma_m16n8k16_f32_f16(ov[nt][0], ov[nt][1], d2, d3, pa0, 0u, pa2, 0u, vb0, vb1);
    }
    __syncthreads();
  }

  const int qh = kvh * 8 + gid;
  float* op = part_o + (((size_t)m * 16 + qh) * num_splits + split) * 128;
  #pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    int c0 = wid * 32 + nt * 8 + t4 * 2;
    op[c0 + 0] = ov[nt][0];
    op[c0 + 1] = ov[nt][1];
  }
  if (tid < 8) {
    int qh_l = kvh * 8 + tid;
    size_t ml_off = (((size_t)m * 16 + qh_l) * num_splits + split) * 2;
    part_ml[ml_off + 0] = sh_m[tid] * LN2;
    part_ml[ml_off + 1] = sh_l[tid];
  }
}

// Reduce DFlash-2 SWA Split-K -> FP16 + INT8 + x_sc (ready for W8A8 o_proj!)
// Grid: (1, M, 1), Block: (256, 1, 1)
extern "C" __global__ void qw4_df2_swa_reduce_i8(
    const float* __restrict__ part_o,
    const float* __restrict__ part_ml,
    half*        __restrict__ out_f16,
    int8_t*      __restrict__ out_i8,
    float*       __restrict__ out_xsc,
    int M, int num_splits)
{
  int m = blockIdx.y, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  if (m >= M) return;
  float reg[8], am = 0.0f;
  for (int it = 0; it < 8; ++it) {
    int c = it * 256 + tid;
    int qh = c >> 7, d = c & 127;
    const size_t bml = ((size_t)m * 16 + qh) * num_splits * 2;
    const size_t bo  = ((size_t)m * 16 + qh) * num_splits * 128 + d;
    float m_all = -1e30f;
    for (int s = 0; s < num_splits; ++s) m_all = fmaxf(m_all, part_ml[bml + s * 2]);
    float l_all = 0.0f, acc = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
      float ms = part_ml[bml + s * 2], ls = part_ml[bml + s * 2 + 1];
      if (ls > 0.0f) {
        float w = expf(ms - m_all);
        l_all = fmaf(ls, w, l_all);
        acc = fmaf(part_o[bo + s * 128], w, acc);
      }
    }
    float y = (l_all > 0.0f) ? (acc / l_all) : 0.0f;
    reg[it] = y;
    out_f16[(size_t)m * H_DIM + c] = __float2half_rn(y);
    am = fmaxf(am, fabsf(y));
  }
  am = wmax32(am);
  __shared__ float sm[8];
  if (lane == 0) sm[wid] = am;
  __syncthreads();
  float ram = fmaxf(fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3])),
                    fmaxf(fmaxf(sm[4], sm[5]), fmaxf(sm[6], sm[7])));
  float sc = (ram > 1e-12f) ? (ram * (1.0f / 127.0f)) : 0.0f;
  float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  if (tid == 0) out_xsc[m] = sc;
  int8_t* qp = out_i8 + (size_t)m * H_DIM;
  for (int it = 0; it < 8; ++it)
    qp[it * 256 + tid] = (int8_t)max(-127, min(127, __float2int_rn(reg[it] * inv)));
}

// DFlash-2 SwiGLU (FP32 gate, up -> INT8 + x_sc for W8A8 down_proj!). Grid: (1, M, 1), Block: (256, 1, 1)
extern "C" __global__ void qw4_df2_swiglu_i8(
    const float* __restrict__ g, const float* __restrict__ u,
    int8_t* __restrict__ out_i8, float* __restrict__ out_xsc, int M, int I_dim)
{
  int m = blockIdx.y, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  if (m >= M) return;
  const float* gp = g + (size_t)m * I_dim;
  const float* up = u + (size_t)m * I_dim;
  float am = 0.0f;
  for (int i = tid; i < I_dim; i += 256) {
    float gv = gp[i], y = (gv / (1.0f + expf(-gv))) * up[i];
    am = fmaxf(am, fabsf(y));
  }
  am = wmax32(am);
  __shared__ float sm[8];
  if (lane == 0) sm[wid] = am;
  __syncthreads();
  float ram = fmaxf(fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3])),
                    fmaxf(fmaxf(sm[4], sm[5]), fmaxf(sm[6], sm[7])));
  float sc = (ram > 1e-12f) ? (ram * (1.0f / 127.0f)) : 0.0f;
  float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  if (tid == 0) out_xsc[m] = sc;
  int8_t* qp = out_i8 + (size_t)m * I_dim;
  for (int i = tid; i < I_dim; i += 256) {
    float gv = gp[i], y = (gv / (1.0f + expf(-gv))) * up[i];
    qp[i] = (int8_t)max(-127, min(127, __float2int_rn(y * inv)));
  }
}

// DFlash-2 Top-16 over 248,320 FP32 logits (NO softcap!) -> packed directly into BAR1!
// Grid: (rows=7, 1, 1), Block: (512, 1, 1)
extern "C" __global__ void qw4_df2_topk16_f32(
    const float* __restrict__ logits, float* __restrict__ out_vals, int32_t* __restrict__ out_ids,
    int vocab)
{
  int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const float* lr = logits + (size_t)row * vocab;
  float tv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
  int   ti[4] = {0, 0, 0, 0};
  for (int i = tid; i < vocab; i += 512) {
    float v = lr[i];
    if (v > tv[3]) {
      tv[3] = v; ti[3] = i;
      if (tv[3] > tv[2]) { float t=tv[2]; tv[2]=tv[3]; tv[3]=t; int k=ti[2]; ti[2]=ti[3]; ti[3]=k; }
      if (tv[2] > tv[1]) { float t=tv[1]; tv[1]=tv[2]; tv[2]=t; int k=ti[1]; ti[1]=ti[2]; ti[2]=k; }
      if (tv[1] > tv[0]) { float t=tv[0]; tv[0]=tv[1]; tv[1]=t; int k=ti[0]; ti[0]=ti[1]; ti[1]=k; }
    }
  }
  __shared__ float sv[2048]; __shared__ int si[2048];
  #pragma unroll
  for (int j = 0; j < 4; ++j) { sv[tid*4 + j] = tv[j]; si[tid*4 + j] = ti[j]; }
  __syncthreads();
  __shared__ float wv[16]; __shared__ int wi[16];
  for (int k = 0; k < 16; ++k) {
    float bv = -1e30f; int bi = -1;
    for (int i = tid; i < 2048; i += 512) if (sv[i] > bv) { bv = sv[i]; bi = i; }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, bv, o); int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv) { bv = ov; bi = oi; }
    }
    if (lane == 0) { wv[wid] = bv; wi[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
      bv = (lane < 16) ? wv[lane] : -1e30f; bi = (lane < 16) ? wi[lane] : -1;
      #pragma unroll
      for (int o = 8; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, o); int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv) { bv = ov; bi = oi; }
      }
      if (lane == 0) {
        out_vals[(size_t)row * 16 + k] = bv;
        out_ids[(size_t)row * 16 + k]  = (bi >= 0) ? si[bi] : 0;
        if (bi >= 0) sv[bi] = -1e30f;
      }
    }
    __syncthreads();
  }
}

// Pack [top_v(7*16 f32), top_i(7*16 i32), gate(7*256 f16)] into ONE contiguous mapped BAR1 buffer (4,480 B!)
extern "C" __global__ void qw4_df2_pack_bar1(
    const float* __restrict__ top_v, const int32_t* __restrict__ top_i, const half* __restrict__ gate,
    uint32_t* __restrict__ dst_u32, int rows, int rank)
{
  int tid = threadIdx.x;
  int n_top = rows * 16;
  int n_gate_u32 = (rows * rank) >> 1;
  for (int i = tid; i < n_top; i += blockDim.x) {
    dst_u32[i] = __float_as_uint(top_v[i]);
    dst_u32[n_top + i] = (uint32_t)top_i[i];
  }
  const uint32_t* gu = reinterpret_cast<const uint32_t*>(gate);
  for (int i = tid; i < n_gate_u32; i += blockDim.x)
    dst_u32[2 * n_top + i] = gu[i];
}

// Fast GPU memset-zero for GDN S / conv_state reset. Grid: (ceil(n_u32/256), 1, 1), Block: (256, 1, 1)
extern "C" __global__ void qw4_zero_u32(uint32_t* __restrict__ ptr, uint64_t n_u32) {
  uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n_u32) ptr[i] = 0u;
}
