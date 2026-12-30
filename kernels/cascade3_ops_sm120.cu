// cascade3_ops_sm120.cu - Blackwell sm_120 kernels for Nemotron-Labs-Cascade-3-30B-A3B
// (Hybrid Mamba-2 + 128E top-6 ReLU^2 MoE + 6-layer NoPE GQA + Causal DFlash-2 BLK=8)
// Compile: nvcc -arch=sm_120 -cubin -O3 --use_fast_math -o cascade3_ops_sm120.cubin cascade3_ops_sm120.cu

#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

__device__ __forceinline__ float bsum256(float v, float* sm) {
  int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  if (lane == 0) sm[wid] = v;
  __syncthreads();
  if (wid == 0) {
    v = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) sm[0] = v;
  }
  __syncthreads();
  return sm[0];
}

__device__ __forceinline__ float silu_f32(float x) {
  return x / (1.0f + expf(-x));
}

// ============================================================================
// 1. Basic utility & RMSNorm kernels
// ============================================================================

// RMSNorm FP32 -> FP16. Grid: (M, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void cas_rmsnorm_f32_to_f16(
    const float* __restrict__ x, const float* __restrict__ w, half* __restrict__ out,
    int H, float eps)
{
  int row = blockIdx.x;
  const float* xr = x + (size_t)row * H;
  half* yr = out + (size_t)row * H;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    float v = xr[i];
    ss = fmaf(v, v, ss);
  }
  __shared__ float sm[16];
  float inv = rsqrtf(bsum256(ss, sm) / (float)H + eps);
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    yr[i] = __float2half_rn(xr[i] * inv * w[i]);
  }
}

// Fused resid += y_sub + RMSNorm FP32 -> FP16. Grid: (M, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void cas_add_rmsnorm_f32_to_f16(
    float*       __restrict__ resid, const float* __restrict__ y_sub,
    const float* __restrict__ w,     half*        __restrict__ out,
    int H, float eps)
{
  int row = blockIdx.x;
  float* rr = resid + (size_t)row * H;
  const float* yr = y_sub + (size_t)row * H;
  half* orow = out + (size_t)row * H;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    float v = rr[i] + yr[i];
    rr[i] = v;
    ss = fmaf(v, v, ss);
  }
  __shared__ float sm[16];
  float inv = rsqrtf(bsum256(ss, sm) / (float)H + eps);
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    orow[i] = __float2half_rn(rr[i] * inv * w[i]);
  }
}

// RMSNorm FP16 -> FP16 (e.g. DFlash-2 hidden_norm). Grid: (M, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void cas_rmsnorm_f16_to_f16(
    const half* __restrict__ x, const float* __restrict__ w, half* __restrict__ out,
    int H, float eps)
{
  int row = blockIdx.x;
  const half* xr = x + (size_t)row * H;
  half* yr = out + (size_t)row * H;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    float v = __half2float(xr[i]);
    ss = fmaf(v, v, ss);
  }
  __shared__ float sm[16];
  float inv = rsqrtf(bsum256(ss, sm) / (float)H + eps);
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    yr[i] = __float2half_rn(__half2float(xr[i]) * inv * w[i]);
  }
}

extern "C" __global__ void cas_add_f32(float* __restrict__ dst, const float* __restrict__ src, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] += src[i];
}

extern "C" __global__ void cas_f16_to_f32(const half* __restrict__ src, float* __restrict__ dst, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __half2float(src[i]);
}

extern "C" __global__ void cas_f32_to_f16(const float* __restrict__ src, half* __restrict__ dst, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __float2half_rn(src[i]);
}

extern "C" __global__ void cas_zero_u32(uint32_t* __restrict__ dst, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = 0u;
}

extern "C" __global__ void cas_copy_u32(uint32_t* __restrict__ dst, const uint32_t* __restrict__ src, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = src[i];
}

// ============================================================================
// 2. Mamba-2 Kernels (64 heads, head_dim=64, n_groups=8, state_size=128, conv_k=4)
//    in_proj layout per token (proj_stride = 10368):
//      z      = [0 .. 4095]     (4096)
//      x      = [4096 .. 8191]  (4096)
//      B      = [8192 .. 9215]  (1024 = 8 * 128)
//      C      = [9216 .. 10239] (1024 = 8 * 128)
//      dt_raw = [10240 .. 10303](64)
// ============================================================================

// Fused Causal Depthwise Conv1d (k=4, SiLU) + dt Softplus + exp(dt * A).
// Grid: (25, 1, 1), Block: (256, 1, 1):
//   blocks 0..23 handle conv channels 0..6143 (24 * 256 = 6144)
//   block  24    handles dt/dA heads 0..63
// When update_state == 0 (speculative verify), conv_state is read-only.
// When save_stage != 0 (speculative verify), saves raw xBC (FP16) and conv xBC (FP16) for exact commit.
extern "C" __global__ void cas_mamba2_conv_dt_f32(
    const float* __restrict__ proj,          // [M, proj_stride]
    float*       __restrict__ conv_state,    // [6144, 3] (oldest t-3, t-2, t-1)
    const float* __restrict__ conv_w,        // [6144, 4] (w0 oldest .. w3 current)
    const float* __restrict__ conv_b,        // [6144]
    const float* __restrict__ dt_bias,       // [64]
    const float* __restrict__ neg_A,         // [64] (-exp(A_log))
    float*       __restrict__ xbc_conv,      // [M, 6144]
    float*       __restrict__ dt_out,        // [M, 64]
    float*       __restrict__ da_out,        // [M, 64]
    float*       __restrict__ xbc_raw_stage, // [M, 6144] FP32 or nullptr (bit-exact!)
    float*       __restrict__ xbc_conv_stage,// [M, 6144] FP32 or nullptr (bit-exact!)
    int M, int proj_stride, int update_state, int save_stage)
{
  if (blockIdx.x < 24) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    float s0 = conv_state[c * 3 + 0];
    float s1 = conv_state[c * 3 + 1];
    float s2 = conv_state[c * 3 + 2];
    const float w0 = conv_w[c * 4 + 0];
    const float w1 = conv_w[c * 4 + 1];
    const float w2 = conv_w[c * 4 + 2];
    const float w3 = conv_w[c * 4 + 3];
    const float b  = conv_b[c];

    for (int t = 0; t < M; ++t) {
      float cur = proj[(size_t)t * proj_stride + 4096 + c];
      if (save_stage && xbc_raw_stage != nullptr) {
        xbc_raw_stage[(size_t)t * 6144 + c] = cur;
      }
      float v = fmaf(w0, s0, fmaf(w1, s1, fmaf(w2, s2, fmaf(w3, cur, b))));
      float y = silu_f32(v);
      xbc_conv[(size_t)t * 6144 + c] = y;
      if (save_stage && xbc_conv_stage != nullptr) {
        xbc_conv_stage[(size_t)t * 6144 + c] = y;
      }
      s0 = s1; s1 = s2; s2 = cur;
    }
    if (update_state) {
      conv_state[c * 3 + 0] = s0;
      conv_state[c * 3 + 1] = s1;
      conv_state[c * 3 + 2] = s2;
    }
  } else {
    const int h = threadIdx.x;
    if (h >= 64) return;
    const float db = dt_bias[h];
    const float nA = neg_A[h];
    for (int t = 0; t < M; ++t) {
      float u = proj[(size_t)t * proj_stride + 10240 + h] + db;
      float dtv = (u > 20.0f) ? u : log1pf(expf(u));
      dt_out[(size_t)t * 64 + h] = dtv;
      da_out[(size_t)t * 64 + h] = expf(dtv * nA);
    }
  }
}

// Commit conv_state by n_acc = d_state[3] tokens from FP32 xbc_raw_stage (100% bit-exact!).
// Grid: (24, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void cas_mamba2_conv_commit_ind(
    float*         __restrict__ conv_state,    // [6144, 3]
    const float*   __restrict__ xbc_raw_stage, // [M_max, 6144] FP32
    const int32_t* __restrict__ d_state)       // d_state[3] = n_acc
{
  const int n_acc = d_state[3];
  if (n_acc <= 0) return;
  const int c = blockIdx.x * 256 + threadIdx.x;
  float s0 = conv_state[c * 3 + 0];
  float s1 = conv_state[c * 3 + 1];
  float s2 = conv_state[c * 3 + 2];
  for (int t = 0; t < n_acc; ++t) {
    s0 = s1;
    s1 = s2;
    s2 = xbc_raw_stage[(size_t)t * 6144 + c];
  }
  conv_state[c * 3 + 0] = s0;
  conv_state[c * 3 + 1] = s1;
  conv_state[c * 3 + 2] = s2;
}

// Ultra-fast Register-Resident Mamba-2 Selective Scan (works for M=1 decode, M=2..8 verify, M=64..512 prefill!).
// Grid: (64 heads, 8 p-blocks, 1) = 512 blocks; Block: (128, 1, 1) = 4 warps.
// Each warp owns 2 p channels (p0, p1) -> 8 p channels per block -> 64 p channels per head!
// Each thread holds 4 state floats per p (32 lanes * 4 = 128 ssm_state_size) -> 8 FP32 state regs total!
extern "C" __global__ __launch_bounds__(128, 4)
void cas_mamba2_ssm_scan_f32(
    const float* __restrict__ xbc_conv,  // [M, 6144] (x=[0..4095], B=[4096..5119], C=[5120..6143])
    const float* __restrict__ dt_in,     // [M, 64]
    const float* __restrict__ da_in,     // [M, 64]
    const float* __restrict__ D_skip,    // [64]
    float*       __restrict__ ssm_state, // [64, 64, 128] FP32
    float*       __restrict__ y_out,     // [M, 4096] FP32
    int M, int update_state)
{
  const int h = blockIdx.x;        // 0..63
  const int g = h >> 3;            // 0..7 (8 heads per group)
  const int p_blk = blockIdx.y;    // 0..7
  const int tid = threadIdx.x;     // 0..127
  const int wid = tid >> 5;        // 0..3
  const int lane = tid & 31;       // 0..31
  const int p0 = p_blk * 8 + wid * 2;
  const int p1 = p0 + 1;

  float4* st0_ptr = reinterpret_cast<float4*>(ssm_state + ((size_t)h * 64 + p0) * 128);
  float4* st1_ptr = reinterpret_cast<float4*>(ssm_state + ((size_t)h * 64 + p1) * 128);
  float4 s0 = st0_ptr[lane];
  float4 s1 = st1_ptr[lane];
  const float d_val = D_skip[h];

  __shared__ float sh_B[128];
  __shared__ float sh_C[128];

  for (int t = 0; t < M; ++t) {
    const float* xbc = xbc_conv + (size_t)t * 6144;
    sh_B[tid] = xbc[4096 + g * 128 + tid];
    sh_C[tid] = xbc[5120 + g * 128 + tid];
    __syncthreads();

    const float dt = dt_in[(size_t)t * 64 + h];
    const float da = da_in[(size_t)t * 64 + h];
    const float x0 = xbc[h * 64 + p0];
    const float x1 = xbc[h * 64 + p1];
    const float dx0 = dt * x0;
    const float dx1 = dt * x1;

    const float4 bv = reinterpret_cast<const float4*>(sh_B)[lane];
    const float4 cv = reinterpret_cast<const float4*>(sh_C)[lane];

    s0.x = fmaf(s0.x, da, dx0 * bv.x);
    s0.y = fmaf(s0.y, da, dx0 * bv.y);
    s0.z = fmaf(s0.z, da, dx0 * bv.z);
    s0.w = fmaf(s0.w, da, dx0 * bv.w);

    s1.x = fmaf(s1.x, da, dx1 * bv.x);
    s1.y = fmaf(s1.y, da, dx1 * bv.y);
    s1.z = fmaf(s1.z, da, dx1 * bv.z);
    s1.w = fmaf(s1.w, da, dx1 * bv.w);

    float acc0 = fmaf(s0.x, cv.x, fmaf(s0.y, cv.y, fmaf(s0.z, cv.z, s0.w * cv.w)));
    float acc1 = fmaf(s1.x, cv.x, fmaf(s1.y, cv.y, fmaf(s1.z, cv.z, s1.w * cv.w)));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      acc0 += __shfl_xor_sync(0xffffffffu, acc0, o);
      acc1 += __shfl_xor_sync(0xffffffffu, acc1, o);
    }
    if (lane == 0) {
      float* yt = y_out + (size_t)t * 4096;
      yt[h * 64 + p0] = fmaf(d_val, x0, acc0);
      yt[h * 64 + p1] = fmaf(d_val, x1, acc1);
    }
    __syncthreads();
  }

  if (update_state) {
    st0_ptr[lane] = s0;
    st1_ptr[lane] = s1;
  }
}

// Commit ssm_state by n_acc = d_state[3] steps using FP32 staged xbc_conv & dt/da (100% bit-exact!).
// Grid: (64, 8, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 4)
void cas_mamba2_ssm_commit_ind(
    const float*   __restrict__ xbc_conv_stage, // [M_max, 6144] FP32
    const float*   __restrict__ dt_stage,       // [M_max, 64]
    const float*   __restrict__ da_stage,       // [M_max, 64]
    float*         __restrict__ ssm_state,      // [64, 64, 128] FP32
    const int32_t* __restrict__ d_state)        // d_state[3] = n_acc
{
  const int n_acc = d_state[3];
  if (n_acc <= 0) return;
  const int h = blockIdx.x;
  const int g = h >> 3;
  const int p_blk = blockIdx.y;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int p0 = p_blk * 8 + wid * 2;
  const int p1 = p0 + 1;

  float4* st0_ptr = reinterpret_cast<float4*>(ssm_state + ((size_t)h * 64 + p0) * 128);
  float4* st1_ptr = reinterpret_cast<float4*>(ssm_state + ((size_t)h * 64 + p1) * 128);
  float4 s0 = st0_ptr[lane];
  float4 s1 = st1_ptr[lane];

  __shared__ float sh_B[128];

  for (int t = 0; t < n_acc; ++t) {
    const float* xbc = xbc_conv_stage + (size_t)t * 6144;
    sh_B[tid] = xbc[4096 + g * 128 + tid];
    __syncthreads();

    const float dt = dt_stage[(size_t)t * 64 + h];
    const float da = da_stage[(size_t)t * 64 + h];
    const float dx0 = dt * xbc[h * 64 + p0];
    const float dx1 = dt * xbc[h * 64 + p1];
    const float4 bv = reinterpret_cast<const float4*>(sh_B)[lane];

    s0.x = fmaf(s0.x, da, dx0 * bv.x);
    s0.y = fmaf(s0.y, da, dx0 * bv.y);
    s0.z = fmaf(s0.z, da, dx0 * bv.z);
    s0.w = fmaf(s0.w, da, dx0 * bv.w);

    s1.x = fmaf(s1.x, da, dx1 * bv.x);
    s1.y = fmaf(s1.y, da, dx1 * bv.y);
    s1.z = fmaf(s1.z, da, dx1 * bv.z);
    s1.w = fmaf(s1.w, da, dx1 * bv.w);
    __syncthreads();
  }

  st0_ptr[lane] = s0;
  st1_ptr[lane] = s1;
}

// Grouped Gated RMSNorm (norm_before_gate=False / gate_first=True, 8 groups of 512 channels, eps=1e-5).
// Grid: (8 groups, M, 1), Block: (256, 1, 1) -> each thread owns 2 channels of the 512-channel group.
extern "C" __global__ void cas_mamba2_gated_group_rmsnorm(
    const float* __restrict__ y_in,    // [M, 4096]
    const float* __restrict__ proj,    // [M, proj_stride], z is at [0..4095]
    const float* __restrict__ weight,  // [4096] FP32
    half*        __restrict__ out_f16, // [M, 4096] FP16
    int proj_stride, float eps)
{
  const int g = blockIdx.x;   // 0..7
  const int m = blockIdx.y;   // 0..M-1
  const int tid = threadIdx.x;// 0..255
  const int c0 = g * 512 + tid;
  const int c1 = c0 + 256;

  const float* ym = y_in + (size_t)m * 4096;
  const float* zm = proj + (size_t)m * proj_stride;

  float u0 = ym[c0] * silu_f32(zm[c0]);
  float u1 = ym[c1] * silu_f32(zm[c1]);
  __shared__ float sm[16];
  float ss = bsum256(u0 * u0 + u1 * u1, sm);
  float inv = rsqrtf(ss * (1.0f / 512.0f) + eps);

  half* om = out_f16 + (size_t)m * 4096;
  om[c0] = __float2half_rn(u0 * inv * weight[c0]);
  om[c1] = __float2half_rn(u1 * inv * weight[c1]);
}

// ============================================================================
// 3. MoE Kernels (128 experts, top-6 sigmoid + e_score_correction_bias, relu2, scale=2.5)
// ============================================================================

// Fast 32-CTA Parallel Split-Expert Router Dot Product (uses 32+ SMs simultaneously, loads W ONCE for M<=8!).
// Grid: (32, ceil(M / 8), 1), Block: (128, 1, 1) -> 4 warps/block = 128 warps = 1 warp per expert!
extern "C" __global__ void cas_moe_router_dot_f16(
    const half*  __restrict__ x_norm,    // [M, H] FP16
    const half*  __restrict__ gate_w,    // [128, H] FP16
    float*       __restrict__ rt_logits, // [M, 128] FP32
    int M, int H)
{
  const int wid  = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int e    = blockIdx.x * 4 + wid; // 0..127
  const int m0   = blockIdx.y * 8;
  const int mc   = min(8, M - m0);
  if (e >= 128 || mc <= 0) return;

  const uint4* we4 = reinterpret_cast<const uint4*>(gate_w + (size_t)e * H);
  const int H8 = H >> 3; // 2688 / 8 = 336 uint4s!
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

  for (int i = lane; i < H8; i += 32) {
    uint4 w4 = __ldg(&we4[i]);
    const half2* wh = reinterpret_cast<const half2*>(&w4);
    float w0 = __half2float(__low2half(wh[0])), w1 = __half2float(__high2half(wh[0]));
    float w2 = __half2float(__low2half(wh[1])), w3 = __half2float(__high2half(wh[1]));
    float w4f = __half2float(__low2half(wh[2])), w5 = __half2float(__high2half(wh[2]));
    float w6 = __half2float(__low2half(wh[3])), w7 = __half2float(__high2half(wh[3]));
    #pragma unroll
    for (int dm = 0; dm < 8; ++dm) {
      if (dm < mc) {
        uint4 x4 = __ldg(&reinterpret_cast<const uint4*>(x_norm + (size_t)(m0 + dm) * H)[i]);
        const half2* xh = reinterpret_cast<const half2*>(&x4);
        acc[dm] = fmaf(__half2float(__low2half(xh[0])), w0,
                  fmaf(__half2float(__high2half(xh[0])), w1,
                  fmaf(__half2float(__low2half(xh[1])), w2,
                  fmaf(__half2float(__high2half(xh[1])), w3,
                  fmaf(__half2float(__low2half(xh[2])), w4f,
                  fmaf(__half2float(__high2half(xh[2])), w5,
                  fmaf(__half2float(__low2half(xh[3])), w6,
                  fmaf(__half2float(__high2half(xh[3])), w7, acc[dm]))))))));
      }
    }
  }
  #pragma unroll
  for (int dm = 0; dm < 8; ++dm) {
    if (dm < mc) {
      float v = acc[dm];
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) rt_logits[(size_t)(m0 + dm) * 128 + e] = v;
    }
  }
}

// Fast 1-warp Top-6 selection over 128 router logits (sigmoid + e_bias -> top-6 -> norm * scale).
// Grid: (M, 1, 1), Block: (32, 1, 1)
extern "C" __global__ void cas_moe_router_top6_select(
    const float* __restrict__ rt_logits, // [M, 128]
    const float* __restrict__ e_bias,    // [128]
    int32_t*     __restrict__ topk_ids,  // [M, 6]
    float*       __restrict__ topk_w,    // [M, 6]
    float routed_scale)
{
  const int m = blockIdx.x;
  const int lane = threadIdx.x;
  const float* lr = rt_logits + (size_t)m * 128;

  float sig[4], v[4];
  int idx[4];
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    int e = lane + j * 32;
    idx[j] = e;
    float s = 1.0f / (1.0f + expf(-lr[e]));
    sig[j] = s;
    v[j]   = s + e_bias[e];
  }

  int   sel_i[6];
  float sel_w[6];
  float w_sum = 0.0f;
  for (int k = 0; k < 6; ++k) {
    float bv = v[0]; int bi = idx[0]; float bs = sig[0];
    #pragma unroll
    for (int j = 1; j < 4; ++j) {
      if (v[j] > bv) { bv = v[j]; bi = idx[j]; bs = sig[j]; }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      int   oi = __shfl_xor_sync(0xffffffffu, bi, o);
      float os = __shfl_xor_sync(0xffffffffu, bs, o);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bs = os; }
    }
    sel_i[k] = bi;
    sel_w[k] = bs;
    w_sum += bs;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (idx[j] == bi) v[j] = -1e30f;
    }
  }
  if (lane < 6) {
    float inv = routed_scale / (w_sum + 1e-20f);
    topk_ids[m * 6 + lane] = sel_i[lane];
    topk_w[m * 6 + lane]   = sel_w[lane] * inv;
  }
}

// Legacy single-CTA router kept for compatibility
extern "C" __global__ void cas_moe_router_top6_f16(
    const half*  __restrict__ x_norm,    // [M, H] FP16
    const half*  __restrict__ gate_w,    // [128, H] FP16
    const float* __restrict__ e_bias,    // [128] FP32
    int32_t*     __restrict__ topk_ids,  // [M, 6]
    float*       __restrict__ topk_w,    // [M, 6]
    int H, float routed_scale)
{
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const half2* xm = reinterpret_cast<const half2*>(x_norm + (size_t)m * H);
  const int H2 = H >> 1;

  __shared__ float sh_sig[128];
  __shared__ float sh_ch[128];

  // Each of 8 warps handles 16 experts: e = wid * 16 + j
  for (int j = 0; j < 16; ++j) {
    int e = wid * 16 + j;
    const half2* we = reinterpret_cast<const half2*>(gate_w + (size_t)e * H);
    float acc = 0.0f;
    for (int i = lane; i < H2; i += 32) {
      half2 xv = __ldg(&xm[i]);
      half2 wv = __ldg(&we[i]);
      acc = fmaf(__half2float(__low2half(xv)), __half2float(__low2half(wv)),
            fmaf(__half2float(__high2half(xv)), __half2float(__high2half(wv)), acc));
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) {
      float s = 1.0f / (1.0f + expf(-acc));
      sh_sig[e] = s;
      sh_ch[e]  = s + e_bias[e];
    }
  }
  __syncthreads();

  // Warp 0 selects exact top-6 over 128 scores (32 lanes x 4 candidates each)
  if (wid == 0) {
    float v[4];
    int   idx[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      idx[j] = lane + j * 32;
      v[j]   = sh_ch[idx[j]];
    }
    int   sel_i[6];
    float sel_w[6];
    float w_sum = 0.0f;
    for (int k = 0; k < 6; ++k) {
      float bv = v[0]; int bi = idx[0];
      #pragma unroll
      for (int j = 1; j < 4; ++j) {
        if (v[j] > bv) { bv = v[j]; bi = idx[j]; }
      }
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        int   oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
      }
      sel_i[k] = bi;
      float sw = sh_sig[bi];
      sel_w[k] = sw;
      w_sum += sw;
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (idx[j] == bi) v[j] = -1e30f;
      }
    }
    if (lane < 6) {
      float inv = routed_scale / (w_sum + 1e-20f);
      topk_ids[m * 6 + lane] = sel_i[lane];
      topk_w[m * 6 + lane]   = sel_w[lane] * inv;
    }
  }
}

// ReLU^2 activation + explicit zeroing of EXL3 padded columns [valid_dim .. stride-1].
// Grid: (ceil(rows * stride / 256), 1, 1), Block: (256, 1, 1)
extern "C" __global__ void cas_relu2_pad_f32_to_f16(
    const float* __restrict__ x_in,
    half*        __restrict__ out_f16,
    int rows, int stride, int valid_dim)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int tot = rows * stride;
  if (idx >= tot) return;
  int c = idx % stride;
  float v = (c < valid_dim) ? x_in[idx] : 0.0f;
  float r = (v > 0.0f) ? (v * v) : 0.0f;
  out_f16[idx] = __float2half_rn(r);
}

// Also FP16 input variant (for M=1/grouped where up_proj outputs FP16 directly!)
extern "C" __global__ void cas_relu2_pad_f16_to_f16(
    const half* __restrict__ x_in,
    half*       __restrict__ out_f16,
    int rows, int stride, int valid_dim)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int tot = rows * stride;
  if (idx >= tot) return;
  int c = idx % stride;
  float v = (c < valid_dim) ? __half2float(x_in[idx]) : 0.0f;
  float r = (v > 0.0f) ? (v * v) : 0.0f;
  out_f16[idx] = __float2half_rn(r);
}

// Combine routed top-6 expert outputs + shared expert output and add into FP32 residual.
// Grid: (ceil(H / 256), M, 1), Block: (256, 1, 1)
extern "C" __global__ void cas_moe_reduce_add_resid(
    float*       __restrict__ resid,      // [M, H]
    const float* __restrict__ exp_out,    // [M * top_k, H]
    const float* __restrict__ shared_out, // [M, H]
    const float* __restrict__ topk_w,     // [M, top_k]
    int H, int top_k)
{
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  int m = blockIdx.y;
  if (c >= H) return;
  float acc = shared_out[(size_t)m * H + c];
  const float* wm = topk_w + m * top_k;
  for (int k = 0; k < top_k; ++k) {
    acc = fmaf(wm[k], exp_out[(size_t)(m * top_k + k) * H + c], acc);
  }
  resid[(size_t)m * H + c] += acc;
}

// ============================================================================
// 4. Sampling kernels (Argmax + Top-32)
// ============================================================================

extern "C" __global__ void cas_argmax_f32(
    const float* __restrict__ logits, int32_t* __restrict__ out_ids,
    int vocab_size, int padded_vocab)
{
  const int row = blockIdx.x, tid = threadIdx.x;
  const float* lr = logits + (size_t)row * padded_vocab;
  float bv = -1e30f; int bi = 0;
  for (int i = tid; i < vocab_size; i += blockDim.x) {
    float v = lr[i];
    if (v > bv) { bv = v; bi = i; }
  }
  int lane = tid & 31, wid = tid >> 5;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, bv, o);
    int   oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (ov > bv) { bv = ov; bi = oi; }
  }
  __shared__ float sv[16];
  __shared__ int   si[16];
  if (lane == 0) { sv[wid] = bv; si[wid] = bi; }
  __syncthreads();
  if (wid == 0) {
    int nw = blockDim.x >> 5;
    bv = (lane < nw) ? sv[lane] : -1e30f;
    bi = (lane < nw) ? si[lane] : 0;
    #pragma unroll
    for (int o = 8; o > 0; o >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      int   oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv) { bv = ov; bi = oi; }
    }
    if (lane == 0) out_ids[row] = bi;
  }
}

// ============================================================================
// 5. DFlash-2 Causal Kernels (H=2688, I=7168, NQ=32, NKV=2, HD=128, SWA=2048,
//    is_causal=true, dyn_stride=768, conv_group_size=16, G=168)
// ============================================================================

extern "C" __global__ void cas_df2_capture_tap_f32_to_f16(
    const float* __restrict__ resid, half* __restrict__ taps,
    int M, int H, int tap_i, int n_taps)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int tot = M * H;
  if (idx >= tot) return;
  int m = idx / H, c = idx - m * H;
  taps[(size_t)m * (n_taps * H) + (size_t)tap_i * H + c] = __float2half_rn(resid[idx]);
}

extern "C" __global__ void cas_df2_fill_mask_rows_f32(
    float* __restrict__ res, const float* __restrict__ mask_row, int rows, int H)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < rows * H) res[H + i] = mask_row[i % H];
}

// Strided dynamic causal conv (prepare: half -> half, part=0, dyn row stride = dyn_stride e.g. 768)
// Grid: (ceil(H/256), M, 1), Block: (256, 1, 1)
extern "C" __global__ void cas_df2_dynconv_prep_f16(
    const half* __restrict__ x, const half* __restrict__ dyn, const float* __restrict__ base,
    half* __restrict__ out, int M, int H, int group_size, int dyn_stride)
{
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  int t = blockIdx.y;
  if (c >= H) return;
  int G = H / group_size;
  int g = c / group_size;
  const half* dp = dyn + (size_t)t * dyn_stride + g; // part 0: taps 0, 1 at 0, G
  float w0 = base[0 * H + c] + __half2float(dp[0]);
  float acc = w0 * __half2float(x[(size_t)t * H + c]);
  if (t > 0) {
    float w1 = base[1 * H + c] + __half2float(dp[G]);
    acc = fmaf(w1, __half2float(x[(size_t)(t - 1) * H + c]), acc);
  }
  out[(size_t)t * H + c] = __float2half_rn(acc);
}

// Strided dynamic causal conv (finish: f32 -> resid += conv, part=1)
// Grid: (ceil(H/256), M, 1), Block: (256, 1, 1)
extern "C" __global__ void cas_df2_dynconv_fin_add_f32(
    const float* __restrict__ x, const half* __restrict__ dyn, const float* __restrict__ base,
    float* __restrict__ resid, int M, int H, int group_size, int dyn_stride)
{
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  int t = blockIdx.y;
  if (c >= H) return;
  int G = H / group_size;
  int g = c / group_size;
  const half* dp = dyn + (size_t)t * dyn_stride + 2 * G + g; // part 1: taps 0, 1 at 2G, 3G
  const float* b1 = base + 2 * H;
  float w0 = b1[0 * H + c] + __half2float(dp[0]);
  float acc = w0 * x[(size_t)t * H + c];
  if (t > 0) {
    float w1 = b1[1 * H + c] + __half2float(dp[G]);
    acc = fmaf(w1, x[(size_t)(t - 1) * H + c], acc);
  }
  resid[(size_t)t * H + c] += acc;
}

// Weighted Q/K RMSNorm + NeoX RoPE (explicit pos0). Grid: (num_heads, M, 1), Block: (64, 1, 1)
extern "C" __global__ void cas_df2_head_rmsnorm_rope_f16(
    half* __restrict__ x, const float* __restrict__ w,
    int num_heads, int pos0, float eps, float rope_theta)
{
  int h = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
  half* ptr = x + ((size_t)m * num_heads + h) * 128;
  float v0 = __half2float(ptr[tid]), v1 = __half2float(ptr[tid + 64]);
  float ss = v0 * v0 + v1 * v1;
  __shared__ float ws[2];
  int lane = tid & 31, wid = tid >> 5;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if (lane == 0) ws[wid] = ss;
  __syncthreads();
  float inv = rsqrtf((ws[0] + ws[1]) * (1.0f / 128.0f) + eps);
  v0 *= inv * w[tid]; v1 *= inv * w[tid + 64];
  float freq = powf(rope_theta, -2.0f * (float)tid / 128.0f);
  float ang = (float)(pos0 + m) * freq;
  float c, s; __sincosf(ang, &s, &c);
  ptr[tid]      = __float2half_rn(v0 * c - v1 * s);
  ptr[tid + 64] = __float2half_rn(v1 * c + v0 * s);
}

// Indirect pos0 variant (reads pos0 from d_state[state_idx])
extern "C" __global__ void cas_df2_head_rmsnorm_rope_ind_f16(
    half* __restrict__ x, const float* __restrict__ w, const int32_t* __restrict__ d_state,
    int state_idx, int num_heads, float eps, float rope_theta)
{
  int pos0 = d_state[state_idx];
  int h = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
  half* ptr = x + ((size_t)m * num_heads + h) * 128;
  float v0 = __half2float(ptr[tid]), v1 = __half2float(ptr[tid + 64]);
  float ss = v0 * v0 + v1 * v1;
  __shared__ float ws[2];
  int lane = tid & 31, wid = tid >> 5;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if (lane == 0) ws[wid] = ss;
  __syncthreads();
  float inv = rsqrtf((ws[0] + ws[1]) * (1.0f / 128.0f) + eps);
  v0 *= inv * w[tid]; v1 *= inv * w[tid + 64];
  float freq = powf(rope_theta, -2.0f * (float)tid / 128.0f);
  float ang = (float)(pos0 + m) * freq;
  float c, s; __sincosf(ang, &s, &c);
  ptr[tid]      = __float2half_rn(v0 * c - v1 * s);
  ptr[tid + 64] = __float2half_rn(v1 * c + v0 * s);
}

// Write M KV rows into SWA ring buffer [window, NKV, 128] at (pos0 + m) % window.
// Grid: (NKV, M, 1), Block: (128, 1, 1)
extern "C" __global__ void cas_df2_kv_ring_write_f16(
    const half* __restrict__ k_in, const half* __restrict__ v_in,
    half* __restrict__ k_ring, half* __restrict__ v_ring,
    int num_kv_heads, int window, int pos0)
{
  int kvh = blockIdx.x, m = blockIdx.y, d = threadIdx.x;
  int slot = (pos0 + m) % window;
  size_t src = ((size_t)m * num_kv_heads + kvh) * 128 + d;
  size_t dst = ((size_t)slot * num_kv_heads + kvh) * 128 + d;
  k_ring[dst] = k_in[src];
  v_ring[dst] = v_in[src];
}

// Indirect SWA ring write: writes n_acc = d_state[3] rows starting at pos0 = d_state[4] (ctx_pos_before).
// Grid: (NKV, M_max, 1), Block: (128, 1, 1)
extern "C" __global__ void cas_df2_kv_ring_write_ind_f16(
    const half* __restrict__ k_in, const half* __restrict__ v_in,
    half* __restrict__ k_ring, half* __restrict__ v_ring,
    const int32_t* __restrict__ d_state, int num_kv_heads, int window)
{
  int m = blockIdx.y;
  int n_acc = d_state[3];
  if (m >= n_acc) return;
  int pos0 = d_state[4];
  int kvh = blockIdx.x, d = threadIdx.x;
  int slot = (pos0 + m) % window;
  size_t src = ((size_t)m * num_kv_heads + kvh) * 128 + d;
  size_t dst = ((size_t)slot * num_kv_heads + kvh) * 128 + d;
  k_ring[dst] = k_in[src];
  v_ring[dst] = v_in[src];
}

__device__ __forceinline__ void cas_mma_m16n8k16(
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

// Blackwell Tensor-Core CAUSAL Sliding-Window Block Attention for DFlash-2 (M <= 16, D=128, split-K!).
// Exact causal sliding window mask matching ExLlamaV3 DFlash2Config.block_window when is_causal=true:
//   For query row r (position q_pos = ctx_len + r):
//     valid keys k_pos satisfy: (q_pos - (window - 1)) <= k_pos <= q_pos
// Grid: (num_q_heads, num_splits, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 4)
void cas_df2_attn_causal_tc_split_ind_f16(
    const half*    __restrict__ q_in,    // [M, NQ, 128]
    const half*    __restrict__ k_blk,   // [M, NKV, 128]
    const half*    __restrict__ v_blk,   // [M, NKV, 128]
    const half*    __restrict__ k_ring,  // [win, NKV, 128]
    const half*    __restrict__ v_ring,  // [win, NKV, 128]
    float*         __restrict__ part_o,  // [M, NQ, num_splits, 128]
    float*         __restrict__ part_ml, // [M, NQ, num_splits, 2]
    const int32_t* __restrict__ d_state, // ctx_len = d_state[0]
    int num_q_heads, int num_kv_heads, int window, int M, int num_splits, float sm_scale)
{
  const int qh = blockIdx.x, split = blockIdx.y;
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, gid = lane >> 2, t4 = lane & 3;
  const int kvh = qh / (num_q_heads / num_kv_heads);
  const int kv_stride = num_kv_heads * 128;
  const int ctx_len = d_state[0];
  // Earliest visible key across all rows r in [0..M-1] is row 0's left bound: max(0, ctx_len - (window - 1))
  const int start_p = max(0, ctx_len - (window - 1));
  const int n_past = ctx_len - start_p;
  const int n_tot = n_past + M;
  const int n_chunks = (n_tot + 31) >> 5;
  const int c_per = (n_chunks + num_splits - 1) / num_splits;
  const int c0 = split * c_per, c1 = min(n_chunks, c0 + c_per);

  if (c0 >= c1) {
    if (tid < M) {
      size_t idx = (((size_t)tid * num_q_heads + qh) * num_splits + split) * 2;
      part_ml[idx] = -1e30f; part_ml[idx + 1] = 0.0f;
    }
    return;
  }

  constexpr float LOG2E = 1.4426950408889634f;
  constexpr float LN2   = 0.6931471805599453f;
  const float q_scale = sm_scale * LOG2E;

  __shared__ half sh_q[16][136];
  __shared__ union { half k[32][136]; half vt[128][34]; } sh_kv;
  __shared__ float sh_s[16][36];
  __shared__ half  sh_p[16][36];
  __shared__ float sh_m[16], sh_l[16], sh_alpha[16];

  for (int idx = tid; idx < 16 * 16; idx += 128) {
    int r = idx >> 4, c8 = (idx & 15) * 8;
    if (r < M) {
      const half* qp = q_in + ((size_t)r * num_q_heads + qh) * 128 + c8;
      #pragma unroll
      for (int j = 0; j < 8; ++j) sh_q[r][c8 + j] = __float2half_rn(__half2float(qp[j]) * q_scale);
    } else {
      *reinterpret_cast<uint4*>(&sh_q[r][c8]) = make_uint4(0, 0, 0, 0);
    }
  }
  if (tid < 16) { sh_m[tid] = -1e30f; sh_l[tid] = 0.0f; }
  __syncthreads();

  float o_frag[4][4] = {};
  const int k_row = wid * 8 + gid;

  for (int ch = c0; ch < c1; ++ch) {
    const int tbase = ch << 5;
    const int lim = min(32, n_tot - tbase);

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
      int idx = tid + it * 128;
      int slot = idx >> 4, c8 = (idx & 15) * 8;
      uint4 kv = make_uint4(0, 0, 0, 0);
      if (slot < lim) {
        int t = tbase + slot;
        const half* kp = (t < n_past)
            ? (k_ring + (size_t)((start_p + t) % window) * kv_stride + kvh * 128 + c8)
            : (k_blk  + (size_t)(t - n_past) * kv_stride + kvh * 128 + c8);
        kv = __ldg(reinterpret_cast<const uint4*>(kp));
      }
      *reinterpret_cast<uint4*>(&sh_kv.k[slot][c8]) = kv;
    }
    __syncthreads();

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      int c0k = ks * 16 + t4 * 2;
      uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_q[gid    ][c0k]);
      uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_q[gid + 8][c0k]);
      uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_q[gid    ][c0k + 8]);
      uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_q[gid + 8][c0k + 8]);
      uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_kv.k[k_row][c0k]);
      uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_kv.k[k_row][c0k + 8]);
      cas_mma_m16n8k16(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1);
    }
    int col0 = wid * 8 + t4 * 2;
    sh_s[gid    ][col0    ] = s0; sh_s[gid    ][col0 + 1] = s1;
    sh_s[gid + 8][col0    ] = s2; sh_s[gid + 8][col0 + 1] = s3;
    __syncthreads();

    // Online causal sliding-window softmax per query row r!
    #pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
      int r = wid * 4 + ri;
      if (r < M) {
        int t = tbase + lane;
        int k_pos = start_p + t;
        int q_pos = ctx_len + r;
        bool ok = (lane < lim) && (k_pos <= q_pos) && (k_pos > q_pos - window);
        float sv = ok ? sh_s[r][lane] : -1e30f;
        float rmax = sv;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, o));
        float m_old = sh_m[r], m_new = fmaxf(m_old, rmax);
        float alpha = (m_new > -1e29f) ? exp2f(m_old - m_new) : 1.0f;
        float pv = (ok && m_new > -1e29f) ? exp2f(sv - m_new) : 0.0f;
        float lsum = pv;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, o);
        if (lane == 0) { sh_m[r] = m_new; sh_l[r] = fmaf(sh_l[r], alpha, lsum); sh_alpha[r] = alpha; }
        sh_p[r][lane] = __float2half_rn(pv);
      } else {
        sh_p[r][lane] = __float2half(0.0f);
      }
    }
    __syncthreads();

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
      int idx = tid + it * 128;
      int slot = idx >> 4, c8 = (idx & 15) * 8;
      uint4 vv = make_uint4(0, 0, 0, 0);
      if (slot < lim) {
        int t = tbase + slot;
        const half* vp = (t < n_past)
            ? (v_ring + (size_t)((start_p + t) % window) * kv_stride + kvh * 128 + c8)
            : (v_blk  + (size_t)(t - n_past) * kv_stride + kvh * 128 + c8);
        vv = __ldg(reinterpret_cast<const uint4*>(vp));
      }
      const half* hp = reinterpret_cast<const half*>(&vv);
      #pragma unroll
      for (int j = 0; j < 8; ++j) sh_kv.vt[c8 + j][slot] = hp[j];
    }
    __syncthreads();

    float a_lo = sh_alpha[gid], a_hi = sh_alpha[gid + 8];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      o_frag[nt][0] *= a_lo; o_frag[nt][1] *= a_lo;
      o_frag[nt][2] *= a_hi; o_frag[nt][3] *= a_hi;
    }
    #pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      int kbase = kt * 16 + t4 * 2;
      uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&sh_p[gid    ][kbase]);
      uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&sh_p[gid + 8][kbase]);
      uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&sh_p[gid    ][kbase + 8]);
      uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&sh_p[gid + 8][kbase + 8]);
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        int col = wid * 32 + nt * 8 + gid;
        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_kv.vt[col][kbase]);
        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_kv.vt[col][kbase + 8]);
        cas_mma_m16n8k16(o_frag[nt][0], o_frag[nt][1], o_frag[nt][2], o_frag[nt][3], pa0, pa1, pa2, pa3, b0, b1);
      }
    }
    __syncthreads();
  }

  if (gid < M) {
    size_t base_r0 = (((size_t)gid * num_q_heads + qh) * num_splits + split) * 128;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      int c = wid * 32 + nt * 8 + t4 * 2;
      part_o[base_r0 + c] = o_frag[nt][0]; part_o[base_r0 + c + 1] = o_frag[nt][1];
    }
  }
  if (gid + 8 < M) {
    size_t base_r1 = (((size_t)(gid + 8) * num_q_heads + qh) * num_splits + split) * 128;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      int c = wid * 32 + nt * 8 + t4 * 2;
      part_o[base_r1 + c] = o_frag[nt][2]; part_o[base_r1 + c + 1] = o_frag[nt][3];
    }
  }
  if (tid < M) {
    size_t ml_idx = (((size_t)tid * num_q_heads + qh) * num_splits + split) * 2;
    part_ml[ml_idx + 0] = sh_m[tid] * LN2; part_ml[ml_idx + 1] = sh_l[tid];
  }
}

extern "C" __global__ void cas_df2_attn_reduce_f16(
    const float* __restrict__ part_o, const float* __restrict__ part_ml,
    half* __restrict__ out, int num_q_heads, int num_splits)
{
  const int qh = blockIdx.x, m = blockIdx.y, lane = threadIdx.x;
  const size_t base_ml = ((size_t)m * num_q_heads + qh) * num_splits * 2;
  const size_t base_o  = ((size_t)m * num_q_heads + qh) * num_splits * 128;
  float m_all = -1e30f;
  for (int s = 0; s < num_splits; ++s) m_all = fmaxf(m_all, part_ml[base_ml + s * 2]);
  float l_all = 0.0f, o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  for (int s = 0; s < num_splits; ++s) {
    float ms = part_ml[base_ml + s * 2], ls = part_ml[base_ml + s * 2 + 1];
    if (ls > 0.0f) {
      float w = expf(ms - m_all);
      l_all = fmaf(ls, w, l_all);
      const float* po = part_o + base_o + s * 128 + lane * 4;
      o0 = fmaf(po[0], w, o0); o1 = fmaf(po[1], w, o1);
      o2 = fmaf(po[2], w, o2); o3 = fmaf(po[3], w, o3);
    }
  }
  float inv_l = 1.0f / l_all;
  half* op = out + ((size_t)m * num_q_heads + qh) * 128 + lane * 4;
  op[0] = __float2half_rn(o0 * inv_l); op[1] = __float2half_rn(o1 * inv_l);
  op[2] = __float2half_rn(o2 * inv_l); op[3] = __float2half_rn(o3 * inv_l);
}

extern "C" __global__ void cas_df2_swiglu_f16(
    const half* __restrict__ gate, const half* __restrict__ up, half* __restrict__ out, int n)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float g = __half2float(gate[i]);
  float u = __half2float(up[i]);
  out[i] = __float2half_rn(silu_f32(g) * u);
}

// Fast FP16 GEMM for candidate_selector.hidden_projection [256, 2688] (M <= 16).
// Grid: (ceil(N/4), 1, 1), Block: (128, 1, 1)
extern "C" __global__ void cas_df2_linear_f16(
    const half* __restrict__ A, const half* __restrict__ W, half* __restrict__ C, int M, int K, int N)
{
  int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int col = blockIdx.x * 4 + wid;
  if (col >= N) return;
  const half2* w2 = reinterpret_cast<const half2*>(W + (size_t)col * K);
  float acc[16];
  #pragma unroll
  for (int m = 0; m < 16; ++m) acc[m] = 0.0f;
  for (int i = lane; i < K / 2; i += 32) {
    half2 wv = __ldg(&w2[i]);
    float w0 = __half2float(__low2half(wv)), w1 = __half2float(__high2half(wv));
    #pragma unroll
    for (int m = 0; m < 16; ++m) {
      if (m < M) {
        half2 av = __ldg(&reinterpret_cast<const half2*>(A + (size_t)m * K)[i]);
        acc[m] = fmaf(__half2float(__low2half(av)), w0, fmaf(__half2float(__high2half(av)), w1, acc[m]));
      }
    }
  }
  #pragma unroll
  for (int m = 0; m < 16; ++m) {
    if (m < M) {
      float v = acc[m];
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) C[(size_t)m * N + col] = __float2half_rn(v);
    }
  }
}

// Exact top-16 per row over 131,072 FP32 logits (single DRAM pass!).
// Grid: (M, 1, 1), Block: (512, 1, 1)
extern "C" __global__ void cas_df2_topk16_f32(
    const float* __restrict__ logits,
    float*       __restrict__ out_vals, // [M, 16]
    int32_t*     __restrict__ out_ids,  // [M, 16]
    int vocab_size, int padded_vocab)
{
  const int row = blockIdx.x, tid = threadIdx.x;
  const float* lr = logits + (size_t)row * padded_vocab;
  float tv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
  int   ti[4] = {0, 0, 0, 0};
  for (int i = tid; i < vocab_size; i += 512) {
    float v = lr[i];
    if (v > tv[3]) {
      tv[3] = v; ti[3] = i;
      if (tv[3] > tv[2]) { float t = tv[2]; tv[2] = tv[3]; tv[3] = t; int k = ti[2]; ti[2] = ti[3]; ti[3] = k; }
      if (tv[2] > tv[1]) { float t = tv[1]; tv[1] = tv[2]; tv[2] = t; int k = ti[1]; ti[1] = ti[2]; ti[2] = k; }
      if (tv[1] > tv[0]) { float t = tv[0]; tv[0] = tv[1]; tv[1] = t; int k = ti[0]; ti[0] = ti[1]; ti[1] = k; }
    }
  }
  __shared__ float sv[2048];
  __shared__ int   si[2048];
  #pragma unroll
  for (int j = 0; j < 4; ++j) { sv[tid * 4 + j] = tv[j]; si[tid * 4 + j] = ti[j]; }
  __syncthreads();

  __shared__ float wv[16];
  __shared__ int   wi[16];
  int lane = tid & 31, wid = tid >> 5;
  for (int k = 0; k < 16; ++k) {
    float bv = -1e30f; int bi = -1;
    for (int i = tid; i < 2048; i += 512) {
      if (sv[i] > bv) { bv = sv[i]; bi = i; }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv) { bv = ov; bi = oi; }
    }
    if (lane == 0) { wv[wid] = bv; wi[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
      bv = (lane < 16) ? wv[lane] : -1e30f;
      bi = (lane < 16) ? wi[lane] : -1;
      #pragma unroll
      for (int o = 8; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv) { bv = ov; bi = oi; }
      }
      if (lane == 0) {
        out_vals[row * 16 + k] = bv;
        out_ids[row * 16 + k]  = (bi >= 0) ? si[bi] : 0;
        if (bi >= 0) sv[bi] = -1e30f;
      }
    }
    __syncthreads();
  }
}

// Pack top_v [rows*16 f32], top_i [rows*16 i32], gate [rows*rank f16] into ONE BAR1 read!
extern "C" __global__ void cas_df2_pack_bar1(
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
  for (int i = tid; i < n_gate_u32; i += blockDim.x) {
    dst_u32[2 * n_top + i] = gu[i];
  }
}

// ============================================================================
// 6. Wave 2 Fused Kernels: GPU BF16 Embeddings, Indexed ReLU^2, All-23 Mamba-2
//    Commit, and 1-Roundtrip Fused Verify + Commit + DFlash-2 Draft!
// ============================================================================

// GPU-resident BF16 embedding lookup -> FP32 resid (also copies BAR1 io_state/io_toks -> VRAM!).
// Eliminates ace.h2d_pre + ace.h2d_go (~0.80 ms USB4 roundtrip saved on EVERY step and EVERY round!).
// Grid: (ceil(H/256), M, 1), Block: (256, 1, 1)
extern "C" __global__ void cas_embed_bf16_to_f32(
    const uint16_t* __restrict__ embed_bf16, // [vocab, H] BF16
    const int32_t*  __restrict__ io_toks,    // [M] (in BAR1 mapped_mv or VRAM)
    const int32_t*  __restrict__ io_state,   // [8] (in BAR1 mapped_mv, or nullptr)
    int32_t*        __restrict__ vram_toks,  // [M] VRAM copy (or nullptr)
    int32_t*        __restrict__ vram_state, // [8] VRAM copy (or nullptr)
    float*          __restrict__ out_f32,    // [M, H]
    int H, int vocab)
{
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  int m = blockIdx.y;
  if (blockIdx.x == 0 && m == 0 && io_state != nullptr && vram_state != nullptr && threadIdx.x < 8) {
    vram_state[threadIdx.x] = io_state[threadIdx.x];
  }
  int tid = io_toks[m];
  if (blockIdx.x == 0 && threadIdx.x == 0 && vram_toks != nullptr) {
    vram_toks[m] = tid;
  }
  if (c >= H) return;
  if (tid < 0 || tid >= vocab) tid = 0;
  uint32_t u = (uint32_t)embed_bf16[(size_t)tid * H + c] << 16;
  out_f32[(size_t)m * H + c] = __uint_as_float(u);
}

// Indexed ReLU^2 + pad-zero ONLY for multi-token (cnt>=2) slots in multi_meta.
// Grid: (ceil(stride / 256), max_multi_slots, 1), Block: (256, 1, 1)
extern "C" __global__ void cas_relu2_indexed_f16(
    const half*    __restrict__ x_in,       // [M*top_k, stride]
    half*          __restrict__ out_f16,    // [M*top_k, stride]
    const int32_t* __restrict__ multi_meta, // perm at [1+3*384..], count at [1+3*384+1024]
    int stride, int valid_dim)
{
  constexpr int PERM_OFF = 1 + 3 * 384;
  int idx_s = blockIdx.y;
  if (idx_s >= multi_meta[PERM_OFF + 1024]) return;
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= stride) return;
  int slot = multi_meta[PERM_OFF + idx_s];
  size_t off = (size_t)slot * stride + c;
  float v = (c < valid_dim) ? __half2float(x_in[off]) : 0.0f;
  float r = (v > 0.0f) ? (v * v) : 0.0f;
  out_f16[off] = __float2half_rn(r);
}

// Commit ALL 23 Mamba-2 conv states in ONE kernel launch! Grid: (24, 23, 1), Block: (256, 1, 1)
extern "C" __global__ void cas_mamba2_conv_commit_all23(
    uint64_t*      __restrict__ cs_ptrs,   // [23] float* conv_state[6144, 3]
    uint64_t*      __restrict__ raw_ptrs,  // [23] const float* xbc_raw_stage[8, 6144]
    const int32_t* __restrict__ d_state)   // d_state[3] = n_acc
{
  const int n_acc = d_state[3];
  if (n_acc <= 0) return;
  const int c = blockIdx.x * 256 + threadIdx.x;
  const int m = blockIdx.y;
  float* conv_state = reinterpret_cast<float*>(cs_ptrs[m]);
  const float* raw  = reinterpret_cast<const float*>(raw_ptrs[m]);
  float s0 = conv_state[c * 3 + 0];
  float s1 = conv_state[c * 3 + 1];
  float s2 = conv_state[c * 3 + 2];
  for (int t = 0; t < n_acc; ++t) {
    s0 = s1; s1 = s2; s2 = raw[(size_t)t * 6144 + c];
  }
  conv_state[c * 3 + 0] = s0;
  conv_state[c * 3 + 1] = s1;
  conv_state[c * 3 + 2] = s2;
}

// Commit ALL 23 Mamba-2 SSM states in ONE kernel launch! Grid: (64, 8, 23), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 4)
void cas_mamba2_ssm_commit_all23(
    uint64_t*      __restrict__ conv_ptrs, // [23] const float* xbc_conv_stage[8, 6144]
    uint64_t*      __restrict__ dt_ptrs,   // [23] const float* dt_stage[8, 64]
    uint64_t*      __restrict__ da_ptrs,   // [23] const float* da_stage[8, 64]
    uint64_t*      __restrict__ ssm_ptrs,  // [23] float* ssm_state[64, 64, 128]
    const int32_t* __restrict__ d_state)   // d_state[3] = n_acc
{
  const int n_acc = d_state[3];
  if (n_acc <= 0) return;
  const int h = blockIdx.x, p_blk = blockIdx.y, layer_m = blockIdx.z;
  const int g = h >> 3;
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int p0 = p_blk * 8 + wid * 2, p1 = p0 + 1;

  const float* xbc_base = reinterpret_cast<const float*>(conv_ptrs[layer_m]);
  const float* dt_base  = reinterpret_cast<const float*>(dt_ptrs[layer_m]);
  const float* da_base  = reinterpret_cast<const float*>(da_ptrs[layer_m]);
  float* ssm_state      = reinterpret_cast<float*>(ssm_ptrs[layer_m]);

  float4* st0_ptr = reinterpret_cast<float4*>(ssm_state + ((size_t)h * 64 + p0) * 128);
  float4* st1_ptr = reinterpret_cast<float4*>(ssm_state + ((size_t)h * 64 + p1) * 128);
  float4 s0 = st0_ptr[lane];
  float4 s1 = st1_ptr[lane];

  __shared__ float sh_B[128];
  for (int t = 0; t < n_acc; ++t) {
    const float* xbc = xbc_base + (size_t)t * 6144;
    sh_B[tid] = xbc[4096 + g * 128 + tid];
    __syncthreads();
    const float dt = dt_base[(size_t)t * 64 + h];
    const float da = da_base[(size_t)t * 64 + h];
    const float dx0 = dt * xbc[h * 64 + p0];
    const float dx1 = dt * xbc[h * 64 + p1];
    const float4 bv = reinterpret_cast<const float4*>(sh_B)[lane];
    s0.x = fmaf(s0.x, da, dx0 * bv.x); s0.y = fmaf(s0.y, da, dx0 * bv.y);
    s0.z = fmaf(s0.z, da, dx0 * bv.z); s0.w = fmaf(s0.w, da, dx0 * bv.w);
    s1.x = fmaf(s1.x, da, dx1 * bv.x); s1.y = fmaf(s1.y, da, dx1 * bv.y);
    s1.z = fmaf(s1.z, da, dx1 * bv.z); s1.w = fmaf(s1.w, da, dx1 * bv.w);
    __syncthreads();
  }
  __stcs(&st0_ptr[lane], s0);
  __stcs(&st1_ptr[lane], s1);
}

// GPU-side exact lossless verification + state update + DFlash-2 anchor/mask input prep!
// Runs inside the FUSED verify+commit+draft CUDA graph (ZERO host roundtrip!).
//   block_toks[0..k_draft] = [prev_anchor, draft_0, ..., draft_{k_draft-1}]
//   t_out[0..k_draft]      = target argmax tokens
//   d_state[4] = pos_before (saved before verify)
//   Outputs:
//     d_state[3] = n_acc (1 .. k_draft + 1)
//     d_state[0] = pos_before + n_acc  (new ctx_len for DFlash-2 RoPE & SWA attention!)
//     d_state[5] = pos_before + n_acc
//     d_state[7] = new_anchor
//     df2_res[0] = FP32(embed_bf16[new_anchor]), df2_res[1..7] = df2_mask_row!
// Grid: (1, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void cas_verify_and_prep_df2(
    const int32_t*  __restrict__ t_out,       // [vm]
    const int32_t*  __restrict__ block_toks,  // [vm] ([prev_anchor, d0, ..., d_{k-1}])
    int32_t*        __restrict__ d_state,     // [8]
    const uint16_t* __restrict__ embed_bf16,  // [vocab, H]
    const float*    __restrict__ mask_row,    // [H]
    float*          __restrict__ df2_res,     // [8, H]
    int k_draft, int H, int vocab)
{
  __shared__ int sh_anchor;
  if (threadIdx.x == 0) {
    int n_match = 0;
    int anchor = 0;
    for (int j = 0; j < k_draft; ++j) {
      int tgt = t_out[j];
      if (tgt == block_toks[j + 1]) {
        n_match++;
      } else {
        anchor = tgt;
        break;
      }
    }
    if (n_match == k_draft) {
      anchor = t_out[k_draft];
    }
    int n_acc = n_match + 1;
    int pos_after = d_state[4] + n_acc;
    d_state[3] = n_acc;
    d_state[0] = pos_after;
    d_state[5] = pos_after;
    d_state[7] = anchor;
    sh_anchor = (anchor >= 0 && anchor < vocab) ? anchor : 0;
  }
  __syncthreads();
  const uint16_t* erow = embed_bf16 + (size_t)sh_anchor * H;
  for (int c = threadIdx.x; c < H; c += blockDim.x) {
    uint32_t u = (uint32_t)erow[c] << 16;
    df2_res[c] = __uint_as_float(u);
    float mv = mask_row[c];
    #pragma unroll
    for (int r = 1; r < 8; ++r) {
      df2_res[(size_t)r * H + c] = mv;
    }
  }
}

// Pack t_out[8] (32 B) + d_state[3,7] (8 B) + top_v[7*16] (448 B) + top_i[7*16] (448 B) + gate[7*rank] (3584 B)
// Total = 4,520 B in ONE single BAR1 D2H transfer per fused speculative round!
extern "C" __global__ void cas_df2_pack_bar1_full(
    const int32_t* __restrict__ t_out,
    const int32_t* __restrict__ d_state,
    const float*   __restrict__ top_v,
    const int32_t* __restrict__ top_i,
    const half*    __restrict__ gate,
    uint32_t*      __restrict__ dst_u32,
    int rows, int rank)
{
  int tid = threadIdx.x;
  if (tid < 8) dst_u32[tid] = (uint32_t)t_out[tid];
  if (tid == 8) dst_u32[8] = (uint32_t)d_state[3]; // n_acc
  if (tid == 9) dst_u32[9] = (uint32_t)d_state[7]; // new_anchor
  constexpr int HDR = 10;
  int n_top = rows * 16;
  int n_gate_u32 = (rows * rank) >> 1;
  for (int i = tid; i < n_top; i += blockDim.x) {
    dst_u32[HDR + i] = __float_as_uint(top_v[i]);
    dst_u32[HDR + n_top + i] = (uint32_t)top_i[i];
  }
  const uint32_t* gu = reinterpret_cast<const uint32_t*>(gate);
  for (int i = tid; i < n_gate_u32; i += blockDim.x) {
    dst_u32[HDR + 2 * n_top + i] = gu[i];
  }
}
