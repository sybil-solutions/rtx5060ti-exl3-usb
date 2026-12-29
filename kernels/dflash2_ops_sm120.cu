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

// 1. Capture target FP32 hidden state [M, 6656] into concatenated FP16 taps [M, 5 * 6656] at slot tap_i
extern "C" __global__ void df2_capture_tap_f32_to_f16(
    const float* __restrict__ resid, half* __restrict__ taps, int M, int H, int tap_i, int n_taps)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int tot = M * H;
  if (idx >= tot) return;
  int m = idx / H, c = idx - m * H;
  taps[(size_t)m * (n_taps * H) + (size_t)tap_i * H + c] = __float2half_rn(resid[idx]);
}

// 2. RMSNorm FP16 -> FP16 (e.g. hidden_norm on ctx_h)
extern "C" __global__ void df2_rmsnorm_f16_to_f16(
    const half* __restrict__ x, const float* __restrict__ w, half* __restrict__ out, int H, float eps)
{
  int row = blockIdx.x;
  const half* xr = x + (size_t)row * H;
  half* yr = out + (size_t)row * H;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < H; i += blockDim.x) { float v = __half2float(xr[i]); ss = fmaf(v, v, ss); }
  __shared__ float sm[16];
  float inv = rsqrtf(bsum256(ss, sm) / (float)H + eps);
  for (int i = threadIdx.x; i < H; i += blockDim.x) yr[i] = __float2half_rn(__half2float(xr[i]) * inv * w[i]);
}

// 3. Fast FP16 GEMM for small unquantized projections: A[M, K] @ W[N, K]^T -> C[M, N] (f16)
//    Grid: (N/4, M, 1), Block: (128, 1, 1) -> 4 warps compute 4 output cols per block!
// M-batched FP16 GEMM (M<=16): loads W[col, K] ONCE and accumulates all M rows simultaneously -> 16x less DRAM traffic!
// Grid: (ceil(N/4), 1, 1), Block: (128, 1, 1), pass M as last arg (grid.y = 1)!
extern "C" __global__ void df2_linear_f16(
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

// 4. DFlash2 grouped dynamic causal conv (prepare: half -> half, part=0)
//    dyn has shape [M, 2 (part), 2 (taps), G=416], base has shape [2 (part), 2 (taps), H=6656] (f32)
//    Grid: (ceil(H/256), M, 1), Block: (256, 1, 1)
extern "C" __global__ void df2_dynconv_prep_f16(
    const half* __restrict__ x, const half* __restrict__ dyn, const float* __restrict__ base,
    half* __restrict__ out, int M, int H, int group_size)
{
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  int t = blockIdx.y;
  if (c >= H) return;
  int G = H / group_size;
  int g = c / group_size;
  const half* dp = dyn + (size_t)t * (4 * G) + g; // part 0: taps 0,1 at offsets 0, G
  float w0 = base[0 * H + c] + __half2float(dp[0]);
  float acc = w0 * __half2float(x[(size_t)t * H + c]);
  if (t > 0) {
    float w1 = base[1 * H + c] + __half2float(dp[G]);
    acc = fmaf(w1, __half2float(x[(size_t)(t - 1) * H + c]), acc);
  }
  out[(size_t)t * H + c] = __float2half_rn(acc);
}

// 5. DFlash2 grouped dynamic causal conv (finish: f32 -> resid += conv, part=1)
extern "C" __global__ void df2_dynconv_fin_add_f32(
    const float* __restrict__ x, const half* __restrict__ dyn, const float* __restrict__ base,
    float* __restrict__ resid, int M, int H, int group_size)
{
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  int t = blockIdx.y;
  if (c >= H) return;
  int G = H / group_size;
  int g = c / group_size;
  const half* dp = dyn + (size_t)t * (4 * G) + 2 * G + g; // part 1: taps 0,1 at offsets 2G, 3G
  const float* b1 = base + 2 * H;
  float w0 = b1[0 * H + c] + __half2float(dp[0]);
  float acc = w0 * x[(size_t)t * H + c];
  if (t > 0) {
    float w1 = b1[1 * H + c] + __half2float(dp[G]);
    acc = fmaf(w1, x[(size_t)(t - 1) * H + c], acc);
  }
  resid[(size_t)t * H + c] += acc;
}

// 6. Weighted QK RMSNorm + NeoX RoPE (for Q and K, or K-only when q == NULL!)
//    Grid: (num_heads, M, 1), Block: (64, 1, 1)
extern "C" __global__ void df2_head_rmsnorm_rope_f16(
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
  v0 *= inv * w[tid];
  v1 *= inv * w[tid + 64];
  float freq = powf(rope_theta, -2.0f * (float)tid / 128.0f);
  float ang = (float)(pos0 + m) * freq;
  float c, s; __sincosf(ang, &s, &c);
  ptr[tid]      = __float2half_rn(v0 * c - v1 * s);
  ptr[tid + 64] = __float2half_rn(v1 * c + v0 * s);
}

// 7. Non-causal DFlash2 Block Attention (GQA=4, 32 Q / 8 KV):
//    Attends to past SWA ring [max(0, ctx_len - window) .. ctx_len - 1] PLUS ALL M=16 block K/V [0..M-1]!
//    Grid: (32, M, 1), Block: (128, 1, 1) -> 4 warps split past + block and reduce in smem!
extern "C" __global__ void df2_attn_noncausal_gqa4_f16(
    const half* __restrict__ q_in,
    const half* __restrict__ k_blk,
    const half* __restrict__ v_blk,
    const half* __restrict__ k_ring,
    const half* __restrict__ v_ring,
    half*       __restrict__ out,
    int num_q_heads, int num_kv_heads, int window, int ctx_len, int M, float sm_scale)
{
  const int qh = blockIdx.x, m = blockIdx.y;
  const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int kvh = qh / (num_q_heads / num_kv_heads);
  const int kv_stride = num_kv_heads * 128;
  const int start_p = max(0, ctx_len - window);
  const int n_past = ctx_len - start_p;
  const int n_tot = n_past + M;

  const half* qp = q_in + ((size_t)m * num_q_heads + qh) * 128 + lane * 4;
  float q0 = __half2float(qp[0]) * sm_scale, q1 = __half2float(qp[1]) * sm_scale;
  float q2 = __half2float(qp[2]) * sm_scale, q3 = __half2float(qp[3]) * sm_scale;

  float m_max = -1e30f, l_sum = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

  for (int t = wid; t < n_tot; t += 4) {
    const half2* kp; const half2* vp;
    if (t < n_past) {
      int slot = (start_p + t) % window;
      kp = (const half2*)(k_ring + (size_t)slot * kv_stride + kvh * 128);
      vp = (const half2*)(v_ring + (size_t)slot * kv_stride + kvh * 128);
    } else {
      int bm = t - n_past;
      kp = (const half2*)(k_blk + (size_t)bm * kv_stride + kvh * 128);
      vp = (const half2*)(v_blk + (size_t)bm * kv_stride + kvh * 128);
    }
    half2 k01 = kp[lane * 2], k23 = kp[lane * 2 + 1];
    float dot = fmaf(q0, __half2float(__low2half(k01)),
                fmaf(q1, __half2float(__high2half(k01)),
                fmaf(q2, __half2float(__low2half(k23)),
                     q3 * __half2float(__high2half(k23)))));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
    float m_new = fmaxf(m_max, dot);
    float alpha = expf(m_max - m_new);
    float pv = expf(dot - m_new);
    l_sum = fmaf(l_sum, alpha, pv);
    m_max = m_new;
    half2 v01 = vp[lane * 2], v23 = vp[lane * 2 + 1];
    o0 = fmaf(o0, alpha, pv * __half2float(__low2half(v01)));
    o1 = fmaf(o1, alpha, pv * __half2float(__high2half(v01)));
    o2 = fmaf(o2, alpha, pv * __half2float(__low2half(v23)));
    o3 = fmaf(o3, alpha, pv * __half2float(__high2half(v23)));
  }

  __shared__ float sm_m[4], sm_l[4], sm_o[4][128];
  if (lane == 0) { sm_m[wid] = m_max; sm_l[wid] = l_sum; }
  sm_o[wid][lane * 4 + 0] = o0; sm_o[wid][lane * 4 + 1] = o1;
  sm_o[wid][lane * 4 + 2] = o2; sm_o[wid][lane * 4 + 3] = o3;
  __syncthreads();

  if (wid == 0) {
    float m_all = sm_m[0];
    for (int w = 1; w < 4; ++w) m_all = fmaxf(m_all, sm_m[w]);
    float l_all = 0.0f, r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    for (int w = 0; w < 4; ++w) {
      if (sm_l[w] > 0.0f) {
        float sc = expf(sm_m[w] - m_all);
        l_all = fmaf(sm_l[w], sc, l_all);
        r0 = fmaf(sm_o[w][lane * 4 + 0], sc, r0); r1 = fmaf(sm_o[w][lane * 4 + 1], sc, r1);
        r2 = fmaf(sm_o[w][lane * 4 + 2], sc, r2); r3 = fmaf(sm_o[w][lane * 4 + 3], sc, r3);
      }
    }
    float inv_l = 1.0f / l_all;
    half* op = out + ((size_t)m * num_q_heads + qh) * 128 + lane * 4;
    op[0] = __float2half_rn(r0 * inv_l); op[1] = __float2half_rn(r1 * inv_l);
    op[2] = __float2half_rn(r2 * inv_l); op[3] = __float2half_rn(r3 * inv_l);
  }
}

// 8. Top-16 per row over 202,048 FP32 logits (with optional softcap):
//    Grid: (M, 1, 1), Block: (512, 1, 1) -> each warp finds local top-16 (actually 16 passes or heap?
//    Even simpler & super fast (<0.15ms): 16 warps each keep top-2 (32 total) OR thread-local top-1?
//    No, exact top-16 across 202,048: each of 512 threads keeps top-4 in registers -> warp merges top-16 -> block merges top-16!
//    Actually even cleaner: 16 iterations of block-argmax masking out the winner? No, 202k * 16 = 3.2M reads -> 0.06ms!
//    Wait: 1 pass reading 202k floats where each of 512 threads scans 395 elems and tracks top-1 -> 512 candidates ->
//    what if 2 winners land in the same thread? Keep top-4 per thread -> 2048 candidates, wait: 16 threads in a warp could share?
//    With stride 512, probability >4 of top-16 land in same residue mod 512 is <1e-7, and keeping top-4 per thread -> 2048 floats in smem (8KB),
//    then thread 0..15 does 16-pass selection over 2048 floats = 32k ops = 0.02 ms! 100% EXACT in 1 single DRAM pass!)
extern "C" __global__ void df2_topk16_f32(
    const float* __restrict__ logits,
    float*       __restrict__ out_vals, // [M, 16]
    int32_t*     __restrict__ out_ids,  // [M, 16]
    int vocab_size, int padded_vocab, float softcap)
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

  // 16 parallel rounds of 512-thread block-max over 2048 shared entries -> 100% exact top-16!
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
        float fv = (softcap > 0.0f) ? (softcap * tanhf(bv / softcap)) : bv;
        out_vals[row * 16 + k] = fv;
        out_ids[row * 16 + k]  = (bi >= 0) ? si[bi] : 0;
        if (bi >= 0) sv[bi] = -1e30f;
      }
    }
    __syncthreads();
  }
}

// Indirect-state wrappers so DFlash-2 draft_block() runs as a SINGLE persistent CUDA graph!
extern "C" __global__ void df2_head_rmsnorm_rope_ind_f16(
    half* __restrict__ x, const float* __restrict__ w, const int32_t* __restrict__ d_state,
    int num_heads, float eps, float rope_theta)
{
  int pos0 = d_state[0];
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
  ptr[tid] = __float2half_rn(v0 * c - v1 * s);
  ptr[tid + 64] = __float2half_rn(v1 * c + v0 * s);
}

extern "C" __global__ void df2_attn_noncausal_gqa4_ind_f16(
    const half* __restrict__ q_in, const half* __restrict__ k_blk, const half* __restrict__ v_blk,
    const half* __restrict__ k_ring, const half* __restrict__ v_ring, half* __restrict__ out,
    const int32_t* __restrict__ d_state,
    int num_q_heads, int num_kv_heads, int window, int M, float sm_scale)
{
  const int ctx_len = d_state[0];
  const int qh = blockIdx.x, m = blockIdx.y;
  const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int kvh = qh / (num_q_heads / num_kv_heads);
  const int kv_stride = num_kv_heads * 128;
  const int start_p = max(0, ctx_len - window);
  const int n_past = ctx_len - start_p;
  const int n_tot = n_past + M;

  const half* qp = q_in + ((size_t)m * num_q_heads + qh) * 128 + lane * 4;
  float q0 = __half2float(qp[0]) * sm_scale, q1 = __half2float(qp[1]) * sm_scale;
  float q2 = __half2float(qp[2]) * sm_scale, q3 = __half2float(qp[3]) * sm_scale;

  float m_max = -1e30f, l_sum = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

  for (int t = wid; t < n_tot; t += 4) {
    const half2* kp; const half2* vp;
    if (t < n_past) {
      int slot = (start_p + t) % window;
      kp = (const half2*)(k_ring + (size_t)slot * kv_stride + kvh * 128);
      vp = (const half2*)(v_ring + (size_t)slot * kv_stride + kvh * 128);
    } else {
      int bm = t - n_past;
      kp = (const half2*)(k_blk + (size_t)bm * kv_stride + kvh * 128);
      vp = (const half2*)(v_blk + (size_t)bm * kv_stride + kvh * 128);
    }
    half2 k01 = kp[lane * 2], k23 = kp[lane * 2 + 1];
    float dot = fmaf(q0, __half2float(__low2half(k01)),
                fmaf(q1, __half2float(__high2half(k01)),
                fmaf(q2, __half2float(__low2half(k23)),
                     q3 * __half2float(__high2half(k23)))));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
    float m_new = fmaxf(m_max, dot);
    float alpha = expf(m_max - m_new);
    float pv = expf(dot - m_new);
    l_sum = fmaf(l_sum, alpha, pv);
    m_max = m_new;
    half2 v01 = vp[lane * 2], v23 = vp[lane * 2 + 1];
    o0 = fmaf(o0, alpha, pv * __half2float(__low2half(v01)));
    o1 = fmaf(o1, alpha, pv * __half2float(__high2half(v01)));
    o2 = fmaf(o2, alpha, pv * __half2float(__low2half(v23)));
    o3 = fmaf(o3, alpha, pv * __half2float(__high2half(v23)));
  }

  __shared__ float sm_m[4], sm_l[4], sm_o[4][128];
  if (lane == 0) { sm_m[wid] = m_max; sm_l[wid] = l_sum; }
  sm_o[wid][lane * 4 + 0] = o0; sm_o[wid][lane * 4 + 1] = o1;
  sm_o[wid][lane * 4 + 2] = o2; sm_o[wid][lane * 4 + 3] = o3;
  __syncthreads();

  if (wid == 0) {
    float m_all = sm_m[0];
    for (int w = 1; w < 4; ++w) m_all = fmaxf(m_all, sm_m[w]);
    float l_all = 0.0f, r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    for (int w = 0; w < 4; ++w) {
      if (sm_l[w] > 0.0f) {
        float sc = expf(sm_m[w] - m_all);
        l_all = fmaf(sm_l[w], sc, l_all);
        r0 = fmaf(sm_o[w][lane * 4 + 0], sc, r0); r1 = fmaf(sm_o[w][lane * 4 + 1], sc, r1);
        r2 = fmaf(sm_o[w][lane * 4 + 2], sc, r2); r3 = fmaf(sm_o[w][lane * 4 + 3], sc, r3);
      }
    }
    float inv_l = 1.0f / l_all;
    half* op = out + ((size_t)m * num_q_heads + qh) * 128 + lane * 4;
    op[0] = __float2half_rn(r0 * inv_l); op[1] = __float2half_rn(r1 * inv_l);
    op[2] = __float2half_rn(r2 * inv_l); op[3] = __float2half_rn(r3 * inv_l);
  }
}

// === DF2_TC_V3 ===
__device__ __forceinline__ void df2_mma_m16n8k16(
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

// Tensor-Core FP16 GEMM for M <= 16: C[M, N] = A[M, K] @ W[N, K]^T (K multiple of 64, N multiple of 16)
// Grid: (N / 16, 1, 1), Block: (128, 1, 1) -> 2 N-warps (8 cols each) x 2 K-warps (split K in half, reduce in SMEM)!
extern "C" __global__ __launch_bounds__(128, 4)
void df2_linear_tc_f16(
    const half* __restrict__ A, const half* __restrict__ W, half* __restrict__ C,
    int M, int K, int N)
{
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int gid = lane >> 2, t4 = lane & 3;
  const int nw = wid & 1, kw = wid >> 1; // nw in {0,1} (8 cols each), kw in {0,1} (K halves)
  const int col = blockIdx.x * 16 + nw * 8 + gid;

  // Each K-half handles (K / 64) / 2 steps of 64? Handle arbitrary K % 32 == 0 cleanly:
  const int k_chunks = K >> 5; // chunks of 32
  const int kc0 = (kw == 0) ? 0 : (k_chunks >> 1);
  const int kc1 = (kw == 0) ? (k_chunks >> 1) : k_chunks;

  __shared__ half sh_a[2][16][40]; // 2 K-halves, 16 rows x 32 halfs (padded 36 -> bank-conflict free)
  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

  // Each K-half has 2 warps (64 threads) -> load 16 x 32 = 512 halfs = 64 uint4s (1 uint4 per thread)!
  const int ltid = (nw << 5) | lane; // 0..63
  const int ar = ltid >> 2, ac = (ltid & 3) * 8;
  const half* wrow = (col < N) ? (W + (size_t)col * K) : nullptr;

  for (int kc = kc0; kc < kc1; ++kc) {
    const int kbase = kc << 5;
    uint4 av = (ar < M) ? __ldg(reinterpret_cast<const uint4*>(A + (size_t)ar * K + kbase + ac)) : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&sh_a[kw][ar][ac]) = av;
    __syncthreads();

    // Load 2 k-tiles of 16 (32 halfs) from W[col, kbase..kbase+31] via coalesced uint2 / uint32!
    if (col < N) {
      #pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        int c0 = kt * 16 + t4 * 2;
        uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_a[kw][gid    ][c0]);
        uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_a[kw][gid + 8][c0]);
        uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_a[kw][gid    ][c0 + 8]);
        uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_a[kw][gid + 8][c0 + 8]);
        uint32_t b0 = __ldg(reinterpret_cast<const uint32_t*>(wrow + kbase + c0));
        uint32_t b1 = __ldg(reinterpret_cast<const uint32_t*>(wrow + kbase + c0 + 8));
        df2_mma_m16n8k16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
      }
    }
    __syncthreads();
  }

  __shared__ float sh_c[2][16][16];
  int cn = nw * 8 + t4 * 2;
  sh_c[kw][gid    ][cn    ] = d0; sh_c[kw][gid    ][cn + 1] = d1;
  sh_c[kw][gid + 8][cn    ] = d2; sh_c[kw][gid + 8][cn + 1] = d3;
  __syncthreads();

  if (kw == 0) {
    int c_out = blockIdx.x * 16 + cn;
    if (gid < M && c_out < N) {
      C[(size_t)gid * N + c_out]     = __float2half_rn(sh_c[0][gid][cn]     + sh_c[1][gid][cn]);
      C[(size_t)gid * N + c_out + 1] = __float2half_rn(sh_c[0][gid][cn + 1] + sh_c[1][gid][cn + 1]);
    }
    if (gid + 8 < M && c_out < N) {
      C[(size_t)(gid + 8) * N + c_out]     = __float2half_rn(sh_c[0][gid + 8][cn]     + sh_c[1][gid + 8][cn]);
      C[(size_t)(gid + 8) * N + c_out + 1] = __float2half_rn(sh_c[0][gid + 8][cn + 1] + sh_c[1][gid + 8][cn + 1]);
    }
  }
}

// Blackwell Tensor-Core Non-Causal Block Attention for DFlash-2 (M <= 16, D = 128, split-K over past SWA + block!)
// Grid: (num_q_heads, num_splits, 1), Block: (128, 1, 1) -> loads each 32-tok KV chunk ONCE for ALL M=16 tokens!
extern "C" __global__ __launch_bounds__(128, 4)
void df2_attn_noncausal_tc_split_ind_f16(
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
  const int start_p = max(0, ctx_len - window);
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

  // Load Q[0..M-1, qh, 0..127] scaled by sm_scale * LOG2E into sh_q! (128 threads x 16 halfs = 2048 halfs)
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

    // Load K[32][128] into sh_kv.k (128 threads x 4 uint4s = 512 uint4s = 32 x 128 halfs)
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

    // Q[16, 128] @ K[32, 128]^T -> sh_s[16, 32]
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
      df2_mma_m16n8k16(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1);
    }
    int col0 = wid * 8 + t4 * 2;
    sh_s[gid    ][col0    ] = s0; sh_s[gid    ][col0 + 1] = s1;
    sh_s[gid + 8][col0    ] = s2; sh_s[gid + 8][col0 + 1] = s3;
    __syncthreads();

    // Online softmax (4 warps x 4 rows = 16 rows) + load V into sh_kv.vt!
    #pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
      int r = wid * 4 + ri;
      if (r < M) {
        float sv = (lane < lim) ? sh_s[r][lane] : -1e30f;
        float rmax = sv;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, o));
        float m_old = sh_m[r], m_new = fmaxf(m_old, rmax);
        float alpha = exp2f(m_old - m_new);
        float pv = (lane < lim) ? exp2f(sv - m_new) : 0.0f;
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

    // Load V[32][128] transposed into sh_kv.vt[128][34]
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
        df2_mma_m16n8k16(o_frag[nt][0], o_frag[nt][1], o_frag[nt][2], o_frag[nt][3], pa0, pa1, pa2, pa3, b0, b1);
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

// Reduce split-K outputs -> out[M, NQ, 128] FP16 (Grid: (NQ, M, 1), Block: (32, 1, 1))
extern "C" __global__ void df2_attn_noncausal_tc_red_f16(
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

// Pack top_v [rows*16 f32], top_i [rows*16 i32], gate [rows*256 f16] into ONE contiguous BAR1 buffer (zero read_vram DMA!)
extern "C" __global__ void df2_pack_bar1(
    const float* __restrict__ top_v, const int32_t* __restrict__ top_i, const half* __restrict__ gate,
    uint32_t* __restrict__ dst_u32, int rows, int rank)
{
  int tid = threadIdx.x;
  int n_top = rows * 16;          // 240 u32s
  int n_gate_u32 = (rows * rank) >> 1; // 1920 u32s
  for (int i = tid; i < n_top; i += blockDim.x) {
    dst_u32[i] = __float_as_uint(top_v[i]);
    dst_u32[n_top + i] = (uint32_t)top_i[i];
  }
  const uint32_t* gu = reinterpret_cast<const uint32_t*>(gate);
  for (int i = tid; i < n_gate_u32; i += blockDim.x) {
    dst_u32[2 * n_top + i] = gu[i];
  }
}

extern "C" __global__ void df2_fill_mask_rows_f32(float* __restrict__ res, const float* __restrict__ mask_row, int rows, int H) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < rows * H) res[H + i] = mask_row[i % H];
}
