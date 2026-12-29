#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

// ============================================================
// INKLING-2-MINI 3-LAYER MTP/DFLARE + MARKOV HEAD + SPARSE HEAD
// ALL KERNELS FOR BLACKWELL sm_120 (ZERO-HOST-SYNC CUDA GRAPH!)
// ============================================================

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

__device__ __forceinline__ void had32_128(float& v0, float& v1, float& v2, float& v3, int lane) {
  float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
  v0 = a0 + a2; v1 = a1 + a3; v2 = a0 - a2; v3 = a1 - a3;
  #pragma unroll
  for (int m = 1; m < 8; m <<= 1) {
    float p0 = __shfl_xor_sync(0xffffffffu, v0, m);
    float p1 = __shfl_xor_sync(0xffffffffu, v1, m);
    float p2 = __shfl_xor_sync(0xffffffffu, v2, m);
    float p3 = __shfl_xor_sync(0xffffffffu, v3, m);
    bool hi = (lane & m) != 0;
    v0 = hi ? (p0 - v0) : (v0 + p0);
    v1 = hi ? (p1 - v1) : (v1 + p1);
    v2 = hi ? (p2 - v2) : (v2 + p2);
    v3 = hi ? (p3 - v3) : (v3 + p3);
  }
  constexpr float S = 0.17677669529663689f; // 1/sqrt(32)
  v0 *= S; v1 *= S; v2 *= S; v3 *= S;
}

// 1. Fuse 4 target taps [M, 4, H] FP16 with softmax alpha[4] + dflare_norm -> out[M, H] FP16
//    Grid: (M, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void mtp_fuse_taps_rmsnorm_f16(
    const half*  __restrict__ taps,   // [M, 4, H]
    const float* __restrict__ alpha,  // [4] (pre-softmaxed row for consumer 0..3)
    const float* __restrict__ nw,     // [H]
    half*        __restrict__ out,    // [M, H]
    int H, float eps)
{
  const int m = blockIdx.x, t = threadIdx.x;
  const float a0 = alpha[0], a1 = alpha[1], a2 = alpha[2], a3 = alpha[3];
  const half* tp = taps + (size_t)m * 4 * H;
  __shared__ float sm[16];
  float v[9], ss = 0.0f;
  #pragma unroll
  for (int k = 0; k < 9; ++k) {
    int c = k * 256 + t;
    float x = a0 * __half2float(tp[0 * H + c]) + a1 * __half2float(tp[1 * H + c])
            + a2 * __half2float(tp[2 * H + c]) + a3 * __half2float(tp[3 * H + c]);
    v[k] = x; ss = fmaf(x, x, ss);
  }
  float inv = rsqrtf(bsum256(ss, sm) / (float)H + eps);
  half* dst = out + (size_t)m * H;
  #pragma unroll
  for (int k = 0; k < 9; ++k) { int c = k * 256 + t; dst[c] = __float2half_rn(v[k] * inv * nw[c]); }
}

// 1b. Fuse 4 target taps at a single dynamic row index (row_idx = d_state[1] = n_acc - 1) -> committed_head[H] FP32
//     Grid: (1, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void mtp_fuse_committed_head_f32(
    const half*    __restrict__ taps,   // [M_max, 4, H]
    const float*   __restrict__ alpha,  // [4]
    const float*   __restrict__ nw,     // [H]
    float*         __restrict__ out,    // [H] FP32 (rounded via half to match exllamav3!)
    int row_idx, int H, float eps)
{
  const int t = threadIdx.x;
  const float a0 = alpha[0], a1 = alpha[1], a2 = alpha[2], a3 = alpha[3];
  const half* tp = taps + (size_t)row_idx * 4 * H;
  __shared__ float sm[16];
  float v[9], ss = 0.0f;
  #pragma unroll
  for (int k = 0; k < 9; ++k) {
    int c = k * 256 + t;
    float x = a0 * __half2float(tp[0 * H + c]) + a1 * __half2float(tp[1 * H + c])
            + a2 * __half2float(tp[2 * H + c]) + a3 * __half2float(tp[3 * H + c]);
    v[k] = x; ss = fmaf(x, x, ss);
  }
  float inv = rsqrtf(bsum256(ss, sm) / (float)H + eps);
  #pragma unroll
  for (int k = 0; k < 9; ++k) { int c = k * 256 + t; out[c] = __half2float(__float2half_rn(v[k] * inv * nw[c])); }
}

// 2. Build draft block input [8, H] FP32: row 0 = RMSNorm(emb_anchor, embed_norm), rows 1..7 = mask_embed
//    Grid: (8, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void mtp_build_block_in_f32(
    const float* __restrict__ anchor_emb, // [H] raw embed of anchor
    const float* __restrict__ embed_norm, // [H] target embed_norm.weight
    const float* __restrict__ mask_embed, // [H] draft mask_embed (fp32)
    float*       __restrict__ out,        // [8, H] FP32
    int H, float eps)
{
  const int m = blockIdx.x, t = threadIdx.x;
  float* dst = out + (size_t)m * H;
  if (m == 0) {
    __shared__ float sm[16];
    float v[9], ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 9; ++k) { v[k] = anchor_emb[k * 256 + t]; ss = fmaf(v[k], v[k], ss); }
    float inv = rsqrtf(bsum256(ss, sm) / (float)H + eps);
    #pragma unroll
    for (int k = 0; k < 9; ++k) { int c = k * 256 + t; dst[c] = v[k] * inv * embed_norm[c]; }
  } else {
    #pragma unroll
    for (int k = 0; k < 9; ++k) { int c = k * 256 + t; dst[c] = mask_embed[c]; }
  }
}

// 3. Standard RMSNorm FP32 -> FP16 (or FP32 for final norm!)
extern "C" __global__ void mtp_rmsnorm_f32_to_f16(
    const float* __restrict__ x, const float* __restrict__ w, half* __restrict__ out, int H, float eps)
{
  const int m = blockIdx.x, t = threadIdx.x;
  const float* src = x + (size_t)m * H;
  __shared__ float sm[16];
  float v[9], ss = 0.0f;
  #pragma unroll
  for (int k = 0; k < 9; ++k) { v[k] = src[k * 256 + t]; ss = fmaf(v[k], v[k], ss); }
  float inv = rsqrtf(bsum256(ss, sm) / (float)H + eps);
  half* dst = out + (size_t)m * H;
  #pragma unroll
  for (int k = 0; k < 9; ++k) { int c = k * 256 + t; dst[c] = __float2half_rn(v[k] * inv * w[c]); }
}

// Final norm on rows 1..7 -> hidden[7, H] FP32 (rounded via half to match ExLlamaV3 norm out_dtype=half!)
extern "C" __global__ void mtp_final_norm_tail_f32(
    const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out, int H, float eps)
{
  const int m = blockIdx.x; // 0..6 corresponds to input row m+1!
  const int t = threadIdx.x;
  const float* src = x + (size_t)(m + 1) * H;
  __shared__ float sm[16];
  float v[9], ss = 0.0f;
  #pragma unroll
  for (int k = 0; k < 9; ++k) { v[k] = src[k * 256 + t]; ss = fmaf(v[k], v[k], ss); }
  float inv = rsqrtf(bsum256(ss, sm) / (float)H + eps);
  float* dst = out + (size_t)m * H;
  #pragma unroll
  for (int k = 0; k < 9; ++k) { int c = k * 256 + t; dst[c] = __half2float(__float2half_rn(v[k] * inv * w[c])); }
}

extern "C" __global__ void mtp_add_f32(float* __restrict__ a, const float* __restrict__ b, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) a[i] += b[i];
}

extern "C" __global__ void mtp_silu_mul_f16(const half* __restrict__ g, const half* __restrict__ u, half* __restrict__ out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float gv = __half2float(g[i]);
    out[i] = __float2half_rn((gv / (1.0f + expf(-gv))) * __half2float(u[i]));
  }
}

// 4. Per-head RMSNorm + NeoX RoPE (indirect pos0 = d_state[0]) for Q (24h) and K (8h)
//    Grid: (num_heads, M, 1), Block: (64, 1, 1)
extern "C" __global__ void mtp_head_rmsnorm_rope_ind_f16(
    half* __restrict__ x, const float* __restrict__ w, const int32_t* __restrict__ d_state,
    int num_heads, float eps, float rope_theta)
{
  const int pos0 = d_state[0];
  const int h = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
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

// 5. Non-causal SWA Block Attention for draft layers 0 & 2 (Q=24, KV=8, GQA=3, win=1024, M=8)
//    Grid: (24, 8, 1) = 192 blocks, Block: (128, 1, 1) (4 warps split past SWA + block)
extern "C" __global__ void mtp_swa_attn_noncausal_ind_f16(
    const half*    __restrict__ q_in,
    const half*    __restrict__ k_blk,
    const half*    __restrict__ v_blk,
    const half*    __restrict__ k_ring,
    const half*    __restrict__ v_ring,
    half*          __restrict__ out,
    const int32_t* __restrict__ d_state, // ctx_len = d_state[0]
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
    half2 k01 = __ldg(&kp[lane * 2]), k23 = __ldg(&kp[lane * 2 + 1]);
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
    half2 v01 = __ldg(&vp[lane * 2]), v23 = __ldg(&vp[lane * 2 + 1]);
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

// 6. Global draft layer 1: reduce H32-rotated paged KV splits (past ctx [0..ctx_len-1]) AND merge unrotated block K/V [0..M-1]!
//    Grid: (num_q_heads=24, M=8, 1), Block: (32, 1, 1)
extern "C" __global__ void mtp_global_reduce_with_block_f16(
    const float*   __restrict__ part_o,  // [M, NQ, num_splits, 128] (in H32 rotated domain!)
    const float*   __restrict__ part_ml, // [M, NQ, num_splits, 2]
    const half*    __restrict__ q_in,    // [M, NQ, 128] (unrotated!)
    const half*    __restrict__ k_blk,   // [M, NKV, 128]
    const half*    __restrict__ v_blk,   // [M, NKV, 128]
    half*          __restrict__ out,     // [M, NQ, 128]
    int num_q_heads, int num_kv_heads, int num_splits, int M, float sm_scale)
{
  const int qh = blockIdx.x, m = blockIdx.y, lane = threadIdx.x;
  const int kvh = qh / (num_q_heads / num_kv_heads);
  const int kv_stride = num_kv_heads * 128;
  const size_t base_ml = ((size_t)m * num_q_heads + qh) * num_splits * 2;
  const size_t base_o  = ((size_t)m * num_q_heads + qh) * num_splits * 128;

  // Step A: compute block scores [0..M-1]
  const half* qp = q_in + ((size_t)m * num_q_heads + qh) * 128 + lane * 4;
  float q0 = __half2float(qp[0]) * sm_scale, q1 = __half2float(qp[1]) * sm_scale;
  float q2 = __half2float(qp[2]) * sm_scale, q3 = __half2float(qp[3]) * sm_scale;

  float b_dot[8];
  float m_all = -1e30f;
  for (int s = 0; s < num_splits; ++s) m_all = fmaxf(m_all, part_ml[base_ml + s * 2]);
  for (int bm = 0; bm < M; ++bm) {
    const half2* kp = (const half2*)(k_blk + (size_t)bm * kv_stride + kvh * 128);
    half2 k01 = kp[lane * 2], k23 = kp[lane * 2 + 1];
    float d = fmaf(q0, __half2float(__low2half(k01)),
              fmaf(q1, __half2float(__high2half(k01)),
              fmaf(q2, __half2float(__low2half(k23)),
                   q3 * __half2float(__high2half(k23)))));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
    b_dot[bm] = d;
    m_all = fmaxf(m_all, d);
  }

  // Step B: accumulate past splits (H32 domain), then inverse-H32 ONCE!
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
  had32_128(o0, o1, o2, o3, lane);

  // Step C: add unrotated block V contributions!
  for (int bm = 0; bm < M; ++bm) {
    float w = expf(b_dot[bm] - m_all);
    l_all += w;
    const half2* vp = (const half2*)(v_blk + (size_t)bm * kv_stride + kvh * 128);
    half2 v01 = vp[lane * 2], v23 = vp[lane * 2 + 1];
    o0 = fmaf(__half2float(__low2half(v01)), w, o0);
    o1 = fmaf(__half2float(__high2half(v01)), w, o1);
    o2 = fmaf(__half2float(__low2half(v23)), w, o2);
    o3 = fmaf(__half2float(__high2half(v23)), w, o3);
  }
  float inv_l = 1.0f / l_all;
  half* op = out + ((size_t)m * num_q_heads + qh) * 128 + lane * 4;
  op[0] = __float2half_rn(o0 * inv_l); op[1] = __float2half_rn(o1 * inv_l);
  op[2] = __float2half_rn(o2 * inv_l); op[3] = __float2half_rn(o3 * inv_l);
}

// 7. MarkovHead block terms: terms[steps=7, 3*rank=768] = [hidden[s], committed] @ w_block^T + b_rnn
//    Grid: (768/4 = 192, 1, 1), Block: (128, 1, 1) -> loads w_block ONCE for all 7 steps!
extern "C" __global__ __launch_bounds__(128, 4)
void mtp_markov_block_terms_f32(
    const float* __restrict__ hidden,    // [7, H]
    const float* __restrict__ committed, // [H]
    const float* __restrict__ w_block,   // [768, 2*H]
    const float* __restrict__ b_rnn,     // [768]
    float*       __restrict__ terms,     // [7, 768]
    int steps, int H, int n_out)
{
  const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int j = blockIdx.x * 4 + wid;
  if (j >= n_out) return;
  const float* wj0 = w_block + (size_t)j * (2 * H);
  const float* wj1 = wj0 + H;
  float acc_c = 0.0f;
  for (int i = lane; i < H; i += 32) acc_c = fmaf(wj1[i], committed[i], acc_c);
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) acc_c += __shfl_xor_sync(0xffffffffu, acc_c, o);
  float base_val = acc_c + b_rnn[j];

  float acc[7] = {};
  for (int i = lane; i < H; i += 32) {
    float w = wj0[i];
    #pragma unroll
    for (int s = 0; s < 7; ++s) {
      if (s < steps) acc[s] = fmaf(w, hidden[(size_t)s * H + i], acc[s]);
    }
  }
  for (int s = 0; s < steps; ++s) {
    float v = acc[s];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) terms[(size_t)s * n_out + j] = v + base_val;
  }
}

// 8. MarkovHead step Z: z[768] = terms[step] + w_step @ [state, w1[draft_ids[step]]]
//    Also zeroes state on step == 0!
//    Grid: (768/4 = 192, 1, 1), Block: (128, 1, 1) (each warp computes 1 feature of z = 3*rank!)
extern "C" __global__ __launch_bounds__(128, 4)
void mtp_markov_z_step_f32(
    float*         __restrict__ state,     // [rank=256]
    const int32_t* __restrict__ draft_ids, // [8] (reads draft_ids[step])
    const float*   __restrict__ terms,     // [7, 768]
    const half*    __restrict__ w1,        // [V, 256] FP16
    const float*   __restrict__ w_step,    // [768, 512] FP32
    float*         __restrict__ z,         // [768]
    int step, int rank)
{
  const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int j = blockIdx.x * 4 + wid;
  const int n = 3 * rank;
  if (j >= n) return;
  const int prev_id = draft_ids[step];
  const half* er = w1 + (size_t)prev_id * rank;
  const float* wj = w_step + (size_t)j * (2 * rank);
  float acc = 0.0f;
  #pragma unroll 4
  for (int i = lane; i < rank; i += 32) {
    float sv = (step == 0) ? 0.0f : state[i];
    acc = fmaf(wj[i], sv, acc);
    acc = fmaf(wj[rank + i], __half2float(er[i]), acc);
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
  if (lane == 0) z[j] = acc + terms[(size_t)step * n + j];
}

// 9. MarkovHead step Y: updates state in-place + computes y[H=2304] FP16 = hidden[step] + w_out @ tanh(z[512:768]) + b_out
//    Grid: (ceil(H/8) = 288, 1, 1), Block: (256, 1, 1) -> 8 warps = 8 features/block!
extern "C" __global__ __launch_bounds__(256, 2)
void mtp_markov_y_step_f16(
    float*       __restrict__ state,  // [rank=256]
    const float* __restrict__ z,      // [768]
    const float* __restrict__ hidden, // [7, H]
    const float* __restrict__ w_out,  // [H, 256]
    const float* __restrict__ b_out,  // [H]
    half*        __restrict__ y,      // [H] FP16
    int step, int rank, int H)
{
  __shared__ float th[256];
  const int t = threadIdx.x, wid = t >> 5, lane = t & 31;
  if (t < rank) {
    th[t] = tanhf(z[2 * rank + t]);
    if (blockIdx.x == 0) {
      float sv = (step == 0) ? 0.0f : state[t];
      float g = 1.0f / (1.0f + expf(-z[t]));
      state[t] = g * sv + (1.0f - g) * tanhf(z[rank + t]);
    }
  }
  __syncthreads();
  const int j = blockIdx.x * 8 + wid;
  if (j >= H) return;
  const float* wj = w_out + (size_t)j * rank;
  float acc = 0.0f;
  #pragma unroll 8
  for (int i = lane; i < rank; i += 32) acc = fmaf(wj[i], th[i], acc);
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
  if (lane == 0) y[j] = __float2half_rn(hidden[(size_t)step * H + j] + acc + b_out[j]);
}

// 10. Argmax over logits[V] -> store winning token id directly into draft_ids[step + 1] (zero host sync!)
//     Grid: (1, 1, 1), Block: (512, 1, 1)
extern "C" __global__ void mtp_argmax_store_i32(
    const float* __restrict__ logits,
    int32_t*     __restrict__ draft_ids,
    int step, int V)
{
  const int t = threadIdx.x;
  float bv = -1e30f; int bi = 0;
  for (int i = t; i < V; i += 512) {
    float v = logits[i];
    if (v > bv) { bv = v; bi = i; }
  }
  __shared__ float sv[16];
  __shared__ int   si[16];
  int lane = t & 31, wid = t >> 5;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    float pv = __shfl_xor_sync(0xffffffffu, bv, o);
    int   pi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (pv > bv || (pv == bv && pi < bi)) { bv = pv; bi = pi; }
  }
  if (lane == 0) { sv[wid] = bv; si[wid] = bi; }
  __syncthreads();
  if (wid == 0) {
    bv = (lane < 16) ? sv[lane] : -1e30f;
    bi = (lane < 16) ? si[lane] : 0;
    #pragma unroll
    for (int o = 8; o > 0; o >>= 1) {
      float pv = __shfl_xor_sync(0xffffffffu, bv, o);
      int   pi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (pv > bv || (pv == bv && pi < bi)) { bv = pv; bi = pi; }
    }
    if (lane == 0) draft_ids[step + 1] = bi;
  }
}

// 11. Lossless Dynamic SparseHead GEMV + Argmax (FP16 columns [N_sp, H] + token ids cols[N_sp])!
//     Phase 1: Grid: (ceil(N_sp / 32), 1, 1), Block: (128, 1, 1) -> 4 warps/block, each warp computes 8 cols -> outputs block winner!
//     Wait: even simpler & 420 GB/s: 1 warp per col (4 cols/block -> N_sp/4 blocks = 2048 blocks for N_sp=8192) OR
//     2 warps per block = 8 cols/block -> 1024 blocks for N_sp=8192! Let's use 4 warps/block, each warp handles 4 cols (16 cols/block -> 512 blocks for 8192)!
extern "C" __global__ __launch_bounds__(128, 4)
void mtp_sparse_head_p1_f16(
    const half*    __restrict__ y,       // [H=2304]
    const half*    __restrict__ w_sp,    // [N_sp, H]
    const int32_t* __restrict__ cols,    // [N_sp]
    float*         __restrict__ blk_val, // [gridDim.x]
    int32_t*       __restrict__ blk_id,  // [gridDim.x]
    int N_sp, int H)
{
  __shared__ half sh_y[2304];
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int n_u4 = H >> 3; // 288 uint4s
  const uint4* yu4 = reinterpret_cast<const uint4*>(y);
  uint4* syu4 = reinterpret_cast<uint4*>(sh_y);
  for (int i = tid; i < n_u4; i += 128) syu4[i] = yu4[i];
  __syncthreads();

  float bv = -1e30f; int bi = 0;
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    int c = blockIdx.x * 16 + wid * 4 + r;
    if (c < N_sp) {
      const uint4* wu = reinterpret_cast<const uint4*>(w_sp + (size_t)c * H);
      float dot = 0.0f;
      for (int i = lane; i < n_u4; i += 32) {
        uint4 wv = __ldg(&wu[i]);
        uint4 yv = syu4[i];
        const half2* wh = reinterpret_cast<const half2*>(&wv);
        const half2* yh = reinterpret_cast<const half2*>(&yv);
        dot = fmaf(__half2float(__low2half(wh[0])), __half2float(__low2half(yh[0])),
              fmaf(__half2float(__high2half(wh[0])), __half2float(__high2half(yh[0])),
              fmaf(__half2float(__low2half(wh[1])), __half2float(__low2half(yh[1])),
              fmaf(__half2float(__high2half(wh[1])), __half2float(__high2half(yh[1])),
              fmaf(__half2float(__low2half(wh[2])), __half2float(__low2half(yh[2])),
              fmaf(__half2float(__high2half(wh[2])), __half2float(__high2half(yh[2])),
              fmaf(__half2float(__low2half(wh[3])), __half2float(__low2half(yh[3])),
              fmaf(__half2float(__high2half(wh[3])), __half2float(__high2half(yh[3])), dot))))))));
      }
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
      if (lane == 0 && dot > bv) { bv = dot; bi = cols[c]; }
    }
  }
  __shared__ float sv[4];
  __shared__ int   si[4];
  if (lane == 0) { sv[wid] = bv; si[wid] = bi; }
  __syncthreads();
  if (tid == 0) {
    float fv = sv[0]; int fi = si[0];
    for (int w = 1; w < 4; ++w) if (sv[w] > fv) { fv = sv[w]; fi = si[w]; }
    blk_val[blockIdx.x] = fv; blk_id[blockIdx.x] = fi;
  }
}

extern "C" __global__ void mtp_sparse_head_p2_store(
    const float*   __restrict__ blk_val,
    const int32_t* __restrict__ blk_id,
    int32_t*       __restrict__ draft_ids,
    int step, int n_blks)
{
  const int t = threadIdx.x;
  float bv = -1e30f; int bi = 0;
  for (int i = t; i < n_blks; i += blockDim.x) {
    float v = blk_val[i];
    if (v > bv) { bv = v; bi = blk_id[i]; }
  }
  __shared__ float sv[8];
  __shared__ int   si[8];
  int lane = t & 31, wid = t >> 5;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    float pv = __shfl_xor_sync(0xffffffffu, bv, o);
    int   pi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (pv > bv) { bv = pv; bi = pi; }
  }
  if (lane == 0) { sv[wid] = bv; si[wid] = bi; }
  __syncthreads();
  if (wid == 0) {
    bv = (lane < 8) ? sv[lane] : -1e30f;
    bi = (lane < 8) ? si[lane] : 0;
    #pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      float pv = __shfl_xor_sync(0xffffffffu, bv, o);
      int   pi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (pv > bv) { bv = pv; bi = pi; }
    }
    if (lane == 0) draft_ids[step + 1] = bi;
  }
}
