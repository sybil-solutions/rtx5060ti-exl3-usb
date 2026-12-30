#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>
#include "/home/ser/exllamav3/exllamav3/exllamav3_ext/cache/lmq.cuh"

// ============================================================
// INKLING-2-MINI (LOOPED MoE + AttnResidual + CausalConv +
// RelativeBias + SinkProj + SoftcapSwiGLU + Paged H32-LMCubic KV)
// ALL KERNELS FOR BLACKWELL sm_120 (CUDA-GRAPH COMPATIBLE!)
// ============================================================

__device__ __forceinline__ float block_sum_256(float v, float* smem) {
  int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  if (lane == 0) smem[wid] = v;
  __syncthreads();
  if (wid == 0) {
    v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) smem[0] = v;
  }
  __syncthreads();
  return smem[0];
}

// 1. Expand embed[M, H] (f32) -> RMSNorm(embed_norm) -> stack[M, 7, H] (slot 0 = normed, slots 1..6 = 0)
extern "C" __global__ void inkling_expand_embed_f32(
    const float* __restrict__ emb,
    const float* __restrict__ norm_w,
    float* __restrict__ stack,
    int H, int slots, float eps)
{
  int m = blockIdx.x;
  const float* er = emb + (size_t)m * H;
  float* st = stack + (size_t)m * slots * H;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < H; i += blockDim.x) { float v = er[i]; ss = fmaf(v, v, ss); }
  __shared__ float sm[16];
  float inv = rsqrtf(block_sum_256(ss, sm) / (float)H + eps);
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    st[i] = er[i] * inv * norm_w[i];
    for (int s = 1; s < slots; ++s) st[(size_t)s * H + i] = 0.0f;
  }
}

// 2. Loop restart at core_start=6 on pass > 0 (max_blocks=4, loop_entry_block=1, loop_num_blocks=2):
//    stack[1]=B0 (embed_norm), stack[2]=B1 (H_after_L5 = prelude), stack[3]=B2 (H_after_L11), stack[0]=cur (H_after_L17)
//    -> bank[0] = stack[5] = stack[3] (B2), bank_last = stack[6] = stack[0] (H_after_L17), cur = stack[0] = stack[2] (B1)
extern "C" __global__ void inkling_loop_restart_f32(
    float* __restrict__ stack, int H, int slots)
{
  int m = blockIdx.x;
  float* st = stack + (size_t)m * slots * H;
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    float s0 = st[0 * H + i];
    float s2 = st[2 * H + i];
    float s3 = st[3 * H + i];
    st[5 * H + i] = s3;
    st[6 * H + i] = s0;
    st[0 * H + i] = s2;
  }
}

// 3. AttnResidual mix + optional MessageGate (later_pass) + role RMSNorm -> FP16 [n_roles, M, H]
//    Grid: (M, n_roles, 1), Block: (256, 1, 1)
//    Note: H = 2304 -> 9 elements per thread (fits cleanly in registers!)
extern "C" __global__ void inkling_attn_res_mix_f16(
    const float* __restrict__ stack,     // [M, 7, H]
    const float* __restrict__ q0,        // [n_q0, H] or NULL (layer 0!)
    const float* __restrict__ q1,        // [n_roles, H] or NULL (msg queries when later_pass)
    const float* __restrict__ nw,        // [n_w, H]
    const half*  __restrict__ g_down,    // [n_roles, 64, 2*H] or NULL
    const half*  __restrict__ g_forget,  // [n_roles, H, 64]   or NULL
    const half*  __restrict__ g_gain,    // [n_roles, H, 64]   or NULL
    half*        __restrict__ out,       // [n_roles, M, H]
    int M, int slots, int H, int num_blocks, int n_q0, int n_w, int later_pass, float eps)
{
  const int m = blockIdx.x;
  const int r = blockIdx.y;
  const int t = threadIdx.x;
  const float* st = stack + (size_t)m * slots * H;
  __shared__ float sm[16];
  __shared__ float sh_w[6];
  __shared__ float sh_inv[6];
  __shared__ float sh_d[64];

  // Store 9 elements of y_r per thread in registers (256 * 9 = 2304!)
  float yr[9];
  const int n_src = num_blocks + 1; // slots: [1..num_blocks, 0]

  if (q0 == nullptr) {
    #pragma unroll
    for (int k = 0; k < 9; ++k) yr[k] = st[k * 256 + t];
  } else {
    int qi = (r < n_q0) ? r : (n_q0 - 1);
    const float* qr = q0 + (size_t)qi * H;
    float qv[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) qv[k] = qr[k * 256 + t];

    for (int s = 0; s < n_src; ++s) {
      int sl = (s < num_blocks) ? (1 + s) : 0;
      const float* sp = st + (size_t)sl * H;
      float ss = 0.0f, dq = 0.0f;
      #pragma unroll
      for (int k = 0; k < 9; ++k) {
        float v = sp[k * 256 + t];
        ss = fmaf(v, v, ss);
        dq = fmaf(v, qv[k], dq);
      }
      float inv = rsqrtf(block_sum_256(ss, sm) / (float)H + eps);
      float dot = block_sum_256(dq, sm);
      if (t == 0) {
        sh_inv[s] = inv;
        sh_w[s] = dot * inv * rsqrtf((float)H);
      }
      __syncthreads();
    }
    if (t == 0) {
      float mx = sh_w[0];
      for (int s = 1; s < n_src; ++s) mx = fmaxf(mx, sh_w[s]);
      float smw = 0.0f;
      for (int s = 0; s < n_src; ++s) { sh_w[s] = expf(sh_w[s] - mx); smw += sh_w[s]; }
      float inv_sm = 1.0f / smw;
      for (int s = 0; s < n_src; ++s) sh_w[s] *= inv_sm * sh_inv[s];
    }
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < 9; ++k) yr[k] = 0.0f;
    for (int s = 0; s < n_src; ++s) {
      int sl = (s < num_blocks) ? (1 + s) : 0;
      const float* sp = st + (size_t)sl * H;
      float w = sh_w[s];
      #pragma unroll
      for (int k = 0; k < 9; ++k) yr[k] = fmaf(w, sp[k * 256 + t], yr[k]);
    }
  }

  // Optional MessageGate on later loop passes (passes 1 & 2)
  if (later_pass && q1 != nullptr) {
    const float* mq = q1 + (size_t)r * H;
    float mqv[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) mqv[k] = mq[k * 256 + t];

    for (int s = 0; s < 2; ++s) {
      const float* sp = st + (size_t)(5 + s) * H;
      float ss = 0.0f, dq = 0.0f;
      #pragma unroll
      for (int k = 0; k < 9; ++k) {
        float v = sp[k * 256 + t];
        ss = fmaf(v, v, ss);
        dq = fmaf(v, mqv[k], dq);
      }
      float inv = rsqrtf(block_sum_256(ss, sm) / (float)H + eps);
      float dot = block_sum_256(dq, sm);
      if (t == 0) {
        sh_inv[s] = inv;
        sh_w[s] = dot * inv * rsqrtf((float)H);
      }
      __syncthreads();
    }
    if (t == 0) {
      float mx = fmaxf(sh_w[0], sh_w[1]);
      float e0 = expf(sh_w[0] - mx), e1 = expf(sh_w[1] - mx);
      float is = 1.0f / (e0 + e1);
      sh_w[0] = e0 * is * sh_inv[0];
      sh_w[1] = e1 * is * sh_inv[1];
    }
    __syncthreads();
    float msg[9];
    const float* p0 = st + 5 * H;
    const float* p1 = st + 6 * H;
    float w0 = sh_w[0], w1 = sh_w[1];
    float ss_y = 0.0f, ss_m = 0.0f;
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
      msg[k] = fmaf(w0, p0[k * 256 + t], w1 * p1[k * 256 + t]);
      ss_y = fmaf(yr[k], yr[k], ss_y);
      ss_m = fmaf(msg[k], msg[k], ss_m);
    }
    float inv_y = rsqrtf(block_sum_256(ss_y, sm) / (float)H + eps);
    float inv_m = rsqrtf(block_sum_256(ss_m, sm) / (float)H + eps);

    // Stage normed yr and msg in shared memory? 2304*2*4 = 18KB, or compute d[64] directly via warp reductions!
    // 8 warps * 8 rows = 64 rows! Actually each warp handles 8 rows of down[64, 2*H] if we stage half[2*H] (9KB)!
    __shared__ half sh_cat[4608];
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
      sh_cat[k * 256 + t]     = __float2half_rn(yr[k] * inv_y);
      sh_cat[H + k * 256 + t] = __float2half_rn(msg[k] * inv_m);
    }
    __syncthreads();

    const half* dw = g_down + (size_t)r * 64 * (2 * H);
    int wid = t >> 5, lane = t & 31;
    for (int row = wid; row < 64; row += 8) {
      const half2* wr = reinterpret_cast<const half2*>(dw + (size_t)row * (2 * H));
      const half2* cr = reinterpret_cast<const half2*>(sh_cat);
      float acc = 0.0f;
      for (int j = lane; j < H; j += 32) {
        half2 a = wr[j], b = cr[j];
        acc = fmaf(__half2float(__low2half(a)), __half2float(__low2half(b)), acc);
        acc = fmaf(__half2float(__high2half(a)), __half2float(__high2half(b)), acc);
      }
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
      if (lane == 0) sh_d[row] = acc;
    }
    __syncthreads();

    const half* fw = g_forget + (size_t)r * H * 64;
    const half* gw = g_gain   + (size_t)r * H * 64;
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
      int ch = k * 256 + t;
      const half2* frow = reinterpret_cast<const half2*>(fw + (size_t)ch * 64);
      const half2* grow = reinterpret_cast<const half2*>(gw + (size_t)ch * 64);
      float fd = 0.0f, gd = 0.0f;
      #pragma unroll
      for (int j = 0; j < 32; ++j) {
        half2 fh = frow[j], gh = grow[j];
        float d0 = sh_d[j * 2], d1 = sh_d[j * 2 + 1];
        fd = fmaf(__half2float(__low2half(fh)), d0, fmaf(__half2float(__high2half(fh)), d1, fd));
        gd = fmaf(__half2float(__low2half(gh)), d0, fmaf(__half2float(__high2half(gh)), d1, gd));
      }
      float fv = tanhf(fd), gv = tanhf(gd);
      yr[k] = fmaf(1.0f - fv, yr[k], gv * msg[k]);
    }
  }

  // Apply role RMSNorm -> FP16
  float ss_o = 0.0f;
  #pragma unroll
  for (int k = 0; k < 9; ++k) ss_o = fmaf(yr[k], yr[k], ss_o);
  float inv_o = rsqrtf(block_sum_256(ss_o, sm) / (float)H + eps);
  int wi = (r < n_w) ? r : (n_w - 1);
  const float* nwr = nw + (size_t)wi * H;
  half* orow = out + ((size_t)r * M + m) * H;
  #pragma unroll
  for (int k = 0; k < 9; ++k) {
    int ch = k * 256 + t;
    orow[ch] = __float2half_rn(yr[k] * inv_o * nwr[ch]);
  }
}

// 3b. Final AttnResidual collapse (num_blocks=4 + slot 0 = 5 sources) + final model.llm.norm -> FP16 [1, H]
extern "C" __global__ void inkling_final_collapse_norm_f16(
    const float* __restrict__ stack,   // [M, 7, H]
    const float* __restrict__ q_out,   // [H]
    const float* __restrict__ norm_w,  // [H]
    half*        __restrict__ out,     // [H] (for last row M-1)
    int m_row, int slots, int H, float eps)
{
  const int t = threadIdx.x;
  const float* st = stack + (size_t)m_row * slots * H;
  __shared__ float sm[16], sh_w[6], sh_inv[6];
  float qv[9];
  #pragma unroll
  for (int k = 0; k < 9; ++k) qv[k] = q_out[k * 256 + t];

  for (int s = 0; s < 5; ++s) {
    int sl = (s < 4) ? (1 + s) : 0;
    const float* sp = st + (size_t)sl * H;
    float ss = 0.0f, dq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 9; ++k) { float v = sp[k * 256 + t]; ss = fmaf(v, v, ss); dq = fmaf(v, qv[k], dq); }
    float inv = rsqrtf(block_sum_256(ss, sm) / (float)H + eps);
    float dot = block_sum_256(dq, sm);
    if (t == 0) { sh_inv[s] = inv; sh_w[s] = dot * inv * rsqrtf((float)H); }
    __syncthreads();
  }
  if (t == 0) {
    float mx = sh_w[0]; for (int s = 1; s < 5; ++s) mx = fmaxf(mx, sh_w[s]);
    float smw = 0.0f; for (int s = 0; s < 5; ++s) { sh_w[s] = expf(sh_w[s] - mx); smw += sh_w[s]; }
    float is = 1.0f / smw; for (int s = 0; s < 5; ++s) sh_w[s] *= is * sh_inv[s];
  }
  __syncthreads();
  float yr[9] = {};
  for (int s = 0; s < 5; ++s) {
    int sl = (s < 4) ? (1 + s) : 0;
    const float* sp = st + (size_t)sl * H;
    float w = sh_w[s];
    #pragma unroll
    for (int k = 0; k < 9; ++k) yr[k] = fmaf(w, sp[k * 256 + t], yr[k]);
  }
  float ss_o = 0.0f;
  #pragma unroll
  for (int k = 0; k < 9; ++k) ss_o = fmaf(yr[k], yr[k], ss_o);
  float inv_o = rsqrtf(block_sum_256(ss_o, sm) / (float)H + eps);
  #pragma unroll
  for (int k = 0; k < 9; ++k) {
    int ch = k * 256 + t;
    out[ch] = __float2half_rn(yr[k] * inv_o * norm_w[ch]);
  }
}

// 4. Dynamic CausalConv tap projection: dyn_in[M, 2304] (f16) @ dyn_proj[32, 2304]^T (f32) -> dyn_taps[M, 32] (f32)
//    Grid: (32, M, 1), Block: (256, 1, 1)
extern "C" __global__ void inkling_dyn_taps_f32(
    const half*  __restrict__ dyn_in,
    const float* __restrict__ dyn_proj,
    float*       __restrict__ dyn_taps,
    int H)
{
  int row = blockIdx.x, m = blockIdx.y;
  const half* x = dyn_in + (size_t)m * H;
  const float* w = dyn_proj + (size_t)row * H;
  float acc = 0.0f;
  for (int i = threadIdx.x; i < H; i += blockDim.x) acc = fmaf(__half2float(x[i]), w[i], acc);
  __shared__ float sm[16];
  float tot = block_sum_256(acc, sm);
  if (threadIdx.x == 0) dyn_taps[(size_t)m * 32 + row] = tot;
}

// 5. CausalConv (k=4) on FP16 K/V [M, C=1024] with in-place rolling tail[3, C] (FP16) + optional dyn_taps[M, 8, 4]
//    Grid: (C/256, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void inkling_causal_conv_f16(
    const half*  __restrict__ x,
    half*        __restrict__ tail,       // [3, C] (tail[0] = oldest t-3, tail[1] = t-2, tail[2] = t-1)
    const float* __restrict__ w_static,   // [C, 4] (w[c,0]=t-3 .. w[c,3]=current, scale & +scale folded!)
    const float* __restrict__ dyn_taps,   // [M, 8, 4] or NULL (dyn[..., 0]=current .. dyn[..., 3]=t-3!)
    half*        __restrict__ out,        // [M, C] (can alias x? NO, pass separate or read first -> separate out safe!)
    int M, int C, int head_dim)
{
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  int h = c / head_dim;
  float t0 = __half2float(tail[0 * C + c]);
  float t1 = __half2float(tail[1 * C + c]);
  float t2 = __half2float(tail[2 * C + c]);
  float w0 = w_static[c * 4 + 0];
  float w1 = w_static[c * 4 + 1];
  float w2 = w_static[c * 4 + 2];
  float w3 = w_static[c * 4 + 3];
  for (int m = 0; m < M; ++m) {
    float cur = __half2float(x[(size_t)m * C + c]);
    float y;
    if (dyn_taps != nullptr) {
      const float* dt = dyn_taps + ((size_t)m * 8 + h) * 4;
      y = (w0 + dt[3]) * t0 + (w1 + dt[2]) * t1 + (w2 + dt[1]) * t2 + (w3 + dt[0]) * cur;
    } else {
      y = w0 * t0 + w1 * t1 + w2 * t2 + w3 * cur;
    }
    out[(size_t)m * C + c] = __float2half_rn(y);
    t0 = t1; t1 = t2; t2 = cur;
  }
  tail[0 * C + c] = __float2half_rn(t0);
  tail[1 * C + c] = __float2half_rn(t1);
  tail[2 * C + c] = __float2half_rn(t2);
}

// 6. Sublayer output CausalConv (k=4, static) on FP32 y[M, H=2304] + push_block / residual add into stack[M, 7, H]!
//    Grid: (H/256, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void inkling_causal_conv_apply_f32(
    const float* __restrict__ y,
    float*       __restrict__ tail,      // [3, H] FP32
    const float* __restrict__ w_static,  // [H, 4] FP32 (scale & +scale folded!)
    float*       __restrict__ stack,     // [M, 7, H] FP32
    int M, int H, int slots, int push_slot)
{
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= H) return;
  float t0 = tail[0 * H + c];
  float t1 = tail[1 * H + c];
  float t2 = tail[2 * H + c];
  float w0 = w_static[c * 4 + 0];
  float w1 = w_static[c * 4 + 1];
  float w2 = w_static[c * 4 + 2];
  float w3 = w_static[c * 4 + 3];
  for (int m = 0; m < M; ++m) {
    float cur = y[(size_t)m * H + c];
    float cv = w0 * t0 + w1 * t1 + w2 * t2 + w3 * cur;
    float* st = stack + (size_t)m * slots * H;
    if (push_slot >= 0) {
      st[(size_t)push_slot * H + c] = st[c];
      st[c] = cv;
    } else {
      st[c] += cv;
    }
    t0 = t1; t1 = t2; t2 = cur;
  }
  tail[0 * H + c] = t0;
  tail[1 * H + c] = t1;
  tail[2 * H + c] = t2;
}

// 7. HeadClip (Q/K/Rel) + optional scale + optional log-position scale (reads pos0 = d_state[0])
//    Grid: (heads, M, 1), Block: (128, 1, 1) -> handles dim=128 or dim=16!
extern "C" __global__ void inkling_head_clip_ind_f16(
    half*          __restrict__ x,        // [M, heads, dim]
    const float*   __restrict__ scale,    // [heads, dim] or NULL
    const int32_t* __restrict__ d_state,  // pos0 = d_state[0]
    int heads, int dim, float threshold, float log_alpha, float log_floor)
{
  int h = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
  half* row = x + ((size_t)m * heads + h) * dim;
  float v = 0.0f;
  if (tid < dim) {
    v = __half2float(row[tid]);
    if (scale != nullptr) v *= scale[(size_t)h * dim + tid];
  }
  float ss = v * v;
  __shared__ float sm[4];
  int lane = tid & 31, wid = tid >> 5;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if (lane == 0) sm[wid] = ss;
  __syncthreads();
  float tot = sm[0] + sm[1] + sm[2] + sm[3];
  float norm = sqrtf(tot);
  float mult = fminf(1.0f, threshold / (norm + 1e-6f));
  if (log_alpha > 0.0f) {
    float pos1 = (float)(d_state[0] + m + 1);
    float ratio = fmaxf(1.0f, pos1 / log_floor);
    mult *= (1.0f + log_alpha * logf(ratio));
  }
  if (tid < dim) row[tid] = __float2half_rn(v * mult);
}

// 8. Unweighted V RMSNorm per head [M, 8, 128]
//    Grid: (8, M, 1), Block: (128, 1, 1)
extern "C" __global__ void inkling_v_rmsnorm_f16(half* __restrict__ v, int heads, float eps) {
  int h = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
  half* row = v + ((size_t)m * heads + h) * 128;
  float x = __half2float(row[tid]);
  float ss = x * x;
  __shared__ float sm[4];
  int lane = tid & 31, wid = tid >> 5;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if (lane == 0) sm[wid] = ss;
  __syncthreads();
  float inv = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.0f / 128.0f) + eps);
  row[tid] = __float2half_rn(x * inv);
}

// 9. Sink projection: x[M, 2304] (f16) @ w[24, 2304]^T (f16) -> sinks[M, 24] (f32)
//    Grid: (24, M, 1), Block: (256, 1, 1)
extern "C" __global__ void inkling_sink_proj_f32(
    const half* __restrict__ x,
    const half* __restrict__ w,
    float*      __restrict__ out,
    int H)
{
  int h = blockIdx.x, m = blockIdx.y;
  const half* xr = x + (size_t)m * H;
  const half* wr = w + (size_t)h * H;
  float acc = 0.0f;
  for (int i = threadIdx.x; i < H; i += blockDim.x) acc = fmaf(__half2float(xr[i]), __half2float(wr[i]), acc);
  __shared__ float sm[16];
  float tot = block_sum_256(acc, sm);
  if (threadIdx.x == 0) out[(size_t)m * 24 + h] = tot;
}

// 10. RelativeBias table eval: r_states[M, 24, 16] (f16) @ bank[16, 1024] (f16) -> rel_table[M, 24, 1024] (f16)
//     Grid: (24, M, 1), Block: (256, 1, 1)
extern "C" __global__ void inkling_rel_bias_eval_f16(
    const half* __restrict__ r_states,
    const half* __restrict__ bank,      // [16, 1024] row-major
    half*       __restrict__ rel_table, // [M, 24, 1024]
    int num_heads, int extent)
{
  int h = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
  __shared__ float sh_r[16];
  if (tid < 16) sh_r[tid] = __half2float(r_states[((size_t)m * num_heads + h) * 16 + tid]);
  __syncthreads();
  half* out = rel_table + ((size_t)m * num_heads + h) * extent;
  for (int dist = tid; dist < extent; dist += blockDim.x) {
    float acc = 0.0f;
    #pragma unroll
    for (int d = 0; d < 16; ++d) acc = fmaf(sh_r[d], __half2float(bank[(size_t)d * extent + dist]), acc);
    out[dist] = __float2half_rn(acc);
  }
}

// 11. MoE dots router: x[M, 2304] @ gate_w[128, 2304]^T -> sigmoid + bias -> top-8 ids & scaled weights!
//     Grid: (M, 1, 1), Block: (128, 1, 1) (1 thread per expert? No, 128 threads: first stage 1 thread/expert dot or warp-cooperative!)
//     Even faster: Grid: (M, 1, 1), Block: (128, 1, 1) with x staged in smem (4.6 KB)! Each thread dots 1 expert row!
extern "C" __global__ void inkling_router_dots_top8(
    const half* __restrict__ x,        // [M, H]
    const half* __restrict__ gate_w,   // [128, H]
    const half* __restrict__ gate_b,   // [128]
    int32_t*    __restrict__ topk_ids, // [M, 8]
    float*      __restrict__ topk_w,   // [M, 8]
    int H, float route_scale)
{
  int m = blockIdx.x, e = threadIdx.x;
  __shared__ half sh_x[2304];
  const half* xr = x + (size_t)m * H;
  for (int i = e; i < H; i += 128) sh_x[i] = xr[i];
  __syncthreads();

  const half2* wr = reinterpret_cast<const half2*>(gate_w + (size_t)e * H);
  const half2* x2 = reinterpret_cast<const half2*>(sh_x);
  float dot = 0.0f;
  for (int i = 0; i < H / 2; ++i) {
    half2 wv = wr[i], xv = x2[i];
    dot = fmaf(__half2float(__low2half(wv)), __half2float(__low2half(xv)), dot);
    dot = fmaf(__half2float(__high2half(wv)), __half2float(__high2half(xv)), dot);
  }
  float sig = 1.0f / (1.0f + expf(-dot));
  float key = sig + __half2float(gate_b[e]);

  __shared__ float sh_key[128];
  __shared__ float sh_sig[128];
  sh_key[e] = key;
  sh_sig[e] = sig;
  __syncthreads();

  // Single thread picks exact top-8 (128 * 8 = 1024 comparisons = < 1 us!)
  if (e == 0) {
    int ids[8];
    float ws[8];
    float wsum = 0.0f;
    for (int k = 0; k < 8; ++k) {
      float best_k = -1e30f;
      int best_i = 0;
      for (int i = 0; i < 128; ++i) {
        if (sh_key[i] > best_k) { best_k = sh_key[i]; best_i = i; }
      }
      ids[k] = best_i;
      ws[k] = sh_sig[best_i];
      wsum += ws[k];
      sh_key[best_i] = -1e30f;
    }
    float scale = route_scale / (wsum + 1e-20f);
    for (int k = 0; k < 8; ++k) {
      topk_ids[m * 8 + k] = ids[k];
      topk_w[m * 8 + k] = ws[k] * scale;
    }
  }
}

// 12. Softcap SwiGLU: softcap(g, 4.0) * sigmoid(g) * softcap(u, 25.0)
extern "C" __global__ void inkling_softcap_swiglu_f16(
    const half* __restrict__ g, const half* __restrict__ u, half* __restrict__ out,
    int n, float lim_g, float lim_u)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float gv = __half2float(g[i]);
  float uv = __half2float(u[i]);
  float sg = lim_g * tanhf(gv / lim_g);
  float su = lim_u * tanhf(uv / lim_u);
  float sig = 1.0f / (1.0f + expf(-gv));
  out[i] = __float2half_rn(sg * sig * su);
}

// 13. Weighted sum of 8 routed expert FP32 outputs: [M, 8, H] -> [M, H]
extern "C" __global__ void inkling_moe_weighted_sum_f32(
    const float* __restrict__ exp_out,
    const float* __restrict__ topk_w,
    float*       __restrict__ out,
    int H)
{
  int m = blockIdx.y;
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= H) return;
  const float* base = exp_out + (size_t)m * 8 * H + c;
  const float* w = topk_w + (size_t)m * 8;
  float acc = 0.0f;
  #pragma unroll
  for (int k = 0; k < 8; ++k) acc = fmaf(w[k], base[(size_t)k * H], acc);
  out[(size_t)m * H + c] = acc;
}

// 14. Fast 4-warp-per-head SWA Attention with RelativeBias + SinkLogit + Sigmoid Gate!
//     window=1024, Q=24, KV=8 (GQA=3), D=128!
//     Grid: (24, M, 1), Block: (128, 1, 1) -> 4 warps split the <=1024 window and reduce in smem!
extern "C" __global__ void inkling_swa_attn_rel_sink_ind_f16(
    const half*    __restrict__ q_in,
    const half*    __restrict__ g_in,
    const half*    __restrict__ k_ring,
    const half*    __restrict__ v_ring,
    const half*    __restrict__ rel_table,   // [M, 24, 1024]
    const float*   __restrict__ sink_logits, // [M, 24]
    half*          __restrict__ out,
    const int32_t* __restrict__ d_state,
    int num_q_heads, int num_kv_heads, int window, float sm_scale)
{
  const int qh = blockIdx.x;
  const int m = blockIdx.y;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int gqa = num_q_heads / num_kv_heads;
  const int kvh = qh / gqa;
  const int cur_pos = d_state[0] + m;
  const int start_p = max(0, cur_pos - window + 1);
  const int ntok = cur_pos - start_p + 1;

  const half* qp = q_in + ((size_t)m * num_q_heads + qh) * 128 + lane * 4;
  float q0 = __half2float(qp[0]) * sm_scale;
  float q1 = __half2float(qp[1]) * sm_scale;
  float q2 = __half2float(qp[2]) * sm_scale;
  float q3 = __half2float(qp[3]) * sm_scale;

  const half* rel_row = rel_table + ((size_t)m * num_q_heads + qh) * window;
  const int kv_stride = num_kv_heads * 128;

  float m_max = -1e30f, l_sum = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

  // Each of the 4 warps processes every 4th token in [start_p .. cur_pos]
  for (int t = wid; t < ntok; t += 4) {
    int p = start_p + t;
    int dist = cur_pos - p;
    int slot = p % window;
    const half2* kp = (const half2*)(k_ring + (size_t)slot * kv_stride + kvh * 128);
    half2 k01 = kp[lane * 2], k23 = kp[lane * 2 + 1];
    float dot = fmaf(q0, __half2float(__low2half(k01)),
                fmaf(q1, __half2float(__high2half(k01)),
                fmaf(q2, __half2float(__low2half(k23)),
                     q3 * __half2float(__high2half(k23)))));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
    dot += __half2float(rel_row[dist]);

    float m_new = fmaxf(m_max, dot);
    float alpha = expf(m_max - m_new);
    float pv = expf(dot - m_new);
    l_sum = fmaf(l_sum, alpha, pv);
    m_max = m_new;

    const half2* vp = (const half2*)(v_ring + (size_t)slot * kv_stride + kvh * 128);
    half2 v01 = vp[lane * 2], v23 = vp[lane * 2 + 1];
    o0 = fmaf(o0, alpha, pv * __half2float(__low2half(v01)));
    o1 = fmaf(o1, alpha, pv * __half2float(__high2half(v01)));
    o2 = fmaf(o2, alpha, pv * __half2float(__low2half(v23)));
    o3 = fmaf(o3, alpha, pv * __half2float(__high2half(v23)));
  }

  __shared__ float sm_m[4], sm_l[4];
  __shared__ float sm_o[4][128];
  if (lane == 0) { sm_m[wid] = m_max; sm_l[wid] = l_sum; }
  sm_o[wid][lane * 4 + 0] = o0; sm_o[wid][lane * 4 + 1] = o1;
  sm_o[wid][lane * 4 + 2] = o2; sm_o[wid][lane * 4 + 3] = o3;
  __syncthreads();

  if (wid == 0) {
    float sk = sink_logits[(size_t)m * num_q_heads + qh];
    float m_all = sk;
    for (int w = 0; w < 4; ++w) m_all = fmaxf(m_all, sm_m[w]);
    float l_all = expf(sk - m_all);
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    for (int w = 0; w < 4; ++w) {
      if (sm_l[w] > 0.0f) {
        float sc = expf(sm_m[w] - m_all);
        l_all = fmaf(sm_l[w], sc, l_all);
        r0 = fmaf(sm_o[w][lane * 4 + 0], sc, r0);
        r1 = fmaf(sm_o[w][lane * 4 + 1], sc, r1);
        r2 = fmaf(sm_o[w][lane * 4 + 2], sc, r2);
        r3 = fmaf(sm_o[w][lane * 4 + 3], sc, r3);
      }
    }
    float inv_l = 1.0f / l_all;
    r0 *= inv_l; r1 *= inv_l; r2 *= inv_l; r3 *= inv_l;
    const half* gp = g_in + ((size_t)m * num_q_heads + qh) * 128 + lane * 4;
    auto sig = [](float x) { return 1.0f / (1.0f + expf(-x)); };
    r0 *= sig(__half2float(gp[0])); r1 *= sig(__half2float(gp[1]));
    r2 *= sig(__half2float(gp[2])); r3 *= sig(__half2float(gp[3]));
    half* op = out + ((size_t)m * num_q_heads + qh) * 128 + lane * 4;
    op[0] = __float2half_rn(r0); op[1] = __float2half_rn(r1);
    op[2] = __float2half_rn(r2); op[3] = __float2half_rn(r3);
  }
}

// ============================================================
// 15. INKLING-2-MINI COALESCED 32-TOKEN PAGED HADAMARD-SPACE
//     QUANTIZED KV CACHE + BLACKWELL TENSOR-CORE FLASHDECODING
//     WITH RELATIVE BIAS (nearest 1024 keys) + SINK LOGIT!
// ============================================================
__device__ __forceinline__ void had4_reg(float& v0, float& v1, float& v2, float& v3) {
  float s0 = v0 + v1, d0 = v0 - v1;
  float s1 = v2 + v3, d1 = v2 - v3;
  v0 = s0 + s1; v1 = d0 + d1; v2 = s0 - s1; v3 = d0 - d1;
}
__device__ __forceinline__ void had8_sub(float& v0, float& v1, float& v2, float& v3, int lane) {
  #pragma unroll
  for (int i = 1; i < 8; i <<= 1) {
    float o0 = __shfl_xor_sync(0xffffffffu, v0, i), o1 = __shfl_xor_sync(0xffffffffu, v1, i);
    float o2 = __shfl_xor_sync(0xffffffffu, v2, i), o3 = __shfl_xor_sync(0xffffffffu, v3, i);
    float sgn = (lane & i) ? -1.0f : 1.0f;
    v0 = fmaf(v0, sgn, o0); v1 = fmaf(v1, sgn, o1); v2 = fmaf(v2, sgn, o2); v3 = fmaf(v3, sgn, o3);
  }
}
__device__ __forceinline__ void had32_128(float& v0, float& v1, float& v2, float& v3, int lane) {
  constexpr float r32 = 0.17677669529663688110f;
  had4_reg(v0, v1, v2, v3); had8_sub(v0, v1, v2, v3, lane);
  v0 *= r32; v1 *= r32; v2 *= r32; v3 *= r32;
}
__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
template <int BITS> __device__ __forceinline__ constexpr size_t page_bytes() {
  if constexpr (BITS == 16) return 32 * 128 * 2;
  else return 32 * 4 * BITS * 4 + 32 * 4 * 2;
}
template <int BITS> __device__ __forceinline__ float decode_level(int q, float compand_a) {
  constexpr float inv_n = 1.0f / (float)(1 << BITS);
  float t = fmaf(2.0f * q + 1.0f, inv_n, -1.0f);
  return (compand_a > 0.0f) ? (t * fmaf(t * t, 1.0f - compand_a, compand_a)) : t;
}
template <int BITS> struct RawSubgroup { uint32_t w[1]; half sc; };
template <> struct RawSubgroup<2>  { uint2 d; half sc; };
template <> struct RawSubgroup<3>  { uint32_t w0, w1, w2; half sc; };
template <> struct RawSubgroup<4>  { uint4 d; half sc; };
template <> struct RawSubgroup<8>  { uint4 d0, d1; half sc; };
template <> struct RawSubgroup<16> { uint4 d0, d1, d2, d3; };

template <int BITS>
__device__ __forceinline__ RawSubgroup<BITS> load_subgroup_reg(const uint8_t* __restrict__ pg_ptr, int tid) {
  RawSubgroup<BITS> r;
  if constexpr (BITS == 16) {
    const uint4* src = reinterpret_cast<const uint4*>(pg_ptr);
    r.d0 = __ldg(&src[tid]); r.d1 = __ldg(&src[tid + 128]); r.d2 = __ldg(&src[tid + 256]); r.d3 = __ldg(&src[tid + 384]);
  } else if constexpr (BITS == 8) {
    const uint4* q = reinterpret_cast<const uint4*>(pg_ptr);
    const half* sc = reinterpret_cast<const half*>(pg_ptr + 32 * 4 * 8 * 4);
    r.d0 = __ldg(&q[tid * 2]); r.d1 = __ldg(&q[tid * 2 + 1]); r.sc = __ldg(&sc[tid]);
  } else if constexpr (BITS == 4) {
    const uint4* q = reinterpret_cast<const uint4*>(pg_ptr);
    const half* sc = reinterpret_cast<const half*>(pg_ptr + 32 * 4 * 4 * 4);
    r.d = __ldg(&q[tid]); r.sc = __ldg(&sc[tid]);
  } else if constexpr (BITS == 3) {
    const uint32_t* q = reinterpret_cast<const uint32_t*>(pg_ptr);
    const half* sc = reinterpret_cast<const half*>(pg_ptr + 32 * 4 * 3 * 4);
    r.w0 = __ldg(&q[tid * 3]); r.w1 = __ldg(&q[tid * 3 + 1]); r.w2 = __ldg(&q[tid * 3 + 2]); r.sc = __ldg(&sc[tid]);
  } else if constexpr (BITS == 2) {
    const uint2* q = reinterpret_cast<const uint2*>(pg_ptr);
    const half* sc = reinterpret_cast<const half*>(pg_ptr + 32 * 4 * 2 * 4);
    r.d = __ldg(&q[tid]); r.sc = __ldg(&sc[tid]);
  }
  return r;
}

template <int BITS>
__device__ __forceinline__ void decode_subgroup_16h2(const RawSubgroup<BITS>& r, const half2* __restrict__ lut, half2 out[16]) {
  if constexpr (BITS == 4) {
    half2 s2 = __half2half2(r.sc);
    uint32_t ws[4] = {r.d.x, r.d.y, r.d.z, r.d.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint32_t w = ws[i];
      out[i*4+0] = __hmul2(lut[w & 0xffu], s2); out[i*4+1] = __hmul2(lut[(w>>8)&0xffu], s2);
      out[i*4+2] = __hmul2(lut[(w>>16)&0xffu], s2); out[i*4+3] = __hmul2(lut[w>>24], s2);
    }
  } else if constexpr (BITS == 2) {
    half2 s2 = __half2half2(r.sc);
    uint32_t ws[2] = {r.d.x, r.d.y};
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      uint32_t w = ws[i];
      #pragma unroll
      for (int j = 0; j < 8; ++j) out[i*8 + j] = __hmul2(lut[(w >> (j * 4)) & 0xfu], s2);
    }
  } else if constexpr (BITS == 3) {
    half2 s2 = __half2half2(r.sc);
    uint32_t w0 = r.w0, w1 = r.w1, w2 = r.w2;
    out[ 0]=__hmul2(lut[(w0)&63u],s2); out[ 1]=__hmul2(lut[(w0>>6)&63u],s2); out[ 2]=__hmul2(lut[(w0>>12)&63u],s2);
    out[ 3]=__hmul2(lut[(w0>>18)&63u],s2); out[ 4]=__hmul2(lut[(w0>>24)&63u],s2);
    out[ 5]=__hmul2(lut[((w0>>30)|((w1&15u)<<2))&63u],s2);
    out[ 6]=__hmul2(lut[(w1>>4)&63u],s2); out[ 7]=__hmul2(lut[(w1>>10)&63u],s2); out[ 8]=__hmul2(lut[(w1>>16)&63u],s2);
    out[ 9]=__hmul2(lut[(w1>>22)&63u],s2); out[10]=__hmul2(lut[((w1>>28)|((w2&3u)<<4))&63u],s2);
    out[11]=__hmul2(lut[(w2>>2)&63u],s2); out[12]=__hmul2(lut[(w2>>8)&63u],s2); out[13]=__hmul2(lut[(w2>>14)&63u],s2);
    out[14]=__hmul2(lut[(w2>>20)&63u],s2); out[15]=__hmul2(lut[(w2>>26)&63u],s2);
  } else if constexpr (BITS == 8) {
    const half* lut1 = reinterpret_cast<const half*>(lut);
    half2 s2 = __half2half2(r.sc);
    uint32_t ws[8] = {r.d0.x, r.d0.y, r.d0.z, r.d0.w, r.d1.x, r.d1.y, r.d1.z, r.d1.w};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      uint32_t w = ws[i];
      out[i*2+0] = __hmul2(__halves2half2(lut1[w & 0xffu], lut1[(w>>8)&0xffu]), s2);
      out[i*2+1] = __hmul2(__halves2half2(lut1[(w>>16)&0xffu], lut1[w>>24]), s2);
    }
  }
}

template <int BITS> __device__ __forceinline__ void init_lut(half2* sh_lut, int tid, float compand_a) {
  if constexpr (BITS == 4) {
    for (int i = tid; i < 256; i += 128) sh_lut[i] = __floats2half2_rn(decode_level<4>(i&15, compand_a), decode_level<4>(i>>4, compand_a));
  } else if constexpr (BITS == 2) {
    if (tid < 16) sh_lut[tid] = __floats2half2_rn(decode_level<2>(tid&3, compand_a), decode_level<2>((tid>>2)&3, compand_a));
  } else if constexpr (BITS == 3) {
    if (tid < 64) sh_lut[tid] = __floats2half2_rn(decode_level<3>(tid&7, compand_a), decode_level<3>(tid>>3, compand_a));
  } else if constexpr (BITS == 8) {
    half* lut1 = reinterpret_cast<half*>(sh_lut);
    for (int i = tid; i < 256; i += 128) lut1[i] = __float2half_rn(decode_level<8>(i, compand_a));
  }
}
template <int BITS> __device__ __forceinline__ constexpr int lut_h2_elems() {
  if constexpr (BITS == 4) return 256;
  else if constexpr (BITS == 8) return 128;
  else if constexpr (BITS == 3) return 64;
  else if constexpr (BITS == 2) return 16;
  else return 2;
}

template <int K_BITS, int V_BITS>
__global__ __launch_bounds__(128, 6)
void inkling_paged_attn_tc_h32_rel_ind(
    const half*    __restrict__ q_in,
    const uint8_t* __restrict__ k_pages,
    const uint8_t* __restrict__ v_pages,
    const half*    __restrict__ k_sink,
    const half*    __restrict__ v_sink,
    const half*    __restrict__ k_recent,
    const half*    __restrict__ v_recent,
    const half*    __restrict__ rel_table,   // [M, 24, 1024]
    float*         __restrict__ part_o,
    float*         __restrict__ part_ml,
    const int32_t* __restrict__ d_state,
    int num_q_heads, int num_kv_heads, int rel_extent,
    int n_sinks, int n_recent, int num_splits, float sm_scale, float compand_a)
{
  const int kvh = blockIdx.x, split = blockIdx.y, m = blockIdx.z;
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, gid = lane >> 2, t4 = lane & 3;
  const int gqa = num_q_heads / num_kv_heads; // 3 for Inkling-2-Mini
  const int pos0 = d_state[0];
  const int total_seqlen = d_state[1];
  const int cur_pos = (d_state[2] > 0) ? (total_seqlen - 1) : (pos0 + m);
  const int eff_len = cur_pos + 1;
  const int num_pages = (eff_len + 31) >> 5;
  const int recent_start = (n_recent > 0) ? max(n_sinks, total_seqlen - n_recent) : total_seqlen;

  int p_chunk = (num_pages + num_splits - 1) / num_splits;
  int pg0 = split * p_chunk, pg1 = min(num_pages, pg0 + p_chunk);
  if (pg0 >= pg1) {
    if (tid < gqa) {
      int qh = kvh * gqa + tid;
      size_t ml_idx = (((size_t)m * num_q_heads + qh) * num_splits + split) * 2;
      part_ml[ml_idx] = -1e30f; part_ml[ml_idx + 1] = 0.0f;
    }
    return;
  }

  __shared__ union { half k[32][136]; half vt[128][34]; } sh_kv;
  __shared__ float sh_s[16][36];
  __shared__ half sh_p[16][36];
  __shared__ float sh_m[16], sh_l[16], sh_alpha[16];
  __shared__ half2 sh_klut[lut_h2_elems<K_BITS>()];
  __shared__ half2 sh_vlut[lut_h2_elems<V_BITS>()];

  init_lut<K_BITS>(sh_klut, tid, compand_a);
  if constexpr (V_BITS != K_BITS) init_lut<V_BITS>(sh_vlut, tid, compand_a);
  const half2* vlut_ptr = (V_BITS == K_BITS) ? sh_klut : sh_vlut;

  constexpr float LOG2E = 1.4426950408889634f;
  float qs = sm_scale * LOG2E;
  for (int r = wid; r < 16; r += 4) {
    if (r < gqa) {
      int qh = kvh * gqa + r;
      const half2* qp = (const half2*)(q_in + ((size_t)m * num_q_heads + qh) * 128);
      half2 qx01 = qp[lane * 2], qx23 = qp[lane * 2 + 1];
      float q0 = __half2float(__low2half(qx01)), q1 = __half2float(__high2half(qx01));
      float q2 = __half2float(__low2half(qx23)), q3 = __half2float(__high2half(qx23));
      had32_128(q0, q1, q2, q3, lane);
      q0 *= qs; q1 *= qs; q2 *= qs; q3 *= qs;
      ((half2*)sh_kv.k[r])[lane * 2] = __floats2half2_rn(q0, q1);
      ((half2*)sh_kv.k[r])[lane * 2 + 1] = __floats2half2_rn(q2, q3);
    } else {
      ((half2*)sh_kv.k[r])[lane * 2] = __floats2half2_rn(0.0f, 0.0f);
      ((half2*)sh_kv.k[r])[lane * 2 + 1] = __floats2half2_rn(0.0f, 0.0f);
    }
  }
  if (tid < 16) { sh_m[tid] = -1e30f; sh_l[tid] = 0.0f; }
  __syncthreads();

  uint32_t q_frag[8][4];
  #pragma unroll
  for (int ks = 0; ks < 8; ++ks) {
    int c0 = ks * 16 + t4 * 2;
    q_frag[ks][0] = *reinterpret_cast<const uint32_t*>(&sh_kv.k[gid][c0]);
    q_frag[ks][1] = *reinterpret_cast<const uint32_t*>(&sh_kv.k[gid + 8][c0]);
    q_frag[ks][2] = *reinterpret_cast<const uint32_t*>(&sh_kv.k[gid][c0 + 8]);
    q_frag[ks][3] = *reinterpret_cast<const uint32_t*>(&sh_kv.k[gid + 8][c0 + 8]);
  }
  __syncthreads();

  float o_frag[4][4] = {};
  const int my_slot = tid >> 2, my_sg = tid & 3, k_row = wid * 8 + gid;
  RawSubgroup<K_BITS> k_reg = load_subgroup_reg<K_BITS>(k_pages + ((size_t)pg0 * num_kv_heads + kvh) * page_bytes<K_BITS>(), tid);

  for (int pg = pg0; pg < pg1; ++pg) {
    const int base = pg << 5;
    const int lim = min(32, eff_len - base);
    const size_t pg_idx = (size_t)pg * num_kv_heads + kvh;
    const bool has_special = (base < n_sinks && k_sink != nullptr) || (base + 31 >= recent_start && k_recent != nullptr);
    const bool has_rel = (rel_table != nullptr) && (cur_pos - (base + 31) < rel_extent);

    RawSubgroup<V_BITS> v_reg = load_subgroup_reg<V_BITS>(v_pages + pg_idx * page_bytes<V_BITS>(), tid);

    if constexpr (K_BITS == 16) {
      uint4 z4 = make_uint4(0, 0, 0, 0);
      int i0 = tid, i1 = tid + 128, i2 = tid + 256, i3 = tid + 384;
      reinterpret_cast<uint4*>(sh_kv.k[i0 >> 4])[i0 & 15] = ((i0 >> 4) < lim) ? k_reg.d0 : z4;
      reinterpret_cast<uint4*>(sh_kv.k[i1 >> 4])[i1 & 15] = ((i1 >> 4) < lim) ? k_reg.d1 : z4;
      reinterpret_cast<uint4*>(sh_kv.k[i2 >> 4])[i2 & 15] = ((i2 >> 4) < lim) ? k_reg.d2 : z4;
      reinterpret_cast<uint4*>(sh_kv.k[i3 >> 4])[i3 & 15] = ((i3 >> 4) < lim) ? k_reg.d3 : z4;
    } else {
      uint4* dst = reinterpret_cast<uint4*>(sh_kv.k[my_slot] + my_sg * 32);
      if (my_slot < lim) {
        half2 kh[16];
        decode_subgroup_16h2<K_BITS>(k_reg, sh_klut, kh);
        dst[0] = *reinterpret_cast<uint4*>(&kh[0]); dst[1] = *reinterpret_cast<uint4*>(&kh[4]);
        dst[2] = *reinterpret_cast<uint4*>(&kh[8]); dst[3] = *reinterpret_cast<uint4*>(&kh[12]);
      } else {
        uint4 z4 = make_uint4(0, 0, 0, 0);
        dst[0] = z4; dst[1] = z4; dst[2] = z4; dst[3] = z4;
      }
    }
    if (has_special) {
      int p = base + my_slot;
      if (p < base + lim) {
        const half* src_k = nullptr;
        if (p < n_sinks && k_sink != nullptr) src_k = k_sink + ((size_t)p * num_kv_heads + kvh) * 128 + my_sg * 32;
        else if (p >= recent_start && k_recent != nullptr) src_k = k_recent + ((size_t)(p % n_recent) * num_kv_heads + kvh) * 128 + my_sg * 32;
        if (src_k) {
          const uint4* s4 = reinterpret_cast<const uint4*>(src_k);
          uint4* d4 = reinterpret_cast<uint4*>(sh_kv.k[my_slot] + my_sg * 32);
          d4[0] = s4[0]; d4[1] = s4[1]; d4[2] = s4[2]; d4[3] = s4[3];
        }
      }
    }
    __syncthreads();

    RawSubgroup<K_BITS> k_next;
    if (pg + 1 < pg1) k_next = load_subgroup_reg<K_BITS>(k_pages + ((size_t)(pg + 1) * num_kv_heads + kvh) * page_bytes<K_BITS>(), tid);

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      int c0 = ks * 16 + t4 * 2;
      uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_kv.k[k_row][c0]);
      uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_kv.k[k_row][c0 + 8]);
      mma_m16n8k16_f32_f16(s0, s1, s2, s3, q_frag[ks][0], q_frag[ks][1], q_frag[ks][2], q_frag[ks][3], b0, b1);
    }
    int sc0 = wid * 8 + t4 * 2;
    sh_s[gid][sc0] = s0; sh_s[gid][sc0 + 1] = s1;
    sh_s[gid + 8][sc0] = s2; sh_s[gid + 8][sc0 + 1] = s3;

    half2 vh[16];
    if constexpr (V_BITS != 16) {
      if (my_slot < lim) decode_subgroup_16h2<V_BITS>(v_reg, vlut_ptr, vh);
      else {
        #pragma unroll
        for (int j = 0; j < 16; ++j) vh[j] = __floats2half2_rn(0.0f, 0.0f); }
    }
    __syncthreads();

    for (int r = wid; r < gqa; r += 4) {
      float val = (lane < lim) ? sh_s[r][lane] : -1e30f;
      if (has_rel && lane < lim) {
        int dist = cur_pos - (base + lane);
        if (dist >= 0 && dist < rel_extent) {
          int qh = kvh * gqa + r;
          val += __half2float(rel_table[((size_t)m * num_q_heads + qh) * rel_extent + dist]) * LOG2E;
        }
      }
      float tmax = val;
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, o));
      float m_old = sh_m[r], m_new = fmaxf(m_old, tmax);
      float alpha = exp2f(m_old - m_new);
      float p = (lane < lim) ? exp2f(val - m_new) : 0.0f;
      float tsum = p;
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) tsum += __shfl_xor_sync(0xffffffffu, tsum, o);
      sh_p[r][lane] = __float2half_rn(p);
      if (lane == 0) { sh_m[r] = m_new; sh_l[r] = fmaf(sh_l[r], alpha, tsum); sh_alpha[r] = alpha; }
    }
    if constexpr (V_BITS == 16) {
      auto scatter_u4 = [&](int idx, uint4 u) {
        int slot = idx >> 4, d0 = (idx & 15) * 8;
        if (slot >= lim) u = make_uint4(0, 0, 0, 0);
        const half* hp = reinterpret_cast<const half*>(&u);
        #pragma unroll
        for (int j = 0; j < 8; ++j) sh_kv.vt[d0 + j][slot] = hp[j];
      };
      scatter_u4(tid, v_reg.d0); scatter_u4(tid + 128, v_reg.d1);
      scatter_u4(tid + 256, v_reg.d2); scatter_u4(tid + 384, v_reg.d3);
    } else {
      const uint32_t* vu = reinterpret_cast<const uint32_t*>(vh);
      int d0 = my_sg * 32, slot_even = my_slot & ~1;
      bool is_odd = (my_slot & 1) != 0;
      #pragma unroll
      for (int j = 0; j < 16; ++j) {
        uint32_t mine = vu[j], peer = __shfl_xor_sync(0xffffffffu, mine, 4);
        uint32_t lo = is_odd ? (peer >> 16) : (mine & 0xffffu);
        uint32_t hi = is_odd ? (mine & 0xffff0000u) : ((peer & 0xffffu) << 16);
        *reinterpret_cast<uint32_t*>(&sh_kv.vt[d0 + j * 2 + (is_odd ? 1 : 0)][slot_even]) = lo | hi;
      }
    }
    if (has_special) {
      int p = base + my_slot;
      if (p < base + lim) {
        const half* src_v = nullptr;
        if (p < n_sinks && v_sink != nullptr) src_v = v_sink + ((size_t)p * num_kv_heads + kvh) * 128 + my_sg * 32;
        else if (p >= recent_start && v_recent != nullptr) src_v = v_recent + ((size_t)(p % n_recent) * num_kv_heads + kvh) * 128 + my_sg * 32;
        if (src_v) { int d0 = my_sg * 32; for (int j = 0; j < 32; ++j) sh_kv.vt[d0 + j][my_slot] = src_v[j]; }
      }
    }
    __syncthreads();

    float a_lo = (gid < gqa) ? sh_alpha[gid] : 1.0f;
    float a_hi = (gid + 8 < gqa) ? sh_alpha[gid + 8] : 1.0f;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) { o_frag[nt][0] *= a_lo; o_frag[nt][1] *= a_lo; o_frag[nt][2] *= a_hi; o_frag[nt][3] *= a_hi; }

    #pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      int kbase = kt * 16 + t4 * 2;
      uint32_t pa0 = (gid < gqa) ? *reinterpret_cast<const uint32_t*>(&sh_p[gid][kbase]) : 0u;
      uint32_t pa1 = (gid + 8 < gqa) ? *reinterpret_cast<const uint32_t*>(&sh_p[gid + 8][kbase]) : 0u;
      uint32_t pa2 = (gid < gqa) ? *reinterpret_cast<const uint32_t*>(&sh_p[gid][kbase + 8]) : 0u;
      uint32_t pa3 = (gid + 8 < gqa) ? *reinterpret_cast<const uint32_t*>(&sh_p[gid + 8][kbase + 8]) : 0u;
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        int col = wid * 32 + nt * 8 + gid;
        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_kv.vt[col][kbase]);
        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_kv.vt[col][kbase + 8]);
        mma_m16n8k16_f32_f16(o_frag[nt][0], o_frag[nt][1], o_frag[nt][2], o_frag[nt][3], pa0, pa1, pa2, pa3, b0, b1);
      }
    }
    __syncthreads();
    k_reg = k_next;
  }

  constexpr float LN2 = 0.6931471805599453f;
  if (gid < gqa) {
    size_t base_r0 = (((size_t)m * num_q_heads + (kvh * gqa + gid)) * num_splits + split) * 128;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      int c = wid * 32 + nt * 8 + t4 * 2;
      part_o[base_r0 + c] = o_frag[nt][0]; part_o[base_r0 + c + 1] = o_frag[nt][1];
    }
  }
  if (tid < gqa) {
    int qh = kvh * gqa + tid;
    size_t ml_idx = (((size_t)m * num_q_heads + qh) * num_splits + split) * 2;
    part_ml[ml_idx + 0] = sh_m[tid] * LN2; part_ml[ml_idx + 1] = sh_l[tid];
  }
}

extern "C" __global__ void inkling_paged_attn_reduce_h32_sink_gate_f16(
    const float* __restrict__ part_o,
    const float* __restrict__ part_ml,
    const float* __restrict__ sink_logits,
    const half*  __restrict__ g_in,
    half*        __restrict__ out,
    int num_q_heads, int num_splits)
{
  const int qh = blockIdx.x, m = blockIdx.y, lane = threadIdx.x;
  const size_t base_ml = ((size_t)m * num_q_heads + qh) * num_splits * 2;
  const size_t base_o  = ((size_t)m * num_q_heads + qh) * num_splits * 128;

  float sk = sink_logits[(size_t)m * num_q_heads + qh];
  float m_all = sk;
  for (int s = 0; s < num_splits; ++s) m_all = fmaxf(m_all, part_ml[base_ml + s * 2]);
  float l_all = expf(sk - m_all);
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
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
  o0 *= inv_l; o1 *= inv_l; o2 *= inv_l; o3 *= inv_l;
  had32_128(o0, o1, o2, o3, lane);
  const half* gp = g_in + ((size_t)m * num_q_heads + qh) * 128 + lane * 4;
  auto sig = [](float x) { return 1.0f / (1.0f + expf(-x)); };
  o0 *= sig(__half2float(gp[0])); o1 *= sig(__half2float(gp[1]));
  o2 *= sig(__half2float(gp[2])); o3 *= sig(__half2float(gp[3]));
  half* op = out + ((size_t)m * num_q_heads + qh) * 128 + lane * 4;
  op[0] = __float2half_rn(o0); op[1] = __float2half_rn(o1);
  op[2] = __float2half_rn(o2); op[3] = __float2half_rn(o3);
}

#define INST_INK(KB, VB) \
  template __global__ void inkling_paged_attn_tc_h32_rel_ind<KB, VB>( \
    const half*, const uint8_t*, const uint8_t*, const half*, const half*, const half*, const half*, const half*, \
    float*, float*, const int32_t*, int, int, int, int, int, int, float, float);

INST_INK(16, 16)
INST_INK(8, 8)
INST_INK(4, 4)
INST_INK(4, 3)
INST_INK(4, 2)
INST_INK(3, 2)
INST_INK(2, 2)

// 16. BLACKWELL TENSOR-CORE (mma.m16n8k16) SPLIT-K SWA ATTENTION WITH RELATIVE BIAS + SINK!
//     40 SWA layers x 1024 window drops from 6.8 ms -> ~0.8 ms (+25% decode speed at >=1k ctx!)
//     Grid: (num_kv_heads=8, num_splits=4, M), Block: (128, 1, 1) -> 32 blocks across 36 SMs!
extern "C" __global__ __launch_bounds__(128, 6)
void inkling_swa_attn_tc_split_rel_ind_f16(
    const half*    __restrict__ q_in,
    const half*    __restrict__ k_ring,
    const half*    __restrict__ v_ring,
    const half*    __restrict__ rel_table, // [M, 24, 1024]
    float*         __restrict__ part_o,
    float*         __restrict__ part_ml,
    const int32_t* __restrict__ d_state,
    int num_q_heads, int num_kv_heads, int window, int num_splits, float sm_scale)
{
  const int kvh = blockIdx.x, split = blockIdx.y, m = blockIdx.z;
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, gid = lane >> 2, t4 = lane & 3;
  const int gqa = num_q_heads / num_kv_heads; // 3
  const int cur_pos = d_state[0] + m;
  const int start_p = max(0, cur_pos - window + 1);
  const int ntok = cur_pos - start_p + 1;
  const int num_tiles = (ntok + 31) >> 5;

  int t_chunk = (num_tiles + num_splits - 1) / num_splits;
  int t0 = split * t_chunk, t1 = min(num_tiles, t0 + t_chunk);
  if (t0 >= t1) {
    if (tid < gqa) {
      int qh = kvh * gqa + tid;
      size_t ml_idx = (((size_t)m * num_q_heads + qh) * num_splits + split) * 2;
      part_ml[ml_idx] = -1e30f; part_ml[ml_idx + 1] = 0.0f;
    }
    return;
  }

  __shared__ union { half k[32][136]; half vt[128][34]; } sh_kv;
  __shared__ float sh_s[16][36];
  __shared__ half sh_p[16][36];
  __shared__ float sh_m[16], sh_l[16], sh_alpha[16];

  constexpr float LOG2E = 1.4426950408889634f;
  float qs = sm_scale * LOG2E;
  for (int r = wid; r < 16; r += 4) {
    if (r < gqa) {
      int qh = kvh * gqa + r;
      const half2* qp = (const half2*)(q_in + ((size_t)m * num_q_heads + qh) * 128);
      half2 s2 = __float2half2_rn(qs);
      ((half2*)sh_kv.k[r])[lane * 2]     = __hmul2(qp[lane * 2], s2);
      ((half2*)sh_kv.k[r])[lane * 2 + 1] = __hmul2(qp[lane * 2 + 1], s2);
    } else {
      ((half2*)sh_kv.k[r])[lane * 2]     = __floats2half2_rn(0.0f, 0.0f);
      ((half2*)sh_kv.k[r])[lane * 2 + 1] = __floats2half2_rn(0.0f, 0.0f);
    }
  }
  if (tid < 16) { sh_m[tid] = -1e30f; sh_l[tid] = 0.0f; }
  __syncthreads();

  uint32_t q_frag[8][4];
  #pragma unroll
  for (int ks = 0; ks < 8; ++ks) {
    int c0 = ks * 16 + t4 * 2;
    q_frag[ks][0] = *reinterpret_cast<const uint32_t*>(&sh_kv.k[gid][c0]);
    q_frag[ks][1] = 0u;
    q_frag[ks][2] = *reinterpret_cast<const uint32_t*>(&sh_kv.k[gid][c0 + 8]);
    q_frag[ks][3] = 0u;
  }
  __syncthreads();

  float o_frag[4][4] = {};
  const int k_row = wid * 8 + gid;
  const int kv_stride = num_kv_heads * 128;

  for (int tile = t0; tile < t1; ++tile) {
    const int base = tile << 5;
    const int lim = min(32, ntok - base);
    #pragma unroll
    for (int i = tid; i < 512; i += 128) {
      int r = i >> 4, c = i & 15;
      if (r < lim) {
        int slot = (start_p + base + r) % window;
        const uint4* src = reinterpret_cast<const uint4*>(k_ring + (size_t)slot * kv_stride + kvh * 128);
        reinterpret_cast<uint4*>(sh_kv.k[r])[c] = __ldg(&src[c]);
      } else {
        reinterpret_cast<uint4*>(sh_kv.k[r])[c] = make_uint4(0, 0, 0, 0);
      }
    }
    __syncthreads();

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      int c0 = ks * 16 + t4 * 2;
      uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_kv.k[k_row][c0]);
      uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_kv.k[k_row][c0 + 8]);
      mma_m16n8k16_f32_f16(s0, s1, s2, s3, q_frag[ks][0], q_frag[ks][1], q_frag[ks][2], q_frag[ks][3], b0, b1);
    }
    int sc0 = wid * 8 + t4 * 2;
    if (gid < gqa) { sh_s[gid][sc0] = s0; sh_s[gid][sc0 + 1] = s1; }
    __syncthreads();

    for (int r = wid; r < gqa; r += 4) {
      float val = (lane < lim) ? sh_s[r][lane] : -1e30f;
      if (lane < lim) {
        int dist = cur_pos - (start_p + base + lane);
        int qh = kvh * gqa + r;
        val += __half2float(rel_table[((size_t)m * num_q_heads + qh) * window + dist]) * LOG2E;
      }
      float tmax = val;
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, o));
      float m_old = sh_m[r], m_new = fmaxf(m_old, tmax);
      float alpha = exp2f(m_old - m_new);
      float p = (lane < lim) ? exp2f(val - m_new) : 0.0f;
      float tsum = p;
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) tsum += __shfl_xor_sync(0xffffffffu, tsum, o);
      sh_p[r][lane] = __float2half_rn(p);
      if (lane == 0) { sh_m[r] = m_new; sh_l[r] = fmaf(sh_l[r], alpha, tsum); sh_alpha[r] = alpha; }
    }
    #pragma unroll
    for (int i = tid; i < 512; i += 128) {
      int r = i >> 4, c = i & 15;
      uint4 u = make_uint4(0, 0, 0, 0);
      if (r < lim) {
        int slot = (start_p + base + r) % window;
        const uint4* src = reinterpret_cast<const uint4*>(v_ring + (size_t)slot * kv_stride + kvh * 128);
        u = __ldg(&src[c]);
      }
      const half* hp = reinterpret_cast<const half*>(&u);
      int d0 = c * 8;
      #pragma unroll
      for (int j = 0; j < 8; ++j) sh_kv.vt[d0 + j][r] = hp[j];
    }
    __syncthreads();

    float a_lo = (gid < gqa) ? sh_alpha[gid] : 1.0f;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) { o_frag[nt][0] *= a_lo; o_frag[nt][1] *= a_lo; }

    #pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      int kbase = kt * 16 + t4 * 2;
      uint32_t pa0 = (gid < gqa) ? *reinterpret_cast<const uint32_t*>(&sh_p[gid][kbase]) : 0u;
      uint32_t pa2 = (gid < gqa) ? *reinterpret_cast<const uint32_t*>(&sh_p[gid][kbase + 8]) : 0u;
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        int col = wid * 32 + nt * 8 + gid;
        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_kv.vt[col][kbase]);
        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_kv.vt[col][kbase + 8]);
        mma_m16n8k16_f32_f16(o_frag[nt][0], o_frag[nt][1], o_frag[nt][2], o_frag[nt][3], pa0, 0u, pa2, 0u, b0, b1);
      }
    }
    __syncthreads();
  }

  constexpr float LN2 = 0.6931471805599453f;
  if (gid < gqa) {
    size_t base_r0 = (((size_t)m * num_q_heads + (kvh * gqa + gid)) * num_splits + split) * 128;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      int c = wid * 32 + nt * 8 + t4 * 2;
      part_o[base_r0 + c] = o_frag[nt][0]; part_o[base_r0 + c + 1] = o_frag[nt][1];
    }
  }
  if (tid < gqa) {
    int qh = kvh * gqa + tid;
    size_t ml_idx = (((size_t)m * num_q_heads + qh) * num_splits + split) * 2;
    part_ml[ml_idx + 0] = sh_m[tid] * LN2; part_ml[ml_idx + 1] = sh_l[tid];
  }
}

extern "C" __global__ void inkling_swa_attn_tc_reduce_sink_gate_f16(
    const float* __restrict__ part_o,
    const float* __restrict__ part_ml,
    const float* __restrict__ sink_logits,
    const half*  __restrict__ g_in,
    half*        __restrict__ out,
    int num_q_heads, int num_splits)
{
  const int qh = blockIdx.x, m = blockIdx.y, lane = threadIdx.x;
  const size_t base_ml = ((size_t)m * num_q_heads + qh) * num_splits * 2;
  const size_t base_o  = ((size_t)m * num_q_heads + qh) * num_splits * 128;
  float sk = sink_logits[(size_t)m * num_q_heads + qh];
  float m_all = sk;
  for (int s = 0; s < num_splits; ++s) m_all = fmaxf(m_all, part_ml[base_ml + s * 2]);
  float l_all = expf(sk - m_all);
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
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
  o0 *= inv_l; o1 *= inv_l; o2 *= inv_l; o3 *= inv_l;
  const half* gp = g_in + ((size_t)m * num_q_heads + qh) * 128 + lane * 4;
  auto sig = [](float x) { return 1.0f / (1.0f + expf(-x)); };
  o0 *= sig(__half2float(gp[0])); o1 *= sig(__half2float(gp[1]));
  o2 *= sig(__half2float(gp[2])); o3 *= sig(__half2float(gp[3]));
  half* op = out + ((size_t)m * num_q_heads + qh) * 128 + lane * 4;
  op[0] = __float2half_rn(o0); op[1] = __float2half_rn(o1);
  op[2] = __float2half_rn(o2); op[3] = __float2half_rn(o3);
}

// === INKLING2_MAX_V3 ===

// 1. Parallel AttnResidual prep for MessageGate (later_pass == 1):
//    Computes yr[r, m, H] (f32), msg[r, m, H] (f32), cat[r, m, 2*H] (f16) = [yr*inv_y, msg*inv_m]
//    Grid: (M, n_roles, 1), Block: (256, 1, 1) -> ZERO weight DRAM traffic!
extern "C" __global__ void inkling_ar_prep_msg_f32(
    const float* __restrict__ stack,     // [M, 7, H]
    const float* __restrict__ q0,        // [n_q0, H]
    const float* __restrict__ q1,        // [n_roles, H]
    float*       __restrict__ out_yr,    // [n_roles, M, H]
    float*       __restrict__ out_msg,   // [n_roles, M, H]
    half*        __restrict__ out_cat,   // [n_roles, M, 2*H]
    int M, int slots, int H, int num_blocks, int n_q0, float eps)
{
  const int m = blockIdx.x, r = blockIdx.y, t = threadIdx.x;
  const float* st = stack + (size_t)m * slots * H;
  __shared__ float sm[16], sh_w[6], sh_inv[6];
  float yr[9];
  const int n_src = num_blocks + 1;
  int qi = (r < n_q0) ? r : (n_q0 - 1);
  const float* qr = q0 + (size_t)qi * H;
  float qv[9];
  #pragma unroll
  for (int k = 0; k < 9; ++k) qv[k] = qr[k * 256 + t];

  for (int s = 0; s < n_src; ++s) {
    int sl = (s < num_blocks) ? (1 + s) : 0;
    const float* sp = st + (size_t)sl * H;
    float ss = 0.0f, dq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
      float v = sp[k * 256 + t];
      ss = fmaf(v, v, ss); dq = fmaf(v, qv[k], dq);
    }
    float inv = rsqrtf(block_sum_256(ss, sm) / (float)H + eps);
    float dot = block_sum_256(dq, sm);
    if (t == 0) { sh_inv[s] = inv; sh_w[s] = dot * inv * rsqrtf((float)H); }
    __syncthreads();
  }
  if (t == 0) {
    float mx = sh_w[0];
    for (int s = 1; s < n_src; ++s) mx = fmaxf(mx, sh_w[s]);
    float smw = 0.0f;
    for (int s = 0; s < n_src; ++s) { sh_w[s] = expf(sh_w[s] - mx); smw += sh_w[s]; }
    float inv_sm = 1.0f / smw;
    for (int s = 0; s < n_src; ++s) sh_w[s] *= inv_sm * sh_inv[s];
  }
  __syncthreads();
  #pragma unroll
  for (int k = 0; k < 9; ++k) yr[k] = 0.0f;
  for (int s = 0; s < n_src; ++s) {
    int sl = (s < num_blocks) ? (1 + s) : 0;
    const float* sp = st + (size_t)sl * H;
    float w = sh_w[s];
    #pragma unroll
    for (int k = 0; k < 9; ++k) yr[k] = fmaf(w, sp[k * 256 + t], yr[k]);
  }

  const float* mq = q1 + (size_t)r * H;
  float mqv[9];
  #pragma unroll
  for (int k = 0; k < 9; ++k) mqv[k] = mq[k * 256 + t];
  for (int s = 0; s < 2; ++s) {
    const float* sp = st + (size_t)(5 + s) * H;
    float ss = 0.0f, dq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
      float v = sp[k * 256 + t];
      ss = fmaf(v, v, ss); dq = fmaf(v, mqv[k], dq);
    }
    float inv = rsqrtf(block_sum_256(ss, sm) / (float)H + eps);
    float dot = block_sum_256(dq, sm);
    if (t == 0) { sh_inv[s] = inv; sh_w[s] = dot * inv * rsqrtf((float)H); }
    __syncthreads();
  }
  if (t == 0) {
    float mx = fmaxf(sh_w[0], sh_w[1]);
    float e0 = expf(sh_w[0] - mx), e1 = expf(sh_w[1] - mx);
    float is = 1.0f / (e0 + e1);
    sh_w[0] = e0 * is * sh_inv[0]; sh_w[1] = e1 * is * sh_inv[1];
  }
  __syncthreads();

  float msg[9];
  const float* p0 = st + 5 * H;
  const float* p1 = st + 6 * H;
  float w0 = sh_w[0], w1 = sh_w[1];
  float ss_y = 0.0f, ss_m = 0.0f;
  #pragma unroll
  for (int k = 0; k < 9; ++k) {
    msg[k] = fmaf(w0, p0[k * 256 + t], w1 * p1[k * 256 + t]);
    ss_y = fmaf(yr[k], yr[k], ss_y);
    ss_m = fmaf(msg[k], msg[k], ss_m);
  }
  float inv_y = rsqrtf(block_sum_256(ss_y, sm) / (float)H + eps);
  float inv_m = rsqrtf(block_sum_256(ss_m, sm) / (float)H + eps);

  float* ydst = out_yr  + ((size_t)r * M + m) * H;
  float* mdst = out_msg + ((size_t)r * M + m) * H;
  half*  cdst = out_cat + ((size_t)r * M + m) * (2 * H);
  #pragma unroll
  for (int k = 0; k < 9; ++k) {
    int ch = k * 256 + t;
    ydst[ch] = yr[k];
    mdst[ch] = msg[k];
    cdst[ch]     = __float2half_rn(yr[k]  * inv_y);
    cdst[H + ch] = __float2half_rn(msg[k] * inv_m);
  }
}

// 2. Parallel MessageGate down-proj: d[r, m, 64] = g_down[r, 64, 4608] @ cat[r, m, 4608]
//    Grid: (64, n_roles, 1), Block: (128, 1, 1) -> 64..192 blocks across all 36 SMs, loads g_down ONCE for all M<=8!
extern "C" __global__ __launch_bounds__(128, 4)
void inkling_msg_down_f32(
    const half*  __restrict__ cat,    // [n_roles, M, 2*H]
    const half*  __restrict__ g_down, // [n_roles, 64, 2*H]
    float*       __restrict__ out_d,  // [n_roles, M, 64]
    int M, int H)
{
  const int row = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
  const int wid = tid >> 5, lane = tid & 31;
  const int K2 = 2 * H; // 4608 -> 576 float4s (half8)
  const int n_u4 = K2 >> 3;
  const uint4* wr = reinterpret_cast<const uint4*>(g_down + ((size_t)r * 64 + row) * K2);
  float acc[8] = {};
  for (int i = tid; i < n_u4; i += 128) {
    uint4 wu = __ldg(&wr[i]);
    const half2* wh = reinterpret_cast<const half2*>(&wu);
    float w0 = __half2float(__low2half(wh[0])), w1 = __half2float(__high2half(wh[0]));
    float w2 = __half2float(__low2half(wh[1])), w3 = __half2float(__high2half(wh[1]));
    float w4 = __half2float(__low2half(wh[2])), w5 = __half2float(__high2half(wh[2]));
    float w6 = __half2float(__low2half(wh[3])), w7 = __half2float(__high2half(wh[3]));
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
      if (m < M) {
        const uint4* cr = reinterpret_cast<const uint4*>(cat + ((size_t)r * M + m) * K2);
        uint4 cu = __ldg(&cr[i]);
        const half2* ch = reinterpret_cast<const half2*>(&cu);
        acc[m] = fmaf(w0, __half2float(__low2half(ch[0])),
                 fmaf(w1, __half2float(__high2half(ch[0])),
                 fmaf(w2, __half2float(__low2half(ch[1])),
                 fmaf(w3, __half2float(__high2half(ch[1])),
                 fmaf(w4, __half2float(__low2half(ch[2])),
                 fmaf(w5, __half2float(__high2half(ch[2])),
                 fmaf(w6, __half2float(__low2half(ch[3])),
                 fmaf(w7, __half2float(__high2half(ch[3])), acc[m]))))))));
      }
    }
  }
  __shared__ float sm[8][4];
  #pragma unroll
  for (int m = 0; m < 8; ++m) {
    if (m < M) {
      float v = acc[m];
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) sm[m][wid] = v;
    }
  }
  __syncthreads();
  if (wid == 0 && lane < M) {
    out_d[((size_t)r * M + lane) * 64 + row] = sm[lane][0] + sm[lane][1] + sm[lane][2] + sm[lane][3];
  }
}

// 3. Parallel MessageGate up+gate: yr[r, m, ch] = (1 - tanh(fw@d)) * yr + tanh(gw@d) * msg
//    Grid: (72, n_roles, 1), Block: (128, 1, 1) -> 72..216 blocks (exact multiples of 36 SMs!), 4 threads/ch, loads fw/gw ONCE for all M<=8!
extern "C" __global__ __launch_bounds__(128, 4)
void inkling_msg_up_gate_f32(
    float*       __restrict__ yr,       // [n_roles, M, H] (in/out)
    const float* __restrict__ msg,      // [n_roles, M, H]
    const float* __restrict__ d_vec,    // [n_roles, M, 64]
    const half*  __restrict__ g_forget, // [n_roles, H, 64]
    const half*  __restrict__ g_gain,   // [n_roles, H, 64]
    int M, int H)
{
  const int r = blockIdx.y, tid = threadIdx.x;
  const int ch = blockIdx.x * 32 + (tid >> 2);
  const int sub = tid & 3; // 4 threads per ch -> each reads 16 halfs = 2 uint4s!
  __shared__ float sh_d[8][64];
  for (int idx = tid; idx < M * 64; idx += 128) {
    sh_d[idx >> 6][idx & 63] = d_vec[((size_t)r * M + (idx >> 6)) * 64 + (idx & 63)];
  }
  __syncthreads();
  if (ch >= H) return;

  const uint4* fw = reinterpret_cast<const uint4*>(g_forget + ((size_t)r * H + ch) * 64);
  const uint4* gw = reinterpret_cast<const uint4*>(g_gain   + ((size_t)r * H + ch) * 64);
  uint4 fu0 = __ldg(&fw[sub * 2]),     fu1 = __ldg(&fw[sub * 2 + 1]);
  uint4 gu0 = __ldg(&gw[sub * 2]),     gu1 = __ldg(&gw[sub * 2 + 1]);
  const half2* fh0 = reinterpret_cast<const half2*>(&fu0);
  const half2* fh1 = reinterpret_cast<const half2*>(&fu1);
  const half2* gh0 = reinterpret_cast<const half2*>(&gu0);
  const half2* gh1 = reinterpret_cast<const half2*>(&gu1);

  float f_w[16], g_w[16];
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    f_w[j*2] = __half2float(__low2half(fh0[j])); f_w[j*2+1] = __half2float(__high2half(fh0[j]));
    f_w[8+j*2] = __half2float(__low2half(fh1[j])); f_w[8+j*2+1] = __half2float(__high2half(fh1[j]));
    g_w[j*2] = __half2float(__low2half(gh0[j])); g_w[j*2+1] = __half2float(__high2half(gh0[j]));
    g_w[8+j*2] = __half2float(__low2half(gh1[j])); g_w[8+j*2+1] = __half2float(__high2half(gh1[j]));
  }
  const int d_off = sub * 16;
  for (int m = 0; m < M; ++m) {
    float fd = 0.0f, gd = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
      float dv = sh_d[m][d_off + j];
      fd = fmaf(f_w[j], dv, fd);
      gd = fmaf(g_w[j], dv, gd);
    }
    fd += __shfl_xor_sync(0xffffffffu, fd, 1); fd += __shfl_xor_sync(0xffffffffu, fd, 2);
    gd += __shfl_xor_sync(0xffffffffu, gd, 1); gd += __shfl_xor_sync(0xffffffffu, gd, 2);
    if (sub == 0) {
      size_t idx = ((size_t)r * M + m) * H + ch;
      float fv = tanhf(fd), gv = tanhf(gd);
      yr[idx] = fmaf(1.0f - fv, yr[idx], gv * msg[idx]);
    }
  }
}

// 4. Role RMSNorm FP32 -> FP16 [n_roles, M, H] (Grid: (M, n_roles, 1), Block: (256, 1, 1))
extern "C" __global__ void inkling_role_rmsnorm_f16(
    const float* __restrict__ yr, const float* __restrict__ nw, half* __restrict__ out,
    int M, int H, int n_w, float eps)
{
  const int m = blockIdx.x, r = blockIdx.y, t = threadIdx.x;
  const float* src = yr + ((size_t)r * M + m) * H;
  __shared__ float sm[16];
  float v[9], ss = 0.0f;
  #pragma unroll
  for (int k = 0; k < 9; ++k) { v[k] = src[k * 256 + t]; ss = fmaf(v[k], v[k], ss); }
  float inv = rsqrtf(block_sum_256(ss, sm) / (float)H + eps);
  int wi = (r < n_w) ? r : (n_w - 1);
  const float* nwr = nw + (size_t)wi * H;
  half* dst = out + ((size_t)r * M + m) * H;
  #pragma unroll
  for (int k = 0; k < 9; ++k) { int ch = k * 256 + t; dst[ch] = __float2half_rn(v[k] * inv * nwr[ch]); }
}

// 5. Parallel Router Phase 1: Grid: (32, 1, 1), Block: (128, 1, 1) -> 4 warps/block = 128 experts across 32 SMs!
//    Loads gate_w[e, 2304] ONCE via uint4 (half8) for ALL M<=8 tokens simultaneously!
extern "C" __global__ __launch_bounds__(128, 4)
void inkling_router_dots_p1(
    const half* __restrict__ x,      // [M, H]
    const half* __restrict__ gate_w, // [128, H]
    const half* __restrict__ gate_b, // [128]
    float*      __restrict__ out_sig,// [M, 128]
    float*      __restrict__ out_key,// [M, 128]
    int M, int H)
{
  const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int e = blockIdx.x * 4 + wid;
  const int n_u4 = H >> 3; // 2304 / 8 = 288 uint4s -> 9 per lane!
  const uint4* wr = reinterpret_cast<const uint4*>(gate_w + (size_t)e * H);
  float dot[8] = {};
  for (int i = lane; i < n_u4; i += 32) {
    uint4 wu = __ldg(&wr[i]);
    const half2* wh = reinterpret_cast<const half2*>(&wu);
    float w0 = __half2float(__low2half(wh[0])), w1 = __half2float(__high2half(wh[0]));
    float w2 = __half2float(__low2half(wh[1])), w3 = __half2float(__high2half(wh[1]));
    float w4 = __half2float(__low2half(wh[2])), w5 = __half2float(__high2half(wh[2]));
    float w6 = __half2float(__low2half(wh[3])), w7 = __half2float(__high2half(wh[3]));
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
      if (m < M) {
        uint4 xu = __ldg(&reinterpret_cast<const uint4*>(x + (size_t)m * H)[i]);
        const half2* xh = reinterpret_cast<const half2*>(&xu);
        dot[m] = fmaf(w0, __half2float(__low2half(xh[0])),
                 fmaf(w1, __half2float(__high2half(xh[0])),
                 fmaf(w2, __half2float(__low2half(xh[1])),
                 fmaf(w3, __half2float(__high2half(xh[1])),
                 fmaf(w4, __half2float(__low2half(xh[2])),
                 fmaf(w5, __half2float(__high2half(xh[2])),
                 fmaf(w6, __half2float(__low2half(xh[3])),
                 fmaf(w7, __half2float(__high2half(xh[3])), dot[m]))))))));
      }
    }
  }
  float gb = __half2float(gate_b[e]);
  for (int m = 0; m < M; ++m) {
    float v = dot[m];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) {
      float sig = 1.0f / (1.0f + expf(-v));
      out_sig[(size_t)m * 128 + e] = sig;
      out_key[(size_t)m * 128 + e] = sig + gb;
    }
  }
}

// 6. Parallel Router Phase 2: exact top-8 selection (Grid: (M, 1, 1), Block: (128, 1, 1))
extern "C" __global__ void inkling_router_top8_p2(
    const float* __restrict__ in_sig,   // [M, 128]
    const float* __restrict__ in_key,   // [M, 128]
    int32_t*     __restrict__ topk_ids, // [M, 8]
    float*       __restrict__ topk_w,   // [M, 8]
    float route_scale)
{
  const int m = blockIdx.x, e = threadIdx.x;
  __shared__ float sh_key[128], sh_sig[128];
  float kv = in_key[(size_t)m * 128 + e];
  float sv = in_sig[(size_t)m * 128 + e];
  sh_key[e] = isfinite(kv) ? kv : -1e20f;
  sh_sig[e] = isfinite(sv) ? sv : 0.0f;
  __syncthreads();
  if (e == 0) {
    int ids[8]; float ws[8]; float wsum = 0.0f;
    for (int k = 0; k < 8; ++k) {
      float bk = -1e30f; int bi = 0;
      for (int i = 0; i < 128; ++i) if (sh_key[i] > bk) { bk = sh_key[i]; bi = i; }
      ids[k] = bi; ws[k] = sh_sig[bi]; wsum += ws[k]; sh_key[bi] = -1e30f;
    }
    float sc = route_scale / (wsum + 1e-20f);
    for (int k = 0; k < 8; ++k) { topk_ids[m * 8 + k] = ids[k]; topk_w[m * 8 + k] = ws[k] * sc; }
  }
}

// 7. Exact CausalConv with verify history recording (for lossless speculative decoding rollback!)
//    hist layout per conv: [11, C] (slots 0..2 = pre-verify tail[0..2], slots 3..3+M-1 = x[0..M-1])
extern "C" __global__ void inkling_causal_conv_hist_f16(
    const half*  __restrict__ x,
    half*        __restrict__ tail,       // [3, C]
    half*        __restrict__ hist,       // [11, C]
    const float* __restrict__ w_static,   // [C, 4]
    const float* __restrict__ dyn_taps,   // [M, 8, 4] or NULL
    half*        __restrict__ out,        // [M, C]
    int M, int C, int head_dim)
{
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  int h = c / head_dim;
  half h0 = tail[0 * C + c], h1 = tail[1 * C + c], h2 = tail[2 * C + c];
  hist[0 * C + c] = h0; hist[1 * C + c] = h1; hist[2 * C + c] = h2;
  float t0 = __half2float(h0), t1 = __half2float(h1), t2 = __half2float(h2);
  float w0 = w_static[c * 4 + 0], w1 = w_static[c * 4 + 1], w2 = w_static[c * 4 + 2], w3 = w_static[c * 4 + 3];
  for (int m = 0; m < M; ++m) {
    half cur_h = x[(size_t)m * C + c];
    hist[(size_t)(3 + m) * C + c] = cur_h;
    float cur = __half2float(cur_h);
    float y;
    if (dyn_taps != nullptr) {
      const float* dt = dyn_taps + ((size_t)m * 8 + h) * 4;
      y = (w0 + dt[3]) * t0 + (w1 + dt[2]) * t1 + (w2 + dt[1]) * t2 + (w3 + dt[0]) * cur;
    } else {
      y = w0 * t0 + w1 * t1 + w2 * t2 + w3 * cur;
    }
    out[(size_t)m * C + c] = __float2half_rn(y);
    t0 = t1; t1 = t2; t2 = cur;
  }
  tail[0 * C + c] = __float2half_rn(t0);
  tail[1 * C + c] = __float2half_rn(t1);
  tail[2 * C + c] = __float2half_rn(t2);
}

extern "C" __global__ void inkling_causal_conv_apply_hist_f32(
    const float* __restrict__ y,
    float*       __restrict__ tail,      // [3, H]
    float*       __restrict__ hist,      // [11, H]
    const float* __restrict__ w_static,  // [H, 4]
    float*       __restrict__ stack,     // [M, 7, H]
    int M, int H, int slots, int push_slot)
{
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= H) return;
  float t0 = tail[0 * H + c], t1 = tail[1 * H + c], t2 = tail[2 * H + c];
  hist[0 * H + c] = t0; hist[1 * H + c] = t1; hist[2 * H + c] = t2;
  float w0 = w_static[c * 4 + 0], w1 = w_static[c * 4 + 1], w2 = w_static[c * 4 + 2], w3 = w_static[c * 4 + 3];
  for (int m = 0; m < M; ++m) {
    float cur = y[(size_t)m * H + c];
    hist[(size_t)(3 + m) * H + c] = cur;
    float cv = w0 * t0 + w1 * t1 + w2 * t2 + w3 * cur;
    float* st = stack + (size_t)m * slots * H;
    if (push_slot >= 0) { st[(size_t)push_slot * H + c] = st[c]; st[c] = cv; }
    else { st[c] += cv; }
    t0 = t1; t1 = t2; t2 = cur;
  }
  tail[0 * H + c] = t0; tail[1 * H + c] = t1; tail[2 * H + c] = t2;
}

// 8. Commit exact conv tails for n_acc in 1..8 across ALL 48 layers in ONE 10us launch!
//    tails_f16: [N_f16, 3, C16], hist_f16: [N_f16, 11, C16]; tails_f32: [N_f32, 3, C32], hist_f32: [N_f32, 11, C32]
extern "C" __global__ void inkling_conv_tails_commit(
    half*        __restrict__ tails_f16,
    const half*  __restrict__ hist_f16,
    int n_f16, int C16,
    float*       __restrict__ tails_f32,
    const float* __restrict__ hist_f32,
    int n_f32, int C32,
    int n_acc)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int tot16 = n_f16 * C16;
  int tot32 = n_f32 * C32;
  if (idx < tot16) {
    int item = idx / C16, c = idx - item * C16;
    const half* hs = hist_f16  + (size_t)item * 11 * C16 + c;
    half*       td = tails_f16 + (size_t)item *  3 * C16 + c;
    td[0 * C16] = hs[(size_t)(n_acc + 0) * C16];
    td[1 * C16] = hs[(size_t)(n_acc + 1) * C16];
    td[2 * C16] = hs[(size_t)(n_acc + 2) * C16];
  }
  if (idx < tot32) {
    int item = idx / C32, c = idx - item * C32;
    const float* hs = hist_f32  + (size_t)item * 11 * C32 + c;
    float*       td = tails_f32 + (size_t)item *  3 * C32 + c;
    td[0 * C32] = hs[(size_t)(n_acc + 0) * C32];
    td[1 * C32] = hs[(size_t)(n_acc + 1) * C32];
    td[2 * C32] = hs[(size_t)(n_acc + 2) * C32];
  }
}

// 9. Capture target running state (stack[m, 0, c] FP32 -> taps[m, tap_i, c] FP16) OR final norm FP16 -> taps[m, 3, c]
extern "C" __global__ void inkling_capture_tap_stack_f16(
    const float* __restrict__ stack, half* __restrict__ taps,
    int M, int slots, int H, int tap_i)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= M * H) return;
  int m = idx / H, c = idx - m * H;
  taps[((size_t)m * 4 + tap_i) * H + c] = __float2half_rn(stack[(size_t)m * slots * H + c]);
}

extern "C" __global__ void inkling_capture_tap_f16(
    const half* __restrict__ src, half* __restrict__ taps,
    int M, int H, int tap_i)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= M * H) return;
  int m = idx / H, c = idx - m * H;
  taps[((size_t)m * 4 + tap_i) * H + c] = src[(size_t)m * H + c];
}

// 10. Multi-row final collapse + norm for M tokens (M=1..8 for speculative verification & tap 3 capture!)
//     Grid: (M, 1, 1), Block: (256, 1, 1) -> writes out[M, H] FP16!
extern "C" __global__ void inkling_final_collapse_norm_multi_f16(
    const float* __restrict__ stack,   // [M, 7, H]
    const float* __restrict__ q_out,   // [H]
    const float* __restrict__ norm_w,  // [H]
    half*        __restrict__ out,     // [M, H]
    int slots, int H, float eps)
{
  const int m = blockIdx.x, t = threadIdx.x;
  const float* st = stack + (size_t)m * slots * H;
  __shared__ float sm[16], sh_w[6], sh_inv[6];
  float qv[9];
  #pragma unroll
  for (int k = 0; k < 9; ++k) qv[k] = q_out[k * 256 + t];
  const int n_src = 5; // blocks 1..4 + slot 0
  for (int s = 0; s < n_src; ++s) {
    int sl = (s < 4) ? (1 + s) : 0;
    const float* sp = st + (size_t)sl * H;
    float ss = 0.0f, dq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
      float v = sp[k * 256 + t];
      ss = fmaf(v, v, ss); dq = fmaf(v, qv[k], dq);
    }
    float inv = rsqrtf(block_sum_256(ss, sm) / (float)H + eps);
    float dot = block_sum_256(dq, sm);
    if (t == 0) { sh_inv[s] = inv; sh_w[s] = dot * inv * rsqrtf((float)H); }
    __syncthreads();
  }
  if (t == 0) {
    float mx = sh_w[0];
    for (int s = 1; s < n_src; ++s) mx = fmaxf(mx, sh_w[s]);
    float smw = 0.0f;
    for (int s = 0; s < n_src; ++s) { sh_w[s] = expf(sh_w[s] - mx); smw += sh_w[s]; }
    float inv_sm = 1.0f / smw;
    for (int s = 0; s < n_src; ++s) sh_w[s] *= inv_sm * sh_inv[s];
  }
  __syncthreads();
  float yr[9] = {};
  for (int s = 0; s < n_src; ++s) {
    int sl = (s < 4) ? (1 + s) : 0;
    const float* sp = st + (size_t)sl * H;
    float w = sh_w[s];
    #pragma unroll
    for (int k = 0; k < 9; ++k) yr[k] = fmaf(w, sp[k * 256 + t], yr[k]);
  }
  float ss = 0.0f;
  #pragma unroll
  for (int k = 0; k < 9; ++k) ss = fmaf(yr[k], yr[k], ss);
  float inv = rsqrtf(block_sum_256(ss, sm) / (float)H + eps);
  half* dst = out + (size_t)m * H;
  #pragma unroll
  for (int k = 0; k < 9; ++k) {
    int ch = k * 256 + t;
    dst[ch] = __float2half_rn(yr[k] * inv * norm_w[ch]);
  }
}
// === INKLING_REL_B8 ===
// Zero-spill batched M=8 global KV attention for Inkling-2-Mini (gqa=3)!
// 256 threads = 2 warp-groups (wg=0: tokens 0..3, wg=1: tokens 4..7)!
// Each warp-group packs 4 tokens x 3 Q-heads = 12 rows into ONE m16n8k16 MMA (4x TC utilization!),
// splits D=128 across 4 warps (32 dims/warp -> o_frag[4][4] = ONLY 16 floats -> ZERO SPILL!),
// and wg=0 decodes K WHILE wg=1 decodes V concurrently (8x less 200k KV GDDR7 traffic)!
template <int K_BITS, int V_BITS>
__global__ __launch_bounds__(256, 2)
void inkling_paged_attn_tc_h32_rel_b8_ind(
    const half*    __restrict__ q_in,
    const uint8_t* __restrict__ k_pages,
    const uint8_t* __restrict__ v_pages,
    const half*    __restrict__ k_sink,
    const half*    __restrict__ v_sink,
    const half*    __restrict__ k_recent,
    const half*    __restrict__ v_recent,
    const half*    __restrict__ rel_table,   // [M, 24, rel_extent]
    float*         __restrict__ part_o,
    float*         __restrict__ part_ml,
    const int32_t* __restrict__ d_state,
    int M_total, int num_q_heads, int num_kv_heads, int rel_extent,
    int n_sinks, int n_recent, int num_splits, float sm_scale, float compand_a)
{
  const int kvh = blockIdx.x, split = blockIdx.y, m_blk = blockIdx.z;
  const int tid = threadIdx.x, wg = tid >> 7, ltid = tid & 127;
  const int wid = ltid >> 5, lane = ltid & 31, gid = lane >> 2, t4 = lane & 3;
  const int gqa = num_q_heads / num_kv_heads; // 3 for Inkling-2-Mini
  const int pos0 = d_state[0], total_seqlen = d_state[1];
  const bool ov_full = (d_state[2] > 0);
  const int m0 = m_blk * 8 + wg * 4;
  const int max_eff_len = ov_full ? total_seqlen : min(total_seqlen, pos0 + min(M_total, (m_blk + 1) * 8));
  const int num_pages = (max_eff_len + 31) >> 5;
  const int recent_start = (n_recent > 0) ? max(n_sinks, total_seqlen - n_recent) : total_seqlen;

  int p_chunk = (num_pages + num_splits - 1) / num_splits;
  int pg0 = split * p_chunk, pg1 = min(num_pages, pg0 + p_chunk);
  if (pg0 >= pg1) {
    if (ltid < 12) {
      int tm = ltid / 3, r = ltid % 3, m = m0 + tm;
      if (m < M_total && r < gqa) {
        int qh = kvh * gqa + r;
        size_t ml_idx = (((size_t)m * num_q_heads + qh) * num_splits + split) * 2;
        part_ml[ml_idx] = -1e30f; part_ml[ml_idx + 1] = 0.0f;
      }
    }
    return;
  }

  __shared__ half sh_k[32][136];
  __shared__ half sh_vt[128][34];
  __shared__ float sh_s[2][16][36];
  __shared__ half  sh_p[2][16][36];
  __shared__ float sh_m[2][16], sh_l[2][16], sh_alpha[2][16];
  __shared__ half2 sh_klut[lut_h2_elems<K_BITS>()];
  __shared__ half2 sh_vlut[lut_h2_elems<V_BITS>()];

  if (wg == 0) init_lut<K_BITS>(sh_klut, ltid, compand_a);
  if constexpr (V_BITS != K_BITS) { if (wg == 1) init_lut<V_BITS>(sh_vlut, ltid, compand_a); }
  const half2* vlut_ptr = (V_BITS == K_BITS) ? sh_klut : sh_vlut;

  // Rotate & pack 4 tokens x 3 Q-heads = 12 rows per wg using sh_k[wg*16 + row] temporarily!
  constexpr float LOG2E = 1.4426950408889634f;
  float qs = sm_scale * LOG2E;
  for (int row = wid; row < 16; row += 4) {
    int tm = row / 3, r = row % 3, m = m0 + tm;
    if (row < 12 && m < M_total && r < gqa) {
      int qh = kvh * gqa + r;
      const half2* qp = (const half2*)(q_in + ((size_t)m * num_q_heads + qh) * 128);
      half2 qx01 = qp[lane * 2], qx23 = qp[lane * 2 + 1];
      float q0 = __half2float(__low2half(qx01)), q1 = __half2float(__high2half(qx01));
      float q2 = __half2float(__low2half(qx23)), q3 = __half2float(__high2half(qx23));
      had32_128(q0, q1, q2, q3, lane);
      ((half2*)sh_k[wg * 16 + row])[lane * 2]     = __floats2half2_rn(q0 * qs, q1 * qs);
      ((half2*)sh_k[wg * 16 + row])[lane * 2 + 1] = __floats2half2_rn(q2 * qs, q3 * qs);
    } else {
      ((half2*)sh_k[wg * 16 + row])[lane * 2]     = __floats2half2_rn(0.0f, 0.0f);
      ((half2*)sh_k[wg * 16 + row])[lane * 2 + 1] = __floats2half2_rn(0.0f, 0.0f);
    }
  }
  if (ltid < 16) { sh_m[wg][ltid] = -1e30f; sh_l[wg][ltid] = 0.0f; sh_alpha[wg][ltid] = 1.0f; }
  __syncthreads();

  uint32_t q_frag[8][4];
  #pragma unroll
  for (int ks = 0; ks < 8; ++ks) {
    int c0 = ks * 16 + t4 * 2;
    q_frag[ks][0] = *reinterpret_cast<const uint32_t*>(&sh_k[wg * 16 + gid    ][c0]);
    q_frag[ks][1] = *reinterpret_cast<const uint32_t*>(&sh_k[wg * 16 + gid + 8][c0]);
    q_frag[ks][2] = *reinterpret_cast<const uint32_t*>(&sh_k[wg * 16 + gid    ][c0 + 8]);
    q_frag[ks][3] = *reinterpret_cast<const uint32_t*>(&sh_k[wg * 16 + gid + 8][c0 + 8]);
  }
  __syncthreads();

  float o_frag[4][4] = {};
  const int my_slot = ltid >> 2, my_sg = ltid & 3, k_row = wid * 8 + gid;
  RawSubgroup<K_BITS> k_reg;
  RawSubgroup<V_BITS> v_reg;
  if (wg == 0) k_reg = load_subgroup_reg<K_BITS>(k_pages + ((size_t)pg0 * num_kv_heads + kvh) * page_bytes<K_BITS>(), ltid);
  else         v_reg = load_subgroup_reg<V_BITS>(v_pages + ((size_t)pg0 * num_kv_heads + kvh) * page_bytes<V_BITS>(), ltid);

  for (int pg = pg0; pg < pg1; ++pg) {
    const int base = pg << 5;
    const int pg_lim = min(32, max_eff_len - base);
    const bool has_special = (base < n_sinks && k_sink != nullptr) || (base + 31 >= recent_start && k_recent != nullptr);

    if (wg == 0) {
      if constexpr (K_BITS == 16) {
        uint4 z4 = make_uint4(0, 0, 0, 0);
        int i0 = ltid, i1 = ltid + 128, i2 = ltid + 256, i3 = ltid + 384;
        reinterpret_cast<uint4*>(sh_k[i0 >> 4])[i0 & 15] = ((i0 >> 4) < pg_lim) ? k_reg.d0 : z4;
        reinterpret_cast<uint4*>(sh_k[i1 >> 4])[i1 & 15] = ((i1 >> 4) < pg_lim) ? k_reg.d1 : z4;
        reinterpret_cast<uint4*>(sh_k[i2 >> 4])[i2 & 15] = ((i2 >> 4) < pg_lim) ? k_reg.d2 : z4;
        reinterpret_cast<uint4*>(sh_k[i3 >> 4])[i3 & 15] = ((i3 >> 4) < pg_lim) ? k_reg.d3 : z4;
      } else {
        uint4* dst = reinterpret_cast<uint4*>(sh_k[my_slot] + my_sg * 32);
        if (my_slot < pg_lim) {
          half2 kh[16];
          decode_subgroup_16h2<K_BITS>(k_reg, sh_klut, kh);
          dst[0] = *reinterpret_cast<uint4*>(&kh[0]); dst[1] = *reinterpret_cast<uint4*>(&kh[4]);
          dst[2] = *reinterpret_cast<uint4*>(&kh[8]); dst[3] = *reinterpret_cast<uint4*>(&kh[12]);
        } else { uint4 z4 = make_uint4(0, 0, 0, 0); dst[0] = z4; dst[1] = z4; dst[2] = z4; dst[3] = z4; }
      }
      if (has_special) {
        int p = base + my_slot;
        if (p < base + pg_lim) {
          const half* src_k = nullptr;
          if (p < n_sinks && k_sink != nullptr) src_k = k_sink + ((size_t)p * num_kv_heads + kvh) * 128 + my_sg * 32;
          else if (p >= recent_start && k_recent != nullptr) src_k = k_recent + ((size_t)(p % n_recent) * num_kv_heads + kvh) * 128 + my_sg * 32;
          if (src_k) {
            const uint4* s4 = reinterpret_cast<const uint4*>(src_k);
            uint4* d4 = reinterpret_cast<uint4*>(sh_k[my_slot] + my_sg * 32);
            d4[0] = s4[0]; d4[1] = s4[1]; d4[2] = s4[2]; d4[3] = s4[3];
          }
        }
      }
    } else {
      if constexpr (V_BITS == 16) {
        auto scatter_u4 = [&](int idx, uint4 u) {
          int slot = idx >> 4, d0 = (idx & 15) * 8;
          if (slot >= pg_lim) u = make_uint4(0, 0, 0, 0);
          const half* hp = reinterpret_cast<const half*>(&u);
          #pragma unroll
          for (int j = 0; j < 8; ++j) sh_vt[d0 + j][slot] = hp[j];
        };
        scatter_u4(ltid, v_reg.d0); scatter_u4(ltid + 128, v_reg.d1);
        scatter_u4(ltid + 256, v_reg.d2); scatter_u4(ltid + 384, v_reg.d3);
      } else {
        half2 vh[16];
        if (my_slot < pg_lim) decode_subgroup_16h2<V_BITS>(v_reg, vlut_ptr, vh);
        else {
          #pragma unroll
          for (int j = 0; j < 16; ++j) vh[j] = __floats2half2_rn(0.0f, 0.0f);
        }
        const uint32_t* vu = reinterpret_cast<const uint32_t*>(vh);
        int d0 = my_sg * 32, slot_even = my_slot & ~1;
        bool is_odd = (my_slot & 1) != 0;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
          uint32_t mine = vu[j], peer = __shfl_xor_sync(0xffffffffu, mine, 4);
          uint32_t lo = is_odd ? (peer >> 16) : (mine & 0xffffu);
          uint32_t hi = is_odd ? (mine & 0xffff0000u) : ((peer & 0xffffu) << 16);
          *reinterpret_cast<uint32_t*>(&sh_vt[d0 + j * 2 + (is_odd ? 1 : 0)][slot_even]) = lo | hi;
        }
      }
      if (has_special) {
        int p = base + my_slot;
        if (p < base + pg_lim) {
          const half* src_v = nullptr;
          if (p < n_sinks && v_sink != nullptr) src_v = v_sink + ((size_t)p * num_kv_heads + kvh) * 128 + my_sg * 32;
          else if (p >= recent_start && v_recent != nullptr) src_v = v_recent + ((size_t)(p % n_recent) * num_kv_heads + kvh) * 128 + my_sg * 32;
          if (src_v) { int d0 = my_sg * 32; for (int j = 0; j < 32; ++j) sh_vt[d0 + j][my_slot] = src_v[j]; }
        }
      }
    }
    __syncthreads();

    if (pg + 1 < pg1) {
      size_t nxt_idx = (size_t)(pg + 1) * num_kv_heads + kvh;
      if (wg == 0) k_reg = load_subgroup_reg<K_BITS>(k_pages + nxt_idx * page_bytes<K_BITS>(), ltid);
      else         v_reg = load_subgroup_reg<V_BITS>(v_pages + nxt_idx * page_bytes<V_BITS>(), ltid);
    }

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      int c0 = ks * 16 + t4 * 2;
      uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_k[k_row][c0]);
      uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_k[k_row][c0 + 8]);
      mma_m16n8k16_f32_f16(s0, s1, s2, s3, q_frag[ks][0], q_frag[ks][1], q_frag[ks][2], q_frag[ks][3], b0, b1);
    }
    int col0 = wid * 8 + t4 * 2;
    sh_s[wg][gid    ][col0    ] = s0; sh_s[wg][gid    ][col0 + 1] = s1;
    sh_s[wg][gid + 8][col0    ] = s2; sh_s[wg][gid + 8][col0 + 1] = s3;
    __syncthreads();

    // Softmax for 12 rows (3 rows/warp) with per-token causal mask + exact rel_bias!
    #pragma unroll
    for (int ri = 0; ri < 3; ++ri) {
      int row = wid * 3 + ri;
      int tm = row / 3, r = row % 3, m = m0 + tm;
      if (m < M_total && r < gqa) {
        int cur_pos = ov_full ? (total_seqlen - 1) : (pos0 + m);
        int lim_r = max(0, min(32, cur_pos + 1 - base));
        if (lim_r > 0) {
          float sv = -1e30f;
          if (lane < lim_r) {
            sv = sh_s[wg][row][lane];
            int dist = cur_pos - (base + lane);
            if (dist < rel_extent) {
              int qh = kvh * gqa + r;
              sv += __half2float(rel_table[((size_t)m * num_q_heads + qh) * rel_extent + dist]) * LOG2E;
            }
          }
          float rmax = sv;
          #pragma unroll
          for (int o = 16; o > 0; o >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, o));
          float m_old = sh_m[wg][row], m_new = fmaxf(m_old, rmax);
          float alpha = exp2f(m_old - m_new);
          float pv = (lane < lim_r) ? exp2f(sv - m_new) : 0.0f;
          float lsum = pv;
          #pragma unroll
          for (int o = 16; o > 0; o >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, o);
          if (lane == 0) { sh_m[wg][row] = m_new; sh_l[wg][row] = fmaf(sh_l[wg][row], alpha, lsum); sh_alpha[wg][row] = alpha; }
          sh_p[wg][row][lane] = __float2half_rn(pv);
        } else {
          if (lane == 0) sh_alpha[wg][row] = 1.0f;
          sh_p[wg][row][lane] = __float2half_rn(0.0f);
        }
      } else {
        if (lane == 0) sh_alpha[wg][row] = 1.0f;
        sh_p[wg][row][lane] = __float2half_rn(0.0f);
      }
    }
    if (wid == 0 && lane < 4) sh_alpha[wg][12 + lane] = 1.0f;
    if (wid == 0) { sh_p[wg][12][lane] = __float2half_rn(0.0f); sh_p[wg][13][lane] = __float2half_rn(0.0f); sh_p[wg][14][lane] = __float2half_rn(0.0f); sh_p[wg][15][lane] = __float2half_rn(0.0f); }
    __syncthreads();

    float a_lo = sh_alpha[wg][gid], a_hi = sh_alpha[wg][gid + 8];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      o_frag[nt][0] *= a_lo; o_frag[nt][1] *= a_lo;
      o_frag[nt][2] *= a_hi; o_frag[nt][3] *= a_hi;
    }
    #pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      int kbase = kt * 16 + t4 * 2;
      uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&sh_p[wg][gid    ][kbase]);
      uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&sh_p[wg][gid + 8][kbase]);
      uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&sh_p[wg][gid    ][kbase + 8]);
      uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&sh_p[wg][gid + 8][kbase + 8]);
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        int col = wid * 32 + nt * 8 + gid;
        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_vt[col][kbase]);
        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_vt[col][kbase + 8]);
        mma_m16n8k16_f32_f16(o_frag[nt][0], o_frag[nt][1], o_frag[nt][2], o_frag[nt][3], pa0, pa1, pa2, pa3, b0, b1);
      }
    }
    __syncthreads();
  }

  constexpr float LN2 = 0.6931471805599453f;
  // Write 12 packed rows -> [m0 + row/3, kvh*3 + row%3]
  {
    int tm0 = gid / 3, r0 = gid % 3, mm0 = m0 + tm0;
    if (gid < 12 && mm0 < M_total && r0 < gqa) {
      size_t base_r0 = (((size_t)mm0 * num_q_heads + (kvh * gqa + r0)) * num_splits + split) * 128;
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        int c = wid * 32 + nt * 8 + t4 * 2;
        part_o[base_r0 + c] = o_frag[nt][0]; part_o[base_r0 + c + 1] = o_frag[nt][1];
      }
    }
    int rhi = gid + 8;
    int tm1 = rhi / 3, r1 = rhi % 3, mm1 = m0 + tm1;
    if (rhi < 12 && mm1 < M_total && r1 < gqa) {
      size_t base_r1 = (((size_t)mm1 * num_q_heads + (kvh * gqa + r1)) * num_splits + split) * 128;
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        int c = wid * 32 + nt * 8 + t4 * 2;
        part_o[base_r1 + c] = o_frag[nt][2]; part_o[base_r1 + c + 1] = o_frag[nt][3];
      }
    }
    if (ltid < 12) {
      int tm = ltid / 3, r = ltid % 3, mm = m0 + tm;
      if (mm < M_total && r < gqa) {
        int qh = kvh * gqa + r;
        size_t ml_idx = (((size_t)mm * num_q_heads + qh) * num_splits + split) * 2;
        part_ml[ml_idx + 0] = sh_m[wg][ltid] * LN2; part_ml[ml_idx + 1] = sh_l[wg][ltid];
      }
    }
  }
}

#define INST_INK_B8(KB, VB)   template __global__ void inkling_paged_attn_tc_h32_rel_b8_ind<KB, VB>(     const half*, const uint8_t*, const uint8_t*, const half*, const half*, const half*, const half*, const half*,     float*, float*, const int32_t*, int, int, int, int, int, int, int, float, float);

INST_INK_B8(16, 16)
INST_INK_B8(8, 8)
INST_INK_B8(4, 4)
INST_INK_B8(4, 3)
INST_INK_B8(4, 2)
INST_INK_B8(3, 2)
INST_INK_B8(2, 2)
