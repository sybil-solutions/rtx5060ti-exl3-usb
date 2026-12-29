#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>
#include "/home/ser/exllamav3/exllamav3/exllamav3_ext/cache/lmq.cuh"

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
    v0 = fmaf(v0, sgn, o0);
    v1 = fmaf(v1, sgn, o1);
    v2 = fmaf(v2, sgn, o2);
    v3 = fmaf(v3, sgn, o3);
  }
}

__device__ __forceinline__ void had32_128(float& v0, float& v1, float& v2, float& v3, int lane) {
  constexpr float r32 = 0.17677669529663688110f;
  had4_reg(v0, v1, v2, v3);
  had8_sub(v0, v1, v2, v3, lane);
  v0 *= r32; v1 *= r32; v2 *= r32; v3 *= r32;
}

extern "C" __global__ void rmsnorm_f32_to_f16(
    const float* __restrict__ x,
    const float* __restrict__ w,
    half* __restrict__ out,
    int hidden, float eps)
{
  int row = blockIdx.x;
  const float* xr = x + (size_t)row * hidden;
  half* yr = out + (size_t)row * hidden;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
    float v = xr[i];
    ss = fmaf(v, v, ss);
  }
  __shared__ float smem[32];
  int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if (lane == 0) smem[wid] = ss;
  __syncthreads();
  if (wid == 0) {
    ss = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) smem[0] = rsqrtf(ss / (float)hidden + eps);
  }
  __syncthreads();
  float inv = smem[0];
  if (w != nullptr) {
    for (int i = threadIdx.x; i < hidden; i += blockDim.x)
      yr[i] = __float2half_rn(xr[i] * inv * w[i]);
  } else {
    for (int i = threadIdx.x; i < hidden; i += blockDim.x)
      yr[i] = __float2half_rn(xr[i] * inv);
  }
}

extern "C" __global__ void rmsnorm_unweighted_f32_inplace(
    float* __restrict__ x, int hidden, float eps)
{
  int row = blockIdx.x;
  float* xr = x + (size_t)row * hidden;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
    float v = xr[i];
    ss = fmaf(v, v, ss);
  }
  __shared__ float smem[32];
  int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if (lane == 0) smem[wid] = ss;
  __syncthreads();
  if (wid == 0) {
    ss = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) smem[0] = rsqrtf(ss / (float)hidden + eps);
  }
  __syncthreads();
  float inv = smem[0];
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) xr[i] *= inv;
}

extern "C" __global__ void rmsnorm_post_add_f32(
    float* __restrict__ resid,
    const float* __restrict__ sub,
    const float* __restrict__ w,
    int hidden, float eps)
{
  int row = blockIdx.x;
  float* rr = resid + (size_t)row * hidden;
  const float* sr = sub + (size_t)row * hidden;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
    float v = sr[i];
    ss = fmaf(v, v, ss);
  }
  __shared__ float smem[32];
  int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if (lane == 0) smem[wid] = ss;
  __syncthreads();
  if (wid == 0) {
    ss = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) smem[0] = rsqrtf(ss / (float)hidden + eps);
  }
  __syncthreads();
  float inv = smem[0];
  for (int i = threadIdx.x; i < hidden; i += blockDim.x)
    rr[i] = fmaf(sr[i] * inv, w[i], rr[i]);
}

extern "C" __global__ void qk_norm_rope_f16(
    half* __restrict__ q,
    half* __restrict__ k,
    int num_q_heads, int num_kv_heads,
    int pos0, float eps, float rope_theta)
{
  int h = blockIdx.x;
  int m = blockIdx.y;
  int tid = threadIdx.x;
  half* ptr = (h < num_q_heads)
    ? (q + ((size_t)m * num_q_heads + h) * 128)
    : (k + ((size_t)m * num_kv_heads + (h - num_q_heads)) * 128);

  float v0 = __half2float(ptr[tid]);
  float v1 = __half2float(ptr[tid + 64]);
  float ss = v0 * v0 + v1 * v1;
  __shared__ float ws[2];
  int lane = tid & 31, wid = tid >> 5;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if (lane == 0) ws[wid] = ss;
  __syncthreads();
  float inv = rsqrtf((ws[0] + ws[1]) * (1.0f / 128.0f) + eps);
  v0 *= inv; v1 *= inv;

  if (rope_theta > 0.0f) {
    float freq = powf(rope_theta, -2.0f * (float)tid / 128.0f);
    float ang = (float)(pos0 + m) * freq;
    float c, s;
    __sincosf(ang, &s, &c);
    float r0 = v0 * c - v1 * s;
    float r1 = v1 * c + v0 * s;
    v0 = r0; v1 = r1;
  }
  ptr[tid] = __float2half_rn(v0);
  ptr[tid + 64] = __float2half_rn(v1);
}

extern "C" __global__ void swa_kv_store_f16(
    const half* __restrict__ k_in,
    const half* __restrict__ v_in,
    half* __restrict__ k_ring,
    half* __restrict__ v_ring,
    int num_kv_heads, int window, int pos0, int M)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = M * num_kv_heads * 128;
  if (idx >= total) return;
  int stride = num_kv_heads * 128;
  int m = idx / stride;
  int rem = idx - m * stride;
  int slot = (pos0 + m) % window;
  k_ring[(size_t)slot * stride + rem] = k_in[idx];
  v_ring[(size_t)slot * stride + rem] = v_in[idx];
}

extern "C" __global__ void swa_attn_gqa16_gate_f16(
    const half* __restrict__ q_in,
    const half* __restrict__ g_in,
    const half* __restrict__ k_ring,
    const half* __restrict__ v_ring,
    half* __restrict__ out,
    int num_q_heads, int num_kv_heads, int window, int pos0, float sm_scale)
{
  const int kvh = blockIdx.x;
  const int m = blockIdx.y;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int gqa = num_q_heads / num_kv_heads;
  const int qh = kvh * gqa + wid;
  const int cur_pos = pos0 + m;
  const int start_p = max(0, cur_pos - window + 1);
  const int ntok = cur_pos - start_p + 1;

  const half* qp = q_in + ((size_t)m * num_q_heads + qh) * 128 + lane * 4;
  float q0 = __half2float(qp[0]) * sm_scale;
  float q1 = __half2float(qp[1]) * sm_scale;
  float q2 = __half2float(qp[2]) * sm_scale;
  float q3 = __half2float(qp[3]) * sm_scale;

  __shared__ half sh_k[16][128];
  __shared__ half sh_v[16][128];

  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  float m_max = -1e30f, l_sum = 0.0f;

  const int kv_stride = num_kv_heads * 128;
  for (int base = 0; base < ntok; base += 16) {
    int t = base + wid;
    if (t < ntok) {
      int slot = (start_p + t) % window;
      const half2* kp = (const half2*)(k_ring + (size_t)slot * kv_stride + kvh * 128);
      const half2* vp = (const half2*)(v_ring + (size_t)slot * kv_stride + kvh * 128);
      ((half2*)sh_k[wid])[lane * 2]     = kp[lane * 2];
      ((half2*)sh_k[wid])[lane * 2 + 1] = kp[lane * 2 + 1];
      ((half2*)sh_v[wid])[lane * 2]     = vp[lane * 2];
      ((half2*)sh_v[wid])[lane * 2 + 1] = vp[lane * 2 + 1];
    }
    __syncthreads();

    int lim = min(16, ntok - base);
    for (int j = 0; j < lim; ++j) {
      half2 k01 = ((const half2*)sh_k[j])[lane * 2];
      half2 k23 = ((const half2*)sh_k[j])[lane * 2 + 1];
      float dot = fmaf(q0, __half2float(__low2half(k01)),
                  fmaf(q1, __half2float(__high2half(k01)),
                  fmaf(q2, __half2float(__low2half(k23)),
                       q3 * __half2float(__high2half(k23)))));
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);

      float m_new = fmaxf(m_max, dot);
      float alpha = expf(m_max - m_new);
      float p = expf(dot - m_new);
      l_sum = fmaf(l_sum, alpha, p);
      m_max = m_new;

      half2 v01 = ((const half2*)sh_v[j])[lane * 2];
      half2 v23 = ((const half2*)sh_v[j])[lane * 2 + 1];
      o0 = fmaf(o0, alpha, p * __half2float(__low2half(v01)));
      o1 = fmaf(o1, alpha, p * __half2float(__high2half(v01)));
      o2 = fmaf(o2, alpha, p * __half2float(__low2half(v23)));
      o3 = fmaf(o3, alpha, p * __half2float(__high2half(v23)));
    }
    __syncthreads();
  }

  float inv_l = 1.0f / l_sum;
  o0 *= inv_l; o1 *= inv_l; o2 *= inv_l; o3 *= inv_l;

  const half* gp = g_in + ((size_t)m * num_q_heads + qh) * 128 + lane * 4;
  auto sig = [](float x) { return 1.0f / (1.0f + expf(-x)); };
  o0 *= sig(__half2float(gp[0]));
  o1 *= sig(__half2float(gp[1]));
  o2 *= sig(__half2float(gp[2]));
  o3 *= sig(__half2float(gp[3]));

  half* op = out + ((size_t)m * num_q_heads + qh) * 128 + lane * 4;
  op[0] = __float2half_rn(o0);
  op[1] = __float2half_rn(o1);
  op[2] = __float2half_rn(o2);
  op[3] = __float2half_rn(o3);
}

template <int BITS>
__device__ __forceinline__ void pack_h32_128(
    float v0, float v1, float v2, float v3,
    uint32_t* __restrict__ out_u32,
    half* __restrict__ out_scales,
    uint32_t* __restrict__ sh_pack,
    int lane, float compand_a)
{
  const int sg = lane >> 3;
  const int sl = lane & 7;
  if (lane < 4 * BITS) sh_pack[lane] = 0;
  __syncwarp();

  float s = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))) + 1e-10f;
  #pragma unroll
  for (int o = 1; o < 8; o <<= 1) s = fmaxf(s, __shfl_xor_sync(0xffffffffu, s, o));
  float inv_s = 1.0f / s;

  uint32_t q0, q1, q2, q3;
  if (compand_a > 0.0f) {
    LMCubic<BITS> lm(compand_a);
    q0 = lm.encode(v0 * inv_s);
    q1 = lm.encode(v1 * inv_s);
    q2 = lm.encode(v2 * inv_s);
    q3 = lm.encode(v3 * inv_s);
  } else {
    constexpr float mf = (float)(1 << (BITS - 1));
    constexpr int qmax = (1 << BITS) - 1;
    auto qf = [&](float v) -> uint32_t {
      int q = __float2int_rd(fmaf(v * inv_s, mf, mf));
      return (uint32_t)max(0, min(qmax, q));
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

template <int BITS>
__device__ __forceinline__ void unpack_h32_128_reg(
    const uint32_t* __restrict__ in_u32,
    const half* __restrict__ in_scales,
    float& v0, float& v1, float& v2, float& v3,
    int lane, float compand_a)
{
  const int sg = lane >> 3;
  const int sl = lane & 7;
  const float s = __half2float(in_scales[sg]);
  const int bit_pos = sl * 4 * BITS;
  const int widx = bit_pos >> 5;
  const int boff = bit_pos & 31;
  const uint32_t* gp = in_u32 + sg * BITS;
  uint32_t w0 = __ldg(&gp[widx]);
  uint32_t w1 = (boff + 4 * BITS > 32) ? __ldg(&gp[widx + 1]) : 0u;
  uint32_t bits = __funnelshift_r(w0, w1, boff);
  constexpr uint32_t mask = (1u << BITS) - 1u;
  int q0 = (int)(bits & mask);
  int q1 = (int)((bits >> BITS) & mask);
  int q2 = (int)((bits >> (2 * BITS)) & mask);
  int q3 = (int)((bits >> (3 * BITS)) & mask);

  if (compand_a > 0.0f) {
    LMCubic<BITS> lm(compand_a);
    v0 = lm.decode(q0) * s;
    v1 = lm.decode(q1) * s;
    v2 = lm.decode(q2) * s;
    v3 = lm.decode(q3) * s;
  } else {
    constexpr float inv_n = 1.0f / (float)(1 << BITS);
    v0 = fmaf(2.0f * q0 + 1.0f, inv_n, -1.0f) * s;
    v1 = fmaf(2.0f * q1 + 1.0f, inv_n, -1.0f) * s;
    v2 = fmaf(2.0f * q2 + 1.0f, inv_n, -1.0f) * s;
    v3 = fmaf(2.0f * q3 + 1.0f, inv_n, -1.0f) * s;
  }
}

template <int K_BITS, int V_BITS>
__global__ void global_kv_store_hybrid(
    const half* __restrict__ k_in,
    const half* __restrict__ v_in,
    uint32_t* __restrict__ k_q,
    half* __restrict__ k_sc,
    uint32_t* __restrict__ v_q,
    half* __restrict__ v_sc,
    half* __restrict__ k_sink,
    half* __restrict__ v_sink,
    half* __restrict__ k_recent,
    half* __restrict__ v_recent,
    int num_kv_heads, int pos0, int n_sinks, int n_recent, float compand_a)
{
  const int kvh = blockIdx.x;
  const int m = blockIdx.y;
  const int lane = threadIdx.x;
  const int pos = pos0 + m;
  const size_t h_idx = (size_t)pos * num_kv_heads + kvh;
  const size_t in_off = ((size_t)m * num_kv_heads + kvh) * 128;

  __shared__ uint32_t sh_pack[32];

  half2 kx01 = ((const half2*)(k_in + in_off))[lane * 2];
  half2 kx23 = ((const half2*)(k_in + in_off))[lane * 2 + 1];
  float kv0 = __half2float(__low2half(kx01)), kv1 = __half2float(__high2half(kx01));
  float kv2 = __half2float(__low2half(kx23)), kv3 = __half2float(__high2half(kx23));
  had32_128(kv0, kv1, kv2, kv3, lane);

  if (pos < n_sinks && k_sink != nullptr) {
    half2* sp = (half2*)(k_sink + ((size_t)pos * num_kv_heads + kvh) * 128);
    sp[lane * 2]     = __floats2half2_rn(kv0, kv1);
    sp[lane * 2 + 1] = __floats2half2_rn(kv2, kv3);
  }
  if (n_recent > 0 && k_recent != nullptr) {
    int rslot = pos % n_recent;
    half2* rp = (half2*)(k_recent + ((size_t)rslot * num_kv_heads + kvh) * 128);
    rp[lane * 2]     = __floats2half2_rn(kv0, kv1);
    rp[lane * 2 + 1] = __floats2half2_rn(kv2, kv3);
  }
  if constexpr (K_BITS == 16) {
    half2* bp = (half2*)((half*)k_q + h_idx * 128);
    bp[lane * 2]     = __floats2half2_rn(kv0, kv1);
    bp[lane * 2 + 1] = __floats2half2_rn(kv2, kv3);
  } else {
    pack_h32_128<K_BITS>(kv0, kv1, kv2, kv3, k_q + h_idx * (4 * K_BITS), k_sc + h_idx * 4, sh_pack, lane, compand_a);
  }

  half2 vx01 = ((const half2*)(v_in + in_off))[lane * 2];
  half2 vx23 = ((const half2*)(v_in + in_off))[lane * 2 + 1];
  float vv0 = __half2float(__low2half(vx01)), vv1 = __half2float(__high2half(vx01));
  float vv2 = __half2float(__low2half(vx23)), vv3 = __half2float(__high2half(vx23));
  had32_128(vv0, vv1, vv2, vv3, lane);

  if (pos < n_sinks && v_sink != nullptr) {
    half2* sp = (half2*)(v_sink + ((size_t)pos * num_kv_heads + kvh) * 128);
    sp[lane * 2]     = __floats2half2_rn(vv0, vv1);
    sp[lane * 2 + 1] = __floats2half2_rn(vv2, vv3);
  }
  if (n_recent > 0 && v_recent != nullptr) {
    int rslot = pos % n_recent;
    half2* rp = (half2*)(v_recent + ((size_t)rslot * num_kv_heads + kvh) * 128);
    rp[lane * 2]     = __floats2half2_rn(vv0, vv1);
    rp[lane * 2 + 1] = __floats2half2_rn(vv2, vv3);
  }
  if constexpr (V_BITS == 16) {
    half2* bp = (half2*)((half*)v_q + h_idx * 128);
    bp[lane * 2]     = __floats2half2_rn(vv0, vv1);
    bp[lane * 2 + 1] = __floats2half2_rn(vv2, vv3);
  } else {
    pack_h32_128<V_BITS>(vv0, vv1, vv2, vv3, v_q + h_idx * (4 * V_BITS), v_sc + h_idx * 4, sh_pack, lane, compand_a);
  }
}

template <int K_BITS, int V_BITS>
__global__ void global_attn_splitk_h32(
    const half* __restrict__ q_in,
    const uint32_t* __restrict__ k_q,
    const half* __restrict__ k_sc,
    const uint32_t* __restrict__ v_q,
    const half* __restrict__ v_sc,
    const half* __restrict__ k_sink,
    const half* __restrict__ v_sink,
    const half* __restrict__ k_recent,
    const half* __restrict__ v_recent,
    float* __restrict__ part_o,
    float* __restrict__ part_ml,
    int num_q_heads, int num_kv_heads, int pos0, int total_seqlen,
    int n_sinks, int n_recent, int num_splits, float sm_scale, float compand_a)
{
  const int kvh = blockIdx.x;
  const int split = blockIdx.y;
  const int m = blockIdx.z;
  const int wid = threadIdx.x >> 5;   // 0..15 (1 warp per Q head)
  const int lane = threadIdx.x & 31;  // 0..31 (4 elems per lane)
  const int gqa = num_q_heads / num_kv_heads;
  const int qh = kvh * gqa + wid;
  const int cur_len = pos0 + m + 1;
  const int recent_start = (n_recent > 0) ? max(n_sinks, total_seqlen - n_recent) : total_seqlen;

  int chunk = (cur_len + num_splits - 1) / num_splits;
  int t0 = split * chunk;
  int t1 = min(cur_len, t0 + chunk);

  const size_t ml_idx = (((size_t)m * num_q_heads + qh) * num_splits + split) * 2;
  const size_t o_idx  = (((size_t)m * num_q_heads + qh) * num_splits + split) * 128;

  if (t0 >= t1) {
    if (lane == 0) { part_ml[ml_idx] = -1e30f; part_ml[ml_idx + 1] = 0.0f; }
    return;
  }

  // Rotate Q ONCE by H32 and premultiply by sm_scale * log2(e) for single-cycle hardware exp2f!
  constexpr float LOG2E = 1.4426950408889634f;
  const half2* qp = (const half2*)(q_in + ((size_t)m * num_q_heads + qh) * 128);
  half2 qx01 = qp[lane * 2], qx23 = qp[lane * 2 + 1];
  float q0 = __half2float(__low2half(qx01)), q1 = __half2float(__high2half(qx01));
  float q2 = __half2float(__low2half(qx23)), q3 = __half2float(__high2half(qx23));
  had32_128(q0, q1, q2, q3, lane);
  float qs = sm_scale * LOG2E;
  q0 *= qs; q1 *= qs; q2 *= qs; q3 *= qs;

  // BK=32 tokens per shared tile (16 KB total): 16 warps load 2 tokens each per barrier!
  __shared__ half sh_k[32][128];
  __shared__ half sh_v[32][128];

  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  float m_max = -1e30f, l_sum = 0.0f;

  auto load_tok = [&](int slot, int p) {
    bool use_sink = (p < n_sinks && k_sink != nullptr);
    bool use_rec  = (!use_sink && p >= recent_start && k_recent != nullptr);
    if (use_sink) {
      const uint64_t* kp = (const uint64_t*)(k_sink + ((size_t)p * num_kv_heads + kvh) * 128);
      const uint64_t* vp = (const uint64_t*)(v_sink + ((size_t)p * num_kv_heads + kvh) * 128);
      ((uint64_t*)sh_k[slot])[lane] = kp[lane];
      ((uint64_t*)sh_v[slot])[lane] = vp[lane];
    } else if (use_rec) {
      int rslot = p % n_recent;
      const uint64_t* kp = (const uint64_t*)(k_recent + ((size_t)rslot * num_kv_heads + kvh) * 128);
      const uint64_t* vp = (const uint64_t*)(v_recent + ((size_t)rslot * num_kv_heads + kvh) * 128);
      ((uint64_t*)sh_k[slot])[lane] = kp[lane];
      ((uint64_t*)sh_v[slot])[lane] = vp[lane];
    } else {
      size_t h_idx = (size_t)p * num_kv_heads + kvh;
      if constexpr (K_BITS == 16) {
        const uint64_t* kp = (const uint64_t*)((const half*)k_q + h_idx * 128);
        ((uint64_t*)sh_k[slot])[lane] = kp[lane];
      } else {
        float kv0, kv1, kv2, kv3;
        unpack_h32_128_reg<K_BITS>(k_q + h_idx * (4 * K_BITS), k_sc + h_idx * 4, kv0, kv1, kv2, kv3, lane, compand_a);
        ((half2*)sh_k[slot])[lane * 2]     = __floats2half2_rn(kv0, kv1);
        ((half2*)sh_k[slot])[lane * 2 + 1] = __floats2half2_rn(kv2, kv3);
      }
      if constexpr (V_BITS == 16) {
        const uint64_t* vp = (const uint64_t*)((const half*)v_q + h_idx * 128);
        ((uint64_t*)sh_v[slot])[lane] = vp[lane];
      } else {
        float vv0, vv1, vv2, vv3;
        unpack_h32_128_reg<V_BITS>(v_q + h_idx * (4 * V_BITS), v_sc + h_idx * 4, vv0, vv1, vv2, vv3, lane, compand_a);
        ((half2*)sh_v[slot])[lane * 2]     = __floats2half2_rn(vv0, vv1);
        ((half2*)sh_v[slot])[lane * 2 + 1] = __floats2half2_rn(vv2, vv3);
      }
    }
  };

  for (int base = t0; base < t1; base += 32) {
    int p0 = base + wid;
    int p1 = base + wid + 16;
    if (p0 < t1) load_tok(wid, p0);
    if (p1 < t1) load_tok(wid + 16, p1);
    __syncthreads();

    int lim = min(32, t1 - base);
    // Pass 1: compute 32 Q*K dots, placing score j in lane j! (Zero SFU in this loop!)
    float my_score = -1e30f;
    #pragma unroll 8
    for (int j = 0; j < lim; ++j) {
      uint64_t kv = ((const uint64_t*)sh_k[j])[lane];
      half2 k01 = *reinterpret_cast<const half2*>(&kv);
      half2 k23 = *(reinterpret_cast<const half2*>(&kv) + 1);
      float dot = fmaf(q0, __half2float(__low2half(k01)),
                  fmaf(q1, __half2float(__high2half(k01)),
                  fmaf(q2, __half2float(__low2half(k23)),
                       q3 * __half2float(__high2half(k23)))));
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
      if (lane == j) my_score = dot;
    }

    // Tile-wide max across the 32 lanes (ONE max + ONE exp2f per lane across ALL 32 tokens = 32x less SFU!!)
    float tile_max = my_score;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffu, tile_max, o));

    float m_new = fmaxf(m_max, tile_max);
    float alpha = exp2f(m_max - m_new);
    float my_p = (lane < lim) ? exp2f(my_score - m_new) : 0.0f;

    float tile_sum = my_p;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) tile_sum += __shfl_xor_sync(0xffffffffu, tile_sum, o);

    l_sum = fmaf(l_sum, alpha, tile_sum);
    m_max = m_new;
    o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;

    // Pass 2: accumulate O += sum_j p[j] * V[j] (ZERO expf, pure FMA!)
    #pragma unroll 8
    for (int j = 0; j < lim; ++j) {
      float pj = __shfl_sync(0xffffffffu, my_p, j);
      uint64_t vv = ((const uint64_t*)sh_v[j])[lane];
      half2 v01 = *reinterpret_cast<const half2*>(&vv);
      half2 v23 = *(reinterpret_cast<const half2*>(&vv) + 1);
      o0 = fmaf(pj, __half2float(__low2half(v01)), o0);
      o1 = fmaf(pj, __half2float(__high2half(v01)), o1);
      o2 = fmaf(pj, __half2float(__low2half(v23)), o2);
      o3 = fmaf(pj, __half2float(__high2half(v23)), o3);
    }
    __syncthreads();
  }

  // Convert m_max back from log2 domain to natural log domain for reduce!
  constexpr float LN2 = 0.6931471805599453f;
  part_o[o_idx + lane * 4 + 0] = o0;
  part_o[o_idx + lane * 4 + 1] = o1;
  part_o[o_idx + lane * 4 + 2] = o2;
  part_o[o_idx + lane * 4 + 3] = o3;
  if (lane == 0) {
    part_ml[ml_idx + 0] = m_max * LN2;
    part_ml[ml_idx + 1] = l_sum;
  }
}

extern "C" __global__ void global_attn_reduce_h32_gate_f16(
    const float* __restrict__ part_o,
    const float* __restrict__ part_ml,
    const half* __restrict__ g_in,
    half* __restrict__ out,
    int num_q_heads, int num_splits)
{
  const int qh = blockIdx.x;
  const int m = blockIdx.y;
  const int lane = threadIdx.x;
  const size_t base_ml = ((size_t)m * num_q_heads + qh) * num_splits * 2;
  const size_t base_o  = ((size_t)m * num_q_heads + qh) * num_splits * 128;

  float m_all = -1e30f;
  for (int s = 0; s < num_splits; ++s) {
    float ms = part_ml[base_ml + s * 2];
    m_all = fmaxf(m_all, ms);
  }
  float l_all = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  for (int s = 0; s < num_splits; ++s) {
    float ms = part_ml[base_ml + s * 2];
    float ls = part_ml[base_ml + s * 2 + 1];
    if (ls > 0.0f) {
      float w = expf(ms - m_all);
      l_all = fmaf(ls, w, l_all);
      const float* po = part_o + base_o + s * 128 + lane * 4;
      o0 = fmaf(po[0], w, o0);
      o1 = fmaf(po[1], w, o1);
      o2 = fmaf(po[2], w, o2);
      o3 = fmaf(po[3], w, o3);
    }
  }
  float inv_l = 1.0f / l_all;
  o0 *= inv_l; o1 *= inv_l; o2 *= inv_l; o3 *= inv_l;

  had32_128(o0, o1, o2, o3, lane);

  const half* gp = g_in + ((size_t)m * num_q_heads + qh) * 128 + lane * 4;
  auto sig = [](float x) { return 1.0f / (1.0f + expf(-x)); };
  o0 *= sig(__half2float(gp[0]));
  o1 *= sig(__half2float(gp[1]));
  o2 *= sig(__half2float(gp[2]));
  o3 *= sig(__half2float(gp[3]));

  half* op = out + ((size_t)m * num_q_heads + qh) * 128 + lane * 4;
  op[0] = __float2half_rn(o0);
  op[1] = __float2half_rn(o1);
  op[2] = __float2half_rn(o2);
  op[3] = __float2half_rn(o3);
}

#define INST_KV(KB, VB) \
  template __global__ void global_kv_store_hybrid<KB, VB>(const half*, const half*, uint32_t*, half*, uint32_t*, half*, half*, half*, half*, half*, int, int, int, int, float); \
  template __global__ void global_attn_splitk_h32<KB, VB>(const half*, const uint32_t*, const half*, const uint32_t*, const half*, const half*, const half*, const half*, const half*, float*, float*, int, int, int, int, int, int, int, float, float);

INST_KV(16, 16)
INST_KV(8, 8)
INST_KV(4, 4)
INST_KV(4, 3)
INST_KV(4, 2)
INST_KV(3, 2)
INST_KV(2, 2)

extern "C" __global__ void silu_mul_f16(
    const half* __restrict__ gate,
    const half* __restrict__ up,
    half* __restrict__ out,
    int n)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float g = __half2float(gate[i]);
  float u = __half2float(up[i]);
  out[i] = __float2half_rn((g / (1.0f + expf(-g))) * u);
}

extern "C" __global__ void softcap_argmax_f32(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_id,
    float* __restrict__ out_val,
    int vocab_size, int padded_vocab, float softcap)
{
  int row = blockIdx.x;
  const float* lr = logits + (size_t)row * padded_vocab;
  float best_v = -1e30f;
  int best_i = 0;
  for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
    float v = lr[i];
    if (v > best_v) { best_v = v; best_i = i; }
  }
  __shared__ float sv[16];
  __shared__ int si[16];
  int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, best_v, o);
    int oi = __shfl_xor_sync(0xffffffffu, best_i, o);
    if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
  }
  if (lane == 0) { sv[wid] = best_v; si[wid] = best_i; }
  __syncthreads();
  if (wid == 0) {
    best_v = (lane < (blockDim.x >> 5)) ? sv[lane] : -1e30f;
    best_i = (lane < (blockDim.x >> 5)) ? si[lane] : 0;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, best_v, o);
      int oi = __shfl_xor_sync(0xffffffffu, best_i, o);
      if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) {
      out_id[row] = best_i;
      out_val[row] = (softcap > 0.0f) ? (softcap * tanhf(best_v / softcap)) : best_v;
    }
  }
}

// ============================================================
// 8. BLACKWELL sm_120 TENSOR-CORE (mma.m16n8k16) GQA-16 HADAMARD-SPACE FLASHDECODING!
//    Grid: (num_kv_heads, num_splits, M), Block: (128, 1, 1) -> 4 warps = 128 threads!
//    - Q_rot[16, 128] permanently in MMA registers across the entire 200k-1M token loop!
//    - Cooperative unpack of 32 KV tokens/tile (8 tokens/warp) in Hadamard space (ZERO inv-H32!)
//    - Q@K^T (16x32x128) and P@V (16x128x32) execute on FP16 Tensor Cores (189 TFLOPS)!
// ============================================================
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

template <int K_BITS, int V_BITS>
__global__ __launch_bounds__(128, 4)
void global_attn_tc_h32(
    const half* __restrict__ q_in,
    const uint32_t* __restrict__ k_q,
    const half* __restrict__ k_sc,
    const uint32_t* __restrict__ v_q,
    const half* __restrict__ v_sc,
    const half* __restrict__ k_sink,
    const half* __restrict__ v_sink,
    const half* __restrict__ k_recent,
    const half* __restrict__ v_recent,
    float* __restrict__ part_o,
    float* __restrict__ part_ml,
    int num_q_heads, int num_kv_heads, int pos0, int total_seqlen,
    int n_sinks, int n_recent, int num_splits, float sm_scale, float compand_a)
{
  const int kvh = blockIdx.x;
  const int split = blockIdx.y;
  const int m = blockIdx.z;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;   // 0..3
  const int lane = tid & 31;
  const int gid = lane >> 2;  // 0..7
  const int t4  = lane & 3;   // 0..3
  const int cur_len = pos0 + m + 1;
  const int recent_start = (n_recent > 0) ? max(n_sinks, total_seqlen - n_recent) : total_seqlen;

  int chunk = (cur_len + num_splits - 1) / num_splits;
  int t0 = split * chunk;
  int t1 = min(cur_len, t0 + chunk);

  if (t0 >= t1) {
    if (tid < 16) {
      int qh = kvh * 16 + tid;
      size_t ml_idx = (((size_t)m * num_q_heads + qh) * num_splits + split) * 2;
      part_ml[ml_idx] = -1e30f;
      part_ml[ml_idx + 1] = 0.0f;
    }
    return;
  }

  // Shared memory (~20 KB -> fits 4 blocks/SM on Blackwell 99 KB SMEM!)
  // Padded stride 136 halves (272 B) eliminates 32-bank conflicts!
  __shared__ half sh_k[32][136];
  __shared__ half sh_v[32][136];
  __shared__ float sh_s[16][36];
  __shared__ half sh_p[16][36];
  __shared__ float sh_m[16];
  __shared__ float sh_l[16];
  __shared__ float sh_alpha[16];

  // Step 1: Cooperatively H32-rotate all 16 Q heads into sh_k[0..15][0..127] (4 heads per warp!)
  constexpr float LOG2E = 1.4426950408889634f;
  float qs = sm_scale * LOG2E;
  for (int r = wid; r < 16; r += 4) {
    int qh = kvh * 16 + r;
    const half2* qp = (const half2*)(q_in + ((size_t)m * num_q_heads + qh) * 128);
    half2 qx01 = qp[lane * 2], qx23 = qp[lane * 2 + 1];
    float q0 = __half2float(__low2half(qx01)), q1 = __half2float(__high2half(qx01));
    float q2 = __half2float(__low2half(qx23)), q3 = __half2float(__high2half(qx23));
    had32_128(q0, q1, q2, q3, lane);
    q0 *= qs; q1 *= qs; q2 *= qs; q3 *= qs;
    ((half2*)sh_k[r])[lane * 2]     = __floats2half2_rn(q0, q1);
    ((half2*)sh_k[r])[lane * 2 + 1] = __floats2half2_rn(q2, q3);
  }
  if (tid < 16) { sh_m[tid] = -1e30f; sh_l[tid] = 0.0f; }
  __syncthreads();

  // Load Q_rot[16, 128] into MMA registers permanently across the entire loop!
  uint32_t q_frag[8][4];
  #pragma unroll
  for (int ks = 0; ks < 8; ++ks) {
    int c0 = ks * 16 + t4 * 2;
    q_frag[ks][0] = *reinterpret_cast<const uint32_t*>(&sh_k[gid    ][c0]);
    q_frag[ks][1] = *reinterpret_cast<const uint32_t*>(&sh_k[gid + 8][c0]);
    q_frag[ks][2] = *reinterpret_cast<const uint32_t*>(&sh_k[gid    ][c0 + 8]);
    q_frag[ks][3] = *reinterpret_cast<const uint32_t*>(&sh_k[gid + 8][c0 + 8]);
  }
  __syncthreads();

  // Output accumulator: warp wid owns 32 columns (4 tiles of n=8: cols wid*32 + nt*8 .. +7)
  float o_frag[4][4] = {};

  for (int base = t0; base < t1; base += 32) {
    const int lim = min(32, t1 - base);
    // Cooperative load/unpack of 32 tokens (8 tokens per warp!)
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
      int slot = wid + u * 4;
      int p = base + slot;
      if (p < t1) {
        bool use_sink = (p < n_sinks && k_sink != nullptr);
        bool use_rec  = (!use_sink && p >= recent_start && k_recent != nullptr);
        if (use_sink) {
          const uint64_t* kp = (const uint64_t*)(k_sink + ((size_t)p * num_kv_heads + kvh) * 128);
          const uint64_t* vp = (const uint64_t*)(v_sink + ((size_t)p * num_kv_heads + kvh) * 128);
          ((uint64_t*)sh_k[slot])[lane] = kp[lane];
          ((uint64_t*)sh_v[slot])[lane] = vp[lane];
        } else if (use_rec) {
          int rslot = p % n_recent;
          const uint64_t* kp = (const uint64_t*)(k_recent + ((size_t)rslot * num_kv_heads + kvh) * 128);
          const uint64_t* vp = (const uint64_t*)(v_recent + ((size_t)rslot * num_kv_heads + kvh) * 128);
          ((uint64_t*)sh_k[slot])[lane] = kp[lane];
          ((uint64_t*)sh_v[slot])[lane] = vp[lane];
        } else {
          size_t h_idx = (size_t)p * num_kv_heads + kvh;
          if constexpr (K_BITS == 16) {
            const uint64_t* kp = (const uint64_t*)((const half*)k_q + h_idx * 128);
            ((uint64_t*)sh_k[slot])[lane] = kp[lane];
          } else {
            float kv0, kv1, kv2, kv3;
            unpack_h32_128_reg<K_BITS>(k_q + h_idx * (4 * K_BITS), k_sc + h_idx * 4, kv0, kv1, kv2, kv3, lane, compand_a);
            ((half2*)sh_k[slot])[lane * 2]     = __floats2half2_rn(kv0, kv1);
            ((half2*)sh_k[slot])[lane * 2 + 1] = __floats2half2_rn(kv2, kv3);
          }
          if constexpr (V_BITS == 16) {
            const uint64_t* vp = (const uint64_t*)((const half*)v_q + h_idx * 128);
            ((uint64_t*)sh_v[slot])[lane] = vp[lane];
          } else {
            float vv0, vv1, vv2, vv3;
            unpack_h32_128_reg<V_BITS>(v_q + h_idx * (4 * V_BITS), v_sc + h_idx * 4, vv0, vv1, vv2, vv3, lane, compand_a);
            ((half2*)sh_v[slot])[lane * 2]     = __floats2half2_rn(vv0, vv1);
            ((half2*)sh_v[slot])[lane * 2 + 1] = __floats2half2_rn(vv2, vv3);
          }
        }
      } else {
        ((uint64_t*)sh_k[slot])[lane] = 0ULL;
        ((uint64_t*)sh_v[slot])[lane] = 0ULL;
      }
    }
    __syncthreads();

    // Pass 1: Tensor Core S[16, 32] = Q[16, 128] @ K[32, 128]^T!
    // Warp wid computes 8 columns (n = wid*8 .. wid*8+7) across all 16 Q heads!
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    const int k_row = wid * 8 + gid;
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      int c0 = ks * 16 + t4 * 2;
      uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_k[k_row][c0]);
      uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_k[k_row][c0 + 8]);
      mma_m16n8k16_f32_f16(s0, s1, s2, s3, q_frag[ks][0], q_frag[ks][1], q_frag[ks][2], q_frag[ks][3], b0, b1);
    }
    int sc0 = wid * 8 + t4 * 2;
    sh_s[gid    ][sc0    ] = s0;
    sh_s[gid    ][sc0 + 1] = s1;
    sh_s[gid + 8][sc0    ] = s2;
    sh_s[gid + 8][sc0 + 1] = s3;
    __syncthreads();

    // Pass 2: Tile softmax over sh_s[16][32] -> sh_p[16][32] (4 Q rows per warp!)
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      int r = wid * 4 + u;
      float val = (lane < lim) ? sh_s[r][lane] : -1e30f;
      float tmax = val;
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, o));
      float m_old = sh_m[r];
      float m_new = fmaxf(m_old, tmax);
      float alpha = exp2f(m_old - m_new);
      float p = (lane < lim) ? exp2f(val - m_new) : 0.0f;
      float tsum = p;
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) tsum += __shfl_xor_sync(0xffffffffu, tsum, o);
      sh_p[r][lane] = __float2half_rn(p);
      if (lane == 0) {
        sh_m[r] = m_new;
        sh_l[r] = fmaf(sh_l[r], alpha, tsum);
        sh_alpha[r] = alpha;
      }
    }
    __syncthreads();

    // Rescale o_frag by sh_alpha[gid] and sh_alpha[gid+8] ONCE per 32 tokens!
    float a_lo = sh_alpha[gid];
    float a_hi = sh_alpha[gid + 8];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      o_frag[nt][0] *= a_lo; o_frag[nt][1] *= a_lo;
      o_frag[nt][2] *= a_hi; o_frag[nt][3] *= a_hi;
    }

    // Pass 3: Tensor Core O[16, 128] += P[16, 32] @ V[32, 128]!
    // Warp wid owns 32 cols: nt=0..3 -> d = wid*32 + nt*8 + gid
    // Two K-steps of 16 across the 32 tokens!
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
        half2 vb0 = __halves2half2(sh_v[kbase    ][col], sh_v[kbase + 1][col]);
        half2 vb1 = __halves2half2(sh_v[kbase + 8][col], sh_v[kbase + 9][col]);
        uint32_t b0 = *reinterpret_cast<uint32_t*>(&vb0);
        uint32_t b1 = *reinterpret_cast<uint32_t*>(&vb1);
        mma_m16n8k16_f32_f16(o_frag[nt][0], o_frag[nt][1], o_frag[nt][2], o_frag[nt][3], pa0, pa1, pa2, pa3, b0, b1);
      }
    }
    __syncthreads();
  }

  // Write partial O and (m * LN2, l) to global scratch!
  constexpr float LN2 = 0.6931471805599453f;
  size_t base_r0 = (((size_t)m * num_q_heads + (kvh * 16 + gid    )) * num_splits + split) * 128;
  size_t base_r1 = (((size_t)m * num_q_heads + (kvh * 16 + gid + 8)) * num_splits + split) * 128;
  #pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    int c = wid * 32 + nt * 8 + t4 * 2;
    part_o[base_r0 + c    ] = o_frag[nt][0];
    part_o[base_r0 + c + 1] = o_frag[nt][1];
    part_o[base_r1 + c    ] = o_frag[nt][2];
    part_o[base_r1 + c + 1] = o_frag[nt][3];
  }
  if (tid < 16) {
    int qh = kvh * 16 + tid;
    size_t ml_idx = (((size_t)m * num_q_heads + qh) * num_splits + split) * 2;
    part_ml[ml_idx + 0] = sh_m[tid] * LN2;
    part_ml[ml_idx + 1] = sh_l[tid];
  }
}

#define INST_TC(KB, VB) \
  template __global__ void global_attn_tc_h32<KB, VB>(const half*, const uint32_t*, const half*, const uint32_t*, const half*, const half*, const half*, const half*, const half*, float*, float*, int, int, int, int, int, int, int, float, float);

INST_TC(16, 16)
INST_TC(8, 8)
INST_TC(4, 4)
INST_TC(4, 3)
INST_TC(4, 2)
INST_TC(3, 2)
INST_TC(2, 2)

// ============================================================
// INDIRECT-STATE (CUDA-GRAPH-COMPATIBLE) KERNELS + TENSOR-CORE SWA!
// d_state[0] = pos0, d_state[1] = total_seqlen
// ============================================================
extern "C" __global__ void qk_norm_rope_ind_f16(
    half* __restrict__ q,
    half* __restrict__ k,
    const int32_t* __restrict__ d_state,
    int num_q_heads, int num_kv_heads,
    float eps, float rope_theta)
{
  int pos0 = d_state[0];
  int h = blockIdx.x;
  int m = blockIdx.y;
  int tid = threadIdx.x;
  half* ptr = (h < num_q_heads)
    ? (q + ((size_t)m * num_q_heads + h) * 128)
    : (k + ((size_t)m * num_kv_heads + (h - num_q_heads)) * 128);

  float v0 = __half2float(ptr[tid]);
  float v1 = __half2float(ptr[tid + 64]);
  float ss = v0 * v0 + v1 * v1;
  __shared__ float ws[2];
  int lane = tid & 31, wid = tid >> 5;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if (lane == 0) ws[wid] = ss;
  __syncthreads();
  float inv = rsqrtf((ws[0] + ws[1]) * (1.0f / 128.0f) + eps);
  v0 *= inv; v1 *= inv;

  if (rope_theta > 0.0f) {
    float freq = powf(rope_theta, -2.0f * (float)tid / 128.0f);
    float ang = (float)(pos0 + m) * freq;
    float c, s;
    __sincosf(ang, &s, &c);
    float r0 = v0 * c - v1 * s;
    float r1 = v1 * c + v0 * s;
    v0 = r0; v1 = r1;
  }
  ptr[tid] = __float2half_rn(v0);
  ptr[tid + 64] = __float2half_rn(v1);
}

extern "C" __global__ void swa_kv_store_ind_f16(
    const half* __restrict__ k_in,
    const half* __restrict__ v_in,
    half* __restrict__ k_ring,
    half* __restrict__ v_ring,
    const int32_t* __restrict__ d_state,
    int num_kv_heads, int window, int M)
{
  int pos0 = d_state[0];
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = M * num_kv_heads * 128;
  if (idx >= total) return;
  int stride = num_kv_heads * 128;
  int m = idx / stride;
  int rem = idx - m * stride;
  int slot = (pos0 + m) % window;
  k_ring[(size_t)slot * stride + rem] = k_in[idx];
  v_ring[(size_t)slot * stride + rem] = v_in[idx];
}

// BLACKWELL TENSOR-CORE SPLIT-K SWA ATTENTION (GQA <= 16, window=2048 -> <0.02 ms/layer!)
// Grid: (num_kv_heads, num_splits, M), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 6)
void swa_attn_tc_split_ind_f16(
    const half* __restrict__ q_in,
    const half* __restrict__ k_ring,
    const half* __restrict__ v_ring,
    float* __restrict__ part_o,
    float* __restrict__ part_ml,
    const int32_t* __restrict__ d_state,
    int num_q_heads, int num_kv_heads, int window, int num_splits, float sm_scale)
{
  const int kvh = blockIdx.x;
  const int split = blockIdx.y;
  const int m = blockIdx.z;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int t4  = lane & 3;
  const int gqa = num_q_heads / num_kv_heads;
  const int cur_pos = d_state[0] + m;
  const int start_p = max(0, cur_pos - window + 1);
  const int ntok = cur_pos - start_p + 1;
  const int num_tiles = (ntok + 31) >> 5;

  int t_chunk = (num_tiles + num_splits - 1) / num_splits;
  int t0 = split * t_chunk;
  int t1 = min(num_tiles, t0 + t_chunk);

  if (t0 >= t1) {
    if (tid < gqa) {
      int qh = kvh * gqa + tid;
      size_t ml_idx = (((size_t)m * num_q_heads + qh) * num_splits + split) * 2;
      part_ml[ml_idx] = -1e30f;
      part_ml[ml_idx + 1] = 0.0f;
    }
    return;
  }

  __shared__ union {
    half k[32][136];
    half vt[128][34];
  } sh_kv;
  __shared__ float sh_s[16][36];
  __shared__ half sh_p[16][36];
  __shared__ float sh_m[16];
  __shared__ float sh_l[16];
  __shared__ float sh_alpha[16];

  constexpr float LOG2E = 1.4426950408889634f;
  float qs = sm_scale * LOG2E;
  for (int r = wid; r < 16; r += 4) {
    if (r < gqa) {
      int qh = kvh * gqa + r;
      const half2* qp = (const half2*)(q_in + ((size_t)m * num_q_heads + qh) * 128);
      half2 qx01 = qp[lane * 2], qx23 = qp[lane * 2 + 1];
      half2 s2 = __float2half2_rn(qs);
      ((half2*)sh_kv.k[r])[lane * 2]     = __hmul2(qx01, s2);
      ((half2*)sh_kv.k[r])[lane * 2 + 1] = __hmul2(qx23, s2);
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
    q_frag[ks][0] = *reinterpret_cast<const uint32_t*>(&sh_kv.k[gid    ][c0]);
    q_frag[ks][1] = *reinterpret_cast<const uint32_t*>(&sh_kv.k[gid + 8][c0]);
    q_frag[ks][2] = *reinterpret_cast<const uint32_t*>(&sh_kv.k[gid    ][c0 + 8]);
    q_frag[ks][3] = *reinterpret_cast<const uint32_t*>(&sh_kv.k[gid + 8][c0 + 8]);
  }
  __syncthreads();

  float o_frag[4][4] = {};
  const int k_row = wid * 8 + gid;
  const int kv_stride = num_kv_heads * 128;

  for (int tile = t0; tile < t1; ++tile) {
    const int base = tile << 5;
    const int lim = min(32, ntok - base);

    // Load K[32][128] into sh_kv.k (16 threads per row * 8 rows/sweep * 4 sweeps = 512 uint4s!)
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

    // Pass 1: Tensor Core S[16, 32] = Q[16, 128] @ K[32, 128]^T
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      int c0 = ks * 16 + t4 * 2;
      uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_kv.k[k_row][c0]);
      uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_kv.k[k_row][c0 + 8]);
      mma_m16n8k16_f32_f16(s0, s1, s2, s3, q_frag[ks][0], q_frag[ks][1], q_frag[ks][2], q_frag[ks][3], b0, b1);
    }
    int sc0 = wid * 8 + t4 * 2;
    sh_s[gid    ][sc0    ] = s0;
    sh_s[gid    ][sc0 + 1] = s1;
    sh_s[gid + 8][sc0    ] = s2;
    sh_s[gid + 8][sc0 + 1] = s3;
    __syncthreads();

    // Pass 2: Softmax + Load V transposed into sh_kv.vt[128][34]
    for (int r = wid; r < gqa; r += 4) {
      float val = (lane < lim) ? sh_s[r][lane] : -1e30f;
      float tmax = val;
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, o));
      float m_old = sh_m[r];
      float m_new = fmaxf(m_old, tmax);
      float alpha = exp2f(m_old - m_new);
      float p = (lane < lim) ? exp2f(val - m_new) : 0.0f;
      float tsum = p;
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) tsum += __shfl_xor_sync(0xffffffffu, tsum, o);
      sh_p[r][lane] = __float2half_rn(p);
      if (lane == 0) {
        sh_m[r] = m_new;
        sh_l[r] = fmaf(sh_l[r], alpha, tsum);
        sh_alpha[r] = alpha;
      }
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
    float a_hi = (gid + 8 < gqa) ? sh_alpha[gid + 8] : 1.0f;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      o_frag[nt][0] *= a_lo; o_frag[nt][1] *= a_lo;
      o_frag[nt][2] *= a_hi; o_frag[nt][3] *= a_hi;
    }

    // Pass 3: Tensor Core O[16, 128] += P[16, 32] @ V_T[128, 32]^T
    #pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      int kbase = kt * 16 + t4 * 2;
      uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&sh_p[gid    ][kbase]);
      uint32_t pa1 = (gid + 8 < gqa) ? *reinterpret_cast<const uint32_t*>(&sh_p[gid + 8][kbase]) : 0u;
      uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&sh_p[gid    ][kbase + 8]);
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
  }

  constexpr float LN2 = 0.6931471805599453f;
  if (gid < gqa) {
    size_t base_r0 = (((size_t)m * num_q_heads + (kvh * gqa + gid)) * num_splits + split) * 128;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      int c = wid * 32 + nt * 8 + t4 * 2;
      part_o[base_r0 + c    ] = o_frag[nt][0];
      part_o[base_r0 + c + 1] = o_frag[nt][1];
    }
  }
  if (gid + 8 < gqa) {
    size_t base_r1 = (((size_t)m * num_q_heads + (kvh * gqa + gid + 8)) * num_splits + split) * 128;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      int c = wid * 32 + nt * 8 + t4 * 2;
      part_o[base_r1 + c    ] = o_frag[nt][2];
      part_o[base_r1 + c + 1] = o_frag[nt][3];
    }
  }
  if (tid < gqa) {
    int qh = kvh * gqa + tid;
    size_t ml_idx = (((size_t)m * num_q_heads + qh) * num_splits + split) * 2;
    part_ml[ml_idx + 0] = sh_m[tid] * LN2;
    part_ml[ml_idx + 1] = sh_l[tid];
  }
}

extern "C" __global__ void swa_attn_tc_reduce_gate_f16(
    const float* __restrict__ part_o,
    const float* __restrict__ part_ml,
    const half* __restrict__ g_in,
    half* __restrict__ out,
    int num_q_heads, int num_splits)
{
  const int qh = blockIdx.x;
  const int m = blockIdx.y;
  const int lane = threadIdx.x;
  const size_t base_ml = ((size_t)m * num_q_heads + qh) * num_splits * 2;
  const size_t base_o  = ((size_t)m * num_q_heads + qh) * num_splits * 128;

  float m_all = -1e30f;
  for (int s = 0; s < num_splits; ++s) m_all = fmaxf(m_all, part_ml[base_ml + s * 2]);
  float l_all = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  for (int s = 0; s < num_splits; ++s) {
    float ms = part_ml[base_ml + s * 2];
    float ls = part_ml[base_ml + s * 2 + 1];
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
  if (g_in != nullptr) {
    const half* gp = g_in + ((size_t)m * num_q_heads + qh) * 128 + lane * 4;
    auto sig = [](float x) { return 1.0f / (1.0f + expf(-x)); };
    o0 *= sig(__half2float(gp[0])); o1 *= sig(__half2float(gp[1]));
    o2 *= sig(__half2float(gp[2])); o3 *= sig(__half2float(gp[3]));
  }
  half* op = out + ((size_t)m * num_q_heads + qh) * 128 + lane * 4;
  op[0] = __float2half_rn(o0); op[1] = __float2half_rn(o1);
  op[2] = __float2half_rn(o2); op[3] = __float2half_rn(o3);
}
