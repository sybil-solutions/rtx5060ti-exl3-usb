// cascade3_moe_gemv_sm120.cu - Wave 2 Blackwell sm_120 FP32 Ultra-Fast EXL3 MoE GEMV
// Supports ALL 4 SC-3.0bpw-H5 MoE bitwidths: 2.0, 2.5, 3.0, 3.5 bpw (codebook mul1, cb=2)
//   - Zero mid-loop cp_async_wait drains (single-pass stage_input_had for nchunks <= 24!)
//   - 2-k-row batched cp.async for 2.5/3.5 bpw (20/28 active lanes/warp, 2x MLP, half the fences!)
//   - cas_moe_gemv_m1_kernel<bits, half_k, c_fp32>: M=1 with Split-K & fused ReLU^2+padzero (64-72 regs!)
//   - cas_moe_gemv_single_kernel<bits, half_k, c_fp32>: M=2..8 singleton (cnt==1) groups at M=1 reg count!
//   - cas_moe_group_slots_128_split: Partitions M*6 slots into singleton (GEMV) + multi-token (MMA) lists!

#include <cuda_fp16.h>
#include <stdint.h>
#include <stddef.h>
#include "exllamav3_ext/ptx.cuh"

namespace cas_moe_gemv_ns {

constexpr int THREADS = 128;
constexpr int D_PIPE = 4;               // 4 stages x 2 k-rows = 8 k-rows in flight!
constexpr int MAX_KC_SINGLE = 24;       // 24 x 128 = 3072 K-elements (Cascade-3 K=2688->21, K=1920->15!)
constexpr int COUNTERS_CAP = 8192;
constexpr int QW4_MAX_GRPS = 384;
constexpr float R_SCALE = 0.088388347648f;

// Exact mul1 (cb == 2) constants
constexpr uint32_t MUL1_M  = 0x83DCD12Du;
constexpr uint32_t MAGIC_U = 0x4B000000u;
constexpr float    MAGIC_F = 8389118.0f;
constexpr float    K_INV   = 0.00676727294921875f;
constexpr float    K_RESID = -0.0018157958984375f;

__device__ __forceinline__ uint32_t dp4a_uu(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d;
  asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}

__device__ __forceinline__ float mul1_w_fp32(uint32_t w) {
  uint32_t fb = dp4a_uu(w * MUL1_M, 0x01010101u, MAGIC_U);
  return __uint_as_float(fb) - MAGIC_F;
}

template <int POS>
__device__ __forceinline__ uint32_t bfe16_imm(uint32_t src) {
  if constexpr (POS == 0) return src & 0xffffu;
  else if constexpr (POS == 16) return src >> 16;
  else if constexpr (POS == 8) return __byte_perm(src, 0u, 0x7721u);
  else {
    uint32_t dst;
    asm("bfe.u32 %0, %1, %2, 16;" : "=r"(dst) : "r"(src), "n"(POS));
    return dst;
  }
}

__device__ __forceinline__ void shuffle_had_f4x32(float& v0, float& v1, float& v2, float& v3, int lane) {
  #pragma unroll
  for (int mask = 1; mask < 32; mask <<= 1) {
    float o0 = __shfl_xor_sync(0xffffffffu, v0, mask);
    float o1 = __shfl_xor_sync(0xffffffffu, v1, mask);
    float o2 = __shfl_xor_sync(0xffffffffu, v2, mask);
    float o3 = __shfl_xor_sync(0xffffffffu, v3, mask);
    bool neg = (lane & mask) != 0;
    v0 = neg ? (o0 - v0) : (v0 + o0);
    v1 = neg ? (o1 - v1) : (v1 + o1);
    v2 = neg ? (o2 - v2) : (v2 + o2);
    v3 = neg ? (o3 - v3) : (v3 + o3);
  }
}

__device__ __forceinline__ void had128_reg(float& v0, float& v1, float& v2, float& v3, int lane) {
  float s0 = v0 + v1, d0 = v0 - v1;
  float s1 = v2 + v3, d1 = v2 - v3;
  float h0 = s0 + s1, h1 = d0 + d1;
  float h2 = s0 - s1, h3 = d0 - d1;
  shuffle_had_f4x32(h0, h1, h2, h3, lane);
  v0 = h0 * R_SCALE;
  v1 = h1 * R_SCALE;
  v2 = h2 * R_SCALE;
  v3 = h3 * R_SCALE;
}

template <int words>
__device__ __forceinline__ int wrap_w(int i) {
  return i >= words ? (i - words) : (i < 0 ? (i + words) : i);
}

// Register-streaming extraction for integer bits 2, 3 (zero SMEM weight staging!)
template <int SHIFT16>
__device__ __forceinline__ void ext8_k2_imm(
    uint32_t a, uint32_t b,
    uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3,
    uint32_t& w4, uint32_t& w5, uint32_t& w6, uint32_t& w7)
{
  uint32_t v;
  if constexpr (SHIFT16) FSHF_IMM(v, b, a, 16);
  else v = b;
  w7 = v & 0xffffu;
  w6 = bfe16_imm<2>(v);  w5 = bfe16_imm<4>(v);  w4 = bfe16_imm<6>(v);
  w3 = bfe16_imm<8>(v);  w2 = bfe16_imm<10>(v); w1 = bfe16_imm<12>(v); w0 = bfe16_imm<14>(v);
}

template <int S2>
__device__ __forceinline__ void ext8_k3_imm(
    uint32_t a, uint32_t b,
    uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3,
    uint32_t& w4, uint32_t& w5, uint32_t& w6, uint32_t& w7)
{
  uint32_t t_hi = (S2 == 0) ? b : __funnelshift_r(b, a, S2);
  uint32_t t_lo = (S2 + 12 >= 32) ? (a >> (S2 + 12 - 32)) : __funnelshift_r(b, a, S2 + 12);
  w7 = t_hi & 0xffffu;
  w6 = bfe16_imm<3>(t_hi); w5 = bfe16_imm<6>(t_hi); w4 = bfe16_imm<9>(t_hi);
  w3 = t_lo & 0xffffu;
  w2 = bfe16_imm<3>(t_lo); w1 = bfe16_imm<6>(t_lo); w0 = bfe16_imm<9>(t_lo);
}

__device__ __forceinline__ void accum8_fp32(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
    uint32_t w4, uint32_t w5, uint32_t w6, uint32_t w7,
    float a0, float a1, float a2, float a3,
    float& fa0, float& fa1)
{
  fa0 = fmaf(a0, mul1_w_fp32(w0), fa0);
  fa0 = fmaf(a1, mul1_w_fp32(w1), fa0);
  fa0 = fmaf(a2, mul1_w_fp32(w2), fa0);
  fa0 = fmaf(a3, mul1_w_fp32(w3), fa0);
  fa1 = fmaf(a0, mul1_w_fp32(w4), fa1);
  fa1 = fmaf(a1, mul1_w_fp32(w5), fa1);
  fa1 = fmaf(a2, mul1_w_fp32(w6), fa1);
  fa1 = fmaf(a3, mul1_w_fp32(w7), fa1);
}

template <int bits>
struct HalfLaneConst {
  int lo7, hi7, s7, lo3, hi3, s3;
};

template <int bits>
__device__ __forceinline__ HalfLaneConst<bits> make_half_const(int lane) {
  constexpr int bits2 = 2 * bits + 1;
  constexpr int words = 4 * bits2;
  constexpr int gspan = 18 + 3 * bits;
  const int e7 = (lane * 4 + 4 + 128) * bits2;
  const int e3 = e7 - 2 * bits2;
  HalfLaneConst<bits> c;
  c.lo7 = wrap_w<words>((e7 - gspan) >> 5);
  c.hi7 = wrap_w<words>((e7 - 1) >> 5);
  c.s7  = (-e7) & 31;
  c.lo3 = wrap_w<words>((e3 - gspan) >> 5);
  c.hi3 = wrap_w<words>((e3 - 1) >> 5);
  c.s3  = (-e3) & 31;
  return c;
}

template <int bits>
__device__ __forceinline__ void mul1_half_tile_step(
    const uint32_t* __restrict__ ptr,
    const HalfLaneConst<bits>& c,
    float2 a01, float2 a89,
    float& acc0, float& acc1)
{
  uint32_t t7 = __funnelshift_r(ptr[c.hi7], ptr[c.lo7], c.s7);
  uint32_t t3 = __funnelshift_r(ptr[c.hi3], ptr[c.lo3], c.s3);
  uint32_t w7 = t7 & 0xffffu;
  uint32_t w6 = bfe16_imm<bits + 1>(t7);
  uint32_t w5 = bfe16_imm<2 * bits + 1>(t7);
  uint32_t w4 = bfe16_imm<3 * bits + 2>(t7);
  uint32_t w3 = t3 & 0xffffu;
  uint32_t w2 = bfe16_imm<bits + 1>(t3);
  uint32_t w1 = bfe16_imm<2 * bits + 1>(t3);
  uint32_t w0 = bfe16_imm<3 * bits + 2>(t3);
  acc0 = fmaf(a01.x, mul1_w_fp32(w0), acc0);
  acc0 = fmaf(a01.y, mul1_w_fp32(w1), acc0);
  acc0 = fmaf(a89.x, mul1_w_fp32(w2), acc0);
  acc0 = fmaf(a89.y, mul1_w_fp32(w3), acc0);
  acc1 = fmaf(a01.x, mul1_w_fp32(w4), acc1);
  acc1 = fmaf(a01.y, mul1_w_fp32(w5), acc1);
  acc1 = fmaf(a89.x, mul1_w_fp32(w6), acc1);
  acc1 = fmaf(a89.y, mul1_w_fp32(w7), acc1);
}

// 2-k-row batched cp.async streaming for 2.5 / 3.5 bpw:
//   2.5 bpw: 10 int4s/k-row -> 20 lanes active per 2-k-row stage!
//   3.5 bpw: 14 int4s/k-row -> 28 lanes active per 2-k-row stage!
//   D_PIPE=4 -> 8 k-rows in flight continuously across ALL nrows (always multiple of 8)!
template <int bits>
__device__ __forceinline__ void gemv_half_pair_2row_accum(
    const uint32_t* __restrict__ bp,
    size_t row_stride,
    const float* __restrict__ sh_ah,
    uint32_t* __restrict__ sb,
    int nrows,
    int lane,
    float& ia0, float& ia1, float& ib0, float& ib1)
{
  constexpr int TWORDS = 8 * bits + 4;        // 20 (2.5b), 28 (3.5b)
  constexpr int PAIRWORDS = 2 * TWORDS;       // 40 (2.5b), 56 (3.5b)
  constexpr int CHUNKS = PAIRWORDS / 4;       // 10 (2.5b), 14 (3.5b)
  constexpr int STAGEWORDS = 2 * PAIRWORDS;   // 80 (2.5b), 112 (3.5b)

  const HalfLaneConst<bits> lc = make_half_const<bits>(lane);
  const int c2 = 2 * (lane & 3);
  const int n2 = nrows >> 1; // nrows is a multiple of 8 -> always even!

  const bool ld_active = (lane < 2 * CHUNKS);
  const int ld_sub = (lane >= CHUNKS) ? 1 : 0;
  const int ld_chk = ld_sub ? (lane - CHUNKS) : lane;
  const size_t ld_src_off = (size_t)ld_sub * row_stride + (size_t)ld_chk * 4;
  const int ld_dst_off = ld_sub * PAIRWORDS + ld_chk * 4;

  auto stage2 = [&](int k2) {
    if (k2 < n2 && ld_active) {
      cp_async(sb + (k2 % D_PIPE) * STAGEWORDS + ld_dst_off,
               bp + (size_t)(k2 * 2) * row_stride + ld_src_off);
    }
    cp_async_fence();
  };
  #pragma unroll
  for (int r = 0; r < D_PIPE - 1; ++r) stage2(r);

  ia0 = 0.0f; ia1 = 0.0f; ib0 = 0.0f; ib1 = 0.0f;
  for (int k2 = 0; k2 < n2; ++k2) {
    cp_async_wait<D_PIPE - 2>();
    __syncwarp();
    stage2(k2 + D_PIPE - 1);

    const uint32_t* st = sb + (k2 % D_PIPE) * STAGEWORDS;
    const float* a0 = sh_ah + ((k2 * 2) << 4) + c2;
    const float* a1 = a0 + 16;
    mul1_half_tile_step<bits>(st,                 lc, *(const float2*)a0, *(const float2*)(a0 + 8), ia0, ia1);
    mul1_half_tile_step<bits>(st + TWORDS,        lc, *(const float2*)a0, *(const float2*)(a0 + 8), ib0, ib1);
    mul1_half_tile_step<bits>(st + PAIRWORDS,     lc, *(const float2*)a1, *(const float2*)(a1 + 8), ia0, ia1);
    mul1_half_tile_step<bits>(st + PAIRWORDS + TWORDS, lc, *(const float2*)a1, *(const float2*)(a1 + 8), ib0, ib1);
  }
  cp_async_wait<0>();

  ia0 += __shfl_xor_sync(0xffffffffu, ia0, 1); ia0 += __shfl_xor_sync(0xffffffffu, ia0, 2);
  ia1 += __shfl_xor_sync(0xffffffffu, ia1, 1); ia1 += __shfl_xor_sync(0xffffffffu, ia1, 2);
  ib0 += __shfl_xor_sync(0xffffffffu, ib0, 1); ib0 += __shfl_xor_sync(0xffffffffu, ib0, 2);
  ib1 += __shfl_xor_sync(0xffffffffu, ib1, 1); ib1 += __shfl_xor_sync(0xffffffffu, ib1, 2);
}

template <int bits>
__device__ __forceinline__ void gemv_4tile_accum_full(
    const uint32_t* __restrict__ B32,
    size_t row_stride,
    const float* __restrict__ sh_ah,
    float* __restrict__ sh_red,
    int kb0,
    int nrows,
    int nb128,
    int warp,
    int lane)
{
  constexpr int TWORDS = 8 * bits;
  const int wn = warp & 1;
  const int wk = warp >> 1;
  const int mid = nrows >> 1;
  const int r_begin = wk ? mid : 0;
  const int r_end   = wk ? nrows : mid;

  const int tile_base = nb128 * 8 + wn * 4;
  const uint32_t* bp = B32 + (size_t)(kb0 + r_begin) * row_stride + (size_t)tile_base * TWORDS;
  const int prev_lane = (lane & 24) | ((lane + 7) & 7);

  float fa0 = 0.0f, fa1 = 0.0f;
  if constexpr (bits == 2) {
    const uint2* bp2 = (const uint2*)bp + lane;
    const size_t stride2 = row_stride >> 1;
    uint2 r0 = r_begin < r_end ? __ldcs(bp2) : make_uint2(0u, 0u);
    uint2 r1 = (r_begin + 1) < r_end ? __ldcs(bp2 + stride2) : make_uint2(0u, 0u);
    for (int r = r_begin; r < r_end; ++r) {
      uint2 r2 = (r + 2) < r_end ? __ldcs(bp2 + (size_t)(r - r_begin + 2) * stride2) : make_uint2(0u, 0u);
      uint32_t prev = __shfl_sync(0xffffffffu, r0.y, prev_lane);
      const float4* af4 = (const float4*)(sh_ah + (r << 4));
      uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
      {
        float4 p0 = af4[0], p2 = af4[2];
        ext8_k2_imm<1>(prev, r0.x, w0, w1, w2, w3, w4, w5, w6, w7);
        accum8_fp32(w0, w1, w2, w3, w4, w5, w6, w7, p0.x, p0.y, p2.x, p2.y, fa0, fa1);
        ext8_k2_imm<0>(r0.x, r0.x, w0, w1, w2, w3, w4, w5, w6, w7);
        accum8_fp32(w0, w1, w2, w3, w4, w5, w6, w7, p0.z, p0.w, p2.z, p2.w, fa0, fa1);
      }
      {
        float4 p1 = af4[1], p3 = af4[3];
        ext8_k2_imm<1>(r0.x, r0.y, w0, w1, w2, w3, w4, w5, w6, w7);
        accum8_fp32(w0, w1, w2, w3, w4, w5, w6, w7, p1.x, p1.y, p3.x, p3.y, fa0, fa1);
        ext8_k2_imm<0>(r0.y, r0.y, w0, w1, w2, w3, w4, w5, w6, w7);
        accum8_fp32(w0, w1, w2, w3, w4, w5, w6, w7, p1.z, p1.w, p3.z, p3.w, fa0, fa1);
      }
      r0 = r1; r1 = r2;
    }
  } else { // bits == 3
    auto ld3 = [&](int i, uint32_t& a, uint32_t& b, uint32_t& c) {
      const uint32_t* p = bp + (size_t)i * row_stride + 3 * lane;
      a = __ldcs(p); b = __ldcs(p + 1); c = __ldcs(p + 2);
    };
    uint32_t a0 = 0, b0 = 0, c0 = 0, a1 = 0, b1 = 0, c1 = 0;
    if (r_begin < r_end) ld3(0, a0, b0, c0);
    if (r_begin + 1 < r_end) ld3(1, a1, b1, c1);
    for (int r = r_begin; r < r_end; ++r) {
      uint32_t a2 = 0, b2 = 0, c2 = 0;
      if (r + 2 < r_end) ld3(r - r_begin + 2, a2, b2, c2);
      uint32_t prev = __shfl_sync(0xffffffffu, c0, prev_lane);
      const float4* af4 = (const float4*)(sh_ah + (r << 4));
      uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
      {
        float4 p0 = af4[0], p2 = af4[2];
        ext8_k3_imm<8>(prev, a0, w0, w1, w2, w3, w4, w5, w6, w7);
        accum8_fp32(w0, w1, w2, w3, w4, w5, w6, w7, p0.x, p0.y, p2.x, p2.y, fa0, fa1);
        ext8_k3_imm<16>(a0, b0, w0, w1, w2, w3, w4, w5, w6, w7);
        accum8_fp32(w0, w1, w2, w3, w4, w5, w6, w7, p0.z, p0.w, p2.z, p2.w, fa0, fa1);
      }
      {
        float4 p1 = af4[1], p3 = af4[3];
        ext8_k3_imm<24>(b0, c0, w0, w1, w2, w3, w4, w5, w6, w7);
        accum8_fp32(w0, w1, w2, w3, w4, w5, w6, w7, p1.x, p1.y, p3.x, p3.y, fa0, fa1);
        ext8_k3_imm<0>(b0, c0, w0, w1, w2, w3, w4, w5, w6, w7);
        accum8_fp32(w0, w1, w2, w3, w4, w5, w6, w7, p1.z, p1.w, p3.z, p3.w, fa0, fa1);
      }
      a0 = a1; b0 = b1; c0 = c1; a1 = a2; b1 = b2; c1 = c2;
    }
  }
  const int col0 = wn * 64 + (lane >> 3) * 16 + (lane & 7);
  sh_red[wk * 128 + col0]     = fa0;
  sh_red[wk * 128 + col0 + 8] = fa1;
}

template <bool c_fp32>
__device__ __forceinline__ void store_had128_out_opt_relu2(
    const float* __restrict__ sh_vals,
    const half* __restrict__ svh,
    void* __restrict__ C,
    int base,
    int lane,
    int relu2_valid_n)
{
  float4 v = *(const float4*)(sh_vals + lane * 4);
  had128_reg(v.x, v.y, v.z, v.w, lane);
  const uint2 sv = *(const uint2*)(svh + base);
  const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
  const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
  v.x *= __low2float(s0); v.y *= __high2float(s0);
  v.z *= __low2float(s1); v.w *= __high2float(s1);
  if (relu2_valid_n > 0) {
    v.x = (base + 0 < relu2_valid_n && v.x > 0.0f) ? (v.x * v.x) : 0.0f;
    v.y = (base + 1 < relu2_valid_n && v.y > 0.0f) ? (v.y * v.y) : 0.0f;
    v.z = (base + 2 < relu2_valid_n && v.z > 0.0f) ? (v.z * v.z) : 0.0f;
    v.w = (base + 3 < relu2_valid_n && v.w > 0.0f) ? (v.w * v.w) : 0.0f;
  }
  if constexpr (c_fp32) {
    *(float4*)(((float*)C) + base) = v;
  } else {
    half2 h0 = __floats2half2_rn(v.x, v.y);
    half2 h1 = __floats2half2_rn(v.z, v.w);
    uint2 u;
    u.x = *reinterpret_cast<uint32_t*>(&h0);
    u.y = *reinterpret_cast<uint32_t*>(&h1);
    *(uint2*)(((half*)C) + base) = u;
  }
}

__device__ __forceinline__ float stage_all_had(
    const half* __restrict__ A,
    const half* __restrict__ suh,
    float* __restrict__ sh_ah,
    float* __restrict__ sh_wsum,
    int kc0,
    int nchunks,
    int warp,
    int lane)
{
  float lsum = 0.0f;
  for (int ch = warp; ch < nchunks; ch += 4) {
    const int base = (kc0 + ch) * 128 + (lane << 2);
    const uint2 av = *(const uint2*)(A + base);
    const uint2 sv = *(const uint2*)(suh + base);
    const half2 a0 = *reinterpret_cast<const half2*>(&av.x), a1 = *reinterpret_cast<const half2*>(&av.y);
    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x), s1 = *reinterpret_cast<const half2*>(&sv.y);
    float v0 = __low2float(a0) * __low2float(s0), v1 = __high2float(a0) * __high2float(s0);
    float v2 = __low2float(a1) * __low2float(s1), v3 = __high2float(a1) * __high2float(s1);
    had128_reg(v0, v1, v2, v3, lane);
    lsum += v0 + v1 + v2 + v3;
    *(float4*)(sh_ah + (ch << 7) + (lane << 2)) = make_float4(v0, v1, v2, v3);
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, o);
  if (lane == 0) sh_wsum[warp] = lsum;
  __syncthreads();
  float tot = sh_wsum[0] + sh_wsum[1] + sh_wsum[2] + sh_wsum[3];
  __syncthreads();
  return tot;
}

template <int bits, bool half_k, bool c_fp32>
__device__ __forceinline__ void moe_gemv_single_body(
    const half*     __restrict__ A,
    const uint32_t* __restrict__ B32,
    void*           __restrict__ C,
    const half*     __restrict__ suh,
    const half*     __restrict__ svh,
    int*            __restrict__ ws,
    int size_k,
    int size_n,
    int nb128,
    int g_tile,
    int total_g_tiles,
    int slice,
    int ksplit,
    int relu2_valid_n,
    float*    __restrict__ sh_ah,
    uint32_t* __restrict__ sh_extra)
{
  constexpr int TWORDS = 8 * bits + (half_k ? 4 : 0);
  constexpr int STAGEWORDS = 2 * (2 * TWORDS);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int kchunks_total = size_k >> 7;
  const int kc0 = (kchunks_total * slice) / ksplit;
  const int kc1 = (kchunks_total * (slice + 1)) / ksplit;
  const int nchunks = kc1 - kc0;
  if (nchunks <= 0) return;

  const float sum_a = stage_all_had(A, suh, sh_ah, reinterpret_cast<float*>(sh_extra), kc0, nchunks, warp, lane);
  const float aff = K_RESID * sum_a;
  const size_t row_stride = (size_t)(size_n >> 4) * TWORDS;

  if constexpr (!half_k) {
    float* sh_red = reinterpret_cast<float*>(sh_extra);
    gemv_4tile_accum_full<bits>(B32, row_stride, sh_ah, sh_red, kc0 << 3, nchunks << 3, nb128, warp, lane);
    __syncthreads();
    const float val = fmaf(K_INV, sh_red[tid] + sh_red[128 + tid], aff);
    if (ksplit == 1) {
      sh_ah[tid] = val;
      __syncthreads();
      if (warp == 0)
        store_had128_out_opt_relu2<c_fp32>(sh_ah, svh, C, nb128 * 128 + lane * 4, lane, relu2_valid_n);
      return;
    }
    int* counters = ws;
    float* partials = (float*)(ws + COUNTERS_CAP);
    partials[(size_t)(slice * total_g_tiles + g_tile) * 128 + tid] = val;
    __threadfence();
    __syncthreads();
    if (tid == 0) ((int*)sh_ah)[0] = (atomicAdd(&counters[g_tile], 1) == ksplit - 1) ? 1 : 0;
    __syncthreads();
    const int is_last = ((int*)sh_ah)[0];
    __syncthreads();
    if (is_last) {
      float s = 0.0f;
      for (int sl = 0; sl < ksplit; ++sl)
        s += __ldcg(partials + (size_t)(sl * total_g_tiles + g_tile) * 128 + tid);
      sh_ah[tid] = s;
      __syncthreads();
      if (warp == 0) {
        store_had128_out_opt_relu2<c_fp32>(sh_ah, svh, C, nb128 * 128 + lane * 4, lane, relu2_valid_n);
        if (lane == 0) counters[g_tile] = 0;
      }
    }
  } else {
    const int nbp = nb128 * 4 + warp;
    const uint32_t* bp = B32 + (size_t)(kc0 << 3) * row_stride + (size_t)nbp * (2 * TWORDS);
    uint32_t* sb = sh_extra + warp * (D_PIPE * STAGEWORDS);

    float ia0, ia1, ib0, ib1;
    gemv_half_pair_2row_accum<bits>(bp, row_stride, sh_ah, sb, nchunks << 3, lane, ia0, ia1, ib0, ib1);

    if (ksplit == 1) {
      __syncthreads();
      if ((lane & 3) == 0) {
        const int cA = warp * 32 + (lane >> 2);
        sh_ah[cA]      = fmaf(K_INV, ia0, aff);
        sh_ah[cA + 8]  = fmaf(K_INV, ia1, aff);
        sh_ah[cA + 16] = fmaf(K_INV, ib0, aff);
        sh_ah[cA + 24] = fmaf(K_INV, ib1, aff);
      }
      __syncthreads();
      if (warp == 0)
        store_had128_out_opt_relu2<c_fp32>(sh_ah, svh, C, nb128 * 128 + lane * 4, lane, relu2_valid_n);
      return;
    }
    int* counters = ws;
    float* partials = (float*)(ws + COUNTERS_CAP);
    if ((lane & 3) == 0) {
      const int cA = warp * 32 + (lane >> 2);
      float* p = partials + (size_t)(slice * total_g_tiles + g_tile) * 128;
      p[cA]      = fmaf(K_INV, ia0, aff);
      p[cA + 8]  = fmaf(K_INV, ia1, aff);
      p[cA + 16] = fmaf(K_INV, ib0, aff);
      p[cA + 24] = fmaf(K_INV, ib1, aff);
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) ((int*)sh_ah)[0] = (atomicAdd(&counters[g_tile], 1) == ksplit - 1) ? 1 : 0;
    __syncthreads();
    const int is_last = ((int*)sh_ah)[0];
    __syncthreads();
    if (is_last) {
      float s = 0.0f;
      for (int sl = 0; sl < ksplit; ++sl)
        s += __ldcg(partials + (size_t)(sl * total_g_tiles + g_tile) * 128 + tid);
      sh_ah[tid] = s;
      __syncthreads();
      if (warp == 0) {
        store_had128_out_opt_relu2<c_fp32>(sh_ah, svh, C, nb128 * 128 + lane * 4, lane, relu2_valid_n);
        if (lane == 0) counters[g_tile] = 0;
      }
    }
  }
}

// 1. M=1 Ultra-Fast MoE GEMV (Split-K, dynamic SMEM sized tightly to max_kc * 512 + extra!)
template <int bits, bool half_k, bool c_fp32>
__global__ __launch_bounds__(THREADS, 4)
void cas_moe_gemv_m1_kernel(
    const half*     __restrict__ A_base,
    const uint16_t* __restrict__ B_base,
    void*           __restrict__ C_base,
    const int32_t*  __restrict__ topk_ids,
    const half*     __restrict__ suh_base,
    const half*     __restrict__ svh_base,
    int*            __restrict__ ws,
    uint64_t stride_b_u16,
    int top_k,
    int a_per_slot,
    int size_k,
    int size_n,
    int ksplit,
    int relu2_valid_n)
{
  const int nb128_total = size_n >> 7;
  const int total_g_tiles = top_k * nb128_total;
  const int slice  = blockIdx.x / total_g_tiles;
  const int g_tile = blockIdx.x % total_g_tiles;
  const int slot   = g_tile / nb128_total;
  const int nb128  = g_tile % nb128_total;
  const int exp_id = topk_ids[slot];

  const half*     A   = A_base + (size_t)(a_per_slot ? slot : 0) * size_k;
  const uint32_t* B32 = reinterpret_cast<const uint32_t*>(B_base + (size_t)exp_id * stride_b_u16);
  void*           C   = c_fp32
      ? (void*)((float*)C_base + (size_t)slot * size_n)
      : (void*)((half*)C_base  + (size_t)slot * size_n);
  const half*     suh = suh_base + (size_t)exp_id * size_k;
  const half*     svh = svh_base + (size_t)exp_id * size_n;

  const int max_kc = ((size_k >> 7) + ksplit - 1) / ksplit;
  extern __shared__ uint32_t smem[];
  float* sh_ah = reinterpret_cast<float*>(smem);
  uint32_t* sh_extra = smem + max_kc * 128;

  moe_gemv_single_body<bits, half_k, c_fp32>(
      A, B32, C, suh, svh, ws, size_k, size_n, nb128, g_tile, total_g_tiles,
      slice, ksplit, relu2_valid_n, sh_ah, sh_extra);
}

// 2. M=2..8 Singleton (cnt==1) MoE GEMV at IDENTICAL 48-64 reg occupancy as M=1 (with Split-K!).
//    single_meta layout:
//      [0]        = n_single (<= 128)
//      [1..128]   = slot_id[i]
//      [129..256] = exp_id[i]
//    Grid: (max_singles * (size_n / 128) * ksplit, 1, 1), Block: (128, 1, 1)
template <int bits, bool half_k, bool c_fp32>
__global__ __launch_bounds__(THREADS, 4)
void cas_moe_gemv_single_kernel(
    const half*     __restrict__ A_base,
    const uint16_t* __restrict__ B_base,
    void*           __restrict__ C_base,
    const int32_t*  __restrict__ single_meta,
    const half*     __restrict__ suh_base,
    const half*     __restrict__ svh_base,
    int*            __restrict__ ws,
    uint64_t stride_b_u16,
    int max_singles,
    int top_k,
    int a_per_slot,
    int size_k,
    int size_n,
    int ksplit,
    int relu2_valid_n)
{
  const int nb128_total = size_n >> 7;
  const int total_g_tiles = max_singles * nb128_total;
  const int slice  = blockIdx.x / total_g_tiles;
  const int g_tile = blockIdx.x % total_g_tiles;
  const int idx    = g_tile / nb128_total;
  if (idx >= single_meta[0]) return;
  const int nb128  = g_tile % nb128_total;

  const int slot   = single_meta[1 + idx];
  const int exp_id = single_meta[129 + idx];
  const int a_row  = a_per_slot ? slot : (slot / top_k);

  const half*     A   = A_base + (size_t)a_row * size_k;
  const uint32_t* B32 = reinterpret_cast<const uint32_t*>(B_base + (size_t)exp_id * stride_b_u16);
  void*           C   = c_fp32
      ? (void*)((float*)C_base + (size_t)slot * size_n)
      : (void*)((half*)C_base  + (size_t)slot * size_n);
  const half*     suh = suh_base + (size_t)exp_id * size_k;
  const half*     svh = svh_base + (size_t)exp_id * size_n;

  const int max_kc = ((size_k >> 7) + ksplit - 1) / ksplit;
  extern __shared__ uint32_t smem[];
  float* sh_ah = reinterpret_cast<float*>(smem);
  uint32_t* sh_extra = smem + max_kc * 128;

  moe_gemv_single_body<bits, half_k, c_fp32>(
      A, B32, C, suh, svh, ws, size_k, size_n, nb128, g_tile, total_g_tiles,
      slice, ksplit, relu2_valid_n, sh_ah, sh_extra);
}

// 3. Partition M<=16 routed slots (n_slots <= 96) into:
//    - single_meta: cnt == 1 experts -> cas_moe_gemv_single_kernel (64-72 reg FP32 GEMV!)
//    - multi_meta:  cnt >= 2 experts -> qwen4_moe_grouped_splitk_kernel (MMA!)
//      multi_meta[1 + 3*384 + 1024] = total_multi_slots (for cas_relu2_indexed_f16!)
extern "C" __global__ void cas_moe_group_slots_128_split(
    const int32_t* __restrict__ topk_ids,
    int32_t*       __restrict__ single_meta,
    int32_t*       __restrict__ multi_meta,
    int n_slots)
{
  __shared__ int32_t sh_ids[1024];
  __shared__ int32_t sh_cnt[128];
  __shared__ int32_t sh_first[128];
  __shared__ int32_t sh_off[128];
  const int tid = threadIdx.x;
  for (int i = tid; i < n_slots; i += 128) sh_ids[i] = topk_ids[i];
  sh_cnt[tid] = 0;
  sh_first[tid] = -1;
  __syncthreads();

  int cnt = 0, first_s = -1;
  for (int i = 0; i < n_slots; ++i) {
    if (sh_ids[i] == tid) {
      if (cnt == 0) first_s = i;
      cnt++;
    }
  }
  sh_cnt[tid] = cnt;
  sh_first[tid] = first_s;
  __syncthreads();

  if (tid == 0) {
    int ns = 0, nm = 0, m_off = 0;
    for (int ex = 0; ex < 128; ++ex) {
      int c = sh_cnt[ex];
      sh_off[ex] = m_off;
      if (c == 1) {
        single_meta[1 + ns]   = sh_first[ex];
        single_meta[129 + ns] = ex;
        ns++;
      } else if (c >= 2) {
        int rem = c, cur_off = m_off;
        while (rem > 0) {
          int take = (rem > 16) ? 16 : rem;
          multi_meta[1 + nm] = ex;
          multi_meta[1 + QW4_MAX_GRPS + nm] = cur_off;
          multi_meta[1 + 2 * QW4_MAX_GRPS + nm] = take;
          cur_off += take;
          rem -= take;
          nm++;
        }
        m_off += c;
      }
    }
    single_meta[0] = ns;
    multi_meta[0]  = nm;
    multi_meta[1 + 3 * QW4_MAX_GRPS + 1024] = m_off;
  }
  __syncthreads();

  if (cnt >= 2) {
    int p = sh_off[tid];
    int32_t* perm = multi_meta + (1 + 3 * QW4_MAX_GRPS);
    for (int i = 0; i < n_slots; ++i) if (sh_ids[i] == tid) perm[p++] = i;
  }
}

#define INST_CAS_MOE_GEMV(B, HK) \
  template __global__ void cas_moe_gemv_m1_kernel<B, HK, false>( \
    const half*, const uint16_t*, void*, const int32_t*, const half*, const half*, int*, uint64_t, int, int, int, int, int, int); \
  template __global__ void cas_moe_gemv_m1_kernel<B, HK, true>( \
    const half*, const uint16_t*, void*, const int32_t*, const half*, const half*, int*, uint64_t, int, int, int, int, int, int); \
  template __global__ void cas_moe_gemv_single_kernel<B, HK, false>( \
    const half*, const uint16_t*, void*, const int32_t*, const half*, const half*, int*, uint64_t, int, int, int, int, int, int, int); \
  template __global__ void cas_moe_gemv_single_kernel<B, HK, true>( \
    const half*, const uint16_t*, void*, const int32_t*, const half*, const half*, int*, uint64_t, int, int, int, int, int, int, int);

INST_CAS_MOE_GEMV(2, false) // 2.0 bpw
INST_CAS_MOE_GEMV(2, true)  // 2.5 bpw
INST_CAS_MOE_GEMV(3, false) // 3.0 bpw
INST_CAS_MOE_GEMV(3, true)  // 3.5 bpw

} // namespace cas_moe_gemv_ns
