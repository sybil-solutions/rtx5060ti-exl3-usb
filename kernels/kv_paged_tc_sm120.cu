#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>
#include "/home/ser/exllamav3/exllamav3/exllamav3_ext/cache/lmq.cuh"

// ============================================================
// ULTRA-FAST COALESCED 32-TOKEN PAGED HADAMARD-SPACE KV CACHE
// + BLACKWELL TENSOR-CORE (sm_120) LUT-DIRECT FLASHDECODING!
//
// Optimizations:
//  1. Zero shared-mem raw staging: 128 threads load entire 32-token
//     page directly into registers (1 uint4/thr for 4b, 1 uint2 for 2b).
//  2. Precomputed byte-level LUTs in smem (256-entry half2 for 4b,
//     256-entry uint2 for 2b, 64-entry half2 for 3b) -> native HMUL2!
//  3. Prefetch V page from GDDR7 INTO REGISTERS *before* Q@K^T MMA
//     so GDDR7 latency hides behind Tensor Core compute!
//  4. Single 8.7 KB union shared buffer: K[32][136] then V_T[128][34]
//     -> 14.5 KB smem/block (6 blocks/SM!) + ZERO bank-conflict LDS.32
//     for Pass 3 (no scalar LDS.U16!).
//  5. Lossless FP16 H32-rotated Attention Sinks + Recent Window
//     overlaid only on sink/recent pages (zero hot-loop cost!).
// ============================================================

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

template <int BITS>
__device__ __forceinline__ constexpr size_t page_bytes() {
  if constexpr (BITS == 16) return 32 * 128 * 2;               // 8192 B
  else return 32 * 4 * BITS * 4 + 32 * 4 * 2;                  // 512*BITS + 256 B (256B aligned!)
}

template <int BITS>
__device__ __forceinline__ float decode_level(int q, float compand_a) {
  constexpr float inv_n = 1.0f / (float)(1 << BITS);
  float t = fmaf(2.0f * q + 1.0f, inv_n, -1.0f);
  if (compand_a > 0.0f) return t * fmaf(t * t, 1.0f - compand_a, compand_a);
  return t;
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
    auto cl = [](float x) { return fmaxf(-1.0f, fminf(1.0f, x)); };
    q0 = lm.encode(cl(v0 * inv_s)); q1 = lm.encode(cl(v1 * inv_s));
    q2 = lm.encode(cl(v2 * inv_s)); q3 = lm.encode(cl(v3 * inv_s));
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

// Store M tokens into 32-token coalesced paged KV cache + FP16 H32-rotated Sinks & Recent Ring!
// Grid: (num_kv_heads, M, 1), Block: (32, 1, 1)
template <int K_BITS, int V_BITS>
__global__ void paged_kv_store_h32(
    const half* __restrict__ k_in,
    const half* __restrict__ v_in,
    uint8_t* __restrict__ k_pages,
    uint8_t* __restrict__ v_pages,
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
  const int pg = pos >> 5;
  const int off = pos & 31;
  const size_t pg_idx = (size_t)pg * num_kv_heads + kvh;
  const size_t in_off = ((size_t)m * num_kv_heads + kvh) * 128;

  __shared__ uint32_t sh_pack[32];

  half2 kx01 = ((const half2*)(k_in + in_off))[lane * 2];
  half2 kx23 = ((const half2*)(k_in + in_off))[lane * 2 + 1];
  float kv0 = __half2float(__low2half(kx01)), kv1 = __half2float(__high2half(kx01));
  float kv2 = __half2float(__low2half(kx23)), kv3 = __half2float(__high2half(kx23));
  had32_128(kv0, kv1, kv2, kv3, lane);

  if (pos < n_sinks && k_sink != nullptr) {
    half2* sp = (half2*)(k_sink + ((size_t)pos * num_kv_heads + kvh) * 128);
    sp[lane * 2] = __floats2half2_rn(kv0, kv1);
    sp[lane * 2 + 1] = __floats2half2_rn(kv2, kv3);
  }
  if (n_recent > 0 && k_recent != nullptr) {
    half2* rp = (half2*)(k_recent + ((size_t)(pos % n_recent) * num_kv_heads + kvh) * 128);
    rp[lane * 2] = __floats2half2_rn(kv0, kv1);
    rp[lane * 2 + 1] = __floats2half2_rn(kv2, kv3);
  }
  uint8_t* kpg = k_pages + pg_idx * page_bytes<K_BITS>();
  if constexpr (K_BITS == 16) {
    half2* bp = (half2*)((half*)kpg + off * 128);
    bp[lane * 2] = __floats2half2_rn(kv0, kv1);
    bp[lane * 2 + 1] = __floats2half2_rn(kv2, kv3);
  } else {
    uint32_t* kq = reinterpret_cast<uint32_t*>(kpg);
    half* ksc = reinterpret_cast<half*>(kpg + 32 * 4 * K_BITS * 4);
    pack_h32_128<K_BITS>(kv0, kv1, kv2, kv3, kq + off * (4 * K_BITS), ksc + off * 4, sh_pack, lane, compand_a);
  }

  half2 vx01 = ((const half2*)(v_in + in_off))[lane * 2];
  half2 vx23 = ((const half2*)(v_in + in_off))[lane * 2 + 1];
  float vv0 = __half2float(__low2half(vx01)), vv1 = __half2float(__high2half(vx01));
  float vv2 = __half2float(__low2half(vx23)), vv3 = __half2float(__high2half(vx23));
  had32_128(vv0, vv1, vv2, vv3, lane);

  if (pos < n_sinks && v_sink != nullptr) {
    half2* sp = (half2*)(v_sink + ((size_t)pos * num_kv_heads + kvh) * 128);
    sp[lane * 2] = __floats2half2_rn(vv0, vv1);
    sp[lane * 2 + 1] = __floats2half2_rn(vv2, vv3);
  }
  if (n_recent > 0 && v_recent != nullptr) {
    half2* rp = (half2*)(v_recent + ((size_t)(pos % n_recent) * num_kv_heads + kvh) * 128);
    rp[lane * 2] = __floats2half2_rn(vv0, vv1);
    rp[lane * 2 + 1] = __floats2half2_rn(vv2, vv3);
  }
  uint8_t* vpg = v_pages + pg_idx * page_bytes<V_BITS>();
  if constexpr (V_BITS == 16) {
    half2* bp = (half2*)((half*)vpg + off * 128);
    bp[lane * 2] = __floats2half2_rn(vv0, vv1);
    bp[lane * 2 + 1] = __floats2half2_rn(vv2, vv3);
  } else {
    uint32_t* vq = reinterpret_cast<uint32_t*>(vpg);
    half* vsc = reinterpret_cast<half*>(vpg + 32 * 4 * V_BITS * 4);
    pack_h32_128<V_BITS>(vv0, vv1, vv2, vv3, vq + off * (4 * V_BITS), vsc + off * 4, sh_pack, lane, compand_a);
  }
}

// ============================================================
// Register-held raw subgroup packet (32 dims for 1 token, 1 subgroup)
// 128 threads -> 32 tokens * 4 subgroups = ENTIRE 32-token page!
// ============================================================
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
    // tid = slot*4 + sg -> 4 uint4s = 64 bytes = 32 halves!
    // Coalesce across warp: tid*4 is strided, instead load via 4 sequential sweeps?
    // Wait: src[tid*4 + 0..3] has stride 64B (bad!). Better: load in caller or strided?
    // For BITS=16 we load coalesced directly into smem!
    r.d0 = __ldg(&src[tid]);
    r.d1 = __ldg(&src[tid + 128]);
    r.d2 = __ldg(&src[tid + 256]);
    r.d3 = __ldg(&src[tid + 384]);
  } else if constexpr (BITS == 8) {
    const uint4* q = reinterpret_cast<const uint4*>(pg_ptr);
    const half* sc = reinterpret_cast<const half*>(pg_ptr + 32 * 4 * 8 * 4);
    r.d0 = __ldg(&q[tid * 2]);
    r.d1 = __ldg(&q[tid * 2 + 1]);
    r.sc = __ldg(&sc[tid]);
  } else if constexpr (BITS == 4) {
    const uint4* q = reinterpret_cast<const uint4*>(pg_ptr);
    const half* sc = reinterpret_cast<const half*>(pg_ptr + 32 * 4 * 4 * 4);
    r.d = __ldg(&q[tid]);
    r.sc = __ldg(&sc[tid]);
  } else if constexpr (BITS == 3) {
    const uint32_t* q = reinterpret_cast<const uint32_t*>(pg_ptr);
    const half* sc = reinterpret_cast<const half*>(pg_ptr + 32 * 4 * 3 * 4);
    r.w0 = __ldg(&q[tid * 3 + 0]);
    r.w1 = __ldg(&q[tid * 3 + 1]);
    r.w2 = __ldg(&q[tid * 3 + 2]);
    r.sc = __ldg(&sc[tid]);
  } else if constexpr (BITS == 2) {
    const uint2* q = reinterpret_cast<const uint2*>(pg_ptr);
    const half* sc = reinterpret_cast<const half*>(pg_ptr + 32 * 4 * 2 * 4);
    r.d = __ldg(&q[tid]);
    r.sc = __ldg(&sc[tid]);
  }
  return r;
}

// Unpack 32 elements of subgroup (slot = tid>>2, sg = tid&3) into 16 half2s!
template <int BITS>
__device__ __forceinline__ void decode_subgroup_16h2(
    const RawSubgroup<BITS>& r,
    const half2* __restrict__ lut,
    half2 out[16])
{
  if constexpr (BITS == 4) {
    half2 s2 = __half2half2(r.sc);
    uint32_t ws[4] = {r.d.x, r.d.y, r.d.z, r.d.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint32_t w = ws[i];
      out[i*4 + 0] = __hmul2(lut[w & 0xffu], s2);
      out[i*4 + 1] = __hmul2(lut[(w >> 8) & 0xffu], s2);
      out[i*4 + 2] = __hmul2(lut[(w >> 16) & 0xffu], s2);
      out[i*4 + 3] = __hmul2(lut[w >> 24], s2);
    }
  } else if constexpr (BITS == 2) {
    half2 s2 = __half2half2(r.sc);
    uint32_t ws[2] = {r.d.x, r.d.y};
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      uint32_t w = ws[i];
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        out[i*8 + j] = __hmul2(lut[(w >> (j * 4)) & 0xfu], s2);
      }
    }
  } else if constexpr (BITS == 3) {
    half2 s2 = __half2half2(r.sc);
    uint32_t w0 = r.w0, w1 = r.w1, w2 = r.w2;
    // 96 bits = 16 pairs of 6 bits!
    out[ 0] = __hmul2(lut[(w0      ) & 63u], s2);
    out[ 1] = __hmul2(lut[(w0 >>  6) & 63u], s2);
    out[ 2] = __hmul2(lut[(w0 >> 12) & 63u], s2);
    out[ 3] = __hmul2(lut[(w0 >> 18) & 63u], s2);
    out[ 4] = __hmul2(lut[(w0 >> 24) & 63u], s2);
    out[ 5] = __hmul2(lut[((w0 >> 30) | ((w1 & 15u) << 2)) & 63u], s2);
    out[ 6] = __hmul2(lut[(w1 >>  4) & 63u], s2);
    out[ 7] = __hmul2(lut[(w1 >> 10) & 63u], s2);
    out[ 8] = __hmul2(lut[(w1 >> 16) & 63u], s2);
    out[ 9] = __hmul2(lut[(w1 >> 22) & 63u], s2);
    out[10] = __hmul2(lut[((w1 >> 28) | ((w2 &  3u) << 4)) & 63u], s2);
    out[11] = __hmul2(lut[(w2 >>  2) & 63u], s2);
    out[12] = __hmul2(lut[(w2 >>  8) & 63u], s2);
    out[13] = __hmul2(lut[(w2 >> 14) & 63u], s2);
    out[14] = __hmul2(lut[(w2 >> 20) & 63u], s2);
    out[15] = __hmul2(lut[(w2 >> 26) & 63u], s2);
  } else if constexpr (BITS == 8) {
    // lut is 256-entry half[256] (cast from half2*)
    const half* lut1 = reinterpret_cast<const half*>(lut);
    half2 s2 = __half2half2(r.sc);
    uint32_t ws[8] = {r.d0.x, r.d0.y, r.d0.z, r.d0.w, r.d1.x, r.d1.y, r.d1.z, r.d1.w};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      uint32_t w = ws[i];
      out[i*2 + 0] = __hmul2(__halves2half2(lut1[w & 0xffu], lut1[(w >> 8) & 0xffu]), s2);
      out[i*2 + 1] = __hmul2(__halves2half2(lut1[(w >> 16) & 0xffu], lut1[w >> 24]), s2);
    }
  }
}

template <int BITS>
__device__ __forceinline__ void init_lut(half2* sh_lut, int tid, float compand_a) {
  if constexpr (BITS == 4) {
    for (int i = tid; i < 256; i += 128) {
      float v0 = decode_level<4>(i & 15, compand_a);
      float v1 = decode_level<4>(i >> 4, compand_a);
      sh_lut[i] = __floats2half2_rn(v0, v1);
    }
  } else if constexpr (BITS == 2) {
    if (tid < 16) {
      sh_lut[tid] = __floats2half2_rn(decode_level<2>(tid & 3, compand_a), decode_level<2>((tid >> 2) & 3, compand_a));
    }
  } else if constexpr (BITS == 3) {
    if (tid < 64) {
      sh_lut[tid] = __floats2half2_rn(decode_level<3>(tid & 7, compand_a), decode_level<3>(tid >> 3, compand_a));
    }
  } else if constexpr (BITS == 8) {
    half* lut1 = reinterpret_cast<half*>(sh_lut);
    for (int i = tid; i < 256; i += 128) lut1[i] = __float2half_rn(decode_level<8>(i, compand_a));
  }
}

template <int BITS> __device__ __forceinline__ constexpr int lut_h2_elems() {
  if constexpr (BITS == 2) return 16;         //  16 half2 =   64 B
  else if constexpr (BITS == 4) return 256;   // 256 half2 = 1024 B
  else if constexpr (BITS == 8) return 128;   // 256 half  =  512 B
  else if constexpr (BITS == 3) return 64;    //  64 half2 =  256 B
  else return 2;
}

// ============================================================
// FASTEST BLACKWELL TENSOR-CORE PAGED FLASHDECODING (GQA <= 16)
// Grid: (num_kv_heads, num_splits, M), Block: (128, 1, 1)
// ============================================================
template <int K_BITS, int V_BITS>
__global__ __launch_bounds__(128, 6)
void paged_attn_tc_h32(
    const half* __restrict__ q_in,
    const uint8_t* __restrict__ k_pages,
    const uint8_t* __restrict__ v_pages,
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
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int t4  = lane & 3;
  const int gqa = num_q_heads / num_kv_heads; // <= 16
  const int cur_len = pos0 + m + 1;
  const int num_pages = (cur_len + 31) >> 5;
  const int recent_start = (n_recent > 0) ? max(n_sinks, total_seqlen - n_recent) : total_seqlen;

  int p_chunk = (num_pages + num_splits - 1) / num_splits;
  int pg0 = split * p_chunk;
  int pg1 = min(num_pages, pg0 + p_chunk);

  if (pg0 >= pg1) {
    if (tid < gqa) {
      int qh = kvh * gqa + tid;
      size_t ml_idx = (((size_t)m * num_q_heads + qh) * num_splits + split) * 2;
      part_ml[ml_idx] = -1e30f;
      part_ml[ml_idx + 1] = 0.0f;
    }
    return;
  }

  // Single 8.7 KB union buffer! K[32][136] during Pass 1, V_T[128][34] during Pass 3!
  __shared__ union {
    half k[32][136];
    half vt[128][34];
  } sh_kv;
  __shared__ float sh_s[16][36];
  __shared__ half sh_p[16][36];
  __shared__ float sh_m[16];
  __shared__ float sh_l[16];
  __shared__ float sh_alpha[16];
  __shared__ half2 sh_klut[lut_h2_elems<K_BITS>()];
  __shared__ half2 sh_vlut[lut_h2_elems<V_BITS>()];

  init_lut<K_BITS>(sh_klut, tid, compand_a);
  if constexpr (V_BITS != K_BITS) init_lut<V_BITS>(sh_vlut, tid, compand_a);
  const half2* vlut_ptr = (V_BITS == K_BITS) ? sh_klut : sh_vlut;

  // Load & H32-rotate Q[gqa, 128] into sh_kv.k[0..15]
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
      ((half2*)sh_kv.k[r])[lane * 2]     = __floats2half2_rn(q0, q1);
      ((half2*)sh_kv.k[r])[lane * 2 + 1] = __floats2half2_rn(q2, q3);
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
  const int my_slot = tid >> 2;
  const int my_sg   = tid & 3;
  const int k_row   = wid * 8 + gid;

  // Software-pipelined prefetch of K for first page!
  RawSubgroup<K_BITS> k_reg = load_subgroup_reg<K_BITS>(k_pages + ((size_t)pg0 * num_kv_heads + kvh) * page_bytes<K_BITS>(), tid);

  for (int pg = pg0; pg < pg1; ++pg) {
    const int base = pg << 5;
    const int lim = min(32, cur_len - base);
    const size_t pg_idx = (size_t)pg * num_kv_heads + kvh;
    const bool has_special = (base < n_sinks && k_sink != nullptr) || (base + 31 >= recent_start && k_recent != nullptr);

    // 1. Issue V global load NOW so GDDR7 fetches V while we unpack K + run Q@K^T!
    RawSubgroup<V_BITS> v_reg = load_subgroup_reg<V_BITS>(v_pages + pg_idx * page_bytes<V_BITS>(), tid);

    // 2. Write K into sh_kv.k[32][136]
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
        dst[0] = *reinterpret_cast<uint4*>(&kh[0]);
        dst[1] = *reinterpret_cast<uint4*>(&kh[4]);
        dst[2] = *reinterpret_cast<uint4*>(&kh[8]);
        dst[3] = *reinterpret_cast<uint4*>(&kh[12]);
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

    // Prefetch NEXT page's K into registers while running Q@K^T!
    RawSubgroup<K_BITS> k_next;
    if (pg + 1 < pg1) {
      k_next = load_subgroup_reg<K_BITS>(k_pages + ((size_t)(pg + 1) * num_kv_heads + kvh) * page_bytes<K_BITS>(), tid);
    }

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

    // Decode V in registers BEFORE syncthreads (overlaps with MMA tail!)
    half2 vh[16];
    if constexpr (V_BITS != 16) {
      if (my_slot < lim) decode_subgroup_16h2<V_BITS>(v_reg, vlut_ptr, vh);
      else {
        #pragma unroll
        for (int j = 0; j < 16; ++j) vh[j] = __floats2half2_rn(0.0f, 0.0f);
      }
    }
    __syncthreads();

    // Pass 2: Softmax on sh_s -> sh_p, AND write V_T[128][34] into sh_kv.vt!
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
    if constexpr (V_BITS == 16) {
      // Scatter 4 uint4s (32 halves) into sh_kv.vt[d][slot]
      auto scatter_u4 = [&](int idx, uint4 u) {
        int slot = idx >> 4;
        int d0 = (idx & 15) * 8;
        if (slot >= lim) u = make_uint4(0, 0, 0, 0);
        const half* hp = reinterpret_cast<const half*>(&u);
        #pragma unroll
        for (int j = 0; j < 8; ++j) sh_kv.vt[d0 + j][slot] = hp[j];
      };
      scatter_u4(tid,       v_reg.d0);
      scatter_u4(tid + 128, v_reg.d1);
      scatter_u4(tid + 256, v_reg.d2);
      scatter_u4(tid + 384, v_reg.d3);
    } else {
      const uint32_t* vu = reinterpret_cast<const uint32_t*>(vh);
      int d0 = my_sg * 32;
      int slot_even = my_slot & ~1;
      bool is_odd = (my_slot & 1) != 0;
      #pragma unroll
      for (int j = 0; j < 16; ++j) {
        uint32_t mine = vu[j];
        uint32_t peer = __shfl_xor_sync(0xffffffffu, mine, 4);
        // is_odd==0 writes d=2j: (low(mine), low(peer)); is_odd==1 writes d=2j+1: (high(peer), high(mine))!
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
        if (src_v) {
          int d0 = my_sg * 32;
          for (int j = 0; j < 32; ++j) sh_kv.vt[d0 + j][my_slot] = src_v[j];
        }
      }
    }
    __syncthreads();

    // Rescale O accumulators
    float a_lo = (gid < gqa) ? sh_alpha[gid] : 1.0f;
    float a_hi = (gid + 8 < gqa) ? sh_alpha[gid + 8] : 1.0f;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      o_frag[nt][0] *= a_lo; o_frag[nt][1] *= a_lo;
      o_frag[nt][2] *= a_hi; o_frag[nt][3] *= a_hi;
    }

    // Pass 3: Tensor Core O[16, 128] += P[16, 32] @ V_T[128, 32]^T
    // 100% CONFLICT-FREE LDS.32 ON sh_kv.vt[col][kbase]!!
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
    k_reg = k_next;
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

extern "C" __global__ void paged_attn_reduce_h32_gate_f16(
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
  had32_128(o0, o1, o2, o3, lane);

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

#define INST_PG(KB, VB) \
  template __global__ void paged_kv_store_h32<KB, VB>(const half*, const half*, uint8_t*, uint8_t*, half*, half*, half*, half*, int, int, int, int, float); \
  template __global__ void paged_attn_tc_h32<KB, VB>(const half*, const uint8_t*, const uint8_t*, const half*, const half*, const half*, const half*, float*, float*, int, int, int, int, int, int, int, float, float);

INST_PG(16, 16)
INST_PG(8, 8)
INST_PG(4, 4)
INST_PG(4, 3)
INST_PG(4, 2)
INST_PG(3, 2)
INST_PG(2, 2)

// Indirect-state (CUDA-graph-compatible) entrypoints reading pos0=d_state[0], total_seqlen=d_state[1]!
template <int K_BITS, int V_BITS>
__global__ void paged_kv_store_h32_ind(
    const half* __restrict__ k_in,
    const half* __restrict__ v_in,
    uint8_t* __restrict__ k_pages,
    uint8_t* __restrict__ v_pages,
    half* __restrict__ k_sink,
    half* __restrict__ v_sink,
    half* __restrict__ k_recent,
    half* __restrict__ v_recent,
    const int32_t* __restrict__ d_state,
    int num_kv_heads, int n_sinks, int n_recent, float compand_a)
{
  const int kvh = blockIdx.x;
  const int m = blockIdx.y;
  const int lane = threadIdx.x;
  const int pos = d_state[0] + m;
  const int pg = pos >> 5;
  const int off = pos & 31;
  const size_t pg_idx = (size_t)pg * num_kv_heads + kvh;
  const size_t in_off = ((size_t)m * num_kv_heads + kvh) * 128;

  __shared__ uint32_t sh_pack[32];

  half2 kx01 = ((const half2*)(k_in + in_off))[lane * 2];
  half2 kx23 = ((const half2*)(k_in + in_off))[lane * 2 + 1];
  float kv0 = __half2float(__low2half(kx01)), kv1 = __half2float(__high2half(kx01));
  float kv2 = __half2float(__low2half(kx23)), kv3 = __half2float(__high2half(kx23));
  had32_128(kv0, kv1, kv2, kv3, lane);

  if (pos < n_sinks && k_sink != nullptr) {
    half2* sp = (half2*)(k_sink + ((size_t)pos * num_kv_heads + kvh) * 128);
    sp[lane * 2] = __floats2half2_rn(kv0, kv1);
    sp[lane * 2 + 1] = __floats2half2_rn(kv2, kv3);
  }
  if (n_recent > 0 && k_recent != nullptr) {
    half2* rp = (half2*)(k_recent + ((size_t)(pos % n_recent) * num_kv_heads + kvh) * 128);
    rp[lane * 2] = __floats2half2_rn(kv0, kv1);
    rp[lane * 2 + 1] = __floats2half2_rn(kv2, kv3);
  }
  uint8_t* kpg = k_pages + pg_idx * page_bytes<K_BITS>();
  if constexpr (K_BITS == 16) {
    half2* bp = (half2*)((half*)kpg + off * 128);
    bp[lane * 2] = __floats2half2_rn(kv0, kv1);
    bp[lane * 2 + 1] = __floats2half2_rn(kv2, kv3);
  } else {
    uint32_t* kq = reinterpret_cast<uint32_t*>(kpg);
    half* ksc = reinterpret_cast<half*>(kpg + 32 * 4 * K_BITS * 4);
    pack_h32_128<K_BITS>(kv0, kv1, kv2, kv3, kq + off * (4 * K_BITS), ksc + off * 4, sh_pack, lane, compand_a);
  }

  half2 vx01 = ((const half2*)(v_in + in_off))[lane * 2];
  half2 vx23 = ((const half2*)(v_in + in_off))[lane * 2 + 1];
  float vv0 = __half2float(__low2half(vx01)), vv1 = __half2float(__high2half(vx01));
  float vv2 = __half2float(__low2half(vx23)), vv3 = __half2float(__high2half(vx23));
  had32_128(vv0, vv1, vv2, vv3, lane);

  if (pos < n_sinks && v_sink != nullptr) {
    half2* sp = (half2*)(v_sink + ((size_t)pos * num_kv_heads + kvh) * 128);
    sp[lane * 2] = __floats2half2_rn(vv0, vv1);
    sp[lane * 2 + 1] = __floats2half2_rn(vv2, vv3);
  }
  if (n_recent > 0 && v_recent != nullptr) {
    half2* rp = (half2*)(v_recent + ((size_t)(pos % n_recent) * num_kv_heads + kvh) * 128);
    rp[lane * 2] = __floats2half2_rn(vv0, vv1);
    rp[lane * 2 + 1] = __floats2half2_rn(vv2, vv3);
  }
  uint8_t* vpg = v_pages + pg_idx * page_bytes<V_BITS>();
  if constexpr (V_BITS == 16) {
    half2* bp = (half2*)((half*)vpg + off * 128);
    bp[lane * 2] = __floats2half2_rn(vv0, vv1);
    bp[lane * 2 + 1] = __floats2half2_rn(vv2, vv3);
  } else {
    uint32_t* vq = reinterpret_cast<uint32_t*>(vpg);
    half* vsc = reinterpret_cast<half*>(vpg + 32 * 4 * V_BITS * 4);
    pack_h32_128<V_BITS>(vv0, vv1, vv2, vv3, vq + off * (4 * V_BITS), vsc + off * 4, sh_pack, lane, compand_a);
  }
}

template <int K_BITS, int V_BITS>
__global__ __launch_bounds__(128, 6)
void paged_attn_tc_h32_ind(
    const half* __restrict__ q_in,
    const uint8_t* __restrict__ k_pages,
    const uint8_t* __restrict__ v_pages,
    const half* __restrict__ k_sink,
    const half* __restrict__ v_sink,
    const half* __restrict__ k_recent,
    const half* __restrict__ v_recent,
    float* __restrict__ part_o,
    float* __restrict__ part_ml,
    const int32_t* __restrict__ d_state,
    int num_q_heads, int num_kv_heads,
    int n_sinks, int n_recent, int num_splits, float sm_scale, float compand_a)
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
  const int pos0 = d_state[0];
  const int total_seqlen = d_state[1];
  const int cur_len = min(total_seqlen, pos0 + m + 1);
  // If testing synthetic 200k decode (d_state[2] > 0), attend to full total_seqlen!
  const int eff_len = (d_state[2] > 0) ? total_seqlen : cur_len;
  const int num_pages = (eff_len + 31) >> 5;
  const int recent_start = (n_recent > 0) ? max(n_sinks, total_seqlen - n_recent) : total_seqlen;

  int p_chunk = (num_pages + num_splits - 1) / num_splits;
  int pg0 = split * p_chunk;
  int pg1 = min(num_pages, pg0 + p_chunk);

  if (pg0 >= pg1) {
    if (tid < gqa) {
      int qh = kvh * gqa + tid;
      size_t ml_idx = (((size_t)m * num_q_heads + qh) * num_splits + split) * 2;
      part_ml[ml_idx] = -1e30f;
      part_ml[ml_idx + 1] = 0.0f;
    }
    return;
  }

  __shared__ union { half k[32][136]; half vt[128][34]; } sh_kv;
  __shared__ float sh_s[16][36];
  __shared__ half sh_p[16][36];
  __shared__ float sh_m[16];
  __shared__ float sh_l[16];
  __shared__ float sh_alpha[16];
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
      ((half2*)sh_kv.k[r])[lane * 2]     = __floats2half2_rn(q0, q1);
      ((half2*)sh_kv.k[r])[lane * 2 + 1] = __floats2half2_rn(q2, q3);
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
  const int my_slot = tid >> 2;
  const int my_sg   = tid & 3;
  const int k_row   = wid * 8 + gid;

  RawSubgroup<K_BITS> k_reg = load_subgroup_reg<K_BITS>(k_pages + ((size_t)pg0 * num_kv_heads + kvh) * page_bytes<K_BITS>(), tid);

  for (int pg = pg0; pg < pg1; ++pg) {
    const int base = pg << 5;
    const int lim = min(32, eff_len - base);
    const size_t pg_idx = (size_t)pg * num_kv_heads + kvh;
    const bool has_special = (base < n_sinks && k_sink != nullptr) || (base + 31 >= recent_start && k_recent != nullptr);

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
        dst[0] = *reinterpret_cast<uint4*>(&kh[0]);
        dst[1] = *reinterpret_cast<uint4*>(&kh[4]);
        dst[2] = *reinterpret_cast<uint4*>(&kh[8]);
        dst[3] = *reinterpret_cast<uint4*>(&kh[12]);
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
    if (pg + 1 < pg1) {
      k_next = load_subgroup_reg<K_BITS>(k_pages + ((size_t)(pg + 1) * num_kv_heads + kvh) * page_bytes<K_BITS>(), tid);
    }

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

    half2 vh[16];
    if constexpr (V_BITS != 16) {
      if (my_slot < lim) decode_subgroup_16h2<V_BITS>(v_reg, vlut_ptr, vh);
      else {
        #pragma unroll
        for (int j = 0; j < 16; ++j) vh[j] = __floats2half2_rn(0.0f, 0.0f);
      }
    }
    __syncthreads();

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
    if constexpr (V_BITS == 16) {
      auto scatter_u4 = [&](int idx, uint4 u) {
        int slot = idx >> 4;
        int d0 = (idx & 15) * 8;
        if (slot >= lim) u = make_uint4(0, 0, 0, 0);
        const half* hp = reinterpret_cast<const half*>(&u);
        #pragma unroll
        for (int j = 0; j < 8; ++j) sh_kv.vt[d0 + j][slot] = hp[j];
      };
      scatter_u4(tid,       v_reg.d0);
      scatter_u4(tid + 128, v_reg.d1);
      scatter_u4(tid + 256, v_reg.d2);
      scatter_u4(tid + 384, v_reg.d3);
    } else {
      const uint32_t* vu = reinterpret_cast<const uint32_t*>(vh);
      int d0 = my_sg * 32;
      int slot_even = my_slot & ~1;
      bool is_odd = (my_slot & 1) != 0;
      #pragma unroll
      for (int j = 0; j < 16; ++j) {
        uint32_t mine = vu[j];
        uint32_t peer = __shfl_xor_sync(0xffffffffu, mine, 4);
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
        if (src_v) {
          int d0 = my_sg * 32;
          for (int j = 0; j < 32; ++j) sh_kv.vt[d0 + j][my_slot] = src_v[j];
        }
      }
    }
    __syncthreads();

    float a_lo = (gid < gqa) ? sh_alpha[gid] : 1.0f;
    float a_hi = (gid + 8 < gqa) ? sh_alpha[gid + 8] : 1.0f;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      o_frag[nt][0] *= a_lo; o_frag[nt][1] *= a_lo;
      o_frag[nt][2] *= a_hi; o_frag[nt][3] *= a_hi;
    }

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
    k_reg = k_next;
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

#define INST_PG_IND(KB, VB)   template __global__ void paged_kv_store_h32_ind<KB, VB>(const half*, const half*, uint8_t*, uint8_t*, half*, half*, half*, half*, const int32_t*, int, int, int, float);   template __global__ void paged_attn_tc_h32_ind<KB, VB>(const half*, const uint8_t*, const uint8_t*, const half*, const half*, const half*, const half*, float*, float*, const int32_t*, int, int, int, int, int, float, float);

INST_PG_IND(16, 16)
INST_PG_IND(8, 8)
INST_PG_IND(4, 4)
INST_PG_IND(4, 3)
INST_PG_IND(4, 2)
INST_PG_IND(3, 2)
INST_PG_IND(2, 2)

// ============================================================
// LONG-CONTEXT SPECULATIVE VERIFY & PREFILL SUPERCHARGER:
// 1. Pre-rotate Q[M, NQ, 128] once by H32 * sm_scale * LOG2E (<2 us, 128 KiB -> 100% L2 resident!)
// 2. paged_attn_tc_h32_batched8_ind: 256 threads (2 warp-groups x 4 tokens = 8 tokens/block!)
//    Loads & unpacks each 32-token KV page ONCE from GDDR7 and reuses it across 8 query tokens!
//    -> 8x LESS GDDR7 KV TRAFFIC for M=16 DFlash-2 verify & prefill at 200k-1M context!!
// ============================================================
extern "C" __global__ void paged_h32_rot_q_f16(
    const half* __restrict__ q_in,
    half*       __restrict__ q_rot,
    int num_q_heads, float sm_scale)
{
  const int qh = blockIdx.x, m = blockIdx.y, lane = threadIdx.x;
  constexpr float LOG2E = 1.4426950408889634f;
  float qs = sm_scale * LOG2E;
  size_t off = ((size_t)m * num_q_heads + qh) * 128;
  const half2* qp = (const half2*)(q_in + off);
  half2 qx01 = qp[lane * 2], qx23 = qp[lane * 2 + 1];
  float q0 = __half2float(__low2half(qx01)), q1 = __half2float(__high2half(qx01));
  float q2 = __half2float(__low2half(qx23)), q3 = __half2float(__high2half(qx23));
  had32_128(q0, q1, q2, q3, lane);
  half2* op = (half2*)(q_rot + off);
  op[lane * 2]     = __floats2half2_rn(q0 * qs, q1 * qs);
  op[lane * 2 + 1] = __floats2half2_rn(q2 * qs, q3 * qs);
}

// Grid: (num_kv_heads, num_splits, ceil(M / 4)), Block: (256, 1, 1) -> ZERO register spill, 4x less GDDR7 KV traffic!
template <int K_BITS, int V_BITS>
__global__ __launch_bounds__(256, 2)
void paged_attn_tc_h32_batched4_ind(
    const half*    __restrict__ q_rot,
    const uint8_t* __restrict__ k_pages,
    const uint8_t* __restrict__ v_pages,
    const half*    __restrict__ k_sink,
    const half*    __restrict__ v_sink,
    const half*    __restrict__ k_recent,
    const half*    __restrict__ v_recent,
    float*         __restrict__ part_o,
    float*         __restrict__ part_ml,
    const int32_t* __restrict__ d_state,
    int M_total, int num_q_heads, int num_kv_heads,
    int n_sinks, int n_recent, int num_splits, float compand_a)
{
  const int kvh   = blockIdx.x, split = blockIdx.y, m_blk = blockIdx.z;
  const int tid   = threadIdx.x, wg = tid >> 7, ltid = tid & 127;
  const int wid   = ltid >> 5, lane = ltid & 31, gid = lane >> 2, t4 = lane & 3;
  const int gqa   = num_q_heads / num_kv_heads;
  const int pos0  = d_state[0], total_seqlen = d_state[1];
  const bool ov_full = (d_state[2] > 0);
  const int m_base = m_blk * 4 + wg * 2;
  const int max_eff_len = ov_full ? total_seqlen : min(total_seqlen, pos0 + min(M_total, (m_blk + 1) * 4));
  const int num_pages = (max_eff_len + 31) >> 5;
  const int recent_start = (n_recent > 0) ? max(n_sinks, total_seqlen - n_recent) : total_seqlen;

  int p_chunk = (num_pages + num_splits - 1) / num_splits;
  int pg0 = split * p_chunk, pg1 = min(num_pages, pg0 + p_chunk);
  if (pg0 >= pg1) {
    if (ltid < gqa) {
      int qh = kvh * gqa + ltid;
      for (int sm = 0; sm < 2; ++sm) {
        int m = m_base + sm;
        if (m < M_total) {
          size_t ml_idx = (((size_t)m * num_q_heads + qh) * num_splits + split) * 2;
          part_ml[ml_idx] = -1e30f; part_ml[ml_idx + 1] = 0.0f;
        }
      }
    }
    return;
  }

  __shared__ union { half k[32][136]; half vt[128][34]; } sh_kv;
  __shared__ float sh_s[2][16][36];
  __shared__ half  sh_p[2][2][16][36];
  __shared__ float sh_m[2][2][16], sh_l[2][2][16], sh_alpha[2][2][16];
  __shared__ half2 sh_klut[lut_h2_elems<K_BITS>()];
  __shared__ half2 sh_vlut[lut_h2_elems<V_BITS>()];

  if (wg == 0) init_lut<K_BITS>(sh_klut, ltid, compand_a);
  if constexpr (V_BITS != K_BITS) { if (wg == 1) init_lut<V_BITS>(sh_vlut, ltid, compand_a); }
  const half2* vlut_ptr = (V_BITS == K_BITS) ? sh_klut : sh_vlut;

  if (ltid < 16) {
    sh_m[wg][0][ltid] = -1e30f; sh_l[wg][0][ltid] = 0.0f;
    sh_m[wg][1][ltid] = -1e30f; sh_l[wg][1][ltid] = 0.0f;
  }
  __syncthreads();

  float o_frag[2][4][4] = {}; // ONLY 32 floats in regs -> ZERO spill!!
  const int my_slot = ltid >> 2, my_sg = ltid & 3, k_row = wid * 8 + gid;
  RawSubgroup<K_BITS> k_reg;
  RawSubgroup<V_BITS> v_reg;
  if (wg == 0) k_reg = load_subgroup_reg<K_BITS>(k_pages + ((size_t)pg0 * num_kv_heads + kvh) * page_bytes<K_BITS>(), ltid);

  for (int pg = pg0; pg < pg1; ++pg) {
    const int base = pg << 5;
    const int pg_lim = min(32, max_eff_len - base);
    const size_t pg_idx = (size_t)pg * num_kv_heads + kvh;
    const bool has_special = (base < n_sinks && k_sink != nullptr) || (base + 31 >= recent_start && k_recent != nullptr);

    if (wg == 1) v_reg = load_subgroup_reg<V_BITS>(v_pages + pg_idx * page_bytes<V_BITS>(), ltid);
    if (wg == 0) {
      if constexpr (K_BITS == 16) {
        uint4 z4 = make_uint4(0, 0, 0, 0);
        int i0 = ltid, i1 = ltid + 128, i2 = ltid + 256, i3 = ltid + 384;
        reinterpret_cast<uint4*>(sh_kv.k[i0 >> 4])[i0 & 15] = ((i0 >> 4) < pg_lim) ? k_reg.d0 : z4;
        reinterpret_cast<uint4*>(sh_kv.k[i1 >> 4])[i1 & 15] = ((i1 >> 4) < pg_lim) ? k_reg.d1 : z4;
        reinterpret_cast<uint4*>(sh_kv.k[i2 >> 4])[i2 & 15] = ((i2 >> 4) < pg_lim) ? k_reg.d2 : z4;
        reinterpret_cast<uint4*>(sh_kv.k[i3 >> 4])[i3 & 15] = ((i3 >> 4) < pg_lim) ? k_reg.d3 : z4;
      } else {
        uint4* dst = reinterpret_cast<uint4*>(sh_kv.k[my_slot] + my_sg * 32);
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
            uint4* d4 = reinterpret_cast<uint4*>(sh_kv.k[my_slot] + my_sg * 32);
            d4[0] = s4[0]; d4[1] = s4[1]; d4[2] = s4[2]; d4[3] = s4[3];
          }
        }
      }
    }
    __syncthreads();

    RawSubgroup<K_BITS> k_next;
    if (wg == 0 && pg + 1 < pg1) k_next = load_subgroup_reg<K_BITS>(k_pages + ((size_t)(pg + 1) * num_kv_heads + kvh) * page_bytes<K_BITS>(), ltid);

    #pragma unroll
    for (int sm = 0; sm < 2; ++sm) {
      int m = m_base + sm;
      int cur_len = ov_full ? total_seqlen : min(total_seqlen, pos0 + m + 1);
      int lim = (m < M_total) ? max(0, min(32, cur_len - base)) : 0;
      if (lim > 0) {
        const half* qm = q_rot + ((size_t)m * num_q_heads + kvh * gqa) * 128;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          int c0 = ks * 16 + t4 * 2;
          uint32_t a0 = __ldg(reinterpret_cast<const uint32_t*>(qm + (gid    ) * 128 + c0));
          uint32_t a1 = __ldg(reinterpret_cast<const uint32_t*>(qm + (gid + 8) * 128 + c0));
          uint32_t a2 = __ldg(reinterpret_cast<const uint32_t*>(qm + (gid    ) * 128 + c0 + 8));
          uint32_t a3 = __ldg(reinterpret_cast<const uint32_t*>(qm + (gid + 8) * 128 + c0 + 8));
          uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_kv.k[k_row][c0]);
          uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_kv.k[k_row][c0 + 8]);
          mma_m16n8k16_f32_f16(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1);
        }
        int sc0 = wid * 8 + t4 * 2;
        sh_s[wg][gid    ][sc0    ] = s0; sh_s[wg][gid    ][sc0 + 1] = s1;
        sh_s[wg][gid + 8][sc0    ] = s2; sh_s[wg][gid + 8][sc0 + 1] = s3;
        asm volatile("bar.sync %0, 128;" :: "r"(wg + 1));

        for (int r = wid; r < gqa; r += 4) {
          float val = (lane < lim) ? sh_s[wg][r][lane] : -1e30f;
          float tmax = val;
          #pragma unroll
          for (int o = 16; o > 0; o >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, o));
          float m_old = sh_m[wg][sm][r], m_new = fmaxf(m_old, tmax);
          float alpha = exp2f(m_old - m_new);
          float p = (lane < lim) ? exp2f(val - m_new) : 0.0f;
          float tsum = p;
          #pragma unroll
          for (int o = 16; o > 0; o >>= 1) tsum += __shfl_xor_sync(0xffffffffu, tsum, o);
          sh_p[wg][sm][r][lane] = __float2half_rn(p);
          if (lane == 0) { sh_m[wg][sm][r] = m_new; sh_l[wg][sm][r] = fmaf(sh_l[wg][sm][r], alpha, tsum); sh_alpha[wg][sm][r] = alpha; }
        }
        asm volatile("bar.sync %0, 128;" :: "r"(wg + 1));
      } else { if (ltid < gqa) sh_alpha[wg][sm][ltid] = 1.0f; }
    }
    __syncthreads();

    if (wg == 1) {
      if constexpr (V_BITS == 16) {
        auto scatter_u4 = [&](int idx, uint4 u) {
          int slot = idx >> 4, d0 = (idx & 15) * 8;
          if (slot >= pg_lim) u = make_uint4(0, 0, 0, 0);
          const half* hp = reinterpret_cast<const half*>(&u);
          #pragma unroll
          for (int j = 0; j < 8; ++j) sh_kv.vt[d0 + j][slot] = hp[j];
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
          *reinterpret_cast<uint32_t*>(&sh_kv.vt[d0 + j * 2 + (is_odd ? 1 : 0)][slot_even]) = lo | hi;
        }
      }
      if (has_special) {
        int p = base + my_slot;
        if (p < base + pg_lim) {
          const half* src_v = nullptr;
          if (p < n_sinks && v_sink != nullptr) src_v = v_sink + ((size_t)p * num_kv_heads + kvh) * 128 + my_sg * 32;
          else if (p >= recent_start && v_recent != nullptr) src_v = v_recent + ((size_t)(p % n_recent) * num_kv_heads + kvh) * 128 + my_sg * 32;
          if (src_v) { int d0 = my_sg * 32; for (int j = 0; j < 32; ++j) sh_kv.vt[d0 + j][my_slot] = src_v[j]; }
        }
      }
    }
    __syncthreads();

    #pragma unroll
    for (int sm = 0; sm < 2; ++sm) {
      int m = m_base + sm;
      int cur_len = ov_full ? total_seqlen : min(total_seqlen, pos0 + m + 1);
      int lim = (m < M_total) ? max(0, min(32, cur_len - base)) : 0;
      if (lim > 0) {
        float a_lo = sh_alpha[wg][sm][gid], a_hi = sh_alpha[wg][sm][gid + 8];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          o_frag[sm][nt][0] *= a_lo; o_frag[sm][nt][1] *= a_lo;
          o_frag[sm][nt][2] *= a_hi; o_frag[sm][nt][3] *= a_hi;
        }
        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
          int kbase = kt * 16 + t4 * 2;
          uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&sh_p[wg][sm][gid    ][kbase]);
          uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&sh_p[wg][sm][gid + 8][kbase]);
          uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&sh_p[wg][sm][gid    ][kbase + 8]);
          uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&sh_p[wg][sm][gid + 8][kbase + 8]);
          #pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            int col = wid * 32 + nt * 8 + gid;
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_kv.vt[col][kbase]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_kv.vt[col][kbase + 8]);
            mma_m16n8k16_f32_f16(o_frag[sm][nt][0], o_frag[sm][nt][1], o_frag[sm][nt][2], o_frag[sm][nt][3], pa0, pa1, pa2, pa3, b0, b1);
          }
        }
      }
    }
    __syncthreads();
    if (wg == 0) k_reg = k_next;
  }

  constexpr float LN2 = 0.6931471805599453f;
  for (int sm = 0; sm < 2; ++sm) {
    int m = m_base + sm;
    if (m >= M_total) continue;
    size_t base_r0 = (((size_t)m * num_q_heads + (kvh * gqa + gid    )) * num_splits + split) * 128;
    size_t base_r1 = (((size_t)m * num_q_heads + (kvh * gqa + gid + 8)) * num_splits + split) * 128;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      int c = wid * 32 + nt * 8 + t4 * 2;
      part_o[base_r0 + c] = o_frag[sm][nt][0]; part_o[base_r0 + c + 1] = o_frag[sm][nt][1];
      part_o[base_r1 + c] = o_frag[sm][nt][2]; part_o[base_r1 + c + 1] = o_frag[sm][nt][3];
    }
    if (ltid < gqa) {
      int qh = kvh * gqa + ltid;
      size_t ml_idx = (((size_t)m * num_q_heads + qh) * num_splits + split) * 2;
      part_ml[ml_idx + 0] = sh_m[wg][sm][ltid] * LN2; part_ml[ml_idx + 1] = sh_l[wg][sm][ltid];
    }
  }
}

#define INST_PG_B4(KB, VB)   template __global__ void paged_attn_tc_h32_batched4_ind<KB, VB>(     const half*, const uint8_t*, const uint8_t*, const half*, const half*, const half*, const half*,     float*, float*, const int32_t*, int, int, int, int, int, int, float);

INST_PG_B4(16, 16)
INST_PG_B4(8, 8)
INST_PG_B4(4, 4)
INST_PG_B4(4, 3)
INST_PG_B4(4, 2)
INST_PG_B4(3, 2)
INST_PG_B4(2, 2)

// === ZERO_SPILL_BM_V3 ===
template <int K_BITS, int V_BITS, int NWG>
__global__ __launch_bounds__(NWG * 128, NWG == 4 ? 2 : 1)
void paged_attn_tc_h32_bmz_ind(
    const half*    __restrict__ q_rot,
    const uint8_t* __restrict__ k_pages,
    const uint8_t* __restrict__ v_pages,
    const half*    __restrict__ k_sink,
    const half*    __restrict__ v_sink,
    const half*    __restrict__ k_recent,
    const half*    __restrict__ v_recent,
    float*         __restrict__ part_o,
    float*         __restrict__ part_ml,
    const int32_t* __restrict__ d_state,
    int M_total, int num_q_heads, int num_kv_heads,
    int n_sinks, int n_recent, int num_splits, float compand_a)
{
  const int kvh   = blockIdx.x, split = blockIdx.y, m_blk = blockIdx.z;
  const int tid   = threadIdx.x, wg = tid >> 7, ltid = tid & 127;
  const int wid   = ltid >> 5, lane = ltid & 31, gid = lane >> 2, t4 = lane & 3;
  const int gqa   = num_q_heads / num_kv_heads;
  const int pos0  = d_state[0], total_seqlen = d_state[1];
  const bool ov_full = (d_state[2] > 0);
  const int m = m_blk * NWG + wg;
  const int max_eff_len = ov_full ? total_seqlen : min(total_seqlen, pos0 + min(M_total, (m_blk + 1) * NWG));
  const int num_pages = (max_eff_len + 31) >> 5;
  const int recent_start = (n_recent > 0) ? max(n_sinks, total_seqlen - n_recent) : total_seqlen;

  int p_chunk = (num_pages + num_splits - 1) / num_splits;
  int pg0 = split * p_chunk, pg1 = min(num_pages, pg0 + p_chunk);
  if (pg0 >= pg1) {
    if (m < M_total && ltid < gqa) {
      int qh = kvh * gqa + ltid;
      size_t ml_idx = (((size_t)m * num_q_heads + qh) * num_splits + split) * 2;
      part_ml[ml_idx] = -1e30f; part_ml[ml_idx + 1] = 0.0f;
    }
    return;
  }

  __shared__ union { half k[32][136]; half vt[128][34]; } sh_kv;
  __shared__ union { float s[NWG][16][36]; half p[NWG][16][36]; } sh_sp;
  __shared__ float sh_m[NWG][16], sh_l[NWG][16], sh_alpha[NWG][16];
  __shared__ half2 sh_klut[lut_h2_elems<K_BITS>()];
  __shared__ half2 sh_vlut[lut_h2_elems<V_BITS>()];

  if (wg == 0) init_lut<K_BITS>(sh_klut, ltid, compand_a);
  if constexpr (V_BITS != K_BITS) { if (wg == 1) init_lut<V_BITS>(sh_vlut, ltid, compand_a); }
  const half2* vlut_ptr = (V_BITS == K_BITS) ? sh_klut : sh_vlut;

  if (ltid < 16) { sh_m[wg][ltid] = -1e30f; sh_l[wg][ltid] = 0.0f; sh_alpha[wg][ltid] = 1.0f; }
  __syncthreads();

  float o_frag[4][4] = {}; // ONLY 16 floats per thread -> ZERO SPILL!!
  const int my_slot = ltid >> 2, my_sg = ltid & 3, k_row = wid * 8 + gid;
  const int cur_len = ov_full ? total_seqlen : min(total_seqlen, pos0 + m + 1);
  const half* qm = (m < M_total) ? (q_rot + ((size_t)m * num_q_heads + kvh * gqa) * 128) : nullptr;

  RawSubgroup<K_BITS> k_reg;
  RawSubgroup<V_BITS> v_reg;
  if (wg == 0) k_reg = load_subgroup_reg<K_BITS>(k_pages + ((size_t)pg0 * num_kv_heads + kvh) * page_bytes<K_BITS>(), ltid);

  for (int pg = pg0; pg < pg1; ++pg) {
    const int base = pg << 5;
    const int pg_lim = min(32, max_eff_len - base);
    const size_t pg_idx = (size_t)pg * num_kv_heads + kvh;
    const bool has_special = (base < n_sinks && k_sink != nullptr) || (base + 31 >= recent_start && k_recent != nullptr);

    if (wg == 1) v_reg = load_subgroup_reg<V_BITS>(v_pages + pg_idx * page_bytes<V_BITS>(), ltid);
    if (wg == 0) {
      if constexpr (K_BITS == 16) {
        uint4 z4 = make_uint4(0, 0, 0, 0);
        int i0 = ltid, i1 = ltid + 128, i2 = ltid + 256, i3 = ltid + 384;
        reinterpret_cast<uint4*>(sh_kv.k[i0 >> 4])[i0 & 15] = ((i0 >> 4) < pg_lim) ? k_reg.d0 : z4;
        reinterpret_cast<uint4*>(sh_kv.k[i1 >> 4])[i1 & 15] = ((i1 >> 4) < pg_lim) ? k_reg.d1 : z4;
        reinterpret_cast<uint4*>(sh_kv.k[i2 >> 4])[i2 & 15] = ((i2 >> 4) < pg_lim) ? k_reg.d2 : z4;
        reinterpret_cast<uint4*>(sh_kv.k[i3 >> 4])[i3 & 15] = ((i3 >> 4) < pg_lim) ? k_reg.d3 : z4;
      } else {
        uint4* dst = reinterpret_cast<uint4*>(sh_kv.k[my_slot] + my_sg * 32);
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
            uint4* d4 = reinterpret_cast<uint4*>(sh_kv.k[my_slot] + my_sg * 32);
            d4[0] = s4[0]; d4[1] = s4[1]; d4[2] = s4[2]; d4[3] = s4[3];
          }
        }
      }
    }
    __syncthreads();

    RawSubgroup<K_BITS> k_next;
    if (wg == 0 && pg + 1 < pg1) k_next = load_subgroup_reg<K_BITS>(k_pages + ((size_t)(pg + 1) * num_kv_heads + kvh) * page_bytes<K_BITS>(), ltid);

    const int lim = (m < M_total) ? max(0, min(32, cur_len - base)) : 0;
    if (lim > 0) {
      float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
      #pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        int c0 = ks * 16 + t4 * 2;
        uint32_t a0 = __ldg(reinterpret_cast<const uint32_t*>(qm + (gid    ) * 128 + c0));
        uint32_t a1 = __ldg(reinterpret_cast<const uint32_t*>(qm + (gid + 8) * 128 + c0));
        uint32_t a2 = __ldg(reinterpret_cast<const uint32_t*>(qm + (gid    ) * 128 + c0 + 8));
        uint32_t a3 = __ldg(reinterpret_cast<const uint32_t*>(qm + (gid + 8) * 128 + c0 + 8));
        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_kv.k[k_row][c0]);
        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_kv.k[k_row][c0 + 8]);
        mma_m16n8k16_f32_f16(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1);
      }
      int col0 = wid * 8 + t4 * 2;
      sh_sp.s[wg][gid    ][col0    ] = s0;
      sh_sp.s[wg][gid    ][col0 + 1] = s1;
      sh_sp.s[wg][gid + 8][col0    ] = s2;
      sh_sp.s[wg][gid + 8][col0 + 1] = s3;
    }
    __syncthreads();

    // Softmax in registers (4 rows per warp -> 4 floats/thread), ALSO decode V in wg==1 concurrently!
    half p_reg[4] = {__float2half(0.0f), __float2half(0.0f), __float2half(0.0f), __float2half(0.0f)};
    if (lim > 0) {
      #pragma unroll
      for (int ri = 0; ri < 4; ++ri) {
        int r = wid * 4 + ri;
        if (r < gqa) {
          float sv = (lane < lim) ? sh_sp.s[wg][r][lane] : -1e30f;
          float rmax = sv;
          #pragma unroll
          for (int o = 16; o > 0; o >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, o));
          float m_old = sh_m[wg][r];
          float m_new = fmaxf(m_old, rmax);
          float alpha = exp2f(m_old - m_new);
          float pv = (lane < lim) ? exp2f(sv - m_new) : 0.0f;
          float lsum = pv;
          #pragma unroll
          for (int o = 16; o > 0; o >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, o);
          if (lane == 0) {
            sh_m[wg][r] = m_new;
            sh_l[wg][r] = fmaf(sh_l[wg][r], alpha, lsum);
            sh_alpha[wg][r] = alpha;
          }
          p_reg[ri] = __float2half_rn(pv);
        }
      }
    } else if (ltid < gqa) {
      sh_alpha[wg][ltid] = 1.0f;
    }
    __syncthreads(); // All warps done reading sh_sp.s AND sh_kv.k!

    // Write sh_sp.p AND decode V into sh_kv.vt concurrently!
    if (lim > 0) {
      #pragma unroll
      for (int ri = 0; ri < 4; ++ri) {
        sh_sp.p[wg][wid * 4 + ri][lane] = p_reg[ri];
      }
    }
    if (wg == 1) {
      if constexpr (V_BITS == 16) {
        auto scatter_u4 = [&](int idx, uint4 u) {
          int slot = idx >> 4, d0 = (idx & 15) * 8;
          if (slot >= pg_lim) u = make_uint4(0, 0, 0, 0);
          const half* hp = reinterpret_cast<const half*>(&u);
          #pragma unroll
          for (int j = 0; j < 8; ++j) sh_kv.vt[d0 + j][slot] = hp[j];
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
          *reinterpret_cast<uint32_t*>(&sh_kv.vt[d0 + j * 2 + (is_odd ? 1 : 0)][slot_even]) = lo | hi;
        }
      }
      if (has_special) {
        int p = base + my_slot;
        if (p < base + pg_lim) {
          const half* src_v = nullptr;
          if (p < n_sinks && v_sink != nullptr) src_v = v_sink + ((size_t)p * num_kv_heads + kvh) * 128 + my_sg * 32;
          else if (p >= recent_start && v_recent != nullptr) src_v = v_recent + ((size_t)(p % n_recent) * num_kv_heads + kvh) * 128 + my_sg * 32;
          if (src_v) { int d0 = my_sg * 32; for (int j = 0; j < 32; ++j) sh_kv.vt[d0 + j][my_slot] = src_v[j]; }
        }
      }
    }
    __syncthreads();

    if (lim > 0) {
      float a_lo = sh_alpha[wg][gid], a_hi = sh_alpha[wg][gid + 8];
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        o_frag[nt][0] *= a_lo; o_frag[nt][1] *= a_lo;
        o_frag[nt][2] *= a_hi; o_frag[nt][3] *= a_hi;
      }
      #pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        int kbase = kt * 16 + t4 * 2;
        uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&sh_sp.p[wg][gid    ][kbase]);
        uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&sh_sp.p[wg][gid + 8][kbase]);
        uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&sh_sp.p[wg][gid    ][kbase + 8]);
        uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&sh_sp.p[wg][gid + 8][kbase + 8]);
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          int col = wid * 32 + nt * 8 + gid;
          uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_kv.vt[col][kbase]);
          uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_kv.vt[col][kbase + 8]);
          mma_m16n8k16_f32_f16(o_frag[nt][0], o_frag[nt][1], o_frag[nt][2], o_frag[nt][3], pa0, pa1, pa2, pa3, b0, b1);
        }
      }
    }
    __syncthreads();
    if (wg == 0) k_reg = k_next;
  }

  constexpr float LN2 = 0.6931471805599453f;
  if (m < M_total) {
    if (gid < gqa) {
      size_t base_r0 = (((size_t)m * num_q_heads + (kvh * gqa + gid)) * num_splits + split) * 128;
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        int c = wid * 32 + nt * 8 + t4 * 2;
        part_o[base_r0 + c] = o_frag[nt][0]; part_o[base_r0 + c + 1] = o_frag[nt][1];
      }
    }
    if (gid + 8 < gqa) {
      size_t base_r1 = (((size_t)m * num_q_heads + (kvh * gqa + gid + 8)) * num_splits + split) * 128;
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        int c = wid * 32 + nt * 8 + t4 * 2;
        part_o[base_r1 + c] = o_frag[nt][2]; part_o[base_r1 + c + 1] = o_frag[nt][3];
      }
    }
    if (ltid < gqa) {
      int qh = kvh * gqa + ltid;
      size_t ml_idx = (((size_t)m * num_q_heads + qh) * num_splits + split) * 2;
      part_ml[ml_idx + 0] = sh_m[wg][ltid] * LN2; part_ml[ml_idx + 1] = sh_l[wg][ltid];
    }
  }
}

#define INST_PG_BMZ(KB, VB) \
  template __global__ void paged_attn_tc_h32_bmz_ind<KB, VB, 4>(const half*, const uint8_t*, const uint8_t*, const half*, const half*, const half*, const half*, float*, float*, const int32_t*, int, int, int, int, int, int, float); \
  template __global__ void paged_attn_tc_h32_bmz_ind<KB, VB, 8>(const half*, const uint8_t*, const uint8_t*, const half*, const half*, const half*, const half*, float*, float*, const int32_t*, int, int, int, int, int, int, float);

INST_PG_BMZ(16, 16)
INST_PG_BMZ(8, 8)
INST_PG_BMZ(4, 4)
INST_PG_BMZ(4, 3)
INST_PG_BMZ(4, 2)
INST_PG_BMZ(3, 2)
INST_PG_BMZ(2, 2)
// === WARP8_REG_SOFTMAX ===
// 256 threads = 8 warps = 8 tokens/block!
// - Warps 0..3 decode K into sh_k[32][136] WHILE Warps 4..7 decode V into sh_vt[128][34] concurrently!
// - Each warp holds its token's Q[16,128] 100% IN REGISTERS (q_frag[8][4]) -> ZERO __ldg in inner loop!
// - Q@K^T (4x ILP), warp-local register softmax (4-thread shfl, ZERO sh_sp smem, ZERO barriers!), and P@V
//   all execute straight out of registers with only 2 __syncthreads() per 32-token KV page!
template <int K_BITS, int V_BITS>
__global__ __launch_bounds__(256, 1)
void paged_attn_tc_h32_warp8_ind(
    const half*    __restrict__ q_rot,
    const uint8_t* __restrict__ k_pages,
    const uint8_t* __restrict__ v_pages,
    const half*    __restrict__ k_sink,
    const half*    __restrict__ v_sink,
    const half*    __restrict__ k_recent,
    const half*    __restrict__ v_recent,
    float*         __restrict__ part_o,
    float*         __restrict__ part_ml,
    const int32_t* __restrict__ d_state,
    int M_total, int num_q_heads, int num_kv_heads,
    int n_sinks, int n_recent, int num_splits, float compand_a)
{
  const int kvh   = blockIdx.x, split = blockIdx.y, m_blk = blockIdx.z;
  const int tid   = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int gid   = lane >> 2, t4 = lane & 3;
  const int gqa   = num_q_heads / num_kv_heads;
  const int pos0  = d_state[0], total_seqlen = d_state[1];
  const bool ov_full = (d_state[2] > 0);
  const int m = m_blk * 8 + wid;
  const int max_eff_len = ov_full ? total_seqlen : min(total_seqlen, pos0 + min(M_total, (m_blk + 1) * 8));
  const int num_pages = (max_eff_len + 31) >> 5;
  const int recent_start = (n_recent > 0) ? max(n_sinks, total_seqlen - n_recent) : total_seqlen;

  int p_chunk = (num_pages + num_splits - 1) / num_splits;
  int pg0 = split * p_chunk, pg1 = min(num_pages, pg0 + p_chunk);
  if (pg0 >= pg1) {
    if (m < M_total && lane < gqa) {
      int qh = kvh * gqa + lane;
      size_t ml_idx = (((size_t)m * num_q_heads + qh) * num_splits + split) * 2;
      part_ml[ml_idx] = -1e30f; part_ml[ml_idx + 1] = 0.0f;
    }
    return;
  }

  __shared__ half sh_k[32][136];
  __shared__ half sh_vt[128][34];
  __shared__ half2 sh_klut[lut_h2_elems<K_BITS>()];
  __shared__ half2 sh_vlut[lut_h2_elems<V_BITS>()];

  const int half_id = tid >> 7, ltid = tid & 127;
  if (half_id == 0) init_lut<K_BITS>(sh_klut, ltid, compand_a);
  if constexpr (V_BITS != K_BITS) { if (half_id == 1) init_lut<V_BITS>(sh_vlut, ltid, compand_a); }
  const half2* vlut_ptr = (V_BITS == K_BITS) ? sh_klut : sh_vlut;

  // Load this warp's Q[16, 128] straight into registers ONCE!
  uint32_t q_frag[8][4];
  if (m < M_total) {
    const half* qm = q_rot + ((size_t)m * num_q_heads + kvh * gqa) * 128;
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      int c0 = ks * 16 + t4 * 2;
      q_frag[ks][0] = (gid     < gqa) ? __ldg(reinterpret_cast<const uint32_t*>(qm + (gid    ) * 128 + c0))     : 0u;
      q_frag[ks][1] = (gid + 8 < gqa) ? __ldg(reinterpret_cast<const uint32_t*>(qm + (gid + 8) * 128 + c0))     : 0u;
      q_frag[ks][2] = (gid     < gqa) ? __ldg(reinterpret_cast<const uint32_t*>(qm + (gid    ) * 128 + c0 + 8)) : 0u;
      q_frag[ks][3] = (gid + 8 < gqa) ? __ldg(reinterpret_cast<const uint32_t*>(qm + (gid + 8) * 128 + c0 + 8)) : 0u;
    }
  } else {
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) q_frag[ks][0] = q_frag[ks][1] = q_frag[ks][2] = q_frag[ks][3] = 0u;
  }

  float o_frag[16][4] = {};
  float m_lo = -1e30f, l_lo = 0.0f;
  float m_hi = -1e30f, l_hi = 0.0f;
  const int cur_len = ov_full ? total_seqlen : min(total_seqlen, pos0 + m + 1);
  const int my_slot = ltid >> 2, my_sg = ltid & 3;

  RawSubgroup<K_BITS> k_reg;
  RawSubgroup<V_BITS> v_reg;
  if (half_id == 0) k_reg = load_subgroup_reg<K_BITS>(k_pages + ((size_t)pg0 * num_kv_heads + kvh) * page_bytes<K_BITS>(), ltid);
  else              v_reg = load_subgroup_reg<V_BITS>(v_pages + ((size_t)pg0 * num_kv_heads + kvh) * page_bytes<V_BITS>(), ltid);
  __syncthreads();

  for (int pg = pg0; pg < pg1; ++pg) {
    const int base = pg << 5;
    const int pg_lim = min(32, max_eff_len - base);
    const bool has_special = (base < n_sinks && k_sink != nullptr) || (base + 31 >= recent_start && k_recent != nullptr);

    // Decode K (warps 0..3) AND V (warps 4..7) CONCURRENTLY!
    if (half_id == 0) {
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

    // Prefetch NEXT page K & V into registers while all 8 warps compute Q@K^T + Softmax + P@V!
    if (pg + 1 < pg1) {
      size_t nxt_idx = (size_t)(pg + 1) * num_kv_heads + kvh;
      if (half_id == 0) k_reg = load_subgroup_reg<K_BITS>(k_pages + nxt_idx * page_bytes<K_BITS>(), ltid);
      else              v_reg = load_subgroup_reg<V_BITS>(v_pages + nxt_idx * page_bytes<V_BITS>(), ltid);
    }

    const int lim = (m < M_total) ? max(0, min(32, cur_len - base)) : 0;
    if (lim > 0) {
      float s[4][4] = {};
      #pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        int c0 = ks * 16 + t4 * 2;
        uint32_t a0 = q_frag[ks][0], a1 = q_frag[ks][1], a2 = q_frag[ks][2], a3 = q_frag[ks][3];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          int kr = nt * 8 + gid;
          uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_k[kr][c0]);
          uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_k[kr][c0 + 8]);
          mma_m16n8k16_f32_f16(s[nt][0], s[nt][1], s[nt][2], s[nt][3], a0, a1, a2, a3, b0, b1);
        }
      }

      // 100% register-local online softmax (4-thread butterfly over t4=0..3, ZERO smem, ZERO barriers!)
      float rmax_lo = -1e30f, rmax_hi = -1e30f;
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        int col0 = nt * 8 + t4 * 2;
        if (col0 >= lim)     { s[nt][0] = -1e30f; s[nt][2] = -1e30f; }
        if (col0 + 1 >= lim) { s[nt][1] = -1e30f; s[nt][3] = -1e30f; }
        rmax_lo = fmaxf(rmax_lo, fmaxf(s[nt][0], s[nt][1]));
        rmax_hi = fmaxf(rmax_hi, fmaxf(s[nt][2], s[nt][3]));
      }
      rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xffffffffu, rmax_lo, 1));
      rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xffffffffu, rmax_lo, 2));
      rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xffffffffu, rmax_hi, 1));
      rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xffffffffu, rmax_hi, 2));

      float m_new_lo = fmaxf(m_lo, rmax_lo), alpha_lo = exp2f(m_lo - m_new_lo);
      float m_new_hi = fmaxf(m_hi, rmax_hi), alpha_hi = exp2f(m_hi - m_new_hi);

      uint32_t pa_lo[4], pa_hi[4];
      float lsum_lo = 0.0f, lsum_hi = 0.0f;
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        int col0 = nt * 8 + t4 * 2;
        float p0 = (col0     < lim) ? exp2f(s[nt][0] - m_new_lo) : 0.0f;
        float p1 = (col0 + 1 < lim) ? exp2f(s[nt][1] - m_new_lo) : 0.0f;
        float p2 = (col0     < lim) ? exp2f(s[nt][2] - m_new_hi) : 0.0f;
        float p3 = (col0 + 1 < lim) ? exp2f(s[nt][3] - m_new_hi) : 0.0f;
        lsum_lo += p0 + p1; lsum_hi += p2 + p3;
        half2 h01 = __floats2half2_rn(p0, p1);
        half2 h23 = __floats2half2_rn(p2, p3);
        pa_lo[nt] = *reinterpret_cast<const uint32_t*>(&h01);
        pa_hi[nt] = *reinterpret_cast<const uint32_t*>(&h23);
      }
      lsum_lo += __shfl_xor_sync(0xffffffffu, lsum_lo, 1);
      lsum_lo += __shfl_xor_sync(0xffffffffu, lsum_lo, 2);
      lsum_hi += __shfl_xor_sync(0xffffffffu, lsum_hi, 1);
      lsum_hi += __shfl_xor_sync(0xffffffffu, lsum_hi, 2);
      m_lo = m_new_lo; l_lo = fmaf(l_lo, alpha_lo, lsum_lo);
      m_hi = m_new_hi; l_hi = fmaf(l_hi, alpha_hi, lsum_hi);

      #pragma unroll
      for (int nt = 0; nt < 16; ++nt) {
        o_frag[nt][0] *= alpha_lo; o_frag[nt][1] *= alpha_lo;
        o_frag[nt][2] *= alpha_hi; o_frag[nt][3] *= alpha_hi;
      }

      #pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        uint32_t pa0 = pa_lo[kt * 2 + 0], pa1 = pa_hi[kt * 2 + 0];
        uint32_t pa2 = pa_lo[kt * 2 + 1], pa3 = pa_hi[kt * 2 + 1];
        int kbase = kt * 16 + t4 * 2;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
          int col = nt * 8 + gid;
          uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_vt[col][kbase]);
          uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_vt[col][kbase + 8]);
          mma_m16n8k16_f32_f16(o_frag[nt][0], o_frag[nt][1], o_frag[nt][2], o_frag[nt][3], pa0, pa1, pa2, pa3, b0, b1);
        }
      }
    }
    __syncthreads();
  }

  constexpr float LN2 = 0.6931471805599453f;
  if (m < M_total) {
    if (gid < gqa) {
      size_t base_r0 = (((size_t)m * num_q_heads + (kvh * gqa + gid)) * num_splits + split) * 128;
      #pragma unroll
      for (int nt = 0; nt < 16; ++nt) {
        int c = nt * 8 + t4 * 2;
        part_o[base_r0 + c] = o_frag[nt][0]; part_o[base_r0 + c + 1] = o_frag[nt][1];
      }
      if (t4 == 0) {
        size_t ml_idx = (((size_t)m * num_q_heads + (kvh * gqa + gid)) * num_splits + split) * 2;
        part_ml[ml_idx + 0] = m_lo * LN2; part_ml[ml_idx + 1] = l_lo;
      }
    }
    if (gid + 8 < gqa) {
      size_t base_r1 = (((size_t)m * num_q_heads + (kvh * gqa + gid + 8)) * num_splits + split) * 128;
      #pragma unroll
      for (int nt = 0; nt < 16; ++nt) {
        int c = nt * 8 + t4 * 2;
        part_o[base_r1 + c] = o_frag[nt][2]; part_o[base_r1 + c + 1] = o_frag[nt][3];
      }
      if (t4 == 0) {
        size_t ml_idx = (((size_t)m * num_q_heads + (kvh * gqa + gid + 8)) * num_splits + split) * 2;
        part_ml[ml_idx + 0] = m_hi * LN2; part_ml[ml_idx + 1] = l_hi;
      }
    }
  }
}

#define INST_PG_W8(KB, VB)   template __global__ void paged_attn_tc_h32_warp8_ind<KB, VB>(const half*, const uint8_t*, const uint8_t*, const half*, const half*, const half*, const half*, float*, float*, const int32_t*, int, int, int, int, int, int, float);

INST_PG_W8(16, 16)
INST_PG_W8(8, 8)
INST_PG_W8(4, 4)
INST_PG_W8(4, 3)
INST_PG_W8(4, 2)
INST_PG_W8(3, 2)
INST_PG_W8(2, 2)
