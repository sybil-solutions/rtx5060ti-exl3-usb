#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

// ============================================================================
// INKLING-2-MINI WAVE 1–3 BLACKWELL sm_120 ULTRA-FAST KERNELS
// ALL ZERO-STACK (STACK:0), ZERO-SPILL (LOCAL:0), ZERO-LUT FP16x2!
// ============================================================================

__device__ __forceinline__ float wsum32(float v) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float bsum256(float v, float* sm) {
  int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  v = wsum32(v);
  if (lane == 0) sm[wid] = v;
  __syncthreads();
  if (wid == 0) {
    v = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
    v = wsum32(v);
    if (lane == 0) sm[0] = v;
  }
  __syncthreads();
  return sm[0];
}

__device__ __forceinline__ void had4_reg(float& v0, float& v1, float& v2, float& v3) {
  float s0 = v0 + v1, d0 = v0 - v1;
  float s1 = v2 + v3, d1 = v2 - v3;
  v0 = s0 + s1; v1 = d0 + d1; v2 = s0 - s1; v3 = d0 - d1;
}

__device__ __forceinline__ void had32_128(float& v0, float& v1, float& v2, float& v3, int lane) {
  constexpr float r32 = 0.17677669529663688110f;
  had4_reg(v0, v1, v2, v3);
  #pragma unroll
  for (int i = 1; i < 8; i <<= 1) {
    float o0 = __shfl_xor_sync(0xffffffffu, v0, i), o1 = __shfl_xor_sync(0xffffffffu, v1, i);
    float o2 = __shfl_xor_sync(0xffffffffu, v2, i), o3 = __shfl_xor_sync(0xffffffffu, v3, i);
    float sgn = (lane & i) ? -1.0f : 1.0f;
    v0 = fmaf(v0, sgn, o0); v1 = fmaf(v1, sgn, o1); v2 = fmaf(v2, sgn, o2); v3 = fmaf(v3, sgn, o3);
  }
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

template <int BITS> struct RawSub { uint4 d; half sc; };
template <> struct RawSub<2>  { uint2 d; half sc; };
template <> struct RawSub<3>  { uint32_t w0, w1, w2; half sc; };
template <> struct RawSub<4>  { uint4 d; half sc; };

template <int BITS>
__device__ __forceinline__ RawSub<BITS> load_sub_reg(const uint8_t* __restrict__ pg_ptr, int tid) {
  RawSub<BITS> r;
  if constexpr (BITS == 4) {
    const uint4* q = reinterpret_cast<const uint4*>(pg_ptr);
    const half* sc = reinterpret_cast<const half*>(pg_ptr + 32 * 4 * 4 * 4);
    r.d = __ldg(&q[tid]); r.sc = __ldg(&sc[tid]);
  } else if constexpr (BITS == 3) {
    const uint32_t* q = reinterpret_cast<const uint32_t*>(pg_ptr);
    const half* sc = reinterpret_cast<const half*>(pg_ptr + 32 * 4 * 3 * 4);
    r.w0 = __ldg(&q[tid * 3 + 0]); r.w1 = __ldg(&q[tid * 3 + 1]); r.w2 = __ldg(&q[tid * 3 + 2]);
    r.sc = __ldg(&sc[tid]);
  } else if constexpr (BITS == 2) {
    const uint2* q = reinterpret_cast<const uint2*>(pg_ptr);
    const half* sc = reinterpret_cast<const half*>(pg_ptr + 32 * 4 * 2 * 4);
    r.d = __ldg(&q[tid]); r.sc = __ldg(&sc[tid]);
  }
  return r;
}

// ZERO-SMEM, ZERO-LUT, ZERO-BANK-CONFLICT IEEE-754 FP16x2 Algebraic Decode (0x64006400u trick!)
// - UNIFORM=true  (compand_a == 0): 2 FP16x2 ops/pair (HSUB2 + HFMA2) -> 3.7x fewer decode insts, ZERO cancellation!
// - UNIFORM=false (compand_a >  0): folded ca_s/coma_s LMCubic -> saves 16 HMUL2/page!
// Decodes 32 halfs (16 half2s) into registers `out_h[16]` for either direct K store or paired-V warp-shuffle store!
template <int BITS, bool UNIFORM>
__device__ __forceinline__ void decode_sub_to_regs(
    const RawSub<BITS>& r, half2 (&out_h)[16], float compand_a)
{
  const float sc_f  = __half2float(r.sc);
  const half2 c1024 = __float2half2_rn(1024.0f);
  const half2 ca_s   = __float2half2_rn((compand_a > 0.0f ? compand_a : 1.0f) * sc_f);
  const half2 coma_s = __float2half2_rn((compand_a > 0.0f ? (1.0f - compand_a) : 0.0f) * sc_f);

  if constexpr (BITS == 4) {
    const half2 cstep  = __float2half2_rn(0.125f);
    const half2 cbias  = __float2half2_rn(-0.9375f);
    const half2 u_mul  = __float2half2_rn(0.125f * sc_f);
    const half2 u_bias = __float2half2_rn(-0.9375f * sc_f);
    auto dec4 = [&](uint32_t bv) -> half2 {
      uint32_t u = 0x64006400u | (bv & 0x0Fu) | ((bv & 0xF0u) << 12);
      half2 q2 = __hsub2(*reinterpret_cast<const half2*>(&u), c1024);
      if constexpr (UNIFORM) {
        return __hfma2(q2, u_mul, u_bias);
      } else {
        half2 t = __hfma2(q2, cstep, cbias);
        return __hmul2(t, __hfma2(__hmul2(t, t), coma_s, ca_s));
      }
    };
    uint32_t ws[4] = {r.d.x, r.d.y, r.d.z, r.d.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint32_t w = ws[i];
      out_h[i * 4 + 0] = dec4(w & 0xffu);
      out_h[i * 4 + 1] = dec4((w >> 8) & 0xffu);
      out_h[i * 4 + 2] = dec4((w >> 16) & 0xffu);
      out_h[i * 4 + 3] = dec4(w >> 24);
    }
  } else if constexpr (BITS == 3) {
    const half2 cstep  = __float2half2_rn(0.25f);
    const half2 cbias  = __float2half2_rn(-0.875f);
    const half2 u_mul  = __float2half2_rn(0.25f * sc_f);
    const half2 u_bias = __float2half2_rn(-0.875f * sc_f);
    auto dec3 = [&](uint32_t p6) -> half2 {
      uint32_t u = 0x64006400u | (p6 & 7u) | ((p6 & 0x38u) << 13);
      half2 q2 = __hsub2(*reinterpret_cast<const half2*>(&u), c1024);
      if constexpr (UNIFORM) {
        return __hfma2(q2, u_mul, u_bias);
      } else {
        half2 t = __hfma2(q2, cstep, cbias);
        return __hmul2(t, __hfma2(__hmul2(t, t), coma_s, ca_s));
      }
    };
    uint32_t w0 = r.w0, w1 = r.w1, w2 = r.w2;
    out_h[ 0] = dec3((w0      ) & 63u);
    out_h[ 1] = dec3((w0 >>  6) & 63u);
    out_h[ 2] = dec3((w0 >> 12) & 63u);
    out_h[ 3] = dec3((w0 >> 18) & 63u);
    out_h[ 4] = dec3((w0 >> 24) & 63u);
    out_h[ 5] = dec3(((w0 >> 30) | ((w1 & 15u) << 2)) & 63u);
    out_h[ 6] = dec3((w1 >>  4) & 63u);
    out_h[ 7] = dec3((w1 >> 10) & 63u);
    out_h[ 8] = dec3((w1 >> 16) & 63u);
    out_h[ 9] = dec3((w1 >> 22) & 63u);
    out_h[10] = dec3(((w1 >> 28) | ((w2 &  3u) << 4)) & 63u);
    out_h[11] = dec3((w2 >>  2) & 63u);
    out_h[12] = dec3((w2 >>  8) & 63u);
    out_h[13] = dec3((w2 >> 14) & 63u);
    out_h[14] = dec3((w2 >> 20) & 63u);
    out_h[15] = dec3((w2 >> 26) & 63u);
  } else if constexpr (BITS == 2) {
    const half2 cstep  = __float2half2_rn(0.5f);
    const half2 cbias  = __float2half2_rn(-0.75f);
    const half2 u_mul  = __float2half2_rn(0.5f * sc_f);
    const half2 u_bias = __float2half2_rn(-0.75f * sc_f);
    auto dec2 = [&](uint32_t n4) -> half2 {
      uint32_t u = 0x64006400u | (n4 & 3u) | ((n4 & 0xCu) << 14);
      half2 q2 = __hsub2(*reinterpret_cast<const half2*>(&u), c1024);
      if constexpr (UNIFORM) {
        return __hfma2(q2, u_mul, u_bias);
      } else {
        half2 t = __hfma2(q2, cstep, cbias);
        return __hmul2(t, __hfma2(__hmul2(t, t), coma_s, ca_s));
      }
    };
    uint32_t ws[2] = {r.d.x, r.d.y};
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      uint32_t w = ws[i];
      #pragma unroll
      for (int j = 0; j < 8; ++j) out_h[i * 8 + j] = dec2((w >> (j * 4)) & 0xfu);
    }
  }
}

__device__ __forceinline__ void store_regs_to_sh_k(const half2 (&h)[16], half* __restrict__ dst_row) {
  uint4* d4 = reinterpret_cast<uint4*>(dst_row);
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint4 out4;
    out4.x = *reinterpret_cast<const uint32_t*>(&h[i * 4 + 0]);
    out4.y = *reinterpret_cast<const uint32_t*>(&h[i * 4 + 1]);
    out4.z = *reinterpret_cast<const uint32_t*>(&h[i * 4 + 2]);
    out4.w = *reinterpret_cast<const uint32_t*>(&h[i * 4 + 3]);
    d4[i] = out4;
  }
}

// Warp-shuffle paired-V store into sh_vp[16][132] (uint32_t = half2(V[2p][c], V[2p+1][c]))!
// Thread tid owns (my_slot = tid>>2, my_sg = tid&3). Peer tid^4 is ALWAYS in the same warp and holds (my_slot^1, my_sg)!
// Enables 1x bank-conflict-free LDS.U32 in do_pv_mma (ZERO LDS.U16, ZERO PRMT)!
__device__ __forceinline__ void store_regs_to_sh_vp(
    const half2 (&h)[16], uint32_t (*sh_vp)[132], int my_slot, int my_sg)
{
  const int pair_row = my_slot >> 1;
  const int odd = my_slot & 1;
  const int col0 = my_sg * 32;
  uint32_t* dst = sh_vp[pair_row] + col0;
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    uint32_t u_me = *reinterpret_cast<const uint32_t*>(&h[i]);
    uint32_t u_peer = __shfl_xor_sync(0xffffffffu, u_me, 4);
    uint32_t packed = odd ? __byte_perm(u_peer, u_me, 0x7632) : __byte_perm(u_me, u_peer, 0x5410);
    dst[i * 2 + odd] = packed;
  }
}

// ============================================================================
// 1. WAVE 1.5 ULTRA-FAST ZERO-STACK ZERO-LUT 128-THREAD M<=5 (15-ROW SINGLE-MMA)
//    262K PAGED H32 GLOBAL ATTENTION FOR INKLING-2-MINI (GQA=3)!
//    - 16 parallel quarter-warps softmax (8 thr/row, float4 LDS.128, 3 shuffles, STS.64 -> 1 pass!)
//    - Paired-V sh_vp[16][132] via tid^4 warp shuffle -> 1x LDS.U32 per MMA (ZERO LDS.U16, ZERO PRMT!)
//    - Single unified page loop (warp-uniform fast_pg branch -> cuts regs ~35%, higher occupancy!)
//    - UNIFORM=true (2 FP16x2 ops/pair!) & UNIFORM=false (folded LMCubic!) instantiations!
//    Grid: (NKV=8, num_splits, ceil(M_total / 5)), Block: (128, 1, 1)
// ============================================================================
template <int K_BITS, int V_BITS, bool UNIFORM>
__global__ __launch_bounds__(128, 5)
void inkling2_paged_attn_fast_m5_ind(
    const half*    __restrict__ q_in,
    const uint8_t* __restrict__ k_pages,
    const uint8_t* __restrict__ v_pages,
    const half*    __restrict__ k_sink,
    const half*    __restrict__ v_sink,
    const half*    __restrict__ k_recent,
    const half*    __restrict__ v_recent,
    const half*    __restrict__ rel_table,   // [M_total, 24, rel_extent] or nullptr
    float*         __restrict__ part_o,      // [M_total, 24, num_splits, 128]
    float*         __restrict__ part_ml,     // [M_total, 24, num_splits, 2]
    const int32_t* __restrict__ d_state,     // [pos0, total_seqlen, ov_full, ...]
    int M_total, int num_q_heads, int num_kv_heads, int rel_extent,
    int n_sinks, int recent_ring, int recent_win, int num_splits, float sm_scale, float compand_a)
{
  const int kvh = blockIdx.x, split = blockIdx.y, m_blk = blockIdx.z;
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int gid = lane >> 2, t4 = lane & 3;
  const int m0 = m_blk * 5;
  const int n_m = min(5, M_total - m0);
  if (n_m <= 0) return;
  const int n_rows = n_m * 3; // 3..15 <= 16!

  const int pos0 = d_state[0];
  const int total_seqlen = d_state[1];
  const bool ov_full = (d_state[2] > 0);
  const int min_cur_pos = ov_full ? (total_seqlen - 1) : pos0 + m0;
  const int max_cur_pos = ov_full ? (total_seqlen - 1) : (pos0 + m0 + n_m - 1);
  const int max_eff_len = min(total_seqlen, max_cur_pos + 1);
  const int num_pages = (max_eff_len + 31) >> 5;

  const int p_chunk = (num_pages + num_splits - 1) / num_splits;
  const int pg0 = split * p_chunk;
  const int pg1 = min(num_pages, pg0 + p_chunk);
  if (pg0 >= pg1) {
    if (tid < n_rows) {
      int tm = tid / 3, r = tid - tm * 3;
      int qh = kvh * 3 + r;
      size_t ml_idx = (((size_t)(m0 + tm) * num_q_heads + qh) * num_splits + split) * 2;
      part_ml[ml_idx] = -1e30f; part_ml[ml_idx + 1] = 0.0f;
    }
    return;
  }

  union SharedKV {
    half     k[32][136];   // 8,704 B
    uint32_t vp[16][132];  // 8,448 B (paired V slots!)
  };
  __shared__ SharedKV sh_kv;
  __shared__ float    sh_s[16][36];  // 2,304 B (144 B/row -> 16B aligned for float4!)
  __shared__ half     sh_p[16][36];  // 1,152 B (72 B/row -> 8B aligned for uint2!)
  __shared__ float    sh_m[16], sh_l[16], sh_alpha[16];

  constexpr float LOG2E = 1.4426950408889634f;
  const float qs = sm_scale * LOG2E;

  // Stage & H32-rotate Q for n_rows <= 15 into sh_kv.k[0..15]
  for (int row = wid; row < 16; row += 4) {
    if (row < n_rows) {
      int tm = row / 3, r = row - tm * 3;
      int qh = kvh * 3 + r;
      const half2* qp = reinterpret_cast<const half2*>(q_in + ((size_t)(m0 + tm) * num_q_heads + qh) * 128);
      half2 qx01 = __ldg(&qp[lane * 2]), qx23 = __ldg(&qp[lane * 2 + 1]);
      float q0 = __half2float(__low2half(qx01)), q1 = __half2float(__high2half(qx01));
      float q2 = __half2float(__low2half(qx23)), q3 = __half2float(__high2half(qx23));
      had32_128(q0, q1, q2, q3, lane);
      reinterpret_cast<half2*>(sh_kv.k[row])[lane * 2 + 0] = __floats2half2_rn(q0 * qs, q1 * qs);
      reinterpret_cast<half2*>(sh_kv.k[row])[lane * 2 + 1] = __floats2half2_rn(q2 * qs, q3 * qs);
    } else {
      reinterpret_cast<half2*>(sh_kv.k[row])[lane * 2 + 0] = __floats2half2_rn(0.0f, 0.0f);
      reinterpret_cast<half2*>(sh_kv.k[row])[lane * 2 + 1] = __floats2half2_rn(0.0f, 0.0f);
    }
  }
  if (tid < 16) { sh_m[tid] = -1e30f; sh_l[tid] = 0.0f; sh_alpha[tid] = 1.0f; }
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

  float o_frag[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
  const int my_slot = tid >> 2, my_sg = tid & 3, k_row = wid * 8 + gid;
  const int t_lo = t4 * 2, sc0 = wid * 8 + t4 * 2;
  const int qrow = tid >> 3, qlane = tid & 7;
  const int q_tm = qrow / 3, q_r = qrow - q_tm * 3;
  const int q_m = m0 + q_tm;
  const int q_qh = kvh * 3 + q_r;
  const int q_cur_pos = ov_full ? (total_seqlen - 1) : (pos0 + q_m);
  const bool q_valid = (qrow < n_rows);

  // Exact fast-path page interval [fast_pg0 .. fast_pg1) where NO sinks, NO recent, NO rel_bias, NO causal edge!
  const int sink_end_pg = (n_sinks > 0 && k_sink != nullptr) ? ((n_sinks + 31) >> 5) : 0;
  const int eff_recent_start = (recent_win > 0 && k_recent != nullptr) ? max(n_sinks, total_seqlen - recent_win) : (max_eff_len + 64);
  const int rel_start_pos = (rel_table != nullptr) ? max(0, min_cur_pos - rel_extent + 1) : (max_eff_len + 64);
  const int special_tail_pos = min(eff_recent_start, min(rel_start_pos, min_cur_pos));
  const int fast_pg0 = max(pg0, sink_end_pg);
  const int fast_pg1 = min(pg1, max(fast_pg0, special_tail_pos >> 5));

  // Prefetch first K page!
  RawSub<K_BITS> k_reg = load_sub_reg<K_BITS>(k_pages + ((size_t)pg0 * num_kv_heads + kvh) * page_bytes<K_BITS>(), tid);

  // SINGLE UNIFIED PAGE LOOP (warp-uniform fast-path branch -> 35% fewer regs, 5-6 blocks/SM!)
  for (int pg = pg0; pg < pg1; ++pg) {
    const bool is_fast = (pg >= fast_pg0 && pg < fast_pg1);
    const int base = pg << 5;
    const size_t pg_idx = (size_t)pg * num_kv_heads + kvh;
    RawSub<V_BITS> v_reg = load_sub_reg<V_BITS>(v_pages + pg_idx * page_bytes<V_BITS>(), tid);

    // 1. Decode K -> sh_kv.k
    if (__builtin_expect(is_fast, 1)) {
      half2 kh[16];
      decode_sub_to_regs<K_BITS, UNIFORM>(k_reg, kh, compand_a);
      store_regs_to_sh_k(kh, sh_kv.k[my_slot] + my_sg * 32);
    } else {
      const int pg_lim = min(32, max_eff_len - base);
      if (my_slot < pg_lim) {
        int p = base + my_slot;
        const half* src_k = nullptr;
        if (p < n_sinks && k_sink != nullptr) src_k = k_sink + ((size_t)p * num_kv_heads + kvh) * 128 + my_sg * 32;
        else if (p >= eff_recent_start && k_recent != nullptr) src_k = k_recent + ((size_t)(p % recent_ring) * num_kv_heads + kvh) * 128 + my_sg * 32;
        if (src_k) {
          const uint4* s4 = reinterpret_cast<const uint4*>(src_k);
          uint4* d4 = reinterpret_cast<uint4*>(sh_kv.k[my_slot] + my_sg * 32);
          d4[0] = __ldg(&s4[0]); d4[1] = __ldg(&s4[1]); d4[2] = __ldg(&s4[2]); d4[3] = __ldg(&s4[3]);
        } else {
          half2 kh[16];
          decode_sub_to_regs<K_BITS, UNIFORM>(k_reg, kh, compand_a);
          store_regs_to_sh_k(kh, sh_kv.k[my_slot] + my_sg * 32);
        }
      } else {
        uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        uint4* d4 = reinterpret_cast<uint4*>(sh_kv.k[my_slot] + my_sg * 32);
        d4[0] = z4; d4[1] = z4; d4[2] = z4; d4[3] = z4;
      }
    }
    __syncthreads();

    // Prefetch next K page while computing QK^T MMA!
    RawSub<K_BITS> k_next;
    if (pg + 1 < pg1) k_next = load_sub_reg<K_BITS>(k_pages + ((size_t)(pg + 1) * num_kv_heads + kvh) * page_bytes<K_BITS>(), tid);

    // 2. QK^T MMA (16x32 in 1 pass!)
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      int c0 = ks * 16 + t4 * 2;
      uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_kv.k[k_row][c0]);
      uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_kv.k[k_row][c0 + 8]);
      mma_m16n8k16_f32_f16(s0, s1, s2, s3, q_frag[ks][0], q_frag[ks][1], q_frag[ks][2], q_frag[ks][3], b0, b1);
    }
    sh_s[gid    ][sc0] = s0; sh_s[gid    ][sc0 + 1] = s1;
    sh_s[gid + 8][sc0] = s2; sh_s[gid + 8][sc0 + 1] = s3;
    __syncthreads();

    // 3. 16-WAY PARALLEL QUARTER-WARP SOFTMAX (8 thr/row, 1 pass for ALL 15 rows, 100% warp-convergent!)
    float4 sv = reinterpret_cast<const float4*>(sh_s[qrow])[qlane];
    float v0 = sv.x, v1 = sv.y, v2 = sv.z, v3 = sv.w;
    int lim_r = 32;
    if (!__builtin_expect(is_fast, 1)) {
      lim_r = q_valid ? max(0, min(32, q_cur_pos + 1 - base)) : 0;
      const int s_base = qlane * 4;
      const bool has_rel = q_valid && (rel_table != nullptr) && (q_cur_pos - base >= 0) && (q_cur_pos - (base + 31) < rel_extent);
      auto adj = [&](float val, int s_off) -> float {
        if (s_off >= lim_r) return -1e30f;
        if (has_rel) {
          int dist = q_cur_pos - (base + s_off);
          if (dist >= 0 && dist < rel_extent)
            val += __half2float(__ldg(&rel_table[((size_t)q_m * num_q_heads + q_qh) * rel_extent + dist])) * LOG2E;
        }
        return val;
      };
      v0 = adj(v0, s_base + 0); v1 = adj(v1, s_base + 1);
      v2 = adj(v2, s_base + 2); v3 = adj(v3, s_base + 3);
    }
    float tmax = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
    tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 4));
    tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
    tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
    float m_old = sh_m[qrow];
    bool has_tok = q_valid && (lim_r > 0);
    float m_new = has_tok ? fmaxf(m_old, tmax) : m_old;
    float p0 = (has_tok && (qlane * 4 + 0 < lim_r)) ? exp2f(v0 - m_new) : 0.0f;
    float p1 = (has_tok && (qlane * 4 + 1 < lim_r)) ? exp2f(v1 - m_new) : 0.0f;
    float p2 = (has_tok && (qlane * 4 + 2 < lim_r)) ? exp2f(v2 - m_new) : 0.0f;
    float p3 = (has_tok && (qlane * 4 + 3 < lim_r)) ? exp2f(v3 - m_new) : 0.0f;
    float tsum = (p0 + p1) + (p2 + p3);
    tsum += __shfl_xor_sync(0xffffffffu, tsum, 4);
    tsum += __shfl_xor_sync(0xffffffffu, tsum, 2);
    tsum += __shfl_xor_sync(0xffffffffu, tsum, 1);
    half2 h01 = __floats2half2_rn(p0, p1), h23 = __floats2half2_rn(p2, p3);
    reinterpret_cast<uint2*>(sh_p[qrow])[qlane] = make_uint2(
        *reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
    if (qlane == 0) {
      float alpha = has_tok ? exp2f(m_old - m_new) : 1.0f;
      sh_m[qrow] = m_new;
      sh_l[qrow] = fmaf(sh_l[qrow], alpha, tsum);
      sh_alpha[qrow] = alpha;
    }

    // 4. Decode V + tid^4 paired-V store into sh_kv.vp[16][132] (ZERO bank conflicts!)
    {
      half2 vh[16];
      if (__builtin_expect(is_fast, 1)) {
        decode_sub_to_regs<V_BITS, UNIFORM>(v_reg, vh, compand_a);
      } else {
        const int pg_lim = min(32, max_eff_len - base);
        if (my_slot < pg_lim) {
          int p = base + my_slot;
          const half* src_v = nullptr;
          if (p < n_sinks && v_sink != nullptr) src_v = v_sink + ((size_t)p * num_kv_heads + kvh) * 128 + my_sg * 32;
          else if (p >= eff_recent_start && v_recent != nullptr) src_v = v_recent + ((size_t)(p % recent_ring) * num_kv_heads + kvh) * 128 + my_sg * 32;
          if (src_v) {
            const uint4* s4 = reinterpret_cast<const uint4*>(src_v);
            uint4 u0 = __ldg(&s4[0]), u1 = __ldg(&s4[1]), u2 = __ldg(&s4[2]), u3 = __ldg(&s4[3]);
            uint4 us[4] = {u0, u1, u2, u3};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
              vh[i * 4 + 0] = *reinterpret_cast<const half2*>(&us[i].x);
              vh[i * 4 + 1] = *reinterpret_cast<const half2*>(&us[i].y);
              vh[i * 4 + 2] = *reinterpret_cast<const half2*>(&us[i].z);
              vh[i * 4 + 3] = *reinterpret_cast<const half2*>(&us[i].w);
            }
          } else {
            decode_sub_to_regs<V_BITS, UNIFORM>(v_reg, vh, compand_a);
          }
        } else {
          half2 z2 = __floats2half2_rn(0.0f, 0.0f);
          #pragma unroll
          for (int i = 0; i < 16; ++i) vh[i] = z2;
        }
      }
      store_regs_to_sh_vp(vh, sh_kv.vp, my_slot, my_sg);
    }
    __syncthreads();

    // 5. PV MMA directly from paired sh_kv.vp (1x LDS.U32, ZERO PRMT!)
    float a_lo = sh_alpha[gid], a_hi = sh_alpha[gid + 8];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      o_frag[nt][0] *= a_lo; o_frag[nt][1] *= a_lo;
      o_frag[nt][2] *= a_hi; o_frag[nt][3] *= a_hi;
    }
    #pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      int kb = kt * 16;
      uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&sh_p[gid    ][kb + t_lo]);
      uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&sh_p[gid + 8][kb + t_lo]);
      uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&sh_p[gid    ][kb + 8 + t_lo]);
      uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&sh_p[gid + 8][kb + 8 + t_lo]);
      int vp_r0 = (kb >> 1) + t4;
      int vp_r1 = vp_r0 + 4;
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        int col = wid * 32 + nt * 8 + gid;
        uint32_t b0 = sh_kv.vp[vp_r0][col];
        uint32_t b1 = sh_kv.vp[vp_r1][col];
        mma_m16n8k16_f32_f16(o_frag[nt][0], o_frag[nt][1], o_frag[nt][2], o_frag[nt][3], pa0, pa1, pa2, pa3, b0, b1);
      }
    }
    __syncthreads();
    k_reg = k_next;
  }

  // Write partial outputs
  constexpr float LN2 = 0.6931471805599453f;
  if (gid < n_rows) {
    int tm = gid / 3, r = gid - tm * 3;
    size_t base_r0 = (((size_t)(m0 + tm) * num_q_heads + (kvh * 3 + r)) * num_splits + split) * 128;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      int c = wid * 32 + nt * 8 + t4 * 2;
      part_o[base_r0 + c] = o_frag[nt][0]; part_o[base_r0 + c + 1] = o_frag[nt][1];
    }
  }
  if (gid + 8 < n_rows) {
    int row = gid + 8;
    int tm = row / 3, r = row - tm * 3;
    size_t base_r1 = (((size_t)(m0 + tm) * num_q_heads + (kvh * 3 + r)) * num_splits + split) * 128;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      int c = wid * 32 + nt * 8 + t4 * 2;
      part_o[base_r1 + c] = o_frag[nt][2]; part_o[base_r1 + c + 1] = o_frag[nt][3];
    }
  }
  if (tid < n_rows) {
    int tm = tid / 3, r = tid - tm * 3;
    size_t ml_idx = (((size_t)(m0 + tm) * num_q_heads + (kvh * 3 + r)) * num_splits + split) * 2;
    part_ml[ml_idx + 0] = sh_m[tid] * LN2; part_ml[ml_idx + 1] = sh_l[tid];
  }
}

#define INST_FAST_M5(KB, VB) \
  template __global__ void inkling2_paged_attn_fast_m5_ind<KB, VB, false>( \
    const half*, const uint8_t*, const uint8_t*, const half*, const half*, const half*, const half*, const half*, \
    float*, float*, const int32_t*, int, int, int, int, int, int, int, int, float, float); \
  template __global__ void inkling2_paged_attn_fast_m5_ind<KB, VB, true>( \
    const half*, const uint8_t*, const uint8_t*, const half*, const half*, const half*, const half*, const half*, \
    float*, float*, const int32_t*, int, int, int, int, int, int, int, int, float, float);

INST_FAST_M5(4, 4)
INST_FAST_M5(4, 3)
INST_FAST_M5(3, 2)
INST_FAST_M5(2, 2)

// ============================================================================
// 1b. WAVE 1.5 HIGH-THROUGHPUT M<=21 (63-ROW, 2-WARPGROUP, 256-THREAD)
//     262K PAGED H32 PREFILL ATTENTION — 4.33x LESS KV BANDWIDTH AT M=128!
//     - 7 blocks/head instead of 26 blocks/head -> cuts 210K-262K prefill KV time by 4x!
//     - Zero q_frag regs (sh_q[64][136]), 2x K & V SMEM reuse across dual 16-row tiles!
//     - 32-way parallel quarter-warp softmax (2 passes for 64 rows), 0 stack, 0 spill!
//     Grid: (NKV=8, num_splits, ceil(M_total / 21)), Block: (256, 1, 1)
// ============================================================================
template <int K_BITS, int V_BITS, bool UNIFORM>
__global__ __launch_bounds__(256, 2)
void inkling2_paged_attn_prefill_m21_ind(
    const half*    __restrict__ q_in,
    const uint8_t* __restrict__ k_pages,
    const uint8_t* __restrict__ v_pages,
    const half*    __restrict__ k_sink,
    const half*    __restrict__ v_sink,
    const half*    __restrict__ k_recent,
    const half*    __restrict__ v_recent,
    const half*    __restrict__ rel_table,
    float*         __restrict__ part_o,
    float*         __restrict__ part_ml,
    const int32_t* __restrict__ d_state,
    int M_total, int num_q_heads, int num_kv_heads, int rel_extent,
    int n_sinks, int recent_ring, int recent_win, int num_splits, float sm_scale, float compand_a)
{
  const int kvh = blockIdx.x, split = blockIdx.y, m_blk = blockIdx.z;
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int wg = wid >> 2, lwid = wid & 3;
  const int gid = lane >> 2, t4 = lane & 3;
  const int m0 = m_blk * 21;
  const int n_m = min(21, M_total - m0);
  if (n_m <= 0) return;
  const int n_rows = n_m * 3; // 3..63 <= 64!

  const int pos0 = d_state[0];
  const int total_seqlen = d_state[1];
  const bool ov_full = (d_state[2] > 0);
  const int min_cur_pos = ov_full ? (total_seqlen - 1) : pos0 + m0;
  const int max_cur_pos = ov_full ? (total_seqlen - 1) : (pos0 + m0 + n_m - 1);
  const int max_eff_len = min(total_seqlen, max_cur_pos + 1);
  const int num_pages = (max_eff_len + 31) >> 5;

  const int p_chunk = (num_pages + num_splits - 1) / num_splits;
  const int pg0 = split * p_chunk;
  const int pg1 = min(num_pages, pg0 + p_chunk);
  if (pg0 >= pg1) {
    if (tid < n_rows) {
      int tm = tid / 3, r = tid - tm * 3;
      size_t ml_idx = (((size_t)(m0 + tm) * num_q_heads + (kvh * 3 + r)) * num_splits + split) * 2;
      part_ml[ml_idx] = -1e30f; part_ml[ml_idx + 1] = 0.0f;
    }
    return;
  }

  union SharedKV {
    half     k[32][136];   // 8,704 B
    uint32_t vp[16][132];  // 8,448 B
  };
  __shared__ half     sh_q[64][136]; // 17,408 B
  __shared__ SharedKV sh_kv;         //  8,704 B
  __shared__ float    sh_s[64][36];  //  9,216 B
  __shared__ half     sh_p[64][36];  //  4,608 B
  __shared__ float    sh_m[64], sh_l[64], sh_alpha[64]; // 768 B -> Total = 40,704 B (2 blks/SM!)

  constexpr float LOG2E = 1.4426950408889634f;
  const float qs = sm_scale * LOG2E;

  for (int row = wid; row < 64; row += 8) {
    if (row < n_rows) {
      int tm = row / 3, r = row - tm * 3;
      const half2* qp = reinterpret_cast<const half2*>(q_in + ((size_t)(m0 + tm) * num_q_heads + (kvh * 3 + r)) * 128);
      half2 qx01 = __ldg(&qp[lane * 2]), qx23 = __ldg(&qp[lane * 2 + 1]);
      float q0 = __half2float(__low2half(qx01)), q1 = __half2float(__high2half(qx01));
      float q2 = __half2float(__low2half(qx23)), q3 = __half2float(__high2half(qx23));
      had32_128(q0, q1, q2, q3, lane);
      reinterpret_cast<half2*>(sh_q[row])[lane * 2 + 0] = __floats2half2_rn(q0 * qs, q1 * qs);
      reinterpret_cast<half2*>(sh_q[row])[lane * 2 + 1] = __floats2half2_rn(q2 * qs, q3 * qs);
    } else {
      reinterpret_cast<half2*>(sh_q[row])[lane * 2 + 0] = __floats2half2_rn(0.0f, 0.0f);
      reinterpret_cast<half2*>(sh_q[row])[lane * 2 + 1] = __floats2half2_rn(0.0f, 0.0f);
    }
  }
  if (tid < 64) { sh_m[tid] = -1e30f; sh_l[tid] = 0.0f; sh_alpha[tid] = 1.0f; }
  __syncthreads();

  float o0[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}}; // rows row_base + 0..15
  float o1[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}}; // rows row_base + 16..31
  const int row_base = wg * 32;
  const int my_slot = tid >> 2, my_sg = tid & 3;
  const int k_row = lwid * 8 + gid, t_lo = t4 * 2, sc0 = lwid * 8 + t4 * 2;
  const int qrow0 = tid >> 3, qlane = tid & 7; // 32 quarter-warps (0..31)

  const int sink_end_pg = (n_sinks > 0 && k_sink != nullptr) ? ((n_sinks + 31) >> 5) : 0;
  const int eff_recent_start = (recent_win > 0 && k_recent != nullptr) ? max(n_sinks, total_seqlen - recent_win) : (max_eff_len + 64);
  const int rel_start_pos = (rel_table != nullptr) ? max(0, min_cur_pos - rel_extent + 1) : (max_eff_len + 64);
  const int special_tail_pos = min(eff_recent_start, min(rel_start_pos, min_cur_pos));
  const int fast_pg0 = max(pg0, sink_end_pg);
  const int fast_pg1 = min(pg1, max(fast_pg0, special_tail_pos >> 5));

  RawSub<K_BITS> k_reg;
  if (tid < 128) k_reg = load_sub_reg<K_BITS>(k_pages + ((size_t)pg0 * num_kv_heads + kvh) * page_bytes<K_BITS>(), tid);

  for (int pg = pg0; pg < pg1; ++pg) {
    const bool is_fast = (pg >= fast_pg0 && pg < fast_pg1);
    const int base = pg << 5;
    const size_t pg_idx = (size_t)pg * num_kv_heads + kvh;
    RawSub<V_BITS> v_reg;
    if (tid < 128) {
      v_reg = load_sub_reg<V_BITS>(v_pages + pg_idx * page_bytes<V_BITS>(), tid);
      if (__builtin_expect(is_fast, 1)) {
        half2 kh[16];
        decode_sub_to_regs<K_BITS, UNIFORM>(k_reg, kh, compand_a);
        store_regs_to_sh_k(kh, sh_kv.k[my_slot] + my_sg * 32);
      } else {
        const int pg_lim = min(32, max_eff_len - base);
        if (my_slot < pg_lim) {
          int p = base + my_slot;
          const half* src_k = nullptr;
          if (p < n_sinks && k_sink != nullptr) src_k = k_sink + ((size_t)p * num_kv_heads + kvh) * 128 + my_sg * 32;
          else if (p >= eff_recent_start && k_recent != nullptr) src_k = k_recent + ((size_t)(p % recent_ring) * num_kv_heads + kvh) * 128 + my_sg * 32;
          if (src_k) {
            const uint4* s4 = reinterpret_cast<const uint4*>(src_k);
            uint4* d4 = reinterpret_cast<uint4*>(sh_kv.k[my_slot] + my_sg * 32);
            d4[0] = __ldg(&s4[0]); d4[1] = __ldg(&s4[1]); d4[2] = __ldg(&s4[2]); d4[3] = __ldg(&s4[3]);
          } else {
            half2 kh[16];
            decode_sub_to_regs<K_BITS, UNIFORM>(k_reg, kh, compand_a);
            store_regs_to_sh_k(kh, sh_kv.k[my_slot] + my_sg * 32);
          }
        } else {
          uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
          uint4* d4 = reinterpret_cast<uint4*>(sh_kv.k[my_slot] + my_sg * 32);
          d4[0] = z4; d4[1] = z4; d4[2] = z4; d4[3] = z4;
        }
      }
    }
    __syncthreads();

    RawSub<K_BITS> k_next;
    if (tid < 128 && pg + 1 < pg1)
      k_next = load_sub_reg<K_BITS>(k_pages + ((size_t)(pg + 1) * num_kv_heads + kvh) * page_bytes<K_BITS>(), tid);

    // Dual-tile QK^T MMA (wg=0: rows 0..31, wg=1: rows 32..63; K b0/b1 reused 2x!)
    float sA0 = 0.0f, sA1 = 0.0f, sA2 = 0.0f, sA3 = 0.0f;
    float sB0 = 0.0f, sB1 = 0.0f, sB2 = 0.0f, sB3 = 0.0f;
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      int c0 = ks * 16 + t4 * 2;
      uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_kv.k[k_row][c0]);
      uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_kv.k[k_row][c0 + 8]);
      uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_q[row_base + gid     ][c0]);
      uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_q[row_base + gid +  8][c0]);
      uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_q[row_base + gid     ][c0 + 8]);
      uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_q[row_base + gid +  8][c0 + 8]);
      mma_m16n8k16_f32_f16(sA0, sA1, sA2, sA3, a0, a1, a2, a3, b0, b1);
      uint32_t c0a = *reinterpret_cast<const uint32_t*>(&sh_q[row_base + gid + 16][c0]);
      uint32_t c1a = *reinterpret_cast<const uint32_t*>(&sh_q[row_base + gid + 24][c0]);
      uint32_t c2a = *reinterpret_cast<const uint32_t*>(&sh_q[row_base + gid + 16][c0 + 8]);
      uint32_t c3a = *reinterpret_cast<const uint32_t*>(&sh_q[row_base + gid + 24][c0 + 8]);
      mma_m16n8k16_f32_f16(sB0, sB1, sB2, sB3, c0a, c1a, c2a, c3a, b0, b1);
    }
    sh_s[row_base + gid     ][sc0] = sA0; sh_s[row_base + gid     ][sc0 + 1] = sA1;
    sh_s[row_base + gid +  8][sc0] = sA2; sh_s[row_base + gid +  8][sc0 + 1] = sA3;
    sh_s[row_base + gid + 16][sc0] = sB0; sh_s[row_base + gid + 16][sc0 + 1] = sB1;
    sh_s[row_base + gid + 24][sc0] = sB2; sh_s[row_base + gid + 24][sc0 + 1] = sB3;
    __syncthreads();

    // 32-way parallel quarter-warp softmax (2 passes: rows 0..31 and 32..63!)
    #pragma unroll
    for (int spass = 0; spass < 2; ++spass) {
      const int qr = spass * 32 + qrow0;
      const bool qv = (qr < n_rows);
      float4 sv = reinterpret_cast<const float4*>(sh_s[qr])[qlane];
      float v0 = sv.x, v1 = sv.y, v2 = sv.z, v3 = sv.w;
      int lim_r = 32;
      if (!__builtin_expect(is_fast, 1)) {
        int q_tm = qr / 3, q_r = qr - q_tm * 3;
        int q_m = m0 + q_tm, q_qh = kvh * 3 + q_r;
        int q_cp = ov_full ? (total_seqlen - 1) : (pos0 + q_m);
        lim_r = qv ? max(0, min(32, q_cp + 1 - base)) : 0;
        const bool has_rel = qv && (rel_table != nullptr) && (q_cp - base >= 0) && (q_cp - (base + 31) < rel_extent);
        auto adj = [&](float val, int s_off) -> float {
          if (s_off >= lim_r) return -1e30f;
          if (has_rel) {
            int dist = q_cp - (base + s_off);
            if (dist >= 0 && dist < rel_extent)
              val += __half2float(__ldg(&rel_table[((size_t)q_m * num_q_heads + q_qh) * rel_extent + dist])) * LOG2E;
          }
          return val;
        };
        v0 = adj(v0, qlane * 4 + 0); v1 = adj(v1, qlane * 4 + 1);
        v2 = adj(v2, qlane * 4 + 2); v3 = adj(v3, qlane * 4 + 3);
      }
      float tmax = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
      tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 4));
      tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
      tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
      float m_old = sh_m[qr];
      bool has_tok = qv && (lim_r > 0);
      float m_new = has_tok ? fmaxf(m_old, tmax) : m_old;
      float p0 = (has_tok && (qlane * 4 + 0 < lim_r)) ? exp2f(v0 - m_new) : 0.0f;
      float p1 = (has_tok && (qlane * 4 + 1 < lim_r)) ? exp2f(v1 - m_new) : 0.0f;
      float p2 = (has_tok && (qlane * 4 + 2 < lim_r)) ? exp2f(v2 - m_new) : 0.0f;
      float p3 = (has_tok && (qlane * 4 + 3 < lim_r)) ? exp2f(v3 - m_new) : 0.0f;
      float tsum = (p0 + p1) + (p2 + p3);
      tsum += __shfl_xor_sync(0xffffffffu, tsum, 4);
      tsum += __shfl_xor_sync(0xffffffffu, tsum, 2);
      tsum += __shfl_xor_sync(0xffffffffu, tsum, 1);
      half2 h01 = __floats2half2_rn(p0, p1), h23 = __floats2half2_rn(p2, p3);
      reinterpret_cast<uint2*>(sh_p[qr])[qlane] = make_uint2(
          *reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
      if (qlane == 0) {
        float alpha = has_tok ? exp2f(m_old - m_new) : 1.0f;
        sh_m[qr] = m_new; sh_l[qr] = fmaf(sh_l[qr], alpha, tsum); sh_alpha[qr] = alpha;
      }
    }

    // V decode + paired-V store (warps 0..3 only!)
    if (tid < 128) {
      half2 vh[16];
      if (__builtin_expect(is_fast, 1)) {
        decode_sub_to_regs<V_BITS, UNIFORM>(v_reg, vh, compand_a);
      } else {
        const int pg_lim = min(32, max_eff_len - base);
        if (my_slot < pg_lim) {
          int p = base + my_slot;
          const half* src_v = nullptr;
          if (p < n_sinks && v_sink != nullptr) src_v = v_sink + ((size_t)p * num_kv_heads + kvh) * 128 + my_sg * 32;
          else if (p >= eff_recent_start && v_recent != nullptr) src_v = v_recent + ((size_t)(p % recent_ring) * num_kv_heads + kvh) * 128 + my_sg * 32;
          if (src_v) {
            const uint4* s4 = reinterpret_cast<const uint4*>(src_v);
            uint4 us[4] = {__ldg(&s4[0]), __ldg(&s4[1]), __ldg(&s4[2]), __ldg(&s4[3])};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
              vh[i * 4 + 0] = *reinterpret_cast<const half2*>(&us[i].x);
              vh[i * 4 + 1] = *reinterpret_cast<const half2*>(&us[i].y);
              vh[i * 4 + 2] = *reinterpret_cast<const half2*>(&us[i].z);
              vh[i * 4 + 3] = *reinterpret_cast<const half2*>(&us[i].w);
            }
          } else {
            decode_sub_to_regs<V_BITS, UNIFORM>(v_reg, vh, compand_a);
          }
        } else {
          half2 z2 = __floats2half2_rn(0.0f, 0.0f);
          #pragma unroll
          for (int i = 0; i < 16; ++i) vh[i] = z2;
        }
      }
      store_regs_to_sh_vp(vh, sh_kv.vp, my_slot, my_sg);
    }
    __syncthreads();

    // Dual-tile PV MMA (b0/b1 reused 2x per warp-group!)
    float a0 = sh_alpha[row_base + gid],      a1 = sh_alpha[row_base + gid +  8];
    float a2 = sh_alpha[row_base + gid + 16], a3 = sh_alpha[row_base + gid + 24];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      o0[nt][0] *= a0; o0[nt][1] *= a0; o0[nt][2] *= a1; o0[nt][3] *= a1;
      o1[nt][0] *= a2; o1[nt][1] *= a2; o1[nt][2] *= a3; o1[nt][3] *= a3;
    }
    #pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      int kb = kt * 16;
      uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&sh_p[row_base + gid     ][kb + t_lo]);
      uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&sh_p[row_base + gid +  8][kb + t_lo]);
      uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&sh_p[row_base + gid     ][kb + 8 + t_lo]);
      uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&sh_p[row_base + gid +  8][kb + 8 + t_lo]);
      uint32_t pb0 = *reinterpret_cast<const uint32_t*>(&sh_p[row_base + gid + 16][kb + t_lo]);
      uint32_t pb1 = *reinterpret_cast<const uint32_t*>(&sh_p[row_base + gid + 24][kb + t_lo]);
      uint32_t pb2 = *reinterpret_cast<const uint32_t*>(&sh_p[row_base + gid + 16][kb + 8 + t_lo]);
      uint32_t pb3 = *reinterpret_cast<const uint32_t*>(&sh_p[row_base + gid + 24][kb + 8 + t_lo]);
      int vp_r0 = (kb >> 1) + t4, vp_r1 = vp_r0 + 4;
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        int col = lwid * 32 + nt * 8 + gid;
        uint32_t b0 = sh_kv.vp[vp_r0][col];
        uint32_t b1 = sh_kv.vp[vp_r1][col];
        mma_m16n8k16_f32_f16(o0[nt][0], o0[nt][1], o0[nt][2], o0[nt][3], pa0, pa1, pa2, pa3, b0, b1);
        mma_m16n8k16_f32_f16(o1[nt][0], o1[nt][1], o1[nt][2], o1[nt][3], pb0, pb1, pb2, pb3, b0, b1);
      }
    }
    __syncthreads();
    if (tid < 128) k_reg = k_next;
  }

  constexpr float LN2 = 0.6931471805599453f;
  auto emit_row = [&](int row, float v0, float v1, int nt) {
    if (row >= n_rows) return;
    int tm = row / 3, r = row - tm * 3;
    int c = lwid * 32 + nt * 8 + t4 * 2;
    size_t base_r = (((size_t)(m0 + tm) * num_q_heads + (kvh * 3 + r)) * num_splits + split) * 128;
    part_o[base_r + c] = v0; part_o[base_r + c + 1] = v1;
  };
  #pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    emit_row(row_base + gid,      o0[nt][0], o0[nt][1], nt);
    emit_row(row_base + gid +  8, o0[nt][2], o0[nt][3], nt);
    emit_row(row_base + gid + 16, o1[nt][0], o1[nt][1], nt);
    emit_row(row_base + gid + 24, o1[nt][2], o1[nt][3], nt);
  }
  if (tid < n_rows) {
    int tm = tid / 3, r = tid - tm * 3;
    size_t ml_idx = (((size_t)(m0 + tm) * num_q_heads + (kvh * 3 + r)) * num_splits + split) * 2;
    part_ml[ml_idx + 0] = sh_m[tid] * LN2; part_ml[ml_idx + 1] = sh_l[tid];
  }
}

#define INST_PREFILL_M21(KB, VB) \
  template __global__ void inkling2_paged_attn_prefill_m21_ind<KB, VB, false>( \
    const half*, const uint8_t*, const uint8_t*, const half*, const half*, const half*, const half*, const half*, \
    float*, float*, const int32_t*, int, int, int, int, int, int, int, int, float, float); \
  template __global__ void inkling2_paged_attn_prefill_m21_ind<KB, VB, true>( \
    const half*, const uint8_t*, const uint8_t*, const half*, const half*, const half*, const half*, const half*, \
    float*, float*, const int32_t*, int, int, int, int, int, int, int, int, float, float);

INST_PREFILL_M21(4, 4)
INST_PREFILL_M21(4, 3)
INST_PREFILL_M21(3, 2)
INST_PREFILL_M21(2, 2)

// ============================================================================
// 1c. WAVE 1.5 COMPACT M<=10 (30-ROW, 128-THREAD, 23.9 KB SMEM -> 2 BLKS/SM!)
//     Fits 2 blocks/SM under default 48 KB SMEM carveout with 100% active threads!
//     Cuts M=128 KV page reads in HALF (13 blocks vs 26 blocks) -> ~1.7-2.0x faster 210K prefill!
//     Grid: (NKV=8, num_splits, ceil(M_total / 10)), Block: (128, 1, 1)
// ============================================================================
template <int K_BITS, int V_BITS, bool UNIFORM>
__global__ __launch_bounds__(128, 2)
void inkling2_paged_attn_prefill_m10_ind(
    const half*    __restrict__ q_in,
    const uint8_t* __restrict__ k_pages,
    const uint8_t* __restrict__ v_pages,
    const half*    __restrict__ k_sink,
    const half*    __restrict__ v_sink,
    const half*    __restrict__ k_recent,
    const half*    __restrict__ v_recent,
    const half*    __restrict__ rel_table,
    float*         __restrict__ part_o,
    float*         __restrict__ part_ml,
    const int32_t* __restrict__ d_state,
    int M_total, int num_q_heads, int num_kv_heads, int rel_extent,
    int n_sinks, int recent_ring, int recent_win, int num_splits, float sm_scale, float compand_a)
{
  const int kvh = blockIdx.x, split = blockIdx.y, m_blk = blockIdx.z;
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int gid = lane >> 2, t4 = lane & 3;
  const int m0 = m_blk * 10;
  const int n_m = min(10, M_total - m0);
  if (n_m <= 0) return;
  const int n_rows = n_m * 3; // 3..30 <= 32!

  const int pos0 = d_state[0];
  const int total_seqlen = d_state[1];
  const bool ov_full = (d_state[2] > 0);
  const int min_cur_pos = ov_full ? (total_seqlen - 1) : pos0 + m0;
  const int max_cur_pos = ov_full ? (total_seqlen - 1) : (pos0 + m0 + n_m - 1);
  const int max_eff_len = min(total_seqlen, max_cur_pos + 1);
  const int num_pages = (max_eff_len + 31) >> 5;

  const int p_chunk = (num_pages + num_splits - 1) / num_splits;
  const int pg0 = split * p_chunk;
  const int pg1 = min(num_pages, pg0 + p_chunk);
  if (pg0 >= pg1) {
    if (tid < n_rows) {
      int tm = tid / 3, r = tid - tm * 3;
      size_t ml_idx = (((size_t)(m0 + tm) * num_q_heads + (kvh * 3 + r)) * num_splits + split) * 2;
      part_ml[ml_idx] = -1e30f; part_ml[ml_idx + 1] = 0.0f;
    }
    return;
  }

  union SharedKV {
    half     k[32][136];   // 8,704 B
    uint32_t vp[16][132];  // 8,448 B
  };
  __shared__ half     sh_q[32][136]; // 8,704 B
  __shared__ SharedKV sh_kv;         // 8,704 B
  __shared__ float    sh_s[32][32];  // 4,096 B
  __shared__ half     sh_p[32][32];  // 2,048 B
  __shared__ float    sh_m[32], sh_l[32], sh_alpha[32]; // 384 B -> Total = 23,936 B (2 blks/SM under 48 KB!)

  constexpr float LOG2E = 1.4426950408889634f;
  const float qs = sm_scale * LOG2E;

  for (int row = wid; row < 32; row += 4) {
    if (row < n_rows) {
      int tm = row / 3, r = row - tm * 3;
      const half2* qp = reinterpret_cast<const half2*>(q_in + ((size_t)(m0 + tm) * num_q_heads + (kvh * 3 + r)) * 128);
      half2 qx01 = __ldg(&qp[lane * 2]), qx23 = __ldg(&qp[lane * 2 + 1]);
      float q0 = __half2float(__low2half(qx01)), q1 = __half2float(__high2half(qx01));
      float q2 = __half2float(__low2half(qx23)), q3 = __half2float(__high2half(qx23));
      had32_128(q0, q1, q2, q3, lane);
      reinterpret_cast<half2*>(sh_q[row])[lane * 2 + 0] = __floats2half2_rn(q0 * qs, q1 * qs);
      reinterpret_cast<half2*>(sh_q[row])[lane * 2 + 1] = __floats2half2_rn(q2 * qs, q3 * qs);
    } else {
      reinterpret_cast<half2*>(sh_q[row])[lane * 2 + 0] = __floats2half2_rn(0.0f, 0.0f);
      reinterpret_cast<half2*>(sh_q[row])[lane * 2 + 1] = __floats2half2_rn(0.0f, 0.0f);
    }
  }
  if (tid < 32) { sh_m[tid] = -1e30f; sh_l[tid] = 0.0f; sh_alpha[tid] = 1.0f; }
  __syncthreads();

  float o0[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
  float o1[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
  const int my_slot = tid >> 2, my_sg = tid & 3, k_row = wid * 8 + gid;
  const int t_lo = t4 * 2, sc0 = wid * 8 + t4 * 2;
  const int qrow0 = tid >> 3, qlane = tid & 7;

  const int sink_end_pg = (n_sinks > 0 && k_sink != nullptr) ? ((n_sinks + 31) >> 5) : 0;
  const int eff_recent_start = (recent_win > 0 && k_recent != nullptr) ? max(n_sinks, total_seqlen - recent_win) : (max_eff_len + 64);
  const int rel_start_pos = (rel_table != nullptr) ? max(0, min_cur_pos - rel_extent + 1) : (max_eff_len + 64);
  const int special_tail_pos = min(eff_recent_start, min(rel_start_pos, min_cur_pos));
  const int fast_pg0 = max(pg0, sink_end_pg);
  const int fast_pg1 = min(pg1, max(fast_pg0, special_tail_pos >> 5));

  RawSub<K_BITS> k_reg = load_sub_reg<K_BITS>(k_pages + ((size_t)pg0 * num_kv_heads + kvh) * page_bytes<K_BITS>(), tid);

  for (int pg = pg0; pg < pg1; ++pg) {
    const bool is_fast = (pg >= fast_pg0 && pg < fast_pg1);
    const int base = pg << 5;
    const size_t pg_idx = (size_t)pg * num_kv_heads + kvh;
    RawSub<V_BITS> v_reg = load_sub_reg<V_BITS>(v_pages + pg_idx * page_bytes<V_BITS>(), tid);

    if (__builtin_expect(is_fast, 1)) {
      half2 kh[16];
      decode_sub_to_regs<K_BITS, UNIFORM>(k_reg, kh, compand_a);
      store_regs_to_sh_k(kh, sh_kv.k[my_slot] + my_sg * 32);
    } else {
      const int pg_lim = min(32, max_eff_len - base);
      if (my_slot < pg_lim) {
        int p = base + my_slot;
        const half* src_k = nullptr;
        if (p < n_sinks && k_sink != nullptr) src_k = k_sink + ((size_t)p * num_kv_heads + kvh) * 128 + my_sg * 32;
        else if (p >= eff_recent_start && k_recent != nullptr) src_k = k_recent + ((size_t)(p % recent_ring) * num_kv_heads + kvh) * 128 + my_sg * 32;
        if (src_k) {
          const uint4* s4 = reinterpret_cast<const uint4*>(src_k);
          uint4* d4 = reinterpret_cast<uint4*>(sh_kv.k[my_slot] + my_sg * 32);
          d4[0] = __ldg(&s4[0]); d4[1] = __ldg(&s4[1]); d4[2] = __ldg(&s4[2]); d4[3] = __ldg(&s4[3]);
        } else {
          half2 kh[16];
          decode_sub_to_regs<K_BITS, UNIFORM>(k_reg, kh, compand_a);
          store_regs_to_sh_k(kh, sh_kv.k[my_slot] + my_sg * 32);
        }
      } else {
        uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        uint4* d4 = reinterpret_cast<uint4*>(sh_kv.k[my_slot] + my_sg * 32);
        d4[0] = z4; d4[1] = z4; d4[2] = z4; d4[3] = z4;
      }
    }
    __syncthreads();

    RawSub<K_BITS> k_next;
    if (pg + 1 < pg1) k_next = load_sub_reg<K_BITS>(k_pages + ((size_t)(pg + 1) * num_kv_heads + kvh) * page_bytes<K_BITS>(), tid);

    float sA0 = 0.0f, sA1 = 0.0f, sA2 = 0.0f, sA3 = 0.0f;
    float sB0 = 0.0f, sB1 = 0.0f, sB2 = 0.0f, sB3 = 0.0f;
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      int c0 = ks * 16 + t4 * 2;
      uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_kv.k[k_row][c0]);
      uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_kv.k[k_row][c0 + 8]);
      uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_q[gid     ][c0]);
      uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_q[gid +  8][c0]);
      uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_q[gid     ][c0 + 8]);
      uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_q[gid +  8][c0 + 8]);
      mma_m16n8k16_f32_f16(sA0, sA1, sA2, sA3, a0, a1, a2, a3, b0, b1);
      uint32_t c0a = *reinterpret_cast<const uint32_t*>(&sh_q[gid + 16][c0]);
      uint32_t c1a = *reinterpret_cast<const uint32_t*>(&sh_q[gid + 24][c0]);
      uint32_t c2a = *reinterpret_cast<const uint32_t*>(&sh_q[gid + 16][c0 + 8]);
      uint32_t c3a = *reinterpret_cast<const uint32_t*>(&sh_q[gid + 24][c0 + 8]);
      mma_m16n8k16_f32_f16(sB0, sB1, sB2, sB3, c0a, c1a, c2a, c3a, b0, b1);
    }
    sh_s[gid     ][sc0] = sA0; sh_s[gid     ][sc0 + 1] = sA1;
    sh_s[gid +  8][sc0] = sA2; sh_s[gid +  8][sc0 + 1] = sA3;
    sh_s[gid + 16][sc0] = sB0; sh_s[gid + 16][sc0 + 1] = sB1;
    sh_s[gid + 24][sc0] = sB2; sh_s[gid + 24][sc0 + 1] = sB3;
    __syncthreads();

    #pragma unroll
    for (int spass = 0; spass < 2; ++spass) {
      const int qr = spass * 16 + qrow0;
      const bool qv = (qr < n_rows);
      float4 sv = reinterpret_cast<const float4*>(sh_s[qr])[qlane];
      float v0 = sv.x, v1 = sv.y, v2 = sv.z, v3 = sv.w;
      int lim_r = 32;
      if (!__builtin_expect(is_fast, 1)) {
        int q_tm = qr / 3, q_r = qr - q_tm * 3;
        int q_m = m0 + q_tm, q_qh = kvh * 3 + q_r;
        int q_cp = ov_full ? (total_seqlen - 1) : (pos0 + q_m);
        lim_r = qv ? max(0, min(32, q_cp + 1 - base)) : 0;
        const bool has_rel = qv && (rel_table != nullptr) && (q_cp - base >= 0) && (q_cp - (base + 31) < rel_extent);
        auto adj = [&](float val, int s_off) -> float {
          if (s_off >= lim_r) return -1e30f;
          if (has_rel) {
            int dist = q_cp - (base + s_off);
            if (dist >= 0 && dist < rel_extent)
              val += __half2float(__ldg(&rel_table[((size_t)q_m * num_q_heads + q_qh) * rel_extent + dist])) * LOG2E;
          }
          return val;
        };
        v0 = adj(v0, qlane * 4 + 0); v1 = adj(v1, qlane * 4 + 1);
        v2 = adj(v2, qlane * 4 + 2); v3 = adj(v3, qlane * 4 + 3);
      }
      float tmax = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
      tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 4));
      tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
      tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
      float m_old = sh_m[qr];
      bool has_tok = qv && (lim_r > 0);
      float m_new = has_tok ? fmaxf(m_old, tmax) : m_old;
      float p0 = (has_tok && (qlane * 4 + 0 < lim_r)) ? exp2f(v0 - m_new) : 0.0f;
      float p1 = (has_tok && (qlane * 4 + 1 < lim_r)) ? exp2f(v1 - m_new) : 0.0f;
      float p2 = (has_tok && (qlane * 4 + 2 < lim_r)) ? exp2f(v2 - m_new) : 0.0f;
      float p3 = (has_tok && (qlane * 4 + 3 < lim_r)) ? exp2f(v3 - m_new) : 0.0f;
      float tsum = (p0 + p1) + (p2 + p3);
      tsum += __shfl_xor_sync(0xffffffffu, tsum, 4);
      tsum += __shfl_xor_sync(0xffffffffu, tsum, 2);
      tsum += __shfl_xor_sync(0xffffffffu, tsum, 1);
      half2 h01 = __floats2half2_rn(p0, p1), h23 = __floats2half2_rn(p2, p3);
      reinterpret_cast<uint2*>(sh_p[qr])[qlane] = make_uint2(
          *reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
      if (qlane == 0) {
        float alpha = has_tok ? exp2f(m_old - m_new) : 1.0f;
        sh_m[qr] = m_new; sh_l[qr] = fmaf(sh_l[qr], alpha, tsum); sh_alpha[qr] = alpha;
      }
    }

    {
      half2 vh[16];
      if (__builtin_expect(is_fast, 1)) {
        decode_sub_to_regs<V_BITS, UNIFORM>(v_reg, vh, compand_a);
      } else {
        const int pg_lim = min(32, max_eff_len - base);
        if (my_slot < pg_lim) {
          int p = base + my_slot;
          const half* src_v = nullptr;
          if (p < n_sinks && v_sink != nullptr) src_v = v_sink + ((size_t)p * num_kv_heads + kvh) * 128 + my_sg * 32;
          else if (p >= eff_recent_start && v_recent != nullptr) src_v = v_recent + ((size_t)(p % recent_ring) * num_kv_heads + kvh) * 128 + my_sg * 32;
          if (src_v) {
            const uint4* s4 = reinterpret_cast<const uint4*>(src_v);
            uint4 us[4] = {__ldg(&s4[0]), __ldg(&s4[1]), __ldg(&s4[2]), __ldg(&s4[3])};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
              vh[i * 4 + 0] = *reinterpret_cast<const half2*>(&us[i].x);
              vh[i * 4 + 1] = *reinterpret_cast<const half2*>(&us[i].y);
              vh[i * 4 + 2] = *reinterpret_cast<const half2*>(&us[i].z);
              vh[i * 4 + 3] = *reinterpret_cast<const half2*>(&us[i].w);
            }
          } else {
            decode_sub_to_regs<V_BITS, UNIFORM>(v_reg, vh, compand_a);
          }
        } else {
          half2 z2 = __floats2half2_rn(0.0f, 0.0f);
          #pragma unroll
          for (int i = 0; i < 16; ++i) vh[i] = z2;
        }
      }
      store_regs_to_sh_vp(vh, sh_kv.vp, my_slot, my_sg);
    }
    __syncthreads();

    float a0 = sh_alpha[gid], a1 = sh_alpha[gid + 8], a2 = sh_alpha[gid + 16], a3 = sh_alpha[gid + 24];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      o0[nt][0] *= a0; o0[nt][1] *= a0; o0[nt][2] *= a1; o0[nt][3] *= a1;
      o1[nt][0] *= a2; o1[nt][1] *= a2; o1[nt][2] *= a3; o1[nt][3] *= a3;
    }
    #pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      int kb = kt * 16;
      uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&sh_p[gid     ][kb + t_lo]);
      uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&sh_p[gid +  8][kb + t_lo]);
      uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&sh_p[gid     ][kb + 8 + t_lo]);
      uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&sh_p[gid +  8][kb + 8 + t_lo]);
      uint32_t pb0 = *reinterpret_cast<const uint32_t*>(&sh_p[gid + 16][kb + t_lo]);
      uint32_t pb1 = *reinterpret_cast<const uint32_t*>(&sh_p[gid + 24][kb + t_lo]);
      uint32_t pb2 = *reinterpret_cast<const uint32_t*>(&sh_p[gid + 16][kb + 8 + t_lo]);
      uint32_t pb3 = *reinterpret_cast<const uint32_t*>(&sh_p[gid + 24][kb + 8 + t_lo]);
      int vp_r0 = (kb >> 1) + t4, vp_r1 = vp_r0 + 4;
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        int col = wid * 32 + nt * 8 + gid;
        uint32_t b0 = sh_kv.vp[vp_r0][col];
        uint32_t b1 = sh_kv.vp[vp_r1][col];
        mma_m16n8k16_f32_f16(o0[nt][0], o0[nt][1], o0[nt][2], o0[nt][3], pa0, pa1, pa2, pa3, b0, b1);
        mma_m16n8k16_f32_f16(o1[nt][0], o1[nt][1], o1[nt][2], o1[nt][3], pb0, pb1, pb2, pb3, b0, b1);
      }
    }
    __syncthreads();
    k_reg = k_next;
  }

  constexpr float LN2 = 0.6931471805599453f;
  auto emit_row = [&](int row, float v0, float v1, int nt) {
    if (row >= n_rows) return;
    int tm = row / 3, r = row - tm * 3;
    int c = wid * 32 + nt * 8 + t4 * 2;
    size_t base_r = (((size_t)(m0 + tm) * num_q_heads + (kvh * 3 + r)) * num_splits + split) * 128;
    part_o[base_r + c] = v0; part_o[base_r + c + 1] = v1;
  };
  #pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    emit_row(gid,      o0[nt][0], o0[nt][1], nt);
    emit_row(gid +  8, o0[nt][2], o0[nt][3], nt);
    emit_row(gid + 16, o1[nt][0], o1[nt][1], nt);
    emit_row(gid + 24, o1[nt][2], o1[nt][3], nt);
  }
  if (tid < n_rows) {
    int tm = tid / 3, r = tid - tm * 3;
    size_t ml_idx = (((size_t)(m0 + tm) * num_q_heads + (kvh * 3 + r)) * num_splits + split) * 2;
    part_ml[ml_idx + 0] = sh_m[tid] * LN2; part_ml[ml_idx + 1] = sh_l[tid];
  }
}

#define INST_PREFILL_M10(KB, VB) \
  template __global__ void inkling2_paged_attn_prefill_m10_ind<KB, VB, false>( \
    const half*, const uint8_t*, const uint8_t*, const half*, const half*, const half*, const half*, const half*, \
    float*, float*, const int32_t*, int, int, int, int, int, int, int, int, float, float); \
  template __global__ void inkling2_paged_attn_prefill_m10_ind<KB, VB, true>( \
    const half*, const uint8_t*, const uint8_t*, const half*, const half*, const half*, const half*, const half*, \
    float*, float*, const int32_t*, int, int, int, int, int, int, int, int, float, float);

INST_PREFILL_M10(4, 4)
INST_PREFILL_M10(4, 3)
INST_PREFILL_M10(3, 2)
INST_PREFILL_M10(2, 2)

// ============================================================================
// 2. WAVE 1.5 ULTRA-FAST ZERO-STACK 128-THREAD BATCHED M<=5 SWA-1024 ATTENTION!
//    - 16-way parallel quarter-warp softmax + paired sh_vp[16][132] (1x LDS.U32!)
//    Grid: (NKV=8, num_splits, ceil(M_total / 5)), Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(128, 5)
void inkling2_swa_attn_fast_m5_ind(
    const half*    __restrict__ q_in,
    const half*    __restrict__ k_ring,
    const half*    __restrict__ v_ring,
    const half*    __restrict__ rel_table, // [M_total, 24, 1024] or nullptr (non-causal MTP!)
    float*         __restrict__ part_o,
    float*         __restrict__ part_ml,
    const int32_t* __restrict__ d_state,   // [pos0, ctx_len_for_noncausal, noncausal_flag, ...]
    int M_total, int num_q_heads, int num_kv_heads, int window, int num_splits, float sm_scale)
{
  const int kvh = blockIdx.x, split = blockIdx.y, m_blk = blockIdx.z;
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int gid = lane >> 2, t4 = lane & 3;
  const int m0 = m_blk * 5;
  const int n_m = min(5, M_total - m0);
  if (n_m <= 0) return;
  const int n_rows = n_m * 3;

  const int pos0 = d_state[0];
  const bool noncausal = (d_state[2] > 0); // MTP draft mode: all tokens attend to [max(0, pos0-window)..pos0-1]!
  const int min_cur = noncausal ? (pos0 - 1) : (pos0 + m0);
  const int max_cur = noncausal ? (pos0 - 1) : (pos0 + m0 + n_m - 1);
  const int start_p = noncausal ? max(0, pos0 - window) : max(0, min_cur - window + 1);
  const int ntok_union = noncausal ? (pos0 - start_p) : (max_cur - start_p + 1);
  const int num_tiles = (ntok_union + 31) >> 5;

  const int t_chunk = (num_tiles + num_splits - 1) / num_splits;
  const int t0 = split * t_chunk, t1 = min(num_tiles, t0 + t_chunk);
  if (t0 >= t1) {
    if (tid < n_rows) {
      int tm = tid / 3, r = tid - tm * 3;
      size_t ml_idx = (((size_t)(m0 + tm) * num_q_heads + (kvh * 3 + r)) * num_splits + split) * 2;
      part_ml[ml_idx] = -1e30f; part_ml[ml_idx + 1] = 0.0f;
    }
    return;
  }

  union SharedKV {
    half     k[32][136];
    uint32_t vp[16][132];
  };
  __shared__ SharedKV sh_kv;
  __shared__ float    sh_s[16][36];
  __shared__ half     sh_p[16][36];
  __shared__ float    sh_m[16], sh_l[16], sh_alpha[16];

  constexpr float LOG2E = 1.4426950408889634f;
  const half2 s2 = __float2half2_rn(sm_scale * LOG2E);
  for (int row = wid; row < 16; row += 4) {
    if (row < n_rows) {
      int tm = row / 3, r = row - tm * 3;
      const half2* qp = reinterpret_cast<const half2*>(q_in + ((size_t)(m0 + tm) * num_q_heads + (kvh * 3 + r)) * 128);
      reinterpret_cast<half2*>(sh_kv.k[row])[lane * 2 + 0] = __hmul2(__ldg(&qp[lane * 2 + 0]), s2);
      reinterpret_cast<half2*>(sh_kv.k[row])[lane * 2 + 1] = __hmul2(__ldg(&qp[lane * 2 + 1]), s2);
    } else {
      reinterpret_cast<half2*>(sh_kv.k[row])[lane * 2 + 0] = __floats2half2_rn(0.0f, 0.0f);
      reinterpret_cast<half2*>(sh_kv.k[row])[lane * 2 + 1] = __floats2half2_rn(0.0f, 0.0f);
    }
  }
  if (tid < 16) { sh_m[tid] = -1e30f; sh_l[tid] = 0.0f; sh_alpha[tid] = 1.0f; }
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

  float o_frag[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
  const int my_slot = tid >> 2, my_sg = tid & 3, k_row = wid * 8 + gid;
  const int kv_stride = num_kv_heads * 128;
  const int t_lo = t4 * 2, sc0 = wid * 8 + t4 * 2;
  const int win_mask = window - 1;
  const int qrow = tid >> 3, qlane = tid & 7;
  const int q_tm = qrow / 3, q_r = qrow - q_tm * 3;
  const int q_m = m0 + q_tm;
  const int q_qh = kvh * 3 + q_r;
  const int q_cur_pos = pos0 + q_m;
  const bool q_valid = (qrow < n_rows);

  for (int tile = t0; tile < t1; ++tile) {
    const int base = tile << 5;
    const int lim = min(32, ntok_union - base);
    if (my_slot < lim) {
      int slot = (start_p + base + my_slot) & win_mask;
      const uint4* src = reinterpret_cast<const uint4*>(k_ring + (size_t)slot * kv_stride + kvh * 128 + my_sg * 32);
      uint4* dst = reinterpret_cast<uint4*>(sh_kv.k[my_slot] + my_sg * 32);
      dst[0] = __ldg(&src[0]); dst[1] = __ldg(&src[1]); dst[2] = __ldg(&src[2]); dst[3] = __ldg(&src[3]);
    } else {
      uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
      uint4* dst = reinterpret_cast<uint4*>(sh_kv.k[my_slot] + my_sg * 32);
      dst[0] = z4; dst[1] = z4; dst[2] = z4; dst[3] = z4;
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
    sh_s[gid    ][sc0] = s0; sh_s[gid    ][sc0 + 1] = s1;
    sh_s[gid + 8][sc0] = s2; sh_s[gid + 8][sc0 + 1] = s3;
    __syncthreads();

    // 16-way parallel quarter-warp softmax!
    float4 sv = reinterpret_cast<const float4*>(sh_s[qrow])[qlane];
    auto eval_s = [&](float val, int s_off, bool& ok_out) -> float {
      if (!q_valid || s_off >= lim) { ok_out = false; return -1e30f; }
      if (noncausal) { ok_out = true; return val; }
      int dist = q_cur_pos - (start_p + base + s_off);
      if (dist >= 0 && dist < window) {
        ok_out = true;
        if (rel_table != nullptr)
          val += __half2float(__ldg(&rel_table[((size_t)q_m * num_q_heads + q_qh) * window + dist])) * LOG2E;
        return val;
      }
      ok_out = false; return -1e30f;
    };
    bool ok0, ok1, ok2, ok3;
    float v0 = eval_s(sv.x, qlane * 4 + 0, ok0);
    float v1 = eval_s(sv.y, qlane * 4 + 1, ok1);
    float v2 = eval_s(sv.z, qlane * 4 + 2, ok2);
    float v3 = eval_s(sv.w, qlane * 4 + 3, ok3);
    float tmax = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
    tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 4));
    tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
    tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
    bool has_tok = q_valid && (tmax > -1e29f);
    float m_old = sh_m[qrow];
    float m_new = has_tok ? fmaxf(m_old, tmax) : m_old;
    float p0 = ok0 ? exp2f(v0 - m_new) : 0.0f;
    float p1 = ok1 ? exp2f(v1 - m_new) : 0.0f;
    float p2 = ok2 ? exp2f(v2 - m_new) : 0.0f;
    float p3 = ok3 ? exp2f(v3 - m_new) : 0.0f;
    float tsum = (p0 + p1) + (p2 + p3);
    tsum += __shfl_xor_sync(0xffffffffu, tsum, 4);
    tsum += __shfl_xor_sync(0xffffffffu, tsum, 2);
    tsum += __shfl_xor_sync(0xffffffffu, tsum, 1);
    half2 h01 = __floats2half2_rn(p0, p1), h23 = __floats2half2_rn(p2, p3);
    reinterpret_cast<uint2*>(sh_p[qrow])[qlane] = make_uint2(
        *reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
    if (qlane == 0) {
      float alpha = has_tok ? exp2f(m_old - m_new) : 1.0f;
      sh_m[qrow] = m_new; sh_l[qrow] = fmaf(sh_l[qrow], alpha, tsum); sh_alpha[qrow] = alpha;
    }

    // Load V -> paired sh_kv.vp[16][132]!
    {
      half2 vh[16];
      if (my_slot < lim) {
        int slot = (start_p + base + my_slot) & win_mask;
        const uint4* src = reinterpret_cast<const uint4*>(v_ring + (size_t)slot * kv_stride + kvh * 128 + my_sg * 32);
        uint4 us[4] = {__ldg(&src[0]), __ldg(&src[1]), __ldg(&src[2]), __ldg(&src[3])};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          vh[i * 4 + 0] = *reinterpret_cast<const half2*>(&us[i].x);
          vh[i * 4 + 1] = *reinterpret_cast<const half2*>(&us[i].y);
          vh[i * 4 + 2] = *reinterpret_cast<const half2*>(&us[i].z);
          vh[i * 4 + 3] = *reinterpret_cast<const half2*>(&us[i].w);
        }
      } else {
        half2 z2 = __floats2half2_rn(0.0f, 0.0f);
        #pragma unroll
        for (int i = 0; i < 16; ++i) vh[i] = z2;
      }
      store_regs_to_sh_vp(vh, sh_kv.vp, my_slot, my_sg);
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
      int kb = kt * 16;
      uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&sh_p[gid    ][kb + t_lo]);
      uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&sh_p[gid + 8][kb + t_lo]);
      uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&sh_p[gid    ][kb + 8 + t_lo]);
      uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&sh_p[gid + 8][kb + 8 + t_lo]);
      int vp_r0 = (kb >> 1) + t4, vp_r1 = vp_r0 + 4;
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        int col = wid * 32 + nt * 8 + gid;
        uint32_t b0 = sh_kv.vp[vp_r0][col];
        uint32_t b1 = sh_kv.vp[vp_r1][col];
        mma_m16n8k16_f32_f16(o_frag[nt][0], o_frag[nt][1], o_frag[nt][2], o_frag[nt][3], pa0, pa1, pa2, pa3, b0, b1);
      }
    }
    __syncthreads();
  }

  constexpr float LN2 = 0.6931471805599453f;
  if (gid < n_rows) {
    int tm = gid / 3, r = gid - tm * 3;
    size_t base_r0 = (((size_t)(m0 + tm) * num_q_heads + (kvh * 3 + r)) * num_splits + split) * 128;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      int c = wid * 32 + nt * 8 + t4 * 2;
      part_o[base_r0 + c] = o_frag[nt][0]; part_o[base_r0 + c + 1] = o_frag[nt][1];
    }
  }
  if (gid + 8 < n_rows) {
    int row = gid + 8;
    int tm = row / 3, r = row - tm * 3;
    size_t base_r1 = (((size_t)(m0 + tm) * num_q_heads + (kvh * 3 + r)) * num_splits + split) * 128;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      int c = wid * 32 + nt * 8 + t4 * 2;
      part_o[base_r1 + c] = o_frag[nt][2]; part_o[base_r1 + c + 1] = o_frag[nt][3];
    }
  }
  if (tid < n_rows) {
    int tm = tid / 3, r = tid - tm * 3;
    size_t ml_idx = (((size_t)(m0 + tm) * num_q_heads + (kvh * 3 + r)) * num_splits + split) * 2;
    part_ml[ml_idx + 0] = sh_m[tid] * LN2; part_ml[ml_idx + 1] = sh_l[tid];
  }
}

// MTP SWA non-causal reduce + merge unrotated block K/V [0..M-1] (NO H32 inverse!)
// Grid: (NQ=24, M=8, 1), Block: (32, 1, 1)
extern "C" __global__ void inkling2_mtp_swa_reduce_with_block_f16(
    const float* __restrict__ part_o,
    const float* __restrict__ part_ml,
    const half*  __restrict__ q_in,
    const half*  __restrict__ k_blk,
    const half*  __restrict__ v_blk,
    half*        __restrict__ out,
    int num_q_heads, int num_kv_heads, int num_splits, int M, float sm_scale)
{
  const int qh = blockIdx.x, m = blockIdx.y, lane = threadIdx.x;
  const int kvh = qh / (num_q_heads / num_kv_heads);
  const int kv_stride = num_kv_heads * 128;
  const size_t base_ml = ((size_t)m * num_q_heads + qh) * num_splits * 2;
  const size_t base_o  = ((size_t)m * num_q_heads + qh) * num_splits * 128;

  const half* qp = q_in + ((size_t)m * num_q_heads + qh) * 128 + lane * 4;
  float q0 = __half2float(qp[0]) * sm_scale, q1 = __half2float(qp[1]) * sm_scale;
  float q2 = __half2float(qp[2]) * sm_scale, q3 = __half2float(qp[3]) * sm_scale;

  float b_dot[8];
  float m_all = -1e30f;
  for (int s = 0; s < num_splits; ++s) m_all = fmaxf(m_all, part_ml[base_ml + s * 2]);
  #pragma unroll
  for (int bm = 0; bm < 8; ++bm) {
    if (bm < M) {
      const half2* kp = reinterpret_cast<const half2*>(k_blk + (size_t)bm * kv_stride + kvh * 128);
      half2 k01 = kp[lane * 2], k23 = kp[lane * 2 + 1];
      float d = fmaf(q0, __half2float(__low2half(k01)),
                fmaf(q1, __half2float(__high2half(k01)),
                fmaf(q2, __half2float(__low2half(k23)),
                     q3 * __half2float(__high2half(k23)))));
      d = wsum32(d);
      b_dot[bm] = d;
      m_all = fmaxf(m_all, d);
    } else {
      b_dot[bm] = -1e30f;
    }
  }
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
  #pragma unroll
  for (int bm = 0; bm < 8; ++bm) {
    if (bm < M) {
      float w = expf(b_dot[bm] - m_all);
      l_all += w;
      const half2* vp = reinterpret_cast<const half2*>(v_blk + (size_t)bm * kv_stride + kvh * 128);
      half2 v01 = vp[lane * 2], v23 = vp[lane * 2 + 1];
      o0 = fmaf(__half2float(__low2half(v01)), w, o0);
      o1 = fmaf(__half2float(__high2half(v01)), w, o1);
      o2 = fmaf(__half2float(__low2half(v23)), w, o2);
      o3 = fmaf(__half2float(__high2half(v23)), w, o3);
    }
  }
  float inv_l = 1.0f / l_all;
  half* op = out + ((size_t)m * num_q_heads + qh) * 128 + lane * 4;
  op[0] = __float2half_rn(o0 * inv_l); op[1] = __float2half_rn(o1 * inv_l);
  op[2] = __float2half_rn(o2 * inv_l); op[3] = __float2half_rn(o3 * inv_l);
}

// ============================================================================
// 3. WAVE 1.5 ULTRA-FAST ZERO-STACK ZERO-LUT MTP L1 GLOBAL KV (M=8, 24 ROWS, 1 PASS!)
//    - 2-pass quarter-warp softmax (16+8 rows) + paired sh_vp + UNIFORM/LMCubic + unified loop!
//    Grid: (NKV=8, num_splits, 1), Block: (128, 1, 1)
// ============================================================================
template <int K_BITS, int V_BITS, bool UNIFORM>
__global__ __launch_bounds__(128, 4)
void inkling2_mtp_gkv_fast_b8_ind(
    const half*    __restrict__ q_in,
    const uint8_t* __restrict__ k_pages,
    const uint8_t* __restrict__ v_pages,
    const half*    __restrict__ k_sink,
    const half*    __restrict__ v_sink,
    const half*    __restrict__ k_recent,
    const half*    __restrict__ v_recent,
    float*         __restrict__ part_o,
    float*         __restrict__ part_ml,
    const int32_t* __restrict__ d_state,
    int num_q_heads, int num_kv_heads, int n_sinks, int recent_ring, int recent_win,
    int num_splits, float sm_scale, float compand_a)
{
  const int kvh = blockIdx.x, split = blockIdx.y;
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int gid = lane >> 2, t4 = lane & 3;
  const int ctx_len = d_state[0];
  const int num_pages = (ctx_len + 31) >> 5;
  const int p_chunk = (num_pages + num_splits - 1) / num_splits;
  const int pg0 = split * p_chunk, pg1 = min(num_pages, pg0 + p_chunk);
  if (pg0 >= pg1) {
    if (tid < 24) {
      int tm = tid / 3, r = tid - tm * 3;
      size_t ml_idx = (((size_t)tm * num_q_heads + (kvh * 3 + r)) * num_splits + split) * 2;
      part_ml[ml_idx] = -1e30f; part_ml[ml_idx + 1] = 0.0f;
    }
    return;
  }

  union SharedKV {
    half     k[32][136];
    uint32_t vp[16][132];
  };
  __shared__ half     sh_q[24][136]; // 6,528 B
  __shared__ SharedKV sh_kv;         // 8,704 B
  __shared__ float    sh_s[24][36];  // 3,456 B
  __shared__ half     sh_p[24][36];  // 1,728 B
  __shared__ float    sh_m[24], sh_l[24], sh_alpha[24];

  constexpr float LOG2E = 1.4426950408889634f;
  const float qs = sm_scale * LOG2E;
  for (int row = wid; row < 24; row += 4) {
    int tm = row / 3, r = row - tm * 3;
    const half2* qp = reinterpret_cast<const half2*>(q_in + ((size_t)tm * num_q_heads + (kvh * 3 + r)) * 128);
    half2 qx01 = __ldg(&qp[lane * 2]), qx23 = __ldg(&qp[lane * 2 + 1]);
    float q0 = __half2float(__low2half(qx01)), q1 = __half2float(__high2half(qx01));
    float q2 = __half2float(__low2half(qx23)), q3 = __half2float(__high2half(qx23));
    had32_128(q0, q1, q2, q3, lane);
    reinterpret_cast<half2*>(sh_q[row])[lane * 2 + 0] = __floats2half2_rn(q0 * qs, q1 * qs);
    reinterpret_cast<half2*>(sh_q[row])[lane * 2 + 1] = __floats2half2_rn(q2 * qs, q3 * qs);
  }
  if (tid < 24) { sh_m[tid] = -1e30f; sh_l[tid] = 0.0f; sh_alpha[tid] = 1.0f; }
  __syncthreads();

  float o0[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
  float o1[4][2] = {{0,0},{0,0},{0,0},{0,0}};
  const int my_slot = tid >> 2, my_sg = tid & 3, k_row = wid * 8 + gid;
  const int t_lo = t4 * 2, sc0 = wid * 8 + t4 * 2;
  const int qrow = tid >> 3, qlane = tid & 7;

  const int sink_end_pg = (n_sinks > 0 && k_sink != nullptr) ? ((n_sinks + 31) >> 5) : 0;
  const int eff_rec_start = (recent_win > 0 && k_recent != nullptr) ? max(n_sinks, ctx_len - recent_win) : (ctx_len + 64);
  const int fast_pg0 = max(pg0, sink_end_pg);
  const int fast_pg1 = min(pg1, max(fast_pg0, min(eff_rec_start, ctx_len - 32) >> 5));

  RawSub<K_BITS> k_reg = load_sub_reg<K_BITS>(k_pages + ((size_t)pg0 * num_kv_heads + kvh) * page_bytes<K_BITS>(), tid);

  for (int pg = pg0; pg < pg1; ++pg) {
    const bool is_fast = (pg >= fast_pg0 && pg < fast_pg1);
    const int base = pg << 5;
    const int lim = is_fast ? 32 : min(32, ctx_len - base);
    const size_t pg_idx = (size_t)pg * num_kv_heads + kvh;
    RawSub<V_BITS> v_reg = load_sub_reg<V_BITS>(v_pages + pg_idx * page_bytes<V_BITS>(), tid);

    if (__builtin_expect(is_fast, 1)) {
      half2 kh[16];
      decode_sub_to_regs<K_BITS, UNIFORM>(k_reg, kh, compand_a);
      store_regs_to_sh_k(kh, sh_kv.k[my_slot] + my_sg * 32);
    } else if (my_slot < lim) {
      int p = base + my_slot;
      const half* src_k = nullptr;
      if (p < n_sinks && k_sink != nullptr) src_k = k_sink + ((size_t)p * num_kv_heads + kvh) * 128 + my_sg * 32;
      else if (p >= eff_rec_start && k_recent != nullptr) src_k = k_recent + ((size_t)(p % recent_ring) * num_kv_heads + kvh) * 128 + my_sg * 32;
      if (src_k) {
        const uint4* s4 = reinterpret_cast<const uint4*>(src_k);
        uint4* d4 = reinterpret_cast<uint4*>(sh_kv.k[my_slot] + my_sg * 32);
        d4[0] = __ldg(&s4[0]); d4[1] = __ldg(&s4[1]); d4[2] = __ldg(&s4[2]); d4[3] = __ldg(&s4[3]);
      } else {
        half2 kh[16];
        decode_sub_to_regs<K_BITS, UNIFORM>(k_reg, kh, compand_a);
        store_regs_to_sh_k(kh, sh_kv.k[my_slot] + my_sg * 32);
      }
    } else {
      uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
      uint4* d4 = reinterpret_cast<uint4*>(sh_kv.k[my_slot] + my_sg * 32);
      d4[0] = z4; d4[1] = z4; d4[2] = z4; d4[3] = z4;
    }
    __syncthreads();

    RawSub<K_BITS> k_next;
    if (pg + 1 < pg1) k_next = load_sub_reg<K_BITS>(k_pages + ((size_t)(pg + 1) * num_kv_heads + kvh) * page_bytes<K_BITS>(), tid);

    float sA0 = 0.0f, sA1 = 0.0f, sA2 = 0.0f, sA3 = 0.0f;
    float sB0 = 0.0f, sB1 = 0.0f, sB2 = 0.0f, sB3 = 0.0f;
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      int c0 = ks * 16 + t4 * 2;
      uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_kv.k[k_row][c0]);
      uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_kv.k[k_row][c0 + 8]);
      uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_q[gid    ][c0]);
      uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_q[gid + 8][c0]);
      uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_q[gid    ][c0 + 8]);
      uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_q[gid + 8][c0 + 8]);
      mma_m16n8k16_f32_f16(sA0, sA1, sA2, sA3, a0, a1, a2, a3, b0, b1);
      uint32_t c_a0 = *reinterpret_cast<const uint32_t*>(&sh_q[16 + gid][c0]);
      uint32_t c_a2 = *reinterpret_cast<const uint32_t*>(&sh_q[16 + gid][c0 + 8]);
      mma_m16n8k16_f32_f16(sB0, sB1, sB2, sB3, c_a0, 0u, c_a2, 0u, b0, b1);
    }
    sh_s[gid     ][sc0] = sA0; sh_s[gid     ][sc0 + 1] = sA1;
    sh_s[gid +  8][sc0] = sA2; sh_s[gid +  8][sc0 + 1] = sA3;
    sh_s[gid + 16][sc0] = sB0; sh_s[gid + 16][sc0 + 1] = sB1;
    __syncthreads();

    // Quarter-warp softmax over 24 rows (Pass 0: rows 0..15; Pass 1: rows 16..23 via warps 0..1!)
    auto qw_soft = [&](int r_idx) {
      float4 sv = reinterpret_cast<const float4*>(sh_s[r_idx])[qlane];
      float v0 = (qlane * 4 + 0 < lim) ? sv.x : -1e30f;
      float v1 = (qlane * 4 + 1 < lim) ? sv.y : -1e30f;
      float v2 = (qlane * 4 + 2 < lim) ? sv.z : -1e30f;
      float v3 = (qlane * 4 + 3 < lim) ? sv.w : -1e30f;
      float tmax = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
      tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 4));
      tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
      tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
      float m_old = sh_m[r_idx], m_new = fmaxf(m_old, tmax);
      float p0 = (qlane * 4 + 0 < lim) ? exp2f(v0 - m_new) : 0.0f;
      float p1 = (qlane * 4 + 1 < lim) ? exp2f(v1 - m_new) : 0.0f;
      float p2 = (qlane * 4 + 2 < lim) ? exp2f(v2 - m_new) : 0.0f;
      float p3 = (qlane * 4 + 3 < lim) ? exp2f(v3 - m_new) : 0.0f;
      float tsum = (p0 + p1) + (p2 + p3);
      tsum += __shfl_xor_sync(0xffffffffu, tsum, 4);
      tsum += __shfl_xor_sync(0xffffffffu, tsum, 2);
      tsum += __shfl_xor_sync(0xffffffffu, tsum, 1);
      half2 h01 = __floats2half2_rn(p0, p1), h23 = __floats2half2_rn(p2, p3);
      reinterpret_cast<uint2*>(sh_p[r_idx])[qlane] = make_uint2(
          *reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
      if (qlane == 0) {
        float alpha = exp2f(m_old - m_new);
        sh_m[r_idx] = m_new; sh_l[r_idx] = fmaf(sh_l[r_idx], alpha, tsum); sh_alpha[r_idx] = alpha;
      }
    };
    qw_soft(qrow);
    if (wid < 2) qw_soft(16 + qrow); // warps 0..1 are 100% warp-uniform!

    {
      half2 vh[16];
      if (__builtin_expect(is_fast, 1)) {
        decode_sub_to_regs<V_BITS, UNIFORM>(v_reg, vh, compand_a);
      } else if (my_slot < lim) {
        int p = base + my_slot;
        const half* src_v = nullptr;
        if (p < n_sinks && v_sink != nullptr) src_v = v_sink + ((size_t)p * num_kv_heads + kvh) * 128 + my_sg * 32;
        else if (p >= eff_rec_start && v_recent != nullptr) src_v = v_recent + ((size_t)(p % recent_ring) * num_kv_heads + kvh) * 128 + my_sg * 32;
        if (src_v) {
          const uint4* s4 = reinterpret_cast<const uint4*>(src_v);
          uint4 us[4] = {__ldg(&s4[0]), __ldg(&s4[1]), __ldg(&s4[2]), __ldg(&s4[3])};
          #pragma unroll
          for (int i = 0; i < 4; ++i) {
            vh[i * 4 + 0] = *reinterpret_cast<const half2*>(&us[i].x);
            vh[i * 4 + 1] = *reinterpret_cast<const half2*>(&us[i].y);
            vh[i * 4 + 2] = *reinterpret_cast<const half2*>(&us[i].z);
            vh[i * 4 + 3] = *reinterpret_cast<const half2*>(&us[i].w);
          }
        } else {
          decode_sub_to_regs<V_BITS, UNIFORM>(v_reg, vh, compand_a);
        }
      } else {
        half2 z2 = __floats2half2_rn(0.0f, 0.0f);
        #pragma unroll
        for (int i = 0; i < 16; ++i) vh[i] = z2;
      }
      store_regs_to_sh_vp(vh, sh_kv.vp, my_slot, my_sg);
    }
    __syncthreads();

    float a0 = sh_alpha[gid], a1 = sh_alpha[gid + 8], a2 = sh_alpha[gid + 16];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      o0[nt][0] *= a0; o0[nt][1] *= a0; o0[nt][2] *= a1; o0[nt][3] *= a1;
      o1[nt][0] *= a2; o1[nt][1] *= a2;
    }
    #pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      int kb = kt * 16;
      uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&sh_p[gid     ][kb + t_lo]);
      uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&sh_p[gid +  8][kb + t_lo]);
      uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&sh_p[gid     ][kb + 8 + t_lo]);
      uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&sh_p[gid +  8][kb + 8 + t_lo]);
      uint32_t pb0 = *reinterpret_cast<const uint32_t*>(&sh_p[gid + 16][kb + t_lo]);
      uint32_t pb2 = *reinterpret_cast<const uint32_t*>(&sh_p[gid + 16][kb + 8 + t_lo]);
      int vp_r0 = (kb >> 1) + t4, vp_r1 = vp_r0 + 4;
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        int col = wid * 32 + nt * 8 + gid;
        uint32_t b0 = sh_kv.vp[vp_r0][col];
        uint32_t b1 = sh_kv.vp[vp_r1][col];
        mma_m16n8k16_f32_f16(o0[nt][0], o0[nt][1], o0[nt][2], o0[nt][3], pa0, pa1, pa2, pa3, b0, b1);
        float d2 = 0.0f, d3 = 0.0f;
        mma_m16n8k16_f32_f16(o1[nt][0], o1[nt][1], d2, d3, pb0, 0u, pb2, 0u, b0, b1);
      }
    }
    __syncthreads();
    k_reg = k_next;
  }

  constexpr float LN2 = 0.6931471805599453f;
  auto emit_row = [&](int row, float v0, float v1, int nt) {
    int tm = row / 3, r = row - tm * 3;
    int c = wid * 32 + nt * 8 + t4 * 2;
    size_t base_r = (((size_t)tm * num_q_heads + (kvh * 3 + r)) * num_splits + split) * 128;
    part_o[base_r + c] = v0; part_o[base_r + c + 1] = v1;
  };
  #pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    emit_row(gid,      o0[nt][0], o0[nt][1], nt);
    emit_row(gid +  8, o0[nt][2], o0[nt][3], nt);
    emit_row(gid + 16, o1[nt][0], o1[nt][1], nt);
  }
  if (tid < 24) {
    int tm = tid / 3, r = tid - tm * 3;
    size_t ml_idx = (((size_t)tm * num_q_heads + (kvh * 3 + r)) * num_splits + split) * 2;
    part_ml[ml_idx + 0] = sh_m[tid] * LN2; part_ml[ml_idx + 1] = sh_l[tid];
  }
}

#define INST_MTP_B8(KB, VB) \
  template __global__ void inkling2_mtp_gkv_fast_b8_ind<KB, VB, false>( \
    const half*, const uint8_t*, const uint8_t*, const half*, const half*, const half*, const half*, \
    float*, float*, const int32_t*, int, int, int, int, int, int, float, float); \
  template __global__ void inkling2_mtp_gkv_fast_b8_ind<KB, VB, true>( \
    const half*, const uint8_t*, const uint8_t*, const half*, const half*, const half*, const half*, \
    float*, float*, const int32_t*, int, int, int, int, int, int, float, float);

INST_MTP_B8(4, 4)
INST_MTP_B8(3, 2)
INST_MTP_B8(2, 2)

// ============================================================================
// 4. GENERALIZED M=1..128 PARALLEL MESSAGEGATE, ROUTER, AND FUSED Q/K/R/V NORM+CLIP
// ============================================================================

// MessageGate down-proj for ANY M=1..128! Grid: (64, n_roles, ceil(M/8)), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 4)
void inkling2_msg_down_m_f32(
    const half*  __restrict__ cat,    // [n_roles, M, 2*H]
    const half*  __restrict__ g_down, // [n_roles, 64, 2*H]
    float*       __restrict__ out_d,  // [n_roles, M, 64]
    int M, int H)
{
  const int row = blockIdx.x, r = blockIdx.y, m0 = blockIdx.z * 8;
  const int mb = min(8, M - m0);
  if (mb <= 0) return;
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int K2 = 2 * H, n_u4 = K2 >> 3;
  const uint4* wr = reinterpret_cast<const uint4*>(g_down + ((size_t)r * 64 + row) * K2);
  float acc[8] = {0,0,0,0,0,0,0,0};
  for (int i = tid; i < n_u4; i += 128) {
    uint4 wu = __ldg(&wr[i]);
    const half2* wh = reinterpret_cast<const half2*>(&wu);
    float w0 = __half2float(__low2half(wh[0])), w1 = __half2float(__high2half(wh[0]));
    float w2 = __half2float(__low2half(wh[1])), w3 = __half2float(__high2half(wh[1]));
    float w4 = __half2float(__low2half(wh[2])), w5 = __half2float(__high2half(wh[2]));
    float w6 = __half2float(__low2half(wh[3])), w7 = __half2float(__high2half(wh[3]));
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      if (j < mb) {
        const uint4* cr = reinterpret_cast<const uint4*>(cat + ((size_t)r * M + (m0 + j)) * K2);
        uint4 cu = __ldg(&cr[i]);
        const half2* ch = reinterpret_cast<const half2*>(&cu);
        acc[j] = fmaf(w0, __half2float(__low2half(ch[0])),
                 fmaf(w1, __half2float(__high2half(ch[0])),
                 fmaf(w2, __half2float(__low2half(ch[1])),
                 fmaf(w3, __half2float(__high2half(ch[1])),
                 fmaf(w4, __half2float(__low2half(ch[2])),
                 fmaf(w5, __half2float(__high2half(ch[2])),
                 fmaf(w6, __half2float(__low2half(ch[3])),
                 fmaf(w7, __half2float(__high2half(ch[3])), acc[j]))))))));
      }
    }
  }
  __shared__ float sm[8][4];
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    if (j < mb) { float v = wsum32(acc[j]); if (lane == 0) sm[j][wid] = v; }
  }
  __syncthreads();
  if (wid == 0 && lane < mb) {
    out_d[((size_t)r * M + (m0 + lane)) * 64 + row] = sm[lane][0] + sm[lane][1] + sm[lane][2] + sm[lane][3];
  }
}

// MessageGate up+gate for ANY M=1..128! Grid: (72, n_roles, ceil(M/8)), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 4)
void inkling2_msg_up_gate_m_f32(
    float*       __restrict__ yr,
    const float* __restrict__ msg,
    const float* __restrict__ d_vec,
    const half*  __restrict__ g_forget,
    const half*  __restrict__ g_gain,
    int M, int H)
{
  const int r = blockIdx.y, m0 = blockIdx.z * 8;
  const int mb = min(8, M - m0);
  if (mb <= 0) return;
  const int tid = threadIdx.x;
  const int ch = blockIdx.x * 32 + (tid >> 2);
  const int sub = tid & 3;
  __shared__ float sh_d[8][64];
  for (int idx = tid; idx < mb * 64; idx += 128) {
    sh_d[idx >> 6][idx & 63] = d_vec[((size_t)r * M + (m0 + (idx >> 6))) * 64 + (idx & 63)];
  }
  __syncthreads();
  if (ch >= H) return;

  const uint4* fw = reinterpret_cast<const uint4*>(g_forget + ((size_t)r * H + ch) * 64);
  const uint4* gw = reinterpret_cast<const uint4*>(g_gain   + ((size_t)r * H + ch) * 64);
  uint4 fu0 = __ldg(&fw[sub * 2]), fu1 = __ldg(&fw[sub * 2 + 1]);
  uint4 gu0 = __ldg(&gw[sub * 2]), gu1 = __ldg(&gw[sub * 2 + 1]);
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
  for (int j = 0; j < mb; ++j) {
    float fd = 0.0f, gd = 0.0f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
      float dv = sh_d[j][d_off + k];
      fd = fmaf(f_w[k], dv, fd); gd = fmaf(g_w[k], dv, gd);
    }
    fd += __shfl_xor_sync(0xffffffffu, fd, 1); fd += __shfl_xor_sync(0xffffffffu, fd, 2);
    gd += __shfl_xor_sync(0xffffffffu, gd, 1); gd += __shfl_xor_sync(0xffffffffu, gd, 2);
    if (sub == 0) {
      size_t idx = ((size_t)r * M + (m0 + j)) * H + ch;
      yr[idx] = fmaf(1.0f - tanhf(fd), yr[idx], tanhf(gd) * msg[idx]);
    }
  }
}

// Parallel Router Phase 1 for ANY M=1..128! Grid: (32, 1, ceil(M/8)), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 4)
void inkling2_router_dots_p1_m(
    const half* __restrict__ x,
    const half* __restrict__ gate_w,
    const half* __restrict__ gate_b,
    float*      __restrict__ out_sig,
    float*      __restrict__ out_key,
    int M, int H)
{
  const int m0 = blockIdx.z * 8;
  const int mb = min(8, M - m0);
  if (mb <= 0) return;
  const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int e = blockIdx.x * 4 + wid;
  const int n_u4 = H >> 3;
  const uint4* wr = reinterpret_cast<const uint4*>(gate_w + (size_t)e * H);
  float dot[8] = {0,0,0,0,0,0,0,0};
  for (int i = lane; i < n_u4; i += 32) {
    uint4 wu = __ldg(&wr[i]);
    const half2* wh = reinterpret_cast<const half2*>(&wu);
    float w0 = __half2float(__low2half(wh[0])), w1 = __half2float(__high2half(wh[0]));
    float w2 = __half2float(__low2half(wh[1])), w3 = __half2float(__high2half(wh[1]));
    float w4 = __half2float(__low2half(wh[2])), w5 = __half2float(__high2half(wh[2]));
    float w6 = __half2float(__low2half(wh[3])), w7 = __half2float(__high2half(wh[3]));
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      if (j < mb) {
        uint4 xu = __ldg(&reinterpret_cast<const uint4*>(x + (size_t)(m0 + j) * H)[i]);
        const half2* xh = reinterpret_cast<const half2*>(&xu);
        dot[j] = fmaf(w0, __half2float(__low2half(xh[0])),
                 fmaf(w1, __half2float(__high2half(xh[0])),
                 fmaf(w2, __half2float(__low2half(xh[1])),
                 fmaf(w3, __half2float(__high2half(xh[1])),
                 fmaf(w4, __half2float(__low2half(xh[2])),
                 fmaf(w5, __half2float(__high2half(xh[2])),
                 fmaf(w6, __half2float(__low2half(xh[3])),
                 fmaf(w7, __half2float(__high2half(xh[3])), dot[j]))))))));
      }
    }
  }
  float gb = __half2float(gate_b[e]);
  for (int j = 0; j < mb; ++j) {
    float v = wsum32(dot[j]);
    if (lane == 0) {
      float sig = 1.0f / (1.0f + expf(-v));
      out_sig[(size_t)(m0 + j) * 128 + e] = sig;
      out_key[(size_t)(m0 + j) * 128 + e] = sig + gb;
    }
  }
}

// FUSED Q-HeadClip + K-HeadClip + R-HeadClip + V-RMSNorm in ONE SINGLE LAUNCH!
// Grid: (64, M, 1), Block: (128, 1, 1) -> 0..23=Q(128), 24..31=K(128), 32..55=R(16), 56..63=V(128)
extern "C" __global__ void inkling2_fused_qkrv_norm_clip_ind(
    half*          __restrict__ q,
    half*          __restrict__ k,
    half*          __restrict__ r_st,
    half*          __restrict__ v,
    const float*   __restrict__ q_clip_sc,
    const float*   __restrict__ rel_clip_sc,
    const int32_t* __restrict__ d_state,
    float qk_clip, float rel_clip, float log_alpha, float log_floor, float eps)
{
  const int b = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
  const int lane = tid & 31, wid = tid >> 5;
  __shared__ float sm[4];

  if (b < 24) {
    // Q head clip + scale + optional log_alpha
    half* row = q + ((size_t)m * 24 + b) * 128;
    float x = __half2float(row[tid]) * q_clip_sc[(size_t)b * 128 + tid];
    float ss = wsum32(x * x);
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    float mult = fminf(1.0f, qk_clip / (sqrtf(sm[0] + sm[1] + sm[2] + sm[3]) + 1e-6f));
    if (log_alpha > 0.0f) mult *= (1.0f + log_alpha * logf(fmaxf(1.0f, (float)(d_state[0] + m + 1) / log_floor)));
    row[tid] = __float2half_rn(x * mult);
  } else if (b < 32) {
    // K head clip (no scale, no log_alpha)
    int h = b - 24;
    half* row = k + ((size_t)m * 8 + h) * 128;
    float x = __half2float(row[tid]);
    float ss = wsum32(x * x);
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    float mult = fminf(1.0f, qk_clip / (sqrtf(sm[0] + sm[1] + sm[2] + sm[3]) + 1e-6f));
    row[tid] = __float2half_rn(x * mult);
  } else if (b < 56) {
    // R head clip (dim=16) + scale + optional log_alpha
    int h = b - 32;
    half* row = r_st + ((size_t)m * 24 + h) * 16;
    float x = (tid < 16) ? (__half2float(row[tid]) * rel_clip_sc[(size_t)h * 16 + tid]) : 0.0f;
    float ss = wsum32(x * x);
    if (wid == 0 && tid < 16) {
      float mult = fminf(1.0f, rel_clip / (sqrtf(ss) + 1e-6f));
      if (log_alpha > 0.0f) mult *= (1.0f + log_alpha * logf(fmaxf(1.0f, (float)(d_state[0] + m + 1) / log_floor)));
      row[tid] = __float2half_rn(x * mult);
    }
  } else {
    // V unweighted RMSNorm
    int h = b - 56;
    half* row = v + ((size_t)m * 8 + h) * 128;
    float x = __half2float(row[tid]);
    float ss = wsum32(x * x);
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    float inv = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.0f / 128.0f) + eps);
    row[tid] = __float2half_rn(x * inv);
  }
}

// ============================================================================
// 5. FULL-200K 1-BIT SCREENER (57.6 MiB -> 0.145 ms!) + EXACT GROUP-32 INT4 RE-RANK (8 us!)
//    100.0% OF ALL 200,058 VOCAB TOKENS, ZERO LANGUAGE BIAS, 4.8X FASTER MARKOV HEAD!
// ============================================================================

// Pack a 64-dim slice (k0 .. k0+63, 2 groups of 32!) of dequantized unembed logits[64, N_pad] FP32
// into W_sign[V, 72 uint32] + W_norm_acc[V] + W_i4[V, 288 uint32] + W_i4_sc[V, 72 half]!
// Grid: (ceil(V / 128), 1, 1), Block: (128, 1, 1) -> each thread owns 1 vocab row!
extern "C" __global__ void inkling2_pack_unembed_slice64(
    const float* __restrict__ chunk_f32, // [64, N_pad] (row j = unembed[:, v] at k = k0 + j!)
    uint32_t*    __restrict__ w_sign,    // [V, 72] (1 bit/dim -> 2 uint32 per 64 dims!)
    float*       __restrict__ w_l1_acc,  // [V] (accumulates sum |w| -> optimal 1-bit scale = mean(|w|)!)
    uint32_t*    __restrict__ w_i4,      // [V, 288] (8 nibbles/uint32 -> 4 uint32 per 32-dim group!)
    half*        __restrict__ w_i4_sc,   // [V, 72] (1 FP16 scale per 32-dim group!)
    int k0, int V, int N_pad)
{
  const int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= V) return;
  const int g0 = k0 >> 5; // group index (0..70, step 2)
  float l1 = (k0 == 0) ? 0.0f : w_l1_acc[v];

  #pragma unroll
  for (int gg = 0; gg < 2; ++gg) {
    float vals[32];
    float amax = 0.0f;
    uint32_t sbits = 0u;
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
      float x = chunk_f32[(size_t)(gg * 32 + j) * N_pad + v];
      vals[j] = x;
      float ax = fabsf(x);
      l1 += ax;
      amax = fmaxf(amax, ax);
      if (x >= 0.0f) sbits |= (1u << j);
    }
    w_sign[(size_t)v * 72 + (g0 + gg)] = sbits;
    float sc = (amax > 1e-12f) ? (amax * (1.0f / 7.0f)) : 0.0f;
    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    w_i4_sc[(size_t)v * 72 + (g0 + gg)] = __float2half_rn(sc);
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
      uint32_t pack = 0u;
      #pragma unroll
      for (int b = 0; b < 8; ++b) {
        int q = max(-7, min(7, __float2int_rn(vals[w * 8 + b] * inv))) + 8; // 1..15 centered at 8!
        pack |= ((uint32_t)q << (b * 4));
      }
      w_i4[(size_t)v * 288 + (g0 + gg) * 4 + w] = pack;
    }
  }
  w_l1_acc[v] = l1;
}

// Convert accumulated L1 sums into FP16 1-bit scales (l1 / H)!
extern "C" __global__ void inkling2_finalize_1bit_scale(
    const float* __restrict__ w_l1, half* __restrict__ w_sc, int V, float inv_H)
{
  int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v < V) w_sc[v] = __float2half_rn(w_l1[v] * inv_H);
}

// 1-BIT FULL-200K SCREENER WITH PER-32-DIM-WORD 5-BIT BIT-PLANE __popc() (ZERO SMEM LOADS IN LOOP!)
// Reads 57.6 MiB at ~400 GB/s -> ~0.145 ms (8.5x faster than LUT, 5.5x faster than 5-bit EXL3 unembed!)
// Grid: (288, 1, 1), Block: (128, 1, 1) -> 288 candidates covering 100.0% of all 200,058 vocab tokens!
extern "C" __global__ __launch_bounds__(128, 8)
void inkling2_draft_head_1bit_screen(
    const half*     __restrict__ y_f16,    // [2304]
    const uint32_t* __restrict__ w_sign,   // [V, 72] (packed 1-bit: bit=1 -> +1, bit=0 -> -1)
    const half*     __restrict__ w_sc,     // [V] (mean |w| per row)
    int32_t*        __restrict__ cand_ids, // [gridDim.x]
    int V)
{
  // Setup SMEM = 2,016 B total -> fits 12+ blocks/SM!
  __shared__ uint32_t sh_yp[5][72];
  __shared__ float    sh_ysc2[72];
  __shared__ float    sh_ysum[72];
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;

  // Quantize each 32-dim word of y_f16 to 5-bit signed two's-complement bit-planes via __ballot_sync (< 0.4 us!)
  for (int wd = wid; wd < 72; wd += 4) {
    float yv = __half2float(y_f16[wd * 32 + lane]);
    float amax = fabsf(yv);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    float sc = fmaxf(amax, 1e-8f) * (1.0f / 15.0f);
    int q = max(-15, min(15, __float2int_rn(yv / sc)));
    uint32_t b0 = __ballot_sync(0xffffffffu, (q &  1) != 0);
    uint32_t b1 = __ballot_sync(0xffffffffu, (q &  2) != 0);
    uint32_t b2 = __ballot_sync(0xffffffffu, (q &  4) != 0);
    uint32_t b3 = __ballot_sync(0xffffffffu, (q &  8) != 0);
    uint32_t b4 = __ballot_sync(0xffffffffu, (q & 16) != 0);
    int sq = q;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    if (lane == 0) {
      sh_yp[0][wd] = b0; sh_yp[1][wd] = b1; sh_yp[2][wd] = b2; sh_yp[3][wd] = b3; sh_yp[4][wd] = b4;
      sh_ysc2[wd] = 2.0f * sc;
      sh_ysum[wd] = (float)sq * sc;
    }
  }
  __syncthreads();

  // Compute global sum(y_q * sc) once, and hoist THIS lane's 3 words (lane, 32+lane, 64+lane) into REGISTERS!
  // ZERO SMEM accesses inside the entire 200K-token loop!
  float tot_ysum = 0.0f;
  {
    float ys = (lane < 32 ? sh_ysum[lane] + sh_ysum[32 + lane] : 0.0f) + (lane < 8 ? sh_ysum[64 + lane] : 0.0f);
    tot_ysum = wsum32(ys);
  }
  const uint32_t a0 = sh_yp[0][lane], a1 = sh_yp[1][lane], a2 = sh_yp[2][lane], a3 = sh_yp[3][lane], a4 = sh_yp[4][lane];
  const float sa = sh_ysc2[lane];
  const uint32_t b0 = sh_yp[0][32 + lane], b1 = sh_yp[1][32 + lane], b2 = sh_yp[2][32 + lane], b3 = sh_yp[3][32 + lane], b4 = sh_yp[4][32 + lane];
  const float sb = sh_ysc2[32 + lane];
  uint32_t c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u, c4 = 0u;
  float sc_c = 0.0f;
  if (lane < 8) {
    c0 = sh_yp[0][64 + lane]; c1 = sh_yp[1][64 + lane]; c2 = sh_yp[2][64 + lane]; c3 = sh_yp[3][64 + lane]; c4 = sh_yp[4][64 + lane];
    sc_c = sh_ysc2[64 + lane];
  }

  const int total_blks = gridDim.x;
  const int chunk = (V + total_blks - 1) / total_blks;
  const int v0 = blockIdx.x * chunk;
  const int v1 = min(V, v0 + chunk);

  float best_s = -1e30f;
  int   best_v = v0;

  for (int v = v0 + wid; v < v1; v += 4) {
    const uint32_t* wp = w_sign + (size_t)v * 72;
    uint32_t wa = __ldg(&wp[lane]);
    uint32_t wb = __ldg(&wp[32 + lane]);
    int pa = __popc(wa & a0) + (__popc(wa & a1) << 1) + (__popc(wa & a2) << 2)
           + (__popc(wa & a3) << 3) - (__popc(wa & a4) << 4);
    int pb = __popc(wb & b0) + (__popc(wb & b1) << 1) + (__popc(wb & b2) << 2)
           + (__popc(wb & b3) << 3) - (__popc(wb & b4) << 4);
    float acc = fmaf((float)pa, sa, (float)pb * sb);
    if (lane < 8) {
      uint32_t wc = __ldg(&wp[64 + lane]);
      int pc = __popc(wc & c0) + (__popc(wc & c1) << 1) + (__popc(wc & c2) << 2)
             + (__popc(wc & c3) << 3) - (__popc(wc & c4) << 4);
      acc = fmaf((float)pc, sc_c, acc);
    }
    float score = (wsum32(acc) - tot_ysum) * __half2float(__ldg(&w_sc[v]));
    if (lane == 0 && score > best_s) { best_s = score; best_v = v; }
  }

  __shared__ float sm_s[4];
  __shared__ int   sm_v[4];
  if (lane == 0) { sm_s[wid] = best_s; sm_v[wid] = best_v; }
  __syncthreads();
  if (tid == 0) {
    float bs = sm_s[0]; int bv = sm_v[0];
    #pragma unroll
    for (int w = 1; w < 4; ++w) if (sm_s[w] > bs) { bs = sm_s[w]; bv = sm_v[w]; }
    cand_ids[blockIdx.x] = bv;
  }
}

// EXACT GROUP-32 INT4 RE-RANK OVER <= 512 CANDIDATES + STORE DIRECTLY TO draft_ids[step + 1] (~8 us!)
// Grid: (1, 1, 1), Block: (256, 1, 1) -> 8 warps process 288 candidates in 36 iters (~8 us total!)
extern "C" __global__ void inkling2_draft_head_i4_rerank_store(
    const half*     __restrict__ y_f16,       // [2304]
    const uint32_t* __restrict__ w_i4,        // [V, 288]
    const half*     __restrict__ w_i4_sc,     // [V, 72]
    const int32_t*  __restrict__ cand_ids,    // [n_cand]
    int32_t*        __restrict__ draft_ids,   // [8]
    float*          __restrict__ draft_probs, // [8] or nullptr (writes calibrated top-1 softmax prob for adaptive K!)
    int n_cand, int step)
{
  __shared__ float sh_y[2304];
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  for (int i = tid; i < 2304; i += 256) sh_y[i] = __half2float(y_f16[i]);
  __syncthreads();

  float best_s = -1e30f;
  float w_sum  = 0.0f;
  int   best_v = 0;

  for (int ci = wid; ci < n_cand; ci += 8) {
    int v = cand_ids[ci];
    const uint32_t* wp = w_i4 + (size_t)v * 288;
    const half* sp = w_i4_sc + (size_t)v * 72;
    float dot = 0.0f;
    int g_sub = lane >> 2; // 0..7
    int w_sub = lane & 3;  // 0..3 (8 nibbles = 8 dims!)
    #pragma unroll
    for (int gi = 0; gi < 9; ++gi) {
      int g = gi * 8 + g_sub;
      uint32_t pack = __ldg(&wp[g * 4 + w_sub]);
      float sc = __half2float(__ldg(&sp[g]));
      int d0 = g * 32 + w_sub * 8;
      float s = 0.0f;
      #pragma unroll
      for (int b = 0; b < 8; ++b) {
        int q = (int)((pack >> (b * 4)) & 15u) - 8;
        s = fmaf((float)q, sh_y[d0 + b], s);
      }
      dot = fmaf(s, sc, dot);
    }
    dot = wsum32(dot);
    if (lane == 0) {
      float lv = 30.0f * tanhf(dot * (1.0f / 30.0f));
      float mn = fmaxf(best_s, lv);
      w_sum = fmaf(w_sum, expf(best_s - mn), expf(lv - mn));
      if (lv > best_s) { best_s = lv; best_v = v; }
    }
  }

  __shared__ float sm_s[8];
  __shared__ float sm_l[8];
  __shared__ int   sm_v[8];
  if (lane == 0) { sm_s[wid] = best_s; sm_l[wid] = w_sum; sm_v[wid] = best_v; }
  __syncthreads();
  if (tid == 0) {
    float bs = sm_s[0]; int bv = sm_v[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) if (sm_s[w] > bs) { bs = sm_s[w]; bv = sm_v[w]; }
    float tot_l = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot_l = fmaf(sm_l[w], expf(sm_s[w] - bs), tot_l);
    draft_ids[step + 1] = bv;
    if (draft_probs != nullptr) draft_probs[step] = 1.0f / fmaxf(tot_l, 1.0f);
  }
}

// ============================================================================
// 6. DYNAMIC-n_acc COMMIT KERNELS FOR FUSED SINGLE-GRAPH `commit_and_draft`!
//    Reads n_acc = d_state[3] directly from mapped memory (zero extra USB4 sync!)
// ============================================================================

extern "C" __global__ void inkling2_conv_tails_commit_ind(
    half*          __restrict__ tails_f16,
    const half*    __restrict__ hist_f16,
    int n_f16, int C16,
    float*         __restrict__ tails_f32,
    const float*   __restrict__ hist_f32,
    int n_f32, int C32,
    const int32_t* __restrict__ d_state) // n_acc = d_state[3]
{
  const int n_acc = d_state[3];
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

extern "C" __global__ void inkling2_mtp_fuse_committed_head_ind_f32(
    const half*    __restrict__ taps,
    const float*   __restrict__ alpha,
    const float*   __restrict__ nw,
    float*         __restrict__ out,
    const int32_t* __restrict__ d_state, // row_idx = d_state[3] - 1
    int H, float eps)
{
  const int row_idx = d_state[3] - 1;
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

// Dynamic-count SWA KV store (reads n_tok = d_state[3] AND pos0 = d_state[0]!)
// Grid: (ceil(max_n * NKV * 128 / 256), 1, 1), Block: (256, 1, 1)
extern "C" __global__ void inkling2_swa_kv_store_dyn_f16(
    const half*    __restrict__ k_in,
    const half*    __restrict__ v_in,
    half*          __restrict__ k_ring,
    half*          __restrict__ v_ring,
    const int32_t* __restrict__ d_state, // [pos0, ..., ..., n_tok]
    int num_kv_heads, int window)
{
  const int pos0 = d_state[0];
  const int n_tok = d_state[3];
  const int stride = num_kv_heads * 128;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n_tok * stride) return;
  const int m = idx / stride;
  const int off = idx - m * stride;
  const int slot = (pos0 + m) & (window - 1);
  k_ring[(size_t)slot * stride + off] = k_in[idx];
  v_ring[(size_t)slot * stride + off] = v_in[idx];
}

// Dynamic-count Paged H32-LMCubic KV store (reads pos0 = d_state[0], n_tok = d_state[3]!)
// Grid: (NKV=8, max_n, 1), Block: (32, 1, 1) -> skips blockIdx.y >= n_tok!
template <int K_BITS, int V_BITS>
__global__ void inkling2_paged_kv_store_dyn(
    const half*    __restrict__ k_in,
    const half*    __restrict__ v_in,
    uint8_t*       __restrict__ k_pages,
    uint8_t*       __restrict__ v_pages,
    half*          __restrict__ k_sink,
    half*          __restrict__ v_sink,
    half*          __restrict__ k_recent,
    half*          __restrict__ v_recent,
    const int32_t* __restrict__ d_state, // [pos0, ..., ..., n_tok]
    int num_kv_heads, int n_sinks, int recent_ring, float compand_a)
{
  const int kvh = blockIdx.x, m = blockIdx.y, lane = threadIdx.x;
  const int n_tok = d_state[3];
  if (m >= n_tok) return;
  const int pos = d_state[0] + m;
  const int pg = pos >> 5, slot = pos & 31;

  auto quant_store_one = [&](const half* src_vec, uint8_t* pages, half* sink_buf, half* rec_buf, int bits) {
    const half2* sp = reinterpret_cast<const half2*>(src_vec);
    half2 h01 = sp[lane * 2], h23 = sp[lane * 2 + 1];
    float v0 = __half2float(__low2half(h01)), v1 = __half2float(__high2half(h01));
    float v2 = __half2float(__low2half(h23)), v3 = __half2float(__high2half(h23));
    had32_128(v0, v1, v2, v3, lane);

    if (pos < n_sinks && sink_buf != nullptr) {
      half* dp = sink_buf + ((size_t)pos * num_kv_heads + kvh) * 128 + lane * 4;
      dp[0] = __float2half_rn(v0); dp[1] = __float2half_rn(v1);
      dp[2] = __float2half_rn(v2); dp[3] = __float2half_rn(v3);
    }
    if (recent_ring > 0 && rec_buf != nullptr) {
      half* dp = rec_buf + ((size_t)(pos % recent_ring) * num_kv_heads + kvh) * 128 + lane * 4;
      dp[0] = __float2half_rn(v0); dp[1] = __float2half_rn(v1);
      dp[2] = __float2half_rn(v2); dp[3] = __float2half_rn(v3);
    }

    // 4 subgroups of 32 dims: sg = lane >> 3 (0..3), sub_lane = lane & 7 (0..7)
    const int sg = lane >> 3, sl = lane & 7;
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    half h_sc = __float2half_rn(fmaxf(amax, 1e-8f));
    float inv_sc = 1.0f / __half2float(h_sc);

    auto q_scalar = [&](float x, int b) -> uint32_t {
      float u = fmaxf(-1.0f, fminf(1.0f, x * inv_sc));
      if (compand_a > 0.0f) {
        // Newton solve of t*(a + (1-a)*t^2) = u (3 iters -> < 1e-6 error!)
        float t = u;
        float oma = 1.0f - compand_a;
        #pragma unroll
        for (int it = 0; it < 3; ++it) {
          float f = t * (compand_a + oma * t * t) - u;
          float df = compand_a + 3.0f * oma * t * t;
          t -= f / df;
        }
        u = fmaxf(-1.0f, fminf(1.0f, t));
      }
      int levels = 1 << b;
      int qi = __float2int_rd((u + 1.0f) * 0.5f * (float)levels);
      return (uint32_t)max(0, min(levels - 1, qi));
    };

    uint32_t q0 = q_scalar(v0, bits), q1 = q_scalar(v1, bits), q2 = q_scalar(v2, bits), q3 = q_scalar(v3, bits);
    uint8_t* pg_ptr = pages + ((size_t)pg * num_kv_heads + kvh) * ((size_t)32 * 4 * bits * 4 + 32 * 4 * 2);
    const int sg_idx = slot * 4 + sg;
    if (sl == 0) reinterpret_cast<half*>(pg_ptr + 32 * 4 * bits * 4)[sg_idx] = h_sc;

    if (bits == 4) {
      uint32_t p16 = q0 | (q1 << 4) | (q2 << 8) | (q3 << 12);
      uint32_t peer = __shfl_xor_sync(0xffffffffu, p16, 1);
      if ((sl & 1) == 0) reinterpret_cast<uint32_t*>(pg_ptr)[sg_idx * 4 + (sl >> 1)] = p16 | (peer << 16);
    } else if (bits == 2) {
      uint32_t p8 = q0 | (q1 << 2) | (q2 << 4) | (q3 << 6);
      uint32_t p1 = __shfl_xor_sync(0xffffffffu, p8, 1);
      uint32_t p2 = __shfl_xor_sync(0xffffffffu, p8, 2);
      uint32_t p3 = __shfl_xor_sync(0xffffffffu, p8, 3);
      if ((sl & 3) == 0) reinterpret_cast<uint32_t*>(pg_ptr)[sg_idx * 2 + (sl >> 2)] = p8 | (p1 << 8) | (p2 << 16) | (p3 << 24);
    } else if (bits == 3) {
      uint32_t p12 = q0 | (q1 << 3) | (q2 << 6) | (q3 << 9);
      // Gather all 8 sub_lanes' 12-bit packs (96 bits = 3 uint32s) onto sl == 0!
      uint32_t g0 = __shfl_sync(0xffffffffu, p12, sg * 8 + 0);
      uint32_t g1 = __shfl_sync(0xffffffffu, p12, sg * 8 + 1);
      uint32_t g2 = __shfl_sync(0xffffffffu, p12, sg * 8 + 2);
      uint32_t g3 = __shfl_sync(0xffffffffu, p12, sg * 8 + 3);
      uint32_t g4 = __shfl_sync(0xffffffffu, p12, sg * 8 + 4);
      uint32_t g5 = __shfl_sync(0xffffffffu, p12, sg * 8 + 5);
      uint32_t g6 = __shfl_sync(0xffffffffu, p12, sg * 8 + 6);
      uint32_t g7 = __shfl_sync(0xffffffffu, p12, sg * 8 + 7);
      if (sl == 0) {
        uint32_t* dst = reinterpret_cast<uint32_t*>(pg_ptr) + sg_idx * 3;
        dst[0] = g0 | (g1 << 12) | ((g2 & 0xffu) << 24);
        dst[1] = (g2 >> 8) | (g3 << 4) | (g4 << 16) | ((g5 & 0xfu) << 28);
        dst[2] = (g5 >> 4) | (g6 << 8) | (g7 << 20);
      }
    }
  };

  quant_store_one(k_in + ((size_t)m * num_kv_heads + kvh) * 128, k_pages, k_sink, k_recent, K_BITS);
  quant_store_one(v_in + ((size_t)m * num_kv_heads + kvh) * 128, v_pages, v_sink, v_recent, V_BITS);
}

#define INST_KV_DYN(KB, VB) \
  template __global__ void inkling2_paged_kv_store_dyn<KB, VB>( \
    const half*, const half*, uint8_t*, uint8_t*, half*, half*, half*, half*, const int32_t*, int, int, int, float);

INST_KV_DYN(4, 4)
INST_KV_DYN(4, 3)
INST_KV_DYN(3, 2)
INST_KV_DYN(2, 2)

// Dynamic-pos0 MTP draft head_rmsnorm_rope_ind: reads pos0 = d_state[0] + d_state[3] (NEW ctx_len AFTER commit!)
// Used inside fused `commit_and_draft` where d_state[0] = old_pos0 and d_state[3] = n_acc!
// Wait: even simpler, pass a separate `d_state_draft` offset (+16 bytes in mapped memory!) written by host BEFORE launching `commit_and_draft`!
// Host ALREADY knows `old_pos0`, `n_acc`, AND `new_ctx_len = old_pos0 + n_acc` before launching `commit_and_draft`!!
// So `d_state_commit = [old_pos0, new_ctx_len, 0, n_acc]` and `d_state_draft = [new_ctx_len, new_ctx_len, 1, 0]`!
// ZERO device-side state arithmetic needed!
