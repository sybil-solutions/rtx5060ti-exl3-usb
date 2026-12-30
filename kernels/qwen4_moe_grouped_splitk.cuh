#pragma once

#if !defined(USE_ROCM)

#include "../ptx.cuh"
#include "exl3_dq.cuh"
#include "exl3_devctx.cuh"
#include "hadamard_inner.cuh"
#include "exl3_kernel_map.cuh"

// Generalized Qwen4-35B-A3B Grouped Split-K EXL3 MoE Kernel (up to 384 groups of <=16 tokens each!):
// Supports M=1..128 (up to 1024 routed slots across 256 experts, with >16-token experts split into <=16 sub-groups).
// grp_meta layout (MAX_GRPS = 384):
//   [0]            = U (number of active groups, <= 384)
//   [1 .. 384]     = exp_id[g]
//   [385 .. 768]   = off[g] (offset into perm_slots)
//   [769 .. 1152]  = cnt[g] (1..16 tokens in this group)
//   [1153 .. ]     = perm_slots[p] (slot index 0 .. M*top_k - 1)
//
// Also fixes Split-K lock/partial indexing to use g_tile = blockIdx.x (unique per (grp, tile_n))!

static constexpr int QW4_MAX_GRPS = 384;

template <
    int bits,
    bool half_k,
    bool c_fp32,
    int cb,
    int TILESIZE_N,
    int KSTEP,
    int SH_STAGES,
    int THREADS,
    int MIN_BLKS
>
__global__ __launch_bounds__(THREADS, MIN_BLKS)
void qwen4_moe_grouped_splitk_kernel(
    const half* __restrict__ A_base,
    const uint16_t* __restrict__ B_base,
    void* __restrict__ C_base,
    const int32_t* __restrict__ grp_meta,
    const int top_k,
    const int a_per_slot,
    const int size_k,
    const int size_n,
    const uint64_t stride_b_u16,
    int* __restrict__ locks,
    const half* __restrict__ suh_base,
    const half* __restrict__ svh_base
)
{
    const int ntiles_n = size_n / TILESIZE_N;
    const int g_tile = blockIdx.x;
    const int grp = g_tile / ntiles_n;
    if (grp >= grp_meta[0]) return;
    const int exp_id = grp_meta[1 + grp];
    const int g_off  = grp_meta[1 + QW4_MAX_GRPS + grp];
    const int size_m = grp_meta[1 + 2 * QW4_MAX_GRPS + grp];
    const int32_t* __restrict__ g_slots = grp_meta + (1 + 3 * QW4_MAX_GRPS) + g_off;
    const uint16_t* __restrict__ B = B_base + (size_t)exp_id * stride_b_u16;
    const half* __restrict__ suh = suh_base + (size_t)exp_id * size_k;
    const half* __restrict__ svh = svh_base + (size_t)exp_id * size_n;

    static_assert(KSTEP == 4, "requires KSTEP == 4");
    static_assert(SH_STAGES == 2 || SH_STAGES == 3, "supports SH_STAGES 2 or 3");
    static_assert(THREADS == 128 || THREADS == 256, "supports 128 or 256 threads");
    static_assert(TILESIZE_N % 128 == 0, "TILESIZE_N must be multiple of 128");

    constexpr int WARPS = THREADS / 32;
    constexpr int TILEBLOCKS_N = TILESIZE_N / 16;
    constexpr int FRAGS_N_PER_WARP = (2 * TILEBLOCKS_N) / WARPS;
    constexpr int TILE_U16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int TILE_INT4 = TILE_U16 / 8;
    constexpr int ROW_INT4 = TILEBLOCKS_N * TILE_INT4;
    constexpr int STAGE_INT4 = KSTEP * ROW_INT4;
    constexpr int LOAD_B_ITERS = CEIL_DIVIDE(STAGE_INT4, THREADS);

    constexpr int SH_A_BYTES = 2 * 16 * 128 * (int)sizeof(half);
    constexpr int SH_B_BYTES = SH_STAGES * STAGE_INT4 * 16;
    constexpr int EPI_BYTES = 16 * TILESIZE_N * (int)sizeof(float);
    static_assert(
        exl3_splitk_smem_bytes(TILESIZE_N, KSTEP, SH_STAGES, bits, half_k)
            == (SH_A_BYTES + SH_B_BYTES > EPI_BYTES ? SH_A_BYTES + SH_B_BYTES : EPI_BYTES),
        "smem mismatch"
    );

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200)
    constexpr bool USE_H_ACC = true;
#else
    constexpr bool USE_H_ACC = false;
#endif

    extern __shared__ uint8_t smem_raw[];
    half* sh_a_base = reinterpret_cast<half*>(smem_raw);
    int4* sh_b_base = reinterpret_cast<int4*>(smem_raw + SH_A_BYTES);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    const int tile_n = g_tile % ntiles_n;
    const int slice = blockIdx.z;
    const int ksplit = gridDim.z;

    const int kchunks_total = size_k >> 7;
    const int kc0 = (kchunks_total * slice) / ksplit;
    const int kc1 = (kchunks_total * (slice + 1)) / ksplit;
    const int nchunks = kc1 - kc0;
    if (nchunks <= 0) return;

    const int nsteps = nchunks * 2;

    const int blocks_n_full = size_n >> 4;
    const size_t gl_b_stride_k_i4 = (size_t)blocks_n_full * TILE_INT4;
    const int4* gl_b_base = reinterpret_cast<const int4*>(B)
        + (size_t)(kc0 * 8) * gl_b_stride_k_i4
        + (size_t)(tile_n * TILEBLOCKS_N) * TILE_INT4;

    int load_b_gl[LOAD_B_ITERS];
    #pragma unroll
    for (int i = 0; i < LOAD_B_ITERS; ++i)
    {
        int idx = i * THREADS + tid;
        int kt = idx / ROW_INT4;
        int col = idx % ROW_INT4;
        load_b_gl[i] = (int)((size_t)kt * gl_b_stride_k_i4 + col);
    }

    auto load_b_stage = [&] (int step_idx, int stage_slot)
    {
        if (step_idx < nsteps)
        {
            const int4* src = gl_b_base + (size_t)(step_idx * KSTEP) * gl_b_stride_k_i4;
            int4* dst = sh_b_base + stage_slot * STAGE_INT4;
            #pragma unroll
            for (int i = 0; i < LOAD_B_ITERS; ++i)
            {
                int idx = i * THREADS + tid;
                if constexpr (STAGE_INT4 % THREADS == 0)
                    cp_async(dst + idx, src + load_b_gl[i]);
                else if (idx < STAGE_INT4)
                    cp_async(dst + idx, src + load_b_gl[i]);
            }
        }
        cp_async_fence();
    };

    auto load_had_a_chunk = [&] (int kc, int a_buf)
    {
        uint4* sh_a_u4 = reinterpret_cast<uint4*>(sh_a_base + a_buf * (16 * 128));
        const int sub = lane_id >> 4;
        const int col_i4 = lane_id & 15;
        const uint2 h0_ps = had_sylvester_mma_ps_128<true>(lane_id);
        const uint2 h1_ps = had_sylvester_mma_ps_128<false>(lane_id);
        const uint4 suh_v = reinterpret_cast<const uint4*>(suh + kc * 128)[col_i4];
        constexpr float MMA_SCALE = 0.088388347648f * 4.0f;

        #pragma unroll
        for (int r0 = warp_id * 2; r0 < 16; r0 += WARPS * 2)
        {
            if (r0 >= size_m) break;
            const int r = r0 + sub;
            const bool valid = r < size_m;
            int a_row = valid ? (a_per_slot ? g_slots[r] : (g_slots[r] / top_k)) : 0;
            uint4 raw = valid
                ? reinterpret_cast<const uint4*>(A_base + (size_t)a_row * size_k + kc * 128)[col_i4]
                : make_uint4(0u, 0u, 0u, 0u);
            raw = had_mul_u4_h2(raw, suh_v);
            uint4 res = had_mma_128_tile(raw, h0_ps, h1_ps, MMA_SCALE);
            if (valid)
                sh_a_u4[r * 16 + (col_i4 ^ (r & 7))] = res;
        }
    };

    FragC frag_c[FRAGS_N_PER_WARP];
    #pragma unroll
    for (int n = 0; n < FRAGS_N_PER_WARP; ++n) frag_c[n] = {};

    FragC_h frag_c_h[USE_H_ACC ? FRAGS_N_PER_WARP : 1];
    if constexpr (USE_H_ACC)
    {
        #pragma unroll
        for (int n = 0; n < FRAGS_N_PER_WARP; ++n) frag_c_h[n] = {};
    }

    auto fold_h = [&] ()
    {
        if constexpr (USE_H_ACC)
        {
            #pragma unroll
            for (int n = 0; n < FRAGS_N_PER_WARP; ++n)
            {
                float2 f0 = __half22float2(frag_c_h[n][0]);
                float2 f1 = __half22float2(frag_c_h[n][1]);
                frag_c[n][0] += f0.x; frag_c[n][1] += f0.y;
                frag_c[n][2] += f1.x; frag_c[n][3] += f1.y;
                frag_c_h[n] = {};
            }
        }
    };

    const DqLaneMeta<bits, half_k> dq_meta(lane_id);
    const int ld_r = (lane_id & 7) + (((lane_id >> 3) & 1) << 3);
    const int ld_c_bit = lane_id >> 4;
    const int ld_sw = ld_r & 7;
    const int warp_n_tile_base = warp_id * (FRAGS_N_PER_WARP / 2);

    #pragma unroll
    for (int i = 0; i < SH_STAGES - 1; ++i)
        load_b_stage(i, i);

    auto compute_stage = [&] (int stage_slot, int a_buf, int k_half_off)
    {
        const int4* sh_a_i4 = reinterpret_cast<const int4*>(sh_a_base + a_buf * (16 * 128));
        const uint16_t* sh_b_u16 = reinterpret_cast<const uint16_t*>(sh_b_base + stage_slot * STAGE_INT4);

        #pragma unroll
        for (int ks = 0; ks < KSTEP; ++ks)
        {
            int k_tile = k_half_off + ks;
            int col_i4 = (k_tile << 1) | ld_c_bit;
            FragA frag_a;
            ldsm4(frag_a, sh_a_i4 + ld_r * 16 + (col_i4 ^ ld_sw));

            const uint16_t* sh_b_row = sh_b_u16 + (ks * TILEBLOCKS_N + warp_n_tile_base) * TILE_U16;
            #pragma unroll
            for (int n2 = 0; n2 < FRAGS_N_PER_WARP; n2 += 2)
            {
                const uint32_t* shb = reinterpret_cast<const uint32_t*>(sh_b_row + (n2 >> 1) * TILE_U16);
                FragB fb0, fb1;
                dq_dispatch_pre<bits, cb, half_k>(shb, dq_meta, fb0, fb1);
                if constexpr (USE_H_ACC)
                {
                    ptx_mma_m16n8k16(frag_a, fb0, frag_c_h[n2]);
                    ptx_mma_m16n8k16(frag_a, fb1, frag_c_h[n2 + 1]);
                }
                else
                {
                    ptx_mma_m16n8k16(frag_a, fb0, frag_c[n2]);
                    ptx_mma_m16n8k16(frag_a, fb1, frag_c[n2 + 1]);
                }
            }
        }
    };

    int step = 0, b_slot = 0, nxt_slot = (SH_STAGES - 1) % SH_STAGES;
    for (int ci = 0; ci < nchunks; ++ci)
    {
        const int a_buf = ci & 1;
        load_had_a_chunk(kc0 + ci, a_buf);
        cp_async_wait<SH_STAGES - 2>();
        __syncthreads();
        load_b_stage(step + (SH_STAGES - 1), nxt_slot);
        compute_stage(b_slot, a_buf, 0);

        step++;
        if (++b_slot == SH_STAGES) b_slot = 0;
        if (++nxt_slot == SH_STAGES) nxt_slot = 0;

        cp_async_wait<SH_STAGES - 2>();
        __syncthreads();
        load_b_stage(step + (SH_STAGES - 1), nxt_slot);
        compute_stage(b_slot, a_buf, 4);

        step++;
        if (++b_slot == SH_STAGES) b_slot = 0;
        if (++nxt_slot == SH_STAGES) nxt_slot = 0;

        fold_h();
    }

    cp_async_wait<0>();
    __syncthreads();

    float* sh_c = reinterpret_cast<float*>(smem_raw);
    {
        const int r0 = lane_id >> 2;
        const int r1 = r0 + 8;
        const int c = (lane_id & 3) * 2;
        const int n0 = warp_id * FRAGS_N_PER_WARP;
        if (r0 < size_m)
        {
            float* dst = sh_c + r0 * TILESIZE_N + n0 * 8 + c;
            #pragma unroll
            for (int n = 0; n < FRAGS_N_PER_WARP; ++n)
                *reinterpret_cast<float2*>(dst + n * 8) = make_float2(frag_c[n][0], frag_c[n][1]);
        }
        if (r1 < size_m)
        {
            float* dst = sh_c + r1 * TILESIZE_N + n0 * 8 + c;
            #pragma unroll
            for (int n = 0; n < FRAGS_N_PER_WARP; ++n)
                *reinterpret_cast<float2*>(dst + n * 8) = make_float2(frag_c[n][2], frag_c[n][3]);
        }
    }
    __syncthreads();

    if (ksplit > 1)
    {
        __shared__ int is_last_sh;
        const int total_f4 = (size_m * TILESIZE_N) >> 2;
        float4* sh_c4 = reinterpret_cast<float4*>(sh_c);
        float* partials = reinterpret_cast<float*>(locks + 16384);
        // Fixed 16-row stride per (g_tile, slice) -> safe for all size_m in 1..16!
        const size_t slice_stride_f4 = ((size_t)16 * TILESIZE_N) >> 2;
        float4* tile_partials4 = reinterpret_cast<float4*>(partials)
            + (size_t)(g_tile * ksplit) * slice_stride_f4;
        float4* my_slot4 = tile_partials4 + (size_t)slice * slice_stride_f4;

        for (int idx = tid; idx < total_f4; idx += THREADS)
            __stcg(&my_slot4[idx], sh_c4[idx]);

        __threadfence();
        __syncthreads();

        if (tid == 0)
        {
            int done = atomicAdd(&locks[g_tile], 1);
            int last = (done == ksplit - 1) ? 1 : 0;
            if (last) locks[g_tile] = 0;
            is_last_sh = last;
        }
        __syncthreads();
        if (!is_last_sh) return;

        for (int idx = tid; idx < total_f4; idx += THREADS)
        {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int s = 0; s < ksplit; ++s)
            {
                float4 v = (s == slice) ? sh_c4[idx] : __ldcg(&tile_partials4[(size_t)s * slice_stride_f4 + idx]);
                acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
            }
            sh_c4[idx] = acc;
        }
        __syncthreads();
    }

    constexpr int COLS_128 = TILESIZE_N / 128;
    const int col_base = tile_n * TILESIZE_N;
    for (int sh_warp = warp_id; ; sh_warp += WARPS)
    {
        int col = sh_warp % COLS_128;
        int row = sh_warp / COLS_128;
        if (row >= size_m) break;

        const float* had_in = sh_c + row * TILESIZE_N + col * 128;
        const half* post_scale_c = svh + col_base + col * 128;
        const int dst_slot = g_slots[row];
        if constexpr (c_fp32)
        {
            float* had_out = reinterpret_cast<float*>(C_base) + (size_t)dst_slot * size_n + col_base + col * 128;
            had_ff_r_128_inner<false, true>(had_in, had_out, post_scale_c, 0.088388347648f);
        }
        else
        {
            half* had_out = reinterpret_cast<half*>(C_base) + (size_t)dst_slot * size_n + col_base + col * 128;
            had_fh_r_128_inner<false, true>(had_in, had_out, post_scale_c, 0.088388347648f);
        }
    }
}

// Multi-M-tile EXL3 Dense Split-K GEMM for fast M=1..256 prefill (all M-tiles share weights in 32 MB Blackwell L2!)
// Grid: dim3((size_n / TILESIZE_N) * ceil(size_m / 16), 1, ksplit) -> keeps blockIdx.y == 0 ALWAYS because
// ExLlamaV3's had_ff_r_128_inner / had_fh_r_128_inner internally index blockIdx.y!
template <
    int bits,
    bool half_k,
    bool c_fp32,
    int cb,
    int TILESIZE_N,
    int KSTEP,
    int SH_STAGES,
    int THREADS,
    int MIN_BLKS
>
__global__ __launch_bounds__(THREADS, MIN_BLKS)
void qwen4_dense_mtile_splitk_kernel(
    const half* __restrict__ A_base,
    const uint16_t* __restrict__ B,
    void* __restrict__ C_base,
    const int size_m_total,
    const int size_k,
    const int size_n,
    int* __restrict__ locks,
    const half* __restrict__ suh,
    const half* __restrict__ svh
)
{
    const int ntiles_n = size_n / TILESIZE_N;
    const int ntiles_m = (size_m_total + 15) >> 4;
    const int g_tile = blockIdx.x;
    const int tile_n = g_tile / ntiles_m;
    const int tile_m = g_tile % ntiles_m;
    const int m0 = tile_m * 16;
    const int size_m = min(16, size_m_total - m0);
    if (size_m <= 0) return;

    constexpr int WARPS = THREADS / 32;
    constexpr int TILEBLOCKS_N = TILESIZE_N / 16;
    constexpr int FRAGS_N_PER_WARP = (2 * TILEBLOCKS_N) / WARPS;
    constexpr int TILE_U16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int TILE_INT4 = TILE_U16 / 8;
    constexpr int ROW_INT4 = TILEBLOCKS_N * TILE_INT4;
    constexpr int STAGE_INT4 = KSTEP * ROW_INT4;
    constexpr int LOAD_B_ITERS = CEIL_DIVIDE(STAGE_INT4, THREADS);
    constexpr int SH_A_BYTES = 2 * 16 * 128 * (int)sizeof(half);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200)
    constexpr bool USE_H_ACC = true;
#else
    constexpr bool USE_H_ACC = false;
#endif

    extern __shared__ uint8_t smem_raw[];
    half* sh_a_base = reinterpret_cast<half*>(smem_raw);
    int4* sh_b_base = reinterpret_cast<int4*>(smem_raw + SH_A_BYTES);

    const int tid = threadIdx.x, warp_id = tid >> 5, lane_id = tid & 31;
    const int slice = blockIdx.z, ksplit = gridDim.z;
    const int kchunks_total = size_k >> 7;
    const int kc0 = (kchunks_total * slice) / ksplit;
    const int kc1 = (kchunks_total * (slice + 1)) / ksplit;
    const int nchunks = kc1 - kc0;
    if (nchunks <= 0) return;

    const int nsteps = nchunks * 2;
    const int blocks_n_full = size_n >> 4;
    const size_t gl_b_stride_k_i4 = (size_t)blocks_n_full * TILE_INT4;
    const int4* gl_b_base = reinterpret_cast<const int4*>(B)
        + (size_t)(kc0 * 8) * gl_b_stride_k_i4
        + (size_t)(tile_n * TILEBLOCKS_N) * TILE_INT4;

    int load_b_gl[LOAD_B_ITERS];
    #pragma unroll
    for (int i = 0; i < LOAD_B_ITERS; ++i) {
        int idx = i * THREADS + tid;
        load_b_gl[i] = (int)((size_t)(idx / ROW_INT4) * gl_b_stride_k_i4 + (idx % ROW_INT4));
    }
    auto load_b_stage = [&] (int step_idx, int stage_slot) {
        if (step_idx < nsteps) {
            const int4* src = gl_b_base + (size_t)(step_idx * KSTEP) * gl_b_stride_k_i4;
            int4* dst = sh_b_base + stage_slot * STAGE_INT4;
            #pragma unroll
            for (int i = 0; i < LOAD_B_ITERS; ++i) {
                int idx = i * THREADS + tid;
                if constexpr (STAGE_INT4 % THREADS == 0) cp_async(dst + idx, src + load_b_gl[i]);
                else if (idx < STAGE_INT4) cp_async(dst + idx, src + load_b_gl[i]);
            }
        }
        cp_async_fence();
    };

    auto load_had_a_chunk = [&] (int kc, int a_buf) {
        uint4* sh_a_u4 = reinterpret_cast<uint4*>(sh_a_base + a_buf * (16 * 128));
        const int sub = lane_id >> 4, col_i4 = lane_id & 15;
        const uint2 h0_ps = had_sylvester_mma_ps_128<true>(lane_id);
        const uint2 h1_ps = had_sylvester_mma_ps_128<false>(lane_id);
        const uint4 suh_v = reinterpret_cast<const uint4*>(suh + kc * 128)[col_i4];
        constexpr float MMA_SCALE = 0.088388347648f * 4.0f;
        #pragma unroll
        for (int r0 = warp_id * 2; r0 < 16; r0 += WARPS * 2) {
            if (r0 >= size_m) break;
            const int r = r0 + sub;
            const bool valid = r < size_m;
            uint4 raw = valid
                ? reinterpret_cast<const uint4*>(A_base + (size_t)(m0 + r) * size_k + kc * 128)[col_i4]
                : make_uint4(0u, 0u, 0u, 0u);
            raw = had_mul_u4_h2(raw, suh_v);
            uint4 res = had_mma_128_tile(raw, h0_ps, h1_ps, MMA_SCALE);
            if (valid) sh_a_u4[r * 16 + (col_i4 ^ (r & 7))] = res;
        }
    };

    FragC frag_c[FRAGS_N_PER_WARP];
    #pragma unroll
    for (int n = 0; n < FRAGS_N_PER_WARP; ++n) frag_c[n] = {};
    FragC_h frag_c_h[USE_H_ACC ? FRAGS_N_PER_WARP : 1];
    if constexpr (USE_H_ACC) {
        #pragma unroll
        for (int n = 0; n < FRAGS_N_PER_WARP; ++n) frag_c_h[n] = {};
    }
    auto fold_h = [&] () {
        if constexpr (USE_H_ACC) {
            #pragma unroll
            for (int n = 0; n < FRAGS_N_PER_WARP; ++n) {
                float2 f0 = __half22float2(frag_c_h[n][0]), f1 = __half22float2(frag_c_h[n][1]);
                frag_c[n][0] += f0.x; frag_c[n][1] += f0.y;
                frag_c[n][2] += f1.x; frag_c[n][3] += f1.y;
                frag_c_h[n] = {};
            }
        }
    };

    const DqLaneMeta<bits, half_k> dq_meta(lane_id);
    const int ld_r = (lane_id & 7) + (((lane_id >> 3) & 1) << 3);
    const int ld_c_bit = lane_id >> 4, ld_sw = ld_r & 7;
    const int warp_n_tile_base = warp_id * (FRAGS_N_PER_WARP / 2);

    #pragma unroll
    for (int i = 0; i < SH_STAGES - 1; ++i) load_b_stage(i, i);

    auto compute_stage = [&] (int stage_slot, int a_buf, int k_half_off) {
        const int4* sh_a_i4 = reinterpret_cast<const int4*>(sh_a_base + a_buf * (16 * 128));
        const uint16_t* sh_b_u16 = reinterpret_cast<const uint16_t*>(sh_b_base + stage_slot * STAGE_INT4);
        #pragma unroll
        for (int ks = 0; ks < KSTEP; ++ks) {
            int col_i4 = ((k_half_off + ks) << 1) | ld_c_bit;
            FragA frag_a;
            ldsm4(frag_a, sh_a_i4 + ld_r * 16 + (col_i4 ^ ld_sw));
            const uint16_t* sh_b_row = sh_b_u16 + (ks * TILEBLOCKS_N + warp_n_tile_base) * TILE_U16;
            #pragma unroll
            for (int n2 = 0; n2 < FRAGS_N_PER_WARP; n2 += 2) {
                const uint32_t* shb = reinterpret_cast<const uint32_t*>(sh_b_row + (n2 >> 1) * TILE_U16);
                FragB fb0, fb1;
                dq_dispatch_pre<bits, cb, half_k>(shb, dq_meta, fb0, fb1);
                if constexpr (USE_H_ACC) {
                    ptx_mma_m16n8k16(frag_a, fb0, frag_c_h[n2]);
                    ptx_mma_m16n8k16(frag_a, fb1, frag_c_h[n2 + 1]);
                } else {
                    ptx_mma_m16n8k16(frag_a, fb0, frag_c[n2]);
                    ptx_mma_m16n8k16(frag_a, fb1, frag_c[n2 + 1]);
                }
            }
        }
    };

    int step = 0, b_slot = 0, nxt_slot = (SH_STAGES - 1) % SH_STAGES;
    for (int ci = 0; ci < nchunks; ++ci) {
        const int a_buf = ci & 1;
        load_had_a_chunk(kc0 + ci, a_buf);
        cp_async_wait<SH_STAGES - 2>();
        __syncthreads();
        load_b_stage(step + (SH_STAGES - 1), nxt_slot);
        compute_stage(b_slot, a_buf, 0);
        step++; if (++b_slot == SH_STAGES) b_slot = 0; if (++nxt_slot == SH_STAGES) nxt_slot = 0;
        cp_async_wait<SH_STAGES - 2>();
        __syncthreads();
        load_b_stage(step + (SH_STAGES - 1), nxt_slot);
        compute_stage(b_slot, a_buf, 4);
        step++; if (++b_slot == SH_STAGES) b_slot = 0; if (++nxt_slot == SH_STAGES) nxt_slot = 0;
        fold_h();
    }
    cp_async_wait<0>();
    __syncthreads();

    float* sh_c = reinterpret_cast<float*>(smem_raw);
    {
        const int r0 = lane_id >> 2, r1 = r0 + 8, c = (lane_id & 3) * 2;
        const int n0 = warp_id * FRAGS_N_PER_WARP;
        if (r0 < size_m) {
            float* dst = sh_c + r0 * TILESIZE_N + n0 * 8 + c;
            #pragma unroll
            for (int n = 0; n < FRAGS_N_PER_WARP; ++n)
                *reinterpret_cast<float2*>(dst + n * 8) = make_float2(frag_c[n][0], frag_c[n][1]);
        }
        if (r1 < size_m) {
            float* dst = sh_c + r1 * TILESIZE_N + n0 * 8 + c;
            #pragma unroll
            for (int n = 0; n < FRAGS_N_PER_WARP; ++n)
                *reinterpret_cast<float2*>(dst + n * 8) = make_float2(frag_c[n][2], frag_c[n][3]);
        }
    }
    __syncthreads();

    if (ksplit > 1) {
        __shared__ int is_last_sh;
        const int total_f4 = (size_m * TILESIZE_N) >> 2;
        float4* sh_c4 = reinterpret_cast<float4*>(sh_c);
        float* partials = reinterpret_cast<float*>(locks + 16384);
        const size_t slice_stride_f4 = ((size_t)16 * TILESIZE_N) >> 2;
        float4* tile_partials4 = reinterpret_cast<float4*>(partials) + (size_t)(g_tile * ksplit) * slice_stride_f4;
        float4* my_slot4 = tile_partials4 + (size_t)slice * slice_stride_f4;
        for (int idx = tid; idx < total_f4; idx += THREADS) __stcg(&my_slot4[idx], sh_c4[idx]);
        __threadfence(); __syncthreads();
        if (tid == 0) {
            int done = atomicAdd(&locks[g_tile], 1);
            int last = (done == ksplit - 1) ? 1 : 0;
            if (last) locks[g_tile] = 0;
            is_last_sh = last;
        }
        __syncthreads();
        if (!is_last_sh) return;
        for (int idx = tid; idx < total_f4; idx += THREADS) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int s = 0; s < ksplit; ++s) {
                float4 v = (s == slice) ? sh_c4[idx] : __ldcg(&tile_partials4[(size_t)s * slice_stride_f4 + idx]);
                acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
            }
            sh_c4[idx] = acc;
        }
        __syncthreads();
    }

    constexpr int COLS_128 = TILESIZE_N / 128;
    const int col_base = tile_n * TILESIZE_N;
    for (int sh_warp = warp_id; ; sh_warp += WARPS) {
        int col = sh_warp % COLS_128, row = sh_warp / COLS_128;
        if (row >= size_m) break;
        const float* had_in = sh_c + row * TILESIZE_N + col * 128;
        const half* post_scale_c = svh + col_base + col * 128;
        if constexpr (c_fp32) {
            float* had_out = reinterpret_cast<float*>(C_base) + (size_t)(m0 + row) * size_n + col_base + col * 128;
            had_ff_r_128_inner<false, true>(had_in, had_out, post_scale_c, 0.088388347648f);
        } else {
            half* had_out = reinterpret_cast<half*>(C_base) + (size_t)(m0 + row) * size_n + col_base + col * 128;
            had_fh_r_128_inner<false, true>(had_in, had_out, post_scale_c, 0.088388347648f);
        }
    }
}

// High-Throughput M_TILE=64 EXL3 Dense Prefill Kernel (THREADS=256, TILESIZE_N=128, 4x weight & dequant reuse!)
// Grid: dim3((size_n / 128) * ceil(size_m / 64), 1, 1), Block: (256, 1, 1) -> keeps blockIdx.y == 0 ALWAYS!
// SMEM: 64*128*2 (16 KB) + SH_STAGES * 4 * 8 * TILE_INT4 * 16 (= 30 KB for 7-bit SH_STAGES=2!)
template <
    int bits,
    bool half_k,
    bool c_fp32,
    int cb,
    int SH_STAGES,
    int MIN_BLKS
>
__global__ __launch_bounds__(256, MIN_BLKS)
void qwen4_dense_m64_kernel(
    const half* __restrict__ A_base,
    const uint16_t* __restrict__ B,
    void* __restrict__ C_base,
    const int size_m_total,
    const int size_k,
    const int size_n,
    const half* __restrict__ suh,
    const half* __restrict__ svh
)
{
    constexpr int TILESIZE_N = 128;
    constexpr int KSTEP = 4;
    constexpr int THREADS = 256;
    constexpr int WARPS = 8;
    constexpr int TILEBLOCKS_N = 8; // 128 / 16 -> 1 N-block (2 frags) per warp!
    constexpr int TILE_U16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int TILE_INT4 = TILE_U16 / 8;
    constexpr int ROW_INT4 = TILEBLOCKS_N * TILE_INT4;
    constexpr int STAGE_INT4 = KSTEP * ROW_INT4;
    constexpr int LOAD_B_ITERS = CEIL_DIVIDE(STAGE_INT4, THREADS);
    constexpr int SH_A_BYTES = 64 * 128 * (int)sizeof(half); // 16,384 B

    const int ntiles_m = (size_m_total + 63) >> 6;
    const int g_tile = blockIdx.x;
    const int tile_n = g_tile / ntiles_m;
    const int tile_m = g_tile % ntiles_m;
    const int m0 = tile_m * 64;
    const int size_m = min(64, size_m_total - m0);
    if (size_m <= 0) return;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200)
    constexpr bool USE_H_ACC = true;
#else
    constexpr bool USE_H_ACC = false;
#endif

    extern __shared__ uint8_t smem_raw[];
    half* sh_a_base = reinterpret_cast<half*>(smem_raw);
    int4* sh_b_base = reinterpret_cast<int4*>(smem_raw + SH_A_BYTES);

    const int tid = threadIdx.x, warp_id = tid >> 5, lane_id = tid & 31;
    const int nchunks = size_k >> 7;
    const int nsteps = nchunks * 2;
    const int blocks_n_full = size_n >> 4;
    const size_t gl_b_stride_k_i4 = (size_t)blocks_n_full * TILE_INT4;
    const int4* gl_b_base = reinterpret_cast<const int4*>(B)
        + (size_t)(tile_n * TILEBLOCKS_N) * TILE_INT4;

    int load_b_gl[LOAD_B_ITERS];
    #pragma unroll
    for (int i = 0; i < LOAD_B_ITERS; ++i) {
        int idx = i * THREADS + tid;
        load_b_gl[i] = (int)((size_t)(idx / ROW_INT4) * gl_b_stride_k_i4 + (idx % ROW_INT4));
    }
    auto load_b_stage = [&] (int step_idx, int stage_slot) {
        if (step_idx < nsteps) {
            const int4* src = gl_b_base + (size_t)(step_idx * KSTEP) * gl_b_stride_k_i4;
            int4* dst = sh_b_base + stage_slot * STAGE_INT4;
            #pragma unroll
            for (int i = 0; i < LOAD_B_ITERS; ++i) {
                int idx = i * THREADS + tid;
                if constexpr (STAGE_INT4 % THREADS == 0) cp_async(dst + idx, src + load_b_gl[i]);
                else if (idx < STAGE_INT4) cp_async(dst + idx, src + load_b_gl[i]);
            }
        }
        cp_async_fence();
    };

    auto load_had_a_chunk = [&] (int kc) {
        uint4* sh_a_u4 = reinterpret_cast<uint4*>(sh_a_base);
        const int sub = lane_id >> 4, col_i4 = lane_id & 15;
        const uint2 h0_ps = had_sylvester_mma_ps_128<true>(lane_id);
        const uint2 h1_ps = had_sylvester_mma_ps_128<false>(lane_id);
        const uint4 suh_v = reinterpret_cast<const uint4*>(suh + kc * 128)[col_i4];
        constexpr float MMA_SCALE = 0.088388347648f * 4.0f;
        #pragma unroll
        for (int r0 = warp_id * 2; r0 < 64; r0 += WARPS * 2) {
            if (r0 >= size_m) break;
            const int r = r0 + sub;
            const bool valid = r < size_m;
            uint4 raw = valid
                ? reinterpret_cast<const uint4*>(A_base + (size_t)(m0 + r) * size_k + kc * 128)[col_i4]
                : make_uint4(0u, 0u, 0u, 0u);
            raw = had_mul_u4_h2(raw, suh_v);
            uint4 res = had_mma_128_tile(raw, h0_ps, h1_ps, MMA_SCALE);
            if (valid) sh_a_u4[r * 16 + (col_i4 ^ (r & 7))] = res;
        }
    };

    FragC frag_c[4][2];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) { frag_c[mi][0] = {}; frag_c[mi][1] = {}; }
    FragC_h frag_c_h[USE_H_ACC ? 4 : 1][2];
    if constexpr (USE_H_ACC) {
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) { frag_c_h[mi][0] = {}; frag_c_h[mi][1] = {}; }
    }
    auto fold_h = [&] () {
        if constexpr (USE_H_ACC) {
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                #pragma unroll
                for (int n = 0; n < 2; ++n) {
                    float2 f0 = __half22float2(frag_c_h[mi][n][0]);
                    float2 f1 = __half22float2(frag_c_h[mi][n][1]);
                    frag_c[mi][n][0] += f0.x; frag_c[mi][n][1] += f0.y;
                    frag_c[mi][n][2] += f1.x; frag_c[mi][n][3] += f1.y;
                    frag_c_h[mi][n] = {};
                }
            }
        }
    };

    const DqLaneMeta<bits, half_k> dq_meta(lane_id);
    const int ld_r = (lane_id & 7) + (((lane_id >> 3) & 1) << 3);
    const int ld_c_bit = lane_id >> 4, ld_sw = ld_r & 7;

    #pragma unroll
    for (int i = 0; i < SH_STAGES - 1; ++i) load_b_stage(i, i);

    auto compute_stage = [&] (int stage_slot, int k_half_off) {
        const int4* sh_a_i4 = reinterpret_cast<const int4*>(sh_a_base);
        const uint16_t* sh_b_u16 = reinterpret_cast<const uint16_t*>(sh_b_base + stage_slot * STAGE_INT4);
        #pragma unroll
        for (int ks = 0; ks < KSTEP; ++ks) {
            int col_i4 = ((k_half_off + ks) << 1) | ld_c_bit;
            const uint32_t* shb = reinterpret_cast<const uint32_t*>(sh_b_u16 + (ks * TILEBLOCKS_N + warp_id) * TILE_U16);
            FragB fb0, fb1;
            dq_dispatch_pre<bits, cb, half_k>(shb, dq_meta, fb0, fb1);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                if (mi * 16 >= size_m) break;
                FragA frag_a;
                ldsm4(frag_a, sh_a_i4 + (mi * 16 + ld_r) * 16 + (col_i4 ^ ld_sw));
                if constexpr (USE_H_ACC) {
                    ptx_mma_m16n8k16(frag_a, fb0, frag_c_h[mi][0]);
                    ptx_mma_m16n8k16(frag_a, fb1, frag_c_h[mi][1]);
                } else {
                    ptx_mma_m16n8k16(frag_a, fb0, frag_c[mi][0]);
                    ptx_mma_m16n8k16(frag_a, fb1, frag_c[mi][1]);
                }
            }
        }
    };

    int step = 0, b_slot = 0, nxt_slot = (SH_STAGES - 1) % SH_STAGES;
    for (int ci = 0; ci < nchunks; ++ci) {
        if (ci > 0) __syncthreads();
        load_had_a_chunk(ci);
        cp_async_wait<SH_STAGES - 2>();
        __syncthreads();
        load_b_stage(step + (SH_STAGES - 1), nxt_slot);
        compute_stage(b_slot, 0);
        step++; if (++b_slot == SH_STAGES) b_slot = 0; if (++nxt_slot == SH_STAGES) nxt_slot = 0;
        cp_async_wait<SH_STAGES - 2>();
        __syncthreads();
        load_b_stage(step + (SH_STAGES - 1), nxt_slot);
        compute_stage(b_slot, 4);
        step++; if (++b_slot == SH_STAGES) b_slot = 0; if (++nxt_slot == SH_STAGES) nxt_slot = 0;
        fold_h();
    }
    cp_async_wait<0>();
    __syncthreads();

    float* sh_c = reinterpret_cast<float*>(smem_raw);
    const int r0 = lane_id >> 2, r1 = r0 + 8, c = (lane_id & 3) * 2;
    const int col_base = tile_n * 128;
    const half* post_scale_c = svh + col_base;
    for (int mi = 0; mi < 4; ++mi) {
        const int sub_m = min(16, size_m - mi * 16);
        if (sub_m <= 0) break;
        if (mi > 0) __syncthreads();
        if (r0 < sub_m) {
            float* dst = sh_c + r0 * 128 + warp_id * 16 + c;
            *reinterpret_cast<float2*>(dst)     = make_float2(frag_c[mi][0][0], frag_c[mi][0][1]);
            *reinterpret_cast<float2*>(dst + 8) = make_float2(frag_c[mi][1][0], frag_c[mi][1][1]);
        }
        if (r1 < sub_m) {
            float* dst = sh_c + r1 * 128 + warp_id * 16 + c;
            *reinterpret_cast<float2*>(dst)     = make_float2(frag_c[mi][0][2], frag_c[mi][0][3]);
            *reinterpret_cast<float2*>(dst + 8) = make_float2(frag_c[mi][1][2], frag_c[mi][1][3]);
        }
        __syncthreads();
        for (int row = warp_id; row < sub_m; row += WARPS) {
            const float* had_in = sh_c + row * 128;
            if constexpr (c_fp32) {
                float* had_out = reinterpret_cast<float*>(C_base) + (size_t)(m0 + mi * 16 + row) * size_n + col_base;
                had_ff_r_128_inner<false, true>(had_in, had_out, post_scale_c, 0.088388347648f);
            } else {
                half* had_out = reinterpret_cast<half*>(C_base) + (size_t)(m0 + mi * 16 + row) * size_n + col_base;
                had_fh_r_128_inner<false, true>(had_in, had_out, post_scale_c, 0.088388347648f);
            }
        }
    }
}

#endif
