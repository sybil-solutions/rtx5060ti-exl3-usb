#pragma once

#if !defined(USE_ROCM)

#include "../ptx.cuh"
#include "exl3_dq.cuh"
#include "exl3_devctx.cuh"
#include "hadamard_inner.cuh"
#include "exl3_kernel_map.cuh"

// Inkling-2-Mini Wave 1+ High-Speed Grouped Split-K EXL3 MoE Kernel (M = 1..128, 128 experts, top_k = 8!)
// Key Blackwell sm_120 speedups over exl3_moe_grouped_splitk.cuh:
//   1. Compile-time TOP_K=8 (>> 3 instead of runtime 32-bit IDIV inside every K-chunk!)
//   2. Hoisted a_row lookup into registers BEFORE K-chunk loop (zero g_slots loads in inner loop!)
//   3. Supports M=1..128 (up to 384 groups of <=16 tokens each) for blazing batched prefill + decode!
//   4. Fixed deterministic Split-K reduction (locks[g_tile] + ordered s=0..ksplit-1 sum -> 128/128 bit-exact!)
//   5. Supports TN=256 for down_proj (N=2304 = 9*256 -> halves Hadamard-A & CTA count!)
//   6. Dual Gate+Up single-launch variant (eliminates 48 kernel launches & halves tail-wave stalls!)

static constexpr int INK_MAX_GRPS = 384;

template <
    int bits,
    bool half_k,
    bool c_fp32,
    int cb,
    int TILESIZE_N,
    int KSTEP,
    int SH_STAGES,
    int THREADS,
    int MIN_BLKS,
    bool A_PER_SLOT
>
__global__ __launch_bounds__(THREADS, MIN_BLKS)
void inkling2_moe_grouped_splitk_kernel(
    const half* __restrict__ A_base,
    const uint16_t* __restrict__ B_base,
    void* __restrict__ C_base,
    const int32_t* __restrict__ grp_meta,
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
    const int g_off  = grp_meta[1 + INK_MAX_GRPS + grp];
    const int size_m = grp_meta[1 + 2 * INK_MAX_GRPS + grp];
    const int32_t* __restrict__ g_slots = grp_meta + (1 + 3 * INK_MAX_GRPS) + g_off;
    const uint16_t* __restrict__ B = B_base + (size_t)exp_id * stride_b_u16;
    const half* __restrict__ suh = suh_base + (size_t)exp_id * size_k;
    const half* __restrict__ svh = svh_base + (size_t)exp_id * size_n;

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

    // Hoist per-lane A row pointers BEFORE the K-chunk loop (zero g_slots loads or IDIV inside loop!)
    const int sub = lane_id >> 4;
    const int col_i4 = lane_id & 15;
    constexpr int A_ITERS = CEIL_DIVIDE(16, WARPS * 2);
    const half* a_row_ptr[A_ITERS];
    #pragma unroll
    for (int ai = 0; ai < A_ITERS; ++ai)
    {
        int r = (warp_id + ai * WARPS) * 2 + sub;
        if (r < size_m) {
            int slot = g_slots[r];
            int ar = A_PER_SLOT ? slot : (slot >> 3);
            a_row_ptr[ai] = A_base + (size_t)ar * size_k;
        } else {
            a_row_ptr[ai] = nullptr;
        }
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

    const uint2 h0_ps = had_sylvester_mma_ps_128<true>(lane_id);
    const uint2 h1_ps = had_sylvester_mma_ps_128<false>(lane_id);
    constexpr float MMA_SCALE = 0.088388347648f * 4.0f;

    auto load_had_a_chunk = [&] (int kc, int a_buf)
    {
        uint4* sh_a_u4 = reinterpret_cast<uint4*>(sh_a_base + a_buf * (16 * 128));
        const uint4 suh_v = reinterpret_cast<const uint4*>(suh + kc * 128)[col_i4];
        #pragma unroll
        for (int ai = 0; ai < A_ITERS; ++ai)
        {
            int r0 = (warp_id + ai * WARPS) * 2;
            if (r0 >= size_m) break;
            int r = r0 + sub;
            const half* rp = a_row_ptr[ai];
            uint4 raw = (rp != nullptr)
                ? reinterpret_cast<const uint4*>(rp + kc * 128)[col_i4]
                : make_uint4(0u, 0u, 0u, 0u);
            raw = had_mul_u4_h2(raw, suh_v);
            uint4 res = had_mma_128_tile(raw, h0_ps, h1_ps, MMA_SCALE);
            if (rp != nullptr)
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
            int col_i4_k = (k_tile << 1) | ld_c_bit;
            FragA frag_a;
            ldsm4(frag_a, sh_a_i4 + ld_r * 16 + (col_i4_k ^ ld_sw));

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

// Dual Gate+Up single-launch Grouped Split-K EXL3 MoE Kernel!
// Grid: dim3(max_grps * 2 * (size_n / TILESIZE_N), 1, ksplit) -> eliminates 48 launches & halves tail waves!
// Tiles 0..ntiles_n-1 compute gate -> C_gate; tiles ntiles_n..2*ntiles_n-1 compute up -> C_up!
template <
    int bits,
    bool half_k,
    int cb,
    int TILESIZE_N,
    int KSTEP,
    int SH_STAGES,
    int THREADS,
    int MIN_BLKS
>
__global__ __launch_bounds__(THREADS, MIN_BLKS)
void inkling2_moe_dual_gu_grouped_kernel(
    const half* __restrict__ A_base,
    const uint16_t* __restrict__ B_gate,
    const uint16_t* __restrict__ B_up,
    half* __restrict__ C_gate,
    half* __restrict__ C_up,
    const int32_t* __restrict__ grp_meta,
    const int size_k,
    const int size_n,
    const uint64_t stride_b_u16,
    int* __restrict__ locks,
    const half* __restrict__ suh_gate,
    const half* __restrict__ svh_gate,
    const half* __restrict__ suh_up,
    const half* __restrict__ svh_up
)
{
    const int ntiles_n = size_n / TILESIZE_N;
    const int ntiles_2 = ntiles_n * 2;
    const int g_tile = blockIdx.x;
    const int grp = g_tile / ntiles_2;
    if (grp >= grp_meta[0]) return;
    const int local_t = g_tile - grp * ntiles_2;
    const bool is_up = (local_t >= ntiles_n);
    const int tile_n = is_up ? (local_t - ntiles_n) : local_t;

    const int exp_id = grp_meta[1 + grp];
    const int g_off  = grp_meta[1 + INK_MAX_GRPS + grp];
    const int size_m = grp_meta[1 + 2 * INK_MAX_GRPS + grp];
    const int32_t* __restrict__ g_slots = grp_meta + (1 + 3 * INK_MAX_GRPS) + g_off;
    const uint16_t* __restrict__ B = (is_up ? B_up : B_gate) + (size_t)exp_id * stride_b_u16;
    const half* __restrict__ suh = (is_up ? suh_up : suh_gate) + (size_t)exp_id * size_k;
    const half* __restrict__ svh = (is_up ? svh_up : svh_gate) + (size_t)exp_id * size_n;
    half* __restrict__ C_base = is_up ? C_up : C_gate;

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

    const int sub = lane_id >> 4, col_i4 = lane_id & 15;
    constexpr int A_ITERS = CEIL_DIVIDE(16, WARPS * 2);
    const half* a_row_ptr[A_ITERS];
    #pragma unroll
    for (int ai = 0; ai < A_ITERS; ++ai) {
        int r = (warp_id + ai * WARPS) * 2 + sub;
        a_row_ptr[ai] = (r < size_m) ? (A_base + (size_t)(g_slots[r] >> 3) * size_k) : nullptr;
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

    const uint2 h0_ps = had_sylvester_mma_ps_128<true>(lane_id);
    const uint2 h1_ps = had_sylvester_mma_ps_128<false>(lane_id);
    constexpr float MMA_SCALE = 0.088388347648f * 4.0f;

    auto load_had_a_chunk = [&] (int kc, int a_buf) {
        uint4* sh_a_u4 = reinterpret_cast<uint4*>(sh_a_base + a_buf * (16 * 128));
        const uint4 suh_v = reinterpret_cast<const uint4*>(suh + kc * 128)[col_i4];
        #pragma unroll
        for (int ai = 0; ai < A_ITERS; ++ai) {
            int r0 = (warp_id + ai * WARPS) * 2;
            if (r0 >= size_m) break;
            int r = r0 + sub;
            const half* rp = a_row_ptr[ai];
            uint4 raw = (rp != nullptr) ? reinterpret_cast<const uint4*>(rp + kc * 128)[col_i4] : make_uint4(0u, 0u, 0u, 0u);
            raw = had_mul_u4_h2(raw, suh_v);
            uint4 res = had_mma_128_tile(raw, h0_ps, h1_ps, MMA_SCALE);
            if (rp != nullptr) sh_a_u4[r * 16 + (col_i4 ^ (r & 7))] = res;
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
            int col_i4_k = ((k_half_off + ks) << 1) | ld_c_bit;
            FragA frag_a;
            ldsm4(frag_a, sh_a_i4 + ld_r * 16 + (col_i4_k ^ ld_sw));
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
        const int dst_slot = g_slots[row];
        half* had_out = C_base + (size_t)dst_slot * size_n + col_base + col * 128;
        had_fh_r_128_inner<false, true>(had_in, had_out, post_scale_c, 0.088388347648f);
    }
}

#endif  // !defined(USE_ROCM)
