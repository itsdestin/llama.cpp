// RDNA3.5 (gfx1151) F16-WMMA GEMM for quantized weights at prefill batch sizes.
//
// Two clean, unified kernels sharing the verified weight decoders in mmid-wmma-decode.cuh:
//  1) Dense 2D-blocked WMMA (dense_wmma_kernel):
//     - 256x128 (WM=4, WN=2, 4x4=16 WMMAs/wave/k16) for M >= 256 (or paired gate+up+GLU with BM_OUT=128)
//     - 128x128 (WM=4, WN=2, 2x4=8  WMMAs/wave/k16) for narrower M (or paired gate+up+GLU with BM_OUT=64)
//     - Swizzled LDS for decoded A fragments (weights) and B fragments (activations), K_STAGE = 32
//       (24 KB LDS for 256x128 -> 2 workgroups/SIMD = 4/WGP), plus double-buffered register prefetch.
//     - Optional DIRECT_F32 mode: loads F32 activations directly and converts to F16 on the fly into
//       LDS, skipping the separate F32->F16 global conversion pass when row-block reuse is small
//       (e.g. hc_down M=320, K=8192 where conversion costs ~40 ms/pass).
//     - Grouped raster order (4096-token groups) for L2 reuse of activations on tall M.
//  2) Routed MUL_MAT_ID WMMA (mmid_wmma_kernel):
//     - 128-token expert buckets (128x128 plain / 64x128 paired gate+up+GLU), register-decoded weights,
//       LDS-staged activations and coalesced LDS-transposed epilogue.
//
// Both kernels support Q4_K, Q5_K, Q6_K, Q8_0, Q4_0, Q5_1, and NVFP4 (with per-expert/per-tensor scales).
// Attribution: F16-WMMA weight-dequant structure and grouped raster order inspired by Gufo
// (MIT License, Copyright (c) 2026 gufo contributors).

#include "mmid-wmma.cuh"
#include "mmid.cuh"
#include "convert.cuh"
#include "unary.cuh"
#include "fusion.cuh"

#if defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "mmid-wmma-decode.cuh"

namespace {

// ---- Shared helpers ----

static int wmma_type_id(ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q4_K:  return MMID_Q4_K;
        case GGML_TYPE_Q5_K:  return MMID_Q5_K;
        case GGML_TYPE_Q6_K:  return MMID_Q6_K;
        case GGML_TYPE_Q8_0:  return MMID_Q8_0;
        case GGML_TYPE_Q4_0:  return MMID_Q4_0;
        case GGML_TYPE_Q5_1:  return MMID_Q5_1;
        case GGML_TYPE_NVFP4: return MMID_NVFP4;
        default:              return 0;
    }
}

#if defined(AMD_WMMA_256B_AVAILABLE)

typedef float v8f __attribute__((ext_vector_type(8)));

// =================================================================================================
// 1. Dense 2D-blocked F16-WMMA kernel
//    WM=4 row waves x WN=2 token waves = 8 waves (256 threads).
//    Each stage processes K_STAGE = 32 elements (one K32 block: two k16 halves, kh = 0 and kh = 1).
//    Total physical weight rows per block = BM_PHYS:
//      - Plain mode  (PAIRED=false): BM_PHYS = BM_OUT (256 or 128).
//      - Paired mode (PAIRED=true):  BM_PHYS = 2 * BM_OUT (256 = 128 gate + 128 up, or 128 = 64 + 64).
//        Row r in [0, BM_OUT) is gate; row BM_OUT + r is up. Every wave computes both gate[m] and
//        up[m] for its row tiles, then applies the GLU in the epilogue.
//
//    LDS layout per K32 stage (reused by epilogue):
//      s_a: [2][BM_PHYS][2] uint4  (kh=0..1, row=0..BM_PHYS-1, half-of-16=0..1; 16 halves = 2 uint4)
//           XOR swizzle: slot = (kh * BM_PHYS + row) * 2 + (h ^ (row & 1))
//           Wait: consecutive lanes 0..15 read rows 0..15 with same h -> bank = (row * 8 + h*4) % 32
//           stride between rows is 8 dwords (32 bytes), so row 0 and row 4 hit the same bank!
//           Better: pad row stride to 18 halves (9 dwords -> gcd(9, 32) = 1: ZERO bank conflicts for
//           all 16 rows reading h=0 or h=1!).
//           Wait: 18 halves = 36 bytes (not 16-byte aligned). Instead use 2 uint4 + 1 uint2? No, keep
//           16-byte alignment by laying out [kh][h][row] of uint4 with stride BM_PHYS + 1!
//           Let's verify bank conflicts of [kh][h][row] (uint4):
//             Lane l in 0..15 reads s_a[(kh*2 + h) * A_STRIDE + (row_base + l)].
//             Consecutive lanes read consecutive uint4 (stride 4 dwords = 16 bytes) -> 0 conflicts on
//             both ds_read_b128 (4 cycles, 32 banks / 4 = 8 lanes/cycle -> 2 bank phases, 0 conflict)
//             AND on write when 256 threads write consecutive rows!
//             Memory footprint: 4 * (256 + 1) * 16 B = 16,448 B for A, 4 * (128 + 1) * 16 B = 8,256 B for B.
//             Total = 24,704 B (~24.1 KB) -> 2 workgroups/SIMD (4/WGP) on RDNA3.5 (64 KB LDS/WGP)!
// =================================================================================================

constexpr int DENSE_BN = 128;

struct dense_wmma_args {
    const char * x;          // up (or only) weights
    const char * x_gate;     // gate weights (paired mode only)
    const void * y;          // half* (when !DIRECT_F32) or float* (when DIRECT_F32), [N, K] contiguous
    float *      dst;        // [N, M] contiguous
    int64_t      K, M, N;
    size_t       nb01;       // weight row stride in bytes
    int64_t      stride_dst; // dst row stride in floats (nb1 / 4)
    const float * x_scale;
    const float * gate_scale;
    ggml_glu_op  glu_op;
    float        glu_limit;
};

// Grouped raster over (row_tiles, tok_tiles): sweeps all row tiles within 4096-token groups so
// activations stay hot in L2/MALL across row tiles.
__device__ __forceinline__ void dense_raster_tile(int & row_tile, int & tok_tile) {
    constexpr int GROUP_TILES = 4096 / DENSE_BN; // 32 token tiles = 4096 tokens
    const int n_row_tiles = gridDim.x;
    const int n_tok_tiles = gridDim.y;
    const int linear      = blockIdx.y * n_row_tiles + blockIdx.x;
    const int per_group   = GROUP_TILES * n_row_tiles;
    const int group       = linear / per_group;
    const int tok_first   = group * GROUP_TILES;
    const int group_w     = min(GROUP_TILES, n_tok_tiles - tok_first);
    const int rem         = linear - group * per_group;
    tok_tile = tok_first + (rem % group_w);
    row_tile = rem / group_w;
}

// Convert 8 floats (two float4 loads) -> one uint4 holding 8 halfs.
__device__ __forceinline__ uint4 load_f32x8_as_f16(const float * p) {
    const float4 v0 = *(const float4 *) (p);
    const float4 v1 = *(const float4 *) (p + 4);
    const half2 h0 = __floats2half2_rn(v0.x, v0.y);
    const half2 h1 = __floats2half2_rn(v0.z, v0.w);
    const half2 h2 = __floats2half2_rn(v1.x, v1.y);
    const half2 h3 = __floats2half2_rn(v1.z, v1.w);
    uint4 r;
    r.x = __builtin_bit_cast(uint32_t, h0);
    r.y = __builtin_bit_cast(uint32_t, h1);
    r.z = __builtin_bit_cast(uint32_t, h2);
    r.w = __builtin_bit_cast(uint32_t, h3);
    return r;
}

// BM_OUT: output rows per block (256 or 128 plain; 128 or 64 paired).
// PAIRED: when true, computes GLU(gate @ y, up @ y) using 2*BM_OUT weight rows per block.
// DIRECT_F32: when true, reads y as float* and converts to F16 on the fly into LDS.
template <int TYPE, int BM_OUT, bool PAIRED, bool DIRECT_F32>
__global__ void __launch_bounds__(256) dense_wmma_kernel(const dense_wmma_args a) {
    using W = mmid_wq<TYPE>;
    constexpr float OUT_SCALE = mmid_out_scale<W>::v;

    constexpr int WM = 4;
    constexpr int WN = 2;
    static_assert(WM * WN == 8, "256 threads = 8 waves");
    constexpr int BM_PHYS = PAIRED ? 2 * BM_OUT : BM_OUT;
    static_assert(BM_PHYS == 128 || BM_PHYS == 256, "BM_PHYS must be 128 or 256");

    constexpr int W_MT = BM_OUT / (16 * WM); // output 16-row tiles per wave: 4 (256 plain), 2 (128 plain / 128 paired), 1 (64 paired)
    constexpr int W_NT = DENSE_BN / (16 * WN); // 4 token 16-tiles per wave (64 tokens/wave)
    constexpr int A_STRIDE = BM_PHYS + 1;
    constexpr int B_STRIDE = DENSE_BN + 1;

    // Stage LDS: 4 planes of A [kh][h][row] + 4 planes of B [kh][h][tok] (each entry = uint4 = 8 halves).
    constexpr int A_U4   = 4 * A_STRIDE;
    constexpr int B_U4   = 4 * B_STRIDE;
    // Epilogue LDS: 8 waves x 16 tokens x (16*W_MT + 4) floats -> fits comfortably inside stage LDS.
    // Wait: for W_MT=4, 16 * (64 + 4) = 1088 floats/wave -> 8 * 1088 = 8704 floats = 34.8 KB > 24.7 KB!
    // Instead transpose one 16-row tile at a time per wave: 8 waves x 16 tokens x 20 floats = 10 KB < 16 KB!
    constexpr int EPI_STRIDE = 20; // 16 floats + 4 padding floats (16-byte aligned, bank-conflict-free)
    constexpr int EPI_U4     = 8 * 16 * EPI_STRIDE / 4; // 640 uint4 = 10,240 B
    constexpr int STAGE_U4   = A_U4 + B_U4;
    constexpr int LDS_U4     = STAGE_U4 > EPI_U4 ? STAGE_U4 : EPI_U4;

    __shared__ uint4 s_lds[LDS_U4];
    uint4 * s_a = s_lds;
    uint4 * s_b = s_lds + A_U4;

    int row_tile, tok_tile;
    dense_raster_tile(row_tile, tok_tile);
    const int r_block = __builtin_amdgcn_readfirstlane(row_tile * BM_OUT);
    const int t_block = __builtin_amdgcn_readfirstlane(tok_tile * DENSE_BN);
    const int ntok    = __builtin_amdgcn_readfirstlane(min(DENSE_BN, (int) (a.N - t_block)));
    if (ntok <= 0) {
        return;
    }

    const int tid      = threadIdx.x;
    const int wave     = tid >> 5;
    const int lane     = tid & 31;
    const int m16      = lane & 15;
    const int half_id  = lane >> 4;
    const int wave_row = wave / WN; // 0..3
    const int wave_tok = wave % WN; // 0..1

    // Weight loader assignment:
    //   BM_PHYS == 256: thread tid owns 1 weight row (row_local = tid)
    //   BM_PHYS == 128: threads 0..127 load row_local = tid (threads 128..255 do not load weights)
    // For PAIRED: row_local < BM_OUT loads from x_gate[r_block + row_local],
    //             row_local >= BM_OUT loads from x[r_block + (row_local - BM_OUT)].
    const bool w_active = (BM_PHYS == 256) || (tid < 128);
    const int  w_local  = (BM_PHYS == 256) ? tid : (tid & 127);
    const bool w_is_gate = PAIRED && (w_local < BM_OUT);
    const int  w_out_row = r_block + (PAIRED && w_local >= BM_OUT ? w_local - BM_OUT : w_local);
    const int  w_clamped = min(w_out_row, (int) a.M - 1);
    const char * xw = (w_is_gate ? a.x_gate : a.x) + (size_t) w_clamped * a.nb01;

    // Activation loader assignment for K_STAGE = 32:
    //   128 tokens x 4 chunks (8 halves each) = 512 chunks -> 2 chunks per thread.
    //   chunk = tid + i * 256 -> tok = chunk >> 2 (0..127), sub = chunk & 3 (0..3).
    //   sub encodes kh = sub >> 1 (0..1), h = sub & 1 (0..1).
    int64_t b_off[2];
    int     b_slot[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int chunk = tid + i * 256;
        const int t     = chunk >> 2;
        const int sub   = chunk & 3;
        b_off[i]  = (t < ntok) ? ((int64_t) (t_block + t) * a.K + sub * 8) : -1;
        b_slot[i] = sub * B_STRIDE + t;
    }

    // Accumulators:
    //   Plain:  acc[W_MT][W_NT]
    //   Paired: acc_g[W_MT][W_NT] and acc_u[W_MT][W_NT] (W_MT is 2 for BM_OUT=128 or 1 for BM_OUT=64,
    //           so total accumulators <= 16 v8f = 128 VGPRs, identical to 256x128 plain!).
    v8f acc_u[W_MT][W_NT];
    v8f acc_g[PAIRED ? W_MT : 1][PAIRED ? W_NT : 1];
#pragma unroll
    for (int im = 0; im < W_MT; ++im) {
#pragma unroll
        for (int in = 0; in < W_NT; ++in) {
            acc_u[im][in] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
            if constexpr (PAIRED) {
                acc_g[im][in] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
            }
        }
    }

    // Per-wave LDS base offsets for reading A and B fragments.
    const int a_row_base_u = (PAIRED ? BM_OUT : 0) + wave_row * (W_MT * 16) + m16;
    const int a_row_base_g = wave_row * (W_MT * 16) + m16;
    const int b_tok_base   = wave_tok * (W_NT * 16) + m16;

    const int ns = (int) (a.K / 64); // each decoder stage s covers 64 K = two K32 LDS stages (kb = 0, 1)
    typename W::raw raw0{}, raw1{};
    W wq;

    // Fetch helper for a K32 activation slice at K offset k_off.
    auto fetch_act = [&](int k_off, uint4 (&dst_b)[2]) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (b_off[i] >= 0) {
                if constexpr (DIRECT_F32) {
                    dst_b[i] = load_f32x8_as_f16((const float *) a.y + b_off[i] + k_off);
                } else {
                    dst_b[i] = *(const uint4 *) ((const half *) a.y + b_off[i] + k_off);
                }
            } else {
                dst_b[i] = make_uint4(0, 0, 0, 0);
            }
        }
    };

    // Write decoded weights (lo=k0..15, hi=k16..31) and prefetched activations into LDS,
    // then issue the next global prefetches and execute all WMMAs for this K32 slice.
    auto run_k32 = [&](const mmid_v16h & w_lo, const mmid_v16h & w_hi, uint4 (&b_buf)[2],
                       bool do_fetch_act, int next_k_off,
                       bool do_fetch_w, int next_s, const typename W::raw & cur_w, typename W::raw & nxt_w) {
        if (w_active) {
            uint4 u[4];
            __builtin_memcpy(&u[0], &w_lo, 32);
            __builtin_memcpy(&u[2], &w_hi, 32);
            s_a[0 * A_STRIDE + w_local] = u[0];
            s_a[1 * A_STRIDE + w_local] = u[1];
            s_a[2 * A_STRIDE + w_local] = u[2];
            s_a[3 * A_STRIDE + w_local] = u[3];
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            s_b[b_slot[i]] = b_buf[i];
        }
        __syncthreads();

        // Issue next K32 global fetches before the WMMA burst so memory latency hides behind compute.
        if (do_fetch_w && w_active) {
            wq.load(xw, next_s, cur_w, nxt_w);
        }
        if (do_fetch_act) {
            fetch_act(next_k_off, b_buf);
        }
        __builtin_amdgcn_sched_barrier(0);

#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            // Process B in groups of 2 token tiles (16 VGPRs) to keep peak VGPRs <= 256 across all
            // quant formats (including Q6_K/Q5_K) without scratch spilling.
#pragma unroll
            for (int in0 = 0; in0 < W_NT; in0 += 2) {
                mmid_v16h bf0, bf1;
                {
                    uint4 u[2];
                    const int c0 = b_tok_base + (in0 + 0) * 16;
                    u[0] = s_b[(kh * 2 + 0) * B_STRIDE + c0];
                    u[1] = s_b[(kh * 2 + 1) * B_STRIDE + c0];
                    __builtin_memcpy(&bf0, u, 32);
                    const int c1 = b_tok_base + (in0 + 1) * 16;
                    u[0] = s_b[(kh * 2 + 0) * B_STRIDE + c1];
                    u[1] = s_b[(kh * 2 + 1) * B_STRIDE + c1];
                    __builtin_memcpy(&bf1, u, 32);
                }
#pragma unroll
                for (int im = 0; im < W_MT; ++im) {
                    mmid_v16h af;
                    uint4 u[2];
                    const int row = a_row_base_u + im * 16;
                    u[0] = s_a[(kh * 2 + 0) * A_STRIDE + row];
                    u[1] = s_a[(kh * 2 + 1) * A_STRIDE + row];
                    __builtin_memcpy(&af, u, 32);
                    acc_u[im][in0 + 0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf0, acc_u[im][in0 + 0]);
                    acc_u[im][in0 + 1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf1, acc_u[im][in0 + 1]);
                    if constexpr (PAIRED) {
                        const int row_g = a_row_base_g + im * 16;
                        u[0] = s_a[(kh * 2 + 0) * A_STRIDE + row_g];
                        u[1] = s_a[(kh * 2 + 1) * A_STRIDE + row_g];
                        __builtin_memcpy(&af, u, 32);
                        acc_g[im][in0 + 0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf0, acc_g[im][in0 + 0]);
                        acc_g[im][in0 + 1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf1, acc_g[im][in0 + 1]);
                    }
                }
            }
        }
        __syncthreads();
    };

    // Prologue: prefetch s=0 weights and k=0 activations.
    uint4 b_buf[2];
    if (w_active) {
        wq.load(xw, 0, raw0, raw0);
    }
    fetch_act(0, b_buf);

    auto run_stage64 = [&](const int s, typename W::raw & cur, typename W::raw & nxt) {
        const bool has_next_s = (s + 1 < ns);
        // kb = 0 (K = 64*s .. 64*s + 31): prefetch activations for kb = 1; keep current weights.
        mmid_v16h lo0, hi0;
        if (w_active) { wq.decode(cur, s, 0, lo0, hi0); }
        run_k32(lo0, hi0, b_buf,
                /*do_fetch_act=*/true, s * 64 + 32,
                /*do_fetch_w=*/false, 0, cur, nxt);

        // kb = 1 (K = 64*s + 32 .. 64*s + 63): prefetch weights + activations for s + 1.
        mmid_v16h lo1, hi1;
        if (w_active) { wq.decode(cur, s, 1, lo1, hi1); }
        run_k32(lo1, hi1, b_buf,
                /*do_fetch_act=*/has_next_s, (s + 1) * 64,
                /*do_fetch_w=*/has_next_s, s + 1, cur, nxt);
    };

    for (int s = 0; s < ns; s += 2) {
        run_stage64(s, raw0, raw1);
        if (s + 1 < ns) {
            run_stage64(s + 1, raw1, raw0);
        }
    }

    // ---- Coalesced epilogue ----
    // Each wave transposes one 16x16 tile at a time in its private 16x20 LDS slab (no cross-wave sync needed).
    const float f_up   = OUT_SCALE * (a.x_scale ? a.x_scale[0] : 1.0f);
    const float f_gate = OUT_SCALE * (a.gate_scale ? a.gate_scale[0] : 1.0f);
    float * wave_epi = (float *) s_lds + wave * (16 * EPI_STRIDE);
    const bool vec_ok = (a.M & 3) == 0 && (a.stride_dst & 3) == 0 && (((uintptr_t) a.dst) & 15) == 0;

    // 32 lanes store 16 tokens x 16 rows: lane p writes token (p >> 1), rows (p & 1) * 8 .. +7 (two float4).
    const int tok_l = lane >> 1;
    const int row_l = (lane & 1) * 8;

#pragma unroll
    for (int im = 0; im < W_MT; ++im) {
        const int r0 = r_block + (wave_row * W_MT + im) * 16;
#pragma unroll
        for (int in = 0; in < W_NT; ++in) {
            const int t0 = t_block + (wave_tok * W_NT + in) * 16;
            if (t0 >= (int) a.N) {
                continue;
            }
            if constexpr (PAIRED) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float val = ggml_cuda_op_glu_single(
                        a.glu_op, acc_g[im][in][i] * f_gate, acc_u[im][in][i] * f_up, a.glu_limit);
                    wave_epi[m16 * EPI_STRIDE + 2 * i + half_id] = val;
                }
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    wave_epi[m16 * EPI_STRIDE + 2 * i + half_id] = acc_u[im][in][i] * f_up;
                }
            }
            __builtin_amdgcn_wave_barrier();

            const int tok = t0 + tok_l;
            if (tok < (int) a.N) {
                const float * src = wave_epi + tok_l * EPI_STRIDE + row_l;
                if (vec_ok && r0 + row_l + 8 <= (int) a.M) {
                    float4 * dst4 = (float4 *) (a.dst + (int64_t) tok * a.stride_dst + r0 + row_l);
                    dst4[0] = *(const float4 *) (src);
                    dst4[1] = *(const float4 *) (src + 4);
                } else {
                    float * dst1 = a.dst + (int64_t) tok * a.stride_dst + r0 + row_l;
#pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        if (r0 + row_l + q < (int) a.M) {
                            dst1[q] = src[q];
                        }
                    }
                }
            }
            __builtin_amdgcn_wave_barrier();
        }
    }
}

template <int TYPE, bool PAIRED, bool DIRECT_F32>
static void launch_dense_impl(const dense_wmma_args & a, cudaStream_t stream) {
    // Use the wider 256-physical-row tile whenever M fills at least 2 tiles (or M >= 256 plain / M >= 128 paired),
    // otherwise use the 128-physical-row tile for better CU occupancy on narrow outputs (e.g. M=64..192).
    const int n_tok_tiles = (int) ((a.N + DENSE_BN - 1) / DENSE_BN);
    if constexpr (PAIRED) {
        if (a.M >= 256) {
            constexpr int BM = 128;
            dense_wmma_kernel<TYPE, BM, true, DIRECT_F32><<<dim3((a.M + BM - 1) / BM, n_tok_tiles), 256, 0, stream>>>(a);
        } else {
            constexpr int BM = 64;
            dense_wmma_kernel<TYPE, BM, true, DIRECT_F32><<<dim3((a.M + BM - 1) / BM, n_tok_tiles), 256, 0, stream>>>(a);
        }
    } else {
        if (a.M >= 256) {
            constexpr int BM = 256;
            dense_wmma_kernel<TYPE, BM, false, DIRECT_F32><<<dim3((a.M + BM - 1) / BM, n_tok_tiles), 256, 0, stream>>>(a);
        } else {
            constexpr int BM = 128;
            dense_wmma_kernel<TYPE, BM, false, DIRECT_F32><<<dim3((a.M + BM - 1) / BM, n_tok_tiles), 256, 0, stream>>>(a);
        }
    }
}

template <int TYPE>
static void launch_dense(const dense_wmma_args & a, bool paired, bool direct_f32, cudaStream_t stream) {
    if (paired) {
        if (direct_f32) { launch_dense_impl<TYPE, true,  true >(a, stream); }
        else            { launch_dense_impl<TYPE, true,  false>(a, stream); }
    } else {
        if (direct_f32) { launch_dense_impl<TYPE, false, true >(a, stream); }
        else            { launch_dense_impl<TYPE, false, false>(a, stream); }
    }
}

// =================================================================================================
// 2. Routed MUL_MAT_ID F16-WMMA kernel
//    Clean port without F16-in-F32 type-punning (out16 removed), with sched_barrier for clean
//    prefetch/WMMA overlap.
// =================================================================================================

constexpr int MMID_BN         = 128;
constexpr int MMID_NT         = MMID_BN / 16;
constexpr int MMID_ACT_STRIDE = MMID_BN + 1;

struct mmid_wmma_args {
    const char * x;
    const char * x_gate;
    const half * y;
    const int32_t * ids_src1;
    const int32_t * ids_dst;
    const ggml_cuda_mm_id_tile_spec * tile_spec;
    float * dst;
    int64_t K, M;
    size_t nb01, nb02;
    int64_t stride_col_dst;
    const float * x_scale;
    const float * gate_scale;
    ggml_glu_op glu_op;
    float glu_limit;
};

template <int TYPE, bool PAIRED>
__global__ void __launch_bounds__(256) mmid_wmma_kernel(const mmid_wmma_args a) {
    using W = mmid_wq<TYPE>;
    constexpr float OUT_SCALE = mmid_out_scale<W>::v;
    constexpr int ROWS = PAIRED ? 64 : 128;
    constexpr int RPW  = PAIRED ? 8  : 16;

    const ggml_cuda_mm_id_tile_spec ts = a.tile_spec[blockIdx.y];
    const int ntok = __builtin_amdgcn_readfirstlane(ts.col_high - ts.col_low);
    if (ntok <= 0) {
        return;
    }
    const int col_low = __builtin_amdgcn_readfirstlane(ts.col_low);
    const int expert  = __builtin_amdgcn_readfirstlane(ts.expert);
    const int live    = min(MMID_NT, (ntok + 15) / 16);

    constexpr int EPI_TOK    = 32;
    constexpr int EPI_STRIDE = ROWS + 4;
    constexpr int EPI_UINT4  = PAIRED ? 0 : EPI_TOK * EPI_STRIDE / 4;
    constexpr int ACT_UINT4  = 8 * MMID_ACT_STRIDE;
    __shared__ uint4 s_lds[ACT_UINT4 > EPI_UINT4 ? ACT_UINT4 : EPI_UINT4];
    uint4 * s_act = s_lds;

    const int tid     = threadIdx.x;
    const int wave    = tid >> 5;
    const int lane    = tid & 31;
    const int m16     = lane & 15;
    const int half_id = lane >> 4;
    const int row0    = blockIdx.x * ROWS + wave * RPW;
    const int row     = row0 + (PAIRED ? (m16 & 7) : m16);
    const bool row_live = row < a.M;
    const char * xw = (PAIRED && m16 < 8 ? a.x_gate : a.x)
        + (size_t) expert * a.nb02
        + (size_t) (row_live ? row : a.M - 1) * a.nb01;

    int64_t a_off[4];
    int     a_slot[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int chunk = tid + i * 256;
        const int t     = chunk >> 3;
        const int sub   = chunk & 7;
        a_off[i]  = t < ntok ? (int64_t) a.ids_src1[col_low + t] * a.K + sub * 8 : -1;
        a_slot[i] = sub * MMID_ACT_STRIDE + t;
    }
    uint4 a_data[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        a_data[i] = make_uint4(0, 0, 0, 0);
    }

    v8f acc[MMID_NT];
#pragma unroll
    for (int j = 0; j < MMID_NT; ++j) {
        acc[j] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
    }

    const int ns = (int) (a.K / 64);
    typename W::raw raw0{}, raw1{};
    W wq;
    wq.load(xw, 0, raw0, raw0);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (a_off[i] >= 0) {
            a_data[i] = *(const uint4 *) (a.y + a_off[i]);
        }
    }

    auto stage = [&](const int s, typename W::raw & cur, typename W::raw & nxt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            s_act[a_slot[i]] = a_data[i];
        }
        __syncthreads();
        if (s + 1 < ns) {
            wq.load(xw, s + 1, cur, nxt);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (a_off[i] >= 0) {
                    a_data[i] = *(const uint4 *) (a.y + a_off[i] + (s + 1) * 64);
                }
            }
        }
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
            mmid_v16h lo, hi;
            wq.decode(cur, s, kb, lo, hi);
#pragma unroll
            for (int j = 0; j < MMID_NT; ++j) {
                asm volatile("" ::: "memory");
                if (j >= live) {
                    continue;
                }
                const uint4 * frag = s_act + (kb * 4) * MMID_ACT_STRIDE + j * 16 + m16;
                uint4 b[4];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    b[q] = frag[q * MMID_ACT_STRIDE];
                }
                mmid_v16h b_lo, b_hi;
                __builtin_memcpy(&b_lo, &b[0], 32);
                __builtin_memcpy(&b_hi, &b[2], 32);
                acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(lo, b_lo, acc[j]);
                acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(hi, b_hi, acc[j]);
            }
        }
        __syncthreads();
    };

    for (int s = 0; s < ns; s += 2) {
        stage(s, raw0, raw1);
        if (s + 1 < ns) {
            stage(s + 1, raw1, raw0);
        }
    }

    const float f_up   = OUT_SCALE * (a.x_scale ? a.x_scale[expert] : 1.0f);
    const float f_gate = OUT_SCALE * (a.gate_scale ? a.gate_scale[expert] : 1.0f);

    if constexpr (PAIRED) {
#pragma unroll
        for (int j = 0; j < MMID_NT; ++j) {
            if (j >= live) {
                continue;
            }
            const int t = j * 16 + m16;
            if (t >= ntok) {
                continue;
            }
            float * out = a.dst + (int64_t) a.ids_dst[col_low + t] * a.stride_col_dst;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = row0 + 2 * i + half_id;
                if (r >= a.M) {
                    continue;
                }
                out[r] = ggml_cuda_op_glu_single(a.glu_op, acc[j][i] * f_gate, acc[j][i + 4] * f_up, a.glu_limit);
            }
        }
        return;
    }

    float * s_out = (float *) s_lds;
    constexpr int CHUNKS = ROWS / 4;
    const bool vec_ok = (a.M & 3) == 0 && (a.stride_col_dst & 3) == 0 && (((uintptr_t) a.dst) & 15) == 0;
#pragma unroll
    for (int part = 0; part < MMID_BN / EPI_TOK; ++part) {
        if (part * (EPI_TOK / 16) >= live) {
            break;
        }
        __syncthreads();
#pragma unroll
        for (int jj = 0; jj < EPI_TOK / 16; ++jj) {
            const int j = part * (EPI_TOK / 16) + jj;
            if (j >= live) {
                continue;
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                s_out[(jj * 16 + m16) * EPI_STRIDE + wave * RPW + 2 * i + half_id] = acc[j][i] * f_up;
            }
        }
        __syncthreads();
#pragma unroll
        for (int unit = 0; unit < EPI_TOK * CHUNKS / 256; ++unit) {
            const int flat = unit * 256 + tid;
            const int tr   = flat / CHUNKS;
            const int c    = flat % CHUNKS;
            const int t    = part * EPI_TOK + tr;
            const int r    = blockIdx.x * ROWS + c * 4;
            if (t >= ntok || r >= a.M) {
                continue;
            }
            float * out = a.dst + (int64_t) a.ids_dst[col_low + t] * a.stride_col_dst + r;
            const float * src = s_out + tr * EPI_STRIDE + c * 4;
            if (vec_ok) {
                *(float4 *) out = *(const float4 *) src;
            } else {
                for (int e = 0; e < 4 && r + e < a.M; ++e) {
                    out[e] = src[e];
                }
            }
        }
    }
}

template <int TYPE>
static void launch_mmid(const mmid_wmma_args & a, bool paired, int ntj, cudaStream_t stream) {
    if (paired) {
        mmid_wmma_kernel<TYPE, true ><<<dim3((a.M + 63) / 64, ntj), 256, 0, stream>>>(a);
    } else {
        mmid_wmma_kernel<TYPE, false><<<dim3((a.M + 127) / 128, ntj), 256, 0, stream>>>(a);
    }
}

#endif // defined(AMD_WMMA_256B_AVAILABLE)

} // namespace

bool ggml_cuda_mul_mat_id_wmma(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
#if defined(AMD_WMMA_256B_AVAILABLE)
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (!GGML_CUDA_CC_IS_RDNA3_5(cc)) {
        return false;
    }
    static const int disabled = [] { const char * s = getenv("GGML_CUDA_MMID_WMMA"); return s && atoi(s) == 0 ? 1 : 0; }();
    if (disabled) {
        return false;
    }

    GGML_TENSOR_BINARY_OP_LOCALS;
    const int type = wmma_type_id(src0->type);
    const ggml_tensor * gate = fusion ? fusion->gate : nullptr;
    const int64_t n_expert_used = ids->ne[0];
    if (!type || src1->type != GGML_TYPE_F32 || ne13 != 1 || ne00 % 64 != 0 || ne02 > 0xFFFF || ids->type != GGML_TYPE_I32 ||
        ids->nb[0] != sizeof(int32_t) || nb00 != ggml_type_size(src0->type) ||
        nb10 != sizeof(float) || nb11 != ne10*sizeof(float) || nb12 != ne11*nb11 ||
        nb1 != ne0*sizeof(float) || nb2 != ne1*nb1 || ne1 != n_expert_used || (ne11 != 1 && ne11 != n_expert_used)) {
        return false;
    }
    if (fusion && (fusion->x_bias || fusion->gate_bias || (gate && (gate->type != src0->type || !ggml_are_same_shape(gate, src0) ||
            !ggml_are_same_stride(gate, src0))) || (!gate && !fusion->x_scale))) {
        return false;
    }
    for (const ggml_tensor * sc : { fusion ? fusion->x_scale : nullptr, fusion ? fusion->gate_scale : nullptr }) {
        if (sc && (src0->type != GGML_TYPE_NVFP4 || sc->type != GGML_TYPE_F32 || !ggml_is_contiguous(sc) || ggml_nelements(sc) != ne02)) {
            return false;
        }
    }
    if (fusion && gate && !fusion->x_scale != !fusion->gate_scale) {
        return false;
    }
    // Needs >= 8 tokens per expert on average so 128-token expert tiles amortize weight decode.
    if (ne12 * n_expert_used < 8 * ne02) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    const int64_t ne_get_rows = ne12 * n_expert_used;
    const int64_t s1 = nb1 / sizeof(float);
    const int64_t s2 = nb2 / sizeof(float);
    const int ntj = (int) ((ne_get_rows + MMID_BN - 1) / MMID_BN + ne02);

    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), ne_get_rows);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), ne_get_rows + MMID_BN);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool(), ntj);
    ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), tile_spec.get(),
        ne02, ne12, n_expert_used, ne11, MMID_BN, ids->nb[1] / sizeof(int32_t), nb12 / nb11, /*write_inverse =*/ false,
        (float *) dst->data, ne0, s1, s2, stream);
    CUDA_CHECK(cudaGetLastError());

    ggml_cuda_pool_alloc<half> y16(ctx.pool(), ne10 * ne11 * ne12);
    ggml_get_to_fp16_cuda(GGML_TYPE_F32)(src1->data, y16.get(), ne10 * ne11 * ne12, stream);
    CUDA_CHECK(cudaGetLastError());

    mmid_wmma_args a = {};
    a.x              = (const char *) src0->data;
    a.x_gate         = gate ? (const char *) gate->data : nullptr;
    a.y              = y16.get();
    a.ids_src1       = ids_src1.get();
    a.ids_dst        = ids_dst.get();
    a.tile_spec      = tile_spec.get();
    a.dst            = (float *) dst->data;
    a.K              = ne00;
    a.M              = ne01;
    a.nb01           = nb01;
    a.nb02           = nb02;
    a.stride_col_dst = s1;
    a.x_scale        = fusion && fusion->x_scale ? (const float *) fusion->x_scale->data : nullptr;
    a.gate_scale     = fusion && fusion->gate_scale ? (const float *) fusion->gate_scale->data : nullptr;
    a.glu_op         = fusion ? fusion->glu_op : GGML_GLU_OP_SWIGLU;
    a.glu_limit      = fusion ? fusion->glu_limit : 0.0f;

    switch (type) {
        case MMID_Q4_K:  launch_mmid<MMID_Q4_K>(a, gate != nullptr, ntj, stream); break;
        case MMID_Q5_K:  launch_mmid<MMID_Q5_K>(a, gate != nullptr, ntj, stream); break;
        case MMID_Q6_K:  launch_mmid<MMID_Q6_K>(a, gate != nullptr, ntj, stream); break;
        case MMID_Q8_0:  launch_mmid<MMID_Q8_0>(a, gate != nullptr, ntj, stream); break;
        case MMID_Q4_0:  launch_mmid<MMID_Q4_0>(a, gate != nullptr, ntj, stream); break;
        case MMID_Q5_1:  launch_mmid<MMID_Q5_1>(a, gate != nullptr, ntj, stream); break;
        case MMID_NVFP4: launch_mmid<MMID_NVFP4>(a, gate != nullptr, ntj, stream); break;
        default: return false;
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
#else
    GGML_UNUSED(ctx); GGML_UNUSED(src0); GGML_UNUSED(src1); GGML_UNUSED(ids); GGML_UNUSED(dst); GGML_UNUSED(fusion);
    return false;
#endif
}

bool ggml_cuda_mul_mat_wmma(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
#if defined(AMD_WMMA_256B_AVAILABLE)
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (!GGML_CUDA_CC_IS_RDNA3_5(cc)) {
        return false;
    }
    static const int disabled = [] { const char * s = getenv("GGML_CUDA_DENSE_WMMA"); return s && atoi(s) == 0 ? 1 : 0; }();
    if (disabled) {
        return false;
    }

    GGML_TENSOR_BINARY_OP_LOCALS;
    const int type = wmma_type_id(src0->type);
    const ggml_tensor * gate = fusion ? fusion->gate : nullptr;
    if (!type || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        ne02 != 1 || ne03 != 1 || ne12 != 1 || ne13 != 1 ||
        ne00 % 64 != 0 || nb00 != ggml_type_size(src0->type) ||
        nb10 != sizeof(float) || nb11 != ne10 * sizeof(float) ||
        nb1 != ne0 * sizeof(float) || ne11 < 64) {
        return false;
    }
    if (fusion && (fusion->x_bias || fusion->gate_bias || (gate && (gate->type != src0->type ||
            !ggml_are_same_shape(gate, src0) || !ggml_are_same_stride(gate, src0))))) {
        return false;
    }
    // NVFP4 requires its per-tensor scale; other formats carry no external scale.
    const ggml_tensor * x_scale    = fusion ? fusion->x_scale    : ggml_get_src_scale(dst, 0);
    const ggml_tensor * gate_scale = fusion ? fusion->gate_scale : nullptr;
    if (src0->type == GGML_TYPE_NVFP4) {
        if (!x_scale || x_scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(x_scale) || ggml_nelements(x_scale) != 1) {
            return false;
        }
        if (gate && (!gate_scale || gate_scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(gate_scale) || ggml_nelements(gate_scale) != 1)) {
            return false;
        }
    } else if (x_scale || gate_scale) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    const bool paired = gate != nullptr;
    const int bm_out  = paired ? (ne01 >= 256 ? 128 : 64) : (ne01 >= 256 ? 256 : 128);
    const int n_row_tiles = (int) ((ne01 + bm_out - 1) / bm_out);

    // WHY direct_f32: converting src1 [N, K] from F32 to F16 in a separate kernel writes 2*N*K bytes and
    // reads 4*N*K bytes globally. When there are <= 4 row tiles (e.g. hc_down M=320, K=8192 -> 2 tiles;
    // shared-expert paired gate+up M=512 -> 4 tiles), reading F32 directly inside the GEMM and converting
    // in registers saves the entire conversion pass (40+ ms/pass on Qwen4) and costs <= the same global traffic
    // since the 32 MiB MALL caches src1 across the 2..4 row tiles.
    const bool direct_f32 = (n_row_tiles <= 4) && (((uintptr_t) src1->data) & 15) == 0;

    ggml_cuda_pool_alloc<half> y16(ctx.pool());
    const void * y_ptr = src1->data;
    if (!direct_f32) {
        y16.alloc(ne10 * ne11);
        ggml_get_to_fp16_cuda(GGML_TYPE_F32)(src1->data, y16.get(), ne10 * ne11, stream);
        CUDA_CHECK(cudaGetLastError());
        y_ptr = y16.get();
    }

    dense_wmma_args a = {};
    a.x          = (const char *) src0->data;
    a.x_gate     = gate ? (const char *) gate->data : nullptr;
    a.y          = y_ptr;
    a.dst        = (float *) dst->data;
    a.K          = ne00;
    a.M          = ne01;
    a.N          = ne11;
    a.nb01       = nb01;
    a.stride_dst = nb1 / sizeof(float);
    a.x_scale    = x_scale ? (const float *) x_scale->data : nullptr;
    a.gate_scale = gate_scale ? (const float *) gate_scale->data : nullptr;
    a.glu_op     = fusion ? fusion->glu_op : GGML_GLU_OP_SWIGLU;
    a.glu_limit  = fusion ? fusion->glu_limit : 0.0f;

    switch (type) {
        case MMID_Q4_K:  launch_dense<MMID_Q4_K>(a, paired, direct_f32, stream); break;
        case MMID_Q5_K:  launch_dense<MMID_Q5_K>(a, paired, direct_f32, stream); break;
        case MMID_Q6_K:  launch_dense<MMID_Q6_K>(a, paired, direct_f32, stream); break;
        case MMID_Q8_0:  launch_dense<MMID_Q8_0>(a, paired, direct_f32, stream); break;
        case MMID_Q4_0:  launch_dense<MMID_Q4_0>(a, paired, direct_f32, stream); break;
        case MMID_Q5_1:  launch_dense<MMID_Q5_1>(a, paired, direct_f32, stream); break;
        case MMID_NVFP4: launch_dense<MMID_NVFP4>(a, paired, direct_f32, stream); break;
        default: return false;
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
#else
    GGML_UNUSED(ctx); GGML_UNUSED(src0); GGML_UNUSED(src1); GGML_UNUSED(dst); GGML_UNUSED(fusion);
    return false;
#endif
}

bool ggml_cuda_wmma_glu_fusion_matches(
        const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, int device) {
#if defined(AMD_WMMA_256B_AVAILABLE)
    const int cc = ggml_cuda_info().devices[device].cc;
    if (!GGML_CUDA_CC_IS_RDNA3_5(cc)) {
        return false;
    }
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];
    if ((up->op != GGML_OP_MUL_MAT && up->op != GGML_OP_MUL_MAT_ID) ||
        !wmma_type_id(x_up->type) || y->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32 ||
        x_up->ne[0] % 64 != 0) {
        return false;
    }
    if (ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU_OAI &&
        (ggml_get_op_params_f32(glu, 2) != 1.702f || ggml_get_op_params_f32(glu, 3) != 7.0f)) {
        return false;
    }
    return true;
#else
    GGML_UNUSED(up); GGML_UNUSED(gate); GGML_UNUSED(glu); GGML_UNUSED(device);
    return false;
#endif
}

bool ggml_cuda_should_fuse_mul_mat_wmma(
        const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, int device) {
#if defined(AMD_WMMA_256B_AVAILABLE)
    if (!ggml_cuda_wmma_glu_fusion_matches(up, gate, glu, device)) {
        return false;
    }
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];
    const ggml_tensor * x_g  = gate->src[0];
    if (x_g->type != x_up->type || !ggml_are_same_shape(x_g, x_up) || !ggml_are_same_stride(x_g, x_up) ||
        x_up->nb[0] != ggml_type_size(x_up->type) ||
        y->nb[0] != sizeof(float) || y->nb[1] != y->ne[0] * sizeof(float) ||
        glu->nb[1] != glu->ne[0] * sizeof(float)) {
        return false;
    }
    const ggml_tensor * xs = ggml_get_src_scale(up, 0);
    const ggml_tensor * gs = ggml_get_src_scale(gate, 0);
    if (!xs != !gs) {
        return false;
    }
    if (up->op == GGML_OP_MUL_MAT_ID) {
        static const int disabled = [] { const char * s = getenv("GGML_CUDA_MMID_WMMA"); return s && atoi(s) == 0 ? 1 : 0; }();
        if (disabled) {
            return false;
        }
        const ggml_tensor * ids = up->src[2];
        if (!ids || ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) ||
            y->ne[3] != 1 || x_up->ne[2] > 0xFFFF ||
            y->nb[2] != y->ne[1] * y->nb[1] || glu->nb[2] != glu->ne[1] * glu->nb[1] ||
            glu->ne[1] != ids->ne[0] || (y->ne[1] != 1 && y->ne[1] != ids->ne[0])) {
            return false;
        }
        if (xs && (x_up->type != GGML_TYPE_NVFP4 || xs->type != GGML_TYPE_F32 || gs->type != GGML_TYPE_F32 ||
                   !ggml_is_contiguous(xs) || !ggml_is_contiguous(gs) ||
                   ggml_nelements(xs) != x_up->ne[2] || ggml_nelements(gs) != x_up->ne[2])) {
            return false;
        }
        return y->ne[2] * ids->ne[0] >= 8 * x_up->ne[2];
    } else {
        static const int disabled = [] { const char * s = getenv("GGML_CUDA_DENSE_WMMA"); return s && atoi(s) == 0 ? 1 : 0; }();
        if (disabled) {
            return false;
        }
        if (x_up->ne[2] != 1 || x_up->ne[3] != 1 || y->ne[2] != 1 || y->ne[3] != 1 || y->ne[1] < 64) {
            return false;
        }
        if (x_up->type == GGML_TYPE_NVFP4) {
            if (!xs || !gs || xs->type != GGML_TYPE_F32 || gs->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(xs) || !ggml_is_contiguous(gs) ||
                ggml_nelements(xs) != 1 || ggml_nelements(gs) != 1) {
                return false;
            }
        } else if (xs || gs) {
            return false;
        }
        return true;
    }
#else
    GGML_UNUSED(up); GGML_UNUSED(gate); GGML_UNUSED(glu); GGML_UNUSED(device);
    return false;
#endif
}

#else // !GGML_USE_HIP

bool ggml_cuda_mul_mat_id_wmma(
        ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, ggml_tensor *,
        const ggml_cuda_mm_fusion_args_host *) {
    return false;
}

bool ggml_cuda_mul_mat_wmma(
        ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *,
        const ggml_cuda_mm_fusion_args_host *) {
    return false;
}

bool ggml_cuda_wmma_glu_fusion_matches(const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, int) {
    return false;
}

bool ggml_cuda_should_fuse_mul_mat_wmma(const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, int) {
    return false;
}

#endif
