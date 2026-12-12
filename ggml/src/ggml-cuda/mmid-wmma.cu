// AMD RDNA F16-WMMA GEMM for quantized weights at prefill batch sizes (tuned on RDNA3.5 / gfx1151).
//
// All matrix-core work goes through ggml_cuda_mma (mma.cuh): A/B are tile<16, 8, half2, get_input_data_layout()> and C is
// tile<16, 16, float, DATA_LAYOUT_J_MAJOR>, so one source compiles for RDNA3/3.5 (WMMA256: every lane holds all 16 K values of its row)
// and RDNA4 (WMMA128: lane half h holds K 8h..8h+7). Blocks stay flat (256 threads):
// mma.cuh derives the lane as threadIdx.x % warp_size. WHY flat: on gfx1151 the same kernel launched as dim3(32, 8)
// measured ~15-20% slower on the dense Q8_0 256x128 path with otherwise identical ISA.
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
#include "mma.cuh"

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

using namespace ggml_cuda_mma;

// WHY tiles instead of raw __builtin_amdgcn_wmma_*: the lane layout (which K values and which output rows a lane holds) differs between
// RDNA3 and RDNA4; the tile types carry it, so the kernels below never hardcode it.
using wmma_ab = tile<16, 8, half2, get_input_data_layout()>; // 16 rows x 16 K halves (A: weight rows, B: tokens)
using wmma_c  = tile<16, 16, float, DATA_LAYOUT_J_MAJOR>;    // C element l of a lane: weight row get_i(l), token get_j(l)

// Fill an A/B tile from LDS. chunk(i, c) points at the 16-byte K chunk c (K halves 8c..8c+7 of the K16 slice) of tile row i.
// RDNA3 lanes take both chunks of their row, RDNA4 lanes only chunk lane / 16.
template <typename F>
static __device__ __forceinline__ void wmma_load_chunks(wmma_ab & t, F && chunk) {
#pragma unroll
    for (int l0 = 0; l0 < wmma_ab::ne; l0 += 4) {
        ggml_cuda_memcpy_1<16>(t.x + l0, chunk(wmma_ab::get_i(l0), wmma_ab::get_j(l0) / 4));
    }
}

// Copy a register-decoded weight fragment into an A tile (mmid_frag<NW> already holds exactly the K values this lane needs).
template <typename frag_t>
static __device__ __forceinline__ void wmma_from_frag(wmma_ab & t, const frag_t & f) {
    static_assert(sizeof(frag_t) == sizeof(t.x), "decoded fragment does not match the WMMA A tile");
    __builtin_memcpy(t.x, &f, sizeof(t.x));
}

// =================================================================================================
// 1. Dense 2D-blocked F16-WMMA kernel
//    WM=4 row waves x WN=2 token waves = 8 waves (256 threads), K_STAGE = 32 (one K32 block).
//    - Plain mode  (PAIRED=false): BM_OUT = 256 (for Q8_0/Q4_0/Q5_1/Q4_K/NVFP4 on M >= 256) or 128.
//      At BM=256, BN=128: each wave computes 4x4 = 16 output 16x16 tiles (128 VGPR accumulators),
//      using XOR-swizzled [BM][4] and [BN][4] uint4 LDS (24 KB -> 2 workgroups/SIMD = 4/WGP),
//      and a single K32 load/decode per stage (no 2-stage K64 raw bloat!) for Q8_0/Q4_0/Q5_1/Q4_K
//      or streaming K32 from the K64 decoder for Q5_K/Q6_K/NVFP4.
//    - Paired mode (PAIRED=true):  BM_OUT = 64 (BM_PHYS = 128 = 64 gate + 64 up), 16.5 KB LDS.
//    - Grouped raster order (4096-token groups) keeps activations hot in L2/MALL across row tiles.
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
    // Hyper-connection gate epilogue (dense_q8_0_256x128_wmma_kernel<.., HC_PRE=true> only): dst becomes the mixed
    // [n_embd, N] stream instead of the [M, N] GEMM result, see the epilogue there.
    const float * hc_x;      // normalized streams [n_embd, 4, N] (float strides below)
    int64_t      hc_sx1;     // stride between streams
    int64_t      hc_sx2;     // stride between tokens
    int64_t      hc_n_embd;  // M / 4
    float        hc_scale;   // 1 / 4
};

// WHY a barrier that orders only LDS: __syncthreads() is also a global-memory fence, so on AMD it waits for every
// outstanding global load (s_waitcnt vmcnt(0)) before s_barrier. The main loops below issue the next stage's global
// loads into registers and then hit a barrier that only has to separate LDS writes from LDS reads; the full fence made
// every prefetch land before that barrier, so loads could never stay in flight across a K step. These loops never
// share global memory through the barrier (results are written once, after the loop), so an LDS-scoped
// release/acquire around s_barrier is the exact ordering they need (keep it so: no direct-to-LDS global loads here,
// those are counted by vmcnt and would need the full fence). The address-space-scoped fence needs clang >= 19;
// older toolchains fall back to the full __syncthreads(), which is correct, only slower.
static __device__ __forceinline__ void wmma_lds_barrier() {
#if defined(__clang_major__) && __clang_major__ >= 19
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

// Grouped raster over (row_tiles, tok_tiles): sweeps all row tiles within a group of token tiles so the group's
// activations stay hot in L2/MALL across row tiles.
// WHY the group size depends on K: every row tile re-reads the group's activations (group tokens x K halves), so they
// must fit in L2/MALL (32 MB on gfx1151) next to the streamed weights. A fixed 4096-token group did not for long rows
// (K = 17408 at a 2048-token ubatch: 71 MB), so a large ubatch re-read them from DRAM and ran slower than a small one
// (Q6_K 5120x17408: 10.9 TFLOPS at ubatch 2048 vs 14.3 at 512). 16 MB of activations per group measured best.
static constexpr int64_t DENSE_RASTER_ACT_BYTES = int64_t(16) << 20;
__device__ __forceinline__ void dense_raster_tile(int & row_tile, int & tok_tile, const int64_t K) {
    const int group_tiles = max(1, (int) min((int64_t) (4096 / DENSE_BN), DENSE_RASTER_ACT_BYTES / (K * (int64_t) sizeof(half) * DENSE_BN)));
    const int n_row_tiles = gridDim.x;
    const int n_tok_tiles = gridDim.y;
    const int linear      = blockIdx.y * n_row_tiles + blockIdx.x;
    const int per_group   = group_tiles * n_row_tiles;
    const int group       = linear / per_group;
    const int tok_first   = group * group_tiles;
    const int group_w     = min(group_tiles, n_tok_tiles - tok_first);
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

// Fast single-K32-block Q8_0 loader/decoder for dense 256x128:
// Each staged K32 block is 9 VGPRs per thread (two uint4 codes + one uint32 d; two stages are kept, see below),
// so 256x128 (WM=4, WN=2, 16 accumulators = 128 VGPRs) fits cleanly inside 256 VGPRs with ZERO spills!
// Uses Gufo's exact XOR-swizzled [BM][4] / [BN][4] uint4 LDS layout (24,576 B) and BK=1.
// HC_PRE: the GEMM computes the hyper-connection gate (rows = 4 streams x n_embd) and the epilogue folds the whole
// DSV4_HC_PRE into the tile: mixed[e] = scale * sum_s xn[s][e] * sigmoid(gate[s][e]). The gate never reaches memory,
// which saves its F32 write and read-back (2 x 4*n_embd floats per token, as much traffic as the rest of the pre-mix:
// Qwen4-35B-A3B pp2048, same binary fused vs unfused, ABBA: +2.7% at ub512, +1.5% at ub1024; the DSV4_HC_PRE kernel
// (3.2% of the pass) is gone and the GEMM epilogue costs no measurable extra time).
// To make the four streams of one column land in the same tile the weight rows are loaded interleaved: tile row
// u = 4*e + s reads weight row s*n_embd + e, so each lane's 16 consecutive epilogue rows are 4 columns x 4 streams.
template <bool DIRECT_F32, bool HC_PRE = false>
__global__ void __launch_bounds__(256) dense_q8_0_256x128_wmma_kernel(const dense_wmma_args a) {
#if defined(AMD_WMMA_AVAILABLE)
    constexpr int BM = 256;
    constexpr int BN = 128;
    constexpr int WM = 4;
    constexpr int WN = 2;
    constexpr int W_MT = BM / (16 * WM); // 4
    constexpr int W_NT = BN / (16 * WN); // 4

    // LDS: s_a[256][4] uint4 (16 KB) + s_b[128][4] uint4 (8 KB) = 24 KB static (occupancy: see the launch's lds_cap).
    // Epilogue reuses the first 16 KB (8 waves x 16 tokens x 32 floats -> 128-byte coalesced stores!).
    constexpr int A_U4 = BM * 4;
    constexpr int B_U4 = BN * 4;
    constexpr int EPI_STRIDE = 32; // 32 floats = 128 B per token row (pair of 16-row tiles)
    constexpr int EPI_U4 = 8 * 16 * EPI_STRIDE / 4; // 1024 uint4 = 16 KB
    constexpr int LDS_U4 = (A_U4 + B_U4) > EPI_U4 ? (A_U4 + B_U4) : EPI_U4;
    __shared__ __align__(16) uint4 s_lds[LDS_U4];
    auto * s_a = reinterpret_cast<uint4 (*)[4]>(s_lds);
    auto * s_b = reinterpret_cast<uint4 (*)[4]>(s_lds + A_U4);

    auto swizzle = [](int row, int c) { return c ^ ((row >> 1) & 3); };

    int row_tile, tok_tile;
    dense_raster_tile(row_tile, tok_tile, a.K);
    const int r_block = __builtin_amdgcn_readfirstlane(row_tile * BM);
    const int t_block = __builtin_amdgcn_readfirstlane(tok_tile * BN);
    const int ntok    = __builtin_amdgcn_readfirstlane(min(BN, (int) (a.N - t_block)));
    if (ntok <= 0) {
        return;
    }

    const int lane     = threadIdx.x % 32;
    const int wave     = threadIdx.x / 32;
    const int tid      = wave * 32 + lane;
    const int wave_row = wave / WN; // 0..3
    const int wave_tok = wave % WN; // 0..1

    // Each thread loads 1 weight row (256 rows total = 256 threads).
    const int  tile_row = r_block + tid;
    const bool w_live   = tile_row < (int) a.M;
    const int  w_row    = HC_PRE ? (tile_row & 3) * (int) a.hc_n_embd + (tile_row >> 2) : tile_row;
    const char * w_ptr = a.x + (size_t) (w_live ? w_row : (int) a.M - 1) * a.nb01;

    // 128 tokens x 4 uint4 chunks = 512 chunks -> 2 chunks per thread.
    const int b_tok = tid >> 1;          // 0..127
    const int b_c0  = (tid & 1) * 2;     // 0 or 2
    const bool b_live = b_tok < ntok;
    const int64_t b_base = b_live ? ((int64_t) (t_block + b_tok) * a.K + b_c0 * 8) : 0;

    // WHY: two register stages. Block kb+2 is fetched during step kb, and its data is first needed at the start of step
    //      kb+1 (the st0 = st1 copy), so the loads have a whole step of WMMA work plus the LDS commit to arrive. One step
    //      of WMMA work (32 WMMAs per wave) is shorter than the DRAM latency on gfx1151 (removing the global loads made the
    //      kernel 15-63% faster); with one stage the loads only had the WMMAs of the same step. Measured on gfx1151:
    //      +3-15% over one stage on Qwen/Granite shapes. Requires the LDS-only barrier below, or the loads drain anyway.
    struct stage_t { uint32_t w_d; uint4 w_q[2]; uint4 b_reg[2]; };
    stage_t st0 = {}, st1 = {};

    auto fetch = [&](stage_t & S, int kb) {
        const char * blk = w_ptr + (size_t) kb * 34;
        S.w_d = w_live ? *(const unsigned short *) blk : 0u;
        // RDNA3 supports unaligned 2-byte-aligned flat/global 128-bit loads natively;
        // __builtin_memcpy compiles to two global_load_b128 instead of nine dword loads + alignbit.
        __builtin_memcpy(&S.w_q[0], blk + 2,  16);
        __builtin_memcpy(&S.w_q[1], blk + 18, 16);
        if (b_live) {
            if constexpr (DIRECT_F32) {
                const float * p = (const float *) a.y + b_base + (int64_t) kb * 32;
                S.b_reg[0] = load_f32x8_as_f16(p);
                S.b_reg[1] = load_f32x8_as_f16(p + 8);
            } else {
                const half * p = (const half *) a.y + b_base + (int64_t) kb * 32;
                S.b_reg[0] = *(const uint4 *) (p);
                S.b_reg[1] = *(const uint4 *) (p + 8);
            }
        } else {
            S.b_reg[0] = make_uint4(0, 0, 0, 0);
            S.b_reg[1] = make_uint4(0, 0, 0, 0);
        }
    };

    const mmid_v2h magic = mmid_splat(-1152.0f);
    const mmid_v2h zero  = mmid_splat(0.0f);
    struct u4x2 { uint4 v0, v1; };

    auto commit = [&](const stage_t & S) {
        const mmid_v2h scale = mmid_splat((float) __builtin_bit_cast(_Float16, (unsigned short) S.w_d));
        const uint32_t c0[4] = {
            S.w_q[0].x ^ 0x80808080u, S.w_q[0].y ^ 0x80808080u,
            S.w_q[0].z ^ 0x80808080u, S.w_q[0].w ^ 0x80808080u
        };
        const uint32_t c1[4] = {
            S.w_q[1].x ^ 0x80808080u, S.w_q[1].y ^ 0x80808080u,
            S.w_q[1].z ^ 0x80808080u, S.w_q[1].w ^ 0x80808080u
        };
        const mmid_v16h lo = mmid_frag16(c0, magic, scale, zero);
        const mmid_v16h hi = mmid_frag16(c1, magic, scale, zero);
        const u4x2 ulo = __builtin_bit_cast(u4x2, lo);
        const u4x2 uhi = __builtin_bit_cast(u4x2, hi);
        s_a[tid][swizzle(tid, 0)] = ulo.v0;
        s_a[tid][swizzle(tid, 1)] = ulo.v1;
        s_a[tid][swizzle(tid, 2)] = uhi.v0;
        s_a[tid][swizzle(tid, 3)] = uhi.v1;

        s_b[b_tok][swizzle(b_tok, b_c0 + 0)] = S.b_reg[0];
        s_b[b_tok][swizzle(b_tok, b_c0 + 1)] = S.b_reg[1];
    };

    wmma_c acc[W_MT][W_NT]; // zero-initialized

    const int num_kb = (int) (a.K / 32);
    fetch(st0, 0);
    if (num_kb > 1) { fetch(st1, 1); }
    auto compute = [&]() {

    // Load all 4 A fragments once per k16 half.
    // For narrow-M shapes (M <= 512, e.g. hc_down M=320), BM=256 only spawns 2*16 = 32 blocks
    // across 20 WGPs (only 1.6 blocks/WGP, starving wave latency hiding!), whereas BM=128 spawns
    // 3*16 = 48 blocks (2.4/WGP). So route M > 512 to 256x128 and M <= 512 to 128x128.
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            wmma_ab af[W_MT];
#pragma unroll
            for (int i = 0; i < W_MT; ++i) {
                wmma_load_chunks(af[i], [&](int r, int c) {
                    const int row = (wave_row * W_MT + i) * 16 + r;
                    return &s_a[row][swizzle(row, kh * 2 + c)];
                });
            }
#pragma unroll
            for (int j = 0; j < W_NT; ++j) {
                wmma_ab bf;
                wmma_load_chunks(bf, [&](int r, int c) {
                    const int t = (wave_tok * W_NT + j) * 16 + r;
                    return &s_b[t][swizzle(t, kh * 2 + c)];
                });
#pragma unroll
                for (int i = 0; i < W_MT; ++i) {
                    mma(acc[i][j], af[i], bf);
                }
            }
        }
    };
    for (int kb = 0; kb < num_kb; ++kb) {
        commit(st0);
        wmma_lds_barrier();
        st0 = st1; // rotate: the block fetched last step becomes the next one to commit
        if (kb + 2 < num_kb) { fetch(st1, kb + 2); }
        __builtin_amdgcn_sched_barrier(0);
        compute();
        wmma_lds_barrier();
    }

    // Coalesced epilogue: transpose 16 tokens x 32 rows per wave (full 128-byte cache lines!).
    float * tile_scratch = reinterpret_cast<float *>(s_lds) + wave * (16 * EPI_STRIDE);
    const bool vec_ok = (a.M & 3) == 0 && (a.stride_dst & 3) == 0 && (((uintptr_t) a.dst) & 15) == 0;
    const int tok_l = lane >> 1;         // 0..15
    const int row_l = (lane & 1) * 16;   // 0 or 16

#pragma unroll
    for (int i = 0; i < W_MT; i += 2) {
        const int r0 = r_block + (wave_row * W_MT + i) * 16;
#pragma unroll
        for (int j = 0; j < W_NT; ++j) {
            const int t0 = t_block + (wave_tok * W_NT + j) * 16;
            if (t0 >= (int) a.N) {
                continue;
            }
#pragma unroll
            for (int l = 0; l < wmma_c::ne; ++l) {
                tile_scratch[wmma_c::get_j(l) * EPI_STRIDE + wmma_c::get_i(l)]      = acc[i][j].x[l];
                tile_scratch[wmma_c::get_j(l) * EPI_STRIDE + 16 + wmma_c::get_i(l)] = acc[i + 1][j].x[l];
            }
            __builtin_amdgcn_wave_barrier();

            const int tok = t0 + tok_l;
            if (tok < (int) a.N) {
                const float * src = tile_scratch + tok_l * EPI_STRIDE + row_l;
                if constexpr (HC_PRE) {
                    // src[4*c + s] = gate of stream s, column e0 + c; the host guarantees M % 256 == 0 and 16-byte alignment.
                    const int e0 = (r0 + row_l) >> 2;
                    const float * xs = a.hc_x + (int64_t) tok * a.hc_sx2 + e0;
                    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        const float4 xv = *(const float4 *) (xs + s * a.hc_sx1);
                        sum.x += xv.x * (1.0f / (1.0f + expf(-src[0 * 4 + s])));
                        sum.y += xv.y * (1.0f / (1.0f + expf(-src[1 * 4 + s])));
                        sum.z += xv.z * (1.0f / (1.0f + expf(-src[2 * 4 + s])));
                        sum.w += xv.w * (1.0f / (1.0f + expf(-src[3 * 4 + s])));
                    }
                    *(float4 *) (a.dst + (int64_t) tok * a.stride_dst + e0) =
                        make_float4(a.hc_scale * sum.x, a.hc_scale * sum.y, a.hc_scale * sum.z, a.hc_scale * sum.w);
                } else if (vec_ok && r0 + row_l + 16 <= (int) a.M) {
                    float4 * dst4 = (float4 *) (a.dst + (int64_t) tok * a.stride_dst + r0 + row_l);
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        dst4[q] = *(const float4 *) (src + 4 * q);
                    }
                } else {
                    float * dst1 = a.dst + (int64_t) tok * a.stride_dst + r0 + row_l;
#pragma unroll
                    for (int q = 0; q < 16; ++q) {
                        if (r0 + row_l + q < (int) a.M) {
                            dst1[q] = src[q];
                        }
                    }
                }
            }
            __builtin_amdgcn_wave_barrier();
        }
    }
#else
    GGML_UNUSED(a);
    NO_DEVICE_CODE;
#endif // defined(AMD_WMMA_AVAILABLE)
}

// Generic 128-physical-row 2D-blocked dense kernel (handles all 7 quant formats and paired gate+up+GLU).
// BM_OUT: 128 plain or 64 paired; WM=4 x WN=2 waves; 16.5 KB LDS; ZERO scratch spills.
template <int TYPE, int BM_OUT, bool PAIRED, bool DIRECT_F32>
__global__ void __launch_bounds__(256) dense_wmma_kernel(const dense_wmma_args a) {
#if defined(AMD_WMMA_AVAILABLE)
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
    // Epilogue LDS: 8 waves x 16 tokens x 20 floats = 10,240 B (each wave transposes one 16x16 tile at a time).
    constexpr int EPI_STRIDE = 20;
    constexpr int EPI_U4     = 8 * 16 * EPI_STRIDE / 4;
    constexpr int STAGE_U4   = A_U4 + B_U4;
    constexpr int LDS_U4     = STAGE_U4 > EPI_U4 ? STAGE_U4 : EPI_U4;

    __shared__ uint4 s_lds[LDS_U4];
    uint4 * s_a = s_lds;
    uint4 * s_b = s_lds + A_U4;

    int row_tile, tok_tile;
    dense_raster_tile(row_tile, tok_tile, a.K);
    const int r_block = __builtin_amdgcn_readfirstlane(row_tile * BM_OUT);
    const int t_block = __builtin_amdgcn_readfirstlane(tok_tile * DENSE_BN);
    const int ntok    = __builtin_amdgcn_readfirstlane(min(DENSE_BN, (int) (a.N - t_block)));
    if (ntok <= 0) {
        return;
    }

    const int lane     = threadIdx.x % 32;
    const int wave     = threadIdx.x / 32;
    const int tid      = wave * 32 + lane;
    const int wave_row = wave / WN; // 0..3
    const int wave_tok = wave % WN; // 0..1

    const bool w_active  = (BM_PHYS == 256) || (tid < 128);
    const int  w_local   = (BM_PHYS == 256) ? tid : (tid & 127);
    const bool w_is_gate = PAIRED && (w_local < BM_OUT);
    const int  w_out_row = r_block + (PAIRED && w_local >= BM_OUT ? w_local - BM_OUT : w_local);
    const int  w_clamped = min(w_out_row, (int) a.M - 1);
    const char * xw = (w_is_gate ? a.x_gate : a.x) + (size_t) w_clamped * a.nb01;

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

    wmma_c acc_u[W_MT][W_NT];                               // zero-initialized
    wmma_c acc_g[PAIRED ? W_MT : 1][PAIRED ? W_NT : 1];

    const int a_row_base_u = (PAIRED ? BM_OUT : 0) + wave_row * (W_MT * 16);
    const int a_row_base_g = wave_row * (W_MT * 16);
    const int b_tok_base   = wave_tok * (W_NT * 16);

    const int ns = (int) (a.K / 64);
    typename W::raw raw_cur{};
    W wq;

    // Fetch a K32 activation slice at K offset k_off directly into b_buf.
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

    struct u4x2 { uint4 v0, v1; };

    auto compute_k32 = [&]() {
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
#pragma unroll
            for (int in = 0; in < W_NT; ++in) {
                wmma_ab bf;
                wmma_load_chunks(bf, [&](int i, int c) { return &s_b[(kh * 2 + c) * B_STRIDE + b_tok_base + in * 16 + i]; });
#pragma unroll
                for (int im = 0; im < W_MT; ++im) {
                    wmma_ab af;
                    wmma_load_chunks(af, [&](int i, int c) { return &s_a[(kh * 2 + c) * A_STRIDE + a_row_base_u + im * 16 + i]; });
                    mma(acc_u[im][in], af, bf);
                    if constexpr (PAIRED) {
                        wmma_ab gf;
                        wmma_load_chunks(gf, [&](int i, int c) { return &s_a[(kh * 2 + c) * A_STRIDE + a_row_base_g + im * 16 + i]; });
                        mma(acc_g[im][in], gf, bf);
                    }
                }
            }
        }
    };

    auto store_a = [&](const mmid_v16h & lo, const mmid_v16h & hi) {
        const u4x2 ulo = __builtin_bit_cast(u4x2, lo);
        const u4x2 uhi = __builtin_bit_cast(u4x2, hi);
        s_a[0 * A_STRIDE + w_local] = ulo.v0;
        s_a[1 * A_STRIDE + w_local] = ulo.v1;
        s_a[2 * A_STRIDE + w_local] = uhi.v0;
        s_a[3 * A_STRIDE + w_local] = uhi.v1;
    };

    uint4 b_buf[2];
    if (w_active) {
        wq.load(xw, 0, raw_cur, raw_cur);
    }
    fetch_act(0, b_buf);

    for (int s = 0; s < ns; ++s) {
        // ---- kb = 0 (K = 64*s .. 64*s + 31) ----
        if (w_active) {
            mmid_v16h lo0, hi0;
            wq.decode(raw_cur, s, 0, lo0, hi0);
            store_a(lo0, hi0);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            s_b[b_slot[i]] = b_buf[i];
        }
        wmma_lds_barrier();
        fetch_act(s * 64 + 32, b_buf);
        compute_k32();
        wmma_lds_barrier();

        // ---- kb = 1 (K = 64*s + 32 .. 64*s + 63) ----
        if (w_active) {
            mmid_v16h lo1, hi1;
            wq.decode(raw_cur, s, 1, lo1, hi1);
            store_a(lo1, hi1);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            s_b[b_slot[i]] = b_buf[i];
        }
        wmma_lds_barrier();
        if (s + 1 < ns) {
            if (w_active) {
                wq.load(xw, s + 1, raw_cur, raw_cur);
            }
            fetch_act((s + 1) * 64, b_buf);
        }
        compute_k32();
        wmma_lds_barrier();
    }

    // ---- Coalesced epilogue (256-bit aligned 128-byte stores where possible) ----
    // Each wave transposes 16 tokens x 16 rows in its private 16x20 LDS slab (no cross-wave sync needed).
    const float f_up   = OUT_SCALE * (a.x_scale ? a.x_scale[0] : 1.0f);
    const float f_gate = OUT_SCALE * (a.gate_scale ? a.gate_scale[0] : 1.0f);
    float * wave_epi = (float *) s_lds + wave * (16 * EPI_STRIDE);
    const bool vec_ok = (a.M & 3) == 0 && (a.stride_dst & 3) == 0 && (((uintptr_t) a.dst) & 15) == 0;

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
#pragma unroll
            for (int l = 0; l < wmma_c::ne; ++l) {
                float val = acc_u[im][in].x[l] * f_up;
                if constexpr (PAIRED) {
                    val = ggml_cuda_op_glu_single(a.glu_op, acc_g[im][in].x[l] * f_gate, val, a.glu_limit);
                }
                wave_epi[wmma_c::get_j(l) * EPI_STRIDE + wmma_c::get_i(l)] = val;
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
#else
    GGML_UNUSED(a);
    NO_DEVICE_CODE;
#endif // defined(AMD_WMMA_AVAILABLE)
}

template <int TYPE, bool PAIRED, bool DIRECT_F32>
static void launch_dense_impl(const dense_wmma_args & a, cudaStream_t stream) {
    const int n_tok_tiles = (int) ((a.N + DENSE_BN - 1) / DENSE_BN);
    if constexpr (!PAIRED && TYPE == MMID_Q8_0) {
        // Use 256x128 when M >= 1024 (enough row tiles to saturate all 20 WGPs / 40 CUs);
        // keep narrow M (e.g. hc_down M=320, M=512) on 128x128 for 2x more threadblocks.
        if (a.M >= 1024) {
            constexpr int BM = 256;
            // WHY: with the two-stage prefetch the kernel needs 235 VGPRs, so three blocks fit per WGP instead of two.
            //      That is faster when the rows are short (K <= 4096: +10-15% at K=2048), but with long rows the third
            //      block's weight and activation streams evict each other from L2/MALL (-20-25% at K >= 10240).
            //      Reserving extra dynamic LDS (24 KB static + 20 KB > 128 KB / 3 per WGP) caps those at two blocks.
            const size_t lds_cap = a.K > 4096 ? 20480 : 0;
            dense_q8_0_256x128_wmma_kernel<DIRECT_F32><<<dim3((a.M + BM - 1) / BM, n_tok_tiles), 256, lds_cap, stream>>>(a);
            return;
        }
    }
    if constexpr (PAIRED) {
        constexpr int BM = 64;
        dense_wmma_kernel<TYPE, BM, true, DIRECT_F32><<<dim3((a.M + BM - 1) / BM, n_tok_tiles), 256, 0, stream>>>(a);
    } else {
        constexpr int BM = 128;
        dense_wmma_kernel<TYPE, BM, false, DIRECT_F32><<<dim3((a.M + BM - 1) / BM, n_tok_tiles), 256, 0, stream>>>(a);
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

// Paired (gate+up+GLU) routed tiles put gate and up rows in one 16-row A tile; C elements l and l + ne/2 of a lane must then be the gate
// and up value of the same output row, which fixes which A rows are gate rows and where each one lands.
#if defined(AMD_WMMA_128B_AVAILABLE)
// C element l of lane half h is A row 8h + l: gate rows 0-3 / 8-11, up rows 4-7 / 12-15.
static __device__ __forceinline__ bool mmid_paired_is_gate(const int m) { return (m & 4) == 0; }
static __device__ __forceinline__ int  mmid_paired_out(const int m)     { return (m & 3) | ((m >> 3) << 2); }
#else
// C element l of lane half h is A row 2l + h: gate rows 0-7, up rows 8-15.
static __device__ __forceinline__ bool mmid_paired_is_gate(const int m) { return m < 8; }
static __device__ __forceinline__ int  mmid_paired_out(const int m)     { return m & 7; }
#endif // defined(AMD_WMMA_128B_AVAILABLE)

template <int TYPE, bool PAIRED>
__global__ void __launch_bounds__(256) mmid_wmma_kernel(const mmid_wmma_args a) {
#if defined(AMD_WMMA_AVAILABLE)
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

    const int lane    = threadIdx.x % 32;
    const int wave    = threadIdx.x / 32;
    const int tid     = wave * 32 + lane;
    const int m16     = wmma_ab::get_i(0); // the A row (weight row) this lane decodes
    // WHY NW/part: RDNA3 lanes need all 16 K values of each fragment (NW = 4), RDNA4 lanes only the 8 starting at K 8*part (NW = 2).
    constexpr int NW   = wmma_ab::ne / 2;
    const int     part = wmma_ab::get_j(0) / 4;
    const int row0    = blockIdx.x * ROWS + wave * RPW;
    const int row     = row0 + (PAIRED ? mmid_paired_out(m16) : m16);
    const bool row_live = row < a.M;
    const char * xw = (PAIRED && mmid_paired_is_gate(m16) ? a.x_gate : a.x)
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

    wmma_c acc[MMID_NT]; // zero-initialized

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
        wmma_lds_barrier();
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
            mmid_frag<NW> lo, hi;
            wq.template decode<NW>(cur, s, kb, lo, hi, part);
            wmma_ab a_lo, a_hi;
            wmma_from_frag(a_lo, lo);
            wmma_from_frag(a_hi, hi);
#pragma unroll
            for (int j = 0; j < MMID_NT; ++j) {
                asm volatile("" ::: "memory");
                if (j >= live) {
                    continue;
                }
                // activations: K32 block kb is LDS planes 4kb..4kb+3 (8 halves each), column = token
                wmma_ab b_lo, b_hi;
                wmma_load_chunks(b_lo, [&](int i, int c) { return s_act + (kb * 4 + c)     * MMID_ACT_STRIDE + j * 16 + i; });
                wmma_load_chunks(b_hi, [&](int i, int c) { return s_act + (kb * 4 + 2 + c) * MMID_ACT_STRIDE + j * 16 + i; });
                mma(acc[j], a_lo, b_lo);
                mma(acc[j], a_hi, b_hi);
            }
        }
        wmma_lds_barrier();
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
            const int t = j * 16 + wmma_c::get_j(0);
            if (t >= ntok) {
                continue;
            }
            float * out = a.dst + (int64_t) a.ids_dst[col_low + t] * a.stride_col_dst;
            // elements l (gate) and l + ne/2 (up) of this lane belong to the same output row
#pragma unroll
            for (int l = 0; l < wmma_c::ne / 2; ++l) {
                const int r = row0 + mmid_paired_out(wmma_c::get_i(l));
                if (r >= a.M) {
                    continue;
                }
                out[r] = ggml_cuda_op_glu_single(a.glu_op, acc[j].x[l] * f_gate, acc[j].x[l + wmma_c::ne / 2] * f_up, a.glu_limit);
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
            for (int l = 0; l < wmma_c::ne; ++l) {
                s_out[(jj * 16 + wmma_c::get_j(l)) * EPI_STRIDE + wave * RPW + wmma_c::get_i(l)] = acc[j].x[l] * f_up;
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
#else
    GGML_UNUSED(a);
    NO_DEVICE_CODE;
#endif // defined(AMD_WMMA_AVAILABLE)
}

template <int TYPE>
static void launch_mmid(const mmid_wmma_args & a, bool paired, int ntj, cudaStream_t stream) {
    if (paired) {
        mmid_wmma_kernel<TYPE, true ><<<dim3((a.M + 63) / 64, ntj), 256, 0, stream>>>(a);
    } else {
        mmid_wmma_kernel<TYPE, false><<<dim3((a.M + 127) / 128, ntj), 256, 0, stream>>>(a);
    }
}

} // namespace

bool ggml_cuda_mul_mat_id_wmma(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (!GGML_CUDA_CC_IS_GFX1151(cc)) {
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
}

bool ggml_cuda_mul_mat_wmma(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (!GGML_CUDA_CC_IS_GFX1151(cc)) {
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
    const int bm_out  = paired ? 64 : ((type == MMID_Q8_0 && ne01 >= 1024) ? 256 : 128);
    const int n_row_tiles = (int) ((ne01 + bm_out - 1) / bm_out);

    // WHY direct_f32: for hc_down (M=320, K=8192 -> 3 tiles of 128), reading F32 directly inside
    // the GEMM skips a 33 MB F32->F16 global conversion pass (~40 ms/pass). For larger M or paired
    // gate+up, pre-converting to F16 once avoids re-reading 2x bytes across many row tiles.
    const bool direct_f32 = (!paired && n_row_tiles <= 3) && (((uintptr_t) src1->data) & 15) == 0;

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
}

// Gate GEMM of a gated hyper-connection pre-mix with the DSV4_HC_PRE folded into its epilogue (see HC_PRE in the kernel).
// mm: MUL_MAT(Q8_0 weights [K, 4*n_embd], src1 [K, N]); pre: gated DSV4_HC_PRE(xn [n_embd, 4, N], reshape of mm).
// Returns false without launching anything when the shapes are not covered; the caller then runs both ops unfused.
bool ggml_cuda_mul_mat_wmma_hc_pre(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, ggml_tensor * pre) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    static const int disabled = [] { const char * s = getenv("GGML_CUDA_DENSE_WMMA"); return s && atoi(s) == 0 ? 1 : 0; }();
    if (!GGML_CUDA_CC_IS_GFX1151(cc) || disabled) {
        return false;
    }

    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    const ggml_tensor * xn   = pre->src[0];
    const int64_t n_embd = xn->ne[0];
    const int64_t n_tok  = src1->ne[1];
    // rows = 4 streams x n_embd must tile exactly by 256 so that all four streams of a column sit in one tile
    if (src0->type != GGML_TYPE_Q8_0 || src1->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32 ||
        src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
        src0->ne[0] % 64 != 0 || src0->nb[0] != ggml_type_size(src0->type) ||
        src1->nb[0] != sizeof(float) || src1->nb[1] != src1->ne[0] * sizeof(float) || n_tok < 64) {
        return false;
    }
    if (xn->type != GGML_TYPE_F32 || pre->type != GGML_TYPE_F32 || ggml_get_op_params_i32(pre, 1) == 0 ||
        xn->ne[1] != 4 || xn->ne[2] != n_tok || xn->ne[3] != 1 || src0->ne[1] != 4 * n_embd || (4 * n_embd) % 256 != 0 ||
        pre->ne[0] != n_embd || pre->ne[1] != n_tok || pre->ne[2] != 1 ||
        xn->nb[0] != sizeof(float) || xn->nb[1] % 16 != 0 || xn->nb[2] % 16 != 0 || (uintptr_t) xn->data % 16 != 0 ||
        pre->nb[0] != sizeof(float) || pre->nb[1] % 16 != 0 || (uintptr_t) pre->data % 16 != 0) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<half> y16(ctx.pool(), src1->ne[0] * n_tok);
    ggml_get_to_fp16_cuda(GGML_TYPE_F32)(src1->data, y16.get(), src1->ne[0] * n_tok, stream);
    CUDA_CHECK(cudaGetLastError());

    dense_wmma_args a = {};
    a.x          = (const char *) src0->data;
    a.y          = y16.get();
    a.dst        = (float *) pre->data;
    a.K          = src0->ne[0];
    a.M          = src0->ne[1];
    a.N          = n_tok;
    a.nb01       = src0->nb[1];
    a.stride_dst = pre->nb[1] / sizeof(float);
    a.hc_x       = (const float *) xn->data;
    a.hc_sx1     = xn->nb[1] / sizeof(float);
    a.hc_sx2     = xn->nb[2] / sizeof(float);
    a.hc_n_embd  = n_embd;
    a.hc_scale   = ggml_get_op_params_f32(pre, 0);

    // same block-per-WGP cap as launch_dense_impl (long rows evict each other's streams from L2/MALL)
    const size_t lds_cap = a.K > 4096 ? 20480 : 0;
    dense_q8_0_256x128_wmma_kernel<false, true><<<dim3((a.M + 255) / 256, (int) ((a.N + DENSE_BN - 1) / DENSE_BN)), 256, lds_cap, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_wmma_glu_fusion_matches(
        const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, int device) {
    const int cc = ggml_cuda_info().devices[device].cc;
    if (!GGML_CUDA_CC_IS_GFX1151(cc)) {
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
}

bool ggml_cuda_should_fuse_mul_mat_wmma(
        const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, int device) {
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

bool ggml_cuda_mul_mat_wmma_hc_pre(ggml_backend_cuda_context &, const ggml_tensor *, ggml_tensor *) {
    return false;
}

bool ggml_cuda_wmma_glu_fusion_matches(const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, int) {
    return false;
}

bool ggml_cuda_should_fuse_mul_mat_wmma(const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, int) {
    return false;
}

#endif
