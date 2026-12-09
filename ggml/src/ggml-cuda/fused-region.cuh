#pragma once
// Phase library for fused decode regions (one persistent grid per region, software grid barrier between phases).
// Used by moe-ffn-decode.cu and hc-mix-decode.cu. Only wave32 (RDNA3/3.5) is supported; hosts refuse everything else.
#include "common.cuh"
#include "vecdotq.cuh"
#include "ggml-impl.h"

#include <cstdlib>
#include <unordered_map>
#include <vector>

#define MFD_BLOCKS  80     // upper bound on the grid; the host shrinks it to what is co-resident (occupancy), see below
#define MFD_WARPS   16
#define MFD_THREADS (MFD_WARPS * 32)
#ifndef MFD_RD
#define MFD_RD      1      // rows per warp item. 2 gave 256 VGPRs + scratch spills (occupancy 5); 1 gives 125 VGPRs, occupancy 10. A/B with -DMFD_RD=2
#endif

#define MFD_GROUP   4      // routed slots processed together (ILP); more slots loop over groups (8 spilled 500 B/lane of registers)


#include "region-barrier.cuh"

// Grid size that is guaranteed co-resident: at most MFD_BLOCKS_PER_SM (default 1) blocks per multiprocessor, never more
// than the occupancy query says fit, and a kernel that does not fit even once is refused loudly instead of launched.
template <typename K>
static int mfd_grid(int device, K kernel, size_t smem) {
    int occ = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kernel, MFD_THREADS, smem));
    if (occ < 1) { GGML_ABORT("fused region kernel does not fit on one multiprocessor (smem %zu); refusing to launch a grid barrier kernel", smem); }
    static const int per = [] { const char * e = getenv("GGML_CUDA_REGION_BLOCKS_PER_SM"); const int v = e ? atoi(e) : 1; return v < 1 ? 1 : v; }();
    return std::max(1, std::min(MFD_BLOCKS, std::min(per, occ) * ggml_cuda_info().devices[device].nsm));
}

// acc[s][r] += dot(row r of slot s, y[s]) per lane (caller reduces over the warp). Same lane mapping as MMVQ.
template <ggml_type T, int NS, int NR>
static __device__ __forceinline__ void mfd_dots(const char * const (&rp)[NS], const size_t rstride,
        const block_q8_1 * const (&y)[NS], const int nblk, const int lane, float (&acc)[NS][NR]) {
    constexpr int qk  = ggml_cuda_type_traits<T>::qk;
    constexpr int qi  = ggml_cuda_type_traits<T>::qi;
    constexpr int vdr = get_vdr_mmvq(T);
    constexpr vec_dot_q_cuda_t dot = get_vec_dot_q_cuda(T);
    for (int kbx = lane / (qi / vdr); kbx < nblk; kbx += vdr * 32 / qi) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (lane % (qi / vdr));
#pragma unroll
        for (int s = 0; s < NS; ++s) {
#pragma unroll
            for (int r = 0; r < NR; ++r) {
                acc[s][r] += dot(rp[s] + r * rstride, y[s] + kby, kbx, kqs);
            }
        }
    }
}

template <int NS, int NR>
static __device__ __forceinline__ void mfd_dots_t(const int type, const char * const (&rp)[NS], const size_t rstride,
        const block_q8_1 * const (&y)[NS], const int nblk, const int lane, float (&acc)[NS][NR]) {
    switch (type) {
        case GGML_TYPE_Q4_0: mfd_dots<GGML_TYPE_Q4_0, NS, NR>(rp, rstride, y, nblk, lane, acc); break;
        case GGML_TYPE_Q8_0: mfd_dots<GGML_TYPE_Q8_0, NS, NR>(rp, rstride, y, nblk, lane, acc); break;
        case GGML_TYPE_Q4_K: mfd_dots<GGML_TYPE_Q4_K, NS, NR>(rp, rstride, y, nblk, lane, acc); break;
        case GGML_TYPE_Q5_K: mfd_dots<GGML_TYPE_Q5_K, NS, NR>(rp, rstride, y, nblk, lane, acc); break;
        case GGML_TYPE_Q6_K: mfd_dots<GGML_TYPE_Q6_K, NS, NR>(rp, rstride, y, nblk, lane, acc); break;
        default: break;  // the host only accepts the types above
    }
}

static inline bool mfd_type_ok(int t) {
    return t == GGML_TYPE_Q4_0 || t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q6_K;
}

// one q8_1 block (32 values, one per lane) into y; same arithmetic as quantize_q8_1
static __device__ __forceinline__ void mfd_q8_block(block_q8_1 * y, const float xi, const int lane) {
    const float amax = warp_reduce_max<32>(fabsf(xi));
    const float d    = amax / 127.0f;
    const int8_t q   = amax == 0.0f ? 0 : roundf(xi / d);
    const int   sum  = warp_reduce_sum<32>((int) q);
    y->qs[lane] = q;
    if (lane == 0) {
        y->ds = make_half2(d, d * sum);
    }
}

// quantize n floats (n % 32 == 0) to q8_1 blocks in smem, one warp per block
static __device__ __forceinline__ void mfd_quant(block_q8_1 * y, const float * src, const int n, const int warp, const int lane) {
    for (int b = warp; b < n / QK8_1; b += MFD_WARPS) {
        mfd_q8_block(y + b, src[b * QK8_1 + lane], lane);
    }
}

// bytes per quant block of the types the phase GEMV supports
static __host__ __device__ __forceinline__ int mfd_bsz(int type) {
    return type == GGML_TYPE_Q4_0 ? 18 : type == GGML_TYPE_Q8_0 ? 34 : type == GGML_TYPE_Q4_K ? 144 : type == GGML_TYPE_Q5_K ? 176 : 210;
}
static __host__ __device__ __forceinline__ int mfd_qk(int type) { return (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q8_0) ? 32 : 256; }
// rows of K elements must hold whole quant blocks
static inline bool mfd_qk_ok(int type, int n) { return n % mfd_qk(type) == 0; }

static bool mfd_is_view(const ggml_tensor * t) {
    return t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE;
}

static const ggml_tensor * mfd_strip(const ggml_tensor * t) {
    while (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW) { t = t->src[0]; }
    return t;
}


// barrier words (zero-initialised once at backend init, shared by all regions: only one region runs at a time per stream)
mfd_bar ggml_cuda_region_barrier(int device);  // also aborts if an earlier region kernel gave up at a barrier
void     ggml_cuda_region_check(int device);
void     ggml_cuda_region_init(int device);

// Region closure shared by every matcher. `idx` maps the nodes of [lo, hi] to their graph index. Marks the producers of `hi`
// inside the span and returns true iff: the anchor node `lo` is a producer, every unmarked node in the span is a view, and no
// node after `hi` reads a marked node (except `hi` itself and `extra_out`, a second result such as a view source).
static inline bool mfd_close(const ggml_cgraph * g, const std::unordered_map<const ggml_tensor *, int> & idx, int lo, int hi,
        std::vector<char> & mark, const ggml_tensor * extra_out) {
    mark.assign(hi - lo + 1, 0);
    std::vector<int> st = { hi };
    if (extra_out) { st.push_back(idx.at(extra_out)); }
    while (!st.empty()) {
        const int k = st.back(); st.pop_back();
        if (mark[k - lo]) { continue; }
        mark[k - lo] = 1;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = g->nodes[k]->src[s];
            if (!src) { continue; }
            const auto it = idx.find(src);
            if (it != idx.end() && it->second >= lo && it->second <= hi) { st.push_back(it->second); }
        }
    }
    if (!mark[0]) { return false; }
    for (int k = lo; k <= hi; ++k) {
        if (!mark[k - lo] && !mfd_is_view(g->nodes[k])) { return false; }
    }
    for (int k = hi + 1; k < g->n_nodes; ++k) {
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = g->nodes[k]->src[s];
            // WHY (review2 R2-1): a later node that reads a VIEW of a block intermediate (the per-expert views of build_moe_ffn's
            // weighted experts, read by every add after the first) reads that intermediate; looking only at the direct source let
            // the block close at the first add of the chain, which then skipped the nodes the remaining adds still read.
            while (src && mfd_is_view(src) && src->src[0] && idx.count(src->src[0])) { src = src->src[0]; }
            const auto it = src ? idx.find(src) : idx.end();
            if (it != idx.end() && it->second >= lo && it->second < hi && mark[it->second - lo] && src != extra_out) { return false; }
        }
    }
    return true;
}
