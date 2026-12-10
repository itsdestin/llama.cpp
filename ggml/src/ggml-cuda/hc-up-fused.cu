#include "hc-up-fused.cuh"
#include "vecdotq.cuh"
#include "unary.cuh"
#include "ggml-impl.h"

#include <cstdlib>
#include <unordered_map>
#include <vector>

#define HCF_HC      4
#define HCF_WARPS   8
#define HCF_THREADS (HCF_WARPS * 32)

// one q8_1 block (32 values, one per lane); same arithmetic as quantize_q8_1
static __device__ __forceinline__ void hcf_q8_block(block_q8_1 * y, const float xi, const int lane) {
    const float amax = warp_reduce_max<32>(fabsf(xi));
    const float d    = amax / 127.0f;
    const int8_t q   = amax == 0.0f ? 0 : roundf(xi / d);
    const int   sum  = warp_reduce_sum<32>((int) q);
    y->qs[lane] = q;
    if (lane == 0) { y->ds = make_half2(d, d * sum); }
}



struct hcu_args {
    const float * lo; const float * xn; float * mixed;
    const char * wup; size_t rup;
    int n_embd, n_lo;
    float s_lo, pre_scale;
};

// Q8_0 only (what Qwen4's hc_up is). Each lane owns one 34-byte weight block of each of the four rows (lane/4 = block, lane%4 = 8 of its 32 values),
// so all loads are issued FIRST; the scale+silu+quantize of lo then runs while they are in flight, and the dots come last.
static __global__ void __launch_bounds__(HCF_THREADS) hc_up_fused_kernel(const hcu_args p) {
    extern __shared__ block_q8_1 smem_y[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int ne = p.n_embd;
    const int e = blockIdx.x * HCF_WARPS + warp;   // one element e per warp: its four gate rows (one per stream)
    const int kbx = lane / 4, kqs = 2 * (lane % 4);
    int   wv[HCF_HC][2];
    float wd[HCF_HC], xv[HCF_HC];
#pragma unroll
    for (int s = 0; s < HCF_HC; ++s) {
        const block_q8_0 * b = (const block_q8_0 *) (p.wup + (size_t) (s * ne + e) * p.rup) + kbx;
        wv[s][0] = get_int_b2(b->qs, kqs); wv[s][1] = get_int_b2(b->qs, kqs + 1); wd[s] = __half2float(b->d);
        xv[s] = p.xn[s * ne + e];
    }
    for (int b = warp; b < p.n_lo / QK8_1; b += HCF_WARPS) {
        hcf_q8_block(smem_y + b, ggml_cuda_op_silu_single(p.lo[b * QK8_1 + lane] * p.s_lo), lane);
    }
    __syncthreads();
    const block_q8_1 * y = smem_y + kbx;
    const int u0 = get_int_b4(y->qs, kqs), u1 = get_int_b4(y->qs, kqs + 1);
    const float dy = __low2float(y->ds);
    float sum = 0.0f;
#pragma unroll
    for (int s = 0; s < HCF_HC; ++s) {
        const float g = warp_reduce_sum<32>(wd[s] * dy * (float) ggml_cuda_dp4a(wv[s][0], u0, ggml_cuda_dp4a(wv[s][1], u1, 0)));
        sum += xv[s] * (1.0f / (1.0f + expf(-g)));
    }
    if (lane == 0) { p.mixed[e] = p.pre_scale * sum; }
}

static bool hcu_is_view(const ggml_tensor * t) { return t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE; }
static const ggml_tensor * hcu_strip(const ggml_tensor * t) { while (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW) { t = t->src[0]; } return t; }
static bool hcu_overlap(const void * a, size_t an, const void * b, size_t bn) { return (const char *) a < (const char *) b + bn && (const char *) b < (const char *) a + an; }

// WHY: GGML_CUDA_HCU_DEBUG=1 prints the number of the matcher check that rejected a candidate
static int hcu_fail(int line) { static const bool dbg = getenv("GGML_CUDA_HCU_DEBUG") != nullptr; if (dbg) { fprintf(stderr, "hcu fail %d\n", line); } return -1; }

// Graph order: SCALE(view of the hc_down output) -> SILU -> MUL_MAT(W_up) -> DSV4_HC_PRE(gated; reads the normed streams and the gate).
// Returns the index of the HC_PRE, or -1.
static int hcu_match(const ggml_cgraph * g, int lo, hcu_args * a) {
    const ggml_tensor * sc = g->nodes[lo];
    if (sc->op != GGML_OP_SCALE || sc->type != GGML_TYPE_F32 || ggml_get_op_params_f32(sc, 1) != 0.0f) { return hcu_fail(1); }
    int hi = -1;
    for (int k = lo + 1; k < std::min(g->n_nodes, lo + 8); ++k) {
        const ggml_tensor * t = g->nodes[k];
        if (t->op == GGML_OP_DSV4_HC_PRE) { hi = k; break; }
        if (t->op != GGML_OP_UNARY && t->op != GGML_OP_MUL_MAT && !hcu_is_view(t)) { break; }
    }
    if (hi < 0) { return hcu_fail(2); }
    const ggml_tensor * pre = g->nodes[hi];
    if (ggml_get_op_params_i32(pre, 1) == 0) { return hcu_fail(3); }
    const ggml_tensor * silu = nullptr, * mm = nullptr;
    int n_un = 0, n_mm = 0;
    for (int k = lo + 1; k < hi; ++k) {
        const ggml_tensor * t = g->nodes[k];
        if (t->op == GGML_OP_UNARY) { silu = t; n_un++; } else if (t->op == GGML_OP_MUL_MAT) { mm = t; n_mm++; } else if (!hcu_is_view(t)) { return hcu_fail(4); }
    }
    if (n_un != 1 || n_mm != 1 || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) { return hcu_fail(5); }
    const ggml_tensor * dn = hcu_strip(sc->src[0]);          // the hc_down matmul (its first n_lo floats are lo)
    const ggml_tensor * xn = hcu_strip(pre->src[0]);         // the normed streams
    const int ne = (int) xn->ne[0], n_lo = (int) mm->src[0]->ne[0];
    const ggml_tensor * w = mm->src[0];
    const bool bad[] = {
        hcu_strip(silu->src[0]) != sc, hcu_strip(mm->src[1]) != silu, hcu_strip(pre->src[1]) != mm,
        dn->op != GGML_OP_MUL_MAT || dn->type != GGML_TYPE_F32 || !ggml_is_contiguous(dn), sc->src[0]->op != GGML_OP_VIEW || sc->src[0]->view_offs != 0 || sc->src[0]->ne[0] != n_lo,
        xn->type != GGML_TYPE_F32 || !ggml_is_contiguous(xn) || xn->ne[1] != HCF_HC || xn->ne[2] != 1 || xn->ne[3] != 1,
        mm->type != GGML_TYPE_F32 || w->ne[1] != (int64_t) ne * HCF_HC || w->ne[2] != 1 || w->ne[3] != 1 || w->type != GGML_TYPE_Q8_0 || n_lo != 256,
        pre->type != GGML_TYPE_F32 || !ggml_is_contiguous(pre) || pre->ne[0] != ne || pre->ne[1] != 1,
        sc->type != GGML_TYPE_F32 || ne % HCF_WARPS != 0,
    };
    for (size_t q = 0; q < sizeof(bad) / sizeof(bad[0]); ++q) { if (bad[q]) { return hcu_fail(100 + (int) q); } }
    if (n_lo / QK8_1 > HCF_WARPS * 8) { return hcu_fail(20); }
    // the output may not share memory with an input the kernel still reads (the allocator may reuse the hc_down output once the SCALE has read it)
    if (hcu_overlap(pre->data, ggml_nbytes(pre), dn->data, (size_t) n_lo * sizeof(float)) || hcu_overlap(pre->data, ggml_nbytes(pre), xn->data, ggml_nbytes(xn))) { return hcu_fail(21); }
    // nothing after HC_PRE may read the silu or the gate (they are never written)
    std::unordered_map<const ggml_tensor *, int> idx;
    for (int k = lo; k < hi; ++k) { idx[g->nodes[k]] = k; }
    for (int k = hi + 1; k < g->n_nodes; ++k) {
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = g->nodes[k]->src[s];
            while (src && hcu_is_view(src) && src->src[0] && idx.count(src->src[0])) { src = src->src[0]; }
            if (src && idx.count(src)) { return hcu_fail(22); }
        }
    }
    if (a) {
        a->lo = (const float *) dn->data; a->xn = (const float *) xn->data; a->mixed = (float *) pre->data;
        a->wup = (const char *) w->data; a->rup = w->nb[1]; a->n_embd = ne; a->n_lo = n_lo;
        a->s_lo = ggml_get_op_params_f32(sc, 0); a->pre_scale = ggml_get_op_params_f32(pre, 0);
    }
    return hi;
}

int ggml_cuda_try_fuse_hc_up(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i) {
    // WHY: OFF by default. Full-model KLD vs the unfused path was 0.017 at -ub 1 although the op tests match to rounding; until the batch-1 KLD floor
    // is known (calibration controls) it stays opt-in via GGML_CUDA_HC_UP_FUSED=1.
    static const bool enabled = [] { const char * e = getenv("GGML_CUDA_HC_UP_FUSED"); return e && atoi(e) != 0; }();
    if (!enabled || !GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[ctx->device].cc)) { return 0; }
    hcu_args a = {};
    const int hi = hcu_match(cgraph, i, &a);
    if (hi < 0) { return 0; }
    const size_t smem = (size_t) a.n_lo / QK8_1 * sizeof(block_q8_1);
    hc_up_fused_kernel<<<(a.n_embd + HCF_WARPS - 1) / HCF_WARPS, HCF_THREADS, smem, ctx->stream()>>>(a);
    CUDA_CHECK(cudaGetLastError());
    return hi - i;
}
