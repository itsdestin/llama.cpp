#include "hc-mix-decode.cuh"
#include "fused-region.cuh"
#include "unary.cuh"

#include <cstdlib>

// Two phases and one grid barrier (see fused-region.cuh for the phase library, moe-ffn-decode.cu for the idea):
//   A: every block computes the per-stream rms scale, quantizes xn (hc*n_embd values) to q8_1 in LDS, then the
//      n_lo+hc rows of W_down_inject are dotted with the K axis split in HCM_CHUNKS pieces (a 260-row GEMV with K = 8192 is
//      latency bound with one warp per row) -> partial sums in scratch                             [barrier]
//   B: every block sums the partials in a fixed order, applies the scale and SiLU, quantizes lo to q8_1, and each warp
//      computes the hc gate rows of two elements, forms mixed[e] = pre_scale * sum_s xn*sigmoid(gate) and stores it.
//      Block 0 also stores the [lo | inject] vector the unfused SCALE node would have written.
#define HCM_CHUNKS 8
#define HCM_HC     4

struct hcm_dev {
    const float * x; const float * wn; float * mixed; float * lo_inject; float * part; mfd_bar bar;
    const char * wdi; const char * wup; size_t rdi, rup;
    int tdi, tup, n_embd, n_lo;
    float eps, s1, pre_scale;
};

__launch_bounds__(MFD_THREADS, 1)
static __global__ void hc_mix_decode_kernel(const hcm_dev p) {
    extern __shared__ block_q8_1 smem_y[];
    __shared__ float rr[HCM_HC];

    if (mfd_poisoned(p.bar)) { return; }  // WHY (hangreview H2): never enter a barrier whose words an earlier timeout left dirty
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int nw = gridDim.x * MFD_WARPS, gw = warp * gridDim.x + blockIdx.x;
    const int ne = p.n_embd, hc_dim = HCM_HC * p.n_embd, n_rows = p.n_lo + HCM_HC;

    // ---- phase A
    if (warp < HCM_HC) {
        float s = 0.0f;
        for (int k = lane * 4; k < ne; k += 128) {
            const float4 v = *(const float4 *) (p.x + warp * ne + k);
            s += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        s = warp_reduce_sum<32>(s);
        if (lane == 0) { rr[warp] = rsqrtf(s / ne + p.eps); }
    }
    __syncthreads();
    for (int b = warp; b < hc_dim / QK8_1; b += MFD_WARPS) {
        const int i = b * QK8_1 + lane;
        mfd_q8_block(smem_y + b, __fmul_rn(__fmul_rn(p.x[i], rr[i / ne]), p.wn[i]), lane);  // (x*rms)*w as the two graph nodes
    }
    __syncthreads();
    {
        const int chunk_len = hc_dim / HCM_CHUNKS, qk = mfd_qk(p.tdi);
        const int nblk = chunk_len / qk;
        for (int item = gw; item < n_rows / MFD_RD * HCM_CHUNKS; item += nw) {
            const int c = item % HCM_CHUNKS, row = (item / HCM_CHUNKS) * MFD_RD;
            const char * rp[1] = { p.wdi + (size_t) row * p.rdi + (size_t) c * nblk * mfd_bsz(p.tdi) };
            const block_q8_1 * y[1] = { smem_y + c * chunk_len / QK8_1 };
            float acc[1][MFD_RD] = {};
            mfd_dots_t<1, MFD_RD>(p.tdi, rp, p.rdi, y, nblk, lane, acc);
#pragma unroll
            for (int r = 0; r < MFD_RD; ++r) {
                const float v = warp_reduce_sum<32>(acc[0][r]);
                if (lane == 0) { p.part[(row + r) * HCM_CHUNKS + c] = v; }
            }
        }
    }
    if (!mfd_grid_sync(p.bar)) { return; }

    // ---- phase B
    const auto row_sum = [&](int row) {
        float v = 0.0f;
#pragma unroll
        for (int c = 0; c < HCM_CHUNKS; ++c) { v += p.part[row * HCM_CHUNKS + c]; }
        return v * p.s1;
    };
    for (int b = warp; b < p.n_lo / QK8_1; b += MFD_WARPS) {
        const float v = row_sum(b * QK8_1 + lane);
        mfd_q8_block(smem_y + b, ggml_cuda_op_silu_single(v), lane);
    }
    if (blockIdx.x == 0) {
        for (int row = threadIdx.x; row < n_rows; row += MFD_THREADS) { p.lo_inject[row] = row_sum(row); }
    }
    __syncthreads();
    {
        const int nblk = p.n_lo / mfd_qk(p.tup);
        for (int e0 = gw * MFD_RD; e0 < ne; e0 += nw * MFD_RD) {
            const char * rp[HCM_HC]; const block_q8_1 * y[HCM_HC];
            float acc[HCM_HC][MFD_RD] = {};
#pragma unroll
            for (int s = 0; s < HCM_HC; ++s) { rp[s] = p.wup + (size_t) (s * ne + e0) * p.rup; y[s] = smem_y; }
            mfd_dots_t<HCM_HC, MFD_RD>(p.tup, rp, p.rup, y, nblk, lane, acc);
#pragma unroll
            for (int r = 0; r < MFD_RD; ++r) {
                float sum = 0.0f;
#pragma unroll
                for (int s = 0; s < HCM_HC; ++s) {
                    const float g  = warp_reduce_sum<32>(acc[s][r]);
                    const int   i  = s * ne + e0 + r;
                    const float xn = __fmul_rn(p.x[i], rr[s]) * p.wn[i];
                    sum += xn * (1.0f / (1.0f + expf(-g)));
                }
                if (lane == 0) { p.mixed[e0 + r] = p.pre_scale * sum; }
            }
        }
    }
}

static bool hcm_supported(const ggml_cuda_hc_mix_decode_args & a, int cc) {
    const int hc_dim = a.hc * a.n_embd;
    return GGML_CUDA_CC_IS_RDNA3_5(cc) && a.hc == HCM_HC && a.n_embd % 128 == 0 && (a.n_lo + a.hc) % MFD_RD == 0 && a.n_embd % MFD_RD == 0 &&
           a.n_lo % 32 == 0 && a.n_lo <= hc_dim /* WHY (hangreview): phase B reuses the hc_dim-sized LDS for lo; larger n_lo would write past it */ && hc_dim % (HCM_CHUNKS * 256) == 0 && mfd_type_ok(a.t_di) && mfd_type_ok(a.t_up) &&
           mfd_qk_ok(a.t_di, hc_dim / HCM_CHUNKS) && mfd_qk_ok(a.t_up, a.n_lo) &&
           (uintptr_t) a.x % 16 == 0 && hc_dim / QK8_1 * sizeof(block_q8_1) <= 32768;
}

static void hcm_run(ggml_backend_cuda_context & ctx, const ggml_cuda_hc_mix_decode_args & a) {
    const int n_rows = a.n_lo + a.hc, hc_dim = a.hc * a.n_embd;
    ggml_cuda_pool_alloc<float> part(ctx.pool(), (size_t) n_rows * HCM_CHUNKS);
    hcm_dev p = {};
    p.x = a.x; p.wn = a.w_norm; p.mixed = a.mixed; p.lo_inject = a.lo_inject; p.part = part.get(); p.bar = ggml_cuda_region_barrier(ctx.device);
    p.wdi = a.w_di; p.wup = a.w_up; p.rdi = a.r_di; p.rup = a.r_up; p.tdi = a.t_di; p.tup = a.t_up;
    p.n_embd = a.n_embd; p.n_lo = a.n_lo; p.eps = a.eps; p.s1 = a.s1; p.pre_scale = a.pre_scale;
    const size_t smem = (size_t) hc_dim / QK8_1 * sizeof(block_q8_1);
    const int grid = mfd_grid(ctx.device, hc_mix_decode_kernel, smem);
    hc_mix_decode_kernel<<<grid, MFD_THREADS, smem, ctx.stream()>>>(p);
    CUDA_CHECK(cudaGetLastError());
}

// Matcher: RMS_NORM -> MUL(w) -> MUL_MAT(down_inject) -> SCALE -> (views) -> SILU -> MUL_MAT(up) -> DSV4_HC_PRE(gated)
static bool hcm_try_region(const ggml_cgraph * g, const std::unordered_map<const ggml_tensor *, int> & idx, int lo, int hi,
        ggml_cuda_hc_mix_decode_args & a) {
    const ggml_tensor * rms = g->nodes[lo], * pre = g->nodes[hi];
    if (pre->op != GGML_OP_DSV4_HC_PRE || ggml_get_op_params_i32(pre, 1) == 0) { return false; }
    // find the SCALE node first: it is the second result (its views are read after the region)
    const ggml_tensor * scale1 = nullptr;
    for (int k = lo; k < hi; ++k) { if (g->nodes[k]->op == GGML_OP_SCALE) { scale1 = g->nodes[k]; } }
    if (!scale1) { return false; }
    std::vector<char> mark;
    if (!mfd_close(g, idx, lo, hi, mark, scale1)) { return false; }
    const ggml_tensor * mulw = nullptr, * mm_a = nullptr, * mm_b = nullptr, * silu = nullptr;
    int n_rms = 0, n_mul = 0, n_mm = 0, n_scale = 0, n_un = 0, n_pre = 0;
    for (int k = lo; k <= hi; ++k) {
        const ggml_tensor * t = g->nodes[k];
        if (!mark[k - lo]) { continue; }
        switch (t->op) {
            case GGML_OP_RMS_NORM: n_rms++; break;
            case GGML_OP_MUL: n_mul++; mulw = t; break;
            case GGML_OP_MUL_MAT: n_mm++; (mm_a ? mm_b : mm_a) = t; break;
            case GGML_OP_SCALE: n_scale++; break;
            case GGML_OP_UNARY: n_un++; silu = t; break;
            case GGML_OP_DSV4_HC_PRE: n_pre++; break;
            case GGML_OP_VIEW: case GGML_OP_RESHAPE: break;
            default: return false;
        }
    }
    if (n_rms != 1 || n_mul != 1 || n_mm != 2 || n_scale != 1 || n_un != 1 || n_pre != 1 || !mm_a || !mm_b || !silu ||
            ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) { return false; }
    // the order of the two MUL_MATs in the graph is not guaranteed: the down_inject one reads the normed streams
    const ggml_tensor * mm1 = mfd_strip(mm_a->src[1]) == mulw ? mm_a : mm_b, * mm2 = mm1 == mm_a ? mm_b : mm_a;
    const ggml_tensor * x = rms->src[0], * wn = mulw->src[0] == rms ? mulw->src[1] : mulw->src[0];
    const int ne = (int) x->ne[0], hc = (int) x->ne[1];
    if (mfd_strip(mm1->src[1]) != mulw || mfd_strip(mm2->src[1]) != silu || scale1->src[0] != mm1 || mfd_strip(silu->src[0]) != scale1 ||
            mfd_strip(pre->src[0]) != mulw || mfd_strip(pre->src[1]) != mm2 || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) ||
            x->ne[2] != 1 || x->ne[3] != 1 || wn->type != GGML_TYPE_F32 || !ggml_is_contiguous(wn) || wn->ne[0] != ne || wn->ne[1] != hc ||
            mm1->src[0]->ne[0] != (int64_t) ne * hc || mm2->src[0]->ne[1] != (int64_t) ne * hc || mm2->src[0]->ne[0] != mm1->src[0]->ne[1] - hc ||
            mm1->src[0]->ne[2] != 1 || mm2->src[0]->ne[2] != 1 || mm1->type != GGML_TYPE_F32 || mm2->type != GGML_TYPE_F32 ||
            pre->type != GGML_TYPE_F32 || !ggml_is_contiguous(pre) || pre->ne[0] != ne || pre->ne[1] != 1 || scale1->type != GGML_TYPE_F32 ||
            ggml_get_op_params_f32(scale1, 1) != 0.0f) { return false; }
    a.x = (const float *) x->data; a.w_norm = (const float *) wn->data; a.mixed = (float *) pre->data; a.lo_inject = (float *) scale1->data;
    a.n_embd = ne; a.hc = hc; a.n_lo = (int) mm2->src[0]->ne[0];
    a.eps = ggml_get_op_params_f32(rms, 0); a.s1 = ggml_get_op_params_f32(scale1, 0); a.pre_scale = ggml_get_op_params_f32(pre, 0);
    a.w_di = (const char *) mm1->src[0]->data; a.t_di = mm1->src[0]->type; a.r_di = mm1->src[0]->nb[1];
    a.w_up = (const char *) mm2->src[0]->data; a.t_up = mm2->src[0]->type; a.r_up = mm2->src[0]->nb[1];
    // outputs may not overwrite external inputs
    const auto overlaps = [](const ggml_tensor * p, const ggml_tensor * q) {
        return p->data && q->data && (const char *) p->data < (const char *) q->data + ggml_nbytes(q) && (const char *) q->data < (const char *) p->data + ggml_nbytes(p);
    };
    for (const ggml_tensor * o : { pre, scale1 }) { if (overlaps(o, x) || overlaps(o, wn)) { return false; } }
    return true;
}

int ggml_cuda_match_hc_mix_decode(const ggml_cgraph * g, int i, int cc, ggml_cuda_hc_mix_decode_args * out) {
    // WHY: OFF unless =1. The grid barrier hung the GPU once (r3-barrier.md); a region kernel must never run unless asked for.
    static const bool enabled = [] { const char * e = getenv("GGML_CUDA_HC_MIX_DECODE"); return e && atoi(e) != 0; }();
    const ggml_tensor * rms = g->nodes[i];
    if (!enabled || !GGML_CUDA_CC_IS_RDNA3_5(cc) || rms->op != GGML_OP_RMS_NORM || rms->type != GGML_TYPE_F32 || rms->ne[1] != HCM_HC || rms->ne[2] != 1) {
        return -1;
    }
    std::unordered_map<const ggml_tensor *, int> idx;
    int hi = -1;  // the closing DSV4_HC_PRE: scan only over the ops of the chain
    for (int k = i + 1; k < std::min(g->n_nodes, i + 24); ++k) {
        const ggml_tensor * t = g->nodes[k];
        if (t->op == GGML_OP_DSV4_HC_PRE) { hi = k; break; }
        if (t->op != GGML_OP_MUL && t->op != GGML_OP_MUL_MAT && t->op != GGML_OP_SCALE && t->op != GGML_OP_UNARY && !mfd_is_view(t)) { break; }
    }
    if (hi < 0) { return -1; }
    for (int k = i; k <= hi; ++k) { idx[g->nodes[k]] = k; }
    ggml_cuda_hc_mix_decode_args a;
    if (hcm_try_region(g, idx, i, hi, a) && hcm_supported(a, cc)) {
        if (out) { *out = a; }
        return hi;
    }
    return -1;
}

int ggml_cuda_try_fuse_hc_mix_decode(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i) {
    if (ctx->region) { return 0; }  // WHY (review2 R2-2): see ggml_cuda_try_fuse_moe_ffn_decode
    ggml_cuda_hc_mix_decode_args a;
    const int hi = ggml_cuda_match_hc_mix_decode(cgraph, i, ggml_cuda_info().devices[ctx->device].cc, &a);
    if (hi < 0) { return 0; }
    hcm_run(*ctx, a);
    return hi - i;
}
