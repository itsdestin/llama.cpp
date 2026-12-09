#include "moe-ffn-decode.cuh"
#include "fused-region.cuh"
#include "unary.cuh"

#include "ggml-impl.h"

#include <cmath>
#include <cstdlib>
#include <mutex>
#include <unordered_map>
#include <vector>

// Fused single-token MoE FFN. Persistent-style: ONE grid, MFD_BLOCKS blocks that are all resident at once, with
// software grid barriers between the three dependent phases. A barrier costs about as much as a launch gap but
// replaces the ~14 launches (router, softmax, top-k, norm, 3 quantizes, 2 MMVQ, reduction, shared expert, gate...)
// of the unfused graph, and the weights of the next phase are prefetched while a block waits.
//   phase A: router rows (and shared gate row) -> logits          [barrier]
//   phase B: every block redoes softmax/top-k (256 floats), quantizes x to q8_1 in smem, then
//            h[slot][row] = silu(gate.x) * (up.x) for routed slots and the shared slot  [barrier]
//   phase C: every block quantizes h to q8_1 in smem; each warp owns MFD_RD output rows and sums
//            w[slot] * down[slot].h in a fixed order (deterministic), writes dst.
// Only requires wave32 (RDNA3/3.5); the host refuses everything else.

struct mfd_dev {
    const float * x; const float * router; float * dst; const float * sh_inp;
    const char * g, * u, * d, * sg, * su, * sd;
    size_t g_e, g_r, u_e, u_r, d_e, d_r, sg_r, su_r, sd_r;
    int tg, tu, td, tsg, tsu, tsd;
    int n_embd, n_ff, n_ff_sh, n_expert, n_used, hs;  // hs = h slot stride (floats)
    bool sigmoid_gate, norm_w, has_shared; float w_scale;
    float * logits; float * h; mfd_bar bar;
};

__launch_bounds__(MFD_THREADS, 1)
static __global__ void moe_ffn_decode_kernel(const mfd_dev p) {
    extern __shared__ block_q8_1 smem_y[];
    __shared__ int   sid[MFD_GROUP * 4];
    __shared__ float sw[MFD_GROUP * 4 + 1];  // routed weights, then the shared-expert weight

    if (mfd_poisoned(p.bar)) { return; }  // WHY (hangreview H2): never enter a barrier whose words an earlier timeout left dirty
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nw   = gridDim.x * MFD_WARPS;
    const int gw   = warp * gridDim.x + blockIdx.x;  // interleaved so neighbouring warps sit on different blocks/CUs
    const int ns   = p.n_used + (p.has_shared ? 1 : 0);

    // ---- phase A: router logits (+ shared gate logit at index n_expert)
    for (int row = gw; row < p.n_expert + (p.sh_inp ? 1 : 0); row += nw) {
        const float * w = row < p.n_expert ? p.router + (size_t) row * p.n_embd : p.sh_inp;
        float s = 0.0f;
        for (int k = lane * 4; k < p.n_embd; k += 128) {
            const float4 a = *(const float4 *) (w + k), b = *(const float4 *) (p.x + k);
            s += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
        s = warp_reduce_sum<32>(s);
        if (lane == 0) {
            p.logits[row] = s;
        }
    }
    if (!mfd_grid_sync(p.bar)) { return; }

    // ---- phase B: gating, top-k, weights (redundantly in every block: 256 floats, cheaper than a barrier)
    if (warp == 0) {
        constexpr int PER = 8;  // n_expert <= 256
        float v[PER];
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            const int e = lane + 32 * j;
            v[j] = e < p.n_expert ? p.logits[e] : -INFINITY;
        }
        if (p.sigmoid_gate) {
#pragma unroll
            for (int j = 0; j < PER; ++j) { v[j] = lane + 32 * j < p.n_expert ? 1.0f / (1.0f + expf(-v[j])) : -1.0f; }
        } else {
            float mx = v[0];
#pragma unroll
            for (int j = 1; j < PER; ++j) { mx = fmaxf(mx, v[j]); }
            mx = warp_reduce_max<32>(mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < PER; ++j) { v[j] = lane + 32 * j < p.n_expert ? expf(v[j] - mx) : -1.0f; sum += fmaxf(v[j], 0.0f); }
            sum = warp_reduce_sum<32>(sum);
#pragma unroll
            for (int j = 0; j < PER; ++j) { v[j] = v[j] < 0.0f ? -1.0f : v[j] / sum; }
        }
        float wsum = 0.0f;
        for (int s = 0; s < p.n_used; ++s) {
            float bv = -2.0f; int bi = 0x7fffffff;  // WHY (review2 R2-3): NaN logits never compare greater, bi would stay out of range
#pragma unroll
            for (int j = 0; j < PER; ++j) { if (v[j] > bv) { bv = v[j]; bi = lane + 32 * j; } }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {  // argmax, ties go to the lower expert id
                const float ov = ggml_cuda_shfl_xor(bv, o, 32); const int oi = ggml_cuda_shfl_xor(bi, o, 32);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (bi % 32 == lane) {
#pragma unroll
                for (int j = 0; j < PER; ++j) { if (j == bi / 32) { v[j] = -1.0f; } }
            }
            if (lane == 0) { sid[s] = min(bi, p.n_expert - 1); sw[s] = bv; }
            wsum += bv;
        }
        if (lane == 0) {
            const float denom = p.norm_w ? fmaxf(wsum, 6.103515625e-5f) : 1.0f;
            for (int s = 0; s < p.n_used; ++s) { sw[s] = sw[s] / denom * p.w_scale; }
            sw[p.n_used] = p.sh_inp ? 1.0f / (1.0f + expf(-p.logits[p.n_expert])) : 1.0f;
        }
    }
    mfd_quant(smem_y, p.x, p.n_embd, warp, lane);
    __syncthreads();

    // gate/up rows: items are (slot, MFD_RD rows), slot-major; the shared slot comes last. gate and up are dotted
    // together (same type, same x) so four weight streams are in flight per lane.
    {
        const int n_routed_items = p.n_used * (p.n_ff / MFD_RD);
        const int n_items        = n_routed_items + (p.has_shared ? p.n_ff_sh / MFD_RD : 0);
        for (int item = gw; item < n_items; item += nw) {
            const bool shared = item >= n_routed_items;
            const int  slot   = shared ? p.n_used : item / (p.n_ff / MFD_RD);
            const int  row    = (shared ? item - n_routed_items : item - slot * (p.n_ff / MFD_RD)) * MFD_RD;
            const char * rp[2]; const block_q8_1 * y[2] = { smem_y, smem_y };
            float acc[2][MFD_RD] = {};
            int type, nblk; size_t rs;
            if (shared) {
                rp[0] = p.sg + (size_t) row * p.sg_r; rp[1] = p.su + (size_t) row * p.su_r;
                type = p.tsg; rs = p.sg_r;  // gate/up of the shared expert share type and row stride (host checks)
            } else {
                const size_t e = sid[slot];
                rp[0] = p.g + e * p.g_e + (size_t) row * p.g_r; rp[1] = p.u + e * p.u_e + (size_t) row * p.u_r;
                type = p.tg; rs = p.g_r;
            }
            nblk = p.n_embd / ((type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q8_0) ? 32 : 256);
            mfd_dots_t<2, MFD_RD>(type, rp, rs, y, nblk, lane, acc);
#pragma unroll
            for (int r = 0; r < MFD_RD; ++r) {
                const float g = warp_reduce_sum<32>(acc[0][r]);
                const float u = warp_reduce_sum<32>(acc[1][r]);
                if (lane == 0) {
                    p.h[slot * p.hs + row + r] = ggml_cuda_op_silu_single(g) * u;
                }
            }
        }
    }
    if (!mfd_grid_sync(p.bar)) { return; }

    // ---- phase C: down projections, weighted sum in fixed slot order
    block_q8_1 * yh = smem_y;  // reuse the smem region (x is no longer needed)
    __syncthreads();
    const int hb = p.hs / QK8_1;
    for (int s = 0; s < ns; ++s) {
        mfd_quant(yh + s * hb, p.h + s * p.hs, p.hs, warp, lane);
    }
    __syncthreads();

    for (int r0 = gw * MFD_RD; r0 < p.n_embd; r0 += nw * MFD_RD) {
        float total[MFD_RD] = {0.0f};
        for (int s0 = 0; s0 < p.n_used; s0 += MFD_GROUP) {
            const char * rp[MFD_GROUP]; const block_q8_1 * y[MFD_GROUP];
            float acc[MFD_GROUP][MFD_RD] = {};
#pragma unroll
            for (int j = 0; j < MFD_GROUP; ++j) {
                const int s = min(s0 + j, p.n_used - 1);  // clamped duplicates are computed but not added
                rp[j] = p.d + (size_t) sid[s] * p.d_e + (size_t) r0 * p.d_r;
                y[j]  = yh + s * hb;
            }
            const int nblk = p.n_ff / ((p.td == GGML_TYPE_Q4_0 || p.td == GGML_TYPE_Q8_0) ? 32 : 256);
            mfd_dots_t<MFD_GROUP, MFD_RD>(p.td, rp, p.d_r, y, nblk, lane, acc);
#pragma unroll
            for (int j = 0; j < MFD_GROUP; ++j) {
#pragma unroll
                for (int r = 0; r < MFD_RD; ++r) {
                    const float v = warp_reduce_sum<32>(acc[j][r]);
                    if (s0 + j < p.n_used) { total[r] += sw[s0 + j] * v; }
                }
            }
        }
        if (p.has_shared) {
            const char * rp[1] = { p.sd + (size_t) r0 * p.sd_r };
            const block_q8_1 * y[1] = { yh + p.n_used * hb };
            float acc[1][MFD_RD] = {};
            const int nblk = p.n_ff_sh / ((p.tsd == GGML_TYPE_Q4_0 || p.tsd == GGML_TYPE_Q8_0) ? 32 : 256);
            mfd_dots_t<1, MFD_RD>(p.tsd, rp, p.sd_r, y, nblk, lane, acc);
#pragma unroll
            for (int r = 0; r < MFD_RD; ++r) { total[r] += sw[p.n_used] * warp_reduce_sum<32>(acc[0][r]); }
        }
        if (lane == 0) {
#pragma unroll
            for (int r = 0; r < MFD_RD; ++r) { p.dst[r0 + r] = total[r]; }
        }
    }
}

// The barrier words live for the whole process; they are zeroed once and every use leaves them zeroed again.
// Allocated at backend init (ggml_cuda_region_init) so no cudaMalloc happens during graph capture;
// the lazy path below only exists as a safety net.
static unsigned * g_mfd_bar[GGML_CUDA_MAX_DEVICES] = {};
static unsigned * g_mfd_err_host[GGML_CUDA_MAX_DEVICES] = {};  // mapped pinned: the kernel writes, the host polls without a sync
static unsigned * g_mfd_err_dev[GGML_CUDA_MAX_DEVICES] = {};
static std::mutex g_mfd_mu;

void ggml_cuda_region_init(int device) {
    std::lock_guard<std::mutex> lock(g_mfd_mu);
    if (!g_mfd_bar[device] && GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[device].cc)) {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaMalloc(&g_mfd_bar[device], 256));
        CUDA_CHECK(cudaMemset(g_mfd_bar[device], 0, 256));
        CUDA_CHECK(cudaHostAlloc((void **) &g_mfd_err_host[device], 64, cudaHostAllocMapped));
        *(volatile unsigned *) g_mfd_err_host[device] = 0;
        CUDA_CHECK(cudaHostGetDevicePointer((void **) &g_mfd_err_dev[device], g_mfd_err_host[device], 0));
    }
}

void ggml_cuda_region_check(int device) {
    if (g_mfd_err_host[device] && *(volatile unsigned *) g_mfd_err_host[device] != 0) {
        GGML_ABORT("fused region kernel gave up waiting at a grid barrier (a block of the grid was never scheduled or "
                   "the barrier state is corrupt). Output is invalid. Re-run with GGML_CUDA_MOE_FFN_DECODE=0 GGML_CUDA_HC_MIX_DECODE=0");
    }
}

mfd_bar ggml_cuda_region_barrier(int device) {
    ggml_cuda_region_init(device);
    ggml_cuda_region_check(device);
    return { g_mfd_bar[device], g_mfd_err_dev[device] };
}

bool ggml_cuda_moe_ffn_decode_supported(const ggml_cuda_moe_ffn_decode_args & a, int cc) {
    if (!GGML_CUDA_CC_IS_RDNA3_5(cc)) {  // RDNA3.5 is wave32, which the kernel assumes
        return false;
    }
    const bool sh = a.sh_up.p != nullptr;
    const int  hs = std::max(a.n_ff, sh ? a.n_ff_sh : 0);
    bool ok = a.n_embd % 128 == 0 && a.n_expert <= 256 && a.n_used >= 1 && a.n_used <= 16 && a.n_ff % 32 == 0 &&
              a.n_embd % MFD_RD == 0 && a.n_ff % MFD_RD == 0 && a.gate.type == a.up.type && a.gate.rstride == a.up.rstride && hs % 32 == 0 && (a.n_used + sh) * hs / 32 + a.n_embd / 32 < 1024 &&
              mfd_type_ok(a.gate.type) && mfd_type_ok(a.up.type) && mfd_type_ok(a.down.type) &&
              mfd_qk_ok(a.gate.type, a.n_embd) && mfd_qk_ok(a.up.type, a.n_embd) && mfd_qk_ok(a.down.type, a.n_ff);
    if (sh) {
        ok = ok && mfd_type_ok(a.sh_gate.type) && mfd_type_ok(a.sh_up.type) && mfd_type_ok(a.sh_down.type) &&
             a.n_ff_sh % 32 == 0 && a.n_ff_sh % MFD_RD == 0 && a.sh_gate.type == a.sh_up.type && a.sh_gate.rstride == a.sh_up.rstride && mfd_qk_ok(a.sh_gate.type, a.n_embd) && mfd_qk_ok(a.sh_up.type, a.n_embd) &&
             mfd_qk_ok(a.sh_down.type, a.n_ff_sh);
    }
    return ok && ((uintptr_t) a.x % 16 == 0) && ((uintptr_t) a.router % 16 == 0) &&
           (a.sh_inp == nullptr || (uintptr_t) a.sh_inp % 16 == 0);
}

void ggml_cuda_moe_ffn_decode(ggml_backend_cuda_context & ctx, const ggml_cuda_moe_ffn_decode_args & a) {
    const bool sh = a.sh_up.p != nullptr;
    const int  hs = std::max(a.n_ff, sh ? a.n_ff_sh : 0);
    cudaStream_t stream = ctx.stream();

    ggml_cuda_pool_alloc<float> logits(ctx.pool(), a.n_expert + 1);
    ggml_cuda_pool_alloc<float> h(ctx.pool(), (size_t) (a.n_used + 1) * hs);

    mfd_dev p = {};
    p.x = a.x; p.router = a.router; p.dst = a.dst; p.sh_inp = a.sh_inp;
    p.g = a.gate.p; p.u = a.up.p; p.d = a.down.p; p.sg = a.sh_gate.p; p.su = a.sh_up.p; p.sd = a.sh_down.p;
    p.g_e = a.gate.estride; p.g_r = a.gate.rstride; p.u_e = a.up.estride; p.u_r = a.up.rstride;
    p.d_e = a.down.estride; p.d_r = a.down.rstride;
    p.sg_r = a.sh_gate.rstride; p.su_r = a.sh_up.rstride; p.sd_r = a.sh_down.rstride;
    p.tg = a.gate.type; p.tu = a.up.type; p.td = a.down.type; p.tsg = a.sh_gate.type; p.tsu = a.sh_up.type; p.tsd = a.sh_down.type;
    p.n_embd = a.n_embd; p.n_ff = a.n_ff; p.n_ff_sh = a.n_ff_sh; p.n_expert = a.n_expert; p.n_used = a.n_used; p.hs = hs;
    p.sigmoid_gate = a.sigmoid_gate; p.norm_w = a.norm_w; p.has_shared = sh; p.w_scale = a.w_scale;
    p.logits = logits.get(); p.h = h.get(); p.bar = ggml_cuda_region_barrier(ctx.device);

    // smem holds x as q8_1 first, then (reused) h of every slot as q8_1
    const size_t blocks = std::max<size_t>(a.n_embd / QK8_1, (size_t) (a.n_used + sh) * hs / QK8_1);
    const size_t smem   = blocks * sizeof(block_q8_1);
    // The software barrier needs EVERY block resident at once: mfd_grid never exceeds one block per multiprocessor
    // unless asked, and the barrier wait is bounded (mfd_grid_sync), so a wrong estimate aborts instead of hanging.
    const int grid = mfd_grid(ctx.device, moe_ffn_decode_kernel, smem);
    moe_ffn_decode_kernel<<<grid, MFD_THREADS, smem, stream>>>(p);
    CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------------------------------------------------
// Graph matcher: finds the whole build_moe_ffn() block (+ optional shared expert) of ONE token starting at the
// router matmul, by data flow rather than by a fixed node order, so it also works after graph_optimize reordering.
// Exactness is enforced: every non-view node between the router matmul and the final ADD must belong to the block,
// and nothing outside the block may read an intermediate.
static bool mfd_op_allowed(const ggml_tensor * t) {
    switch (t->op) {
        case GGML_OP_MUL_MAT: case GGML_OP_MUL_MAT_ID: case GGML_OP_SOFT_MAX: case GGML_OP_ARGSORT: case GGML_OP_GET_ROWS:
        case GGML_OP_SUM_ROWS: case GGML_OP_CLAMP: case GGML_OP_DIV: case GGML_OP_SCALE: case GGML_OP_GLU: case GGML_OP_MUL:
        case GGML_OP_ADD: case GGML_OP_VIEW: case GGML_OP_RESHAPE: case GGML_OP_PERMUTE: case GGML_OP_TRANSPOSE: return true;
        case GGML_OP_UNARY: return ggml_get_unary_op(t) == GGML_UNARY_OP_SIGMOID;
        default: return false;
    }
}

static ggml_cuda_mfd_mat mfd_mat(const ggml_tensor * w, size_t row_off = 0) {
    ggml_cuda_mfd_mat m;
    m.p = (const char *) w->data + row_off * w->nb[1]; m.type = w->type; m.estride = w->ne[2] > 1 ? w->nb[2] : 0; m.rstride = w->nb[1];
    return m;
}

// gate or up operand of the routed GLU: a MUL_MAT_ID, or one half-view of the merged gate_up MUL_MAT_ID
static const ggml_tensor * mfd_routed_operand(const ggml_tensor * t, size_t & row_off) {
    row_off = 0;
    if (t->op == GGML_OP_VIEW && t->src[0]->op == GGML_OP_MUL_MAT_ID) {
        row_off = t->view_offs / t->src[0]->nb[0];
        return t->src[0];
    }
    return t->op == GGML_OP_MUL_MAT_ID ? t : nullptr;
}

static bool mfd_try_region(const ggml_cgraph * g, const std::unordered_map<const ggml_tensor *, int> & idx, int lo, int hi,
        ggml_cuda_moe_ffn_decode_args & a) {
    const ggml_tensor * rt = g->nodes[lo];
    const ggml_tensor * fin = g->nodes[hi];
    std::vector<char> mark;
    if (!mfd_close(g, idx, lo, hi, mark, nullptr)) { return false; }
    int n_mm = 0, n_mmid = 0, n_add = 0, n_scale = 0, n_clamp = 0, n_div = 0, n_glu = 0, n_mul = 0, n_sig = 0, n_soft = 0;
    for (int k = lo; k <= hi; ++k) {
        const ggml_tensor * t = g->nodes[k];
        if (!mark[k - lo]) { continue; }
        if (!mfd_op_allowed(t)) { return false; }
        switch (t->op) {
            case GGML_OP_MUL_MAT: n_mm++; break;       case GGML_OP_MUL_MAT_ID: n_mmid++; break;
            case GGML_OP_ADD: n_add++; break;          case GGML_OP_SCALE: n_scale++; break;
            case GGML_OP_CLAMP:
                n_clamp++;
                // WHY (review2 R2-5): the kernel hardcodes the router-weight norm floor of build_moe_ffn
                if (ggml_get_op_params_f32(t, 0) != 6.103515625e-5f || !std::isinf(ggml_get_op_params_f32(t, 1))) { return false; }
                break;
            case GGML_OP_DIV: n_div++; break;
            case GGML_OP_GLU: n_glu++; break;          case GGML_OP_MUL: n_mul++; break;
            case GGML_OP_UNARY: n_sig++; break;
            case GGML_OP_SOFT_MAX:
                n_soft++;
                // WHY (review2 R2-5): the kernel models a plain softmax; a scale, mask, ALiBi slope or sink would be dropped silently
                if (t->src[1] || ggml_get_op_params_f32(t, 0) != 1.0f || ggml_get_op_params_f32(t, 1) != 0.0f) { return false; }
                break;
            default: break;
        }
    }
    // the block is: router mm, softmax XOR sigmoid gating, [div+clamp norm], [scale], routed glu + 2-3 mmid, mul, adds, shared
    const bool sigmoid = n_sig > 0 && n_soft == 0;
    const bool has_sh  = n_mm >= 4;
    if (n_glu != (has_sh ? 2 : 1) || n_mmid < 2 || n_mmid > 3 || (has_sh && n_mm != 5) || (!has_sh && n_mm != 1) ||
            (!sigmoid && n_soft != 1) || n_mul != (has_sh ? 2 : 1) || n_div != n_clamp || n_div > 1 ||
            n_scale > 1 || (has_sh && n_sig != (sigmoid ? 2 : 1)) || (!has_sh && n_sig != (sigmoid ? 1 : 0))) {
        return false;
    }

    // roles
    const ggml_tensor * routed_glu = nullptr, * shared_glu = nullptr, * down = nullptr, * shared_down = nullptr, * sh_gate_mm = nullptr;
    for (int k = lo; k <= hi; ++k) {
        const ggml_tensor * t = g->nodes[k];
        if (!mark[k - lo]) { continue; }
        if (t->op == GGML_OP_GLU) {
            if (ggml_get_glu_op(t) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(t, 1) != 0) { return false; }
            (t->src[0]->op == GGML_OP_MUL_MAT ? shared_glu : routed_glu) = t;
        }
    }
    if (!routed_glu || (has_sh && !shared_glu)) { return false; }
    for (int k = lo; k <= hi; ++k) {
        const ggml_tensor * t = g->nodes[k];
        if (!mark[k - lo]) { continue; }
        if (t->op == GGML_OP_MUL_MAT_ID && t->src[1] == routed_glu) { down = t; }
        if (has_sh && t->op == GGML_OP_MUL_MAT && t != rt) {
            if (t->src[1] == shared_glu) { shared_down = t; }
            else if (t->ne[0] == 1) { sh_gate_mm = t; }
        }
    }
    if (!down || (has_sh && (!shared_down || !sh_gate_mm))) { return false; }

    size_t go, uo;
    const ggml_tensor * gm = mfd_routed_operand(routed_glu->src[0], go), * um = mfd_routed_operand(routed_glu->src[1], uo);
    if (!gm || !um || n_mmid != (gm == um ? 2 : 3)) { return false; }
    // WHY (review2 R2-1/R2-4): the block's adds are exactly the n_used-1 expert sums plus the shared-expert join; any other ADD
    // (exp_probs_b selection bias, router-logit bias) changes the routing the kernel does not model
    if (n_add != (int) gm->ne[1] - 1 + (has_sh ? 1 : 0)) { return false; }
    const ggml_tensor * x = mfd_strip(rt->src[1]);
    if (rt->src[0]->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || x->ne[1] != 1 || x->ne[2] != 1 ||
            x->ne[3] != 1 || rt->ne[0] > 256 || rt->ne[1] != 1 || mfd_strip(gm->src[1]) != x || mfd_strip(um->src[1]) != x ||
            gm->src[0]->ne[3] != 1 || um->src[0]->ne[3] != 1 || down->src[0]->ne[3] != 1 ||
            gm->src[0]->ne[2] != rt->ne[0] || down->src[0]->ne[2] != rt->ne[0]) {
        return false;
    }
    // WHY (review2 R2-6): phase A walks router rows at a stride of n_embd floats and the shared gate as one dense vector
    if (rt->src[0]->nb[0] != sizeof(float) || rt->src[0]->nb[1] != x->ne[0] * sizeof(float)) { return false; }
    a.x = (const float *) x->data; a.router = (const float *) rt->src[0]->data;
    a.n_embd = (int) x->ne[0]; a.n_expert = (int) rt->ne[0]; a.n_used = (int) gm->ne[1];
    a.n_ff = (int) routed_glu->ne[0];
    a.gate = mfd_mat(gm->src[0], go); a.up = mfd_mat(um->src[0], uo); a.down = mfd_mat(down->src[0]);
    a.sigmoid_gate = sigmoid; a.norm_w = n_div == 1;
    a.w_scale = 1.0f;
    for (int k = lo; k <= hi; ++k) {
        if (mark[k - lo] && g->nodes[k]->op == GGML_OP_SCALE) {
            if (ggml_get_op_params_f32(g->nodes[k], 1) != 0.0f) { return false; }  // scale+bias is the norm epsilon form, not supported
            a.w_scale = ggml_get_op_params_f32(g->nodes[k], 0);
        }
    }
    a.sh_up = ggml_cuda_mfd_mat(); a.sh_inp = nullptr; a.n_ff_sh = 0;
    if (has_sh) {
        const ggml_tensor * sg = shared_glu->src[0], * su = shared_glu->src[1];
        if (sg->op != GGML_OP_MUL_MAT || su->op != GGML_OP_MUL_MAT || mfd_strip(sg->src[1]) != x || mfd_strip(su->src[1]) != x ||
                mfd_strip(sh_gate_mm->src[1]) != x || sh_gate_mm->src[0]->type != GGML_TYPE_F32 || sh_gate_mm->src[0]->nb[0] != sizeof(float) ||
                sh_gate_mm->src[0]->ne[0] != x->ne[0] || shared_down->src[0]->ne[0] != shared_glu->ne[0] ||
                ggml_get_op_params_i32(shared_glu, 1) != 0) {
            return false;
        }
        a.n_ff_sh = (int) shared_glu->ne[0];
        a.sh_gate = mfd_mat(sg->src[0]); a.sh_up = mfd_mat(su->src[0]); a.sh_down = mfd_mat(shared_down->src[0]);
        a.sh_inp = (const float *) sh_gate_mm->src[0]->data;
    }
    if (fin->type != GGML_TYPE_F32 || !ggml_is_contiguous(fin) || fin->ne[0] != a.n_embd || fin->ne[1] != 1 || fin->ne[2] != 1) {
        return false;
    }
    a.dst = (float *) fin->data;
    // the output may not overwrite anything the block still reads
    const auto overlaps = [](const ggml_tensor * p, const ggml_tensor * q) {
        return (const char *) p->data < (const char *) q->data + ggml_nbytes(q) && (const char *) q->data < (const char *) p->data + ggml_nbytes(p);
    };
    for (int k = lo; k <= hi; ++k) {
        if (!mark[k - lo]) { continue; }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = g->nodes[k]->src[s];
            const auto it = src ? idx.find(src) : idx.end();
            const bool inside = it != idx.end() && it->second >= lo && it->second <= hi;
            if (src && !inside && src->data && fin->data && overlaps(fin, src)) { return false; }
        }
    }
    return true;
}

// Pure matcher: index of the block's last node (the join ADD) for a router matmul at node i, or -1.
// Used by graph_optimize too (to keep the shared-expert second stream away from a block this kernel owns) and
// before buffers are allocated, so it must not depend on tensor->data being assigned.
int ggml_cuda_match_moe_ffn_decode(const ggml_cgraph * cgraph, int i, int cc, ggml_cuda_moe_ffn_decode_args * out) {
    // WHY: OFF unless =1. The grid barrier hung the GPU once (r3-barrier.md); a region kernel must never run unless asked for.
    static const bool enabled = [] { const char * e = getenv("GGML_CUDA_MOE_FFN_DECODE"); return e && atoi(e) != 0; }();
    const ggml_tensor * rt = cgraph->nodes[i];
    if (!enabled || !GGML_CUDA_CC_IS_RDNA3_5(cc) || rt->op != GGML_OP_MUL_MAT || rt->src[0]->type != GGML_TYPE_F32 ||
            rt->ne[1] != 1 || rt->ne[0] < 8 || rt->ne[0] > 256) {
        return -1;
    }
    const int span = std::min(cgraph->n_nodes - i, 110);
    std::unordered_map<const ggml_tensor *, int> idx;
    int end = 1;
    for (; end < span && mfd_op_allowed(cgraph->nodes[i + end]); ++end) {}
    bool gated = false;  // a softmax/sigmoid reading the router logits must follow shortly
    for (int k = 1; k < std::min(end, 8) && !gated; ++k) {
        const ggml_tensor * t = cgraph->nodes[i + k];
        gated = (t->op == GGML_OP_SOFT_MAX || t->op == GGML_OP_UNARY) && t->src[0] == rt;
    }
    if (end < 12 || !gated) { return -1; }
    for (int k = 0; k < end; ++k) { idx[cgraph->nodes[i + k]] = i + k; }
    // WHY (review2 R2-1): longest block first. Scanning upwards closed the block at the routed experts' last add and left the shared
    // expert (and its gate) as separate launches; the exact add count of mfd_try_region keeps the residual add out of the block
    for (int hi = i + end - 1; hi > i; --hi) {
        if (cgraph->nodes[hi]->op != GGML_OP_ADD) { continue; }
        ggml_cuda_moe_ffn_decode_args a;
        if (mfd_try_region(cgraph, idx, i, hi, a) && ggml_cuda_moe_ffn_decode_supported(a, cc)) {
            if (out) { *out = a; }
            return hi;
        }
    }
    return -1;
}

int ggml_cuda_try_fuse_moe_ffn_decode(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i) {
    // WHY (review2 R2-2): the grid barrier words are shared per device and the grid assumes it is the only spinning kernel; two
    // region kernels on different streams would corrupt the count and could each hold half the CUs (deadlock)
    if (ctx->region) { return 0; }
    ggml_cuda_moe_ffn_decode_args a;
    const int hi = ggml_cuda_match_moe_ffn_decode(cgraph, i, ggml_cuda_info().devices[ctx->device].cc, &a);
    if (hi < 0) { return 0; }
    ggml_cuda_moe_ffn_decode(*ctx, a);
    return hi - i;
}
