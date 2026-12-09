#include "moe-ffn-decode.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#include "ggml-impl.h"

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

#define MFD_BLOCKS  80     // upper bound on the grid; the host shrinks it to what is co-resident (occupancy), see below
#define MFD_WARPS   16
#define MFD_THREADS (MFD_WARPS * 32)
#define MFD_RD      2      // output rows per warp in the down phase
#define MFD_GROUP   8      // routed slots processed together (ILP); n_used > 8 loops over groups

struct mfd_dev {
    const float * x; const float * router; float * dst; const float * sh_inp;
    const char * g, * u, * d, * sg, * su, * sd;
    size_t g_e, g_r, u_e, u_r, d_e, d_r, sg_r, su_r, sd_r;
    int tg, tu, td, tsg, tsu, tsd;
    int n_embd, n_ff, n_ff_sh, n_expert, n_used, hs;  // hs = h slot stride (floats)
    bool sigmoid_gate, norm_w, has_shared; float w_scale;
    float * logits; float * h; unsigned * bar;
};

// sense-reversing barrier on a zero-initialised pair of words that returns to its initial state each time.
// Release: __threadfence by every thread before arriving; acquire: __threadfence after leaving (drops stale L0 lines).
static __device__ __forceinline__ void mfd_grid_sync(unsigned * bar) {
    const unsigned nblocks = gridDim.x;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned gen = __hip_atomic_load(bar + 1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        if (__hip_atomic_fetch_add(bar, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == nblocks - 1) {
            __hip_atomic_store(bar, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_fetch_add(bar + 1, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        } else {
            while (__hip_atomic_load(bar + 1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) == gen) {
                __builtin_amdgcn_s_sleep(1);
            }
        }
    }
    __syncthreads();
    __threadfence();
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

static bool mfd_type_ok(int t) {
    return t == GGML_TYPE_Q4_0 || t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q6_K;
}

// quantize n floats (n % 32 == 0) to q8_1 blocks in smem, one warp per block; same arithmetic as quantize_q8_1
static __device__ __forceinline__ void mfd_quant(block_q8_1 * y, const float * src, const int n, const int warp, const int lane) {
    for (int b = warp; b < n / QK8_1; b += MFD_WARPS) {
        const float xi   = src[b * QK8_1 + lane];
        const float amax = warp_reduce_max<32>(fabsf(xi));
        const float d    = amax / 127.0f;
        const int8_t q   = amax == 0.0f ? 0 : roundf(xi / d);
        const int   sum  = warp_reduce_sum<32>((int) q);
        y[b].qs[lane] = q;
        if (lane == 0) {
            y[b].ds = make_half2(d, d * sum);
        }
    }
}

__launch_bounds__(MFD_THREADS, 1)
static __global__ void moe_ffn_decode_kernel(const mfd_dev p) {
    extern __shared__ block_q8_1 smem_y[];
    __shared__ int   sid[MFD_GROUP * 4];
    __shared__ float sw[MFD_GROUP * 4 + 1];  // routed weights, then the shared-expert weight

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
    mfd_grid_sync(p.bar);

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
            float bv = -2.0f; int bi = 0x7fffffff;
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
            if (lane == 0) { sid[s] = bi; sw[s] = bv; }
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
    mfd_grid_sync(p.bar);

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
// Allocated at backend init (ggml_cuda_moe_ffn_decode_init) so no cudaMalloc happens during graph capture;
// the lazy path below only exists as a safety net.
static unsigned * g_mfd_bar[GGML_CUDA_MAX_DEVICES] = {};
static std::mutex g_mfd_mu;

void ggml_cuda_moe_ffn_decode_init(int device) {
    std::lock_guard<std::mutex> lock(g_mfd_mu);
    if (!g_mfd_bar[device] && GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[device].cc)) {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaMalloc(&g_mfd_bar[device], 256));
        CUDA_CHECK(cudaMemset(g_mfd_bar[device], 0, 256));
    }
}

static unsigned * mfd_barrier(int device) {
    ggml_cuda_moe_ffn_decode_init(device);
    return g_mfd_bar[device];
}

static int mfd_qk_ok(int type, int n) { return n % ((type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q8_0) ? 32 : 256) == 0; }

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
    p.logits = logits.get(); p.h = h.get(); p.bar = mfd_barrier(ctx.device);

    // smem holds x as q8_1 first, then (reused) h of every slot as q8_1
    const size_t blocks = std::max<size_t>(a.n_embd / QK8_1, (size_t) (a.n_used + sh) * hs / QK8_1);
    const size_t smem   = blocks * sizeof(block_q8_1);
    // The software barrier needs EVERY block resident at once. Occupancy (registers/LDS decide it) times the number of
    // WGPs bounds the grid, so a register-hungry build shrinks the grid instead of deadlocking.
    int occ = 1;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, moe_ffn_decode_kernel, MFD_THREADS, smem));
    const int grid = std::max(1, std::min(MFD_BLOCKS, occ * ggml_cuda_info().devices[ctx.device].nsm));
    moe_ffn_decode_kernel<<<grid, MFD_THREADS, smem, stream>>>(p);
    CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------------------------------------------------
// Graph matcher: finds the whole build_moe_ffn() block (+ optional shared expert) of ONE token starting at the
// router matmul, by data flow rather than by a fixed node order, so it also works after graph_optimize reordering.
// Exactness is enforced: every non-view node between the router matmul and the final ADD must belong to the block,
// and nothing outside the block may read an intermediate.
static bool mfd_is_view(const ggml_tensor * t) {
    return t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE;
}

static const ggml_tensor * mfd_strip(const ggml_tensor * t) {
    while (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW) { t = t->src[0]; }
    return t;
}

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
    std::vector<char> mark(hi - lo + 1, 0);
    std::vector<int>  st = { hi };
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
    // exactness: the router matmul is inside, every non-view node in [lo, hi] is inside, nothing outside reads inside
    if (!mark[0]) { return false; }
    int n_mm = 0, n_mmid = 0, n_add = 0, n_scale = 0, n_clamp = 0, n_div = 0, n_glu = 0, n_mul = 0, n_sig = 0, n_soft = 0;
    for (int k = lo; k <= hi; ++k) {
        const ggml_tensor * t = g->nodes[k];
        if (!mark[k - lo]) { if (!mfd_is_view(t)) { return false; } continue; }
        if (!mfd_op_allowed(t)) { return false; }
        switch (t->op) {
            case GGML_OP_MUL_MAT: n_mm++; break;       case GGML_OP_MUL_MAT_ID: n_mmid++; break;
            case GGML_OP_ADD: n_add++; break;          case GGML_OP_SCALE: n_scale++; break;
            case GGML_OP_CLAMP: n_clamp++; break;      case GGML_OP_DIV: n_div++; break;
            case GGML_OP_GLU: n_glu++; break;          case GGML_OP_MUL: n_mul++; break;
            case GGML_OP_UNARY: n_sig++; break;        case GGML_OP_SOFT_MAX: n_soft++; break;
            default: break;
        }
    }
    for (int k = hi + 1; k < g->n_nodes; ++k) {
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const auto it = g->nodes[k]->src[s] ? idx.find(g->nodes[k]->src[s]) : idx.end();
            if (it != idx.end() && it->second >= lo && it->second < hi && mark[it->second - lo]) { return false; }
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
    const ggml_tensor * x = mfd_strip(rt->src[1]);
    if (rt->src[0]->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || x->ne[1] != 1 || x->ne[2] != 1 ||
            x->ne[3] != 1 || rt->ne[0] > 256 || rt->ne[1] != 1 || mfd_strip(gm->src[1]) != x || mfd_strip(um->src[1]) != x ||
            gm->src[0]->ne[3] != 1 || um->src[0]->ne[3] != 1 || down->src[0]->ne[3] != 1 ||
            gm->src[0]->ne[2] != rt->ne[0] || down->src[0]->ne[2] != rt->ne[0]) {
        return false;
    }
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
                mfd_strip(sh_gate_mm->src[1]) != x || sh_gate_mm->src[0]->type != GGML_TYPE_F32 ||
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
    static const bool enabled = [] { const char * e = getenv("GGML_CUDA_MOE_FFN_DECODE"); return !e || atoi(e) != 0; }();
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
    for (int hi = i + 1; hi < i + end; ++hi) {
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
    ggml_cuda_moe_ffn_decode_args a;
    const int hi = ggml_cuda_match_moe_ffn_decode(cgraph, i, ggml_cuda_info().devices[ctx->device].cc, &a);
    if (hi < 0) { return 0; }
    ggml_cuda_moe_ffn_decode(*ctx, a);
    return hi - i;
}
