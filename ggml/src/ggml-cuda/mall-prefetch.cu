#include "mall-prefetch.cuh"

#include <algorithm>
#include <cstdlib>

ggml_cuda_mall_prefetch::~ggml_cuda_mall_prefetch() {
#if defined(GGML_USE_HIP)
    for (cudaEvent_t ev : forks) {
        if (ev != nullptr) {
            CUDA_CHECK(cudaEventDestroy(ev));
        }
    }
    if (done != nullptr) {
        CUDA_CHECK(cudaEventDestroy(done));
    }
#endif
}

#if defined(GGML_USE_HIP)

namespace {

struct pf_range {
    const char *    base;
    size_t          bytes;
    size_t          stride;
    const int32_t * ids;
    int             n_ids;
    int             n_exp;
};

struct pf_args {
    pf_range r[4];
    int      n;
};

__device__ unsigned g_mall_prefetch_sink;

// n_ids == 0: one range at base; else n_ids ranges at base + ids[k] * stride (selected MoE experts).
static __global__ void mall_prefetch_kernel(const pf_args a) {
    unsigned acc = 0;
    for (int q = 0; q < a.n; ++q) {
        const pf_range & r = a.r[q];
        for (int k = 0; k < (r.n_ids ? r.n_ids : 1); ++k) {
            const int id = r.n_ids ? r.ids[k] : 0;
            if ((unsigned) id >= (unsigned) r.n_exp) {
                continue;
            }
            const char * p = r.base + (size_t) id * r.stride;
            for (size_t o = ((size_t) blockIdx.x * blockDim.x + threadIdx.x) * 16; o < r.bytes;
                 o += (size_t) gridDim.x * blockDim.x * 16) {
                const uint4 v = *(const uint4 *) (p + o);
                acc ^= v.x ^ v.y ^ v.z ^ v.w;
            }
        }
    }
    if (acc == 0x9e3779b9u) {
        g_mall_prefetch_sink = acc;
    }
}

// MiB read ahead per fork (default 24 MiB on RDNA3.5 32 MiB MALL; 0 disables).
static size_t pf_budget(const int cc) {
    static const char * env = getenv("GGML_CUDA_MALL_PREFETCH");
    const int mib = env ? std::max(0, atoi(env)) : (GGML_CUDA_CC_IS_RDNA3_5(cc) ? 24 : 0);
    return (size_t) mib << 20;
}

static bool pf_range_for(const ggml_cgraph * cgraph, const int i, const int j, size_t budget, pf_range & out) {
    const ggml_tensor * mm = cgraph->nodes[j];
    const ggml_tensor * w  = mm->src[0];
    if (w == nullptr || w->data == nullptr || ((uintptr_t) w->data & 15) != 0) {
        return false;
    }
    if (mm->op == GGML_OP_MUL_MAT) {
        if (mm->ne[1] != 1 || mm->src[1]->ne[1] != 1 || ggml_nbytes(w) < (1u << 20)) {
            return false;
        }
        out = { (const char *) w->data, std::min(budget, ggml_nbytes(w)) / 16 * 16, 0, nullptr, 0, 1 };
        return out.bytes > 0;
    }
    // MUL_MAT_ID: only when its ids already exist, i.e. no node in [i, j) produces them.
    const ggml_tensor * ids = mm->src[2];
    if (ids == nullptr || ids->data == nullptr || ids->ne[1] != 1 || ids->type != GGML_TYPE_I32 || ids->ne[0] <= 0) {
        return false;
    }
    for (const ggml_tensor * t = ids; t; t = t->view_src) {
        for (int k = i; k < j; ++k) {
            if (cgraph->nodes[k] == t) {
                return false;
            }
        }
    }
    const int    n_ids = (int) ids->ne[0];
    const size_t slab  = w->nb[2];
    if ((slab & 15) != 0) {
        return false;
    }
    out = { (const char *) w->data, std::min(slab, budget / n_ids) / 16 * 16, slab, (const int32_t *) ids->data, n_ids,
            (int) w->ne[2] };
    return out.bytes > 0;
}

} // namespace

bool ggml_cuda_mall_prefetch_enabled(const ggml_backend_cuda_context * ctx) {
    const int cc = ggml_cuda_info().devices[ctx->device].cc;
    return GGML_CUDA_CC_IS_RDNA3_5(cc) && pf_budget(cc) != 0;
}

void ggml_cuda_mall_prefetch_step(ggml_backend_cuda_context * ctx, const ggml_cgraph * cgraph, const int i) {
    const int    cc     = ggml_cuda_info().devices[ctx->device].cc;
    const size_t budget = pf_budget(cc);
    if (!GGML_CUDA_CC_IS_RDNA3_5(cc) || budget == 0) {
        return;
    }
    if (!ctx->mall_prefetch) {
        ctx->mall_prefetch = std::make_unique<ggml_cuda_mall_prefetch>();
    }
    ggml_cuda_mall_prefetch & st = *ctx->mall_prefetch;
    if (cgraph != st.last_graph || i < st.last_i) {
        st.last_graph = cgraph;
        st.n_forks    = 0;
        st.covered    = -1;
    }
    st.last_i = i;
    constexpr int lead = 24;
    if (st.covered > i + lead) {
        return;
    }
    pf_args a{};
    size_t  left = budget;
    int     j    = std::max(i, st.covered) + 1;
    for (const int end = std::min(cgraph->n_nodes, i + 48); j < end && a.n < 4 && left > 0; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if ((n->op != GGML_OP_MUL_MAT && n->op != GGML_OP_MUL_MAT_ID) || ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (pf_range r; pf_range_for(cgraph, i, j, left, r)) {
            left -= r.bytes * (r.n_ids ? r.n_ids : 1);
            a.r[a.n++] = r;
        }
    }
    st.covered = j - 1;
    if (a.n == 0) {
        return;
    }
    cudaStream_t side = ctx->stream(ctx->device, GGML_CUDA_MAX_STREAMS - 1);
    if (st.n_forks == st.forks.size()) {
        st.forks.emplace_back();
        CUDA_CHECK(cudaEventCreateWithFlags(&st.forks.back(), cudaEventDisableTiming));
    }
    cudaEvent_t fork = st.forks[st.n_forks++];
    CUDA_CHECK(cudaEventRecord(fork, ctx->stream()));
    CUDA_CHECK(cudaStreamWaitEvent(side, fork));
    mall_prefetch_kernel<<<32, 256, 0, side>>>(a);
    st.pending = true;
}

void ggml_cuda_mall_prefetch_join(ggml_backend_cuda_context * ctx) {
    if (!ctx->mall_prefetch || !ctx->mall_prefetch->pending) {
        return;
    }
    ggml_cuda_mall_prefetch & st = *ctx->mall_prefetch;
    st.pending = false;
    if (!st.done) {
        CUDA_CHECK(cudaEventCreateWithFlags(&st.done, cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventRecord(st.done, ctx->stream(ctx->device, GGML_CUDA_MAX_STREAMS - 1)));
    CUDA_CHECK(cudaStreamWaitEvent(ctx->stream(), st.done));
}

#else

bool ggml_cuda_mall_prefetch_enabled(const ggml_backend_cuda_context *) { return false; }
void ggml_cuda_mall_prefetch_step(ggml_backend_cuda_context *, const ggml_cgraph *, int) {}
void ggml_cuda_mall_prefetch_join(ggml_backend_cuda_context *) {}

#endif
