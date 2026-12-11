#pragma once

#include "common.cuh"

#include <vector>

// Side-stream weight prefetch into the RDNA3.5 32 MiB MALL during single-token decode.
// Pulls up to 24 MiB of upcoming MUL_MAT / MUL_MAT_ID weights ahead on a dedicated side stream
// while compute and glue kernels run on the main stream (disabled when GGML_CUDA_MALL_PREFETCH=0).
struct ggml_cuda_mall_prefetch {
    std::vector<cudaEvent_t> forks;
    size_t                   n_forks    = 0;
    cudaEvent_t              done       = nullptr;
    bool                     pending    = false;
    const ggml_cgraph *      last_graph = nullptr;
    int                      covered    = -1;
    int                      last_i     = -1;

    ~ggml_cuda_mall_prefetch();
};

bool ggml_cuda_mall_prefetch_enabled(const ggml_backend_cuda_context * ctx);
void ggml_cuda_mall_prefetch_step(ggml_backend_cuda_context * ctx, const ggml_cgraph * cgraph, int i);
void ggml_cuda_mall_prefetch_join(ggml_backend_cuda_context * ctx);
