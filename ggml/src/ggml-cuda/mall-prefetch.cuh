#pragma once
#include "common.cuh"

// Side-stream weight prefetch into the RDNA3.5 32 MiB MALL (infinity cache) during decode.
// Pulls up to 24 MiB of upcoming single-token MUL_MAT / MUL_MAT_ID weights ahead on a side stream
// while compute/glue kernels run on the main stream (off when GGML_CUDA_MALL_PREFETCH=0).
void ggml_cuda_mall_prefetch_step(ggml_backend_cuda_context * ctx, const ggml_cgraph * cgraph, int i);
void ggml_cuda_mall_prefetch_join(ggml_backend_cuda_context * ctx);
bool ggml_cuda_mall_prefetch_enabled(ggml_backend_cuda_context * ctx);
