#pragma once
#include "common.cuh"

// Decode only, AMD only (GGML_CUDA_MALL_PREFETCH=<MiB per fork>; default 24 on RDNA3.5, 0 = off): while the main stream runs node i, a side stream reads the
// weights of the next matmuls so they are in the 32 MB infinity cache (MALL) when those matmuls start. Idea and kernel shape from Gufo
// (MIT, Executor::Prefetch / PrefetchRangesKernel). Weights are read-only, so the side stream needs no ordering except the fork (and a join
// before a graph capture ends).
void ggml_cuda_mall_prefetch_step(ggml_backend_cuda_context * ctx, const ggml_cgraph * cgraph, int i);
void ggml_cuda_mall_prefetch_join(ggml_backend_cuda_context * ctx);
// true when the prefetch is active on this device; the caller then evaluates eagerly (a side-stream fork inside a captured HIP graph measured
// 10% slower, while graphs themselves gave no decode gain on this chip)
bool ggml_cuda_mall_prefetch_enabled(ggml_backend_cuda_context * ctx);
