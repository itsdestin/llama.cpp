#pragma once
#include "common.cuh"

// The hc_up half of a decode-token hyper-connection mixer as ONE launch, single phase (no hand-off between blocks), RDNA3.5 only:
//   lo = silu(scale(view of the hc_down output))   (SCALE + SILU, was an ew_chain launch that also quantized)
//   gate = W_up . lo                                (MMVQ, 8192 rows)
//   mixed[e] = pre_scale * sum_s xn[s][e] * sigmoid(gate[s][e])   (DSV4_HC_PRE, was its own launch)
// Every block quantizes the tiny lo vector (n_lo values) itself into shared memory, so the matmul needs no producer launch, and the
// four gate rows of one element sit in one warp, so the gated mean over the streams is the epilogue. 3 launches -> 1, 81 times per token.
// OFF by default; GGML_CUDA_HC_UP_FUSED=1 turns it on.
int ggml_cuda_try_fuse_hc_up(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i);
