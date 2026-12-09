#pragma once

#include "common.cuh"

// Producer kernels that write their result straight into the q8_1 layout that MMVQ reads, so that the matmul that
// consumes it needs no quantize_q8_1 launch (decode runs ~440 of those per token on qwen4exp, ~3 us of GPU time each on RDNA3.5).
// The q8_1 buffer holds one column per src1 column of n_pad/QK8_1 blocks, exactly what quantize_row_q8_1_cuda writes.

// dst = scale->src[0] * s (all values, f32), and the q8_1 of silu(dst) over the first n_lo values of each column
void ggml_cuda_scale_silu_q8_1(ggml_backend_cuda_context & ctx, const ggml_tensor * scale, int64_t n_lo, void * q8_1, int64_t n_pad);
