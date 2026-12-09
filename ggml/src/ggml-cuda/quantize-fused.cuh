#pragma once

#include "common.cuh"

// Producer kernels that write their result straight into the q8_1 layout that MMVQ reads, so that the matmul that
// consumes it needs no quantize_q8_1 launch (decode runs ~440 of those per token on qwen4exp, ~3 us of GPU time each on RDNA3.5).
// The q8_1 buffer holds one column per src1 column of n_pad/QK8_1 blocks, exactly what quantize_row_q8_1_cuda writes.

// dst = scale->src[0] * s (all values, f32), and the q8_1 of silu(dst) over the first n_lo values of each column
void ggml_cuda_scale_silu_q8_1(ggml_backend_cuda_context & ctx, const ggml_tensor * scale, int64_t n_lo, void * q8_1, int64_t n_pad);

// v = rms_norm(x) * w [* act(gate)]; the q8_1 of v, and v itself (f32) into y_out when it is not null (then act must be NONE).
// rms: the RMS_NORM node, w: the MUL weight (ne[0] == x->ne[0], ne[1] 1 or x->ne[1]); gate: f32 with the shape of x, or null.
// Each column of the q8_1 buffer (ne2*ne3 of them) holds the ne0*ne1 values of one (i2, i3).
enum ggml_cuda_q8_1_act { GGML_CUDA_Q8_1_ACT_NONE, GGML_CUDA_Q8_1_ACT_SIGMOID, GGML_CUDA_Q8_1_ACT_SILU };

void ggml_cuda_rms_norm_mul_q8_1(
        ggml_backend_cuda_context & ctx, const ggml_tensor * rms, const ggml_tensor * w, const ggml_tensor * gate,
        ggml_cuda_q8_1_act act, ggml_tensor * y_out, void * q8_1, int64_t n_pad);
