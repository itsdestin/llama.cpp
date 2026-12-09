#include "quantize-fused.cuh"
#include "quantize.cuh"
#include "ew.cuh"

// one thread per value of the padded row; n_pad is a multiple of 32 and of the block size, so all lanes of a warp take part
static __global__ void scale_silu_q8_1(
        const float * x, float * dst, block_q8_1 * y, const float s,
        const int64_t n_all, const int64_t n_lo, const int64_t n_pad, const int64_t sx, const int64_t sd) {
    const int64_t i0 = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;
    const int64_t i1 = blockIdx.y;
    if (i0 >= n_pad) {
        return;
    }

    float v = 0.0f; // the padding and the values past n_lo quantize as zeros
    if (i0 < n_all) {
        const float xs = x[i1*sx + i0] * s;
        dst[i1*sd + i0] = xs;
        if (i0 < n_lo) {
            v = ggml_cuda_op_silu_single(xs);
        }
    }
    ew_store_q8_1(y, i1*(n_pad/QK8_1) + i0/QK8_1, i0 % QK8_1, v);
}

void ggml_cuda_scale_silu_q8_1(ggml_backend_cuda_context & ctx, const ggml_tensor * scale, int64_t n_lo, void * q8_1, int64_t n_pad) {
    const ggml_tensor * x = scale->src[0];
    GGML_ASSERT(x->type == GGML_TYPE_F32 && scale->type == GGML_TYPE_F32);
    GGML_ASSERT(x->nb[0] == sizeof(float) && scale->nb[0] == sizeof(float));
    GGML_ASSERT(scale->ne[0] <= n_pad && n_lo <= scale->ne[0] && n_pad % CUDA_QUANTIZE_BLOCK_SIZE == 0);
    GGML_ASSERT(scale->ne[2] == 1 && scale->ne[3] == 1);

    const float s = ggml_get_op_params_f32(scale, 0);

    const dim3 num_blocks(n_pad / CUDA_QUANTIZE_BLOCK_SIZE, scale->ne[1], 1);
    scale_silu_q8_1<<<num_blocks, CUDA_QUANTIZE_BLOCK_SIZE, 0, ctx.stream()>>>(
        (const float *) x->data, (float *) scale->data, (block_q8_1 *) q8_1, s,
        scale->ne[0], n_lo, n_pad, x->nb[1] / sizeof(float), scale->nb[1] / sizeof(float));
}
