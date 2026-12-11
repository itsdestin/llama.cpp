#include "moe-weighted-reduction.cuh"

template <int VEC>
static __global__ void moe_weighted_reduction_f32(const float * __restrict__ experts,
                                                  const float * __restrict__ expert_scale,
                                                  const float * __restrict__ weights,
                                                  float * __restrict__ dst,
                                                  const int64_t n_embd,
                                                  const int     n_expert_used) {
    const int64_t token = blockIdx.x;
    const int64_t col   = ((int64_t) blockIdx.y * blockDim.x + threadIdx.x) * VEC;
    if (col >= n_embd) {
        return;
    }

    const uint64_t first_row = (uint64_t) token * n_expert_used;

    // Same arithmetic as the scalar kernel: the accumulator starts from the first weighted expert rather than from 0.0f,
    // so that the result stays bit-identical (a 0.0f start would turn an exact -0.0f sum into +0.0f).
    float sum[VEC];
    auto load_weighted = [&](const uint64_t row, float * out) {
        const float scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
        const float w     = weights[row];
        if constexpr (VEC == 4) {
            const float4 x = *reinterpret_cast<const float4 *>(experts + row * n_embd + col);
            out[0] = (x.x * scale) * w;
            out[1] = (x.y * scale) * w;
            out[2] = (x.z * scale) * w;
            out[3] = (x.w * scale) * w;
        } else {
            out[0] = (experts[row * n_embd + col] * scale) * w;
        }
    };
    load_weighted(first_row, sum);

#pragma unroll 8
    for (int expert = 1; expert < n_expert_used; ++expert) {
        const uint64_t row   = first_row + expert;
        const float    scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
        const float    w     = weights[row];
        if constexpr (VEC == 4) {
            const float4 x = *reinterpret_cast<const float4 *>(experts + row * n_embd + col);
            sum[0] += (x.x * scale) * w;
            sum[1] += (x.y * scale) * w;
            sum[2] += (x.z * scale) * w;
            sum[3] += (x.w * scale) * w;
        } else {
            sum[0] += (experts[row * n_embd + col] * scale) * w;
        }
    }

    if constexpr (VEC == 4) {
        *reinterpret_cast<float4 *>(dst + token * n_embd + col) = make_float4(sum[0], sum[1], sum[2], sum[3]);
    } else {
        dst[token * n_embd + col] = sum[0];
    }
}

static void launch_moe_weighted_reduction(const float * experts,
                                          const float * expert_scale,
                                          const float * weights,
                                          float *       dst,
                                          int64_t       n_embd,
                                          int64_t       n_tokens,
                                          int           n_expert_used,
                                          cudaStream_t  stream) {
    constexpr int threads = 256;
    if (n_embd % 4 == 0 && (uintptr_t) experts % 16 == 0 && (uintptr_t) dst % 16 == 0) {
        const dim3 blocks(n_tokens, (n_embd / 4 + threads - 1) / threads, 1);
        moe_weighted_reduction_f32<4>
            <<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, dst, n_embd, n_expert_used);
    } else {
        const dim3 blocks(n_tokens, (n_embd + threads - 1) / threads, 1);
        moe_weighted_reduction_f32<1>
            <<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, dst, n_embd, n_expert_used);
    }
}

void ggml_cuda_op_moe_weighted_reduction(ggml_backend_cuda_context & ctx,
                                         const ggml_tensor *         experts,
                                         const ggml_tensor *         expert_scale,
                                         const ggml_tensor *         weights,
                                         ggml_tensor *               dst) {
    GGML_ASSERT(experts->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(expert_scale == nullptr || expert_scale->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(experts));
    GGML_ASSERT(ggml_is_contiguous(weights));
    GGML_ASSERT(expert_scale == nullptr || ggml_is_contiguous(expert_scale));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int64_t n_embd        = experts->ne[0];
    const int64_t n_expert_used = experts->ne[1];
    const int64_t n_tokens      = experts->ne[2] * experts->ne[3];
    cudaStream_t  stream        = ctx.stream();

    launch_moe_weighted_reduction((const float *) experts->data,
                                  expert_scale ? (const float *) expert_scale->data : nullptr,
                                  (const float *) weights->data,
                                  (float *) dst->data, n_embd, n_tokens, (int) n_expert_used, stream);
    CUDA_CHECK(cudaGetLastError());
}
