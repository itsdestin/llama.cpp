#include "quantize-fused.cuh"
#include "quantize.cuh"
#include "unary.cuh"

// same arithmetic as quantize_q8_1 (quantize.cu): one value per thread, the 32 threads of a block share its scale
static __device__ __forceinline__ void quantize_fused_store_q8_1(block_q8_1 * y, const int64_t ib, const int iqs, const float xi) {
    const float amax = warp_reduce_max<QK8_1>(fabsf(xi));
    const float d    = amax / 127.0f;
    const int8_t q   = amax == 0.0f ? 0 : roundf(xi / d);

    const int sum = warp_reduce_sum<QK8_1, true>((int) q);

    y[ib].qs[iqs] = q;
    if (iqs == 0) {
        y[ib].ds = make_half2(d, d * sum);
    }
}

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
    quantize_fused_store_q8_1(y, i1*(n_pad/QK8_1) + i0/QK8_1, i0 % QK8_1, v);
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

template <ggml_cuda_q8_1_act ACT, bool WRITE_Y>
static __global__ void rms_norm_mul_q8_1(
        const float * x, const float * w, const float * g, float * y, block_q8_1 * q, const float eps,
        const int ne0, const int ne1, const int ne2,
        const int64_t sx1, const int64_t sx2, const int64_t sx3, const int64_t sw1,
        const int64_t sg1, const int64_t sg2, const int64_t sg3, const int64_t n_pad) {
    const int i1  = blockIdx.x;
    const int i23 = blockIdx.y;
    const int i2  = i23 % ne2;
    const int i3  = i23 / ne2;

    const float * xr = x + i1*sx1 + i2*sx2 + i3*sx3;
    const float * wr = w + i1*sw1;
    const float * gr = ACT != GGML_CUDA_Q8_1_ACT_NONE ? g + i1*sg1 + i2*sg2 + i3*sg3 : nullptr;
    // contiguous destination, as the rows of the src1 of the matmul that reads the q8_1
    const int64_t flat = ((int64_t) i23*ne1 + i1)*ne0;

    float sum = 0.0f;
    for (int i0 = threadIdx.x; i0 < ne0; i0 += blockDim.x) {
        sum += xr[i0]*xr[i0];
    }
    sum = warp_reduce_sum(sum);
    __shared__ float s_sum[32];
    if (threadIdx.x % WARP_SIZE == 0) {
        s_sum[threadIdx.x / WARP_SIZE] = sum;
    }
    __syncthreads();
    sum = 0.0f;
    for (int k = 0; k < (int) blockDim.x / WARP_SIZE; ++k) {
        sum += s_sum[k];
    }
    const float scale = rsqrtf(sum / ne0 + eps);

    // ne0 is a multiple of blockDim.x, so every warp runs every iteration
    for (int i0 = threadIdx.x; i0 < ne0; i0 += blockDim.x) {
        float v = (xr[i0] * scale) * wr[i0];
        if (WRITE_Y) {
            y[flat + i0] = v;
        }
        if (ACT == GGML_CUDA_Q8_1_ACT_SIGMOID) {
            v *= 1.0f / (1.0f + expf(-gr[i0]));
        } else if (ACT == GGML_CUDA_Q8_1_ACT_SILU) {
            v *= ggml_cuda_op_silu_single(gr[i0]);
        }
        const int64_t e = (int64_t) i1*ne0 + i0; // index within the column
        quantize_fused_store_q8_1(q, (int64_t) i23*(n_pad/QK8_1) + e/QK8_1, (int) (e % QK8_1), v);
    }
}

template <ggml_cuda_q8_1_act ACT, bool WRITE_Y>
static void launch_rms_norm_mul_q8_1(
        ggml_backend_cuda_context & ctx, const ggml_tensor * rms, const ggml_tensor * w, const ggml_tensor * gate,
        ggml_tensor * y_out, void * q8_1, int64_t n_pad) {
    const ggml_tensor * x = rms->src[0];
    const int bs = std::min<int>(x->ne[0], 256);
    const dim3 num_blocks(x->ne[1], x->ne[2]*x->ne[3], 1);
    const size_t f = sizeof(float);
    rms_norm_mul_q8_1<ACT, WRITE_Y><<<num_blocks, bs, 0, ctx.stream()>>>(
        (const float *) x->data, (const float *) w->data, gate ? (const float *) gate->data : nullptr,
        y_out ? (float *) y_out->data : nullptr, (block_q8_1 *) q8_1, ggml_get_op_params_f32(rms, 0),
        x->ne[0], x->ne[1], x->ne[2],
        x->nb[1]/f, x->nb[2]/f, x->nb[3]/f, w->ne[1] == 1 ? 0 : w->nb[1]/f,
        gate ? gate->nb[1]/f : 0, gate ? gate->nb[2]/f : 0, gate ? gate->nb[3]/f : 0, n_pad);
}

void ggml_cuda_rms_norm_mul_q8_1(
        ggml_backend_cuda_context & ctx, const ggml_tensor * rms, const ggml_tensor * w, const ggml_tensor * gate,
        ggml_cuda_q8_1_act act, ggml_tensor * y_out, void * q8_1, int64_t n_pad) {
    const ggml_tensor * x = rms->src[0];
    GGML_ASSERT(x->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float) && w->nb[0] == sizeof(float));
    GGML_ASSERT(x->ne[0] % 128 == 0 && (x->ne[0]*x->ne[1]) % QK8_1 == 0 && x->ne[0]*x->ne[1] <= n_pad);
    GGML_ASSERT(!gate == (act == GGML_CUDA_Q8_1_ACT_NONE) && (!y_out || act == GGML_CUDA_Q8_1_ACT_NONE));

    switch (act) {
        case GGML_CUDA_Q8_1_ACT_NONE:
            GGML_ASSERT(y_out);
            launch_rms_norm_mul_q8_1<GGML_CUDA_Q8_1_ACT_NONE, true>(ctx, rms, w, gate, y_out, q8_1, n_pad);
            break;
        case GGML_CUDA_Q8_1_ACT_SIGMOID:
            launch_rms_norm_mul_q8_1<GGML_CUDA_Q8_1_ACT_SIGMOID, false>(ctx, rms, w, gate, y_out, q8_1, n_pad);
            break;
        case GGML_CUDA_Q8_1_ACT_SILU:
            launch_rms_norm_mul_q8_1<GGML_CUDA_Q8_1_ACT_SILU, false>(ctx, rms, w, gate, y_out, q8_1, n_pad);
            break;
    }
}
