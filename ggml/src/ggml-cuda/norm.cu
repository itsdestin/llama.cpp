#include "norm.cuh"
#include "ew.cuh"
#include <limits>
#include <cstdint>

template <int block_size>
static __global__ void group_norm_f32(const float * x, float * dst, const int group_size, const int ne_elements, const float eps) {
    // blockIdx.x: num_groups idx
    // threadIdx.x: block_size idx
    const int start =     blockIdx.x*group_size + threadIdx.x;
    const int end   = min(blockIdx.x*group_size + group_size,  ne_elements);

    float tmp = 0.0f; // partial sum for thread in warp

    ggml_cuda_pdl_sync();
    for (int j = start; j < end; j += block_size) {
        tmp += x[j];
    }

    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean = tmp / group_size;
    tmp = 0.0f;

    for (int j = start; j < end; j += block_size) {
        const float xi = x[j] - mean;
        dst[j] = xi;
        tmp += xi * xi;
    }

    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum + 32);

    const float variance = tmp / group_size;
    const float scale = rsqrtf(variance + eps);
    for (int j = start; j < end; j += block_size) {
        dst[j] *= scale;
    }
}

template <int block_size>
static __global__ void rms_norm_back_f32(
        const float * grad, const float * xf, float * dst, const int ncols, const float eps) {
    const int row = blockIdx.x*blockDim.y + threadIdx.y;
    const int tid = threadIdx.x;

    grad += int64_t(row)*ncols;
    xf   += int64_t(row)*ncols;
    dst  += int64_t(row)*ncols;

    float sum_xx = 0.0f; // sum for squares of x, equivalent to forward pass
    float sum_xg = 0.0f; // sum for x * gradient, needed because RMS norm mixes inputs

    ggml_cuda_pdl_sync();
    for (int col = tid; col < ncols; col += block_size) {
        const float xfi = xf[col];
        sum_xx += xfi * xfi;
        sum_xg += xfi * grad[col];
    }

    // sum up partial sums
    sum_xx = warp_reduce_sum<WARP_SIZE, (block_size > WARP_SIZE)>(sum_xx);
    sum_xg = warp_reduce_sum<WARP_SIZE, (block_size > WARP_SIZE)>(sum_xg);
    if constexpr (block_size > WARP_SIZE) {
        static_assert(block_size == 1024, "unexpected block_size");
        __shared__ float s_sum_xx[32];
        __shared__ float s_sum_xg[32];
        const int warp_id = threadIdx.x / WARP_SIZE;
        const int lane_id = threadIdx.x % WARP_SIZE;
        if (lane_id == 0) {
            s_sum_xx[warp_id] = sum_xx;
            s_sum_xg[warp_id] = sum_xg;
        }
        __syncthreads();

        sum_xx = s_sum_xx[lane_id];
        sum_xx = warp_reduce_sum(sum_xx);

        sum_xg = s_sum_xg[lane_id];
        sum_xg = warp_reduce_sum(sum_xg);
    }

    const float mean_eps = sum_xx / ncols + eps;
    const float sum_eps  = sum_xx + ncols*eps;

    const float scale_grad = rsqrtf(mean_eps);
    const float scale_x    = -scale_grad * sum_xg/sum_eps;

    for (int col = tid; col < ncols; col += block_size) {
        dst[col] = scale_grad*grad[col] + scale_x*xf[col];
    }
}

static void group_norm_f32_cuda(
        const float * x, float * dst, const int num_groups, const float eps, const int group_size, const int ne_elements, cudaStream_t stream) {
    if (group_size < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        group_norm_f32<WARP_SIZE><<<num_groups, block_dims, 0, stream>>>(x, dst, group_size, ne_elements, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        group_norm_f32<1024><<<num_groups, block_dims, block_dims.x > WARP_SIZE ? 2 * 32 * sizeof(float): 0, stream>>>(x, dst, group_size, ne_elements, eps);
    }
}

static void rms_norm_back_f32_cuda(const float * grad, const float * xf, float * dst, const int ncols, const int nrows, const float eps, cudaStream_t stream) {
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        rms_norm_back_f32<WARP_SIZE><<<nrows, block_dims, 0, stream>>>(grad, xf, dst, ncols, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        rms_norm_back_f32<1024><<<nrows, block_dims, 0, stream>>>(grad, xf, dst, ncols, eps);
    }
}

// ---- row norm + elementwise program (ggml_cuda_ew_program, ew.cuh) ----
// WHY: RMS_NORM, NORM and L2_NORM, each with any run of elementwise nodes after it (MUL by a weight, ADD a bias, SCALE, a gate
// act(g) * ..., optionally the q8_1 of the result for the MMVQ that reads it), are this one kernel: one block per row, the program
// as its epilogue. It replaces the per-combination kernels (norm+mul+add, rms_norm+mul+add+scale with vector/scalar/BF16 variants,
// l2_norm, rms_norm_mul_q8_1 and their launchers).

// 4 consecutive values of x as float4, x + 4*i is aligned to 4 values
template <typename T>
static __device__ __forceinline__ float4 rms_norm_load4(const T * x, const int i) {
    if constexpr (std::is_same_v<T, nv_bfloat16>) {
        __align__(8) nv_bfloat162 v[2];
        ggml_cuda_memcpy_1<sizeof(v)>(v, x + 4*i);
        const float2 lo = ggml_cuda_cast<float2>(v[0]);
        const float2 hi = ggml_cuda_cast<float2>(v[1]);
        return make_float4(lo.x, lo.y, hi.x, hi.y);
    } else {
        return ((const float4 *) x)[i];
    }
}

// the sum of squares of a row of x in float4 groups, in the order of the former vector RMS_NORM kernel (the GDN prologue in
// gated_delta_net.cu reproduces that order for 128 values)
template <typename T>
static __device__ __forceinline__ float ew_norm_sum_sq_vec(const char * xrow, const int ncols4) {
    float tmp = 0.0f;
    for (int i = threadIdx.x; i < ncols4; i += blockDim.x) {
        const float4 v = rms_norm_load4((const T *) xrow, i);
        tmp += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
    }
    return tmp;
}

// N steps; the steps from 1 on run on the normalised value
template <int N>
static __global__ void ew_norm_kernel(const ggml_cuda_ew_program p, const uint3 ne1, const uint3 ne2, const bool vec) {
    ggml_cuda_pdl_lc();
    const uint2    d1 = fast_div_modulo(blockIdx.x, ne1); // <i / ne1, row>
    const uint2    d2 = fast_div_modulo(d1.x, ne2);       // <sample, channel>
    const int      ncols = p.ne[0];
    const ggml_cuda_ew_operand & xo = p.step[0].t;
    const char * xrow = xo.data + (d1.y*xo.s[1] + d2.y*xo.s[2] + d2.x*xo.s[3]) * (xo.type == GGML_TYPE_F32 ? 4 : 2); // F32, or F16/BF16

    __shared__ float2 s_sum[32];

    ggml_cuda_pdl_sync();

    // the value the norm sees: x, or x * pre
    const auto xval = [&](const uint32_t i, const uint32_t (&cc)[4]) {
        const float v = ew_read(xo, i, cc);
        return p.has_pre ? __fmul_rn(v, ew_read(p.pre, i, cc)) : v;
    };

    uint32_t c[4] = { 0, d1.y, d2.y, d2.x };
    float2   sums = make_float2(0.0f, 0.0f); // sum of squares, sum
    if (vec) {
        sums.x = xo.type == GGML_TYPE_BF16 ? ew_norm_sum_sq_vec<nv_bfloat16>(xrow, ncols/4) : ew_norm_sum_sq_vec<float>(xrow, ncols/4);
    } else {
        for (int col = threadIdx.x; col < ncols; col += blockDim.x) {
            c[0] = col;
            const float xi = xval(blockIdx.x*ncols + col, c);
            sums.x += xi*xi;
            sums.y += xi;
        }
    }
    sums = block_reduce<block_reduce_method::SUM>(sums, s_sum);

    float scale, mean = 0.0f;
    if (p.norm == GGML_OP_RMS_NORM) {
        scale = rsqrtf(sums.x / ncols + p.eps);
    } else if (p.norm == GGML_OP_NORM) {
        mean  = sums.y / ncols;
        scale = rsqrtf(sums.x / ncols - mean*mean + p.eps);
    } else { // L2_NORM, from https://pytorch.org/docs/stable/generated/torch.nn.functional.normalize.html
        scale = rsqrtf(fmaxf(sums.x, p.eps * p.eps));
    }

    // with a q8_1 output the loop bound is a multiple of 32, so the 32 lanes that share a block of it all take part
    for (int col = threadIdx.x; col < ncols; col += blockDim.x) {
        c[0] = col;
        const uint32_t i = blockIdx.x*ncols + col;
        float v = (xval(i, c) - mean) * scale;
#pragma unroll
        for (int s = 1; s < N; ++s) {
            v = ew_apply(p.step[s], v, i, c);
        }
        if (p.write_dst) {
            ew_write(p.dst, i, c, v);
        }
        if (p.q8) {
            ew_store_q8_1_at(p, i, v);
        }
    }
}

template <int N>
static void ew_norm_launch(ggml_backend_cuda_context & ctx, const ggml_cuda_ew_program & p) {
    if (p.n_steps != N) {
        if constexpr (N < GGML_CUDA_EW_MAX_STEPS) {
            ew_norm_launch<N + 1>(ctx, p);
        }
        return;
    }
    const ggml_cuda_ew_operand & x = p.step[0].t;
    const int64_t ncols = p.ne[0];
    const int64_t nrows = p.ne[1]*p.ne[2]*p.ne[3];
    // (ncols == 1 has stride 0 in dim 0: the scalar path reads through the strides, only the vector path needs them to be 1)
    GGML_ASSERT(ncols > 0 && nrows <= std::numeric_limits<int>::max() && nrows*ncols <= std::numeric_limits<uint32_t>::max());

    // 16 byte loads of x for the RMS sum (F32/BF16, aligned, rows of up to 4096 float4), the block size by the number of float4 as before
    const size_t ts = ggml_type_size(x.type);
    const bool vec = p.norm == GGML_OP_RMS_NORM && !p.has_pre && x.s[0] == 1 && ncols % 4 == 0 && ncols/4 <= 4096 && (x.type == GGML_TYPE_F32 || x.type == GGML_TYPE_BF16) &&
        (uintptr_t) x.data % 16 == 0 && x.s[1]*ts % 16 == 0 && x.s[2]*ts % 16 == 0 && x.s[3]*ts % 16 == 0;
    // WHY: the block size follows the row length on every path (the scalar path used 256 threads for any row under 1024, but the
    // l2_norm / l2_clip kernels it replaced ran one warp for rows under 1024: Inkling's 128-wide head norms paid a block reduction
    // (shared memory + barrier) per launch, about 300 launches per decoded token)
    const int n4 = (ncols + 3)/4;
    const int bs = n4 <= 32 ? 32 : n4 <= 128 ? 128 : n4 <= 256 ? 256 : n4 <= 512 ? 512 : 1024;
    GGML_ASSERT(!p.q8 || ncols % QK8_1 == 0);

    const ggml_cuda_kernel_launch_params launch_params((dim3) nrows, bs, 0, ctx.stream());
    ggml_cuda_kernel_launch(ew_norm_kernel<N>, launch_params, p, init_fastdiv_values(p.ne[1]), init_fastdiv_values(p.ne[2]), vec);
}

void ggml_cuda_op_ew_norm(ggml_backend_cuda_context & ctx, const ggml_cuda_ew_program & p) {
    ew_norm_launch<1>(ctx, p);
}

// a lone RMS_NORM, NORM or L2_NORM node
void ggml_cuda_op_row_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_ew_program p;
    p.norm    = dst->op;
    p.eps     = ggml_get_op_params_f32(dst, 0);
    p.n_steps = 1;
    GGML_ASSERT(p.eps >= 0.0f);
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        p.ne[d] = dst->ne[d];
    }
    GGML_ASSERT(ggml_cuda_ew_addr(dst->src[0], p.ne, p.step[0].t) && ggml_cuda_ew_addr(dst, p.ne, p.dst));
    ggml_cuda_op_ew_norm(ctx, p);
}

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    int num_groups = dst->op_params[0];

    float eps;
    memcpy(&eps, dst->op_params + 1, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    int group_size = src0->ne[0] * src0->ne[1] * ((src0->ne[2] + num_groups - 1) / num_groups);
    group_norm_f32_cuda(src0_d, dst_d, num_groups * src0->ne[3], eps, group_size, ggml_nelements(src0), stream);
}

void ggml_cuda_op_rms_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * grad  = dst->src[0]; // gradients
    const ggml_tensor * src0f = dst->src[1]; // src0 from forward pass

    const float * grad_d  = (const float *) grad->data;
    const float * src0f_d = (const float *) src0f->data;
    float       * dst_d   = (float       *) dst->data;

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(grad));

    GGML_ASSERT( grad->type == GGML_TYPE_F32);
    GGML_ASSERT(src0f->type == GGML_TYPE_F32);
    GGML_ASSERT(  dst->type == GGML_TYPE_F32);

    const int64_t ne00 = src0f->ne[0];
    const int64_t nrows = ggml_nrows(src0f);

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    rms_norm_back_f32_cuda(grad_d, src0f_d, dst_d, ne00, nrows, eps, stream);
}

