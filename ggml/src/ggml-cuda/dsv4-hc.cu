#include "common.cuh"
#include "convert.cuh"
#include "dsv4-hc.cuh"


static constexpr int DSV4_HC = 4;


static __device__ void dsv4_hc_comb_norm_cols(float * comb, float eps) {
    for (int idst = 0; idst < DSV4_HC; ++idst) {
        float sum = eps;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __device__ void dsv4_hc_comb_norm_rows(float * comb, float eps) {
    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float sum = eps;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __global__ void dsv4_hc_comb_f32(
        const float * mixes,
        const float * scale,
        const float * base,
        float * dst,
        int64_t n_tokens,
        int64_t sm0,
        int64_t sm1,
        int64_t ss0,
        int64_t sb0,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float eps,
        int32_t n_iter) {
    constexpr int comb_offset = 2*DSV4_HC;

    ggml_cuda_pdl_lc();
    const int64_t it = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (it >= n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const float scale_comb = scale[2*ss0];
    float comb[DSV4_HC*DSV4_HC];

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float max = -INFINITY;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = mixes[(comb_offset + idx)*sm0 + it*sm1] * scale_comb + base[(comb_offset + idx)*sb0];
            comb[idx] = v;
            max = fmaxf(max, v);
        }

        float sum = 0.0f;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = expf(comb[idx] - max);
            comb[idx] = v;
            sum += v;
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            comb[idx] = comb[idx] * inv_sum + eps;
        }
    }

    dsv4_hc_comb_norm_cols(comb, eps);
    for (int32_t i = 1; i < n_iter; ++i) {
        dsv4_hc_comb_norm_rows(comb, eps);
        dsv4_hc_comb_norm_cols(comb, eps);
    }

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            dst[idst*sd0 + isrc*sd1 + it*sd2] = comb[idx];
        }
    }
}

template <bool gated, typename T>
static __global__ void dsv4_hc_pre(
        const T * x,
        const T * weights,
        T * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sx2,
        int64_t sw0,
        int64_t sw1,
        int64_t sw2,
        int64_t sd0,
        int64_t sd1,
        float   scale) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0 = ir % n_embd;
    const int64_t it = ir / n_embd;

    float sum = 0.0f;
    for (int64_t ih = 0; ih < hc; ++ih) {
        const float xv = ggml_cuda_cast<float>(x[i0*sx0 + ih*sx1 + it*sx2]);
        float wv;
        if constexpr (gated) {
            wv = 1.0f / (1.0f + expf(-ggml_cuda_cast<float>(weights[i0*sw0 + ih*sw1 + it*sw2])));
        } else {
            wv = ggml_cuda_cast<float>(weights[ih*sw0 + it*sw1]);
        }
        sum += xv * wv;
    }

    dst[i0*sd0 + it*sd1] = ggml_cuda_cast<T>(scale * sum);
}

// WHY: the gated pre is bandwidth-bound on two [n_embd, hc, tokens] F32 reads; one thread per 4 columns
// issues 16-byte loads. Same sum order per column, so bit-identical to the scalar kernel.
static __global__ void dsv4_hc_pre_gated_vec4_f32(
        const float * x, const float * gate, float * dst,
        int64_t n_embd, int64_t hc, int64_t n_tokens,
        int64_t sx1, int64_t sx2, int64_t sw1, int64_t sw2, int64_t sd1, float scale) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (ir >= (n_embd/4) * n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0 = (ir % (n_embd/4)) * 4;
    const int64_t it = ir / (n_embd/4);

    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int64_t ih = 0; ih < hc; ++ih) {
        const float4 xv = *(const float4 *) (x    + i0 + ih*sx1 + it*sx2);
        const float4 gv = *(const float4 *) (gate + i0 + ih*sw1 + it*sw2);
        sum.x += xv.x * (1.0f / (1.0f + expf(-gv.x)));
        sum.y += xv.y * (1.0f / (1.0f + expf(-gv.y)));
        sum.z += xv.z * (1.0f / (1.0f + expf(-gv.z)));
        sum.w += xv.w * (1.0f / (1.0f + expf(-gv.w)));
    }

    *(float4 *) (dst + i0 + it*sd1) = make_float4(scale*sum.x, scale*sum.y, scale*sum.z, scale*sum.w);
}

// WHY: one thread per (column, token) writes all DSV4_HC streams, reading each residual stream once
// instead of 4x when comb is present.
template <bool has_comb, bool gated>
static __global__ void dsv4_hc_post_f32(
        const float * x, const float * residual, const float * post, const float * comb, float * dst,
        int64_t n_embd, int64_t n_tokens,
        int64_t sx0, int64_t sx1, int64_t sr0, int64_t sr1, int64_t sr2,
        int64_t sp0, int64_t sp1, int64_t sc0, int64_t sc1, int64_t sc2,
        int64_t sd0, int64_t sd1, int64_t sd2, float gate_scale_in, float gate_scale_out) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (ir >= n_embd * n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0 = ir % n_embd;
    const int64_t it = ir / n_embd;

    const float xv = x[i0*sx0 + it*sx1];
    float res[DSV4_HC];
#pragma unroll
    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        res[isrc] = residual[i0*sr0 + isrc*sr1 + it*sr2];
    }

#pragma unroll
    for (int idst = 0; idst < DSV4_HC; ++idst) {
        float p = post[idst*sp0 + it*sp1];
        if constexpr (gated) {
            p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
        }
        float sum = xv * p;
        if constexpr (has_comb) {
#pragma unroll
            for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
                sum += res[isrc] * comb[idst*sc0 + isrc*sc1 + it*sc2];
            }
        } else {
            sum += res[idst];
        }
        dst[i0*sd0 + idst*sd1 + it*sd2] = sum;
    }
}

// WHY: 16-byte vectorized identity-comb post (one thread writes 4 columns across all DSV4_HC streams).
template <bool gated>
static __global__ void dsv4_hc_post_nocomb_vec4_f32(
        const float * x, const float * residual, const float * post, float * dst,
        int64_t n_embd, int64_t n_tokens,
        int64_t sx1, int64_t sr1, int64_t sr2, int64_t sp0, int64_t sp1,
        int64_t sd1, int64_t sd2, float gate_scale_in, float gate_scale_out) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (ir >= (n_embd/4) * n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0 = (ir % (n_embd/4)) * 4;
    const int64_t it = ir / (n_embd/4);

    const float4 xv = *(const float4 *) (x + i0 + it*sx1);
#pragma unroll
    for (int idst = 0; idst < DSV4_HC; ++idst) {
        float p = post[idst*sp0 + it*sp1];
        if constexpr (gated) {
            p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
        }
        const float4 r = *(const float4 *) (residual + i0 + idst*sr1 + it*sr2);
        *(float4 *) (dst + i0 + idst*sd1 + it*sd2) =
            make_float4(xv.x*p + r.x, xv.y*p + r.y, xv.z*p + r.z, xv.w*p + r.w);
    }
}

// WHY: fused hc_post + next-mix grouped RMS norm: writes the F32 residual AND its normalized row in one
// pass, eliminating the norm kernel's global re-read of the new residual (64 MB at 2048 tokens).
// EARLY=true (decode/small batches): hoists all loads ahead of reductions to overlap memory latency
// (cuts 10.9 -> 4.6 us/launch on gfx1151); EARLY=false (prefill): streams per-stream to keep occupancy high.
template <bool gated, int CAP, bool EARLY>
static __global__ void __launch_bounds__(256) dsv4_hc_post_norm_f32(
        const float * x, const float * residual, const float * post, const float * wn, float * dst, float * xn,
        int64_t n_embd, int64_t sx1, int64_t sr1, int64_t sr2, int64_t sp0, int64_t sp1,
        int64_t sd1, int64_t sd2, int64_t sn1, int64_t sn2,
        float gate_scale_in, float gate_scale_out, float eps) {
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    const int64_t it = blockIdx.x;
    const int     n4 = (int) (n_embd / 4);

    float4 rv[DSV4_HC][CAP];
    float  ss[DSV4_HC];

    if constexpr (EARLY) {
        float  pw[DSV4_HC];
        float4 xs[CAP];
        float4 rr[DSV4_HC][CAP];
        float4 wv[DSV4_HC][CAP];
#pragma unroll
        for (int s = 0; s < DSV4_HC; ++s) {
            pw[s] = post[s*sp0 + it*sp1];
        }
#pragma unroll
        for (int k = 0; k < CAP; ++k) {
            const int j = threadIdx.x + k*256;
            const bool in = j < n4;
            xs[k] = in ? *(const float4 *) (x + 4*j + it*sx1) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int s = 0; s < DSV4_HC; ++s) {
                rr[s][k] = in ? *(const float4 *) (residual + 4*j + s*sr1 + it*sr2) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                wv[s][k] = in ? *(const float4 *) (wn       + 4*j + s*n_embd)       : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
#pragma unroll
        for (int s = 0; s < DSV4_HC; ++s) {
            float p = pw[s];
            if constexpr (gated) {
                p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
            }
            ss[s] = 0.0f;
#pragma unroll
            for (int k = 0; k < CAP; ++k) {
                const int j = threadIdx.x + k*256;
                float4 r = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (j < n4) {
                    r = make_float4(xs[k].x*p + rr[s][k].x, xs[k].y*p + rr[s][k].y,
                                    xs[k].z*p + rr[s][k].z, xs[k].w*p + rr[s][k].w);
                    *(float4 *) (dst + 4*j + s*sd1 + it*sd2) = r;
                }
                rv[s][k] = r;
                ss[s] += r.x*r.x + r.y*r.y + r.z*r.z + r.w*r.w;
            }
        }
#pragma unroll
        for (int s = 0; s < DSV4_HC; ++s) {
            ss[s] = warp_reduce_sum<WARP_SIZE>(ss[s]);
        }
        __shared__ float s_ss[DSV4_HC][8];
        if (threadIdx.x % WARP_SIZE == 0) {
#pragma unroll
            for (int s = 0; s < DSV4_HC; ++s) {
                s_ss[s][threadIdx.x / WARP_SIZE] = ss[s];
            }
        }
        __syncthreads();
#pragma unroll
        for (int s = 0; s < DSV4_HC; ++s) {
            float t = 0.0f;
#pragma unroll
            for (int w = 0; w < 256/WARP_SIZE; ++w) {
                t += s_ss[s][w];
            }
            const float sc = rsqrtf(t / n_embd + eps);
#pragma unroll
            for (int k = 0; k < CAP; ++k) {
                const int j = threadIdx.x + k*256;
                if (j < n4) {
                    const float4 w = wv[s][k];
                    *(float4 *) (xn + 4*j + s*sn1 + it*sn2) =
                        make_float4((rv[s][k].x*sc)*w.x, (rv[s][k].y*sc)*w.y,
                                    (rv[s][k].z*sc)*w.z, (rv[s][k].w*sc)*w.w);
                }
            }
        }
    } else {
#pragma unroll
        for (int s = 0; s < DSV4_HC; ++s) {
            float p = post[s*sp0 + it*sp1];
            if constexpr (gated) {
                p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
            }
            ss[s] = 0.0f;
#pragma unroll
            for (int k = 0; k < CAP; ++k) {
                const int j = threadIdx.x + k*256;
                float4 r = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (j < n4) {
                    const float4 xv = *(const float4 *) (x + 4*j + it*sx1);
                    const float4 rr = *(const float4 *) (residual + 4*j + s*sr1 + it*sr2);
                    r = make_float4(xv.x*p + rr.x, xv.y*p + rr.y, xv.z*p + rr.z, xv.w*p + rr.w);
                    *(float4 *) (dst + 4*j + s*sd1 + it*sd2) = r;
                }
                rv[s][k] = r;
                ss[s] += r.x*r.x + r.y*r.y + r.z*r.z + r.w*r.w;
            }
            ss[s] = warp_reduce_sum<WARP_SIZE>(ss[s]);
        }
        __shared__ float s_ss[DSV4_HC][8];
        if (threadIdx.x % WARP_SIZE == 0) {
#pragma unroll
            for (int s = 0; s < DSV4_HC; ++s) {
                s_ss[s][threadIdx.x / WARP_SIZE] = ss[s];
            }
        }
        __syncthreads();
#pragma unroll
        for (int s = 0; s < DSV4_HC; ++s) {
            float t = 0.0f;
#pragma unroll
            for (int w = 0; w < 256/WARP_SIZE; ++w) {
                t += s_ss[s][w];
            }
            const float sc = rsqrtf(t / n_embd + eps);
#pragma unroll
            for (int k = 0; k < CAP; ++k) {
                const int j = threadIdx.x + k*256;
                if (j < n4) {
                    const float4 w = *(const float4 *) (wn + 4*j + s*n_embd);
                    *(float4 *) (xn + 4*j + s*sn1 + it*sn2) =
                        make_float4((rv[s][k].x*sc)*w.x, (rv[s][k].y*sc)*w.y,
                                    (rv[s][k].z*sc)*w.z, (rv[s][k].w*sc)*w.w);
                }
            }
        }
    }
}

// gated: post = gate_scale_out*sigmoid(gate_scale_in*post), the fused SCALE -> SIGMOID -> SCALE chain of qwen4exp
template <bool has_comb, bool gated, typename T>
static __global__ void dsv4_hc_post(
        const T * x,
        const T * residual,
        const T * post,
        const T * comb,
        T * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sr0,
        int64_t sr1,
        int64_t sr2,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float gate_scale_in,
        float gate_scale_out) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * hc * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0   = ir % n_embd;
    const int64_t idst = (ir / n_embd) % hc;
    const int64_t it   = ir / (n_embd * hc);

    float p = ggml_cuda_cast<float>(post[idst*sp0 + it*sp1]);
    if constexpr (gated) {
        p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
    }

    float sum = ggml_cuda_cast<float>(x[i0*sx0 + it*sx1]) * p;
    if constexpr (has_comb) {
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            sum += ggml_cuda_cast<float>(residual[i0*sr0 + isrc*sr1 + it*sr2]) * ggml_cuda_cast<float>(comb[idst*sc0 + isrc*sc1 + it*sc2]);
        }
    } else {
        sum += ggml_cuda_cast<float>(residual[i0*sr0 + idst*sr1 + it*sr2]);
    }

    dst[i0*sd0 + idst*sd1 + it*sd2] = ggml_cuda_cast<T>(sum);
}

// fused dst = scale_out*sigmoid(x*scale_in + base) + bias_out
static __global__ void dsv4_hc_weights_f32(
        const float * x,
        const float * scale_in,
        const float * base,
        float * dst,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx1,
        int64_t sd1,
        float scale_out,
        float bias_out) {
    ggml_cuda_pdl_lc();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= hc * n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t ih = i % hc;
    const int64_t it = i / hc;

    const float v = x[ih + it*sx1] * scale_in[0] + base[ih];
    dst[ih + it*sd1] = scale_out / (1.0f + expf(-v)) + bias_out;
}

void ggml_cuda_op_dsv4_hc_weights(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * scale_in,
        const ggml_tensor * base, ggml_tensor * dst) {
    const int64_t hc       = x->ne[0];
    const int64_t n_tokens = x->ne[1];

    const int block_size = 256;
    const int64_t nr = hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_weights_f32, launch_params,
            (const float *) x->data, (const float *) scale_in->data, (const float *) base->data, (float *) dst->data,
            hc, n_tokens,
            (int64_t) (x->nb[1] / sizeof(float)), (int64_t) (dst->nb[1] / sizeof(float)),
            ggml_get_op_params_f32(dst, 0), ggml_get_op_params_f32(dst, 1));
}

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mixes = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * base  = dst->src[2];

    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    constexpr int64_t hc_mix_dim = (2 + DSV4_HC)*DSV4_HC;

    GGML_ASSERT(mixes->ne[0] == hc_mix_dim);
    GGML_ASSERT(dst->ne[0] == DSV4_HC);
    GGML_ASSERT(dst->ne[1] == DSV4_HC);
    GGML_ASSERT(dst->ne[2] == mixes->ne[1]);
    GGML_ASSERT(scale->ne[0] >= 3);
    GGML_ASSERT(base->ne[0] == hc_mix_dim);

    GGML_TENSOR_LOCALS(size_t, nbm, mixes, nb);
    GGML_TENSOR_LOCALS(size_t, nbs, scale, nb);
    GGML_TENSOR_LOCALS(size_t, nbb, base,  nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,   nb);

    const int64_t n_tokens = mixes->ne[1];
    const float eps = ggml_get_op_params_f32(dst, 0);
    const int32_t n_iter = ggml_get_op_params_i32(dst, 1);

    const int block_size = 256;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((n_tokens + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_comb_f32, launch_params,
            (const float *) mixes->data, (const float *) scale->data, (const float *) base->data, (float *) dst->data,
            n_tokens,
            nbm0 / sizeof(float), nbm1 / sizeof(float),
            nbs0 / sizeof(float),
            nbb0 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            eps, n_iter);
}

template <typename T>
static void dsv4_hc_pre_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x       = dst->src[0];
    const ggml_tensor * weights = dst->src[1];

    GGML_ASSERT(x->type == dst->type);
    GGML_ASSERT(weights->type == dst->type);

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

    const int block_size = 256;
    const int64_t nr = n_embd * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    if constexpr (std::is_same_v<T, float>) {
        if (gated && n_embd % 4 == 0 && nbx0 == sizeof(float) && nbw0 == sizeof(float) && nbd0 == sizeof(float) &&
                nbx1 % 16 == 0 && nbx2 % 16 == 0 && nbw1 % 16 == 0 && nbw2 % 16 == 0 && nbd1 % 16 == 0 &&
                (uintptr_t) x->data % 16 == 0 && (uintptr_t) weights->data % 16 == 0 && (uintptr_t) dst->data % 16 == 0) {
            const int64_t nr4 = (n_embd / 4) * n_tokens;
            const ggml_cuda_kernel_launch_params lp4(dim3((nr4 + block_size - 1) / block_size, 1, 1), block_dims, 0, ctx.stream());
            ggml_cuda_kernel_launch(dsv4_hc_pre_gated_vec4_f32, lp4,
                    (const float *) x->data, (const float *) weights->data, (float *) dst->data,
                    n_embd, hc, n_tokens,
                    nbx1 / sizeof(float), nbx2 / sizeof(float), nbw1 / sizeof(float), nbw2 / sizeof(float),
                    nbd1 / sizeof(float), scale);
            return;
        }
    }
    auto kernel = gated ? dsv4_hc_pre<true, T> : dsv4_hc_pre<false, T>;
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const T *) x->data, (const T *) weights->data, (T *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(T), nbx1 / sizeof(T), nbx2 / sizeof(T),
            nbw0 / sizeof(T), nbw1 / sizeof(T), nbw2 / sizeof(T),
            nbd0 / sizeof(T), nbd1 / sizeof(T),
            scale);
}

void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_F32:
            dsv4_hc_pre_cuda<float>(ctx, dst);
            break;
        case GGML_TYPE_BF16:
            dsv4_hc_pre_cuda<nv_bfloat16>(ctx, dst);
            break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(dst->type));
    }
}

bool ggml_cuda_dsv4_hc_post_vec4_ok(const ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * r = dst->src[1];
    return dst->type == GGML_TYPE_F32 && dst->src[3] == nullptr && x->ne[0] % 4 == 0 &&
        x->nb[0] == sizeof(float) && r->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float) &&
        x->nb[1] % 16 == 0 && r->nb[1] % 16 == 0 && r->nb[2] % 16 == 0 && dst->nb[1] % 16 == 0 && dst->nb[2] % 16 == 0 &&
        (uintptr_t) x->data % 16 == 0 && (uintptr_t) r->data % 16 == 0 && (uintptr_t) dst->data % 16 == 0;
}

template <typename T>
static void dsv4_hc_post_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out, ggml_tensor * norm_mul) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * comb     = dst->src[3];

    // when fused, read the raw post weights from before the [SCALE ->] SIGMOID -> SCALE chain
    const bool          gated = gate_scale_out != nullptr;
    const ggml_tensor * post  = gated
        ? (gate_scale_in != nullptr ? gate_scale_in->src[0] : gate_scale_out->src[0]->src[0])
        : dst->src[2];

    const float gate_in  = (gated && gate_scale_in != nullptr) ? ggml_get_op_params_f32(gate_scale_in,  0) : 1.0f;
    const float gate_out = gated ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;

    GGML_ASSERT(x->type == dst->type);
    GGML_ASSERT(residual->type == dst->type);
    GGML_ASSERT(post->type == dst->type);
    GGML_ASSERT(comb == nullptr || comb->type == dst->type);

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    const size_t nbc0 = comb ? comb->nb[0] : 0;
    const size_t nbc1 = comb ? comb->nb[1] : 0;
    const size_t nbc2 = comb ? comb->nb[2] : 0;

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    const int block_size = 256;
    const dim3 block_dims(block_size, 1, 1);

    if constexpr (std::is_same_v<T, float>) {
        if (norm_mul != nullptr) {
            GGML_ASSERT(hc == DSV4_HC && comb == nullptr && ggml_cuda_dsv4_hc_post_vec4_ok(dst));
            const ggml_tensor * rms = norm_mul->src[0];
            const ggml_tensor * wn  = norm_mul->src[1];
            const float eps = ggml_get_op_params_f32(rms, 0);
            const ggml_cuda_kernel_launch_params lp_norm(dim3(n_tokens, 1, 1), block_dims, 0, ctx.stream());
            const bool early = n_tokens <= 16;
            auto launch_norm = [&](auto fn) {
                ggml_cuda_kernel_launch(fn, lp_norm,
                        (const float *) x->data, (const float *) residual->data, (const float *) post->data,
                        (const float *) wn->data, (float *) dst->data, (float *) norm_mul->data,
                        n_embd, nbx1 / sizeof(float), nbr1 / sizeof(float), nbr2 / sizeof(float),
                        nbp0 / sizeof(float), nbp1 / sizeof(float),
                        nbd1 / sizeof(float), nbd2 / sizeof(float),
                        norm_mul->nb[1] / sizeof(float), norm_mul->nb[2] / sizeof(float),
                        gate_in, gate_out, eps);
            };
            if (n_embd <= 1024) {
                if (early) { launch_norm(gated ? dsv4_hc_post_norm_f32<true, 1, true>  : dsv4_hc_post_norm_f32<false, 1, true>); }
                else       { launch_norm(gated ? dsv4_hc_post_norm_f32<true, 1, false> : dsv4_hc_post_norm_f32<false, 1, false>); }
            } else if (n_embd <= 2048) {
                if (early) { launch_norm(gated ? dsv4_hc_post_norm_f32<true, 2, true>  : dsv4_hc_post_norm_f32<false, 2, true>); }
                else       { launch_norm(gated ? dsv4_hc_post_norm_f32<true, 2, false> : dsv4_hc_post_norm_f32<false, 2, false>); }
            } else {
                GGML_ASSERT(n_embd <= 4096);
                if (early) { launch_norm(gated ? dsv4_hc_post_norm_f32<true, 4, true>  : dsv4_hc_post_norm_f32<false, 4, true>); }
                else       { launch_norm(gated ? dsv4_hc_post_norm_f32<true, 4, false> : dsv4_hc_post_norm_f32<false, 4, false>); }
            }
            return;
        }
        if (hc == DSV4_HC) {
            if (ggml_cuda_dsv4_hc_post_vec4_ok(dst)) {
                const int64_t nr4 = (n_embd / 4) * n_tokens;
                const ggml_cuda_kernel_launch_params lp4(dim3((nr4 + block_size - 1) / block_size, 1, 1), block_dims, 0, ctx.stream());
                auto k4 = gated ? dsv4_hc_post_nocomb_vec4_f32<true> : dsv4_hc_post_nocomb_vec4_f32<false>;
                ggml_cuda_kernel_launch(k4, lp4,
                        (const float *) x->data, (const float *) residual->data, (const float *) post->data, (float *) dst->data,
                        n_embd, n_tokens,
                        nbx1 / sizeof(float), nbr1 / sizeof(float), nbr2 / sizeof(float),
                        nbp0 / sizeof(float), nbp1 / sizeof(float),
                        nbd1 / sizeof(float), nbd2 / sizeof(float),
                        gate_in, gate_out);
                return;
            }
            const int64_t nr1 = n_embd * n_tokens;
            const ggml_cuda_kernel_launch_params lp1(dim3((nr1 + block_size - 1) / block_size, 1, 1), block_dims, 0, ctx.stream());
            auto k1 = comb ? (gated ? dsv4_hc_post_f32<true,  true> : dsv4_hc_post_f32<true,  false>)
                           : (gated ? dsv4_hc_post_f32<false, true> : dsv4_hc_post_f32<false, false>);
            ggml_cuda_kernel_launch(k1, lp1,
                    (const float *) x->data, (const float *) residual->data,
                    (const float *) post->data, comb ? (const float *) comb->data : nullptr, (float *) dst->data,
                    n_embd, n_tokens,
                    nbx0 / sizeof(float), nbx1 / sizeof(float),
                    nbr0 / sizeof(float), nbr1 / sizeof(float), nbr2 / sizeof(float),
                    nbp0 / sizeof(float), nbp1 / sizeof(float),
                    nbc0 / sizeof(float), nbc1 / sizeof(float), nbc2 / sizeof(float),
                    nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
                    gate_in, gate_out);
            return;
        }
    }

    const int64_t nr = n_embd * hc * n_tokens;
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = comb ? (gated ? dsv4_hc_post<true,  true, T> : dsv4_hc_post<true,  false, T>)
                       : (gated ? dsv4_hc_post<false, true, T> : dsv4_hc_post<false, false, T>);
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const T *) x->data, (const T *) residual->data,
            (const T *) post->data, comb ? (const T *) comb->data : nullptr, (T *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(T), nbx1 / sizeof(T),
            nbr0 / sizeof(T), nbr1 / sizeof(T), nbr2 / sizeof(T),
            nbp0 / sizeof(T), nbp1 / sizeof(T),
            nbc0 / sizeof(T), nbc1 / sizeof(T), nbc2 / sizeof(T),
            nbd0 / sizeof(T), nbd1 / sizeof(T), nbd2 / sizeof(T),
            gate_in, gate_out);
}

void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out, ggml_tensor * norm_mul) {
    switch (dst->type) {
        case GGML_TYPE_F32:
            dsv4_hc_post_cuda<float>(ctx, dst, gate_scale_in, gate_scale_out, norm_mul);
            break;
        case GGML_TYPE_BF16:
            GGML_ASSERT(norm_mul == nullptr);
            dsv4_hc_post_cuda<nv_bfloat16>(ctx, dst, gate_scale_in, gate_scale_out, nullptr);
            break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(dst->type));
    }
}
