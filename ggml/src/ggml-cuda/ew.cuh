#pragma once

#include "unary.cuh"
#include "convert.cuh"

// ---- elementwise programs ----
// WHY: one small per-element program (ggml_cuda_ew_program) is the epilogue of every elementwise chain and of the row norms:
// a kernel that owns the loop (ew_chain_kernel in unary.cu, ew_norm_kernel in norm.cu) runs the same steps on the value it
// computes. They replace the hand-written fused ops and their pattern matchers (fusion.cu: ggml_cuda_try_fuse_ew_chain).

#define GGML_CUDA_EW_MAX_STEPS 9 // the initial value plus up to 8 steps

// the unary ops a program may contain: X(ggml_unary_op suffix, device function below); one list for matcher and kernel
#define GGML_CUDA_EW_UNARY_OPS(X) \
    X(ABS, op_abs) X(NEG, op_neg) X(GELU, op_gelu) X(GELU_ERF, op_gelu_erf) X(GELU_QUICK, op_gelu_quick) X(SILU, op_silu) \
    X(TANH, op_tanh) X(RELU, op_relu) X(SIGMOID, op_sigmoid) X(HARDSIGMOID, op_hardsigmoid) X(HARDSWISH, op_hardswish) \
    X(EXP, op_exp) X(SOFTPLUS, op_softplus) X(ELU, op_elu)

// a tensor read (or written) at the output coordinates
struct ggml_cuda_ew_operand {
    const char * data  = nullptr;
    int64_t      s[4]  = {};                 // strides in elements, 0 where the tensor broadcasts
    ggml_type    type  = GGML_TYPE_F32;      // F32, F16 or BF16
    bool         dense = false;              // same layout as the output: element i
};

struct ggml_cuda_ew_step {
    int                  op   = GGML_OP_NONE; // ADD/SUB/MUL/DIV: x = x op fn(t). SCALE: a*x+b. CLAMP: [a, b]. SQR SQRT SIN COS LOG, UNARY: fn(x)
    int                  fn   = 0;            // ggml_unary_op: the UNARY step, or applied to the operand t of a binary step (0: none)
    bool                 swap = false;        // t op x instead of x op t (SUB, DIV)
    float                a    = 0.0f;
    float                b    = 0.0f;
    ggml_cuda_ew_operand t;
};

// step[0] only supplies the first value: a load of step[0].t, or, with norm != NONE, that row of the input normalised
struct ggml_cuda_ew_program {
    int                  n_steps = 0;
    int64_t              ne[4]   = {};        // output shape: the iteration space
    ggml_cuda_ew_step    step[GGML_CUDA_EW_MAX_STEPS];
    ggml_cuda_ew_operand dst;
    // a row norm in front of the steps: GGML_OP_RMS_NORM, GGML_OP_NORM or GGML_OP_L2_NORM over dim 0 (norm.cu)
    int                  norm = GGML_OP_NONE;
    float                eps  = 0.0f;
    bool                 has_pre = false;     // the norm reads x * pre (the per-column weight in front of an L2_NORM)
    ggml_cuda_ew_operand pre;
    // the q8_1 of the final value (what MMVQ reads: columns of q8_k consecutive values of the dense output, n_pad/QK8_1 blocks each),
    // dst is written too when write_dst
    void *               q8        = nullptr;
    int64_t              q8_k      = 0;
    int64_t              q8_n_pad  = 0;
    bool                 write_dst = true;
};

void ggml_cuda_op_ew_chain(ggml_backend_cuda_context & ctx, const ggml_cuda_ew_program & p);
void ggml_cuda_op_ew_norm (ggml_backend_cuda_context & ctx, const ggml_cuda_ew_program & p);

// t read at the coordinates of an output of shape ne; false if it cannot be addressed that way
static inline bool ggml_cuda_ew_addr(const ggml_tensor * t, const int64_t * ne, ggml_cuda_ew_operand & o) {
    if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_BF16) {
        return false;
    }
    const size_t ts = ggml_type_size(t->type);
    int64_t dense_stride = 1;
    o.data  = (const char *) t->data;
    o.type  = t->type;
    o.dense = true;
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if ((t->ne[d] != 1 && t->ne[d] != ne[d]) || t->nb[d] % ts != 0) {
            return false;
        }
        o.s[d] = t->ne[d] == 1 ? 0 : (int64_t) (t->nb[d] / ts);
        if (ne[d] != 1 && (t->ne[d] != ne[d] || o.s[d] != dense_stride)) {
            o.dense = false;
        }
        dense_stride *= ne[d];
    }
    return true;
}

// ---- device side ----

static __device__ __forceinline__ float op_abs(float x) {
    return fabsf(x);
}

static __device__ __forceinline__ float op_sgn(float x) {
    return (x > 0.f ? 1.f : ((x < 0.f ? -1.f : 0.f)));
}

static __device__ __forceinline__ float op_neg(float x) {
    return -x;
}

static __device__ __forceinline__ float op_step(float x) {
    return x > 0.0f;
}

static __device__ __forceinline__ float op_gelu(float x) {
    return ggml_cuda_op_gelu_single(x);
}

static __device__ __forceinline__ float op_gelu_erf(float x) {
    const float SQRT_2_INV = 0.70710678118654752440084436210484f;

    return 0.5f*x*(1.0f + erff(x*SQRT_2_INV));
}

static __device__ __forceinline__ float op_gelu_quick(float x) {
    const float GELU_QUICK_COEF = -1.702f;

    return x * (1.0f / (1.0f + expf(GELU_QUICK_COEF * x)));
}

static __device__ __forceinline__ float op_silu(float x) {
    return ggml_cuda_op_silu_single(x);
}

static __device__ __forceinline__ float op_tanh(float x) {
    return tanhf(x);
}

static __device__ __forceinline__ float op_relu(float x) {
    return fmaxf(x, 0);
}

static __device__ __forceinline__ float op_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static __device__ __forceinline__ float op_hardsigmoid(float x) {
    return fminf(1.0f, fmaxf(0.0f, (x + 3.0f) / 6.0f));
}

static __device__ __forceinline__ float op_hardswish(float x) {
    return x * fminf(1.0f, fmaxf(0.0f, (x + 3.0f) / 6.0f));
}

static __device__ __forceinline__ float op_exp(float x) {
    return expf(x);
}

static __device__ __forceinline__ float op_sqr(float x) {
    return x * x;
}

static __device__ __forceinline__ float op_sqrt(float x) {
    return sqrtf(x);
}

static __device__ __forceinline__ float op_sin(float x) {
    return sinf(x);
}

static __device__ __forceinline__ float op_cos(float x) {
    return cosf(x);
}

static __device__ __forceinline__ float op_log(float x) {
    return logf(x);
}

static __device__ __forceinline__ float op_expm1(float x) {
    return expm1f(x);
}

static __device__ __forceinline__ float op_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

static __device__ __forceinline__ float op_elu(float x) {
    return (x > 0.f) ? x : expm1f(x);
}

static __device__ __forceinline__ float op_floor(float x) {
    return floorf(x);
}

static __device__ __forceinline__ float op_ceil(float x) {
    return ceilf(x);
}

static __device__ __forceinline__ float op_round(float x) {
    return roundf(x);
}

static __device__ __forceinline__ float op_trunc(float x) {
    return trunc(x);
}


static __device__ __forceinline__ float ew_unary(const int fn, const float x) {
    switch (fn) {
#define X(e, f) case GGML_UNARY_OP_##e: return f(x);
        GGML_CUDA_EW_UNARY_OPS(X)
#undef X
        default: return x;
    }
}

// the value of o at the coordinates c; i is the linear index of c in the output (what a dense o is read at)
static __device__ __forceinline__ float ew_read(const ggml_cuda_ew_operand & o, const uint32_t i, const uint32_t (&c)[4]) {
    const int64_t off = o.dense ? int64_t(i) : c[0]*o.s[0] + c[1]*o.s[1] + c[2]*o.s[2] + c[3]*o.s[3];
    switch (o.type) {
        case GGML_TYPE_F16:  return ggml_cuda_cast<float>(((const half *)        o.data)[off]);
        case GGML_TYPE_BF16: return ggml_cuda_cast<float>(((const nv_bfloat16 *) o.data)[off]);
        default:             return ((const float *) o.data)[off];
    }
}

static __device__ __forceinline__ void ew_write(const ggml_cuda_ew_operand & o, const uint32_t i, const uint32_t (&c)[4], const float x) {
    const int64_t off = o.dense ? int64_t(i) : c[0]*o.s[0] + c[1]*o.s[1] + c[2]*o.s[2] + c[3]*o.s[3];
    switch (o.type) {
        case GGML_TYPE_F16:  ((half *)        o.data)[off] = ggml_cuda_cast<half>(x);        break;
        case GGML_TYPE_BF16: ((nv_bfloat16 *) o.data)[off] = ggml_cuda_cast<nv_bfloat16>(x); break;
        default:             ((float *)       o.data)[off] = x;                              break;
    }
}

// the separately rounded mul/add/sub of the unfused chain (no FMA contraction across nodes)
static __device__ __forceinline__ float ew_apply(const ggml_cuda_ew_step & st, const float x, const uint32_t i, const uint32_t (&c)[4]) {
    float y = 0.0f;
    if (st.op == GGML_OP_ADD || st.op == GGML_OP_SUB || st.op == GGML_OP_MUL || st.op == GGML_OP_DIV) {
        y = ew_read(st.t, i, c);
        if (st.fn != 0) {
            y = ew_unary(st.fn, y);
        }
    }
    switch (st.op) {
        case GGML_OP_ADD:   return __fadd_rn(x, y);
        case GGML_OP_SUB:   return st.swap ? __fsub_rn(y, x) : __fsub_rn(x, y);
        case GGML_OP_MUL:   return __fmul_rn(x, y);
        case GGML_OP_DIV:   return st.swap ? y / x : x / y;
        case GGML_OP_SCALE: return st.a * x + st.b;
        case GGML_OP_CLAMP: return fminf(fmaxf(x, st.a), st.b);
        case GGML_OP_SQR:   return op_sqr(x);
        case GGML_OP_SQRT:  return op_sqrt(x);
        case GGML_OP_SIN:   return op_sin(x);
        case GGML_OP_COS:   return op_cos(x);
        case GGML_OP_LOG:   return op_log(x);
        case GGML_OP_UNARY: return ew_unary(st.fn, x);
        default:            return x;
    }
}

// same arithmetic as quantize_q8_1 (quantize.cu): one value per thread, the 32 threads of a block share its scale
static __device__ __forceinline__ void ew_store_q8_1(block_q8_1 * y, const int64_t ib, const int iqs, const float xi) {
    const float amax = warp_reduce_max<QK8_1>(fabsf(xi));
    const float d    = amax / 127.0f;
    const int8_t q   = amax == 0.0f ? 0 : roundf(xi / d);

    const int sum = warp_reduce_sum<QK8_1, true>((int) q);

    y[ib].qs[iqs] = q;
    if (iqs == 0) {
        y[ib].ds = make_half2(d, d * sum);
    }
}

// the q8_1 of output element i (linear index into the dense output): both kernels store it through this one function; all 32 lanes
// of the warp holding a block must call it
static __device__ __forceinline__ void ew_store_q8_1_at(const ggml_cuda_ew_program & p, const uint32_t i, const float v) {
    const uint32_t col = i / (uint32_t) p.q8_k;
    const uint32_t e   = i - col*(uint32_t) p.q8_k;
    ew_store_q8_1((block_q8_1 *) p.q8, (int64_t) col*(p.q8_n_pad/QK8_1) + e/QK8_1, (int) (e % QK8_1), v);
}
