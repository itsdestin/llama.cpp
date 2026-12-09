#pragma once
#include "common.cuh"

// One routed-MoE FFN block for a single token (decode), in ONE kernel launch:
//   router GEMV -> softmax/sigmoid -> top-k -> weight norm -> routed gate/up/SwiGLU -> routed down
//   -> weighted sum -> (optional) shared expert gate/up/down scaled by sigmoid(gate_inp . x)
// Everything arrives as raw tensors, so the kernel works for any model whose graph has this shape
// (qwen4exp, qwen3next, qwen35moe, flash-next, ...); weight types are a runtime property.
struct ggml_cuda_mfd_mat {
    const char * p      = nullptr;  // first row of expert 0
    int          type   = 0;        // ggml_type
    size_t       estride = 0;       // bytes between experts
    size_t       rstride = 0;       // bytes between rows
};

struct ggml_cuda_moe_ffn_decode_args {
    const float * x       = nullptr;  // [n_embd] f32, contiguous
    const float * router  = nullptr;  // [n_expert][n_embd] f32
    float *       dst     = nullptr;  // [n_embd] f32
    int           n_embd  = 0, n_ff = 0, n_expert = 0, n_used = 0;
    bool          sigmoid_gate = false;  // else softmax
    bool          norm_w  = false;       // weights /= max(sum, 6.1035e-5)
    float         w_scale = 1.0f;
    ggml_cuda_mfd_mat gate, up, down;    // routed (gate/up may be the two halves of one merged tensor)
    // shared expert; sh_up.p == nullptr -> none
    int           n_ff_sh = 0;
    ggml_cuda_mfd_mat sh_gate, sh_up, sh_down;
    const float * sh_inp  = nullptr;     // [n_embd] f32 gate vector; nullptr -> shared weight 1
};

bool ggml_cuda_moe_ffn_decode_supported(const ggml_cuda_moe_ffn_decode_args & a, int cc);
void ggml_cuda_moe_ffn_decode(ggml_backend_cuda_context & ctx, const ggml_cuda_moe_ffn_decode_args & a);

int ggml_cuda_try_fuse_moe_ffn_decode(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i);
int ggml_cuda_match_moe_ffn_decode(const ggml_cgraph * cgraph, int i, int cc, ggml_cuda_moe_ffn_decode_args * out);
void ggml_cuda_moe_ffn_decode_init(int device);  // call at backend init, outside any graph capture
