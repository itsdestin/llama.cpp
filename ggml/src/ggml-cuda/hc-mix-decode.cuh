#pragma once
#include "common.cuh"

// Hyper-connection mixer of one decode token as ONE launch (qwen4exp / deepseek-v4 style, hc == 4):
//   xn = rms_norm(x) * w_norm   (per stream);  [lo | inject] = (W_down_inject . xn) * s1;  gate = W_up . silu(lo);
//   mixed = pre_scale * sum_s xn[s] * sigmoid(gate[s])
// x is the [n_embd, hc] residual. Replaces ~8 launches (rms+mul, quantize, MMVQ, SCALE, SILU, quantize, MMVQ, HC_PRE).
// The kernel also writes the whole [lo | inject] vector to the SCALE node's buffer because the hc_combine reads inject from it.
struct ggml_cuda_hc_mix_decode_args {
    const float * x = nullptr; const float * w_norm = nullptr;
    float * mixed = nullptr; float * lo_inject = nullptr;
    int n_embd = 0, hc = 0, n_lo = 0;
    float eps = 0, s1 = 1, pre_scale = 1;
    const char * w_di = nullptr; int t_di = 0; size_t r_di = 0;   // [hc*n_embd -> n_lo + hc] rows
    const char * w_up = nullptr; int t_up = 0; size_t r_up = 0;   // [n_lo -> hc*n_embd] rows
};

int  ggml_cuda_match_hc_mix_decode(const ggml_cgraph * cgraph, int i, int cc, ggml_cuda_hc_mix_decode_args * out);
int  ggml_cuda_try_fuse_hc_mix_decode(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i);
