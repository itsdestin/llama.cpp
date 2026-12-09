// review2: GPU-free test of the fused MoE FFN decode matcher (ggml_cuda_match_moe_ffn_decode).
// moe-ffn-decode.cu is compiled host-only (clang --cuda-host-only), all hip* symbols are stubbed here, so no GPU or HIP runtime is touched.
// Builds the node order of llm_graph_context::build_moe_ffn() (views expanded before the adds) and asks where the matcher ends the block.
// Expected "hi" = the LAST node of the block (the join ADD). See investigation/r3-review2.md.
#include "ggml.h"
#include "ggml-cuda/common.cuh"
#include "ggml-cuda/moe-ffn-decode.cuh"
#include <cstdio>
#include <cstdlib>
#include <cstring>

static ggml_cuda_device_info g_info;
const ggml_cuda_device_info & ggml_cuda_info() { return g_info; }
void ggml_cuda_error(const char *, const char *, const char *, int, const char *) { abort(); }
void ggml_cuda_set_device(int) {}
std::unique_ptr<ggml_cuda_pool> ggml_backend_cuda_context::new_pool_for_device(ggml_backend_cuda_context &, int, int) { return nullptr; }

struct opts { int n_used = 8; bool shared = true; bool router_bias = false; bool sel_bias = false; bool sigmoid = false; float sm_scale = 1.0f; float clamp_min = 6.103515625e-5f; };

// returns {index of the matcher's last node, index of the true last node of the block, router mm index}
static int run(const char * name, const opts & o, int expect_hi_is_last /*1: must end at last; 0: must not match*/) {
    ggml_init_params ip = { 256u << 20, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    const int64_t E = 512, FF = 256, NX = 64;
    ggml_tensor * cur = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, 1);
    ggml_tensor * x = ggml_rms_norm(ctx, cur, 1e-6f);
    ggml_tensor * router = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, NX);
    ggml_tensor * logits = ggml_mul_mat(ctx, router, x);
    if (o.router_bias) { logits = ggml_add(ctx, logits, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, NX, 1)); }  // gate_inp_b (gpt-oss style)
    ggml_tensor * probs = o.sigmoid ? ggml_sigmoid(ctx, logits) : (o.sm_scale != 1.0f ? ggml_soft_max_ext(ctx, logits, nullptr, o.sm_scale, 0.0f) : ggml_soft_max(ctx, logits));
    ggml_tensor * sel_in = probs;
    if (o.sel_bias) { sel_in = ggml_add(ctx, probs, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, NX, 1)); }  // exp_probs_b (DeepSeek/MiniMax style)
    ggml_tensor * sel = ggml_argsort_top_k(ctx, sel_in, o.n_used);
    ggml_tensor * weights = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, NX, 1), sel);
    weights = ggml_reshape_2d(ctx, weights, o.n_used, 1);
    weights = ggml_div(ctx, weights, ggml_clamp(ctx, ggml_sum_rows(ctx, weights), o.clamp_min, INFINITY));
    weights = ggml_reshape_3d(ctx, weights, 1, o.n_used, 1);
    weights = ggml_scale(ctx, weights, 2.5f);
    ggml_tensor * x3 = ggml_reshape_3d(ctx, x, E, 1, 1);
    ggml_tensor * gate = ggml_mul_mat_id(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_K, E, FF, NX), x3, sel);
    ggml_tensor * up   = ggml_mul_mat_id(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_K, E, FF, NX), x3, sel);
    ggml_tensor * act  = ggml_swiglu_split(ctx, gate, up);
    ggml_tensor * down = ggml_mul_mat_id(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_Q6_K, FF, E, NX), act, sel);
    ggml_tensor * experts = ggml_mul(ctx, down, weights);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, experts);
    ggml_tensor * views[32];
    for (int i = 0; i < o.n_used; ++i) {   // exactly as build_moe_ffn: views are expanded before the adds
        views[i] = ggml_view_2d(ctx, experts, E, 1, experts->nb[2], i * experts->nb[1]);
        ggml_build_forward_expand(gf, views[i]);
    }
    ggml_tensor * moe_out = views[0];
    for (int i = 1; i < o.n_used; ++i) { moe_out = ggml_add(ctx, moe_out, views[i]); ggml_build_forward_expand(gf, moe_out); }
    ggml_tensor * ffn = moe_out;
    if (o.shared) {
        ggml_tensor * sup   = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, E, FF), x);
        ggml_tensor * sgate = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, E, FF), x);
        ggml_tensor * sdown = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, FF, E), ggml_swiglu_split(ctx, sgate, sup));
        ggml_tensor * g = ggml_sigmoid(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, 1), x));
        ffn = ggml_add(ctx, moe_out, ggml_mul(ctx, sdown, g));
    }
    ggml_tensor * out = ggml_add(ctx, cur, ffn);
    ggml_build_forward_expand(gf, out);
    int lo = -1, last = -1;
    for (int i = 0; i < gf->n_nodes; ++i) { if (gf->nodes[i] == logits->src[0] || gf->nodes[i] == (o.router_bias ? logits->src[0] : logits)) { if (gf->nodes[i]->op == GGML_OP_MUL_MAT && lo < 0) lo = i; } if (gf->nodes[i] == ffn) last = i; }
    // non-null, aligned data for every leaf/node the matcher dereferences
    int hi = ggml_cuda_match_moe_ffn_decode(gf, lo, GGML_CUDA_CC_RDNA3_5, nullptr);
    const bool ok = expect_hi_is_last ? hi == last : hi < 0;
    printf("%-34s lo=%d true_last=%d matcher_hi=%d  %s\n", name, lo, last, hi, ok ? "PASS" : "FAIL");
    ggml_free(ctx);
    return ok ? 0 : 1;
}

int main() {
    g_info.device_count = 1;
    g_info.devices[0].cc = GGML_CUDA_CC_RDNA3_5;
    int fails = 0;
    opts o;
    o = {};                       fails += run("qwen-style shared, n_used=8", o, 1);
    o = {}; o.n_used = 2;         fails += run("shared, n_used=2", o, 1);
    o = {}; o.shared = false;     fails += run("no shared, n_used=8", o, 1);
    o = {}; o.shared = false; o.n_used = 2; fails += run("no shared, n_used=2", o, 1);
    o = {}; o.shared = false; o.sel_bias = true;     fails += run("selection bias (exp_probs_b), no shared", o, 0);
    o = {}; o.shared = false; o.router_bias = true;  fails += run("router logit bias, no shared", o, 0);
    o = {}; o.shared = false; o.sigmoid = true; o.sel_bias = true; fails += run("sigmoid + exp_probs_b (MiniMax/DeepSeek)", o, 0);
    o = {}; o.shared = false; o.sm_scale = 0.5f;   fails += run("softmax scale != 1 (dropped by kernel)", o, 0);
    o = {}; o.shared = false; o.clamp_min = 1e-9f; fails += run("norm floor != 6.1035e-5 (hardcoded)", o, 0);
    printf("%d failure(s)\n", fails);
    return fails != 0;
}
