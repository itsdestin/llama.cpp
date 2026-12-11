#include "gated_delta_net.cuh"
#include "gated-delta-net-mma.cuh"
#include "ggml-cuda/common.cuh"

#include <cstdint>

constexpr int gdn_cols_per_warp = 4;

// replay: pending tokens to run before the new ones (see ggml_gated_delta_net_ext)
struct gdn_replay_args {
    const float *   pk;    // [S_v, H_k, n_pend, n_seqs]
    const float *   pv;    // [S_v, H, n_pend, n_seqs]
    const float *   pgb;   // [g0, H, 2*n_pend, n_seqs], gates then betas
    const int32_t * n_rep; // [n_seqs]
    int64_t         sk1, sk2, sk3; // head, token and seq strides in floats
    int64_t         sv1, sv2, sv3;
    int64_t         sg1, sg2, sg3;
    int             n_pend;
    bool            keep;  // write the state after the replay, not the final one

    // optional: store the k, v, g, beta inputs of the new tokens (fused cpys)
    float *         st[4];
    int64_t         st2[4]; // token stride in floats
    int64_t         st3[4]; // seq stride in floats

    // prologue: see ggml_cuda_gated_delta_net_prologue
    const float4 *  pack; // per (seq, token, head): k scale, q scale, beta, g (see gdn_prologue_pack)
    float           eps;
    float           qk_scale;
    const float *   dt;
    const float *   a;
};

// the scale of rms_norm_f32<float, 32, 1, true> for a row of 128 values, with the same order of the sums
static __device__ __forceinline__ float gdn_rms_norm_scale(const float * row, const int lane, const float eps) {
    const float4 x = ((const float4 *) row)[lane % 32];
    float tmp = 0.0f;
    tmp += x.x*x.x + x.y*x.y + x.z*x.z + x.w*x.w;
    tmp = warp_reduce_sum<32>(tmp);
    return rsqrtf(tmp / 128 + eps);
}

// WHY: the prologue's per-token scalars (the q and k norm scales, the beta sigmoid and the g softplus) depend on the
// token and the head only, but the serial kernel computed them in every one of the 32 warps of a head and in front of
// the state chain (two warp reductions plus a ~100-instruction scalar log1pf/expf chain per token). One pass over the
// tokens computes each of them once; the kernel then reads four floats. Same expressions, so the same rounding.
static __global__ void gdn_prologue_pack(const float * q, const float * k, const float * alpha, const float * beta,
                                         const float * dt, const float * a, float4 * pack,
                                         int64_t H, int64_t n_tokens,
                                         int64_t sq1, int64_t sq2, int64_t sq3,
                                         int64_t sb1, int64_t sb2, int64_t sb3,
                                         const uint3 neqk1_magic, const uint3 rq3_magic, float eps) {
    const int      lane     = threadIdx.x;
    const int64_t  t        = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    const uint32_t iq3      = fastdiv(sequence, rq3_magic);

    for (int h = threadIdx.y; h < H; h += blockDim.y) {
        const uint32_t iq1 = fastmodulo(h, neqk1_magic);
        const float * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;

        const float scale_k = gdn_rms_norm_scale(k_t, lane, eps);
        const float scale_q = gdn_rms_norm_scale(q_t, lane, eps);

        if (lane == 0) {
            const int64_t gb_offset = sequence * sb3 + t * sb2 + h * sb1;
            const float beta_val = 1.0f / (1.0f + expf(-beta[gb_offset]));
            const float alpha_v  = alpha[gb_offset] + dt[h];
            const float g_log    = ((alpha_v > 20.0f) ? alpha_v : log1pf(expf(alpha_v))) * a[h];
            pack[((int64_t) sequence * n_tokens + t) * H + h] = make_float4(scale_k, scale_q, beta_val, g_log);
        }
    }
}

// prologue: q and k are the raw rows, beta the logits and g the alpha of the gate (see ggml_cuda_gated_delta_net_prologue)
template <int S_v, bool KDA, bool keep_rs_t, bool replay = false, int cols_per_warp = gdn_cols_per_warp, bool prologue = false>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, 2)
gated_delta_net_cuda(const float * q,
                                     const float * k,
                                     const float * v,
                                     const float * g,
                                     const float * beta,
                                     const float * curr_state,
                                     float *       dst,
                                     float *       state,
                                     int64_t       H,
                                     int64_t       n_tokens,
                                     int64_t       n_seqs,
                                     int64_t       sq1,
                                     int64_t       sq2,
                                     int64_t       sq3,
                                     int64_t       sv1,
                                     int64_t       sv2,
                                     int64_t       sv3,
                                     int64_t       sb1,
                                     int64_t       sb2,
                                     int64_t       sb3,
                                     const uint3   neqk1_magic,
                                     const uint3   rq3_magic,
                                     float         scale,
                                     int64_t       state_slot_stride,
                                     int           K,
                                     const gdn_replay_args rep) {
    static_assert(!prologue || (!KDA && !keep_rs_t && S_v == 128), "the prologue is for S_v 128 without KDA");
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    // the warp is split into cols_per_warp segments of lanes_per_col lanes; each segment owns
    // one state column and reduces within itself
    constexpr int lanes_per_col = warp_size / cols_per_warp;
    constexpr int rows_per_lane = S_v / lanes_per_col;
    static_assert(S_v % lanes_per_col == 0, "S_v must be a multiple of lanes_per_col");

    const int lane        = threadIdx.x;
    const int col_in_warp = lane / lanes_per_col;              // column slot within the warp
    const int lane_in_col = lane - col_in_warp * lanes_per_col;  // lane within the column's reduction segment
    const int col = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    float *       attn_data        = dst;

    // input state holds s0 only: [S_v, S_v, H, n_seqs] — seq stride is D = H * S_v * S_v.
    // output state layout (per-slot D * n_seqs) — same per-(seq,head) offset as before.
    const int64_t state_in_offset      = sequence * H * S_v * S_v + h_idx * S_v * S_v;
    const int64_t state_out_offset     = (sequence * H + h_idx) * S_v * S_v;
    state += state_out_offset;
    curr_state += state_in_offset + col * S_v;
    attn_data += (sequence * n_tokens * H + h_idx) * S_v;

    float         s_shard[rows_per_lane];
    // state is stored transposed: M[col][i] = S[i][col], row col is contiguous

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * lanes_per_col + lane_in_col;
        s_shard[r]  = curr_state[i];
    }

    if constexpr (replay) {
        const int     n_r = rep.n_rep[sequence];
        const float * pk  = rep.pk  + sequence * rep.sk3 + iq1   * rep.sk1;
        const float * pv  = rep.pv  + sequence * rep.sv3 + h_idx * rep.sv1;
        const float * pgb = rep.pgb + sequence * rep.sg3 + h_idx * rep.sg1;

        for (int t = 0; t < n_r; t++) {
            const float * k_t      = pk + t * rep.sk2;
            const float   v_col    = pv[t * rep.sv2 + col];
            const float * g_t      = pgb + t * rep.sg2;
            const float   beta_val = pgb[(rep.n_pend + t) * rep.sg2];

            float k_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                k_reg[r] = k_t[r * lanes_per_col + lane_in_col];
            }

            float g_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                g_reg[r] = expf(KDA ? g_t[r * lanes_per_col + lane_in_col] : g_t[0]);
            }

            // same update as below, without the attention output
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += (KDA ? g_reg[r] : 1.0f) * s_shard[r] * k_reg[r];
            }
            const float kv_col    = warp_reduce_sum<lanes_per_col>(kv_shard);
            const float delta_col = (v_col - (KDA ? 1.0f : g_reg[0]) * kv_col) * beta_val;

#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r] = g_reg[r] * s_shard[r] + k_reg[r] * delta_col;
            }
        }

        if (rep.keep) {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                state[col * S_v + r * lanes_per_col + lane_in_col] = s_shard[r];
            }
        }
    }

    for (int t = 0; t < n_tokens; t++) {
        const float * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;

        const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
        const float * beta_t = beta + gb_offset;
        const float * g_t    = g    + gb_offset * (KDA ? S_v : 1);

        float beta_val = *beta_t;

        // Cache k and q in registers
        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lanes_per_col + lane_in_col;
            k_reg[r] = k_t[i];
            q_reg[r] = q_t[i];
        }

        [[maybe_unused]] float g_log = 0.0f;
        if constexpr (!KDA) {
            g_log = *g_t;
        }

        if constexpr (prologue) {
            // each step rounds as the op it stands for
            float scale_k;
            float scale_q;
            if (rep.pack != nullptr) {
                const float4 p = rep.pack[((int64_t) sequence * n_tokens + t) * H + h_idx];
                scale_k = p.x;
                scale_q = p.y;
                beta_val = p.z;
                g_log    = p.w;
            } else {
                // few tokens (decode, MTP verify): a separate pass would cost more than it saves
                scale_k = gdn_rms_norm_scale(k_t, lane, rep.eps);
                scale_q = gdn_rms_norm_scale(q_t, lane, rep.eps);
                beta_val = 1.0f / (1.0f + expf(-beta_val));
                const float alpha = g_log + rep.dt[h_idx];
                g_log = ((alpha > 20.0f) ? alpha : log1pf(expf(alpha))) * rep.a[h_idx];
            }
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                k_reg[r]  = scale_k * k_reg[r];
                k_reg[r] *= rep.qk_scale;
                q_reg[r]  = scale_q * q_reg[r];
                q_reg[r] *= rep.qk_scale;
            }
        }

        if constexpr (replay && !KDA) {
            if (rep.st[0] != nullptr) {
                // keep the inputs of this token pending: one CTA per k head writes k, each column its v
                const bool first = blockIdx.z == 0 && threadIdx.y == 0 && col_in_warp == 0;
                if (first && h_idx < neqk1_magic.z) {
                    float * dk = rep.st[0] + sequence * rep.st3[0] + t * rep.st2[0] + h_idx * S_v;
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        dk[r * lanes_per_col + lane_in_col] = k_reg[r];
                    }
                }
                if (lane_in_col == 0) {
                    rep.st[1][sequence * rep.st3[1] + t * rep.st2[1] + h_idx * S_v + col] = v_t[col];
                }
                if (first && lane_in_col == 0) {
                    rep.st[2][sequence * rep.st3[2] + t * rep.st2[2] + h_idx] = g_log;
                    rep.st[3][sequence * rep.st3[3] + t * rep.st2[3] + h_idx] = beta_val;
                }
            }
        }

        if constexpr (!KDA) {
            const float g_val = expf(g_log);

            // kv[col] = (S^T @ k)[col] = sum_i S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += s_shard[r] * k_reg[r];
            }
            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - g * kv[col]) * beta
            float delta_col = (v_t[col] - g_val * kv_col) * beta_val;

            // fused: S[i][col] = g * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_val * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col, true>(attn_partial);

            if (lane_in_col == 0) {
                attn_data[col] = attn_col * scale;
            }
        } else {
            // same arithmetic as the replay loop, so that a replayed state matches bit for bit
            float g_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                g_reg[r] = expf(g_t[r * lanes_per_col + lane_in_col]);
            }

            // kv[col] = sum_i g[i] * S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += g_reg[r] * s_shard[r] * k_reg[r];
            }

            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - kv[col]) * beta
            float delta_col = (v_t[col] - kv_col) * beta_val;

            // fused: S[i][col] = g[i] * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_reg[r] * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col, true>(attn_partial);

            if (lane_in_col == 0) {
                attn_data[col] = attn_col * scale;
            }
        }

        attn_data += S_v * H;

        if constexpr (keep_rs_t) {
            // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
            // When n_tokens < K only slots 0..n_tokens-1 are written; older slots are caller-owned.
            const int target_slot = (int) n_tokens - 1 - t;
            if (target_slot >= 0 && target_slot < K) {
                float * curr_state = state + target_slot * state_slot_stride;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    const int i = r * lanes_per_col + lane_in_col;
                    curr_state[col * S_v + i] = s_shard[r];
                }
            }
        }
    }

    if constexpr (!keep_rs_t) {
        if (replay && rep.keep) {
            return;
        }
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i          = r * lanes_per_col + lane_in_col;
            state[col * S_v + i] = s_shard[r];
        }
    }
}

// Prompt-batch kernel for S_v 128 without KDA and without replay, fed by gdn_prologue_pack.
// Approach of GdnPrefillKernel in Gufo (Copyright (c) 2026 gufo contributors, MIT): the token loop is serial and barrier-free
// inside a lane group, a state row lives in 4 lanes x 32 keys (so a reduction is two shuffles), the q/k/v rows of a window of tokens
// are staged once per block through LDS (not re-read by every column), and the output row comes from the decayed state:
//   u = (g S) k, p = (g S) q, delta = (v - u) beta, S' = g S + k delta, out = (p + delta (k . q)) scale   (no second pass over S).
// WHY a block owns WAVES*16 rows of one head: rows of the delta rule are independent, so a head can be split over blocks at the price
// of staging its q/k twice; WAVES also is the number of tokens staged per window (one wave per token).
template <int WAVES, int R>
static __global__ void __launch_bounds__(WAVES * 32) gdn_prefill_serial(
        const float * q, const float * k, const float * v, const float4 * pack, const float * curr_state, float * dst, float * state,
        int64_t H, int64_t n_tokens, int64_t sq1, int64_t sq2, int64_t sq3, int64_t sv1, int64_t sv2, int64_t sv3,
        const uint3 neqk1_magic, const uint3 rq3_magic, float scale, float qk_scale) {
    constexpr int D  = 128;
    constexpr int W  = WAVES;
    const int h    = blockIdx.x;
    const int seq  = blockIdx.y;
    const int lane = threadIdx.x;
    const int wave = threadIdx.y;
    const int seg  = lane & 3;  // the 32 keys of this lane: float4 chunks seg, seg + 4, ... of the row
    const int grp  = lane >> 2; // row within a group of 8

    const uint32_t iq1 = fastmodulo(h, neqk1_magic);
    const uint32_t iq3 = fastdiv(seq, rq3_magic);
    const float * qb = q + iq3 * sq3 + iq1 * sq1;
    const float * kb = k + iq3 * sq3 + iq1 * sq1;
    const float * vb = v + seq * sv3 + h * sv1;

    // per window: scaled k and q, v, and (beta, decay, k.q)
    __shared__ float4 s_q[2][W][32];
    __shared__ float4 s_k[2][W][32];
    __shared__ float4 s_v[2][W][32];
    __shared__ float4 s_sc[2][W];

    int row[R];
    float4 st[R][8];
    const float * s_in = curr_state + ((int64_t) seq * H + h) * D * D;
#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
        row[rr] = (blockIdx.z * W + wave) * (8 * R) + rr * 8 + grp;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            st[rr][i] = *(const float4 *) (s_in + (int64_t) row[rr] * D + (i * 4 + seg) * 4);
        }
    }

    const int n_windows = (int) ((n_tokens + W - 1) / W);
    float4 rq, rk, rv, rp;

    // wave `wave` stages token `wave` of a window: lane = float4 of the row
    const auto load = [&](int w) {
        const int64_t t = (int64_t) w * W + wave;
        rq = rk = rv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        rp = make_float4(0.0f, 0.0f, 1.0f, 0.0f);
        if (t < n_tokens) {
            rq = *(const float4 *) (qb + t * sq2 + lane * 4);
            rk = *(const float4 *) (kb + t * sq2 + lane * 4);
            rv = *(const float4 *) (vb + t * sv2 + lane * 4);
            rp = pack[((int64_t) seq * n_tokens + t) * H + h];
        }
    };
    const auto commit = [&](int b) {
        // as the unfused ops round: (scale * x) * qk_scale
        float4 kk, qq;
        kk.x = (rp.x * rk.x) * qk_scale; kk.y = (rp.x * rk.y) * qk_scale; kk.z = (rp.x * rk.z) * qk_scale; kk.w = (rp.x * rk.w) * qk_scale;
        qq.x = (rp.y * rq.x) * qk_scale; qq.y = (rp.y * rq.y) * qk_scale; qq.z = (rp.y * rq.z) * qk_scale; qq.w = (rp.y * rq.w) * qk_scale;
        s_k[b][wave][lane] = kk;
        s_q[b][wave][lane] = qq;
        s_v[b][wave][lane] = rv;
        float kq = kk.x * qq.x + kk.y * qq.y + kk.z * qq.z + kk.w * qq.w;
        kq = warp_reduce_sum<32>(kq);
        if (lane == 0) {
            s_sc[b][wave] = make_float4(rp.z, expf(rp.w), kq, 0.0f);
        }
    };

    load(0);
    commit(0);
    __syncthreads();

    for (int w = 0; w < n_windows; ++w) {
        const int b = w & 1;
        if (w + 1 < n_windows) {
            load(w + 1);
        }
        const int n_in = (int) min((int64_t) W, n_tokens - (int64_t) w * W);
        for (int tl = 0; tl < n_in; ++tl) {
            const float4 sc = s_sc[b][tl];
            const float decay = sc.y;
            float u[R], p[R];
            float4 kc[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float4 qv = s_q[b][tl][i * 4 + seg];
                kc[i] = s_k[b][tl][i * 4 + seg];
#pragma unroll
                for (int rr = 0; rr < R; ++rr) {
                    float4 & x = st[rr][i];
                    x.x *= decay; x.y *= decay; x.z *= decay; x.w *= decay;
                    if (i == 0) {
                        u[rr] = x.x * kc[i].x;
                        p[rr] = x.x * qv.x;
                    } else {
                        u[rr] = fmaf(x.x, kc[i].x, u[rr]);
                        p[rr] = fmaf(x.x, qv.x, p[rr]);
                    }
                    u[rr] = fmaf(x.y, kc[i].y, u[rr]); p[rr] = fmaf(x.y, qv.y, p[rr]);
                    u[rr] = fmaf(x.z, kc[i].z, u[rr]); p[rr] = fmaf(x.z, qv.z, p[rr]);
                    u[rr] = fmaf(x.w, kc[i].w, u[rr]); p[rr] = fmaf(x.w, qv.w, p[rr]);
                }
            }
            const float * vrow = (const float *) s_v[b][tl];
            const int64_t t = (int64_t) w * W + tl;
#pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                u[rr] += ggml_cuda_shfl_xor(u[rr], 1, 32);
                p[rr] += ggml_cuda_shfl_xor(p[rr], 1, 32);
                u[rr] += ggml_cuda_shfl_xor(u[rr], 2, 32);
                p[rr] += ggml_cuda_shfl_xor(p[rr], 2, 32);
                const float delta = (vrow[row[rr]] - u[rr]) * sc.x;
                if (seg == 0) {
                    dst[((seq * n_tokens + t) * H + h) * D + row[rr]] = fmaf(delta, sc.z, p[rr]) * scale;
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    st[rr][i].x = fmaf(delta, kc[i].x, st[rr][i].x);
                    st[rr][i].y = fmaf(delta, kc[i].y, st[rr][i].y);
                    st[rr][i].z = fmaf(delta, kc[i].z, st[rr][i].z);
                    st[rr][i].w = fmaf(delta, kc[i].w, st[rr][i].w);
                }
            }
        }
        if (w + 1 < n_windows) {
            commit(b ^ 1);
        }
        __syncthreads();
    }

    float * s_out = state + ((int64_t) seq * H + h) * D * D;
#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            *(float4 *) (s_out + (int64_t) row[rr] * D + (i * 4 + seg) * 4) = st[rr][i];
        }
    }
}

template <bool KDA, bool keep_rs_t, bool replay = false>
static void launch_gated_delta_net(
        const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, float * state_d,
        int64_t S_v,   int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1,   int64_t sq2, int64_t sq3,
        int64_t sv1,   int64_t sv2, int64_t sv3,
        int64_t sb1,   int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int64_t state_slot_stride, int K, const gdn_replay_args & rep, cudaStream_t stream, bool prologue = false) {
    //TODO: Add chunked kernel for even faster pre-fill
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    // four columns per warp (see the kernel); shrink the CTA when the wider CTA would leave
    // SMs without a CTA, so small head counts keep the device filled
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const int cols_per_warp = gdn_cols_per_warp;
    int num_warps = 4;
    while (num_warps > 1 && H*n_seqs*(S_v / (cols_per_warp * num_warps)) < nsm) {
        num_warps /= 2;
    }
    // one CTA covers cols_per_warp*num_warps columns (see the kernel)
    dim3      grid_dims(H, n_seqs, (S_v + cols_per_warp * num_warps - 1) / (cols_per_warp * num_warps));
    dim3      block_dims(warp_size <= S_v ? warp_size : S_v, num_warps, 1);

    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(rq3);

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);
    if constexpr (!KDA && !keep_rs_t) {
        if (prologue) {
            GGML_ASSERT(S_v == 128);
            ggml_cuda_kernel_launch(gated_delta_net_cuda<128, false, false, replay, gdn_cols_per_warp, true>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            return;
        }
    }
    GGML_ASSERT(!prologue);
    switch (S_v) {
        case 16:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<16, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        case 32:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<32, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        case 64: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<64, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        }
        case 128: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<128, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        }
        default:
            GGML_ABORT("fatal error");
    }
}

static ggml_cuda_gdn_mma_args ggml_cuda_gdn_mma_args_from_tensor(const ggml_tensor * dst) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * g     = dst->src[3];
    const ggml_tensor * beta  = dst->src[4];
    const ggml_tensor * state = dst->src[5];

    const int64_t S_v = v->ne[0];
    const int64_t H   = v->ne[1];
    return {
        (const float *) q->data,
        (const float *) k->data,
        (const float *) v->data,
        (const float *) g->data,
        (const float *) beta->data,
        (const float *) state->data,
        (float *) dst->data,
        nullptr,
        H,
        q->ne[1],
        v->ne[2],
        v->ne[3],
        v->ne[3] / q->ne[3],
        (int64_t) (q->nb[1] / sizeof(float)),
        (int64_t) (q->nb[2] / sizeof(float)),
        (int64_t) (q->nb[3] / sizeof(float)),
        (int64_t) (v->nb[1] / sizeof(float)),
        (int64_t) (v->nb[2] / sizeof(float)),
        (int64_t) (v->nb[3] / sizeof(float)),
        (int64_t) (beta->nb[1] / sizeof(float)),
        (int64_t) (beta->nb[2] / sizeof(float)),
        (int64_t) (beta->nb[3] / sizeof(float)),
        1.0f / sqrtf((float) S_v),
        g->ne[0] == 1 && ggml_get_op_params_i32(dst, 0) < v->ne[2] && S_v == 128 && q->ne[0] == 128,
    };
}

bool ggml_cuda_gated_delta_net_prologue_supported(int device, const ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache & cache) {
    const ggml_tensor * v = dst->src[2];
    if (v->ne[0] != 128 || dst->src[3]->ne[0] != 1 || ggml_get_op_params_i32(dst, 0) > 1) {
        return false;
    }
    if (dst->src[6] != nullptr) {
        // replay: with the stores the kernel runs all the tokens of the ubatch
        return cache.in_dst[0] != nullptr;
    }
    ggml_cuda_gdn_mma_args args = ggml_cuda_gdn_mma_args_from_tensor(dst);
    args.state_out = cache.data;
    return !ggml_cuda_gdn_mma_supported(device, args);
}

static void ggml_cuda_op_gated_delta_net_impl(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache * cache,
        const ggml_cuda_gated_delta_net_prologue * pro = nullptr) {
    ggml_tensor * src_q     = dst->src[0];
    ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t , nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(size_t , nbk, src_k, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const int64_t S_v      = nev0;
    const int64_t H        = nev1;
    const int64_t n_tokens = nev2;
    const int64_t n_seqs   = nev3;

    const bool kda = (src_g->ne[0] == S_v);

    GGML_ASSERT(neq1 == nek1);
    const int64_t neqk1 = neq1;

    GGML_ASSERT(neq3 > 0 && nev3 >= neq3 && nev3 % neq3 == 0);
    GGML_ASSERT(nek3 == neq3);
    const int64_t rq3 = nev3 / neq3;

    // with a prologue the kernel reads what the q, k, g and beta nodes read
    const float * q_d = pro ? pro->q     : (const float *) src_q->data;
    const float * k_d = pro ? pro->k     : (const float *) src_k->data;
    const float * v_d = (const float *) src_v->data;
    const float * g_d = pro ? pro->alpha : (const float *) src_g->data;
    const float * b_d = pro ? pro->beta  : (const float *) src_beta->data;

    const float * s_d   = (const float *) src_state->data;
    float *       dst_d = (float *) dst->data;

    GGML_ASSERT(ggml_is_contiguous_rows(src_q));
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_are_same_stride(src_q, src_k));
    GGML_ASSERT(src_g->ne[0] == 1 || kda);
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(ggml_is_contiguous(src_state));

    // strides in floats (beta strides used for both g and beta offset computation)
    const int64_t sq1 = pro ? pro->sq1 : nbq1 / sizeof(float);
    const int64_t sq2 = pro ? pro->sq2 : nbq2 / sizeof(float);
    const int64_t sq3 = pro ? pro->sq3 : nbq3 / sizeof(float);
    const int64_t sv1 = nbv1 / sizeof(float);
    const int64_t sv2 = nbv2 / sizeof(float);
    const int64_t sv3 = nbv3 / sizeof(float);
    const int64_t sb1 = pro ? pro->sb1 : nbb1 / sizeof(float);
    const int64_t sb2 = pro ? pro->sb2 : nbb2 / sizeof(float);
    const int64_t sb3 = pro ? pro->sb3 : nbb3 / sizeof(float);

    const float scale = 1.0f / sqrtf((float) S_v);

    cudaStream_t stream = ctx.stream();

    // K (snapshot slot count) is an op param; state holds s0 only [S_v, S_v, H, n_seqs].
    const int K = ggml_get_op_params_i32(dst, 0);
    const bool keep_rs = K > 1;

    // recurrent state -> gdn_out tail (after attention scores), or the cache when fusing
    float * state_d           = dst_d + S_v * H * n_tokens * n_seqs;
    int64_t state_slot_stride = S_v * S_v * H * n_seqs;
    if (cache != nullptr) {
        state_d           = cache->data;
        state_slot_stride = cache->slot_stride;
    }

    const ggml_tensor * src_pend  = dst->src[6];

    gdn_replay_args rep = {};
    if (src_pend) {
        const ggml_tensor * src_pv  = dst->src[7];
        const ggml_tensor * src_pgb = dst->src[8];

        GGML_ASSERT(K == 1);
        rep.pk     = (const float *) src_pend->data;
        rep.pv     = (const float *) src_pv->data;
        rep.pgb    = (const float *) src_pgb->data;
        rep.n_rep  = (const int32_t *) dst->src[9]->data;
        rep.sk1    = src_pend->nb[1] / sizeof(float);
        rep.sk2    = src_pend->nb[2] / sizeof(float);
        rep.sk3    = src_pend->nb[3] / sizeof(float);
        rep.sv1    = src_pv->nb[1] / sizeof(float);
        rep.sv2    = src_pv->nb[2] / sizeof(float);
        rep.sv3    = src_pv->nb[3] / sizeof(float);
        rep.sg1    = src_pgb->nb[1] / sizeof(float);
        rep.sg2    = src_pgb->nb[2] / sizeof(float);
        rep.sg3    = src_pgb->nb[3] / sizeof(float);
        rep.n_pend = ggml_get_op_params_i32(dst, 1);
        rep.keep   = ggml_get_op_params_i32(dst, 2) != 0;
        if (cache != nullptr) {
            for (int i = 0; i < 4; ++i) {
                rep.st[i]  = cache->in_dst[i];
                rep.st2[i] = cache->in_nb2[i];
                rep.st3[i] = cache->in_nb3[i];
            }
        }
    }

#define GDN_LAUNCH_N(KDA, KEEP, REPLAY, N_TOKENS, REP) \
    launch_gated_delta_net<KDA, KEEP, REPLAY>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, \
        S_v, H, N_TOKENS, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, \
        sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, REP, stream)
#define GDN_LAUNCH(KDA, KEEP, REPLAY) GDN_LAUNCH_N(KDA, KEEP, REPLAY, n_tokens, rep)

    if (pro) {
        GGML_ASSERT(cache && ggml_cuda_gated_delta_net_prologue_supported(ctx.device, dst, *cache));
        rep.eps      = pro->eps;
        rep.qk_scale = pro->qk_scale;
        rep.dt       = pro->dt;
        rep.a        = pro->a;
        // the separate pass pays off from a few dozen tokens on
        // WHY allocate only inside the branch: a 0-byte request returns a null address, and the CUDA VMM pool (the default on
        // NVIDIA) asserts on that, so every batch under 32 tokens crashed there. HIP builds use the legacy pool and never saw it.
        ggml_cuda_pool_alloc<float4> pack(ctx.pool());
        if (n_tokens >= 32) {
            pack.alloc(n_tokens * n_seqs * H);
            gdn_prologue_pack<<<dim3(n_tokens, n_seqs), dim3(32, 4), 0, stream>>>(
                q_d, k_d, g_d, b_d, pro->dt, pro->a, pack.get(), H, n_tokens, sq1, sq2, sq3, sb1, sb2, sb3,
                init_fastdiv_values(neqk1), init_fastdiv_values(rq3), pro->eps);
            rep.pack = pack.get();
        }
        // WHY RDNA3.5 only: the token-serial prefill kernel was written and validated on gfx1151 alone. Every other GPU keeps the
        // generic kernel below (same maths), so NVIDIA, RDNA2/3/4 and the rest are not exposed to a path nobody measured there.
        if (GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[ctx.device].cc) && !src_pend && rep.pack != nullptr && sq1 % 4 == 0 && sq2 % 4 == 0 && sq3 % 4 == 0 && sv1 % 4 == 0 && sv2 % 4 == 0 &&
                sv3 % 4 == 0 && (uintptr_t) q_d % 16 == 0 && (uintptr_t) k_d % 16 == 0 && (uintptr_t) v_d % 16 == 0 &&
                (uintptr_t) s_d % 16 == 0 && (uintptr_t) state_d % 16 == 0) {
            // WHY 4 waves x 2 rows per lane: measured (quiet machine, 3 passes pp2048 ub512) 186 ms, vs 222 ms for 1 row per lane
            // (more waves, more LDS reads per FMA) and 250 ms for 2 waves x 1 row.
            gdn_prefill_serial<4, 2><<<dim3(H, n_seqs, S_v / (8 * 2 * 4)), dim3(32, 4), 0, stream>>>(
                q_d, k_d, v_d, rep.pack, s_d, dst_d, state_d, H, n_tokens, sq1, sq2, sq3, sv1, sv2, sv3,
                init_fastdiv_values(neqk1), init_fastdiv_values(rq3), scale, rep.qk_scale);
            return;
        }
        if (src_pend) {
            launch_gated_delta_net<false, false, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, rep, stream, /*prologue =*/ true);
        } else {
            launch_gated_delta_net<false, false, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, rep, stream, /*prologue =*/ true);
        }
        return;
    }

    if (!src_pend) {
        ggml_cuda_gdn_mma_args args = ggml_cuda_gdn_mma_args_from_tensor(dst);
        args.state_out = state_d;
        if (ggml_cuda_gdn_mma_launch(ctx.device, args, stream)) {
            return;
        }
    } else if (!rep.keep && rep.st[0] == nullptr) {
        // the chunked kernels (not KDA) do not replay: replay the pending tokens into the state output, then
        // run the new tokens from there in place (each thread reads and writes the same state elements)
        ggml_cuda_gdn_mma_args args = ggml_cuda_gdn_mma_args_from_tensor(dst);
        args.state     = state_d;
        args.state_out = state_d;
        if (ggml_cuda_gdn_mma_supported(ctx.device, args)) {
            gdn_replay_args rep_only = rep;
            rep_only.keep = true;
            GDN_LAUNCH_N(false, false, true, 0, rep_only);
            ggml_cuda_gdn_mma_launch(ctx.device, args, stream);
            return;
        }
    }

    if (kda) {
        if (keep_rs) {
            GDN_LAUNCH(true, true, false);
        } else if (src_pend) {
            GDN_LAUNCH(true, false, true);
        } else {
            GDN_LAUNCH(true, false, false);
        }
    } else {
        if (keep_rs) {
            GDN_LAUNCH(false, true, false);
        } else if (src_pend) {
            GDN_LAUNCH(false, false, true);
        } else {
            GDN_LAUNCH(false, false, false);
        }
    }

#undef GDN_LAUNCH
#undef GDN_LAUNCH_N
}

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, nullptr);
}

void ggml_cuda_op_gated_delta_net_fused_cache(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache);
}

void ggml_cuda_op_gated_delta_net_prologue(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache,
        ggml_cuda_gated_delta_net_prologue pro) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache, &pro);
}
