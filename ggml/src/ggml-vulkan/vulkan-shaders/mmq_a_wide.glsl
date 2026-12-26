// EXPERIMENT: load a whole K-quant superblock into registers with the widest loads, then decode 32-value blocks from it.
#if defined(DATA_A_Q4_K)
layout (binding = 0) readonly buffer A_W {block_q4_K_packed128 data_a_w[];};
#define A_DW 36
#elif defined(DATA_A_Q5_K)
layout (binding = 0) readonly buffer A_W {block_q5_K_packed128 data_a_w[];};
#define A_DW 44
#elif defined(DATA_A_Q6_K)
// 210-byte blocks are only 2-byte aligned: read dwords and shift
layout (binding = 0) readonly buffer A_W {uint data_a_w[];};
#define A_DW 53
#endif

uint a_dw[A_DW];

void a_wide_load(uint ib) {
#if defined(DATA_A_Q6_K)
    const uint base = ib * 52u + (ib >> 1);
    const bool odd = (ib & 1u) != 0u;
    uint raw[53];
    [[unroll]] for (uint i = 0; i < 53; i++) { raw[i] = data_a_w[base + i]; }
    [[unroll]] for (uint i = 0; i < 52; i++) { a_dw[i] = odd ? ((raw[i] >> 16) | (raw[i + 1] << 16)) : raw[i]; }
    a_dw[52] = odd ? (raw[52] >> 16) : raw[52];
#else
    [[unroll]] for (uint i = 0; i < A_DW / 4; i++) {
#if defined(DATA_A_Q4_K)
        const uvec4 v = data_a_w[ib].q4k[i];
#else
        const uvec4 v = data_a_w[ib].q5k[i];
#endif
        [[unroll]] for (uint j = 0; j < 4; j++) { a_dw[i * 4 + j] = v[j]; }
    }
#endif
}

// dword j (0..7) of 32-value block b (0..7), b must be constant after unrolling
uint a_wide_q(uint b, uint j) {
#if defined(DATA_A_Q6_K)
    const uint ql = (a_dw[(b / 4) * 16 + (b & 1u) * 8 + j] >> (((b & 3u) >> 1) * 4)) & 0x0F0F0F0Fu;
    const uint qh = ((a_dw[32 + (b / 4) * 8 + j] >> ((b & 3u) * 2)) & 0x03030303u) << 4;
    return (((ql | qh) | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
#elif defined(DATA_A_Q5_K)
    return ((a_dw[12 + (b / 2) * 8 + j] >> ((b & 1u) * 4)) & 0x0F0F0F0Fu) | (((a_dw[4 + j] >> b) & 0x01010101u) << 4);
#else
    return (a_dw[4 + (b / 2) * 8 + j] >> ((b & 1u) * 4)) & 0x0F0F0F0Fu;
#endif
}

// q4_K, q5_K: scaled d and min. q6_K: the two scaled d
vec2 a_wide_scale(uint b) {
#if defined(DATA_A_Q6_K)
    const int s = int(a_dw[48 + b / 2] >> ((b & 1u) * 16));
    return unpackHalf2x16(a_dw[52] & 0xFFFFu).x * vec2(bitfieldExtract(s, 0, 8), bitfieldExtract(s, 8, 8));
#else
    const uint sh = 8 * (b & 3u);
    const uint s0 = (a_dw[1] >> sh) & 0xFFu, s4 = (a_dw[2] >> sh) & 0xFFu, s8 = (a_dw[3] >> sh) & 0xFFu;
    const uvec2 sm = b < 4 ? uvec2(s0 & 0x3Fu, s4 & 0x3Fu) : uvec2((s8 & 0xFu) | ((s0 >> 6) << 4), (s8 >> 4) | ((s4 >> 6) << 4));
    return unpackHalf2x16(a_dw[0]) * vec2(sm);
#endif
}
