#pragma once
// Weight decoders for the RDNA3 WMMA MUL_MAT_ID kernel (mmid-wmma.cu): each lane of a wave turns one row's K32 block of a quantized
// weight into two WMMA A fragments (K 0..15 and K 16..31) of F16 values, (code - offset) * scale + bias, with the scale and bias already
// folded in, so the matrix unit accumulates plain F32 sums and no per-block epilogue is needed.
//
// The structure (F16 WMMA with the weights dequantized in registers, 16-row A fragments, 128-token tiles) follows Gufo's routed GEMM
// (src/models/qwen4_35b_a3b/kernels/rocm/kernels.hip.cpp), MIT License, Copyright (c) 2026 gufo contributors.
// The per-format decoders are written against ggml's dequantize_row_* and checked by tests/mmid-wmma-decode-test.cpp (host build).
//
// WHY a separate header: the decode maths is pure integer/F16 code, so the host test compiles the very same text and compares it
// with ggml's reference dequantizers without a GPU.

#ifdef MMID_WMMA_HOST_TEST
#  include <cstdint>
#  include <cstring>
#  define MMID_DEV
typedef _Float16 mmid_v2h __attribute__((ext_vector_type(2)));
typedef _Float16 mmid_v8h __attribute__((ext_vector_type(8)));
typedef _Float16 mmid_v16h __attribute__((ext_vector_type(16)));
struct mmid_uint4 { uint32_t x, y, z, w; };
static inline uint32_t mmid_perm(uint32_t s0, uint32_t s1, uint32_t sel) { // v_perm_b32: selector bytes 0-3 pick s1 bytes, 4-7 pick s0 bytes
    uint8_t b[8]; memcpy(b, &s1, 4); memcpy(b + 4, &s0, 4); uint8_t o[4];
    for (int i = 0; i < 4; ++i) { o[i] = b[(sel >> (8*i)) & 7]; }
    uint32_t r; memcpy(&r, o, 4); return r;
}
static inline uint32_t mmid_alignbit(uint32_t hi, uint32_t lo, uint32_t sh) { return (uint32_t) ((((uint64_t) hi << 32) | lo) >> (sh & 31)); }
#else
#  define MMID_DEV static __device__ __forceinline__
typedef _Float16 mmid_v2h __attribute__((ext_vector_type(2)));
typedef _Float16 mmid_v8h __attribute__((ext_vector_type(8)));
typedef _Float16 mmid_v16h __attribute__((ext_vector_type(16)));
typedef uint4 mmid_uint4;
#  define mmid_perm      __builtin_amdgcn_perm
#  define mmid_alignbit  __builtin_amdgcn_alignbit
#endif

#ifdef MMID_WMMA_HOST_TEST
#  define MMID_DEV_FN static inline
#else
#  define MMID_DEV_FN MMID_DEV
#endif

MMID_DEV_FN mmid_v2h mmid_u2h(uint32_t x) { return __builtin_bit_cast(mmid_v2h, x); }
MMID_DEV_FN uint32_t mmid_h2u(mmid_v2h x) { return __builtin_bit_cast(uint32_t, x); }

// Four code bytes (each 0..255) -> two half2 of (code - off) * scale + bias. 0x6400 | b is the half 1024 + b exactly, `magic` = -(1024 + off).
MMID_DEV_FN void mmid_codes4(uint32_t codes, mmid_v2h magic, mmid_v2h scale, mmid_v2h bias, uint32_t & o0, uint32_t & o1) {
    const mmid_v2h h0 = mmid_u2h(mmid_perm(0x64646464u, codes, 0x04010400u)) + magic;
    const mmid_v2h h1 = mmid_u2h(mmid_perm(0x64646464u, codes, 0x04030402u)) + magic;
    o0 = mmid_h2u(h0 * scale + bias);
    o1 = mmid_h2u(h1 * scale + bias);
}

// A decoded fragment of 16 consecutive K elements, or one 8-element part of it.
// WHY the NW (code words per lane) parameter: RDNA3/3.5 WMMA wants all 16 K values of a row in every lane (both half-waves hold the same
// data), RDNA4 WMMA wants only K 8*part .. 8*part+7 (part = lane / 16). Decoding only the half a lane needs halves the RDNA4 decode work
// instead of decoding 16 values and throwing 8 away. NW = 4 (full) is also what the LDS-staged dense kernels and the host test use.
template <int NW> struct mmid_frag_type;
template <> struct mmid_frag_type<4> { typedef mmid_v16h type; };
template <> struct mmid_frag_type<2> { typedef mmid_v8h  type; };
template <int NW> using mmid_frag = typename mmid_frag_type<NW>::type;

// Of the four code words of a 16-element fragment, the NW that make up part `part`.
template <int NW>
MMID_DEV_FN uint32_t mmid_pick(const uint32_t (&c)[4], int part, int i) { return NW == 4 ? c[i] : (part ? c[2 + i] : c[i]); }

// 16 consecutive K elements (NW = 4) or elements 8*part .. 8*part+7 (NW = 2) from four code words (4 bytes each).
template <int NW = 4>
MMID_DEV_FN mmid_frag<NW> mmid_frag16(const uint32_t (&c)[4], mmid_v2h magic, mmid_v2h scale, mmid_v2h bias, int part = 0) {
    uint32_t o[2*NW];
#pragma unroll
    for (int i = 0; i < NW; ++i) {
        mmid_codes4(mmid_pick<NW>(c, part, i), magic, scale, bias, o[2*i], o[2*i + 1]);
    }
    return __builtin_bit_cast(mmid_frag<NW>, o);
}

// n 32-bit words from a pointer that is only 2-byte aligned (Q4_0/Q8_0/Q6_K blocks are 18/34/210 bytes): aligned loads + funnel shift,
// never reading past the last word that holds data.
template <int N>
MMID_DEV_FN void mmid_ldw(const void * p, uint32_t (&o)[N]) {
    const uintptr_t a  = (uintptr_t) p;
    const uint32_t * b = (const uint32_t *) (a & ~(uintptr_t) 3);
    const uint32_t sh  = (uint32_t) (a & 3) * 8;
    uint32_t w[N + 1];
#pragma unroll
    for (int i = 0; i < N; ++i) { w[i] = b[i]; }
    w[N] = sh ? b[N] : 0u;
#pragma unroll
    for (int i = 0; i < N; ++i) { o[i] = mmid_alignbit(w[i + 1], w[i], sh); }
}

struct mmid_scales { mmid_v2h magic; mmid_v2h lo_scale, lo_bias, hi_scale, hi_bias; };

MMID_DEV_FN mmid_v2h mmid_splat(float x) { const _Float16 h = (_Float16) x; return mmid_v2h{h, h}; }

// Per-format decoder: a "stage" is 64 K elements (two K32 blocks, kb = 0/1). load() fetches a stage's raw bytes for one row into
// registers (K-quants keep their superblock header across the four stages of a superblock), decode() turns block kb into A fragments
// (decode<2>(..., part) gives only the 8-element part `part` of each fragment, see mmid_frag).
template <int TYPE> struct mmid_wq;
// F32 factor the kernel applies to the accumulated sum (1 except for decoders that keep a power of two out of the F16 weights)
template <typename W, typename = void> struct mmid_out_scale { static constexpr float v = 1.0f; };
template <typename W> struct mmid_out_scale<W, decltype((void) W::out_scale)> { static constexpr float v = W::out_scale; };

#define MMID_Q4_K 12
#define MMID_Q5_K 13
#define MMID_Q6_K 14
#define MMID_Q8_0 8
#define MMID_Q4_0 2
#define MMID_Q5_1 7
#define MMID_NVFP4 40

// ---- Q4_K / Q5_K: block = d, dmin (2 halves), scales[12], [qh[32] for Q5_K], qs[128]; K32 block j of the superblock uses scale/min j
//      and nibble (j & 1) of qs[32 * (j / 2) + l]; value = d * sc * q - dmin * m (+ 16 * high bit for Q5_K).
template <bool Q5> struct mmid_wq_k45 {
    static constexpr int block_bytes = Q5 ? 176 : 144;
    struct raw { mmid_uint4 hdr; mmid_uint4 qh[2]; mmid_uint4 qs[2]; };
    MMID_DEV_FN void load(const char * row, int s, const raw & prev, raw & r) {
        const char * sb = row + (size_t) (s >> 2) * block_bytes;
        // WHY a branch, not `cond ? *global : prev.hdr`: the compiler folds that select of two loads into one load from a selected address,
        // which forces `raw` into scratch memory whenever prev and r are the same object (the dense kernel), costing scratch traffic per stage.
        r.hdr = prev.hdr;
        if (Q5) { r.qh[0] = prev.qh[0]; r.qh[1] = prev.qh[1]; }
        if ((s & 3) == 0) {
            r.hdr = *(const mmid_uint4 *) sb;
            if (Q5) { r.qh[0] = ((const mmid_uint4 *) (sb + 16))[0]; r.qh[1] = ((const mmid_uint4 *) (sb + 16))[1]; }
        }
        const mmid_uint4 * qs = (const mmid_uint4 *) (sb + (Q5 ? 48 : 16) + 32 * (s & 3));
        r.qs[0] = qs[0]; r.qs[1] = qs[1];
    }
    template <int NW = 4>
    MMID_DEV_FN void decode(const raw & r, int s, int kb, mmid_frag<NW> & lo, mmid_frag<NW> & hi, int part = 0) {
        const int j = 2 * (s & 3) + kb;
        const unsigned shift = 8u * ((unsigned) j & 3u);
        const uint32_t scale_byte = r.hdr.y >> shift, min_byte = r.hdr.z >> shift;
        uint32_t sc, mn;
        if (j < 4) { sc = scale_byte & 0x3Fu; mn = min_byte & 0x3Fu; }
        else { const uint32_t pk = r.hdr.w >> shift; sc = (pk & 0x0Fu) | ((scale_byte & 0xC0u) >> 2); mn = ((pk >> 4) & 0x0Fu) | ((min_byte & 0xC0u) >> 2); }
        const mmid_v2h dm = mmid_u2h(r.hdr.x);
        const mmid_v2h scale = mmid_splat((float) dm[0] * (float) sc), bias = mmid_splat(-(float) dm[1] * (float) mn);
        const mmid_v2h magic = mmid_splat(-1024.0f);
        const uint32_t w[8] = { r.qs[0].x, r.qs[0].y, r.qs[0].z, r.qs[0].w, r.qs[1].x, r.qs[1].y, r.qs[1].z, r.qs[1].w };
        const uint32_t h[8] = { r.qh[0].x, r.qh[0].y, r.qh[0].z, r.qh[0].w, r.qh[1].x, r.qh[1].y, r.qh[1].z, r.qh[1].w };
        uint32_t c[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            c[i] = (w[i] >> (4 * (kb & 1))) & 0x0F0F0F0Fu;
            if (Q5) { c[i] |= ((h[i] >> j) & 0x01010101u) << 4; }
        }
        const uint32_t c0[4] = { c[0], c[1], c[2], c[3] }, c1[4] = { c[4], c[5], c[6], c[7] };
        lo = mmid_frag16<NW>(c0, magic, scale, bias, part);
        hi = mmid_frag16<NW>(c1, magic, scale, bias, part);
    }
};
template <> struct mmid_wq<MMID_Q4_K> : mmid_wq_k45<false> {};
template <> struct mmid_wq<MMID_Q5_K> : mmid_wq_k45<true>  {};

// ---- Q6_K: block = ql[128], qh[64], scales int8[16], d. K32 block qq (0..3) of half n: ql[64n + 32 (qq & 1) + l] nibble (qq >> 1),
//      qh[32n + l] bits 2qq, scale sc[8n + 2qq + l / 16]; value = d * sc * (q - 32). Stage s: n = (s & 3) >> 1, qq = 2 (s & 1) + kb.
struct mmid_wq_q6k {
    static constexpr int block_bytes = 210;
    struct raw { uint32_t ql[16]; uint32_t qh[8]; uint32_t sc; uint32_t d; };
    MMID_DEV_FN void load(const char * row, int s, const raw &, raw & r) {
        const char * sb = row + (size_t) (s >> 2) * block_bytes;
        const int n = (s & 3) >> 1;
        mmid_ldw<16>(sb + 64 * n, r.ql);
        mmid_ldw<8>(sb + 128 + 32 * n, r.qh);
        uint32_t sc[1]; mmid_ldw<1>(sb + 192 + 8 * n + 4 * (s & 1), sc); r.sc = sc[0];
        r.d = *(const unsigned short *) (sb + 208);
    }
    template <int NW = 4>
    MMID_DEV_FN void decode(const raw & r, int s, int kb, mmid_frag<NW> & lo, mmid_frag<NW> & hi, int part = 0) {
        const int ns = 4 * (s & 1), sh = ns + 2 * kb;
        const float d = (float) __builtin_bit_cast(_Float16, (unsigned short) r.d);
        const int s_lo = (int) (int8_t) (r.sc >> (16 * kb)), s_hi = (int) (int8_t) (r.sc >> (16 * kb + 8));
        const mmid_v2h magic = mmid_splat(-1056.0f), zero = mmid_splat(0.0f);
        uint32_t c[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            c[i] = ((r.ql[8 * kb + i] >> ns) & 0x0F0F0F0Fu) | (((r.qh[i] >> sh) & 0x03030303u) << 4);
        }
        const uint32_t c0[4] = { c[0], c[1], c[2], c[3] }, c1[4] = { c[4], c[5], c[6], c[7] };
        lo = mmid_frag16<NW>(c0, magic, mmid_splat(d * (float) s_lo), zero, part);
        hi = mmid_frag16<NW>(c1, magic, mmid_splat(d * (float) s_hi), zero, part);
    }
};
template <> struct mmid_wq<MMID_Q6_K> : mmid_wq_q6k {};

// ---- Q8_0 (34 B: d, qs int8[32]) and Q4_0 (18 B: d, qs[16]: low nibbles are elements 0..15, high nibbles 16..31).
template <bool Q8> struct mmid_wq_leg {
    static constexpr int block_bytes = Q8 ? 34 : 18;
    static constexpr int nw = Q8 ? 8 : 4;
    struct raw { uint32_t q[2][nw]; uint32_t d[2]; };
    MMID_DEV_FN void load(const char * row, int s, const raw &, raw & r) {
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const char * blk = row + (size_t) (2 * s + b) * block_bytes;
            r.d[b] = *(const unsigned short *) blk;
            mmid_ldw<nw>(blk + 2, r.q[b]);
        }
    }
    template <int NW = 4>
    MMID_DEV_FN void decode(const raw & r, int, int kb, mmid_frag<NW> & lo, mmid_frag<NW> & hi, int part = 0) {
        const float d = (float) __builtin_bit_cast(_Float16, (unsigned short) r.d[kb]);
        const mmid_v2h scale = mmid_splat(d), zero = mmid_splat(0.0f), magic = mmid_splat(Q8 ? -1152.0f : -1032.0f);
        uint32_t c0[4], c1[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (Q8) { c0[i] = r.q[kb][i] ^ 0x80808080u; c1[i] = r.q[kb][4 + i] ^ 0x80808080u; }
            else    { c0[i] = r.q[kb][i] & 0x0F0F0F0Fu;  c1[i] = (r.q[kb][i] >> 4) & 0x0F0F0F0Fu; }
        }
        lo = mmid_frag16<NW>(c0, magic, scale, zero, part);
        hi = mmid_frag16<NW>(c1, magic, scale, zero, part);
    }
};
template <> struct mmid_wq<MMID_Q8_0> : mmid_wq_leg<true>  {};
template <> struct mmid_wq<MMID_Q4_0> : mmid_wq_leg<false> {};

// ---- Q5_1 (24 B: d, m, qh uint32, qs[16]): elements j < 16 are low nibbles | bit j of qh << 4, j >= 16 high nibbles | bit j + 12 << 4;
//      value = d * q + m.
struct mmid_wq_q51 {
    static constexpr int block_bytes = 24;
    struct raw { uint32_t w[2][6]; };
    MMID_DEV_FN void load(const char * row, int s, const raw &, raw & r) {
#pragma unroll
        for (int b = 0; b < 2; ++b) { mmid_ldw<6>(row + (size_t) (2 * s + b) * block_bytes, r.w[b]); }
    }
    // four high bits (bits 0..3 of x) -> bit 4 of each byte
    MMID_DEV_FN uint32_t spread4(uint32_t x) { return (((x & 0xFu) * 0x00204081u) & 0x01010101u) << 4; }
    template <int NW = 4>
    MMID_DEV_FN void decode(const raw & r, int, int kb, mmid_frag<NW> & lo, mmid_frag<NW> & hi, int part = 0) {
        const mmid_v2h dm = mmid_u2h(r.w[kb][0]);
        const mmid_v2h scale = mmid_splat((float) dm[0]), bias = mmid_splat((float) dm[1]), magic = mmid_splat(-1024.0f);
        const uint32_t qh = r.w[kb][1];
        uint32_t c0[4], c1[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            c0[i] = (r.w[kb][2 + i] & 0x0F0F0F0Fu)        | spread4(qh >> (4 * i));
            c1[i] = ((r.w[kb][2 + i] >> 4) & 0x0F0F0F0Fu) | spread4(qh >> (16 + 4 * i));
        }
        lo = mmid_frag16<NW>(c0, magic, scale, bias, part);
        hi = mmid_frag16<NW>(c1, magic, scale, bias, part);
    }
};
template <> struct mmid_wq<MMID_Q5_1> : mmid_wq_q51 {};

// ---- NVFP4 (36 B per 64 values: d[4] UE4M3 scales, one per 16 values; qs[32]: sub-block p owns bytes 8p..8p+7, low nibble = element j,
//      high nibble = element j + 8, nibble = sign | E2M1 code). value = E2M1(code) * ue4m3(d) (ggml's kvalues are 2x E2M1 and ue4m3 carries
//      a 0.5, same product).
// WHY no lookup table: an E2M1 code s e1 e0 m written as half bits (e1 e0 m) << 9 | s << 15 is exactly E2M1 * 2^-14 (the half exponent field
// is the E2M1 exponent, the 1-bit mantissa is the top mantissa bit, and E2M1's subnormal 0.5 matches the half subnormal rule), so the code
// converts with a byte permute and three logic ops. The 2^-14 is not applied to the weights: the scale is UE4M3 * 2^7 (still < 65504 in F16)
// so the F16 product E2M1 * scale * 2^-7 is exact (at most 5 significant bits) and the kernel multiplies the F32 sum by out_scale = 128.
struct mmid_wq_nvfp4 {
    static constexpr int block_bytes = 36;
    static constexpr float out_scale = 128.0f;
    struct raw { uint32_t w[9]; };
    MMID_DEV_FN void load(const char * row, int s, const raw &, raw & r) {
        const uint32_t * b = (const uint32_t *) (row + (size_t) s * block_bytes); // 36 B blocks keep 4-byte alignment
#pragma unroll
        for (int i = 0; i < 9; ++i) { r.w[i] = b[i]; }
    }
    // two nibbles (bytes 0,1 or 2,3 of x, already (nibble << 1) & 0x1E per byte) -> half2 of E2M1 * 2^-14
    MMID_DEV_FN uint32_t pair(uint32_t x, uint32_t sel) {
        const uint32_t p = mmid_perm(0u, x, sel);
        return (p & 0x0E000E00u) | ((p & 0x10001000u) << 3);
    }
    // elements 0..7 are the low nibbles of wa, wb, elements 8..15 the high nibbles (part 1 of an NW = 2 fragment)
    template <int NW>
    MMID_DEV_FN mmid_frag<NW> frag(uint32_t wa, uint32_t wb, mmid_v2h scale, int part) {
        uint32_t o[2 * NW];
        const uint32_t xs[4] = { (wa << 1) & 0x1E1E1E1Eu, (wb << 1) & 0x1E1E1E1Eu, (wa >> 3) & 0x1E1E1E1Eu, (wb >> 3) & 0x1E1E1E1Eu };
#pragma unroll
        for (int i = 0; i < NW; ++i) {
            const uint32_t x = mmid_pick<NW>(xs, part, i);
            o[2 * i]     = mmid_h2u(mmid_u2h(pair(x, 0x01040004u)) * scale);
            o[2 * i + 1] = mmid_h2u(mmid_u2h(pair(x, 0x03040204u)) * scale);
        }
        return __builtin_bit_cast(mmid_frag<NW>, o);
    }
    // UE4M3 byte -> half2 splat of ue4m3 * 2^7 (0 and the NaN code 0x7F decode to 0 like ggml_ue4m3_to_fp32)
    MMID_DEV_FN mmid_v2h scale_of(uint32_t byte) {
        const uint32_t b = byte & 0xFFu, x = b & 0x7Fu; // the sign bit is ignored, as ggml_ue4m3_to_fp32 does
        const _Float16 h = __builtin_bit_cast(_Float16, (unsigned short) (x << 7)); // = ue4m3 * 2^-8
        return mmid_splat(b == 0x7Fu ? 0.0f : (float) h * 32768.0f);
    }
    template <int NW = 4>
    MMID_DEV_FN void decode(const raw & r, int, int kb, mmid_frag<NW> & lo, mmid_frag<NW> & hi, int part = 0) {
        const uint32_t d = r.w[0] >> (16 * kb);
        lo = frag<NW>(r.w[1 + 4 * kb], r.w[2 + 4 * kb], scale_of(d), part);
        hi = frag<NW>(r.w[3 + 4 * kb], r.w[4 + 4 * kb], scale_of(d >> 8), part);
    }
};
template <> struct mmid_wq<MMID_NVFP4> : mmid_wq_nvfp4 {};
