// Host check of the decoders in ggml/src/ggml-cuda/mmid-wmma-decode.cuh against ggml's reference dequantizers (no GPU needed).
// Build: /opt/rocm/llvm/bin/clang++ -O1 -std=c++17 -DMMID_WMMA_HOST_TEST -Iinclude -Iggml/include tests/mmid-wmma-decode-test.cpp \
//          -Lbuild/bin -lggml-base -Wl,-rpath,build/bin -o /tmp/mmid-decode-test && /tmp/mmid-decode-test
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include "ggml.h"
#include "../ggml/src/ggml-cuda/mmid-wmma-decode.cuh"

template <int TYPE>
static int check(ggml_type t, const char * name, int K, int rows) {
    const ggml_type_traits * tt = ggml_get_type_traits(t);
    const size_t rb = ggml_row_size(t, K);
    std::vector<uint8_t> w(rb * rows + 64);
    srand(1234 + TYPE);
    for (auto & b : w) b = (uint8_t) rand();
    // make the fp16 scale fields sane: overwrite d / dmin of every block with small finite values
    const size_t nb = (size_t) rows * K / tt->blck_size;
    for (size_t i = 0; i < nb; ++i) {
        uint8_t * blk = w.data() + i * tt->type_size;
        auto sethalf = [&](size_t off, float v) { _Float16 h = (_Float16) v; memcpy(blk + off, &h, 2); };
        if (t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K) { sethalf(0, 0.01f + 0.001f * (rand() % 50)); sethalf(2, 0.01f * (rand() % 50)); }
        else if (t == GGML_TYPE_Q6_K) sethalf(208, 0.001f + 0.0001f * (rand() % 50));
        else if (t == GGML_TYPE_NVFP4) { /* random scale bytes, all UE4M3 codes incl. 0, 0x7F, sign bit */ }
        else { sethalf(0, 0.01f + 0.001f * (rand() % 50)); if (t == GGML_TYPE_Q5_1) sethalf(2, 0.02f * (rand() % 50) - 0.5f); }
    }
    std::vector<float> ref((size_t) K);
    double maxrel = 0; int bad = 0;
    for (int r = 0; r < rows; ++r) {
        const uint8_t * row = w.data() + r * rb;
        tt->to_float(row, ref.data(), K);
        using W = mmid_wq<TYPE>;
        typename W::raw cur{}, nxt{};
        W wq;
        wq.load((const char *) row, 0, cur, cur);
        for (int s = 0; s < K / 64; ++s) {
            if (s + 1 < K / 64) wq.load((const char *) row, s + 1, cur, nxt);
            for (int kb = 0; kb < 2; ++kb) {
                mmid_v16h lo, hi;
                wq.decode(cur, s, kb, lo, hi);
                // WHY: RDNA4 lanes decode only part lane/16 of each fragment (decode<2>); it must be bit-identical to that half of the full one.
                for (int part = 0; part < 2; ++part) {
                    mmid_v8h lo2, hi2;
                    wq.template decode<2>(cur, s, kb, lo2, hi2, part);
                    for (int e = 0; e < 8; ++e) {
                        const _Float16 a0 = lo2[e], b0 = lo[8 * part + e], a1 = hi2[e], b1 = hi[8 * part + e];
                        if (memcmp(&a0, &b0, 2) || memcmp(&a1, &b1, 2)) {
                            if (bad++ < 5) printf("  %s row %d stage %d kb %d part %d e %d: half-fragment differs\n", name, r, s, kb, part, e);
                        }
                    }
                }
                float bmax = 0; for (int e = 0; e < 32; ++e) bmax = std::max(bmax, fabsf(ref[s * 64 + kb * 32 + e]));
                for (int e = 0; e < 32; ++e) {
                    const float got = (float) (e < 16 ? lo[e] : hi[e - 16]) * mmid_out_scale<W>::v;
                    const float exp = ref[s * 64 + kb * 32 + e];
                    const double tol = 6e-3 * bmax + 1e-5; // F16 rounding of scale and bias separately: error scales with the block's largest value
                    if (fabs(got - exp) > tol) { if (bad++ < 5) printf("  %s row %d stage %d kb %d e %d: got %g want %g\n", name, r, s, kb, e, got, exp); }
                    maxrel = std::max(maxrel, fabs(got - exp) / (fabs(exp) + 1e-3));
                }
            }
            cur = nxt;
        }
    }
    printf("%-5s K=%d rows=%d: %s (mismatches %d)\n", name, K, rows, bad ? "FAIL" : "ok", bad);
    return bad;
}
int main() {
    int bad = 0;
    for (int K : {256, 512, 2048, 2560}) {
        bad += check<MMID_Q4_K>(GGML_TYPE_Q4_K, "Q4_K", K, 33);
        bad += check<MMID_Q5_K>(GGML_TYPE_Q5_K, "Q5_K", K, 33);
        bad += check<MMID_Q6_K>(GGML_TYPE_Q6_K, "Q6_K", K, 33);
        bad += check<MMID_Q8_0>(GGML_TYPE_Q8_0, "Q8_0", K, 33);
        bad += check<MMID_Q4_0>(GGML_TYPE_Q4_0, "Q4_0", K, 33);
        bad += check<MMID_Q5_1>(GGML_TYPE_Q5_1, "Q5_1", K, 33);
        bad += check<MMID_NVFP4>(GGML_TYPE_NVFP4, "NVFP4", K, 33);
    }
    printf(bad ? "FAILED\n" : "ALL OK\n");
    return bad != 0;
}
