#pragma once
#include "common.cuh"

// AMD RDNA F16-WMMA GEMM for quantized weights at prefill batch sizes.
// Weights are dequantized to F16 (with scale/bias folded in) and multiplied against F16 activations
// via 16x16x16 F16->F32 WMMA (ggml_cuda_mma tiles, so the same code builds for RDNA3/3.5/4),
// avoiding MMQ's per-block int8 epilogue overhead. Dispatch is currently enabled on RDNA3.5 only:
// that is the only architecture it has been tuned and verified on.
//
// Two kernels, one shared decoder header (mmid-wmma-decode.cuh):
//  1) Dense 2D-blocked kernel (256x128 or 128x128, WM=4 x WN=2 waves, swizzled LDS for A and B,
//     grouped raster order, direct F32->F16 register conversion for low-reuse shapes).
//     Also supports paired gate+up+GLU dense fusion (e.g. shared experts).
//  2) Routed MUL_MAT_ID kernel (128x128 down / 64x128 paired gate+up+GLU, 128-token expert buckets).
//
// Both return false without launching anything when a case is not covered; caller falls back to MMQ.

bool ggml_cuda_mul_mat_wmma(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

bool ggml_cuda_mul_mat_id_wmma(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

// Buffer- and batch-size independent check for paired gate+up+GLU WMMA fusion on RDNA3.5 (used by fusion.cu).
bool ggml_cuda_wmma_glu_fusion_matches(
        const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, int device);

// Runtime dispatch check (also verifies batch size, alignment, and scale layout).
bool ggml_cuda_should_fuse_mul_mat_wmma(
        const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, int device);

// Gate GEMM of a gated hyper-connection pre-mix (MUL_MAT -> DSV4_HC_PRE) with the pre-mix folded into the GEMM epilogue.
// Writes pre's output; returns false without launching anything when the shapes are not covered.
bool ggml_cuda_mul_mat_wmma_hc_pre(
        ggml_backend_cuda_context & ctx, const ggml_tensor * mm, ggml_tensor * pre);
