#include "ggml.h"
#include "mmf.cuh"
#include "mmid.cuh"

static __forceinline__ int mmf_get_rows_per_block(const int cc) {
    if (GGML_CUDA_CC_IS_CDNA(cc)) {
        return MMF_ROWS_PER_BLOCK_CDNA;
    } else {
        return MMF_ROWS_PER_BLOCK;
    }
}

void ggml_cuda_mul_mat_f(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32);
    GGML_ASSERT(!ids ||  ids->type == GGML_TYPE_I32);
    GGML_ASSERT(         dst->type == GGML_TYPE_F32);


    GGML_TENSOR_BINARY_OP_LOCALS;

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(ne13 == ne3);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));
    GGML_ASSERT(        nb0        == ts_dst);

    const float   * src1_d =       (const float   *) src1->data;
    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    float         *  dst_d =       (float         *)  dst->data;

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = src1->nb[1] / ts_src1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s12 = src1->nb[2] / ts_src1;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s13 = src1->nb[3] / ts_src1;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const int64_t ids_s1 = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

    mmf_ids_data ids_info{};
    mmf_ids_data * ids_info_ptr = nullptr;
    ggml_cuda_pool_alloc<int32_t> ids_src_compact_dev;
    ggml_cuda_pool_alloc<int32_t> ids_dst_compact_dev;

    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec_dev;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_dst      = ids ? ne1 : ne2;

    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1 : s2;

    int64_t stride_channel_y         = ids ? s11  : s12;
    int64_t nchannels_y              = ids ? ne11 : ne12;

    //mul_mat_id: handle broadcast
    if (ids && nchannels_y == 1) {
        stride_channel_y = 0;
        nchannels_y      = ids->ne[0];
    }

    if (ids) {
        const int64_t n_expert_used = ids->ne[0];
        const int64_t n_experts     = ne02;
        const int64_t n_tokens      = ne12;
        const int64_t ne_get_rows   = n_tokens * n_expert_used;
        const int64_t max_tiles     = (ne_get_rows + 16 - 1) / 16 + ne02;

        ids_src_compact_dev.alloc(ctx.pool(), ne_get_rows);
        ids_dst_compact_dev.alloc(ctx.pool(), ne_get_rows);
        tile_spec_dev.alloc(ctx.pool(), max_tiles);

        const int si1  = static_cast<int>(ids_s1);
        const int sis1 = static_cast<int>(src1->nb[2] / src1->nb[1]);

        GGML_ASSERT(sis1 > 0);

        ggml_cuda_launch_mm_ids_helper(ids_d, ids_src_compact_dev.get(), ids_dst_compact_dev.get(), tile_spec_dev.get(),
            static_cast<int>(n_experts), static_cast<int>(n_tokens), static_cast<int>(n_expert_used), static_cast<int>(ne11), 16,
            si1, sis1, /*write_inverse =*/ false, dst_d, static_cast<int>(ne0), stride_channel_dst, stride_col_dst, ctx.stream());
        CUDA_CHECK(cudaGetLastError());

        ids_info.ids_src_compact = ids_src_compact_dev.get();
        ids_info.ids_dst_compact = ids_dst_compact_dev.get();
        ids_info.tile_spec_dev   = tile_spec_dev.get();
        ids_info.n_experts       = static_cast<int>(n_experts);
        ids_info.max_tiles       = static_cast<int>(max_tiles);
        ids_info.sis1            = sis1;
        ids_info_ptr = &ids_info;
    }

    const int device    = ggml_cuda_get_device();
    const int cc        = ggml_cuda_info().devices[device].cc;
    const int rows_per_block = mmf_get_rows_per_block(cc);

    switch (src0->type) {
        case GGML_TYPE_F32: {
            const float * src0_d = (const float *) src0->data;
            constexpr int vals_per_T = 1;
            mul_mat_f_switch_rows_per_block<float>(
                rows_per_block, src0_d, src1_d, ids_d, dst_d, ne00/vals_per_T, ne01, ncols_dst, s01/vals_per_T, stride_col_y/vals_per_T, stride_col_dst,
                ne02, nchannels_y, nchannels_dst, s02/vals_per_T, stride_channel_y, stride_channel_dst,
                ne03, ne3, s03/vals_per_T, s13, s3, ctx.stream(), ids_info_ptr);
        } break;
        case GGML_TYPE_F16: {
            const half2 * src0_d = (const half2 *) src0->data;
            constexpr int vals_per_T = 2;
            mul_mat_f_switch_rows_per_block<half2>(
                rows_per_block, src0_d, src1_d, ids_d, dst_d, ne00/vals_per_T, ne01, ncols_dst, s01/vals_per_T, stride_col_y/vals_per_T, stride_col_dst,
                ne02, nchannels_y, nchannels_dst, s02/vals_per_T, stride_channel_y, stride_channel_dst,
                ne03, ne3, s03/vals_per_T, s13, s3, ctx.stream(), ids_info_ptr);
        } break;
        case GGML_TYPE_BF16: {
            const nv_bfloat162 * src0_d = (const nv_bfloat162 *) src0->data;
            constexpr int vals_per_T = 2;
            mul_mat_f_switch_rows_per_block<nv_bfloat162>(
                rows_per_block, src0_d, src1_d, ids_d, dst_d, ne00/vals_per_T, ne01, ncols_dst, s01/vals_per_T, stride_col_y/vals_per_T, stride_col_dst,
                ne02, nchannels_y, nchannels_dst, s02/vals_per_T, stride_channel_y, stride_channel_dst,
                ne03, ne3, s03/vals_per_T, s13, s3, ctx.stream(), ids_info_ptr);
        } break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(src0->type));
    }
}

bool ggml_cuda_should_use_mmf(enum ggml_type type, int cc, int warp_size, const int64_t * src0_ne,
        const size_t * src0_nb, const int src1_ncols, bool mul_mat_id) {
    if (ggml_is_quantized(type)) {
        return false;
    }

    const size_t ts = ggml_type_size(type);
    if (src0_ne[0] % (warp_size * (4/ts)) != 0) {
        return false;
    }

    if (src0_nb[0] != ts) {
        return false;
    }

    // Pointers not aligned to the size of half2/nv_bfloat162/float2 would result in a crash:
    for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
        if (src0_nb[i] % (2*ts) != 0) {
            return false;
        }
    }
    if (src0_ne[1] % mmf_get_rows_per_block(cc) != 0) {
        return false;
    }

    if (GGML_CUDA_CC_IS_CDNA3(cc) && type == GGML_TYPE_BF16) {
        return false;
    }

    if (mul_mat_id) {
        if (src0_ne[1] <= 1024 && src1_ncols > 512) {
            return false;
        } else if(src0_ne[1] > 1024 && src1_ncols > 128) {
            return false;
        }
    } else {
        if (GGML_CUDA_CC_IS_RDNA3_0(cc) && src1_ncols > 8) {
            return false;
        } else if (GGML_CUDA_CC_IS_CDNA2(cc) && (type == GGML_TYPE_F16 || type == GGML_TYPE_BF16)) {
            //TODO: truse CDNA2 as CDNA1, tune the perf when CDNA2 is available.
            return false;
        } else if (GGML_CUDA_CC_IS_CDNA1(cc) && (type == GGML_TYPE_F16 || type == GGML_TYPE_BF16)) {
            return false;
        } else if (src1_ncols > 16) {
            return false;
        }
    }

    switch (type) {
        case GGML_TYPE_F32:
            return ampere_mma_available(cc) || amd_mfma_available(cc);
        case GGML_TYPE_F16:
            return volta_mma_available(cc) || turing_mma_available(cc) || amd_wmma_available(cc) || amd_mfma_available(cc);
        case GGML_TYPE_BF16:
            return ampere_mma_available(cc) || amd_wmma_available(cc) || amd_mfma_available(cc);
        default:
            return false;
    }
}

// WHY: on RDNA3.5, F32-weight prompt GEMMs (e.g. Qwen4 MoE router 256x2048) fall through to rocBLAS sgemm,
// which takes ~1.3 ms per 2 GFLOP router (~51 ms/pass on Qwen4 pp2048). A plain 64x64 register-tiled F32
// GEMM keeps exact F32 arithmetic and runs ~2x faster without any precision change.
#define MMF32_BM 64
#define MMF32_BN 64
#define MMF32_BK 16
#define MMF32_MIN_KT 16 // minimum K-steps (of MMF32_BK) per split-K slice

static __global__ void mul_mat_f32_tiled(const float * __restrict__ A, const float * __restrict__ B, float * __restrict__ D,
        const int K, const int M, const int N, const int64_t sA, const int64_t sB, const int64_t sD,
        const int kt_per_split, const int64_t sDz) {
    __shared__ float As[MMF32_BK][MMF32_BM + 4];
    __shared__ float Bs[MMF32_BK][MMF32_BN + 4];

    const int t  = threadIdx.x;
    const int lr = t / 4, lk = (t % 4) * 4;
    const int ty = t / 16, tx = t % 16;
    const int m0 = blockIdx.y * MMF32_BM, n0 = blockIdx.x * MMF32_BN;

    // WHY split-K: blockIdx.z selects a slice of K, so skinny outputs (few tiles, long K: router, loop-ctrl,
    // PLE gates) still fill the GPU. Each slice writes its own partial D; ggml_cuda_mul_mat_f32_tiled reduces them.
    const int k_begin = blockIdx.z * kt_per_split * MMF32_BK;
    const int k_end   = min(K, k_begin + kt_per_split * MMF32_BK);
    D += blockIdx.z * sDz;

    const float * a = A + (int64_t) (m0 + lr) * sA + lk + k_begin;
    const float * b = B + (int64_t) (n0 + lr) * sB + lk + k_begin;
    const bool ok_a = m0 + lr < M, ok_b = n0 + lr < N;

    float acc[4][4] = {};
    float4 ra = ok_a ? *(const float4 *) a : make_float4(0, 0, 0, 0);
    float4 rb = ok_b ? *(const float4 *) b : make_float4(0, 0, 0, 0);
    for (int k0 = k_begin; k0 < k_end; k0 += MMF32_BK) {
        As[lk + 0][lr] = ra.x; As[lk + 1][lr] = ra.y; As[lk + 2][lr] = ra.z; As[lk + 3][lr] = ra.w;
        Bs[lk + 0][lr] = rb.x; Bs[lk + 1][lr] = rb.y; Bs[lk + 2][lr] = rb.z; Bs[lk + 3][lr] = rb.w;
        __syncthreads();
        if (k0 + MMF32_BK < k_end) {
            ra = ok_a ? *(const float4 *) (a + (k0 - k_begin) + MMF32_BK) : make_float4(0, 0, 0, 0);
            rb = ok_b ? *(const float4 *) (b + (k0 - k_begin) + MMF32_BK) : make_float4(0, 0, 0, 0);
        }
#pragma unroll
        for (int kk = 0; kk < MMF32_BK; ++kk) {
            const float4 av = *(const float4 *) &As[kk][ty * 4];
            const float4 bv = *(const float4 *) &Bs[kk][tx * 4];
            const float x[4] = { av.x, av.y, av.z, av.w }, y[4] = { bv.x, bv.y, bv.z, bv.w };
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[i][j] = fmaf(x[i], y[j], acc[i][j]);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int m = m0 + ty * 4 + i, n = n0 + tx * 4 + j;
            if (m < M && n < N) {
                D[(int64_t) n * sD + m] = acc[i][j];
            }
        }
    }
}

bool ggml_cuda_should_use_mmf32_tiled(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, const int cc) {
    return GGML_CUDA_CC_IS_GFX1151(cc) && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        src1->ne[1] > 16 && src0->ne[1] >= MMF32_BM && src0->ne[0] % MMF32_BK == 0 && src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
        src0->nb[0] == 4 && src1->nb[0] == 4 && src0->nb[1] % 16 == 0 && src1->nb[1] % 16 == 0 &&
        (uintptr_t) src0->data % 16 == 0 && (uintptr_t) src1->data % 16 == 0 && dst->nb[0] == 4 && ggml_get_src_scale(dst, 0) == nullptr;
}

// Sums the split-K partials in a fixed order (deterministic), consecutive m per thread so loads and stores coalesce.
static __global__ void mul_mat_f32_tiled_reduce(const float * __restrict__ part, float * __restrict__ D,
        const int M, const int N, const int splits, const int64_t sD) {
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = blockIdx.y;
    if (m >= M) {
        return;
    }
    float sum = 0.0f;
    for (int z = 0; z < splits; ++z) {
        sum += part[(int64_t) z * M * N + (int64_t) n * M + m];
    }
    D[(int64_t) n * sD + m] = sum;
}

void ggml_cuda_mul_mat_f32_tiled(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int K = src0->ne[0], M = src0->ne[1], N = src1->ne[1];
    const int tiles_m = (M + MMF32_BM - 1) / MMF32_BM, tiles_n = (N + MMF32_BN - 1) / MMF32_BN;
    const int kt = K / MMF32_BK;

    // WHY: the router (K=2304,M=128) and loop-ctrl "down" (K=4608,M=64) GEMMs only make 8-16 workgroups on 40 CUs
    // while each walks 144-288 K-steps serially. Split K until there are ~2 workgroups per SM, but keep at least
    // MMF32_MIN_KT K-steps per slice so the extra partial traffic and reduce launch stay below the saving.
    const int nsm    = ggml_cuda_info().devices[ctx.device].nsm;
    const int splits = std::max(1, std::min(2 * nsm / (tiles_m * tiles_n), kt / MMF32_MIN_KT));
    const int kt_per_split = (kt + splits - 1) / splits;
    const int splits_eff   = (kt + kt_per_split - 1) / kt_per_split;

    const dim3 grid(tiles_n, tiles_m, splits_eff);
    if (splits_eff == 1) {
        mul_mat_f32_tiled<<<grid, 256, 0, ctx.stream()>>>((const float *) src0->data, (const float *) src1->data, (float *) dst->data,
            K, M, N, src0->nb[1] / 4, src1->nb[1] / 4, dst->nb[1] / 4, kt, 0);
        return;
    }
    ggml_cuda_pool_alloc<float> part(ctx.pool(), (size_t) splits_eff * M * N);
    mul_mat_f32_tiled<<<grid, 256, 0, ctx.stream()>>>((const float *) src0->data, (const float *) src1->data, part.get(),
        K, M, N, src0->nb[1] / 4, src1->nb[1] / 4, M, kt_per_split, (int64_t) M * N);
    mul_mat_f32_tiled_reduce<<<dim3((M + 63) / 64, N), 64, 0, ctx.stream()>>>(part.get(), (float *) dst->data, M, N, splits_eff, dst->nb[1] / 4);
}
