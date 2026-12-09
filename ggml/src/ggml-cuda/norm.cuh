#include "common.cuh"

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// RMS_NORM, NORM and L2_NORM (and, in fusion.cu, runs of elementwise nodes after them: ggml_cuda_op_ew_norm in ew.cuh)
void ggml_cuda_op_row_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
