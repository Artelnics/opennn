// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#ifndef CUTLASS_RELU_HEAD_SM90_CUH
#define CUTLASS_RELU_HEAD_SM90_CUH

#include <cuda_runtime.h>

// cutlass_relu_head_forward's pair on Hopper's warpgroup MMA and TMA
// (cutlass_relu_head_sm90.cu), compiled for sm_90a alone: its kernels run on
// a compute capability 9.0 device and nowhere else, so the caller offers them
// only there. The operands and the sums are cutlass_relu_head_forward's, but
// in fp32 (TF32) the weights are transposed, [outputs, inputs]; the partials
// are column-major, partials[row + t * *tile_stride], with *tile_stride the
// rows rounded up to the variant's tile, at most
// cutlass_relu_head_partial_rows(rows). Returns the tiles, or 0 when the variant
// cannot serve the shape and has launched nothing, or the launch fails.
int cutlass_relu_head_sm90_variant_count(bool bf16);
int cutlass_relu_head_sm90_forward(int variant, bool bf16, int rows, int inputs, int outputs,
                                   const void* input, const void* weights, const void* bias,
                                   const void* head, float* partials, int* tile_stride,
                                   cudaStream_t stream);

#endif
