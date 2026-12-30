// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#ifndef CUTLASS_RELU_HEAD_SM90_CUH
#define CUTLASS_RELU_HEAD_SM90_CUH

#include <cuda_runtime.h>

// Where cutlass_relu_head_forward's partial sums went: the t-th of a row at
// partials[row * row_stride + t * tile_stride] for t < tiles, tiles 0 when the
// variant launched nothing. Declared here, apart from cutlass_linear.cuh, so
// that the sm_90a object below can return it.
struct ReluHeadPartials
{
    int tiles = 0;
    int row_stride = 0;
    int tile_stride = 0;
};

// cutlass_relu_head_forward's pair on Hopper's warpgroup MMA and TMA
// (cutlass_relu_head_sm90.cu), compiled for sm_90a alone: its kernels run on
// a compute capability 9.0 device and nowhere else, so the caller offers them
// only there. The operands and the sums are cutlass_relu_head_forward's, but
// in fp32 (TF32) the weights are transposed, [outputs, inputs]; the partials
// are column-major, row_stride 1 and tile_stride the rows rounded up to the
// variant's tile, within cutlass_relu_head_partial_floats(rows, outputs).
// Returns no tiles when the variant cannot serve the shape and has launched
// nothing, or the launch fails.
inline constexpr int cutlass_relu_head_sm90_variants = 4;

ReluHeadPartials cutlass_relu_head_sm90_forward(int variant, bool bf16, int rows, int inputs, int outputs,
                                                const void* input, const void* weights, const void* bias,
                                                const void* head, float* partials, cudaStream_t stream);

#endif
