// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#ifndef CUTLASS_LINEAR_CUH
#define CUTLASS_LINEAR_CUH

#ifdef OPENNN_HAS_CUDA

#include "opennn/core/cuda/kernel_prelude.cuh"

// output = act(input * weights (+ bias)) in fp32 on TF32 tensor cores,
// row-major: input [rows, inputs], weights [inputs, outputs] as the library
// stores them, output [rows, outputs]; bias, when not null, holds one value
// per output. The inputs and the outputs must be multiples of four. Returns
// false, having launched nothing, when the variant cannot serve the shape, and
// false as well when the launch fails. No variants without CUTLASS.
int cutlass_linear_variant_count();
bool cutlass_linear_forward(int variant, int rows, int inputs, int outputs, const float* input,
                            const float* weights, const float* bias, float* output, bool relu,
                            cudaStream_t stream);

// A ReLU layer and a one-output layer after it, the hidden layer never stored:
// each row leaves one partial sum per block of hidden units, each the sum over
// the block's units h of relu(input[row] * weights[:, h] + bias[h]) * head[h],
// the hidden value rounded to the operands' type as a stored layer would hold
// it. Every operand bf16 or every operand fp32, accumulated in fp32 -- fp32 on
// TF32 tensor cores -- and row-major: input [rows, inputs], weights [inputs,
// outputs] as the library stores them, or, with weights_transposed, [outputs,
// inputs] as fp32 inference keeps them on Hopper. The inputs and the outputs must be
// multiples of eight bf16 or four fp32 values. head holds one value per hidden
// unit, bias may be null, and partials holds
// cutlass_relu_head_partial_floats(rows, outputs) values. Returns where the
// partials went: the t-th of a row at partials[row * row_stride + t *
// tile_stride] for t < tiles, tiles 0 when the variant cannot serve the shape
// and has launched nothing, or the launch fails. On a compute capability 9.0
// device the bf16 variants include Hopper's (cutlass_relu_head_sm90.cuh), and
// Hopper's TF32 tiles are the only ones that read transposed weights.
struct ReluHeadPartials
{
    int tiles = 0;
    int row_stride = 0;
    int tile_stride = 0;
};

long long cutlass_relu_head_partial_floats(int rows, int outputs);
int cutlass_relu_head_variant_count(bool bf16, bool weights_transposed = false);
ReluHeadPartials cutlass_relu_head_forward(int variant, bool bf16, bool weights_transposed, int rows, int inputs,
                                           int outputs, const void* input, const void* weights, const void* bias,
                                           const void* head, float* partials, cudaStream_t stream);

#endif

#endif
