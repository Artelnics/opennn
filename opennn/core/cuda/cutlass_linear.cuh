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
// each row leaves one partial sum per block of hidden units, partials[row *
// tiles + t], each the sum over the block's units h of relu(input[row] *
// weights[:, h] + bias[h]) * head[h], the hidden value rounded to the operands'
// type as a stored layer would hold it. Every operand bf16 or every operand
// fp32, accumulated in fp32 -- fp32 on TF32 tensor cores -- and row-major:
// input [rows, inputs], weights [inputs, outputs] as the library stores them.
// The inputs and the outputs must be multiples of eight bf16 or four fp32
// values. head holds one value per hidden unit, bias may be null. Returns
// tiles, the partials per row, at most cutlass_relu_head_most_tiles(outputs),
// or 0 when the variant cannot serve the shape and has launched nothing, or
// the launch fails.
int cutlass_relu_head_most_tiles(int outputs);
int cutlass_relu_head_variant_count(bool bf16);
int cutlass_relu_head_forward(int variant, bool bf16, int rows, int inputs, int outputs,
                              const void* input, const void* weights, const void* bias,
                              const void* head, float* partials, cudaStream_t stream);

#endif

#endif
