// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#ifndef KERNEL_LINEAR_CUH
#define KERNEL_LINEAR_CUH

#ifdef OPENNN_HAS_CUDA

#include "opennn/core/cuda/kernel_prelude.cuh"

// The linear layers' own kernels; CUTLASS's tiles are in cutlass_linear.cuh.

// The column sums of a rows x features delta in bias_grad: the bias reduction
// of Dense, Recurrent and the convolution. bias_grad must start zeroed: the
// atomic path adds the column sums to it, and a deterministic run over several
// row chunks stores them over it.
template<typename T>
void bias_grad_sum_cuda(const Index rows, const Index features,
                        const T* delta, float* bias_grad);

// delta = delta where output > 0, else 0, in place, and the column sums of the
// result in bias_grad, which must start zeroed, as for bias_grad_sum_cuda: a
// ReLU layer's backward and its bias reduction in one pass.
template<typename T>
void relu_backward_bias_grad_cuda(const Index rows, const Index features,
                                  const T* output, T* delta, float* bias_grad);

// The same pass with the layer's ReLU bitmask (rows x features / 8 bytes, bit
// f % 8 of byte f / 8 set where feature f is positive) in place of its output.
// 16-byte aligned rows only; false leaves the delta untouched.
bool relu_mask_backward_bias_grad_cuda(const Index rows, const Index features,
                                       const uint8_t* mask, __nv_bfloat16* delta, float* bias_grad);

template<typename T>
void linear_forward_single_output_cuda(const Index rows, const Index features,
                                       const T* input, const T* weights,
                                       const T* bias, const int activation, T* output);

// output[row] = activation(the sum of the row's partials + bias), the last step
// of a ReLU layer fused with the one-output layer after it: the partials are
// cutlass_relu_head_forward's, the t-th of a row at partials[row * row_stride +
// t * tile_stride], added in t order. bias, one value in fp32 or in T, may be null.
template<typename T>
void relu_head_finish_cuda(const Index rows, const int tiles, const int row_stride, const int tile_stride,
                           const float* partials, const void* bias, const bool bias_fp32, const int activation,
                           T* output);

template<typename T>
bool linear_backward_single_output_cuda(const Index rows, const Index features,
                                        const T* output_delta, const T* input,
                                        const T* weights, T* input_delta,
                                        bool fuse_input_relu,
                                        float* weight_gradient, float* bias_gradient,
                                        float* input_bias_gradient);

// output = relu?(input * weights + bias) for a bf16 linear whose contraction
// is at most 32 - a first layer over tabular features. Returns false for a
// shape it does not cover, and the caller runs cuBLASLt instead.
//
// input is rows x contraction, weights contraction x out_features, output
// rows x out_features, all row-major bf16. bias has out_features entries,
// bf16 or fp32 (bias_fp32), or is null. relu_mask, when not null (relu
// only), receives cuBLASLt's ReLU bitmask: rows x out_features / 8 bytes,
// bit f % 8 of byte f / 8 set where feature f's pre-activation was positive.
bool small_k_linear_forward_cuda(Index rows, Index contraction, Index out_features,
                                 const void* input, const void* weights,
                                 const void* bias, bool bias_fp32,
                                 void* output, bool relu, void* relu_mask, cudaStream_t stream);

// Whether the kernel takes a bf16 contraction x out_features product at all.
bool small_k_linear_covers(Index contraction, Index out_features);

#endif

#endif
