// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#ifndef KERNEL_TENSOR_CUH
#define KERNEL_TENSOR_CUH

#ifdef OPENNN_HAS_CUDA

#include "opennn/core/cuda/kernel_prelude.cuh"

template<typename T>
void transpose_2d_cuda(const Index rows, const Index cols,
                       const T* src, T* dst);

template<typename T>
void bias_grad_sum_cuda(const Index batch, const Index features,
                        const T* delta, float* bias_grad);

// out[i] = the sum over s < slices of partials[s * n + i], added in s order:
// the reduction of a product split along its contraction.
void sum_slices_cuda(const int slices, const Index n, const float* partials, float* out);

// n zeros on the compute stream, as a kernel node under capture.
void zero_floats_cuda(const Index n, float* data);

// delta = delta where output > 0, else 0, in place, and bias_grad += the
// column sums of the result: a ReLU layer's backward and its bias reduction in
// one pass. bias_grad must start zeroed.
template<typename T>
void relu_backward_bias_grad_cuda(const Index rows, const Index features,
                                  const T* output, T* delta, float* bias_grad);

// The same pass with the layer's ReLU bitmask (rows x features / 8 bytes, bit
// f % 8 of byte f / 8 set where feature f is positive) in place of its output.
// bf16 with 16-byte aligned rows only; false leaves the delta untouched.
template<typename T>
bool relu_mask_backward_bias_grad_cuda(const Index rows, const Index features,
                                       const uint8_t* mask, T* delta, float* bias_grad);

template<typename T>
void linear_forward_single_output_cuda(const Index rows, const Index features,
                                       const T* input, const T* weights,
                                       const T* bias, const int activation, T* output);

// Rows of channels values widened to rows of padded ones, the extra ones zero:
// an image's three channels as the four a vectorized convolution loads.
template<typename T>
void pad_channels_cuda(const Index rows, const int channels, const int padded,
                       const T* input, T* output);

// Space-to-depth: every two-by-two block of pixels of the images, padded with
// pad_top rows and pad_left columns of zeros first, as one pixel of
// out_channels values, the four pixels' channels in row order and then
// zeros, out_channels a multiple of four. A stride-2 convolution over the
// images is a stride-1 one over the out_height x out_width pixels, with its
// weights rearranged alike and no padding: ResNet-50's 7x7 first layer over
// three channels becomes a 4x4 over twelve or sixteen.
template<typename T>
void space_to_depth_cuda(const Index images, const Index height, const Index width, const int channels,
                         const Index pad_top, const Index pad_left,
                         const Index out_height, const Index out_width, const int out_channels,
                         const T* input, T* output);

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

#endif

#endif
