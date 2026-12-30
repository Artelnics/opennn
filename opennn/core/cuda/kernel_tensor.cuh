// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#ifndef KERNEL_TENSOR_CUH
#define KERNEL_TENSOR_CUH

#ifdef OPENNN_HAS_CUDA

#include "opennn/core/cuda/kernel_prelude.cuh"

template<typename T>
void transpose_2d_cuda(const Index rows, const Index cols,
                       const T* src, T* dst);

// out[i] = the sum over s < slices of partials[s * n + i], added in s order:
// the reduction of a product split along its contraction.
void sum_slices_cuda(const int slices, const Index n, const float* partials, float* out);

// n zeros on the compute stream, as a kernel node under capture.
void zero_floats_cuda(const Index n, float* data);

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

#endif

#endif
