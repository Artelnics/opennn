// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#ifndef KERNEL_SCALING_CUH
#define KERNEL_SCALING_CUH

#ifdef OPENNN_HAS_CUDA

#include "opennn/core/cuda/kernel_prelude.cuh"

template<typename TIn, typename TOut>
void clamping_cuda(const Index n, const int features, const TIn* input, const float* lower, const float* upper, TOut* output);

// One scaler per feature, on the device: the code in scalers[f] picks the
// method, the descriptives and the range are its operands, inverse undoes it.
struct FeatureScalers
{
    const float* minimums = nullptr;
    const float* maximums = nullptr;
    const float* means = nullptr;
    const float* standard_deviations = nullptr;
    const float* scalers = nullptr;
    float min_range = -1.0f;
    float max_range = 1.0f;
    bool inverse = false;
};

template<typename TIn, typename TOut>
void scale_cuda(const Index n, const int features, const TIn* input, const FeatureScalers& scalers, TOut* output);

// scale_cuda over rows of `channels` features, each written as a row of
// `widened` values: the scaled channels, then zeros.
template<typename TIn, typename TOut>
void scale_widened_cuda(const Index rows, const int channels, const int widened,
                        const TIn* input, const FeatureScalers& scalers, TOut* output);

// scale_cuda over images of `channels` features, written in the layout of
// space_to_depth_cuda (kernel_tensor.cuh).
template<typename TIn, typename TOut>
void scale_space_to_depth_cuda(const Index images, const Index height, const Index width, const int channels,
                               const Index pad_top, const Index pad_left,
                               const Index out_height, const Index out_width, const int out_channels,
                               const TIn* input, const FeatureScalers& scalers, TOut* output);

#endif

#endif
