// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/core/scaling_math.h"

#include "opennn/core/cuda/kernel_common.cuh"
#include "opennn/network/layers/kernel_scaling.cuh"
#include "opennn/core/cuda/kernel_space_to_depth.cuh"

template<typename TIn, typename TOut>
__global__ void clamping_kernel(const int n, const int features,
                                const TIn* __restrict__ input,
                                const float* __restrict__ lower,
                                const float* __restrict__ upper,
                                TOut* __restrict__ output)
{
    for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += Index(blockDim.x) * gridDim.x)
    {
        const int f = i % features;
        const float x = static_cast<float>(input[i]);
        output[i] = static_cast<TOut>(fminf(fmaxf(x, lower[f]), upper[f]));
    }
}

template<typename TIn, typename TOut>
void clamping_cuda(const Index n, const int features,
                   const TIn* input, const float* lower, const float* upper,
                   TOut* output)
{
    launch_elementwise_strided(n, clamping_kernel<TIn, TOut>, features, input, lower, upper, output);
}

// One value of feature f through its scaler: the code in scalers[f].
template<bool Inverse>
__device__ __forceinline__ float scaled_value(const float x, const int f, const FeatureScalers& s)
{
    const auto method = static_cast<opennn::ScalerMethod>(static_cast<int>(__ldg(s.scalers + f)));
    return opennn::scaling_detail::transform<Inverse>(x, method, __ldg(s.minimums + f), __ldg(s.maximums + f),
                                                       __ldg(s.means + f), __ldg(s.standard_deviations + f),
                                                       s.min_range, s.max_range);
}

template<typename TIn, typename TOut, bool Inverse>
__global__ void scale_kernel(const int n, const int features, const TIn* __restrict__ input,
                             const FeatureScalers scalers, TOut* __restrict__ output)
{
    for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += Index(blockDim.x) * gridDim.x)
        output[i] = static_cast<TOut>(scaled_value<Inverse>(static_cast<float>(input[i]), int(i % features),
                                                            scalers));
}

// One thread per row: the row's channels, which are its features, scaled and
// followed by zeros up to `widened`, a row of four stored as one vector.
template<typename TIn, typename TOut, bool Inverse>
__global__ void scale_widened_kernel(const int rows, const int channels, const int widened,
                                     const TIn* __restrict__ input, const FeatureScalers scalers,
                                     TOut* __restrict__ output)
{
    const auto value = [&](const Index row, const int c)
    {
        return c < channels
            ? static_cast<TOut>(scaled_value<Inverse>(static_cast<float>(input[row * channels + c]), c, scalers))
            : static_cast<TOut>(0.0f);
    };

    for (Index row = Index(blockIdx.x) * blockDim.x + threadIdx.x; row < rows; row += Index(blockDim.x) * gridDim.x)
    {
        if (widened == 4)
        {
            struct alignas(4 * sizeof(TOut)) Quad { TOut values[4]; } quad;
            for (int c = 0; c < 4; ++c) quad.values[c] = value(row, c);
            reinterpret_cast<Quad*>(output)[row] = quad;
        }
        else
            for (int c = 0; c < widened; ++c) output[row * widened + c] = value(row, c);
    }
}

// One thread per output pixel of space_to_depth_cuda's layout, its input
// channels scaled.
template<typename TIn, typename TOut, bool Inverse>
__global__ void scale_space_to_depth_kernel(const int pixels,
                                            const int height, const int width, const int channels,
                                            const int pad_top, const int pad_left,
                                            const int out_height, const int out_width, const int out_channels,
                                            const TIn* __restrict__ input, const FeatureScalers scalers,
                                            TOut* __restrict__ output)
{
    const auto load = [&](const Index input_pixel, const int channel) {
        return scaled_value<Inverse>(static_cast<float>(input[input_pixel * channels + channel]), channel, scalers);
    };

    for (Index pixel = Index(blockIdx.x) * blockDim.x + threadIdx.x; pixel < pixels; pixel += Index(blockDim.x) * gridDim.x)
        write_space_to_depth_pixel(pixel, height, width, channels, pad_top, pad_left,
                                   out_height, out_width, out_channels, load, output);
}

template<typename TIn, typename TOut>
void scale_cuda(const Index n, const int features, const TIn* input, const FeatureScalers& scalers, TOut* output)
{
    if (scalers.inverse)
        launch_elementwise_strided(n, scale_kernel<TIn, TOut, true>, features, input, scalers, output);
    else
        launch_elementwise_strided(n, scale_kernel<TIn, TOut, false>, features, input, scalers, output);
}

template<typename TIn, typename TOut>
void scale_widened_cuda(const Index rows, const int channels, const int widened,
                        const TIn* input, const FeatureScalers& scalers, TOut* output)
{
    if (scalers.inverse)
        launch_elementwise_strided(rows, scale_widened_kernel<TIn, TOut, true>, channels, widened,
                                   input, scalers, output);
    else
        launch_elementwise_strided(rows, scale_widened_kernel<TIn, TOut, false>, channels, widened,
                                   input, scalers, output);
}

template<typename TIn, typename TOut>
void scale_space_to_depth_cuda(const Index images, const Index height, const Index width, const int channels,
                               const Index pad_top, const Index pad_left,
                               const Index out_height, const Index out_width, const int out_channels,
                               const TIn* input, const FeatureScalers& scalers, TOut* output)
{
    checked_host_condition(out_channels % 4 != 0 || out_channels < 4 * channels,
                           "scale_space_to_depth_cuda needs a multiple of four output channels, at least four times the input's.");
    const auto launch = [&](auto kernel) {
        launch_elementwise_strided(images * out_height * out_width, kernel,
                                   checked_int(height), checked_int(width), channels,
                                   checked_int(pad_top), checked_int(pad_left),
                                   checked_int(out_height), checked_int(out_width), out_channels,
                                   input, scalers, output);
    };
    if (scalers.inverse) launch(scale_space_to_depth_kernel<TIn, TOut, true>);
    else                 launch(scale_space_to_depth_kernel<TIn, TOut, false>);
}

#define INSTANTIATE(TIn, TOut) \
    template void clamping_cuda<TIn, TOut>(const Index, const int, const TIn*, const float*, const float*, TOut*); \
    template void scale_cuda<TIn, TOut>(const Index, const int, const TIn*, const FeatureScalers&, TOut*); \
    template void scale_widened_cuda<TIn, TOut>(const Index, const int, const int, const TIn*, const FeatureScalers&, TOut*); \
    template void scale_space_to_depth_cuda<TIn, TOut>(const Index, const Index, const Index, const int, const Index, const Index, const Index, const Index, const int, const TIn*, const FeatureScalers&, TOut*);

OPENNN_INSTANTIATE_FLOAT_BF16_2(INSTANTIATE)
#undef INSTANTIATE
