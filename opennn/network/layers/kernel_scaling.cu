// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/core/scaling_math.h"

#include "opennn/core/cuda/kernel_common.cuh"
#include "opennn/network/layers/kernel_scaling.cuh"
#include "opennn/core/cuda/kernel_space_to_depth.cuh"

template<bool Inverse>
__device__ static __forceinline__ float transformed_value(const float x, const int f, const FeatureScalers& s)
{
    const auto method = static_cast<opennn::ScalerMethod>(static_cast<int>(__ldg(s.scalers + f)));
    return opennn::scaling_detail::transform<Inverse>(x, method, __ldg(s.minimums + f), __ldg(s.maximums + f),
                                                       __ldg(s.means + f), __ldg(s.standard_deviations + f),
                                                       s.min_range, s.max_range);
}

// One value of feature f through its scaler: the code in scalers[f]. The direction is one
// flag of the launch, so every thread takes the same branch.
__device__ static __forceinline__ float scaled_value(const float x, const int f, const FeatureScalers& s)
{
    return s.inverse ? transformed_value<true>(x, f, s) : transformed_value<false>(x, f, s);
}

template<typename TIn, typename TOut>
__global__ void scale_kernel(const int n, const int features, const TIn* __restrict__ input,
                             const FeatureScalers scalers, TOut* __restrict__ output)
{
    for (const Index i : grid_stride(n))
        output[i] = static_cast<TOut>(scaled_value(static_cast<float>(input[i]), int(i) % features, scalers));
}

// One thread per row: the row's channels, which are its features, scaled and
// followed by zeros up to `widened`, a row of four stored as one vector.
template<typename TIn, typename TOut>
__global__ void scale_widened_kernel(const int rows, const int channels, const int widened,
                                     const TIn* __restrict__ input, const FeatureScalers scalers,
                                     TOut* __restrict__ output)
{
    const auto value = [&](const Index row, const int c)
    {
        return c < channels
            ? static_cast<TOut>(scaled_value(static_cast<float>(input[row * channels + c]), c, scalers))
            : static_cast<TOut>(0.0f);
    };

    for (const Index row : grid_stride(rows))
    {
        if (widened == 4)
        {
            TOut quad[4];
            for (int c = 0; c < 4; ++c) quad[c] = value(row, c);
            VecIO<TOut, 4>::store(output + row * 4, quad);
        }
        else
            for (int c = 0; c < widened; ++c) output[row * widened + c] = value(row, c);
    }
}

// One thread per output pixel of space_to_depth_cuda's layout, its input
// channels scaled.
template<typename TIn, typename TOut>
__global__ void scale_space_to_depth_kernel(const int pixels, const SpaceToDepthGeometry g,
                                            const TIn* __restrict__ input, const FeatureScalers scalers,
                                            TOut* __restrict__ output)
{
    write_space_to_depth_pixels(pixels, g, [&](const Index pixel, const int channel) {
        return scaled_value(static_cast<float>(input[pixel * g.channels + channel]), channel, scalers);
    }, output);
}

template<typename TIn, typename TOut>
void scale_cuda(const Index n, const int features, const TIn* input, const FeatureScalers& scalers, TOut* output)
{
    launch_elementwise_strided(n, scale_kernel<TIn, TOut>, features, input, scalers, output);
}

template<typename TIn, typename TOut>
void scale_widened_cuda(const Index rows, const int channels, const int widened,
                        const TIn* input, const FeatureScalers& scalers, TOut* output)
{
    launch_elementwise_strided(rows, scale_widened_kernel<TIn, TOut>, channels, widened, input, scalers, output);
}

template<typename TIn, typename TOut>
void scale_space_to_depth_cuda(const Index images, const Index height, const Index width, const int channels,
                               const Index pad_top, const Index pad_left,
                               const Index out_height, const Index out_width, const int out_channels,
                               const TIn* input, const FeatureScalers& scalers, TOut* output)
{
    launch_space_to_depth(scale_space_to_depth_kernel<TIn, TOut>, images, height, width, channels,
                          pad_top, pad_left, out_height, out_width, out_channels, input, scalers, output);
}

#define INSTANTIATE(TIn, TOut) \
    template void scale_cuda<TIn, TOut>(const Index, const int, const TIn*, const FeatureScalers&, TOut*); \
    template void scale_widened_cuda<TIn, TOut>(const Index, const int, const int, const TIn*, const FeatureScalers&, TOut*); \
    template void scale_space_to_depth_cuda<TIn, TOut>(const Index, const Index, const Index, const int, const Index, const Index, const Index, const Index, const int, const TIn*, const FeatureScalers&, TOut*);

OPENNN_INSTANTIATE_FLOAT_BF16_2(INSTANTIATE)
#undef INSTANTIATE
