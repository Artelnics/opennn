// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include <cfloat>

#include "opennn/core/cuda/kernel_common.cuh"
#include "opennn/network/layers/kernel_scaling.cuh"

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
__device__ __forceinline__ float scaled_value(const float x, const int f,
                                              const float* __restrict__ minimums,
                                              const float* __restrict__ maximums,
                                              const float* __restrict__ means,
                                              const float* __restrict__ stds,
                                              const float* __restrict__ scalers,
                                              const float min_range, const float max_range)
{
    switch (static_cast<int>(scalers[f]))
    {
    case 1:
        if constexpr (Inverse)
            return (max_range - min_range < FLT_EPSILON)
                ? minimums[f]
                : (x - min_range) / (max_range - min_range)
                    * (maximums[f] - minimums[f]) + minimums[f];
        else
        {
            const float range = maximums[f] - minimums[f];
            return (range < FLT_EPSILON) ? 0.0f
                 : (x - minimums[f]) / range * (max_range - min_range) + min_range;
        }
    case 2:
        if constexpr (Inverse)
            return means[f] + x * stds[f];
        else
            return (stds[f] > FLT_EPSILON) ? (x - means[f]) / stds[f] : 0.0f;
    case 3:
        if constexpr (Inverse)
            return (stds[f] > FLT_EPSILON) ? x * stds[f] : means[f];
        else
            return (stds[f] > FLT_EPSILON) ? x / stds[f] : 0.0f;
    case 4:
        if constexpr (Inverse)
            return expf(x);
        else
            return logf(fmaxf(x, FLT_EPSILON));
    case 5:
        if constexpr (Inverse)
            return x * 255.0f;
        else
            return x / 255.0f;
    default:
        return x;
    }
}

template<typename TIn, typename TOut, bool Inverse>
__global__ void scale_kernel(const int n, const int features,
                             const TIn* __restrict__ input,
                             const float* __restrict__ minimums,
                             const float* __restrict__ maximums,
                             const float* __restrict__ means,
                             const float* __restrict__ stds,
                             const float* __restrict__ scalers,
                             const float min_range, const float max_range,
                             TOut* __restrict__ output)
{
    for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += Index(blockDim.x) * gridDim.x)
        output[i] = static_cast<TOut>(scaled_value<Inverse>(static_cast<float>(input[i]), int(i % features),
                                                            minimums, maximums, means, stds, scalers,
                                                            min_range, max_range));
}

// One thread per row: the row's channels, which are its features, scaled and
// followed by zeros up to `widened`, a row of four stored as one vector.
template<typename TIn, typename TOut, bool Inverse>
__global__ void scale_widened_kernel(const int rows, const int channels, const int widened,
                                     const TIn* __restrict__ input,
                                     const float* __restrict__ minimums,
                                     const float* __restrict__ maximums,
                                     const float* __restrict__ means,
                                     const float* __restrict__ stds,
                                     const float* __restrict__ scalers,
                                     const float min_range, const float max_range,
                                     TOut* __restrict__ output)
{
    const auto value = [&](const Index row, const int c)
    {
        return c < channels
            ? static_cast<TOut>(scaled_value<Inverse>(static_cast<float>(input[row * channels + c]), c,
                                                      minimums, maximums, means, stds, scalers,
                                                      min_range, max_range))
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

template<typename TIn, typename TOut>
void scale_cuda(const Index n, const int features,
                const TIn* input,
                const float* minimums, const float* maximums,
                const float* means, const float* stds,
                const float* scalers,
                const float min_range, const float max_range,
                TOut* output,
                const bool inverse)
{
    if (inverse)
        launch_elementwise_strided(n, scale_kernel<TIn, TOut, true>, features,
                                   input, minimums, maximums, means, stds, scalers,
                                   min_range, max_range, output);
    else
        launch_elementwise_strided(n, scale_kernel<TIn, TOut, false>, features,
                                   input, minimums, maximums, means, stds, scalers,
                                   min_range, max_range, output);
}

template<typename TIn, typename TOut>
void scale_widened_cuda(const Index rows, const int channels, const int widened,
                        const TIn* input,
                        const float* minimums, const float* maximums,
                        const float* means, const float* stds,
                        const float* scalers,
                        const float min_range, const float max_range,
                        TOut* output,
                        const bool inverse)
{
    if (inverse)
        launch_elementwise_strided(rows, scale_widened_kernel<TIn, TOut, true>, channels, widened,
                                   input, minimums, maximums, means, stds, scalers,
                                   min_range, max_range, output);
    else
        launch_elementwise_strided(rows, scale_widened_kernel<TIn, TOut, false>, channels, widened,
                                   input, minimums, maximums, means, stds, scalers,
                                   min_range, max_range, output);
}

#define INSTANTIATE(TIn, TOut) \
    template void clamping_cuda<TIn, TOut>(const Index, const int, const TIn*, const float*, const float*, TOut*); \
    template void scale_cuda<TIn, TOut>(const Index, const int, const TIn*, const float*, const float*, const float*, const float*, const float*, float, float, TOut*, bool); \
    template void scale_widened_cuda<TIn, TOut>(const Index, const int, const int, const TIn*, const float*, const float*, const float*, const float*, const float*, float, float, TOut*, bool);

OPENNN_INSTANTIATE_FLOAT_BF16_2(INSTANTIATE)
#undef INSTANTIATE
