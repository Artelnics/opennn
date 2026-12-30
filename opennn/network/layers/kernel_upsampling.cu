// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/core/cuda/kernel_common.cuh"
#include "opennn/network/layers/kernel_upsampling.cuh"

// An element is one float, or four consecutive channels as a float4. Every
// index fits in an int: the launchers check the output's extent, the larger
// of the two tensors.

static __device__ __forceinline__ void accumulate(float& sum, const float value) { sum += value; }

static __device__ __forceinline__ void accumulate(float4& sum, const float4 value)
{
    sum.x += value.x;
    sum.y += value.y;
    sum.z += value.z;
    sum.w += value.w;
}

template<typename V>
__global__ void upsampling_forward_kernel(
    const int n,
    const V* __restrict__ src,
    V* __restrict__ dst,
    const int in_h, const int in_w,
    const int channels, const int dst_channels, const int scale)
{
    const int out_w = in_w * scale;
    const int out_h = in_h * scale;

    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
    {
        const int c = i % channels;
        const int pixel = i / channels;
        const int ow = pixel % out_w;
        const int rest = pixel / out_w;
        const int oh = rest % out_h;
        const int b = rest / out_h;

        dst[pixel * dst_channels + c] = src[((b * in_h + oh / scale) * in_w + ow / scale) * channels + c];
    }
}

template<typename V>
__global__ void upsampling_backward_kernel(
    const int n,
    const V* __restrict__ out_delta,
    V* __restrict__ in_delta,
    const int in_w,
    const int channels, const int scale)
{
    const int out_w = in_w * scale;

    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
    {
        const int c = i % channels;
        const int pixel = i / channels;
        const int iw = pixel % in_w;

        // pixel / in_w counts the input rows of all images, b * in_h + ih,
        // so its first output row is that count times the scale.
        const int first_row = (pixel / in_w) * scale;
        const int first_col = iw * scale;

        V sum{};
        for (int u = 0; u < scale; ++u)
        {
            const int row_start = ((first_row + u) * out_w + first_col) * channels + c;
            for (int v = 0; v < scale; ++v)
                accumulate(sum, out_delta[row_start + v * channels]);
        }

        in_delta[i] = sum;
    }
}

// Four channels per element when the pixels of both tensors split into whole
// float4s and both tensors start on a 16-byte boundary, one otherwise.
template<typename Launch>
static void by_vector_width(const bool whole_float4s, const float* a, const float* b, Launch&& launch)
{
    if (whole_float4s && are_aligned<16>(a, b)) launch.template operator()<float4>();
    else                                        launch.template operator()<float>();
}

void upsampling_forward_cuda(const int batch, const int in_h, const int in_w, const int channels, const int scale,
                             const float* src, float* dst, const int dst_channels)
{
    const Index pixels = Index(batch) * in_h * scale * in_w * scale;
    by_vector_width(channels % 4 == 0 && dst_channels % 4 == 0, src, dst, [&]<typename V>()
    {
        constexpr int lanes = int(sizeof(V) / sizeof(float));
        checked_int(pixels * dst_channels / lanes);
        launch_elementwise_strided(pixels * channels / lanes, upsampling_forward_kernel<V>,
                                   reinterpret_cast<const V*>(src), reinterpret_cast<V*>(dst),
                                   in_h, in_w, channels / lanes, dst_channels / lanes, scale);
    });
}

void upsampling_backward_cuda(const int batch, const int in_h, const int in_w, const int channels, const int scale,
                              const float* out_delta, float* in_delta)
{
    checked_int(Index(batch) * in_h * scale * in_w * scale * channels);
    const Index elements = Index(batch) * in_h * in_w * channels;
    by_vector_width(channels % 4 == 0, out_delta, in_delta, [&]<typename V>()
    {
        constexpr int lanes = int(sizeof(V) / sizeof(float));
        launch_elementwise_strided(elements / lanes, upsampling_backward_kernel<V>,
                                   reinterpret_cast<const V*>(out_delta), reinterpret_cast<V*>(in_delta),
                                   in_w, channels / lanes, scale);
    });
}
