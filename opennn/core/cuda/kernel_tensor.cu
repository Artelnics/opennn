// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/core/cuda/kernel_common.cuh"
#include "opennn/core/device_backend.h"
#include "opennn/core/cuda/kernel_tensor.cuh"
#include "opennn/core/cuda/kernel_space_to_depth.cuh"

// One thread waiting on the global timer, which counts nanoseconds whatever
// the clock does, so the hold lasts the same at any SM frequency.
__global__ void hold_stream_kernel(const unsigned long long nanoseconds)
{
    unsigned long long begin = 0;
    unsigned long long now = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(begin));
    do
    {
#if __CUDA_ARCH__ >= 700
        __nanosleep(1000);
#endif
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    } while (now - begin < nanoseconds);
}

void opennn::device::hold_stream(const DeviceStream stream, const unsigned long long nanoseconds)
{
    hold_stream_kernel<<<1, 1, 0, stream>>>(nanoseconds);
}

template<typename T>
__global__ void transpose_2d_kernel(const int total,
                                    const int rows,
                                    const int cols,
                                    const T* __restrict__ src,
                                    T* __restrict__ dst)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int r = idx / cols;
    const int c = idx - r * cols;
    dst[c * rows + r] = src[r * cols + c];
}

template<typename T>
void transpose_2d_cuda(const Index rows,
                       const Index cols,
                       const T* src,
                       T* dst)
{
    launch_elementwise(rows * cols, transpose_2d_kernel<T>, checked_int(rows), checked_int(cols), src, dst);
}

// Four sums a thread when every slice starts on a 16-byte boundary.
__global__ void sum_slices_kernel(const int n_vec, const int n, const int slices,
                                  const float* __restrict__ partials, float* __restrict__ out)
{
    const Index first = Index(blockIdx.x) * blockDim.x + threadIdx.x;
    const Index stride = Index(blockDim.x) * gridDim.x;

    for (Index i = first; i < n_vec; i += stride)
    {
        float4 sum = reinterpret_cast<const float4*>(partials)[i];
        for (int s = 1; s < slices; ++s)
        {
            const float4 part = reinterpret_cast<const float4*>(partials + size_t(s) * size_t(n))[i];
            sum.x += part.x; sum.y += part.y; sum.z += part.z; sum.w += part.w;
        }
        reinterpret_cast<float4*>(out)[i] = sum;
    }

    for (Index i = Index(n_vec) * 4 + first; i < n; i += stride)
    {
        float sum = partials[i];
        for (int s = 1; s < slices; ++s) sum += partials[size_t(s) * size_t(n) + size_t(i)];
        out[i] = sum;
    }
}

void sum_slices_cuda(const int slices, const Index n, const float* partials, float* out)
{
    const bool aligned = n % 4 == 0 && is_aligned<16>(partials) && is_aligned<16>(out);
    launch_vec_on<4>(opennn::device::get_compute_stream(), n, aligned, sum_slices_kernel, slices, partials, out);
}

__global__ void zero_floats_kernel(const int n_vec, const int n, float* __restrict__ data)
{
    const Index first = Index(blockIdx.x) * blockDim.x + threadIdx.x;
    const Index stride = Index(blockDim.x) * gridDim.x;
    for (Index i = first; i < n_vec; i += stride) reinterpret_cast<float4*>(data)[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (Index i = Index(n_vec) * 4 + first; i < n; i += stride) data[i] = 0.0f;
}

void zero_floats_cuda(const Index n, float* data)
{
    launch_vec_on<4>(opennn::device::get_compute_stream(), n, is_aligned<16>(data), zero_floats_kernel, data);
}

template<typename T>
__global__ void pad_channels_kernel(const int n,
                                    const int channels,
                                    const int padded,
                                    const T* __restrict__ input,
                                    T* __restrict__ output)
{
    const int index = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (index >= n) return;

    const int row = index / padded;
    const int channel = index - row * padded;

    if (channel < channels) output[index] = input[size_t(row) * size_t(channels) + size_t(channel)];
    else element_from_float(0.0f, output[index]);
}

template<typename T>
void pad_channels_cuda(const Index rows, const int channels, const int padded,
                       const T* input, T* output)
{
    launch_elementwise(rows * padded, pad_channels_kernel<T>, channels, padded, input, output);
}

template<typename T>
__global__ void space_to_depth_kernel(const int pixels, const SpaceToDepthGeometry g,
                                      const T* __restrict__ input, T* __restrict__ output)
{
    write_space_to_depth_pixels(pixels, g, [&](const Index pixel, const int channel) {
        return element_to_float(input[pixel * g.channels + channel]);
    }, output);
}

template<typename T>
void space_to_depth_cuda(const Index images, const Index height, const Index width, const int channels,
                         const Index pad_top, const Index pad_left,
                         const Index out_height, const Index out_width, const int out_channels,
                         const T* input, T* output)
{
    launch_space_to_depth(space_to_depth_kernel<T>, images, height, width, channels, pad_top, pad_left,
                          out_height, out_width, out_channels, input, output);
}

#define INSTANTIATE(T) \
    template void transpose_2d_cuda<T>(const Index, const Index, const T*, T*); \
    template void pad_channels_cuda<T>(const Index, const int, const int, const T*, T*); \
    template void space_to_depth_cuda<T>(const Index, const Index, const Index, const int, \
                                         const Index, const Index, const Index, const Index, const int, \
                                         const T*, T*);

OPENNN_INSTANTIATE_FLOAT_BF16(INSTANTIATE)
#undef INSTANTIATE

template void transpose_2d_cuda<int8_t>(const Index, const Index, const int8_t*, int8_t*);
