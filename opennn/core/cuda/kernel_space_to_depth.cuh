// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#ifndef KERNEL_SPACE_TO_DEPTH_CUH
#define KERNEL_SPACE_TO_DEPTH_CUH

#ifdef OPENNN_HAS_CUDA

#include "opennn/core/cuda/kernel_common.cuh"

// The input and output shapes of space_to_depth_cuda (kernel_tensor.cuh).
struct SpaceToDepthGeometry
{
    int height, width, channels;
    int pad_top, pad_left;
    int out_height, out_width, out_channels;
};

// A thread's output pixels of space_to_depth_cuda, written four values at a
// time; load(input_pixel, channel) reads the input as a float.
template<typename T, typename Load>
__device__ __forceinline__ void write_space_to_depth_pixels(const int pixels, const SpaceToDepthGeometry& g,
                                                            const Load& load, T* __restrict__ output)
{
    for (const Index pixel : grid_stride(pixels))
    {
        const Index image = pixel / (Index(g.out_height) * g.out_width);
        const int position = int(pixel - image * g.out_height * g.out_width);
        const int row = position / g.out_width;
        const int column = position - row * g.out_width;

        for (int first = 0; first < g.out_channels; first += 4)
        {
            float values[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k)
            {
                const int value = first + k;
                const int block = value / g.channels;
                const int y = 2 * row + block / 2 - g.pad_top;
                const int x = 2 * column + block % 2 - g.pad_left;
                values[k] = block < 4 && y >= 0 && y < g.height && x >= 0 && x < g.width
                    ? load((image * g.height + y) * g.width + x, value - block * g.channels)
                    : 0.0f;
            }
            VecIO<T, 4>::store_float(output + pixel * g.out_channels + first, values);
        }
    }
}

// kernel(pixels, geometry, args...) over the images' output pixels, after the
// check every space-to-depth layout needs.
template<typename K, typename... Args>
static void launch_space_to_depth(K kernel, const Index images, const Index height, const Index width,
                                  const int channels, const Index pad_top, const Index pad_left,
                                  const Index out_height, const Index out_width, const int out_channels,
                                  Args... args)
{
    checked_host_condition(out_channels % 4 != 0 || out_channels < 4 * channels,
                           "space-to-depth needs a multiple of four output channels, at least four times the input's.");
    const SpaceToDepthGeometry geometry{checked_int(height), checked_int(width), channels,
                                        checked_int(pad_top), checked_int(pad_left),
                                        checked_int(out_height), checked_int(out_width), out_channels};
    launch_elementwise_strided(images * out_height * out_width, kernel, geometry, args...);
}

#endif

#endif
