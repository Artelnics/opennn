// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#ifndef KERNEL_SPACE_TO_DEPTH_CUH
#define KERNEL_SPACE_TO_DEPTH_CUH

#ifdef OPENNN_HAS_CUDA

#include "opennn/core/cuda/kernel_common.cuh"

// One pixel of space_to_depth_cuda's output (kernel_tensor.cuh), written four
// values at a time; load(input_pixel, channel) reads the input as a float.
template<typename T, typename Load>
__device__ __forceinline__ void write_space_to_depth_pixel(const Index pixel,
                                                           const int height, const int width, const int channels,
                                                           const int pad_top, const int pad_left,
                                                           const int out_height, const int out_width,
                                                           const int out_channels,
                                                           const Load& load, T* __restrict__ output)
{
    const Index image = pixel / (Index(out_height) * out_width);
    const int position = int(pixel - image * out_height * out_width);
    const int row = position / out_width;
    const int column = position - row * out_width;

    for (int first = 0; first < out_channels; first += 4)
    {
        float values[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k)
        {
            const int value = first + k;
            const int block = value / channels;
            const int y = 2 * row + block / 2 - pad_top;
            const int x = 2 * column + block % 2 - pad_left;
            values[k] = block < 4 && y >= 0 && y < height && x >= 0 && x < width
                ? load((image * height + y) * width + x, value - block * channels)
                : 0.0f;
        }
        VecIO<T, 4>::store_float(output + pixel * out_channels + first, values);
    }
}

#endif

#endif
