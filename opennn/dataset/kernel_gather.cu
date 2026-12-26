// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/core/cuda/kernel_common.cuh"
#include "opennn/dataset/kernel_gather.cuh"

#include "opennn/core/image_transform.h"

#include <stdexcept>

namespace
{

struct ImageAffine
{
    float scale[4], offset[4];

    __device__ float apply(int c, float x) const
    {
        return __fadd_rn(__fmul_rn(x, scale[c]), offset[c]);
    }
};

struct PackedTransforms
{
    opennn::ImageChannelScale channel[4];
    __device__ float apply(int c, float x) const { return channel[c].apply(x); }
};

template<typename T, typename Transform>
__global__ void unpack_image_pixels_kernel(const uint8_t* input, T* output,
                                           int count, int channels, Transform transform)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) output[i] = static_cast<T>(transform.apply(i % channels, float(input[i])));
}

template<typename MakeTransform>
void unpack_image_pixels(const uint8_t* input, void* output, bool bf16, Index count,
                         int channels, cudaStream_t stream, MakeTransform make_transform)
{
    if (count == 0) return;
    if (channels < 1 || channels > 4)
        throw std::invalid_argument("Packed image input requires one to four channels.");
    const auto transform = make_transform();
    const int n = checked_int(count);
    dispatch_float_bf16(bf16, [&]<typename T>()
    {
        OPENNN_CUDA_LAUNCH(unpack_image_pixels_kernel<T>
            <<<(n + block_size - 1) / block_size, block_size, 0, stream>>>(
                input, static_cast<T*>(output), n, channels, transform));
    });
}

}

void unpack_image_pixels_cuda(const uint8_t* input, void* output, bool bf16, Index count,
                              int channels, const float* scale, const float* offset, cudaStream_t stream)
{
    unpack_image_pixels(input, output, bf16, count, channels, stream, [&]
    {
        ImageAffine affine{};
        std::copy_n(scale, channels, affine.scale);
        std::copy_n(offset, channels, affine.offset);
        return affine;
    });
}

void unpack_image_pixels_cuda(const uint8_t* input, void* output, bool bf16, Index count,
                              int channels, const opennn::ImageChannelScale* transforms, cudaStream_t stream)
{
    unpack_image_pixels(input, output, bf16, count, channels, stream, [&]
    {
        PackedTransforms packed{};
        std::copy_n(transforms, channels, packed.channel);
        return packed;
    });
}

// Per sample s: `steps` rows from starts[s] + row_offset, `features` contiguous
// columns from col_offset each, step-major unless feature_major. Rows past the
// last matrix row are zero. A plain row gather (Window false) is one step at
// offset zero, the copy that resident training runs every step.
template<typename TDst, bool Window>
__global__ void gather_window_kernel(const float* __restrict__ matrix,
                                     const int* __restrict__ starts,
                                     TDst* __restrict__ out,
                                     const int samples,
                                     const int steps,
                                     const int features,
                                     const int matrix_cols,
                                     const int matrix_rows,
                                     const int col_offset,
                                     const int row_offset,
                                     const bool feature_major)
{
    const int s = blockIdx.x * blockDim.y + threadIdx.y;

    if (s >= samples) return;

    const int width = steps * features;
    TDst* __restrict__ dst = out + size_t(s) * width;

    if constexpr (!Window)
    {
        const float* __restrict__ src = matrix + size_t(starts[s]) * matrix_cols + col_offset;
        for (int j = threadIdx.x; j < width; j += blockDim.x)
            dst[j] = static_cast<TDst>(src[j]);
    }
    else
    {
        const long long first = (long long)starts[s] + row_offset;
        for (int j = threadIdx.x; j < width; j += blockDim.x)
        {
            const int step = feature_major ? j % steps : j / features;
            const int feature = feature_major ? j / steps : j % features;
            const long long row = first + step;
            dst[j] = static_cast<TDst>(row < matrix_rows
                ? matrix[size_t(row) * matrix_cols + col_offset + feature]
                : 0.0f);
        }
    }
}

void gather_window_cuda(const float* matrix, const Index matrix_rows, const Index matrix_cols,
                        const int* starts, const Index samples, const Index features,
                        const Index col_offset, const Index row_offset, const Index steps,
                        const bool feature_major, void* out, const bool out_bf16, cudaStream_t stream)
{
    const int width = checked_int(steps * features);
    if (samples == 0 || width == 0) return;

    // Up to a block per sample: narrow rows share a block, wide ones get one each.
    constexpr int block_threads = 256;
    int col_threads = 1;
    while (col_threads < width && col_threads < block_threads) col_threads *= 2;
    const int rows_per_block = block_threads / col_threads;
    const int rows = checked_int(samples);
    const int blocks = (rows + rows_per_block - 1) / rows_per_block;

    dispatch_float_bf16(out_bf16, [&]<typename TDst>()
    {
        const auto launch = [&](auto kernel)
        {
            OPENNN_CUDA_LAUNCH(kernel<<<blocks, dim3(col_threads, rows_per_block), 0, stream>>>(
                matrix, starts, static_cast<TDst*>(out), rows, checked_int(steps), checked_int(features),
                checked_int(matrix_cols), checked_int(matrix_rows), checked_int(col_offset),
                checked_int(row_offset), feature_major));
        };
        if (steps > 1 || row_offset > 0) launch(gather_window_kernel<TDst, true>);
        else                             launch(gather_window_kernel<TDst, false>);
    });
}
