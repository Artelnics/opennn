// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/core/cuda/kernel_common.cuh"
#include "opennn/network/layers/kernel_concat.cuh"

// Element i is column i % width of row i / width, width being the slices'
// channels together, in slice order. Every index fits in an int: the launcher
// checks the combined tensor's element count.
template<bool Join>
static __global__ void concat_slices_kernel(
    const int n,
    const ConcatSlices slices,
    const int width,
    const int total_channels,
    float* __restrict__ combined)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
    {
        const int row = i / width;
        int column = i - row * width;
        int slice = 0;
        while (column >= slices.channels[slice]) column -= slices.channels[slice++];

        float* const part = slices.data[slice] + row * slices.channels[slice] + column;
        float* const whole = combined + row * total_channels + slices.offset[slice] + column;
        if constexpr (Join) *whole = *part;
        else                *part = *whole;
    }
}

template<bool Join>
void concat_slices_cuda(const Index rows, const int total_channels, const ConcatSlices& slices, float* combined)
{
    checked_int(rows * total_channels);

    int width = 0;
    for (int i = 0; i < slices.count; ++i) width += slices.channels[i];

    launch_elementwise_strided(rows * width, concat_slices_kernel<Join>,
                               slices, width, total_channels, combined);
}

template void concat_slices_cuda<true>(Index, int, const ConcatSlices&, float*);
template void concat_slices_cuda<false>(Index, int, const ConcatSlices&, float*);
