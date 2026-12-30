// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#ifndef KERNEL_CONCAT_CUH
#define KERNEL_CONCAT_CUH

#ifdef OPENNN_HAS_CUDA

#include "opennn/core/cuda/kernel_prelude.cuh"

// The slices of a row-major tensor that one launch copies: every row of slice
// i holds channels [offset[i], offset[i] + channels[i]) of the same row of
// the combined tensor. The arrays travel by value as a kernel argument.
struct ConcatSlices
{
    static constexpr int capacity = 8;

    float* data[capacity] = {};
    int channels[capacity] = {};
    int offset[capacity] = {};
    int count = 0;
};

// Join copies the slices into combined, which has total_channels columns;
// otherwise combined is copied out into the slices.
template<bool Join>
void concat_slices_cuda(Index rows, int total_channels, const ConcatSlices& slices, float* combined);

#endif

#endif
