// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#ifndef KERNEL_GATHER_CUH
#define KERNEL_GATHER_CUH

#ifdef OPENNN_HAS_CUDA

#include "opennn/core/cuda/kernel_prelude.cuh"

namespace opennn { struct ImageChannelScale; }

void unpack_image_pixels_cuda(const uint8_t*, void*, bool output_bf16, Index count, int channels,
                              const opennn::ImageChannelScale*, cudaStream_t);

void unpack_image_pixels_cuda(const uint8_t* input, void* output, bool output_bf16,
                               Index count, int channels, const float* scale,
                               const float* offset, cudaStream_t stream);

// Each of `samples` outputs holds `steps` rows from its start row plus
// row_offset, `features` contiguous columns from col_offset, step-major unless
// feature_major; rows past the end of the matrix are zero.
void gather_window_cuda(const float* matrix, Index matrix_rows, Index matrix_cols,
                        const int* starts, Index samples, Index features,
                        Index col_offset, Index row_offset, Index steps,
                        bool feature_major, void* out, bool out_bf16, cudaStream_t stream);

#endif

#endif
