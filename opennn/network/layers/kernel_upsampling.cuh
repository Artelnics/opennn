// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#ifndef KERNEL_UPSAMPLING_CUH
#define KERNEL_UPSAMPLING_CUH

#ifdef OPENNN_HAS_CUDA

#include "opennn/core/cuda/kernel_prelude.cuh"

// dst holds dst_channels values per output pixel, the upsampled ones first.
void upsampling_forward_cuda(int batch, int in_h, int in_w, int channels, int scale,
                             const float* src, float* dst, int dst_channels);
void upsampling_backward_cuda(int batch, int in_h, int in_w, int channels, int scale,
                              const float* out_delta, float* in_delta);

#endif

#endif
