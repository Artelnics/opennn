// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#ifndef KERNEL_OPTIMIZERS_CUH
#define KERNEL_OPTIMIZERS_CUH

#ifdef OPENNN_HAS_CUDA

#include "opennn/core/cuda/kernel_prelude.cuh"
#include "opennn/network/gradient_padding.h"

// The first moment is untyped here because its slot is FP32 or BF16 depending on
// OPENNN_ADAM_BF16_MOMENT; m_is_bf16 selects the instantiation, and the caller
// must have taken any per-slice offset in that same element type.
void adam_update_cuda(Index n, float* parameters, void* first_moment, bool bf16_moment, float* second_moment,
                      const float* gradients, __nv_bfloat16* mirror, float beta_1, float beta_2,
                      float effective_lr, float effective_eps, const float* device_rates,
                      opennn::GradientPadding padding);

void sgd_update_cuda(Index n, float* parameters, float* velocity, const float* gradients,
                     __nv_bfloat16* mirror, float learning_rate, const float* device_rate,
                     float momentum, bool nesterov, opennn::GradientPadding padding);

void set_scalar_device_cuda(float* dst, const float value, cudaStream_t stream = nullptr);

void adam_prepare_capturable_cuda(
    const float beta_1, const float beta_2,
    const float* learning_rate_device, const float epsilon,
    int* step_device, float* effective_lr_device, float* effective_eps_device,
    cudaStream_t stream = nullptr);

void clip_gradient_norm_cuda(const Index n, float* gradient, const float* squared_norm, const float max_norm, const float eps);
void sum_squared_norms_cuda(const Index n, const float* values, float* total);

#endif

#endif
