// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#ifndef KERNEL_NORMALIZATION_CUH
#define KERNEL_NORMALIZATION_CUH

#ifdef OPENNN_HAS_CUDA

#include "opennn/core/cuda/kernel_prelude.cuh"

template<typename T>
void batchnorm_inference_cuda(const Index total, const Index channels,
                              const T* x, const T* residual,
                              const float* gamma, const float* beta,
                              const float* mean, const float* variance,
                              const float epsilon, const bool apply_relu, T* y);

Index batchnorm_partial_rows(const Index rows);

template<typename T>
void batchnorm_forward_fused_cuda(const Index rows, const Index channels,
                                  const T* x, const T* residual,
                                  const float* gamma, const float* beta,
                                  const float epsilon, const float momentum,
                                  T* y, float* mean, float* inv_var,
                                  float* running_mean, float* running_var,
                                  const bool relu, uint8_t* mask,
                                  float* partials);

template<typename T>
void batchnorm_backward_fused_cuda(const Index rows, const Index channels,
                                   const T* x, T* dy_dx, const T* y, const uint8_t* mask,
                                   const float* gamma, const float* beta_without_residual,
                                   const float* mean, const float* inv_var,
                                   T* dpre, float* dgamma, float* dbeta,
                                   float* partials);

void batchnorm_scale_shift_cuda(const Index channels,
                                const float* gamma, const float* beta,
                                const float* mean, const float* variance,
                                const float epsilon,
                                float* scale, float* shift, float* pairs = nullptr);

void batchnorm_scale_weights_cuda(const Index kernels, const Index kernel_size,
                                  const float* scale, __nv_bfloat16* weights);

template<typename T>
void add_cuda(const Index total, const T* a, const T* b, T* y);

// Normalizes N rows of D values: LayerNorm when means is given, RMSNorm when it
// is null (beta is then unused). R, when given, is added to X first, LayerNorm
// only, and sum, when given, keeps X + R for the backward. inv_vars receives
// each row's 1 / sqrt(variance + eps) and may be null for RMSNorm.
template<typename T>
void norm_forward_cuda(const int N, const int D, const T* X, const T* R, T* sum, T* Y,
                       float* means, float* inv_vars, const float* gamma, const float* beta, const float eps);

// The backward of norm_forward_cuda from the statistics it stored, with X the
// rows it normalized (X + R when it added a residual). dX may be null; dX2,
// when given, receives a second copy of dX. dBeta is LayerNorm only.
template<typename T>
void norm_backward_cuda(const int N, const int D, const T* dY, const T* X,
                        const float* means, const float* inv_vars, const float* gamma,
                        T* dX, T* dX2, float* dGamma, float* dBeta);

#endif

#endif
