// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/core/tensor_types.h"

namespace opennn
{

void mean_squared_error(const TensorView&, const TensorView&, float&, float*);
void mean_squared_error_gradient(const TensorView&, const TensorView&, const TensorView&);

void mean_absolute_error(const TensorView&, const TensorView&, float&, float*);
void mean_absolute_error_gradient(const TensorView&, const TensorView&, const TensorView&);

void normalized_squared_error(const TensorView&, const TensorView&, float, float&, float*);
void normalized_squared_error_gradient(const TensorView&, const TensorView&, float, const TensorView&);

void weighted_squared_error(const TensorView&, const TensorView&, float, float, float&, float*);
void weighted_squared_error_gradient(const TensorView&, const TensorView&, float, float, float, const TensorView&);

void binary_cross_entropy(const TensorView&, const TensorView&, float&, float*);
void binary_cross_entropy_logits(const TensorView&, const TensorView&, float&, float*);
void binary_cross_entropy_logits_gradient(const TensorView&, const TensorView&, const TensorView&);
void categorical_cross_entropy(const TensorView&, const TensorView&, float&, float*);
void cross_entropy(const TensorView&, const TensorView&, float&, float*, bool);
void cross_entropy_gradient(const TensorView&, const TensorView&, const TensorView&, bool);

void weighted_cross_entropy(const TensorView&, const TensorView&, const TensorView&, float&, float*);
void weighted_cross_entropy_gradient(const TensorView&, const TensorView&, const TensorView&, const TensorView&);

void minkowski_error(const TensorView&, const TensorView&, float, float&, float*);
void minkowski_error_gradient(const TensorView&, const TensorView&, float, const TensorView&, bool on_gpu = false);

void cross_entropy_3d(const TensorView&, const TensorView&, float&, Index&, Index&,
                      float* reduction_device = nullptr);
void cross_entropy_3d_gradient(const TensorView&, const TensorView&, const TensorView&, Index);
void cross_entropy_3d_gradient_device_count(const TensorView&, const TensorView&, const TensorView&, const float*);

// Batch evaluation returns the error on the host or adds it to error_sum on CUDA.
// Supplying a delta requests the gradient in the same pass where supported.
float mean_squared_error_batch(const TensorView&, const TensorView&, const TensorView* delta,
                               float* workspace, float* error_sum);
float mean_absolute_error_batch(const TensorView&, const TensorView&, const TensorView* delta,
                                float* workspace, float* error_sum);
float normalized_squared_error_batch(const TensorView&, const TensorView&, float normalization, float batch_scale,
                                     const TensorView* delta, float* workspace, float* error_sum);
float weighted_squared_error_batch(const TensorView&, const TensorView&, float positive, float negative, float coefficient,
                                   const TensorView* delta, float* workspace, float* error_sum);
float binary_cross_entropy_logits_batch(const TensorView&, const TensorView&, const TensorView* delta,
                                        float* workspace, float* error_sum);
float cross_entropy_batch(const TensorView&, const TensorView&, bool binary, const TensorView& class_weights,
                          const TensorView* delta, float* workspace, float* error_sum);
#ifdef OPENNN_HAS_CUDA
void cross_entropy_3d_device(const TensorView&, const TensorView&, const TensorView* delta, float* workspace,
                              float* error_sum, float* accuracy_sum, double* token_sums);
#endif
float cross_entropy_3d_batch(const TensorView&, const TensorView&, Index& active_tokens, float& accuracy,
                             const TensorView* delta, float* workspace, float* error_sum, float* accuracy_sum);
float minkowski_error_batch(const TensorView&, const TensorView&, float power, const TensorView* delta,
                            float* workspace, float* error_sum);

void l1_regularization(const TensorView&, float, float&);
void l1_regularization_gradient(const TensorView&, float, const TensorView&);

void l2_regularization(const TensorView&, float, float&);
void l2_regularization_gradient(const TensorView&, float, const TensorView&);

}
