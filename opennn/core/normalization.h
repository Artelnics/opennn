// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/core/tensor_types.h"

namespace opennn
{

enum class NormalizationMethod { LayerNorm, RMS };

// Row-wise normalization of the input's last dimension, on the input's device.
// LayerNorm writes each row's mean and centres the row on it; RMS reads
// neither means nor beta. inverse_deviations receives each row's
// 1 / sqrt(variance + epsilon) and may be empty, except for LayerNorm on CUDA.
// The residual, LayerNorm only, is added to the input first, and sum, when not
// empty, keeps that total for the backward.
void normalization_forward(const TensorView& input, const TensorView& residual,
                           const TensorView& gamma, const TensorView& beta,
                           const TensorView& means, const TensorView& inverse_deviations,
                           const TensorView& sum, const TensorView& output,
                           float epsilon, NormalizationMethod method);

// The backward of normalization_forward from the statistics it stored, which
// must include the inverse deviations, and for LayerNorm the means. input is
// the rows it normalized: the sum when it added a residual. The input delta
// may be empty; residual_delta, when not empty, receives a copy of it.
// beta_gradient is LayerNorm only.
void normalization_backward(const TensorView& output_delta, const TensorView& input,
                            const TensorView& means, const TensorView& inverse_deviations,
                            const TensorView& gamma,
                            const TensorView& gamma_gradient, const TensorView& beta_gradient,
                            const TensorView& input_delta, const TensorView& residual_delta,
                            NormalizationMethod method);

void layer_normalization_forward(const TensorView& input, const TensorView& gamma, const TensorView& beta,
                                 TensorView& means, TensorView& inverse_deviations,
                                 TensorView& output, float epsilon);
void rms_normalization_forward(const TensorView& input, const TensorView& weight,
                               TensorView& inverse_rms, TensorView& output, float epsilon);

}
