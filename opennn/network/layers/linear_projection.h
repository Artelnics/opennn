// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/network/layers/parameter_slot.h"
#include "opennn/core/tensor_operations.h"

namespace opennn
{

// Weights and deployment layout shared by Dense and attention projections.
struct LinearProjection
{
    Type compute_dtype = Type::FP32;
    Type weights_dtype = Type::FP32;
    Index input_features  = 0;
    Index output_features = 0;

    ActivationFunction fused_activation = ActivationFunction::Identity;

    bool  use_bias        = true;

    bool  tied_transposed = false;

    bool  transposed_inference_preferred = false;
    bool  transposed_inference_active    = false;

    TensorView weights;
    TensorView bias;
    TensorView weight_scale;

    TensorView weight_gradient;
    TensorView bias_gradient;

    void set(Index, Index, Type new_compute_dtype = Type::FP32, Type new_weights_dtype = Type::FP32);

    vector<ParameterSlot> parameter_slots();

    bool owns_initializable_weights() const noexcept
    {
        return !weights.empty() && !tied_transposed;
    }

    // With an activation destination, return true if the projection wrote it.
    // Otherwise the caller gets the plain product. GELU also keeps the product
    // for backward, while ReLU can write its training mask.
    bool forward(const TensorView& input, TensorView& product, TensorView* activated = nullptr,
                 TensorView* relu_mask = nullptr) const;

    // A frozen projection propagates only the input delta. A fused derivative
    // can already have reduced the bias, in which case db is empty.
    void backward(const TensorView& delta, const TensorView& input, TensorView& input_delta,
                  const TensorView& db, bool trainable, bool accumulate = false,
                  const LinearBackwardOptions& options = {}) const;

    void set_parameters_random();
    void set_parameters_glorot();
    void set_parameters_pytorch();
};

}
