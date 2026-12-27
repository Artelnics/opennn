// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/network/operators/operator.h"

namespace opennn
{

class CombinationOperator : public Operator
{
public:
    Index input_features  = 0;
    Index output_features = 0;

    ActivationFunction fused_activation = ActivationFunction::Identity;

    bool  use_bias        = true;

    bool  accumulate_input_delta = false;

    bool  folds_input_delta_addend = false;

    bool  tied_transposed = false;

    bool  transposed_inference_preferred = false;
    bool  transposed_inference_active    = false;

    bool fuse_input_relu = false;
    Index input_relu_source_layer = -1;
    const CombinationOperator* input_relu_source = nullptr;

    // drelu_fused_by_layer value of a ReLU layer whose consumer applied the
    // derivative and also reduced the layer's bias gradient.
    static constexpr uint8_t relu_and_bias_fused_by_consumer = 2;

    // drelu_fused_by_layer value of a ReLU layer that wrote its own ReLU
    // bitmask in this forward pass, for its own backward to read.
    static constexpr uint8_t relu_mask_for_own_backward = 3;

    // This layer's own ReLU backward and bias reduction run in back_propagate
    // on CUDA; the layer's activation operator skips them there.
    bool fuse_relu_backward = false;

    bool emit_relu_mask = false;
    bool own_relu_mask = false;
    mutable bool relu_mask_fusion_disabled = false;
    optional<size_t> relu_mask_slot;
    const CombinationOperator* drelu_source = nullptr;
    Index drelu_source_layer = -1;

    TensorView weights;
    TensorView bias;
    TensorView weight_scale;

    TensorView weight_gradient;
    TensorView bias_gradient;

    void set(Index, Index, Type new_compute_dtype = Type::FP32);

    vector<ParameterSlot> parameter_slots() override;

    bool owns_initializable_weights() const noexcept
    {
        return !weights.empty() && !tied_transposed;
    }

    void set_parameters_random() override;
    void set_parameters_glorot() override;
    void set_parameters_pytorch() override;

    void forward_propagate(ForwardPropagation&, size_t, ForwardPropagationMode) override;
    void back_propagate(ForwardPropagation&, BackPropagation&, size_t) const override;

private:

    void forward_transposed_weights(ForwardPropagation&, size_t) const;
    bool forward_with_relu_mask(ForwardPropagation&, size_t, ForwardPropagationMode);
    const TensorView& apply_own_relu_backward(ForwardPropagation&, size_t, TensorView&) const;
};

}
