// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/network/layers/layer.h"

namespace opennn
{

class C2PSA final : public Layer
{
public:

    C2PSA(const Shape& = {}, const string& = "c2psa_layer");

    Shape get_output_shape() const override { return input_shape; }

    void set(const Shape&, const string&);
    bool accepts_input_rank(Index rank) const override { return is_one_of(rank, 3); }

    void apply_input_shape(const Shape& new_input_shape) override { set(new_input_shape, label); }

    vector<ParameterSlot> parameter_slots() override;
    void set_parameters_random() override { set_parameters_glorot(); }
    void set_parameters_glorot() override;

    void forward_propagate(ForwardPropagation&, size_t, ForwardPropagationMode) override;
    void back_propagate(ForwardPropagation&, BackPropagation&, size_t) const override;

    vector<TensorSpec> get_forward_specs(Index) const override;
    vector<TensorSpec> get_backward_specs(Index) const override;

    // The backward reads the intermediate slots, never the output.
    bool backward_uses_forward_output() const noexcept override { return false; }

private:

    enum Forward {Input, Split, Query, Key, AttentionWeights, Value, Concatenated, ForwardScratch, Output};
    enum Backward {OutputDelta, InputDelta, BackwardScratch};

    TensorView Wq, Wk, Wv, Wout;
    TensorView dWq, dWk, dWv, dWout;
};

}
