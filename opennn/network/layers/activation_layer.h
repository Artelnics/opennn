// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/network/layers/layer.h"

namespace opennn
{

class Activation final : public Layer
{
public:

    Activation(const Shape& = {},
               const string& = "ReLU",
               const string& = "activation_layer");

    Shape get_output_shape() const override { return input_shape; }
    ActivationFunction get_output_activation() const override { return activation_function; }

    void set(const Shape&, const string&, const string&);
    bool accepts_input_rank(Index rank) const override { return is_one_of(rank, 1, 2, 3); }

    // The derivative reads the input for GELU, GELUTanh and SiLU, the output
    // for the rest but Identity; the backward writes only its input delta.
    bool backward_uses_input(size_t) const noexcept override { return activation_needs_input(activation_function); }
    bool backward_uses_forward_output() const noexcept override
    {
        return activation_function != ActivationFunction::Identity && !activation_needs_input(activation_function);
    }
    bool preserves_output_delta_during_backward() const noexcept override { return true; }

    void forward_propagate(ForwardPropagation&, size_t, ForwardPropagationMode) override;
    void back_propagate(ForwardPropagation&, BackPropagation&, size_t) const override;

    void read_JSON_body(const Json*) override;
    void write_JSON_body(Json&) const override;

private:

    ActivationFunction activation_function = ActivationFunction::ReLU;
};

}
