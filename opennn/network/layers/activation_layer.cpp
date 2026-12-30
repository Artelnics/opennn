// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/network/layers/activation_layer.h"
#include "opennn/core/json.h"
#include "opennn/network/layers/layer_registry.h"

namespace opennn
{

Activation::Activation(const Shape& new_input_shape,
                       const string& new_activation,
                       const string& new_name)
    : Layer(LayerType::Activation)
{
    set(new_input_shape, new_activation, new_name);
}

void Activation::set(const Shape& new_input_shape,
                     const string& new_activation,
                     const string& new_label)
{
    set_input_shape(new_input_shape);
    activation_function = activation_function_from_string(new_activation);
    set_label(new_label);
}

void Activation::forward_propagate(ForwardPropagation& fp, size_t layer, ForwardPropagationMode)
{
    activation_forward(fp.inputs[layer][Input], fp.slots[layer][Output], activation_function);
}

void Activation::back_propagate(ForwardPropagation& fp, BackPropagation& bp, size_t layer) const
{
    TensorView& input_delta = bp.slots[layer][InputDelta];
    if (input_delta.empty()) return;

    const auto function = bp.logit_output_delta ? ActivationFunction::Identity : activation_function;
    const TensorView& values = activation_needs_input(function)
        ? fp.inputs[layer][Input] : fp.slots[layer][Output];
    activation_backward(values, bp.output_deltas[layer], input_delta, function);
}

void Activation::read_JSON_body(const Json* root)
{
    if (root && root->has("Activation"))
        activation_function = activation_function_from_string(read_json_string(root, "Activation"));
}

void Activation::write_JSON_body(Json& json) const
{
    json.set("Activation", activation_function_to_string(activation_function));
}

}
