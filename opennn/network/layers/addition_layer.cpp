// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/network/layers/addition_layer.h"
#include "opennn/core/json.h"
#include "opennn/network/layers/layer_registry.h"

namespace opennn
{

void Addition::forward_propagate(ForwardPropagation& fp, size_t layer, ForwardPropagationMode)
{
    const vector<TensorView>& inputs = fp.inputs[layer];
    TensorView& output = fp.slots[layer][Output];

    add(inputs[0], inputs[1], output);

    for (size_t i = 2; i < inputs.size(); ++i)
        add(output, inputs[i], output);
}

void Addition::back_propagate(ForwardPropagation&, BackPropagation& bp, size_t layer) const
{
    const TensorView& output_delta = bp.output_deltas[layer];
    const void* written = nullptr;

    // Two inputs given one delta take a single copy.
    for (TensorView& input_delta : span(bp.slots[layer]).subspan(InputDelta))
        if (!input_delta.empty() && input_delta.get_data() != written)
        {
            copy(output_delta, input_delta);
            written = input_delta.get_data();
        }
}

Addition::Addition(const Shape& new_input_shape, const string& new_name, Index new_inputs_number)
    : Layer(LayerType::Addition)
{
    set(new_input_shape, new_name, new_inputs_number);
}

vector<TensorSpec> Addition::get_backward_specs(Index batch_size) const
{
    return vector<TensorSpec>(inputs_number, {Shape{batch_size}.append(input_shape), compute_dtype});
}

void Addition::set(const Shape& new_input_shape, const string& new_label, Index new_inputs_number)
{
    throw_if(new_inputs_number < 2, "Addition: inputs_number must be >= 2.");

    set_input_shape(new_input_shape);
    inputs_number = new_inputs_number;

    set_label(new_label);
}

void Addition::read_JSON_body(const Json* addition_layer_element)
{
    set(input_shape, label, read_json_index(addition_layer_element, "InputsNumber", inputs_number));
}

void Addition::write_JSON_body(Json& json) const
{
    json.set("InputsNumber", inputs_number);
}

}
