// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/network/layers/scaling_layer.h"

#include "opennn/core/json.h"
#include "opennn/core/string_utilities.h"
#include "opennn/network/layers/layer_registry.h"

namespace opennn
{

void Scaling::set_inverse(Index new_neurons_number, const string& new_label)
{
    set_label(new_label);

    input_shape = {new_neurons_number};
    config.descriptives.assign(size_t(new_neurons_number), Descriptives(-1.0f, 1.0f, 0.0f, 1.0f));
    config.scalers.assign(size_t(new_neurons_number), ScalerMethod::MinimumMaximum);
    config.min_range = -1.0f;
    config.max_range = 1.0f;
    op_storage_dirty = true;
}

void Scaling::apply_inverse_input_shape(const Shape& new_input_shape)
{

    const string previous_label = get_label();
    const vector<Descriptives> previous_descriptives = config.descriptives;
    const vector<ScalerMethod> previous_scalers = config.scalers;

    set_inverse(new_input_shape.empty() ? 0 : new_input_shape.back(), previous_label);

    if (ssize(previous_descriptives) == ssize(config.descriptives))
    {
        config.descriptives = previous_descriptives;
        config.scalers = previous_scalers;
    }
}

void Scaling::read_inverse_JSON(const Json* root_element)
{
    if (!root_element) return;

    if (root_element->has("MinRange"))
        config.min_range = parse_float(read_json_string(root_element, "MinRange"), "Unscaling: MinRange");
    if (root_element->has("MaxRange"))
        config.max_range = parse_float(read_json_string(root_element, "MaxRange"), "Unscaling: MaxRange");

    const Json* const neurons_array = root_element->find("Neurons");
    if (!neurons_array || !neurons_array->is_array()) return;

    const Json::Array& neurons = neurons_array->as_array();
    throw_if(ssize(neurons) != ssize(config.scalers),
             "Unscaling::read_JSON_body: \"Neurons\" has {} entries, expected {}.",
                    neurons.size(), config.scalers.size());

    for (size_t i = 0; i < neurons.size(); ++i)
    {
        const Json* const neuron = &neurons[i];

        config.scalers[i] = string_to_scaler_method(read_json_string(neuron, "Scaler"));

        const string descriptives_text = read_json_string(neuron, "Descriptives");
        const vector<string> tokens = get_tokens(descriptives_text, " ");
        throw_if(tokens.size() < 4,
                 "Unscaling::read_JSON_body: neuron {} \"Descriptives\" has {} tokens, expected 4.",
                        i, tokens.size());
        config.descriptives[i].minimum            = parse_float(tokens[0], "Unscaling: Descriptives");
        config.descriptives[i].maximum            = parse_float(tokens[1], "Unscaling: Descriptives");
        config.descriptives[i].mean               = parse_float(tokens[2], "Unscaling: Descriptives");
        config.descriptives[i].standard_deviation = parse_float(tokens[3], "Unscaling: Descriptives");
    }

    op_storage_dirty = true;
    refresh_op_storage(op_storage.get_device());
}

void Scaling::write_inverse_JSON(Json& json) const
{
    json.set("MinRange", config.min_range);
    json.set("MaxRange", config.max_range);

    const Index features = ssize(config.descriptives);

    Json& neurons_json = json.append_member("Neurons", Json::make_array());
    for (Index i = 0; i < features; ++i)
    {
        Json& item = neurons_json.push_back(Json::make_object());

        ostringstream descriptives_stream;
        descriptives_stream.precision(10);
        descriptives_stream << config.descriptives[size_t(i)].minimum << ' '
                            << config.descriptives[size_t(i)].maximum << ' '
                            << config.descriptives[size_t(i)].mean    << ' '
                            << config.descriptives[size_t(i)].standard_deviation;

        item.set("Descriptives", descriptives_stream.str());
        item.set("Scaler", scaler_method_to_string(config.scalers[size_t(i)]));
    }
}

}
