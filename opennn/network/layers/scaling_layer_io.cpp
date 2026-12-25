// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/network/layers/scaling_layer.h"

#include "opennn/core/json.h"
#include "opennn/core/string_utilities.h"

namespace opennn
{

static void read_columns(const Json* root, FeatureScaling& config)
{
    const auto parse_field = [&](const string& field, float Descriptives::* member)
    {
        if (!root->has(field)) return;
        VectorR values;
        string_to_vector(read_json_string(root, field), values);
        throw_if(values.size() != ssize(config.descriptives),
                 "Scaling::read_JSON_body: field \"{}\" has size {}, expected {}.",
                        field, values.size(), config.descriptives.size());
        for (Index i = 0; i < values.size(); ++i)
            config.descriptives[size_t(i)].*member = values(i);
    };

    parse_field("Minimums",           &Descriptives::minimum);
    parse_field("Maximums",           &Descriptives::maximum);
    parse_field("Means",              &Descriptives::mean);
    parse_field("StandardDeviations", &Descriptives::standard_deviation);

    if (root->has("Scalers"))
    {
        const vector<string> tokens = get_tokens(
            read_json_string(root, "Scalers"), " ");
        throw_if(ssize(tokens) != ssize(config.scalers),
                 "Scaling::read_JSON_body: \"Scalers\" has {} entries, expected {}.",
                        tokens.size(), config.scalers.size());
        ranges::transform(tokens, config.scalers.begin(), string_to_scaler_method);
    }
}

static void read_neurons(const Json* root_element, FeatureScaling& config)
{
    const Json* const neurons_array = root_element->find("Neurons");
    if (!neurons_array) return;
    throw_if(!neurons_array->is_array(), "Unscaling::read_JSON_body: Neurons must be an array.");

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
}

void Scaling::from_JSON(const Json& document)
{
    // Layer reads the shape before the body, which can reset the configuration on a width change.
    const Shape previous_shape = input_shape;
    string previous_label = get_label();
    const bool previous_trainable = get_is_trainable();
    FeatureScaling previous_config = config;
    try
    {
        Layer::from_JSON(document);
    }
    catch (...)
    {
        input_shape = previous_shape;
        set_label(std::move(previous_label));
        set_is_trainable(previous_trainable);
        config = std::move(previous_config);
        op_storage_dirty = true;
        throw;
    }
}

void Scaling::read_JSON_body(const Json* root)
{
    if (!root) return;
    FeatureScaling next = config;
    if (root->has("MinRange")) next.min_range = parse_float(read_json_string(root, "MinRange"), "MinRange");
    if (root->has("MaxRange")) next.max_range = parse_float(read_json_string(root, "MaxRange"), "MaxRange");
    if (is_inverse()) read_neurons(root, next);
    else read_columns(root, next);
    apply_feature_scaling(std::move(next));
}

static void write_neurons(Json& json, const FeatureScaling& config)
{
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

void Scaling::write_JSON_body(Json& json) const
{
    if (!is_inverse())
    {
        vector<string> names(config.scalers.size());
        ranges::transform(config.scalers, names.begin(), scaler_method_to_string);
        json.set({
            {"Means",              vector_to_string(get_means())},
            {"StandardDeviations", vector_to_string(get_standard_deviations())},
            {"Minimums",           vector_to_string(get_minimums())},
            {"Maximums",           vector_to_string(get_maximums())},
            {"Scalers",            vector_to_string(names)}
        });
    }
    json.set("MinRange", config.min_range);
    json.set("MaxRange", config.max_range);
    if (is_inverse()) write_neurons(json, config);
}

}
