// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/model_selection/model_selection.h"

#include "opennn/model_selection/input_selection.h"

namespace opennn
{

ModelSelection::ModelSelection(Training* new_training)
{
    set(new_training);

    set_default();
}

void ModelSelection::set(Training* new_training)
{
    training = new_training;
    neurons_selection.set_training(new_training);
    if (input_selection) input_selection->set(new_training);
}

void ModelSelection::set_default()
{
    neurons_selection.set(training);

    set_input_selection("GrowingInputs");
}

void ModelSelection::set_input_selection(const string& new_input_selection)
{
    input_selection = create_input_selection(new_input_selection);

    input_selection->set(training);
}

void ModelSelection::to_JSON(Json& json) const
{
    Json& selection_json = json.append_object("ModelSelection");

    Json& neuron_selection_json = selection_json.append_object("NeuronSelection");

    neuron_selection_json.set("NeuronsSelectionMethod", neurons_selection.get_name());

    neurons_selection.to_JSON(neuron_selection_json);

    Json& input_selection_json = selection_json.append_object("InputSelection");

    input_selection_json.set("InputSelectionMethod", input_selection->get_name());

    input_selection->to_JSON(input_selection_json);
}

void ModelSelection::from_JSON(const Json& document)
{
    const Json* root_element = get_json_root(document, "ModelSelection");

    const Json* neurons_selection_element = require_json_field(root_element, "NeuronSelection");

    const string selection_method = read_json_string(neurons_selection_element, "NeuronsSelectionMethod");

    throw_if(selection_method != neurons_selection.get_name(),
             "Unknown neuron selection method: {}", selection_method);

    neurons_selection.set(training);
    neurons_selection.from_JSON(*neurons_selection_element);

    const Json* input_selection_element = require_json_field(root_element, "InputSelection");

    const string inputs_method = read_json_string(input_selection_element, "InputSelectionMethod");

    require_json_field(input_selection_element, inputs_method);
    set_input_selection(inputs_method);
    input_selection->from_JSON(*input_selection_element);
}

void ModelSelection::save(const filesystem::path& file_name) const
{
    save_json_file(file_name, *this);
}

void ModelSelection::load(const filesystem::path& file_name)
{
    from_JSON(Json::load(file_name));
}

}
