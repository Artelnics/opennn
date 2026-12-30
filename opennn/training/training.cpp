// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/training/training.h"

#include "opennn/core/distributed.h"
#include "opennn/core/text_tokenizer.h"
#include "opennn/dataset/dataset.h"
#include "opennn/network/layers/scaling_layer.h"
#include "opennn/network/layers/tokenizer_layer.h"
#include "opennn/network/network.h"

namespace opennn
{

static void set_training_names(Network& network, const Dataset& dataset)
{
    network.set_input_variables(dataset.get_model_input_variables());
    network.set_output_variables(dataset.get_model_target_variables());
}

static bool fit_training_artifacts(Network& network, Dataset& dataset, bool refit_scaling)
{
    dataset.set_augmentation_epoch(0);
    const Index source = dataset.get_input_source_index();
    bool has_input_scaling = false;
    for (const VariableRole role : {VariableRole::Input, VariableRole::Target})
    {
        Scaling* endpoint = find_scaling_endpoint(network, role, source);
        if (!endpoint) continue;
        if (role == VariableRole::Input) has_input_scaling = true;

        FeatureScaling requested = endpoint->get_feature_scaling();
        requested.keep_descriptives = !refit_scaling;
        endpoint->set_feature_scaling(dataset.prepare_training_scaling(role, requested, requested.size()));
    }

    for (const auto& layer : network.get_layers())
    {
        auto* tokenizer = dynamic_cast<Tokenizer*>(layer.get());
        if (!tokenizer) continue;
        if (const auto* fitted = dataset.get_training_tokenizer(tokenizer->get_variable_role()))
            tokenizer->set_tokenizer(fitted->clone());
    }
    return has_input_scaling;
}

bool prepare_training_data(Network& network, Dataset& dataset, bool refit_scaling)
{
    set_training_names(network, dataset);
    const bool has_input_scaling = fit_training_artifacts(network, dataset, refit_scaling);

    // A branch reading the original external input needs it in the model's input units.
    const Index source = dataset.get_input_source_index();
    const bool can_skip = has_input_scaling
        && ranges::none_of(network.get_source_layers() | views::drop(1), [source](const auto& inputs)
           { return ranges::find(inputs, source) != inputs.end(); });
    return dataset.configure_training_inputs(can_skip);
}

// Keep the two individual preparation steps available to derived optimizers.
void Optimizer::set_names()
{
    set_training_names(*loss->get_network(), *loss->get_dataset());
}

void Optimizer::prepare_training_artifacts()
{
    fit_training_artifacts(*loss->get_network(), *loss->get_dataset(), refit_scaling);
}

void Optimizer::prepare_full_batch_training(FullBatchContext& context, const char* banner)
{
    throw_if(data_parallel && distributed::is_enabled(),
             "{} does not train data parallel; call set_data_parallel(false) to train each "
             "process on its own.", get_display_name());

    if (display) logging::info() << banner << "\n";

    Dataset* dataset = loss->get_dataset();
    Network* network = loss->get_network();

    // The full batch is filled once, so its augmented copies stay fixed and the
    // objective that second-order methods minimise does not change between epochs.
    const vector<Index> training_sample_indices = dataset->get_augmented_sample_indices();
    const vector<Index> validation_sample_indices = dataset->get_sample_indices(SampleRole::Validation);

    const FeatureSelection features = dataset->get_feature_selection();

    ScopeExit scaling_cleanup([dataset] { dataset->clear_training_scaling(); });
    const bool inputs_pre_scaled = prepare_training_data(*network, *dataset, refit_scaling);

    const EffectiveConfig batch_config = network->get_batch_config(dataset->get_input_source_index());
    const auto fill = [&](const vector<Index>& rows, FillMode mode)
    {
        auto batch = make_unique<Batch>(ssize(rows), dataset, batch_config);
        batch->fill(rows, features, mode);
        return batch;
    };
    const Index last = loss->get_last_read_layer_index();
    context.training_batch = fill(training_sample_indices, FillMode::Training);
    context.forward.set(ssize(training_sample_indices), network, nullptr,
                        ForwardPropagationMode::Training, {}, inputs_pre_scaled, last);
    if (!validation_sample_indices.empty())
    {
        context.validation_batch = fill(validation_sample_indices, FillMode::Validation);
        context.validation.emplace(ssize(validation_sample_indices), network, ForwardPropagationMode::Inference,
                                   loss_inference_policy(*loss), inputs_pre_scaled, last);
    }

    loss->set_normalization_coefficient();
}

Training::Training(Network* new_network, Dataset* new_dataset)
{
    set(new_network, new_dataset);
}

void Training::set(Network* new_network, Dataset* new_dataset)
{
    network = new_network;
    dataset = new_dataset;

    if (!network)
    {
        optimizer.reset();
        return loss.reset();
    }

    set_default();
}

void Training::set_dataset(Dataset* new_dataset)
{
    dataset = new_dataset;
    if (loss) loss->set_dataset(new_dataset);
}

void Training::set_network(Network* new_network)
{
    network = new_network;
    if (!network)
    {
        optimizer.reset();
        loss.reset();
    }
    else if (loss)
        loss->set_network(new_network);
    else
        set_default();
}

void Training::set_loss(const string& new_loss)
{
    auto replacement = make_unique<Loss>(network, dataset);
    replacement->set_error(new_loss);
    loss.swap(replacement);

    if (optimizer)
        optimizer->set(loss.get());
}

void Training::set_optimization_algorithm(const string& new_optimization_algorithm)
{
    optimizer = create_optimizer(new_optimization_algorithm);

    optimizer->set(loss.get());

    if (network)
        optimizer->configure_for_task(network->get_task());
}

void Training::set_default()
{
    if (!get_network())
        return;

    const char* loss_name = "MeanSquaredError";
    const char* optimizer_name = "Adam";

    switch (network->get_task())
    {
        case NetworkTask::Classification:
            loss_name = network->get_outputs_number() == 1
                      ? "WeightedSquaredError"
                      : "CrossEntropy";
            // Quasi-Newton trains on the host only.
            if (!network->is_gpu())
                optimizer_name = "QuasiNewton";
            break;

        case NetworkTask::ImageClassification:
        case NetworkTask::ObjectDetection:
        case NetworkTask::TextClassification:
            loss_name = "CrossEntropy";
            break;

        case NetworkTask::LanguageModeling:
            loss_name = "CrossEntropyError3d";
            break;

        case NetworkTask::Generic:
        case NetworkTask::Approximation:
        case NetworkTask::Forecasting:
        case NetworkTask::AnomalyDetection:
            break;
    }

    set_loss(loss_name);
    set_optimization_algorithm(optimizer_name);
}

TrainingResult Training::train()
{
    throw_if(!get_network(), "neural network is not set.");

    throw_if(!get_dataset(), "dataset is not set.");

    throw_if(!loss->get_network() || !loss->get_dataset(), "loss is not set.");

    throw_if(!optimizer->get_loss(), "optimizer is not set.");

    return optimizer->train();
}

void Training::to_JSON(Json& json) const
{
    throw_if(!loss || !optimizer,
             "Training::to_JSON: the loss and the optimizer must be set.");

    Json& training_json = json.append_object("Training");

    Json& loss_json = training_json.append_object("Loss");

    loss_json.set("Error", loss->get_name());

    loss->to_JSON(loss_json);

    loss->regularization_to_JSON(loss_json);

    Json& optimizer_json = training_json.append_object("Optimizer");

    optimizer_json.set("OptimizationMethod", optimizer->get_name());

    optimizer->to_JSON(optimizer_json);

    training_json.set("Display", optimizer->get_display());
}

void Training::from_JSON(const Json& document)
{
    const Json* root_element = get_json_root(document, "Training");

    Training restored;
    restored.network = network;
    restored.dataset = dataset;

    const Json* loss_element = require_json_field(root_element, "Loss");
    const string loss_method = read_json_string(loss_element, "Error");
    restored.set_loss(loss_method);
    require_json_field(loss_element, loss_method);
    restored.loss->from_JSON(*loss_element);
    if (loss_element->has("Regularization"))
        restored.loss->regularization_from_JSON(*loss_element);

    const Json* optimizer_element = require_json_field(root_element, "Optimizer");
    const string method = read_json_string(optimizer_element, "OptimizationMethod");
    restored.set_optimization_algorithm(method);
    restored.optimizer->from_JSON(*optimizer_element);
    restored.optimizer->set_display(read_json_bool(root_element, "Display"));

    loss.swap(restored.loss);
    optimizer.swap(restored.optimizer);
}

void Training::save(const filesystem::path& file_name) const
{
    save_json_file(file_name, *this);
}

void Training::load(const filesystem::path& file_name)
{
    from_JSON(Json::load(file_name));
}

}
