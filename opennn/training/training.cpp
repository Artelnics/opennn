// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/training/training.h"

#include "opennn/training/optimizer.h"

namespace opennn
{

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
