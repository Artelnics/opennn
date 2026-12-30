// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/model_selection/growing_neurons.h"

#include "opennn/core/string_utilities.h"
#include "opennn/model_selection/selection_utilities.h"
#include "opennn/network/network.h"
#include "opennn/training/optimizer.h"
#include "opennn/training/training.h"

namespace opennn
{

GrowingNeurons::GrowingNeurons(Training* new_training)
{
    set(new_training);
}

void GrowingNeurons::set(Training* new_training)
{
    training = new_training;

    set_default();
}

void GrowingNeurons::set_default()
{
    minimum_neurons = 1;
    maximum_neurons = 10;
    trials_number = 3;
    neurons_increment = 1;
    validation_error_goal = 0.0f;
    maximum_epochs = 1000;
    maximum_validation_failures = 100;
    maximum_time = 3600.0f;
    display = true;

    const Network* network = training
        ? training->get_network()
        : nullptr;

    if (!network) return;

    maximum_neurons = 2 * (network->get_inputs_number() + network->get_outputs_number());
    trials_number = 1;
}

void GrowingNeurons::save(const filesystem::path& file_name) const
{
    save_json_file(file_name, *this);
}

void GrowingNeurons::load(const filesystem::path& file_name)
{
    from_JSON(Json::load(file_name));
}

NeuronsSelectionResult GrowingNeurons::perform_neurons_selection()
{
    validate_selection_training(training, folds_number, "GrowingNeurons");

    NeuronsSelectionResult results(maximum_epochs);

    if (display) logging::info() << "Performing growing neuron selection...\n";

    Network* network = training->get_network();

    const Index last_trainable_layer_index = network->get_last_trainable_layer_index();

    throw_if(last_trainable_layer_index < 1,
             "GrowingNeurons requires a layer before the last trainable layer to resize.");

    Layer& output = *network->get_layer(last_trainable_layer_index);
    throw_if(!output.accepts_input_rank(1),
             "GrowingNeurons: the last trainable layer is {}, which does not accept a "
             "rank-1 input shape. Neuron selection needs a Dense-like layer there.",
             output.get_name());

    const auto set_neurons = [&](Index count)
    {
        network->get_layer(last_trainable_layer_index - 1)->set_output_shape({count});
        output.set_input_shape({count});
        network->compile();
    };

    Index validation_failures = 0;

    const auto start = chrono::steady_clock::now();

    const auto fold_partition = selection_folds(training, folds_number);

    ParameterSnapshot warm_snapshot;

    for (Index epoch = 0; epoch < maximum_epochs; ++epoch)
    {
        if (display) logging::info() << "\nGrowing neurons epoch: " << epoch << "\n";

        const Index neurons_number = minimum_neurons + epoch * neurons_increment;
        set_neurons(neurons_number);
        results.neurons_number_history(epoch) = neurons_number;

        const CandidateEvaluation candidate = evaluate_candidate(
            training, fold_partition, trials_number,
            [&](Index trial, float training_error, float validation_error, bool improved)
            {
                if (display)
                    logging::info() << "Trial: " << trial+1 << "\n"
                         << "Training error: " << training_error << "\n"
                         << "Validation error: " << validation_error << "\n";

                if (!improved) return;
                if (warm_start) warm_snapshot = capture_parameter_snapshot(network);
                if (validation_error < results.optimum_validation_error)
                    capture_selected_model(*network, results.optimal_parameters, results.optimal_states);
            },
            [&](Index trial)
            {
                network->set_parameters_random();
                if (trial == 0 && !warm_snapshot.empty())
                    seed_parameters_from_snapshot(network, warm_snapshot);
            });

        if (folds_number > 1 || candidate.validation_error < MAX)
        {
            results.training_error_history(epoch) = candidate.training_error;
            results.validation_error_history(epoch) = candidate.validation_error;
        }

        if (candidate.validation_error < results.optimum_validation_error)
        {
            results.optimal_neurons_number = neurons_number;
            results.refit_epochs = candidate.epochs;
            results.optimum_training_error = candidate.training_error;
            results.optimum_validation_error = candidate.validation_error;
        }

        if (display && folds_number > 1)
            logging::info() << "Neurons: " << neurons_number << ", " << folds_number
                 << "-fold CV validation error " << candidate.validation_error << "\n";

        const float elapsed_time = get_elapsed_time(start);

        if (display)
            logging::info() << "Neurons number: " << neurons_number << "\n"
                 << "Training error: " << candidate.training_error << "\n"
                 << "Validation error: " << candidate.validation_error << "\n"
                 << "Selection time: " << get_time(elapsed_time) << "\n";

        validation_failures = candidate.validation_error > results.optimum_validation_error
            ? validation_failures + 1 : 0;

        results.stopping_condition = first_stopping_condition<StoppingCondition>(display,
        {
            {elapsed_time >= maximum_time, StoppingCondition::MaximumTime, "Maximum time reached.\n"},
            {candidate.validation_error <= validation_error_goal, StoppingCondition::ValidationErrorGoal, "Validation error goal reached.\n"},
            {validation_failures >= maximum_validation_failures, StoppingCondition::MaximumValidationFailures, "Maximum validation failures reached.\n"},
            {neurons_number >= maximum_neurons, StoppingCondition::MaximumNeurons, "Maximum number of neurons reached.\n"},
            {epoch + 1 >= maximum_epochs, StoppingCondition::MaximumEpochs, "Epoch limit reached.\n"}
        });

        if (results.stopping_condition)
        {
            results.elapsed_time = get_time(elapsed_time);

            results.resize_history(epoch+1);

            break;
        }
    }

    throw_if(results.optimum_validation_error == MAX,
             "GrowingNeurons found no candidate with a finite validation error.");

    set_neurons(results.optimal_neurons_number);
    finalize_selected_model(training, results.optimal_parameters, results.optimal_states, results.refit_epochs, display);

    if (display) results.print();

    return results;
}

void GrowingNeurons::to_JSON(Json& json) const
{
    Json& settings = json.append_object("GrowingNeurons");

    settings.set({
        {"MinimumNeurons", minimum_neurons},
        {"MaximumNeurons", maximum_neurons},
        {"NeuronsIncrement", neurons_increment},
        {"TrialsNumber", trials_number},
        {"WarmStart", warm_start},
        {"ValidationErrorGoal", validation_error_goal},
        {"MaximumValidationFailures", maximum_validation_failures},
        {"MaximumEpochsNumber", maximum_epochs},
        {"MaximumTime", maximum_time},
        {"FoldsNumber", folds_number}
    });
}

void GrowingNeurons::from_JSON(const Json& document)
{
    const Json* root_element = get_json_root(document, "GrowingNeurons");

    set_minimum_neurons(read_json_index(root_element, "MinimumNeurons"));
    set_maximum_neurons(read_json_index(root_element, "MaximumNeurons"));
    set_neurons_increment(read_json_index(root_element, "NeuronsIncrement"));
    set_trials_number(read_json_index(root_element, "TrialsNumber"));
    set_validation_error_goal(read_json_float_alias(root_element, "ValidationErrorGoal", "SelectionErrorGoal"));
    set_maximum_validation_failures(read_json_index_alias(root_element, "MaximumValidationFailures", "MaximumSelectionFailures"));
    set_maximum_time(read_json_float(root_element, "MaximumTime"));

    set_maximum_epochs(Index(read_json_index(root_element, "MaximumEpochsNumber", maximum_epochs)));

    set_folds_number(Index(read_json_index(root_element, "FoldsNumber", folds_number)));

    set_warm_start(read_json_bool(root_element, "WarmStart", warm_start));
}

NeuronsSelectionResult::NeuronsSelectionResult(const Index maximum_epochs)
{
    neurons_number_history = VectorI::Zero(maximum_epochs);

    training_error_history = VectorR::Constant(maximum_epochs, QUIET_NAN);
    validation_error_history = VectorR::Constant(maximum_epochs, QUIET_NAN);
}

void NeuronsSelectionResult::resize_history(const Index new_size)
{
    neurons_number_history.conservativeResize(new_size);
    training_error_history.conservativeResize(new_size);
    validation_error_history.conservativeResize(new_size);
}

void NeuronsSelectionResult::print() const
{
    logging::info() << "\n"
         << "Neuron Selection Results" << "\n"
         << "Optimal neurons number: " << optimal_neurons_number << "\n"
         << "Optimum training error: " << optimum_training_error << "\n"
         << "Optimum validation error: " << optimum_validation_error << "\n";
}

}
