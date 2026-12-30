// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/model_selection/growing_inputs.h"

#include <map>

#include "opennn/core/string_utilities.h"
#include "opennn/dataset/dataset.h"
#include "opennn/model_selection/selection_utilities.h"
#include "opennn/training/optimizer.h"
#include "opennn/training/training.h"

namespace opennn
{

static vector<pair<Index, Index>> input_feature_ids(const Dataset* dataset)
{
    const vector<Variable>& variables = dataset->get_variables();

    vector<pair<Index, Index>> ids;

    for (const Index variable_index : dataset->get_variable_indices(VariableRole::Input))
        for (Index feature = 0; feature < variables[variable_index].get_feature_count(); ++feature)
            ids.emplace_back(variable_index, feature);

    return ids;
}

static vector<Index> map_feature_rows(const vector<pair<Index, Index>>& old_ids,
                                      const vector<pair<Index, Index>>& new_ids)
{
    map<pair<Index, Index>, Index> old_rows;
    for (Index row = 0; row < ssize(old_ids); ++row)
        old_rows.emplace(old_ids[row], row);

    vector<Index> row_map(new_ids.size(), -1);
    for (Index row = 0; row < ssize(new_ids); ++row)
        if (const auto it = old_rows.find(new_ids[row]); it != old_rows.end())
            row_map[row] = it->second;

    return row_map;
}

GrowingInputs::GrowingInputs(Training* new_training)
    : InputSelection(new_training)
{
    set_default();
}

void GrowingInputs::set_default()
{
    name = "GrowingInputs";

    maximum_validation_failures = 100;
    minimum_inputs_number = 1;
    trials_number = 3;
    maximum_epochs = 1000;
    maximum_time = 3600.0f;

    maximum_inputs_number = (training && training->get_network() && training->get_dataset())
        ? training->get_dataset()->get_variables_number(VariableRole::Input)
        : 50;
}

CandidateEvaluation GrowingInputs::evaluate_inputs(const vector<vector<Index>>& folds,
                                                   InputSelectionResult& results,
                                                   ParameterSnapshot& warm_snapshot,
                                                   const vector<Index>& warm_row_map) const
{
    Network* network = training->get_network();
    const auto candidate = evaluate_candidate(training, folds, trials_number,
        [&](Index trial, float training_error, float validation_error, bool improved)
        {
            if (display)
                logging::info() << "   Trial " << trial + 1 << " of " << trials_number
                                << ", validation error " << validation_error
                                << ", training error " << training_error << "\n";

            // Tied inputs stay in the search but do not replace the winning model.
            if (!improved || validation_error > results.optimum_validation_error) return;
            if (warm_start) warm_snapshot = capture_parameter_snapshot(network);
            if (validation_error < results.optimum_validation_error)
                capture_selected_model(*network, results.optimal_parameters, results.optimal_states);
        },
        [&](Index trial)
        {
            network->set_parameters_random();
            if (trial == 0 && !warm_row_map.empty())
                seed_parameters_from_snapshot(network, warm_snapshot, warm_row_map);
        });

    if (display && !folds.empty())
        logging::info() << "   " << folds.size() << "-fold CV validation error " << candidate.validation_error << "\n";

    if (candidate.validation_error < results.optimum_validation_error)
    {
        const Dataset* dataset = training->get_dataset();
        results.optimal_input_variables_indices = dataset->get_variable_indices(VariableRole::Input);
        results.optimal_input_variable_names = dataset->get_variable_names(VariableRole::Input);
        results.refit_epochs = candidate.epochs;
        results.optimum_training_error = candidate.training_error;
        results.optimum_validation_error = candidate.validation_error;
    }
    return candidate;
}

InputSelectionResult GrowingInputs::perform_input_selection()
{
    validate_selection_training(training, folds_number, "GrowingInputs");
    Dataset* dataset = training->get_dataset();

    if (dataset->has_nan())
        dataset->scrub_missing_values();

    const auto fold_partition = selection_folds(training, folds_number);

    if (display) logging::info() << "Performing growing input selection...\n";

    const auto input_variable_indices = dataset->get_variable_indices(VariableRole::Input);
    const Index inputs = ssize(input_variable_indices);
    InputSelectionResult results(inputs);

    Optimizer* optimizer = training->get_optimization_algorithm();
    const bool optimizer_display = optimizer->get_display();
    optimizer->set_display(false);
    const ScopeExit restore_optimizer_display([optimizer, optimizer_display]
                                              { optimizer->set_display(optimizer_display); });

    const vector<Index> target_variable_indices = dataset->get_variable_indices(VariableRole::Target);
    const vector<Index> time_variable_indices = dataset->get_variable_indices(VariableRole::Time);
    const vector<string> variable_names = dataset->get_variable_names();

    if (display) logging::info() << "Calculating correlations...\n";

    const VectorR total_correlations =
        dataset->calculate_input_target_correlation_values().array().abs().rowwise().mean();

    vector<Index> correlation_indices(inputs);
    iota(correlation_indices.begin(), correlation_indices.end(), 0);

    ranges::sort(correlation_indices, greater<>{},
                 [&total_correlations](Index index) { return total_correlations[index]; });

    dataset->set_input_variables_unused();

    Network* network = training->get_network();
    Index validation_failures = 0;

    float elapsed_time = 0.0f;
    const auto start = chrono::steady_clock::now();

    Index epoch = 0;

    ParameterSnapshot warm_snapshot;
    vector<pair<Index, Index>> warm_feature_ids;

    for (Index variable_index = 0; variable_index < inputs; ++variable_index)
    {
        const Index current_variable_index = input_variable_indices[correlation_indices[variable_index]];
        const VariableRole current_use = dataset->get_variables()[current_variable_index].role;

        dataset->set_variable_role(current_variable_index,
            current_use == VariableRole::InputTarget ? "InputTarget" : "Input");

        const Index input_variables_number = dataset->get_variables_number(VariableRole::Input);
        if (input_variables_number < minimum_inputs_number) continue;

        configure_network_inputs(network, dataset, dataset->get_features_number(VariableRole::Input));

        const string& candidate_name = variable_names[current_variable_index];

        if (display)
            logging::info() << format("\nCandidate '{}' ({} of {} by correlation), {} input variables\n",
                                      candidate_name, variable_index + 1, inputs, input_variables_number);

        const vector<Index> warm_row_map = !warm_snapshot.empty()
            ? map_feature_rows(warm_feature_ids, input_feature_ids(dataset))
            : vector<Index>{};

        const auto candidate = evaluate_inputs(fold_partition, results, warm_snapshot, warm_row_map);

        if (results.optimum_validation_error < candidate.validation_error)
        {
            ++validation_failures;

            if (display)
                logging::info() << "   Discarded '" << candidate_name
                                << "': validation error " << candidate.validation_error
                                << " does not improve " << results.optimum_validation_error
                                << " (failures " << validation_failures
                                << " of " << maximum_validation_failures << ")\n";

            dataset->set_variable_role(current_variable_index,
                dataset->get_variables()[current_variable_index].role == VariableRole::InputTarget ? "Target" : "None");
        }
        else
        {
            validation_failures = 0;
            if (!warm_snapshot.empty()) warm_feature_ids = input_feature_ids(dataset);

            results.training_error_history(epoch) = candidate.training_error;
            results.validation_error_history(epoch) = candidate.validation_error;

            ++epoch;

            if (display)
                logging::info() << "   Kept '" << candidate_name << "' at step " << epoch
                                << ", validation error " << candidate.validation_error << "\n   Inputs: "
                                << join_strings(dataset->get_variable_names(VariableRole::Input), ", ") << "\n";
        }

        elapsed_time = get_elapsed_time(start);

        const Index current_inputs = dataset->get_variables_number(VariableRole::Input);

        results.stopping_condition = first_stopping_condition<StoppingCondition>(display,
        {
            {elapsed_time >= maximum_time, StoppingCondition::MaximumTime, "Maximum time reached.\n"},
            {results.optimum_validation_error <= validation_error_goal, StoppingCondition::ValidationErrorGoal, "Validation error goal reached.\n"},
            {epoch >= maximum_epochs, StoppingCondition::MaximumEpochs, "Epoch limit reached.\n"},
            {validation_failures >= maximum_validation_failures, StoppingCondition::MaximumValidationFailures, "Maximum validation failures reached.\n"},
            {current_inputs >= maximum_inputs_number, StoppingCondition::MaximumInputs, "Maximum number of inputs reached.\n"}
        });
        if (results.stopping_condition) break;
    }

    if (!results.stopping_condition) results.stopping_condition = StoppingCondition::MaximumInputs;
    results.elapsed_time = get_time(elapsed_time);
    results.resize_history(epoch);

    throw_if(results.optimum_validation_error == MAX,
             "GrowingInputs found no candidate with a finite validation error.");

    install_optimal_inputs(network, dataset, results.optimal_input_variables_indices,
                           target_variable_indices, time_variable_indices);

    finalize_selected_model(training, results.optimal_parameters, results.optimal_states, results.refit_epochs, display);

    if (display) results.print();

    return results;
}

void GrowingInputs::to_JSON(Json& json) const
{
    Json& settings = json.append_object("GrowingInputs");

    settings.set({
        {"TrialsNumber", trials_number},
        {"WarmStart", warm_start},
        {"ValidationErrorGoal", validation_error_goal},
        {"MaximumValidationFailures", maximum_validation_failures},
        {"MinimumInputsNumber", minimum_inputs_number},
        {"MaximumInputsNumber", maximum_inputs_number},
        {"MaximumEpochsNumber", maximum_epochs},
        {"MaximumTime", maximum_time},
        {"FoldsNumber", folds_number}
    });
}

void GrowingInputs::from_JSON(const Json& document)
{
    const Json* root_element = get_json_root(document, "GrowingInputs");

    set_trials_number(read_json_index(root_element, "TrialsNumber"));
    set_validation_error_goal(read_json_float_alias(root_element, "ValidationErrorGoal", "SelectionErrorGoal"));
    set_maximum_epochs(read_json_index(root_element, "MaximumEpochsNumber"));
    set_maximum_time(read_json_float(root_element, "MaximumTime"));
    set_minimum_inputs_number(read_json_index(root_element, "MinimumInputsNumber"));
    set_maximum_inputs_number(read_json_index(root_element, "MaximumInputsNumber"));
    set_maximum_validation_failures(read_json_index_alias(root_element, "MaximumValidationFailures", "MaximumSelectionFailures"));

    set_folds_number(Index(read_json_index(root_element, "FoldsNumber", folds_number)));

    set_warm_start(read_json_bool(root_element, "WarmStart", warm_start));
}

}
