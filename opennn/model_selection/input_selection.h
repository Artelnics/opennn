// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/core/opennn_types.h"

namespace opennn
{

class Training;
class Network;
class Dataset;

struct TrainingResult;
struct InputSelectionResult;
struct Descriptives;

class InputSelection
{
public:

    enum class StoppingCondition {
        MaximumTime,
        ValidationErrorGoal,
        MaximumInputs,
        MaximumEpochs,
        MaximumValidationFailures
    };

    explicit InputSelection(Training* = nullptr);
    virtual ~InputSelection() = default;

    const Training* get_training() const noexcept { return training; }
    void set(Training* new_training) { training = new_training; }

    virtual Index get_minimum_inputs_number() const { return minimum_inputs_number; }
    virtual Index get_maximum_inputs_number() const { return maximum_inputs_number; }
    void set_minimum_inputs_number(Index count) { minimum_inputs_number = count; }
    void set_maximum_inputs_number(Index);

    void set_display(bool new_display) { display = new_display; }

    void set_validation_error_goal(const float new_validation_error_goal) { validation_error_goal = new_validation_error_goal; }
    void set_maximum_epochs(const Index new_maximum_epochs) { maximum_epochs = new_maximum_epochs; }
    void set_maximum_time(const float new_maximum_time) { maximum_time = new_maximum_time; }

    void set_folds_number(const Index new_folds_number) { folds_number = max<Index>(new_folds_number, Index(1)); }

    virtual InputSelectionResult perform_input_selection() = 0;

    string get_name() const { return name; }

    virtual void from_JSON(const Json&) = 0;

    virtual void to_JSON(Json&) const = 0;

    void save(const filesystem::path&) const;
    void load(const filesystem::path&);

protected:

    void configure_network_inputs(Network*, Dataset*, Index) const;

    void install_optimal_inputs(Network*,
                                Dataset*,
                                const vector<Index>& optimal_input_indices,
                                const vector<Index>& target_indices,
                                const vector<Index>& time_indices) const;

    Training* training = nullptr;
    Index folds_number = 1;
    bool display = true;
    float validation_error_goal = 0;
    Index maximum_epochs = 10;
    float maximum_time = 0;
    Index minimum_inputs_number = 1;
    Index maximum_inputs_number = 0;
    string name;
};

struct InputSelectionResult
{
    InputSelectionResult(const Index = 0);

    Index get_epochs_number() const { return training_error_history.size(); }

    void set(const Index = 0);

    void resize_history(const Index);

    void print() const;

    VectorR optimal_parameters, optimal_states;
    Index refit_epochs = 0;

    VectorR training_error_history;

    VectorR validation_error_history;

    VectorR mean_validation_error_history;

    VectorR mean_training_error_history;

    float optimum_training_error = MAX;

    float optimum_validation_error = MAX;

    vector<string> optimal_input_variable_names;

    vector<Index> optimal_input_variables_indices;

    VectorB optimal_inputs;

    optional<InputSelection::StoppingCondition> stopping_condition;

    string elapsed_time;
};

unique_ptr<InputSelection> create_input_selection(const string& name);

}
