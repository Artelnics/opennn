// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/model_selection/cross_validation.h"
#include "opennn/core/log.h"
#include "opennn/core/scaling.h"
#include "opennn/core/tensor_types.h"

namespace opennn
{

class Training;
class Network;
class Dataset;
class Scaling;

void validate_selection_training(const Training*, Index folds_number, string_view algorithm);

vector<vector<Index>> selection_folds(Training*, Index folds_number);

CandidateEvaluation evaluate_candidate(Training*,
                                       const vector<vector<Index>>& fold_partition,
                                       Index trials_number,
                                       const function<void(Index, float, float, bool)>& on_trial = {},
                                       const function<void(Index)>& initialize_trial = {});

struct ParameterSnapshot
{
    struct Block { Shape shape; vector<float> values; };
    vector<vector<Block>> layers;
    bool empty() const noexcept { return layers.empty(); }
};

void apply_input_scaling(Network*, FeatureScaling);
void apply_input_scaling(Scaling&, FeatureScaling);

ParameterSnapshot capture_parameter_snapshot(Network*);

void seed_parameters_from_snapshot(Network*,
                                   const ParameterSnapshot&,
                                   const vector<Index>& input_row_map = {});

void capture_selected_model(const Network&, VectorR& parameters, VectorR& states);
void finalize_selected_model(Training*, const VectorR& parameters, const VectorR& states,
                             Index refit_epochs, bool display);

float read_json_float_alias(const Json*, string_view primary, string_view legacy);
long long read_json_index_alias(const Json*, string_view primary, string_view legacy);

template <typename Condition>
struct StoppingCheck
{
    bool fired;
    Condition condition;
    string_view message;
};

template <typename Condition>
optional<Condition> first_stopping_condition(const bool display,
                                             initializer_list<StoppingCheck<Condition>> checks)
{
    const auto check = ranges::find(checks, true, &StoppingCheck<Condition>::fired);
    if (check != checks.end())
    {
        if (display) logging::info() << check->message;
        return check->condition;
    }

    return nullopt;
}

}
