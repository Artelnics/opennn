// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/model_selection/selection_utilities.h"

#include "opennn/core/json.h"
#include "opennn/dataset/dataset.h"
#include "opennn/model_selection/cross_validation.h"
#include "opennn/network/network.h"
#include "opennn/network/layers/scaling_layer.h"
#include "opennn/training/training_result.h"
#include "opennn/training/training.h"

namespace opennn
{

void validate_selection_training(const Training* training,
                                 const Index folds_number,
                                 const string_view algorithm)
{
    throw_if(!training || !training->get_dataset() || !training->get_network(),
             "{} requires a training configuration with a dataset and network.", algorithm);
    throw_if(folds_number <= 1 && !training->get_dataset()->has_validation(),
             "{} requires validation samples or cross-validation to rank candidates.", algorithm);
}

vector<vector<Index>> selection_folds(Training* training, Index folds_number)
{
    return folds_number > 1 ? build_fold_partition(training, folds_number) : vector<vector<Index>>{};
}

CandidateEvaluation evaluate_candidate(Training* training,
                                       Network* network,
                                       const Index folds_number,
                                       const vector<vector<Index>>& fold_partition,
                                       const Index trials_number,
                                       [[maybe_unused]] const bool use_validation_history_minimum,
                                       const function<void(Index, float, float, bool)>& on_trial,
                                       const function<void(Index)>& initialize_trial)
{
    CandidateEvaluation evaluation;

    if (folds_number > 1)
    {
        const FoldEvaluation fold_evaluation = evaluate_folds(training, fold_partition);
        return {fold_evaluation.training_error, fold_evaluation.validation_error};
    }

    for (Index trial = 0; trial < trials_number; ++trial)
    {
        initialize_trial ? initialize_trial(trial) : network->set_parameters_random();

        const TrainingResult training_results = training->train();

        const float training_error = training_results.get_training_error();

        // Keep the legacy argument for callers, but score the model that train()
        // actually returned, including its optional best-epoch restoration.
        const float validation_error = training_results.get_validation_error();

        const bool improved = isfinite(training_error) && isfinite(validation_error)
                           && validation_error < evaluation.validation_error;

        if (improved)
        {
            evaluation.training_error = training_error;
            evaluation.validation_error = validation_error;
        }

        on_trial(trial, training_error, validation_error, improved);
    }

    return evaluation;
}

ParameterSnapshot capture_parameter_snapshot(Network* network)
{
    network->copy_parameters_host();

    const auto& layers = network->get_layers();

    ParameterSnapshot snapshot;
    snapshot.layers.resize(layers.size());

    for (size_t i = 0; i < layers.size(); ++i)
    {
        const Layer::TiedWeight tie = layers[i]->get_tied_weight();
        const vector<TensorView>& views = layers[i]->get_parameter_views();

        auto& blocks = snapshot.layers[i];
        blocks.resize(views.size());

        for (size_t v = 0; v < views.size(); ++v)
        {
            if (views[v].empty() || (tie.source && v == tie.spec_index)) continue;

            blocks[v].shape = views[v].get_shape();
            blocks[v].values.assign(views[v].as<float>(), views[v].as<float>() + views[v].size());
        }
    }

    return snapshot;
}

void seed_parameters_from_snapshot(Network* network,
                                   const ParameterSnapshot& snapshot,
                                   const vector<Index>& input_row_map)
{
    if (snapshot.empty()) return;

    const bool was_on_device = network->get_parameters_device() == Device::CUDA;
    if (was_on_device) network->copy_parameters_host();

    const auto& layers = network->get_layers();
    const Index first_trainable = network->get_first_trainable_layer_index();
    const size_t common_layers = min(layers.size(), snapshot.layers.size());

    for (size_t i = 0; i < common_layers; ++i)
    {
        const Layer::TiedWeight tie = layers[i]->get_tied_weight();
        const vector<TensorView>& views = layers[i]->get_parameter_views();
        const auto& blocks = snapshot.layers[i];
        const size_t common_views = min(views.size(), blocks.size());

        for (size_t v = 0; v < common_views; ++v)
        {
            const ParameterSnapshot::Block& block = blocks[v];
            const TensorView& view = views[v];

            if (block.values.empty() || view.empty() || (tie.source && v == tie.spec_index))
                continue;

            if (view.get_shape() == block.shape)
            {
                ranges::copy(block.values, view.as<float>());
                continue;
            }

            if (view.get_shape().get_rank() == 1 && block.shape.get_rank() == 1)
            {
                const Index count = min(view.size(), Index(block.values.size()));
                copy_n(block.values.begin(), count, view.as<float>());
                continue;
            }

            if (view.get_shape().get_rank() != 2 || block.shape.get_rank() != 2) continue;

            MatrixMap destination = view.as_matrix();
            const Eigen::Map<const MatrixR> source(block.values.data(),
                                                   block.shape[0], block.shape[1]);

            const Index columns = min(destination.cols(), source.cols());

            if (Index(i) != first_trainable
                || ssize(input_row_map) != destination.rows())
            {
                const Index rows = min(destination.rows(), source.rows());
                destination.topLeftCorner(rows, columns) = source.topLeftCorner(rows, columns);
                continue;
            }

            for (Index row = 0; row < destination.rows(); ++row)
                if (input_row_map[row] >= 0 && input_row_map[row] < source.rows())
                    destination.row(row).head(columns) = source.row(input_row_map[row]).head(columns);
        }
    }

    if (was_on_device) network->copy_parameters_device();
}

void finalize_selected_model(Training* training,
                             Network* network,
                             const VectorR& optimal_parameters,
                             const Index folds_number,
                             const bool display,
                             const char* selected_label)
{
    if (optimal_parameters.size() == network->get_parameters_buffer_size())
        network->set_parameters(optimal_parameters);
    else if (folds_number > 1)
    {
        if (display) logging::info() << "Refitting the final model on all development samples.\n";
        refit_final_model_on_development(training, folds_number);
    }
    else
    {
        if (display) logging::info() << "Refitting the final model on the selected " << selected_label << ".\n";
        network->set_parameters_random();
        training->train();
    }
}

float read_json_float_alias(const Json* root, const string_view primary, const string_view legacy)
{
    return read_json_float(root, root->has(primary) ? primary : legacy);
}

long long read_json_index_alias(const Json* root, const string_view primary, const string_view legacy)
{
    return read_json_index(root, root->has(primary) ? primary : legacy);
}

FeatureScaling capture_input_scaling(Dataset* dataset)
{
    return dataset->calculate_used_feature_scaling(VariableRole::Input);
}

void apply_input_scaling(Network* network, FeatureScaling input_scaling)
{
    if (auto* endpoint = find_scaling_endpoint(*network, VariableRole::Input))
        apply_input_scaling(*endpoint, std::move(input_scaling));
}

void apply_input_scaling(FeatureScalingEndpoint& endpoint, FeatureScaling input_scaling)
{
    const FeatureScaling& current = endpoint.get_feature_scaling();
    input_scaling.min_range = current.min_range;
    input_scaling.max_range = current.max_range;
    endpoint.set_feature_scaling(input_scaling);
}

}
