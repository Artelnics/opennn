// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/model_selection/cross_validation.h"

#include <cmath>
#include <random>
#include <set>

#include "opennn/dataset/dataset.h"
#include "opennn/network/network.h"
#include "opennn/training/optimizer.h"
#include "opennn/training/training.h"

namespace opennn
{

static vector<Index> development_samples(const Dataset& dataset)
{
    auto samples = dataset.get_sample_indices(SampleRole::Training);
    const auto validation = dataset.get_sample_indices(SampleRole::Validation);
    samples.insert(samples.end(), validation.begin(), validation.end());
    return samples;
}

vector<vector<Index>> build_fold_partition(Training* training, Index folds_number, Index folds_seed)
{
    throw_if(!training || !training->get_dataset(),
             "Cross-validation requires a training configuration with a dataset.");
    Dataset* dataset = training->get_dataset();
    const Index k = folds_number;

    auto development = development_samples(*dataset);

    throw_if(k < 2 || k > ssize(development),
             "Cross-validation requires between 2 and {} nonempty folds; requested {}.",
             development.size(), k);

    vector<vector<Index>> folds(static_cast<size_t>(k));

    auto deal_blocks = [&folds, k](const vector<Index>& items)
    {
        const Index n = ssize(items);
        for (Index f = 0; f < k; ++f)
            for (Index j = f * n / k; j < (f + 1) * n / k; ++j)
                folds[size_t(f)].push_back(items[j]);
    };

    size_t next_fold = 0;
    auto deal_round_robin = [&folds, k, &next_fold](const vector<Index>& items)
    {
        for (const Index sample : items)
        {
            folds[next_fold].push_back(sample);
            next_fold = (next_fold + 1) % size_t(k);
        }
    };

    if (dataset->sample_order_matters())
    {
        ranges::sort(development);
        deal_blocks(development);
        return folds;
    }

    mt19937 rng(static_cast<unsigned>(folds_seed));
    const vector<Index> target_features = dataset->get_feature_indices(VariableRole::Target);

    if (target_features.size() == 1 && !development.empty())
    {
        const MatrixR& data = dataset->get_data();
        const Index tcol = target_features[0];

        double target_sum = 0.0;
        for (const Index s : development) target_sum += double(data(s, tcol));
        const float threshold = float(target_sum / double(development.size()));

        vector<Index> positives, negatives;
        for (const Index s : development)
            (data(s, tcol) > threshold ? positives : negatives).push_back(s);

        shuffle(positives.begin(), positives.end(), rng);
        shuffle(negatives.begin(), negatives.end(), rng);
        deal_round_robin(positives);
        deal_round_robin(negatives);
    }
    else
    {
        shuffle(development.begin(), development.end(), rng);
        deal_blocks(development);
    }

    return folds;
}

CandidateEvaluation evaluate_folds(Training* training, const vector<vector<Index>>& fold_partition)
{
    throw_if(!training || !training->get_dataset() || !training->get_network()
             || !training->get_optimization_algorithm(),
             "Cross-validation requires a dataset, network and optimizer.");
    Dataset* dataset = training->get_dataset();
    Network* network = training->get_network();
    const Index k = ssize(fold_partition);
    throw_if(k < 2, "Cross-validation requires at least two nonempty folds.");

    const auto eligible = development_samples(*dataset);
    std::set<Index> remaining(eligible.begin(), eligible.end());
    for (const auto& fold : fold_partition)
    {
        throw_if(fold.empty(), "Cross-validation folds cannot be empty.");
        for (Index sample : fold)
            throw_if(!remaining.erase(sample),
                     "Cross-validation sample {} is ineligible or repeated.", sample);
    }
    throw_if(!remaining.empty(), "Cross-validation folds must cover every training and validation sample.");

    double validation_error_sum = 0.0;
    double training_error_sum = 0.0;
    Index epochs_sum = 0;

    vector<Index> training_indices;
    training_indices.reserve(eligible.size());
    for (Index held_out = 0; held_out < k; ++held_out)
    {
        training_indices.clear();
        for (Index i = 0; i < k; ++i)
        {
            if (i == held_out) continue;
            const auto& fold = fold_partition[i];
            training_indices.insert(training_indices.end(), fold.begin(), fold.end());
        }

        FoldScope scope(*dataset, training_indices, fold_partition[held_out]);
        network->set_parameters_random();
        const TrainingResult training_results = training->train();

        validation_error_sum += training_results.get_validation_error();
        training_error_sum += training_results.get_training_error();

        const Index fold_epochs = training_results.restored_epoch
            ? *training_results.restored_epoch + 1
            : training_results.get_epochs_number();

        epochs_sum += max<Index>(fold_epochs, Index(1));
    }

    return {isfinite(training_error_sum) ? float(training_error_sum / k) : MAX,
            isfinite(validation_error_sum) ? float(validation_error_sum / k) : MAX,
            max<Index>(epochs_sum / k, 1)};
}

void refit_on_development(Training* training, Index final_epochs)
{
    Dataset* dataset = training->get_dataset();
    Network* network = training->get_network();
    Optimizer* optimizer = training->get_optimization_algorithm();

    const auto development = development_samples(*dataset);

    const Index saved_epochs = optimizer->get_maximum_epochs();
    optimizer->set_maximum_epochs(final_epochs);

    ScopeExit epochs_cleanup([optimizer, saved_epochs] { optimizer->set_maximum_epochs(saved_epochs); });

    FoldScope scope(*dataset, development, {});
    network->set_parameters_random();
    training->train();
}

}
