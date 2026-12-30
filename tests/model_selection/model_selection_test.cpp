// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"

#include "opennn/core/json.h"
#include "opennn/core/configuration.h"
#include "opennn/core/device_backend.h"
#include "opennn/dataset/dataset.h"
#include "opennn/dataset/tabular_dataset.h"
#include "opennn/model_selection/cross_validation.h"
#include "opennn/model_selection/selection_utilities.h"
#include "opennn/training/training.h"
#include "opennn/model_selection/model_selection.h"
#include "opennn/models/models.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/network/layers/scaling_layer.h"
#include "opennn/model_selection/growing_neurons.h"
#include "opennn/model_selection/growing_inputs.h"
#include "opennn/model_selection/genetic_algorithm.h"
#include "opennn/model_selection/input_selection.h"
#include "opennn/training/sgd.h"

using namespace opennn;

namespace
{

class InputSelectionProbe final : public InputSelection
{
public:
    using InputSelection::install_optimal_inputs;

    void configure(Network* network, Dataset* dataset, Index input_features)
    {
        configure_network_inputs(network, dataset, input_features);
    }

    Index get_minimum_inputs_number() const override { return 1; }
    Index get_maximum_inputs_number() const override { return 1; }
    InputSelectionResult perform_input_selection() override { return {}; }
    void from_JSON(const Json&) override {}
    void to_JSON(Json&) const override {}
};

}

TEST(ModelSelectionTest, DefaultConstructor)
{
    ModelSelection model_selection;
}

TEST(ModelSelectionTest, GeneralConstructor)
{
    Training training;

    ModelSelection model_selection(&training);
}

TEST(ModelSelectionTest, InputSelectionConfigurationRoundTrips)
{
    Training training;
    ModelSelection selection(&training);
    Json document;
    selection.to_JSON(document);
    const Json& configuration = document.at("ModelSelection");
    EXPECT_FALSE(configuration.has("InputsSelection"));
    const Json& input = configuration.at("InputSelection");
    EXPECT_EQ(input.at("InputSelectionMethod").as_string(), "GrowingInputs");
    EXPECT_TRUE(input.has("GrowingInputs"));

    ModelSelection restored(&training);
    restored.from_JSON(Json::parse(document.dump()));
    EXPECT_EQ(restored.get_input_selection_name(), "GrowingInputs");
    EXPECT_EQ(restored.get_training(), &training);
    Json restored_writer;
    restored.to_JSON(restored_writer);
    EXPECT_EQ(restored_writer.dump(), document.dump());
}

TEST(ModelSelectionTest, RunsTheConfiguredStrategiesAfterLoading)
{
    for (const string method : {"GrowingInputs", "GeneticAlgorithm"})
    {
        TabularDataset dataset(30, {2}, {1});
        dataset.set_data_random();
        dataset.split_samples_random();
        ApproximationNetwork network({2}, {3}, {1});
        Training training(&network, &dataset);
        training.get_optimization_algorithm()->set_display(false);
        training.get_optimization_algorithm()->set_maximum_epochs(1);

        ModelSelection selection(&training);
        Json writer;
        selection.to_JSON(writer);
        Json config = writer.at("ModelSelection");
        Json& neurons = config["NeuronSelection"]["GrowingNeurons"];
        neurons.set("MaximumEpochsNumber", 1);
        neurons.set("TrialsNumber", 1);
        auto strategy = create_input_selection(method);
        strategy->set(&training);
        strategy->set_maximum_epochs(1);
        strategy->set_maximum_inputs_number(2);
        if (auto* genetic = dynamic_cast<GeneticAlgorithm*>(strategy.get()))
            genetic->set_individuals_number(4);
        Json settings;
        strategy->to_JSON(settings);
        Json& input = config["InputSelection"];
        input.set("InputSelectionMethod", method);
        input.set(method, settings.at(method));
        selection.from_JSON(Json::wrap("ModelSelection", config));

        EXPECT_EQ(selection.get_input_selection_name(), method);
        EXPECT_EQ(selection.perform_neurons_selection().optimal_neurons_number, 1);
        EXPECT_FALSE(selection.perform_input_selection().optimal_input_variable_names.empty());
    }
}

TEST(ModelSelectionTest, OrderedDatasetsProduceContiguousFolds)
{
    TabularDataset dataset(8, {1}, {1});
    dataset.configure_forecasting(2);
    dataset.set_sample_roles(SampleRole::Training);

    Network network;
    Training training(&network, &dataset);

    const vector<vector<Index>> folds =
        build_fold_partition(&training, 3, 17);

    ASSERT_EQ(folds.size(), 3);
    EXPECT_EQ(folds[0], vector<Index>({0, 1}));
    EXPECT_EQ(folds[1], vector<Index>({2, 3, 4}));
    EXPECT_EQ(folds[2], vector<Index>({5, 6, 7}));
}

TEST(ModelSelectionTest, SmallStratifiedPartitionsHaveBalancedNonemptyFolds)
{
    TabularDataset dataset(4, {1}, {1});
    MatrixR data(4, 2);
    data << 0, 0, 1, 0, 2, 1, 3, 1;
    dataset.set_data(data);
    dataset.set_sample_roles(SampleRole::Training);
    Network network;
    Training training(&network, &dataset);

    for (const Index count : {Index(2), Index(3), Index(4)})
    {
        const auto folds = build_fold_partition(&training, count, 17);
        EXPECT_EQ(folds, build_fold_partition(&training, count, 17));
        vector<Index> samples;
        size_t smallest = 4;
        size_t largest = 0;
        for (const auto& fold : folds)
        {
            EXPECT_FALSE(fold.empty());
            smallest = min(smallest, fold.size());
            largest = max(largest, fold.size());
            samples.insert(samples.end(), fold.begin(), fold.end());
        }
        EXPECT_LE(largest - smallest, 1u);
        ranges::sort(samples);
        EXPECT_EQ(samples, vector<Index>({0, 1, 2, 3}));
    }
    for (const Index count : {Index(-1), Index(0), Index(1), Index(5)})
        EXPECT_THROW(build_fold_partition(&training, count), runtime_error);
}

TEST(ModelSelectionTest, InvalidPartitionsAreRejectedBeforeTraining)
{
    TabularDataset dataset(5, {1}, {1});
    dataset.set_sample_roles(SampleRole::Training);
    dataset.set_sample_role(4, SampleRole::Testing);
    ApproximationNetwork network({1}, {}, {1});
    const VectorR original_parameters = network.get_parameters_map();
    const auto original_roles = dataset.get_sample_roles();
    Training training(&network, &dataset);
    const vector<vector<vector<Index>>> invalid_partitions = {
        {}, {{0, 1, 2, 3}}, {{0, 1}, {2, 3}, {}},
        {{0, 0, 1}, {2, 3}}, {{0, 1}, {1, 2, 3}},
        {{0, 1}, {2}}, {{0, 1}, {2, 3, 4}},
        {{0, 1}, {2, 3, -1}}, {{0, 1}, {2, 3, 5}}
    };
    for (const auto& partition : invalid_partitions)
    {
        EXPECT_THROW(evaluate_folds(&training, partition), runtime_error);
        EXPECT_EQ(dataset.get_sample_roles(), original_roles);
        EXPECT_TRUE(network.get_parameters_map().isApprox(original_parameters, 0.0f));
    }
}

// Neural Designer stores the result of evaluate_folds as a FoldEvaluation.
static_assert(is_same_v<decltype(evaluate_folds(nullptr, {})), FoldEvaluation>);

TEST(ModelSelectionTest, SmallCrossValidationMeasuresEveryFold)
{
    TabularDataset dataset(4, {1}, {1});
    MatrixR data(4, 2);
    data << 0, 0, 1, 0, 2, 1, 3, 1;
    dataset.set_data(data);
    dataset.set_variable_scalers("None");
    dataset.set_sample_roles(SampleRole::Training);
    ApproximationNetwork network({1}, {}, {1});
    Training training(&network, &dataset);
    training.set_optimization_algorithm("SGD");
    auto* optimizer = dynamic_cast<SGD*>(training.get_optimization_algorithm());
    ASSERT_NE(optimizer, nullptr);
    optimizer->set_initial_learning_rate(0.0f);
    optimizer->set_maximum_epochs(1);
    optimizer->set_display(false);
    vector<float> errors;
    optimizer->post_epoch_callback = [&](Index, float, float validation_error, Network*)
    {
        EXPECT_GT(dataset.get_samples_number(SampleRole::Validation), 0);
        EXPECT_GT(dataset.get_samples_number(SampleRole::Training), 0);
        EXPECT_TRUE(isfinite(validation_error));
        errors.push_back(validation_error);
    };

    const auto result = evaluate_folds(&training, build_fold_partition(&training, 3));
    ASSERT_EQ(errors.size(), 3u);
    EXPECT_NEAR(result.validation_error, (errors[0] + errors[1] + errors[2]) / 3.0f, 1e-6f);
    EXPECT_EQ(dataset.get_samples_number(SampleRole::Training), 4);
    EXPECT_EQ(dataset.get_samples_number(SampleRole::Validation), 0);
}

TEST(ModelSelectionTest, CrossValidationRefitsOnceWithTheWinningCandidatesMeanEpochs)
{
    TabularDataset dataset(5, {1}, {1});
    dataset.set_data_constant(0.0f);
    dataset.set_variable_scalers("None");
    dataset.set_sample_roles(SampleRole::Training);
    dataset.set_sample_role(3, SampleRole::Validation);
    dataset.set_sample_role(4, SampleRole::Testing);

    ApproximationNetwork network({1}, {1}, {1});
    Training training(&network, &dataset);
    auto* optimizer = training.get_optimization_algorithm();
    optimizer->set_display(false);
    optimizer->set_batch_size(4);
    optimizer->set_maximum_epochs(4);
    optimizer->set_loss_goal(-1.0f);

    // One batch per epoch. The first candidate fits exactly at epochs 1 and 3
    // of its two folds. The second ties its own first epoch throughout.
    Index step = 0;
    optimizer->post_batch_callback = [&](Network* model)
    {
        ++step;
        const float value = step == 1 || step == 7 ? 0.0f : 0.25f;
        model->set_parameters(VectorR::Constant(model->get_parameters_buffer_size(), value));
    };
    vector<Index> epochs_per_fit;
    optimizer->post_epoch_callback = [&](Index epoch, float, float, Network*)
    {
        if (epoch == 0) epochs_per_fit.push_back(0);
        ++epochs_per_fit.back();
        if (epochs_per_fit.size() == 5)
            EXPECT_EQ(dataset.get_sample_indices(SampleRole::Training), (vector<Index>{0, 1, 2, 3}));
    };

    GrowingNeurons selection(&training);
    selection.set_display(false);
    selection.set_folds_number(2);
    selection.set_maximum_neurons(2);
    selection.set_validation_error_goal(-1.0f);
    EXPECT_EQ(selection.perform_neurons_selection().optimal_neurons_number, 1);
    EXPECT_EQ(epochs_per_fit, (vector<Index>{4, 4, 4, 4, 2}));
    EXPECT_EQ(optimizer->get_maximum_epochs(), 4);
    EXPECT_EQ(dataset.get_sample_indices(SampleRole::Training), (vector<Index>{0, 1, 2}));
    EXPECT_EQ(dataset.get_sample_indices(SampleRole::Validation), (vector<Index>{3}));
    EXPECT_EQ(dataset.get_sample_indices(SampleRole::Testing), (vector<Index>{4}));
}

TEST(ModelSelectionTest, MissingValidationCannotWinACandidateTrial)
{
    TabularDataset dataset(4, {1}, {1});
    dataset.set_data_constant(0.0f);
    dataset.set_variable_scalers("None");
    dataset.set_sample_roles(SampleRole::Training);
    ApproximationNetwork network({1}, {}, {1});
    Training training(&network, &dataset);
    training.get_optimization_algorithm()->set_maximum_epochs(1);
    training.get_optimization_algorithm()->set_display(false);
    bool observed = false;
    const auto result = evaluate_candidate(&training, {}, 1,
        [&](Index, float, float validation_error, bool improved)
        {
            observed = true;
            EXPECT_TRUE(isnan(validation_error));
            EXPECT_FALSE(improved);
        });
    EXPECT_TRUE(observed);
    EXPECT_EQ(result.validation_error, MAX);
}

namespace
{
void expect_candidate_scores_returned_model(Device device)
{
    Configuration::instance().set(device, Type::FP32);
    const ScopeExit reset_configuration([] { Configuration::instance().set(Device::CPU, Type::FP32); });
    for (bool restore_best : {false, true})
    {
        SCOPED_TRACE(testing::Message() << "restore=" << restore_best);
        TabularDataset dataset(6, {1}, {1});
        MatrixR values(6, 2);
        values << 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0;
        dataset.set_data(values);
        dataset.set_variable_scalers("None");
        dataset.set_sample_roles(vector<string>{"Training", "Training", "Training",
                                                "Validation", "Validation", "Validation"});
        ApproximationNetwork network({1}, {}, {1});
        Training training(&network, &dataset);
        training.set_loss("MeanSquaredError");
        training.set_optimization_algorithm("SGD");
        auto* optimizer = dynamic_cast<SGD*>(training.get_optimization_algorithm());
        ASSERT_NE(optimizer, nullptr);
        optimizer->set_initial_learning_rate(0.1f);
        optimizer->set_initial_decay(0.0f);
        optimizer->set_batch_size(2);
        optimizer->set_maximum_epochs(5);
        optimizer->set_validation_period(2);
        optimizer->set_display(false);
        optimizer->set_shuffle(false);
        optimizer->set_restore_best(restore_best);
        optimizer->set_cuda_graph(device == Device::CUDA);
        vector<float> training_errors;
        vector<float> validation_errors;
        optimizer->post_epoch_callback = [&](Index, float error, float validation_error, Network*)
        {
            training_errors.push_back(error);
            validation_errors.push_back(validation_error);
        };
        Index trials = 0;
        const CandidateEvaluation result = evaluate_candidate(
            &training, {}, 1,
            [&](Index trial, float error, float validation_error, bool improved)
            {
                ++trials;
                EXPECT_EQ(trial, 0);
                EXPECT_TRUE(improved);
                EXPECT_TRUE(isfinite(error));
                EXPECT_TRUE(isfinite(validation_error));
            },
            [&](Index) { network.set_parameters(VectorR::Zero(network.get_parameters_buffer_size())); });

        ASSERT_EQ(training_errors.size(), 5u);
        ASSERT_EQ(validation_errors.size(), 5u);
        EXPECT_EQ(trials, 1);
        EXPECT_GT(validation_errors.back(), validation_errors.front());
        const size_t reported_epoch = restore_best ? 0 : 4;
        EXPECT_FLOAT_EQ(result.training_error, training_errors[reported_epoch]);
        EXPECT_FLOAT_EQ(result.validation_error, validation_errors[reported_epoch]);
        const float prediction = network.calculate_outputs(MatrixR::Zero(1, 1))(0, 0);
        EXPECT_NEAR(result.validation_error, 0.5f * prediction * prediction, 1.0e-5f);
        EXPECT_FALSE(optimizer->get_cuda_graph_capture_failed());
    }
}
}

TEST(ModelSelectionTest, CandidateScoringMatchesRestorationWithSparseValidationCPU)
{
    expect_candidate_scores_returned_model(Device::CPU);
}

TEST(ModelSelectionTest, CandidateScoringMatchesRestorationWithSparseValidationCUDA)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    expect_candidate_scores_returned_model(Device::CUDA);
}

TEST(ModelSelectionTest, GrowingInputsRestoresBatchNormStatesAfterRecompile)
{
    TabularDataset dataset(4, {1}, {1});
    MatrixR data(4, 2);
    data << 0, 0, 1, 1, 2, 2, 3, 3;
    dataset.set_data(data);
    dataset.set_sample_roles(SampleRole::Training);
    dataset.set_sample_role(3, SampleRole::Validation);

    Network network;
    network.add_layer(make_unique<opennn::Dense>(Shape{1}, Shape{1}, "Identity", BatchNormalization::Yes));
    network.compile();
    const VectorR states = VectorR::LinSpaced(network.get_states_buffer_size(), 2.0f, 4.0f);
    ASSERT_GT(states.size(), 0);

    Training training(&network, &dataset);
    auto* optimizer = training.get_optimization_algorithm();
    optimizer->set_maximum_epochs(1);
    optimizer->post_batch_callback = [&](Network* model) { model->set_states(states); };

    GrowingInputs selection(&training);
    selection.set_display(false);
    selection.set_trials_number(1);
    selection.perform_input_selection();
    ASSERT_EQ(network.get_states_buffer_size(), states.size());
    EXPECT_TRUE(Eigen::Map<const VectorR>(network.get_states_data(), states.size()).isApprox(states, 0.0f));
}

TEST(ModelSelectionTest, GrowingSelectorsRequireValidationBeforeChangingTheModel)
{
    TabularDataset dataset(4, {1}, {1});
    dataset.set_sample_roles(SampleRole::Training);
    ApproximationNetwork network({1}, {2}, {1});
    const VectorR original_parameters = network.get_parameters_map();
    const auto original_inputs = dataset.get_variable_indices(VariableRole::Input);
    Training training(&network, &dataset);
    GrowingInputs inputs(&training);
    GrowingNeurons neurons(&training);
    EXPECT_THROW(inputs.perform_input_selection(), runtime_error);
    EXPECT_THROW(neurons.perform_neurons_selection(), runtime_error);
    EXPECT_EQ(dataset.get_variable_indices(VariableRole::Input), original_inputs);
    EXPECT_TRUE(network.get_parameters_map().isApprox(original_parameters, 0.0f));
}

TEST(ModelSelectionTest, SelectorsRejectMissingTrainingConfiguration)
{
    Training empty_training;
    for (Training* training : {static_cast<Training*>(nullptr), &empty_training})
    {
        GrowingInputs inputs(training);
        GrowingNeurons neurons(training);
        GeneticAlgorithm genetic(training);
        EXPECT_THROW(inputs.perform_input_selection(), runtime_error);
        EXPECT_THROW(neurons.perform_neurons_selection(), runtime_error);
        EXPECT_THROW(genetic.perform_input_selection(), runtime_error);
    }
}

TEST(ModelSelectionTest, ConfiguresForecastingInputsThroughDatasetContract)
{
    TabularDataset dataset(8, {2}, {1});
    dataset.set_variable_names({"temperature", "pressure", "target"});
    dataset.configure_forecasting(3);

    ForecastingNetwork network({3, 2}, {2}, {1});
    InputSelectionProbe input_selection;
    input_selection.configure(&network, &dataset, 2);

    EXPECT_EQ(network.get_input_shape(), (Shape{3, 2}));
    const vector<Variable>& input_variables = network.get_input_variables();
    ASSERT_EQ(input_variables.size(), 6);
    EXPECT_EQ(input_variables.front().name, "temperature_lag0");
    EXPECT_EQ(input_variables.back().name, "pressure_lag2");
}

TEST(ModelSelectionTest, AppliesInputScalingThroughEndpointContract)
{
    ApproximationNetwork network({2}, {}, {1});
    auto* const endpoint = dynamic_cast<Scaling*>(
        network.get_layers().front().get());
    ASSERT_NE(endpoint, nullptr);

    FeatureScaling current = endpoint->get_feature_scaling();
    current.min_range = -2.0f;
    current.max_range = 2.0f;
    endpoint->set_feature_scaling(current);

    FeatureScaling selected;
    selected.descriptives = {
        Descriptives(1.0f, 3.0f, 2.0f, 1.0f),
        Descriptives(2.0f, 6.0f, 4.0f, 2.0f)};
    selected.scalers = {
        ScalerMethod::MeanStandardDeviation,
        ScalerMethod::MinimumMaximum};

    apply_input_scaling(&network, selected);

    const FeatureScaling actual = endpoint->get_feature_scaling();
    EXPECT_EQ(actual.scalers, selected.scalers);
    EXPECT_FLOAT_EQ(actual.descriptives[0].minimum, 1.0f);
    EXPECT_FLOAT_EQ(actual.descriptives[1].maximum, 6.0f);
    EXPECT_FLOAT_EQ(actual.min_range, -2.0f);
    EXPECT_FLOAT_EQ(actual.max_range, 2.0f);
}

TEST(ModelSelectionTest, InputScalingOnlyConfiguresAnExternalEndpoint)
{
    FeatureScaling selected{{Descriptives(10, 20, 15, 2)}, {ScalerMethod::MinimumMaximum}};
    Network network;
    network.add_layer(make_unique<opennn::Dense>(Shape{1}, Shape{1}, "Identity"));
    network.add_layer(make_unique<Scaling>(Shape{1}, ScalerMethod::None));
    EXPECT_NO_THROW(apply_input_scaling(&network, selected));
    struct DatasetWithoutScaling : TabularDataset
    {
        using TabularDataset::TabularDataset;
        FeatureScaling calculate_used_feature_scaling(VariableRole role) const override
        {
            return Dataset::calculate_used_feature_scaling(role);
        }
    };
    DatasetWithoutScaling dataset(2, {1}, {1});
    InputSelectionProbe selection;
    EXPECT_NO_THROW(selection.install_optimal_inputs(&network, &dataset, {0}, {1}, {}));
    EXPECT_EQ(static_cast<Scaling&>(*network.get_layer(1)).get_scalers().front(), ScalerMethod::None);

    Network two_inputs;
    two_inputs.add_layer(make_unique<Scaling>(Shape{1}), {-2});
    EXPECT_EQ(find_scaling_endpoint(two_inputs, VariableRole::Input, -1), nullptr);
    EXPECT_NE(find_scaling_endpoint(two_inputs, VariableRole::Input, -2), nullptr);
    EXPECT_EQ(find_scaling_endpoint(two_inputs, VariableRole::Target), nullptr);
}

TEST(InputSelectionFactoryTest, EveryNameConstructs)
{
    for (const char* name : {"GeneticAlgorithm", "GrowingInputs"})
        EXPECT_NE(create_input_selection(name), nullptr) << name;

    EXPECT_THROW(create_input_selection("Unknown"), runtime_error);
}
