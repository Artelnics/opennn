// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"

#include "opennn/core/configuration.h"
#include "opennn/core/device_backend.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/network/layers/scaling_layer.h"
#include "opennn/models/models.h"
#include "opennn/dataset/dataset.h"
#include "opennn/dataset/text_dataset.h"
#include "opennn/dataset/tabular_dataset.h"
#include "opennn/training/adam.h"
#include "opennn/training/levenberg_marquardt.h"
#include "opennn/training/optimizer.h"
#include "opennn/training/quasi_newton.h"
#include "opennn/training/sgd.h"
#include "opennn/training/training.h"

#include <fstream>

using namespace opennn;

namespace
{

class TrainingArtifactProbe final : public Optimizer
{
public:

    using Optimizer::Optimizer;

    void prepare() { prepare_training_artifacts(); }

    auto prepared_inputs()
    {
        FullBatchContext context;
        prepare_full_batch_training(context, "");
        return tuple{context.forward.get_execution_start_layer(),
                     context.validation->get_execution_start_layer(),
                     context.training_batch->get_inputs().front().as<float>()[0],
                     context.validation_batch->get_inputs().front().as<float>()[0]};
    }
};

}

// The optimizer's own JSON without some keys, as an older or hand-written file would be.
static Json json_without(const Optimizer& optimizer, std::initializer_list<string_view> missing_keys)
{
    Json document;
    optimizer.to_JSON(document);
    std::erase_if(document[optimizer.get_name()].as_object(), [&](const auto& member)
    {
        return std::ranges::find(missing_keys, member.first) != missing_keys.end();
    });
    return document;
}

static Json written_json(const Optimizer& optimizer)
{
    Json document;
    optimizer.to_JSON(document);
    return document;
}

TEST(Training, ScalingIsDelegatedWhenABranchReadsTheOriginalInput)
{
    for (bool raw_branch : {false, true})
    {
        TabularDataset dataset(2, {1}, {1});
        MatrixR data(2, 2);
        data << 5, 0, 7, 0;
        dataset.set_data(data);
        dataset.set_sample_roles("Training");
        dataset.set_sample_role(1, SampleRole::Validation);
        dataset.set_variable_scalers("MeanStandardDeviation");
        Network network;
        auto scale = make_unique<Scaling>(Shape{1}, ScalerMethod::MeanStandardDeviation);
        scale->set_descriptives({Descriptives(0, 10, 5, 2)});
        network.add_layer(std::move(scale));
        network.add_layer(make_unique<opennn::Dense>(Shape{1}, Shape{1}, "Identity"), {raw_branch ? -1 : 0});
        network.compile(Device::CPU);
        Loss loss(&network, &dataset);
        TrainingArtifactProbe optimizer(&loss);
        optimizer.set_display(false);
        optimizer.set_refit_scaling(false);
        const auto [training_start, validation_start, training, validation] = optimizer.prepared_inputs();
        EXPECT_EQ(training_start, raw_branch ? 0 : 1);
        EXPECT_EQ(validation_start, training_start);
        EXPECT_FLOAT_EQ(training, raw_branch ? 5 : 0);
        EXPECT_FLOAT_EQ(validation, raw_branch ? 7 : 1);
    }
}

TEST(Training, MiniBatchAndFullBatchKeepNamesAndFitScalingOnlyOnTrainingRows)
{
    for (const string method : {"Adam", "QuasiNewton"})
    {
        SCOPED_TRACE(method);
        TabularDataset dataset(5, {1}, {1});
        MatrixR data(5, 2);
        data << 2, 12, 4, 14, 6, 16, 8, 18, 100, 120;
        dataset.set_data(data);
        dataset.set_variable_names({"flow", "pressure"});
        dataset.set_variable_scalers("MeanStandardDeviation");
        dataset.set_sample_roles(SampleRole::Training);
        dataset.set_sample_role(4, SampleRole::Validation);

        ApproximationNetwork network({1}, {2}, {1});
        Training training(&network, &dataset);
        training.set_optimization_algorithm(method);
        Optimizer* optimizer = training.get_optimization_algorithm();
        if (method == "Adam") optimizer->set_batch_size(2);
        optimizer->set_maximum_epochs(1);
        optimizer->set_display(false);
        training.train();

        EXPECT_EQ(network.get_input_feature_names(), (vector<string>{"flow"}));
        EXPECT_EQ(network.get_output_feature_names(), (vector<string>{"pressure"}));
        const Scaling* input = find_scaling_endpoint(network, VariableRole::Input);
        const Scaling* target = find_scaling_endpoint(network, VariableRole::Target);
        ASSERT_NE(input, nullptr);
        ASSERT_NE(target, nullptr);
        ASSERT_EQ(input->get_descriptives().size(), 1u);
        ASSERT_EQ(target->get_descriptives().size(), 1u);
        EXPECT_FLOAT_EQ(input->get_descriptives().front().mean, 5.0f);
        EXPECT_FLOAT_EQ(target->get_descriptives().front().mean, 15.0f);

        float raw_input = 0, raw_target = 0;
        dataset.fill_inputs({0}, {0}, &raw_input, FillMode::Training);
        dataset.fill_targets({0}, {1}, &raw_target, FillMode::Training);
        EXPECT_FLOAT_EQ(raw_input, 2.0f);
        EXPECT_FLOAT_EQ(raw_target, 12.0f);
    }
}

TEST(Training, FullBatchStopsBeforeTheNextLevenbergMarquardtStep)
{
    TabularDataset dataset(3, {1}, {1});
    MatrixR data(3, 2);
    data << 0, 1, 0, 1, 0, 3;
    dataset.set_data(data);
    dataset.set_variable_scalers("None");
    dataset.set_sample_roles(SampleRole::Training);
    dataset.set_sample_role(2, SampleRole::Validation);

    for (const bool newton : {false, true})
    {
        Network network;
        network.add_layer(make_unique<opennn::Dense>(Shape{1}, Shape{1}, "Identity"));
        network.compile(Device::CPU);
        network.get_parameters_map().setZero();
        Loss loss(&network, &dataset);
        loss.set_error(Loss::Error::MeanSquaredError);
        loss.set_regularization(Loss::Regularization::NoRegularization);
        const auto optimizer = create_optimizer(newton ? "QuasiNewton" : "LevenbergMarquardt");
        SCOPED_TRACE(optimizer->get_name());
        optimizer->set(&loss);
        optimizer->set_display(false);
        optimizer->set_restore_best(false);
        optimizer->set_maximum_epochs(1);
        optimizer->set_maximum_time(0.0f);
        optimizer->set_loss_goal(newton ? 0.25f : 2.0f);

        // Quasi-Newton fits the bias to 1 before validation. LM stops at the initial weights.
        const auto result = optimizer->train();
        ASSERT_EQ(result.get_epochs_number(), 1);
        EXPECT_FLOAT_EQ(result.get_training_error(), newton ? 0.5f : 1.0f);
        EXPECT_FLOAT_EQ(result.loss, newton ? 0.0f : 1.0f);
        EXPECT_FLOAT_EQ(result.get_validation_error(), newton ? 2.0f : 9.0f);
        EXPECT_FLOAT_EQ(network.get_parameters_map().sum(), newton ? 1.0f : 0.0f);
        EXPECT_EQ(result.stopping_condition, newton ? StoppingCondition::MaximumTime : StoppingCondition::LossGoal);
    }
}

TEST(Training, OnlyMeasuredValidationTiesCountTowardsEarlyStopping)
{
    // A perfect fit to the training rows keeps the validation error constant.
    TabularDataset dataset(5, {1}, {1});
    MatrixR data = MatrixR::Zero(5, 2);
    data(4, 1) = 1.0f;
    dataset.set_data(data);
    dataset.set_variable_scalers("None");
    dataset.set_sample_roles(SampleRole::Training);
    dataset.set_sample_role(4, SampleRole::Validation);

    for (const string method : {"Adam", "QuasiNewton", "LevenbergMarquardt"})
        for (const bool direct : {false, true})
        for (const bool restore_best : {false, true})
        {
            SCOPED_TRACE(method + (direct ? " via Optimizer" : " via Training")
                         + (restore_best ? " with restoration" : " without restoration"));
            ApproximationNetwork network({1}, {}, {1});
            network.get_parameters_map().setZero();

            Training training(&network, &dataset);
            training.set_optimization_algorithm(method);
            Optimizer& optimizer = *training.get_optimization_algorithm();
            optimizer.set_display(false);
            optimizer.set_loss_goal(-1.0f);
            optimizer.set_maximum_epochs(8);
            optimizer.set_maximum_validation_failures(1);
            optimizer.set_validation_period(2);
            optimizer.set_restore_best(restore_best);
            if (auto* newton = dynamic_cast<QuasiNewton*>(&optimizer))
                newton->set_minimum_loss_decrease(-1.0f);
            else if (auto* lm = dynamic_cast<LevenbergMarquardt*>(&optimizer))
                lm->set_minimum_loss_decrease(-1.0f);
            else
                optimizer.set_batch_size(2);

            const float validation_error = method == "LevenbergMarquardt" ? 1.0f : 0.5f;
            Index callbacks = 0;
            optimizer.post_epoch_callback = [&](Index epoch, float error, float validation, Network* model)
            {
                EXPECT_EQ(epoch, callbacks);
                EXPECT_EQ(model, &network);
                EXPECT_FLOAT_EQ(error, 0.0f);
                // Between measurements the callback retains the last validation error.
                EXPECT_FLOAT_EQ(validation, validation_error);
                ++callbacks;
            };
            vector<pair<Index, float>> improvements;
            optimizer.post_best_callback = [&](Index epoch, float error) { improvements.emplace_back(epoch, error); };
            const TrainingResult result = direct ? optimizer.train() : training.train();

            // Full-batch methods validate every epoch. Adam skips epoch 1.
            const Index epochs = method == "Adam" ? 3 : 2;
            EXPECT_EQ(result.stopping_condition, StoppingCondition::MaximumValidationErrorIncreases);
            ASSERT_EQ(result.training_error_history.size(), epochs);
            EXPECT_TRUE(result.training_error_history.isZero());
            ASSERT_EQ(result.validation_error_history.size(), epochs);
            EXPECT_FLOAT_EQ(result.validation_error_history(0), validation_error);
            if (method == "Adam") EXPECT_TRUE(isnan(result.validation_error_history(1)));
            EXPECT_FLOAT_EQ(result.validation_error_history(epochs - 1), validation_error);
            EXPECT_EQ(callbacks, method == "Adam" ? epochs : 0);
            EXPECT_EQ(improvements, (vector<pair<Index, float>>{{0, validation_error}}));
            EXPECT_EQ(result.restored_epoch.has_value(), restore_best);
            if (restore_best) EXPECT_EQ(result.restored_epoch, 0);
        }
}

TEST(Training, ValidationImprovementResetsConsecutiveFailuresWithOrWithoutRestoration)
{
    TabularDataset dataset(2, {1}, {1});
    MatrixR data(2, 2);
    data << 0, 1, 0, 1.125f;
    dataset.set_data(data);
    dataset.set_sample_roles(SampleRole::Training);
    dataset.set_sample_role(1, SampleRole::Validation);

    Network network;
    network.add_layer(make_unique<opennn::Dense>(Shape{1}, Shape{1}, "Identity"));
    network.compile(Device::CPU);
    Loss loss(&network, &dataset);
    SGD optimizer(&loss);
    optimizer.set_display(false);
    optimizer.set_initial_learning_rate(1.5f);
    optimizer.set_initial_decay(0.0f);
    optimizer.set_maximum_epochs(6);
    optimizer.set_maximum_validation_failures(2);

    // Only the bias changes. The first two predictions (1.5 and 0.75) tie,
    // then 1.125 fits validation exactly before two consecutive failures.
    for (const bool restore_best : {false, true})
    {
        network.get_parameters_map().setZero();
        optimizer.set_restore_best(restore_best);
        vector<Index> improvements;
        optimizer.post_best_callback = [&](Index epoch, float) { improvements.push_back(epoch); };
        const auto result = optimizer.train();
        EXPECT_EQ(improvements, (vector<Index>{0, 2}));
        EXPECT_EQ(result.get_epochs_number(), 5);
        EXPECT_EQ(result.stopping_condition, StoppingCondition::MaximumValidationErrorIncreases);
        EXPECT_EQ(result.restored_epoch.has_value(), restore_best);
        if (restore_best) EXPECT_EQ(result.restored_epoch, 2);
        EXPECT_FLOAT_EQ(network.get_parameters_map().sum(), restore_best ? 1.125f : 1.03125f);
    }

    // Re-enabling restoration cannot recover a skipped snapshot or reuse the older one.
    network.get_parameters_map().setZero();
    optimizer.post_best_callback = [&](Index epoch, float) { optimizer.set_restore_best(epoch == 0); };
    optimizer.post_epoch_callback = [&](Index epoch, float, float, Network*)
    {
        if (epoch == 2) optimizer.set_restore_best(true);
    };
    EXPECT_FALSE(optimizer.train().restored_epoch.has_value());
    EXPECT_FLOAT_EQ(network.get_parameters_map().sum(), 1.03125f);
}

TEST(Training, DefaultConstructor)
{
    Training training;

    EXPECT_EQ(training.get_network(), nullptr);
    EXPECT_EQ(training.get_dataset(), nullptr);
}

TEST(Training, RejectedLossChangePreservesConfiguration)
{
    TabularDataset dataset(4, {2}, {1});
    ApproximationNetwork network({2}, {3}, {1});
    Training training(&network, &dataset);
    training.set_loss("MeanAbsoluteError");
    training.get_loss()->set_regularization("L1");
    const auto* optimizer = training.get_optimization_algorithm();

    EXPECT_THROW(training.set_loss("UnknownLoss"), runtime_error);
    EXPECT_EQ(training.get_loss()->get_error(), Loss::Error::MeanAbsoluteError);
    EXPECT_EQ(training.get_loss()->get_regularization_method(), "L1");
    EXPECT_EQ(optimizer->get_loss(), training.get_loss());

    training.set_loss("MeanSquaredError");
    EXPECT_EQ(training.get_loss()->get_error(), Loss::Error::MeanSquaredError);
    EXPECT_EQ(optimizer->get_loss(), training.get_loss());
}

TEST(Training, SerializesTrainingConfiguration)
{
    TabularDataset dataset(4, {2}, {1});
    ApproximationNetwork network({2}, {3}, {1});
    Training training(&network, &dataset);
    training.set_optimization_algorithm("Adam");
    auto* optimizer = dynamic_cast<Adam*>(training.get_optimization_algorithm());
    ASSERT_NE(optimizer, nullptr);
    optimizer->set_learning_rate(0.0125f);
    optimizer->set_maximum_epochs(3);
    optimizer->set_display(false);

    Json document;
    training.to_JSON(document);
    ASSERT_TRUE(document.has("Training"));
    EXPECT_FALSE(document.has("TrainingStrategy"));

    const filesystem::path path = filesystem::temp_directory_path() / "opennn_training_name_test.json";
    training.save(path);
    for (const bool from_file : {false, true})
    {
        Training restored(&network, &dataset);
        if (from_file) restored.load(path);
        else restored.from_JSON(document);
        EXPECT_EQ(restored.get_network(), &network);
        EXPECT_EQ(restored.get_dataset(), &dataset);
        EXPECT_EQ(restored.get_loss()->get_name(), training.get_loss()->get_name());
        const auto* restored_optimizer =
            dynamic_cast<const Adam*>(restored.get_optimization_algorithm());
        ASSERT_NE(restored_optimizer, nullptr);
        EXPECT_FLOAT_EQ(restored_optimizer->get_learning_rate(), 0.0125f);
        EXPECT_EQ(restored_optimizer->get_maximum_epochs(), 3);
        EXPECT_FALSE(restored_optimizer->get_display());
    }
    training.set_loss("MeanAbsoluteError");
    const Loss* active_loss = training.get_loss();
    const Optimizer* active_optimizer = training.get_optimization_algorithm();
    document["Training"]["Optimizer"]["OptimizationMethod"] = "UnknownOptimizer";
    document.save(path);
    EXPECT_THROW(training.from_JSON(document), runtime_error);
    EXPECT_EQ(training.get_loss(), active_loss);
    EXPECT_EQ(training.get_optimization_algorithm(), active_optimizer);
    EXPECT_THROW(training.load(path), runtime_error);
    EXPECT_EQ(training.get_loss(), active_loss);
    EXPECT_EQ(training.get_optimization_algorithm(), active_optimizer);
    EXPECT_EQ(training.get_loss()->get_error(), Loss::Error::MeanAbsoluteError);
    filesystem::remove(path);

    const Json previous =
        Json::wrap("TrainingStrategy", document.at("Training"));
    EXPECT_THROW(training.from_JSON(previous), runtime_error);
}

TEST(Training, SerializesRenamedOptimizers)
{
    TabularDataset dataset(4, {2}, {1});
    ApproximationNetwork network({2}, {3}, {1});
    for (const string name : {"Adam", "SGD", "LevenbergMarquardt", "QuasiNewton"})
    {
        SCOPED_TRACE(name);
        Training training(&network, &dataset);
        training.set_optimization_algorithm(name);
        training.get_optimization_algorithm()->set_maximum_epochs(7);
        Json document;
        training.to_JSON(document);
        const Json& optimizer_json = document.at("Training").at("Optimizer");
        EXPECT_EQ(optimizer_json.at("OptimizationMethod").as_string(), name);
        EXPECT_TRUE(optimizer_json.has(name));

        Training restored(&network, &dataset);
        restored.from_JSON(Json::parse(document.dump()));
        const Optimizer* optimizer = restored.get_optimization_algorithm();
        EXPECT_EQ(optimizer->get_name(), name);
        EXPECT_EQ(optimizer->get_maximum_epochs(), 7);
        if (name == "Adam")
            EXPECT_NE(dynamic_cast<const Adam*>(optimizer), nullptr);
        else if (name == "SGD")
            EXPECT_NE(dynamic_cast<const SGD*>(optimizer), nullptr);
        else if (name == "QuasiNewton")
            EXPECT_NE(dynamic_cast<const QuasiNewton*>(optimizer), nullptr);
        else
            EXPECT_NE(dynamic_cast<const LevenbergMarquardt*>(optimizer), nullptr);
    }

    Training training(&network, &dataset);
    EXPECT_THROW(training.set_optimization_algorithm("QuasiNewtonMethod"), runtime_error);
    EXPECT_THROW(training.set_optimization_algorithm("AdaptiveMomentEstimation"), runtime_error);
    EXPECT_THROW(training.set_optimization_algorithm("StochasticGradientDescent"), runtime_error);
}

TEST(Training, GeneralConstructor)
{
    TabularDataset dataset(10, {2}, {1});
    dataset.set_data_random();

    ApproximationNetwork network({2}, {3}, {1});

    Training training_1(&network, &dataset);

    EXPECT_EQ(training_1.get_network(), &network);
    EXPECT_EQ(training_1.get_dataset(), &dataset);
    EXPECT_EQ(network.get_task(), NetworkTask::Approximation);
    EXPECT_EQ(training_1.get_loss()->get_name(), "MeanSquaredError");
    EXPECT_EQ(training_1.get_optimization_algorithm()->get_name(),
              "Adam");
}

TEST(Training, UsesExplicitNetworkTask)
{
    TabularDataset dataset(10, {2}, {1});
    Network network;
    network.set_task(NetworkTask::LanguageModeling);

    Training training(&network, &dataset);

    EXPECT_EQ(training.get_loss()->get_name(), "CrossEntropyError3d");
    EXPECT_EQ(training.get_optimization_algorithm()->get_name(),
              "Adam");

    const auto* adam = dynamic_cast<const Adam*>(
        training.get_optimization_algorithm());
    ASSERT_NE(adam, nullptr);
    EXPECT_FLOAT_EQ(adam->get_learning_rate(), 0.0001f);
}

TEST(Training, ClassificationFamilyUsesOptimizerTaskDefaults)
{
    TabularDataset dataset(10, {2}, {2});
    Network network;
    network.set_task(NetworkTask::ImageClassification);

    Training training(&network, &dataset);

    EXPECT_EQ(training.get_loss()->get_name(), "CrossEntropy");
    EXPECT_EQ(training.get_optimization_algorithm()->get_name(),
              "Adam");
    EXPECT_EQ(training.get_optimization_algorithm()->get_maximum_epochs(), 100);
}

TEST(Training, DoesNotInferTaskFromTopology)
{
    TabularDataset dataset(10, {2}, {2});
    Network network;
    network.add_layer(
        make_unique<opennn::Dense>(Shape{2}, Shape{2}, "Softmax"));

    Training training(&network, &dataset);

    EXPECT_EQ(network.get_task(), NetworkTask::Generic);
    EXPECT_EQ(training.get_loss()->get_name(), "MeanSquaredError");
    EXPECT_EQ(training.get_optimization_algorithm()->get_name(),
              "Adam");
}

TEST(Training, ClassificationDefaultsUseDeclaredTask)
{
    TabularDataset binary_dataset(10, {2}, {1});
    ClassificationNetwork binary_network({2}, {3}, {1});
    Training binary_training(&binary_network, &binary_dataset);

    EXPECT_EQ(binary_network.get_task(), NetworkTask::Classification);
    EXPECT_EQ(binary_training.get_loss()->get_name(), "WeightedSquaredError");
    EXPECT_EQ(binary_training.get_optimization_algorithm()->get_name(),
              "QuasiNewton");

    TabularDataset multiclass_dataset(10, {2}, {3});
    ClassificationNetwork multiclass_network({2}, {3}, {3});
    Training multiclass_training(&multiclass_network, &multiclass_dataset);

    EXPECT_EQ(multiclass_training.get_loss()->get_name(), "CrossEntropy");
    EXPECT_EQ(multiclass_training.get_optimization_algorithm()->get_name(),
              "QuasiNewton");
}

TEST(Training, ChangingOptimizerKeepsTaskDefaults)
{
    TabularDataset dataset(10, {2}, {2});

    Network text_network;
    text_network.set_task(NetworkTask::TextClassification);
    Training text_training(&text_network, &dataset);
    for (const string name : {"SGD", "Adam", "SGD"})
    {
        SCOPED_TRACE(name);
        text_training.set_optimization_algorithm(name);
        EXPECT_EQ(text_training.get_optimization_algorithm()->get_maximum_epochs(), 100);
    }

    // An explicit setting after the change still wins, as Neural Designer relies on.
    text_training.get_optimization_algorithm()->set_maximum_epochs(75);
    EXPECT_EQ(text_training.get_optimization_algorithm()->get_maximum_epochs(), 75);

    Network language_network;
    language_network.set_task(NetworkTask::LanguageModeling);
    Training language_training(&language_network, &dataset);
    language_training.set_optimization_algorithm("SGD");
    language_training.set_optimization_algorithm("Adam");
    const auto* adam = dynamic_cast<const Adam*>(language_training.get_optimization_algorithm());
    ASSERT_NE(adam, nullptr);
    EXPECT_FLOAT_EQ(adam->get_learning_rate(), 0.0001f);
}

#ifdef OPENNN_HAS_CUDA
TEST(Training, ClassificationDefaultsToAdamOnGPU)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    Configuration::instance().set(Device::CUDA, Type::FP32);

    TabularDataset dataset(10, {2}, {1});
    ClassificationNetwork network({2}, {3}, {1});
    ASSERT_TRUE(network.is_gpu());
    Training training(&network, &dataset);

    // Quasi-Newton trains on the host only and throws on a GPU network.
    EXPECT_EQ(training.get_loss()->get_name(), "WeightedSquaredError");
    EXPECT_EQ(training.get_optimization_algorithm()->get_name(), "Adam");

    Configuration::instance().set(Device::CPU, Type::FP32);
}
#endif

TEST(Training, OptimizerJsonKeepsCurrentValuesForMissingKeys)
{
    TabularDataset dataset(4, {2}, {1});
    ApproximationNetwork network({2}, {3}, {1});
    Loss loss(&network, &dataset);

    // Levenberg-Marquardt threw without DampingParameterFactor; it keeps its 10.
    LevenbergMarquardt levenberg_marquardt(&loss);
    LevenbergMarquardt restored_levenberg_marquardt(&loss);
    ASSERT_NO_THROW(restored_levenberg_marquardt.from_JSON(
        json_without(levenberg_marquardt, {"DampingParameterFactor"})));
    EXPECT_FLOAT_EQ(float(written_json(restored_levenberg_marquardt)
                              .at("LevenbergMarquardt").at("DampingParameterFactor").as_double()),
                    10.0f);

    // Quasi-Newton's minimum loss decrease fell from 1e-6 to zero.
    QuasiNewton quasi_newton(&loss);
    QuasiNewton restored_quasi_newton(&loss);
    restored_quasi_newton.from_JSON(json_without(quasi_newton, {"MinimumLossDecrease"}));
    EXPECT_FLOAT_EQ(float(written_json(restored_quasi_newton)
                              .at("QuasiNewton").at("MinimumLossDecrease").as_double()),
                    1.0e-6f);

    Adam adam(&loss);
    Adam restored_adam(&loss);
    restored_adam.set_batch_size(32);
    restored_adam.from_JSON(json_without(adam, {"BatchSize"}));
    EXPECT_EQ(restored_adam.get_batch_size(), 32);

    // SGD reads the legacy ApplyMomentum flag only when Momentum is missing.
    SGD sgd(&loss);
    sgd.set_momentum(0.7f);
    SGD restored_sgd(&loss);
    restored_sgd.set_batch_size(32);
    restored_sgd.from_JSON(json_without(sgd, {"BatchSize", "Momentum"}));
    EXPECT_EQ(restored_sgd.get_batch_size(), 32);
    EXPECT_FLOAT_EQ(float(written_json(restored_sgd).at("SGD").at("Momentum").as_double()), 0.9f);

    restored_sgd.set_momentum(0.25f);
    restored_sgd.from_JSON(json_without(sgd, {"Momentum", "ApplyMomentum"}));
    EXPECT_FLOAT_EQ(float(written_json(restored_sgd).at("SGD").at("Momentum").as_double()), 0.25f);

    QuasiNewton common(&loss);
    common.from_JSON(json_without(quasi_newton, {"MaximumEpochsNumber", "MaximumTime"}));
    EXPECT_EQ(common.get_maximum_epochs(), 1000);
}

TEST(Training, OptimizerJsonRoundTripsEveryField)
{
    TabularDataset dataset(4, {2}, {1});
    ApproximationNetwork network({2}, {3}, {1});
    Loss loss(&network, &dataset);

    LevenbergMarquardt levenberg_marquardt(&loss);
    levenberg_marquardt.set_damping_parameter_factor(4.0f);
    levenberg_marquardt.set_minimum_loss_decrease(1.0e-3f);

    QuasiNewton quasi_newton(&loss);
    quasi_newton.set_minimum_loss_decrease(1.0e-4f);

    Adam adam(&loss);
    adam.set_batch_size(16);
    adam.set_learning_rate(0.02f);
    adam.set_beta_1(0.8f);
    adam.set_beta_2(0.99f);
    adam.set_epsilon(1.0e-7f);
    adam.set_bf16_first_moment(false);

    SGD sgd(&loss);
    sgd.set_batch_size(8);
    sgd.set_initial_learning_rate(0.02f);
    sgd.set_initial_decay(0.01f);
    sgd.set_momentum(0.5f);
    sgd.set_nesterov(true);

    for (Optimizer* optimizer : vector<Optimizer*>{&levenberg_marquardt, &quasi_newton, &adam, &sgd})
    {
        SCOPED_TRACE(optimizer->get_name());
        optimizer->set_maximum_epochs(7);
        optimizer->set_loss_goal(1.0e-3f);
        optimizer->set_maximum_time(60.0f);

        const string written = written_json(*optimizer).dump();
        const unique_ptr<Optimizer> restored = create_optimizer(optimizer->get_name());
        restored->from_JSON(Json::parse(written));
        EXPECT_EQ(written_json(*restored).dump(), written);
    }
}

TEST(Training, RebindsLossDependencies)
{
    TabularDataset first_dataset(10, {2}, {1});
    TabularDataset second_dataset(10, {2}, {1});
    ApproximationNetwork first_network({2}, {3}, {1});
    ApproximationNetwork second_network({2}, {3}, {1});

    Training training(&first_network, &first_dataset);
    training.set_network(&second_network);
    training.set_dataset(&second_dataset);

    ASSERT_NE(training.get_loss(), nullptr);
    EXPECT_EQ(training.get_loss()->get_network(), &second_network);
    EXPECT_EQ(training.get_loss()->get_dataset(), &second_dataset);

    training.set();
    EXPECT_EQ(training.get_loss(), nullptr);
    EXPECT_EQ(training.get_optimization_algorithm(), nullptr);
}

TEST(Training, InitializesWhenNetworkIsSetLater)
{
    TabularDataset dataset(10, {2}, {1});
    ApproximationNetwork network({2}, {3}, {1});

    Training training;
    training.set_dataset(&dataset);
    training.set_network(&network);

    ASSERT_NE(training.get_loss(), nullptr);
    ASSERT_NE(training.get_optimization_algorithm(), nullptr);
    EXPECT_EQ(training.get_loss()->get_network(), &network);
    EXPECT_EQ(training.get_loss()->get_dataset(), &dataset);
}

TEST(Training, TransfersTranslationVocabularies)
{
    const filesystem::path path =
        filesystem::temp_directory_path() / "opennn_translation_vocabulary_test.txt";
    {
        ofstream file(path);
        file << "hello world\thola mundo\n"
             << "good night\tbuenas noches\n";
    }

    TextDataset dataset({.task = TextDataset::Task::SequenceToSequence});
    dataset.set_storage_mode(Dataset::StorageMode::Matrix);
    dataset.set_display(false);
    dataset.read_txt(path);

    Transformer transformer(
        dataset.get_shape("Input")[0],
        dataset.get_shape("Decoder")[0],
        dataset.get_vocabulary_size(),
        dataset.get_vocabulary_size(VariableRole::Target),
        8, 2, 16, 1);

    Loss loss(&transformer, &dataset);
    TrainingArtifactProbe optimizer(&loss);
    optimizer.prepare();

    EXPECT_EQ(transformer.get_input_vocabulary(), dataset.get_vocabulary());
    EXPECT_EQ(transformer.get_target_vocabulary(), dataset.get_vocabulary(VariableRole::Target));

    error_code error;
    filesystem::remove(path, error);
}

TEST(OptimizerFactoryTest, EveryNameConstructs)
{
    for (const char* name : {"Adam", "LevenbergMarquardt", "QuasiNewton", "SGD"})
        EXPECT_NE(create_optimizer(name), nullptr) << name;

    EXPECT_THROW(create_optimizer("Unknown"), runtime_error);
}
