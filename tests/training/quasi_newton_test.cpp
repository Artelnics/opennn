// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"
#include "tests/common/numerical_derivatives.h"
#include "opennn/core/configuration.h"
#include "opennn/core/random_utilities.h"
#include "opennn/dataset/dataset.h"
#include "opennn/dataset/tabular_dataset.h"
#include "opennn/dataset/batch.h"
#include "opennn/network/forward_propagation.h"
#include "opennn/network/back_propagation.h"
#include "opennn/models/models.h"
#include "opennn/training/loss.h"
#include "opennn/training/quasi_newton.h"
#include "opennn/core/device_backend.h"
#include "gtest/gtest.h"

using namespace opennn;

namespace
{
    MatrixR separable_classification_data(Index samples_number, Index inputs_number)
    {
        MatrixR data(samples_number, inputs_number + 1);
        for (Index i = 0; i < samples_number; ++i)
        {
            float sum = 0.0f;
            for (Index j = 0; j < inputs_number; ++j)
            {
                const float value = ((i * 7 + j * 13) % 100) / 50.0f - 1.0f;
                data(i, j) = value;
                sum += value;
            }
            data(i, inputs_number) = sum > 0.0f ? 1.0f : 0.0f;
        }
        return data;
    }
}

class QuasiNewtonTest : public ::testing::Test
{
protected:
    int previous_threads = 0;

    void SetUp() override
    {
        previous_threads = get_threads_number();
    }

    void TearDown() override
    {
        Configuration::instance().set(Device::CPU, Type::FP32);
        set_threads_number(previous_threads);
    }
};

TEST_F(QuasiNewtonTest, DefaultConstructor)
{
    QuasiNewton quasi_newton;

    EXPECT_EQ(quasi_newton.get_loss() == nullptr, true);
}

TEST_F(QuasiNewtonTest, GeneralConstructor)
{
    Loss loss;
    QuasiNewton quasi_newton(&loss);

    EXPECT_TRUE(quasi_newton.get_loss() != nullptr);
}

TEST_F(QuasiNewtonTest, RecordsValidationErrorWithoutBackwardState)
{
    set_seed(31);
    TabularDataset dataset(16, {2}, {1});
    dataset.set_data_random();
    dataset.split_samples_sequential(0.75f, 0.25f, 0.0f);

    ApproximationNetwork network({2}, {6}, {1});
    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);

    QuasiNewton optimizer(&loss);
    optimizer.set_maximum_epochs(1);
    optimizer.set_display(false);

    const TrainingResult result = optimizer.train();

    ASSERT_EQ(result.validation_error_history.size(), 1);
    EXPECT_TRUE(isfinite(result.validation_error_history(0)));
}

TEST_F(QuasiNewtonTest, BFGS_Update)
{
    const Index inputs_number = 1;
    const Index outputs_number = 1;
    const Index samples_number = 10;

    TabularDataset dataset(samples_number, { inputs_number }, { outputs_number });
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    ApproximationNetwork network({ inputs_number }, {}, { outputs_number });

    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);
    QuasiNewton quasi_newton(&loss);

    network.set_parameters_random();

    const VectorR gradient = calculate_gradient(loss);

    EXPECT_EQ(gradient.size(), network.get_parameters_buffer_size());

    for (Index i = 0; i < gradient.size(); ++i)
        EXPECT_FALSE(isnan(gradient(i)));
}

TEST_F(QuasiNewtonTest, TrainApproximationCPU)
{
    set_seed(1);
    TabularDataset dataset_short(16, {2}, {1});
    dataset_short.set_data_random();
    dataset_short.set_sample_roles("Training");
    ApproximationNetwork network_short({2}, {6}, {1});
    Loss loss_short(&network_short, &dataset_short);
    loss_short.set_error(Loss::Error::MeanSquaredError);
    QuasiNewton quasi_newton_short(&loss_short);
    quasi_newton_short.set_maximum_epochs(1);
    quasi_newton_short.set_display(false);
    const type error_short = quasi_newton_short.train().get_training_error();

    set_seed(1);
    TabularDataset dataset_long(16, {2}, {1});
    dataset_long.set_data_random();
    dataset_long.set_sample_roles("Training");
    ApproximationNetwork network_long({2}, {6}, {1});
    Loss loss_long(&network_long, &dataset_long);
    loss_long.set_error(Loss::Error::MeanSquaredError);
    QuasiNewton quasi_newton_long(&loss_long);
    quasi_newton_long.set_maximum_epochs(100);
    quasi_newton_long.set_display(false);
    const type error_long = quasi_newton_long.train().get_training_error();

    EXPECT_LT(error_long, error_short);
}

TEST_F(QuasiNewtonTest, TrainClassificationCPU)
{
    const MatrixR classification_data = separable_classification_data(16, 3);

    set_seed(2);
    TabularDataset dataset_short(16, {3}, {1});
    dataset_short.set_data(classification_data);
    dataset_short.set_sample_roles("Training");
    ClassificationNetwork network_short({3}, {6}, {1});
    Loss loss_short(&network_short, &dataset_short);
    loss_short.set_error(Loss::Error::CrossEntropy);
    QuasiNewton quasi_newton_short(&loss_short);
    quasi_newton_short.set_maximum_epochs(1);
    quasi_newton_short.set_display(false);
    const type error_short = quasi_newton_short.train().get_training_error();

    set_seed(2);
    TabularDataset dataset_long(16, {3}, {1});
    dataset_long.set_data(classification_data);
    dataset_long.set_sample_roles("Training");
    ClassificationNetwork network_long({3}, {6}, {1});
    Loss loss_long(&network_long, &dataset_long);
    loss_long.set_error(Loss::Error::CrossEntropy);
    QuasiNewton quasi_newton_long(&loss_long);
    quasi_newton_long.set_maximum_epochs(100);
    quasi_newton_long.set_display(false);
    const type error_long = quasi_newton_long.train().get_training_error();

    EXPECT_LT(error_long, error_short);
}

TEST_F(QuasiNewtonTest, MinimumLossDecreaseConverges)
{
    set_seed(3);
    TabularDataset dataset(16, {2}, {1});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");
    ApproximationNetwork network({2}, {6}, {1});
    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);
    QuasiNewton quasi_newton(&loss);
    quasi_newton.set_minimum_loss_decrease(0.0f);
    quasi_newton.set_display(false);

    quasi_newton.set_maximum_epochs(1);
    const type error_short = quasi_newton.train().get_training_error();
    quasi_newton.set_maximum_epochs(100);
    const type error_long = quasi_newton.train().get_training_error();

    EXPECT_LT(error_long, error_short);
}

TEST_F(QuasiNewtonTest, StoppingMaximumEpochs)
{
    set_seed(4);
    TabularDataset dataset(16, {2}, {1});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");
    ApproximationNetwork network({2}, {6}, {1});
    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);
    QuasiNewton quasi_newton(&loss);
    quasi_newton.set_maximum_epochs(5);
    quasi_newton.set_minimum_loss_decrease(0.0f);
    quasi_newton.set_display(false);

    const TrainingResult training_results = quasi_newton.train();

    EXPECT_EQ(training_results.get_epochs_number(), 5);
    EXPECT_EQ(training_results.get_epochs_number(), training_results.training_error_history.size());
}

TEST_F(QuasiNewtonTest, StoppingLossGoal)
{
    set_seed(5);
    TabularDataset dataset(4, {1}, {1});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");
    ApproximationNetwork network({1}, {6}, {1});
    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);
    QuasiNewton quasi_newton(&loss);

    const type training_loss_goal = type(0.05);
    quasi_newton.set_loss_goal(training_loss_goal);
    quasi_newton.set_minimum_loss_decrease(0.0f);
    quasi_newton.set_maximum_epochs(10000);
    quasi_newton.set_maximum_time(600.0f);
    quasi_newton.set_display(false);

    const TrainingResult training_results = quasi_newton.train();

    EXPECT_LE(training_results.get_training_error(), training_loss_goal);
}

TEST_F(QuasiNewtonTest, StoppingMaximumTime)
{
    set_seed(6);
    TabularDataset dataset(16, {2}, {1});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");
    ApproximationNetwork network({2}, {6}, {1});
    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);
    QuasiNewton quasi_newton(&loss);
    quasi_newton.set_maximum_epochs(1000000);
    quasi_newton.set_minimum_loss_decrease(0.0f);
    quasi_newton.set_maximum_time(0.5);
    quasi_newton.set_display(false);

    const time_t start = time(nullptr);
    const TrainingResult training_results = quasi_newton.train();
    const double elapsed = difftime(time(nullptr), start);

    EXPECT_LT(training_results.get_epochs_number(), 1000000);
    EXPECT_LT(elapsed, 30.0);
}

TEST_F(QuasiNewtonTest, Determinism)
{
    set_threads_number(1);

    set_seed(7);
    TabularDataset dataset_first(16, {2}, {1});
    dataset_first.set_data_random();
    dataset_first.set_sample_roles("Training");
    ApproximationNetwork network_first({2}, {6}, {1});
    Loss loss_first(&network_first, &dataset_first);
    loss_first.set_error(Loss::Error::MeanSquaredError);
    QuasiNewton quasi_newton_first(&loss_first);
    quasi_newton_first.set_maximum_epochs(30);
    quasi_newton_first.set_minimum_loss_decrease(0.0f);
    quasi_newton_first.set_display(false);
    const type error_first = quasi_newton_first.train().get_training_error();

    set_seed(7);
    TabularDataset dataset_second(16, {2}, {1});
    dataset_second.set_data_random();
    dataset_second.set_sample_roles("Training");
    ApproximationNetwork network_second({2}, {6}, {1});
    Loss loss_second(&network_second, &dataset_second);
    loss_second.set_error(Loss::Error::MeanSquaredError);
    QuasiNewton quasi_newton_second(&loss_second);
    quasi_newton_second.set_maximum_epochs(30);
    quasi_newton_second.set_minimum_loss_decrease(0.0f);
    quasi_newton_second.set_display(false);
    const type error_second = quasi_newton_second.train().get_training_error();

    EXPECT_FLOAT_EQ(error_first, error_second);
}

TEST_F(QuasiNewtonTest, RepeatedTrainingResetsState)
{
    set_threads_number(1);
    set_seed(31);

    TabularDataset dataset(16, {2}, {1});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    ApproximationNetwork network({2}, {6}, {1});
    const VectorR initial_parameters = network.get_parameters_map();

    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);

    QuasiNewton quasi_newton(&loss);
    quasi_newton.set_maximum_epochs(20);
    quasi_newton.set_minimum_loss_decrease(0.0f);
    quasi_newton.set_display(false);

    const float first_error = quasi_newton.train().get_training_error();

    network.set_parameters(initial_parameters);
    const float second_error = quasi_newton.train().get_training_error();

    EXPECT_FLOAT_EQ(first_error, second_error);
}


TEST_F(QuasiNewtonTest, HistoryUsesInitialErrorAndLossUsesAcceptedPoint)
{
    set_seed(1);

    TabularDataset dataset(16, {2}, {1});
    dataset.set_data_random();
    dataset.set_variable_scalers("None");
    dataset.set_sample_roles("Training");

    ApproximationNetwork network({2}, {6}, {1});

    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);
    loss.set_regularization(Loss::Regularization::L2);
    loss.set_regularization_weight(0.5f);

    const TensorView parameters(network.get_parameters_data(),
                                {network.get_parameters_buffer_size()},
                                Type::FP32,
                                network.get_device());

    const float penalty = loss.calculate_regularization(parameters);
    ASSERT_GT(penalty, 0.0f);

    const Index samples_number = dataset.get_samples_number("Training");

    Batch batch(samples_number, &dataset, network.get_config());
    batch.fill(dataset.get_sample_indices("Training"),
               dataset.get_feature_selection());

    ForwardPropagation forward_propagation(samples_number, &network);
    BackPropagation back_propagation(samples_number, loss);

    network.forward_propagate(batch.get_inputs(), forward_propagation, ForwardPropagationMode::Training);
    const float initial_error = loss.evaluate(batch, forward_propagation).error;
    const auto measured = loss.back_propagate(batch, forward_propagation, back_propagation);
    EXPECT_FLOAT_EQ(measured.error, initial_error);
    EXPECT_FLOAT_EQ(loss.regularized_loss(measured.error), initial_error + penalty);

    QuasiNewton optimizer(&loss);
    optimizer.set_maximum_epochs(1);
    optimizer.set_display(false);
    const auto result = optimizer.train();
    EXPECT_FLOAT_EQ(result.get_training_error(), initial_error);

    network.forward_propagate(batch.get_inputs(), forward_propagation, ForwardPropagationMode::Training);
    const float accepted_error = loss.evaluate(batch, forward_propagation).error;
    EXPECT_LT(result.loss, initial_error + penalty);
    EXPECT_NEAR(result.loss, loss.regularized_loss(accepted_error), 1.0e-5f);
}
