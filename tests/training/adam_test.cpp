// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"
#include "opennn/core/configuration.h"
#include "opennn/core/json.h"
#include "opennn/core/random_utilities.h"
#include "opennn/dataset/tabular_dataset.h"
#include "opennn/dataset/text_dataset.h"
#include "opennn/dataset/image_dataset.h"
#include "opennn/models/models.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/training/loss.h"
#include "opennn/training/adam.h"
#include "opennn/training/training.h"
#include "opennn/core/device_backend.h"
#include "opennn/core/io_utilities.h"

#include "tests/common/test_helpers.h"
#include "gtest/gtest.h"

using namespace opennn;
using namespace opennn_test;

namespace
{
    filesystem::path write_image_classification_dataset()
    {
        const filesystem::path root = filesystem::temp_directory_path() / "opennn_adam_image_classification";
        filesystem::remove_all(root);

        const filesystem::path class_a = root / "red";
        const filesystem::path class_b = root / "blue";
        filesystem::create_directories(class_a);
        filesystem::create_directories(class_b);

        for (int i = 0; i < 4; ++i)
        {
            write_bmp_24(class_a / ("a_" + to_string(i) + ".bmp"), 8, 8, 220, 20, 20);
            write_bmp_24(class_b / ("b_" + to_string(i) + ".bmp"), 8, 8, 20, 20, 220);
        }

        return root;
    }

    void remove_image_classification_dataset(const filesystem::path& root)
    {
        error_code error;
        filesystem::remove_all(root, error);
    }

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

    void expect_token_epoch_average(bool graph, bool callback = false)
    {
        SCOPED_TRACE(testing::Message() << "graph=" << graph << " callback=" << callback);
        // Each split has eight full batches and one tail. Target 0 is padding.
        TabularDataset dataset(34, {3, 1}, {3});
        MatrixR data = MatrixR::Zero(34, 6);
        data.block(0, 3, 8, 1).setOnes();
        data.block(8, 3, 9, 3).setConstant(2);
        data.block(17, 3, 8, 3).setOnes();
        data.block(25, 3, 9, 1).setConstant(2);
        dataset.set_data(data);
        dataset.set_variable_scalers("None");
        dataset.set_sample_roles(SampleRole::Training);
        for (Index i = 17; i < 34; ++i) dataset.set_sample_role(i, SampleRole::Validation);

        Network network;
        network.add_layer(make_unique<opennn::Dense>(Shape{3, 1}, Shape{3}, "Identity"));
        network.compile();
        VectorR parameters = VectorR::Zero(network.get_parameters_buffer_size());
        parameters(1) = 1.0f; // Class 1 bias fixes every token's logits at [0, 1, 0].
        network.set_parameters(parameters);

        Loss loss(&network, &dataset);
        loss.set_error(Loss::Error::CrossEntropy3d);
        Adam adam(&loss);
        adam.set_learning_rate(0.0f);
        adam.set_batch_size(2);
        adam.set_maximum_epochs(2);
        adam.set_shuffle(false);
        adam.set_cuda_graph(graph);
        adam.set_display(false);

        // A callback must also see the partial batch without changing token totals.
        Index calls = 0;
        if (callback) adam.post_batch_callback = [&](Network*) { ++calls; };
        const TrainingResult result = adam.train();
        EXPECT_EQ(calls, callback ? 18 : 0);
        EXPECT_FALSE(adam.get_cuda_graph_capture_failed());

        const float log_sum_exp = log(2.0f + exp(1.0f));
        EXPECT_NEAR(result.get_training_error(), log_sum_exp - 8.0f / 35.0f, 1.0e-5f);
        EXPECT_NEAR(result.get_validation_error(), log_sum_exp - 24.0f / 33.0f, 1.0e-5f);

        // Only the training tail has a valid token. Validation contains just padding.
        data.setZero();
        data(16, 3) = 1.0f;
        dataset.set_data(data);
        adam.set_maximum_epochs(1);
        calls = 0;
        const TrainingResult single_token = adam.train();
        EXPECT_EQ(calls, callback ? 9 : 0);
        EXPECT_FALSE(adam.get_cuda_graph_capture_failed());
        EXPECT_NEAR(single_token.get_training_error(), log_sum_exp - 1.0f, 1.0e-5f);
        EXPECT_FLOAT_EQ(single_token.get_validation_error(), 0.0f);
    }

    string write_text_classification_file()
    {
        const string content =
            "great phone excellent product fantastic value\tGood\n"
            "terrible battery awful screen broken charger\tBad\n"
            "amazing camera wonderful design superb quality\tGood\n"
            "useless device horrible support waste money\tBad\n"
            "love this product highly recommend brilliant\tGood\n"
            "worst purchase ever defective unit disappointed\tBad\n"
            "excellent service great value happy customer\tGood\n"
            "poor quality cheap material total garbage\tBad\n";

        const string file_path = (filesystem::temp_directory_path() / "opennn_adam_text_classification.txt").string();

        ofstream outfile(file_path);
        outfile << content;
        outfile.close();

        return file_path;
    }

    void remove_text_classification_file(const string& file_path)
    {
        error_code error;
        filesystem::remove(file_path, error);
        filesystem::remove_all(file_path + ".cache", error);
    }

    // Runs the automatic batch-size search with a chosen memory budget.
    class BatchCapacityProbe final : public Optimizer
    {
    public:
        using Optimizer::Optimizer;

        Index capacity(Index available_bytes, Index processes = 1) const
        {
            return fit_batch_size(available_bytes, processes);
        }

        bool supports_cuda_graph() const noexcept override { return true; }
    };

    // 120 training samples of 64 inputs; the other samples have the given role.
    struct CapacityProblem
    {
        TabularDataset dataset;
        ApproximationNetwork network;
        Loss loss;

        CapacityProblem(Index other_samples, SampleRole other_role)
            : dataset(120 + other_samples, {64}, {1}),
              network({64}, {8}, {1}),
              loss(&network, &dataset)
        {
            dataset.set_data_random();
            dataset.set_sample_roles(SampleRole::Training);
            for (Index i = 120; i < 120 + other_samples; ++i)
                dataset.set_sample_role(i, other_role);
            loss.set_error(Loss::Error::MeanSquaredError);
        }
    };

    // The capacity for budgets from 4 KiB to 64 MiB in 10 % steps; -1 where
    // not even one sample fits. Fitting budgets must follow the failing ones,
    // and the capacity can only grow with the budget.
    vector<Index> capacities(const BatchCapacityProbe& probe, Index processes = 1)
    {
        vector<Index> result;
        for (double bytes = 4096.0; bytes < 64.0 * 1024.0 * 1024.0; bytes *= 1.1)
        {
            try
            {
                result.push_back(probe.capacity(Index(bytes), processes));
            }
            catch (const exception&)
            {
                EXPECT_TRUE(result.empty() || result.back() == -1) << "a larger budget failed";
                result.push_back(-1);
            }
        }

        for (size_t i = 1; i < result.size(); ++i)
            EXPECT_LE(result[i - 1], result[i]) << "budget step " << i;
        return result;
    }

    // Capacities with an extra memory cost never exceed those without it, and
    // some budget must show the cost.
    void expect_smaller_somewhere(const vector<Index>& with_cost, const vector<Index>& without_cost)
    {
        ASSERT_EQ(with_cost.size(), without_cost.size());
        bool smaller = false;
        for (size_t i = 0; i < with_cost.size(); ++i)
        {
            EXPECT_LE(with_cost[i], without_cost[i]) << "budget step " << i;
            smaller = smaller || with_cost[i] < without_cost[i];
        }
        EXPECT_TRUE(smaller);
    }
}

class AdamTest : public ::testing::Test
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

TEST_F(AdamTest, DefaultConstructor)
{
    Adam adam;

    EXPECT_EQ(adam.get_loss() == nullptr, true);
    EXPECT_FLOAT_EQ(adam.get_epsilon(), EPSILON);
    EXPECT_ANY_THROW(adam.set_epsilon(0.0f));
    EXPECT_ANY_THROW(adam.set_epsilon(-1.0f));
    adam.set_epsilon(1.0e-4f);
    EXPECT_FLOAT_EQ(adam.get_epsilon(), 1.0e-4f);
}

TEST_F(AdamTest, GeneralConstructor)
{
    Loss loss;
    Adam adam(&loss);

    EXPECT_TRUE(adam.get_loss() != nullptr);
}

TEST_F(AdamTest, TrainApproximationCPU)
{
    set_seed(1);
    TabularDataset dataset_short(16, {2}, {1});
    dataset_short.set_data_random();
    dataset_short.set_sample_roles("Training");
    ApproximationNetwork network_short({2}, {6}, {1});
    Loss loss_short(&network_short, &dataset_short);
    loss_short.set_error(Loss::Error::MeanSquaredError);
    Adam adam_short(&loss_short);
    adam_short.set_maximum_epochs(2);
    adam_short.set_display(false);
    const type error_short = adam_short.train().get_training_error();

    set_seed(1);
    TabularDataset dataset_long(16, {2}, {1});
    dataset_long.set_data_random();
    dataset_long.set_sample_roles("Training");
    ApproximationNetwork network_long({2}, {6}, {1});
    Loss loss_long(&network_long, &dataset_long);
    loss_long.set_error(Loss::Error::MeanSquaredError);
    Adam adam_long(&loss_long);
    adam_long.set_maximum_epochs(200);
    adam_long.set_display(false);
    const type error_long = adam_long.train().get_training_error();

    EXPECT_LT(error_long, error_short);
}

TEST_F(AdamTest, TrainsRemainderBatchCPU)
{
    TabularDataset dataset(5, { 2 }, { 1 });
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    ApproximationNetwork network({ 2 }, { 3 }, { 1 });
    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);

    Adam adam(&loss);
    adam.set_batch_size(2);
    adam.set_maximum_epochs(0);
    adam.set_display(false);

    Index batches_processed = 0;
    adam.post_batch_callback = [&](Network*) { ++batches_processed; };

    EXPECT_TRUE(isfinite(adam.train().get_training_error()));
    EXPECT_EQ(batches_processed, 3);

    expect_token_epoch_average(false);
}

TEST_F(AdamTest, TrainingScalingCleanupSurvivesCallbackException)
{
    TabularDataset dataset(4, {1}, {1});
    MatrixR raw(4, 2);
    raw << 10.0f, 100.0f,
           20.0f, 200.0f,
           30.0f, 300.0f,
           40.0f, 400.0f;
    dataset.set_data(raw);
    dataset.set_sample_roles(SampleRole::Training);
    dataset.set_variable_scalers("MinimumMaximum");

    ApproximationNetwork network({1}, {2}, {1});
    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);

    Adam adam(&loss);
    adam.set_batch_size(2);
    adam.set_maximum_epochs(0);
    adam.set_display(false);
    adam.post_batch_callback = [](Network*)
    {
        throw runtime_error("intentional callback failure");
    };

    EXPECT_THROW(adam.train(), runtime_error);
    EXPECT_TRUE(dataset.get_data().isApprox(raw, 0.0f));

    std::array<float, 4> inputs{};
    dataset.fill_inputs({0, 1, 2, 3}, {0}, inputs.data(), FillMode::Training);
    for (Index i = 0; i < 4; ++i)
        EXPECT_NEAR(inputs[size_t(i)], raw(i, 0), EPSILON);
}

static void expect_training_augmentation_replay(Device device)
{
    Configuration::instance().set(device, Type::FP32);
    const filesystem::path root = write_image_classification_dataset();
    ScopeExit cleanup([&] { remove_image_classification_dataset(root); });
    ImageDataset dataset(root);
    dataset.set_sample_roles(SampleRole::Training);
    ImageAugmentationPolicy policy;
    policy.enabled = policy.reflection_axis_x = true;
    policy.rotation_minimum = -25.0f;
    policy.rotation_maximum = 25.0f;
    policy.horizontal_translation_minimum = -2.0f;
    policy.horizontal_translation_maximum = 2.0f;
    dataset.set_augmentation_policy(policy);
    const auto features = dataset.get_feature_indices(VariableRole::Input);
    const auto train = [&](bool graph)
    {
        set_seed(43);
        dataset.set_augmentation_epoch(99);
        ImageClassificationNetwork network(dataset.get_input_shape(), {4, 8, 4}, dataset.get_target_shape());
        Training training(&network, &dataset);
        auto* optimizer = training.get_optimization_algorithm();
        optimizer->set_batch_size(3);
        optimizer->set_maximum_epochs(3);
        optimizer->set_loss_goal(-1.0f);
        optimizer->set_display(false);
        optimizer->set_shuffle(false);
        optimizer->set_cuda_graph(graph);
        vector<vector<float>> epochs;
        optimizer->post_epoch_callback = [&](Index epoch, float, float, Network*)
        {
            EXPECT_EQ(dataset.get_augmentation_epoch(), epoch);
            // The first augmented copy of sample 0 changes with every epoch.
            auto& inputs = epochs.emplace_back(size_t(dataset.get_input_shape().size()));
            dataset.fill_inputs({dataset.get_samples_number()}, features, inputs.data(), FillMode::Training);
        };
        EXPECT_TRUE(isfinite(training.train().get_training_error()));
        if (graph) EXPECT_FALSE(optimizer->get_cuda_graph_capture_failed());
        network.copy_parameters_host();
        return pair{epochs, VectorR(network.get_parameters_map())};
    };
    const auto expected = train(false);
    ASSERT_EQ(expected.first.size(), 3u);
    EXPECT_NE(expected.first[0], expected.first[1]);
    EXPECT_NE(expected.first[1], expected.first[2]);
    const auto replay = train(device == Device::CUDA);
    EXPECT_EQ(replay.first, expected.first);
    EXPECT_TRUE(replay.second.isApprox(expected.second, 1e-5f));
}

TEST_F(AdamTest, AugmentationEpochsReplayCPU)
{
    expect_training_augmentation_replay(Device::CPU);
}

TEST_F(AdamTest, AugmentationFactorAddsCopiesToEveryEpoch)
{
    Configuration::instance().set(Device::CPU, Type::FP32);
    const filesystem::path root = write_image_classification_dataset();
    ScopeExit cleanup([&] { remove_image_classification_dataset(root); });
    ImageDataset dataset(root);
    dataset.set_sample_roles(SampleRole::Training);
    ImageAugmentationPolicy policy;
    policy.enabled = true;
    policy.rotation_minimum = -25.0f;
    policy.rotation_maximum = 25.0f;
    policy.factor = 2;
    dataset.set_augmentation_policy(policy);

    ImageClassificationNetwork network(dataset.get_input_shape(), {4, 8, 4}, dataset.get_target_shape());
    Training training(&network, &dataset);
    auto* optimizer = training.get_optimization_algorithm();
    optimizer->set_batch_size(4);
    optimizer->set_maximum_epochs(1);
    optimizer->set_loss_goal(-1.0f);
    optimizer->set_display(false);
    Index batches = 0;
    optimizer->post_batch_callback = [&](Network*) { ++batches; };

    EXPECT_TRUE(isfinite(training.train().get_training_error()));
    // Each epoch trains the originals plus two copies of every image.
    EXPECT_EQ(batches * 4, 3 * dataset.get_samples_number(SampleRole::Training));
}

#ifdef OPENNN_HAS_CUDA
TEST_F(AdamTest, AugmentationEpochsReplayGPU)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    expect_training_augmentation_replay(Device::CUDA);
}

TEST_F(AdamTest, TrainApproximationGPU)
{
    Configuration::instance().set(Device::CUDA, Type::FP32);

    set_seed(1);
    TabularDataset dataset_short(16, {2}, {1});
    dataset_short.set_data_random();
    dataset_short.set_sample_roles("Training");
    ApproximationNetwork network_short({2}, {6}, {1});
    Loss loss_short(&network_short, &dataset_short);
    loss_short.set_error(Loss::Error::MeanSquaredError);
    Adam adam_short(&loss_short);
    adam_short.set_maximum_epochs(2);
    adam_short.set_display(false);
    const type error_short = adam_short.train().get_training_error();

    set_seed(1);
    TabularDataset dataset_long(16, {2}, {1});
    dataset_long.set_data_random();
    dataset_long.set_sample_roles("Training");
    ApproximationNetwork network_long({2}, {6}, {1});
    Loss loss_long(&network_long, &dataset_long);
    loss_long.set_error(Loss::Error::MeanSquaredError);
    Adam adam_long(&loss_long);
    adam_long.set_maximum_epochs(200);
    adam_long.set_display(false);
    const type error_long = adam_long.train().get_training_error();

    EXPECT_LT(error_long, error_short);
}

TEST_F(AdamTest, TrainsRemainderBatchGPU)
{
    Configuration::instance().set(Device::CUDA, Type::FP32);

    TabularDataset dataset(5, { 2 }, { 1 });
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    ApproximationNetwork network({ 2 }, { 3 }, { 1 });
    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);

    Adam adam(&loss);
    adam.set_batch_size(2);
    adam.set_cuda_graph(true);
    adam.set_joint_gradient_arena(true);
    adam.set_maximum_epochs(0);
    adam.set_display(false);

    Index batches_processed = 0;
    adam.post_batch_callback = [&](Network*) { ++batches_processed; };

    EXPECT_TRUE(isfinite(adam.train().get_training_error()));
    EXPECT_EQ(batches_processed, 3);

    expect_token_epoch_average(false);
    expect_token_epoch_average(true);
    expect_token_epoch_average(true, true);
}

TEST_F(AdamTest, JointGradientArenaMatchesContiguousAdamGPU)
{
    Configuration::instance().set(Device::CUDA, Type::BF16);

    set_seed(17);
    TabularDataset dataset(8, {3}, {2});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    ApproximationNetwork joint_network({3}, {7}, {2});
    ApproximationNetwork contiguous_network({3}, {7}, {2});
    const VectorR initial_parameters = joint_network.get_parameters_map();
    contiguous_network.set_parameters(initial_parameters);

    const auto train_once = [&](ApproximationNetwork& network,
                                const bool joint_gradient_arena)
    {
        Loss loss(&network, &dataset);
        loss.set_error(Loss::Error::MeanSquaredError);

        Adam adam(&loss);
        adam.set_batch_size(8);
        adam.set_maximum_epochs(0);
        adam.set_display(false);
        adam.set_shuffle(false);
        adam.set_cuda_graph(false);
        adam.set_joint_gradient_arena(joint_gradient_arena);
        EXPECT_TRUE(isfinite(adam.train().get_training_error()));

        return VectorR(network.get_parameters_map());
    };

    const VectorR joint_parameters = train_once(joint_network, true);
    const VectorR contiguous_parameters = train_once(contiguous_network, false);

    ASSERT_EQ(joint_parameters.size(), contiguous_parameters.size());
    EXPECT_TRUE(logical_parameters_are_approx(
        joint_network.get_parameter_specs(),
        joint_parameters, contiguous_parameters, 1.0e-7f));
}

TEST_F(AdamTest, CudaGraphGroupedHostStagingReplay)
{
    Configuration::instance().set(Device::CUDA, Type::FP32);

    set_seed(1);
    TabularDataset dataset(16, {2}, {1});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    ApproximationNetwork network({2}, {6}, {1});
    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);

    Adam adam(&loss);
    adam.set_batch_size(1);
    adam.set_cuda_graph(true);
    adam.set_maximum_epochs(1);
    adam.set_display(false);

    EXPECT_TRUE(isfinite(adam.train().get_training_error()));
}

static void expect_graph_replay_matches_eager_training(Type dtype)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    if (dtype == Type::BF16 && device::cuda_compute_capability() < 80)
        GTEST_SKIP() << "BF16 requires an Ampere or newer CUDA device.";
    Configuration::instance().set(Device::CUDA, dtype);

    // Batches above 64 samples train two per graph launch.
    constexpr Index batch_size = 65;
    for (const Index samples : {batch_size, batch_size + 1, 5 * batch_size + 1})
    for (bool resident : {false, true})
    {
        SCOPED_TRACE(testing::Message() << "samples=" << samples << " resident=" << resident);
        TabularDataset dataset(samples, {2}, {1});
        MatrixR values(samples, 3);
        for (Index i = 0; i < samples; ++i)
            values.row(i) << float(i % 7) / 8.0f, float(i % 5) / 8.0f,
                             float(i % 3) / 4.0f;
        dataset.set_data(values);
        dataset.set_variable_scalers("None");
        dataset.set_sample_roles(SampleRole::Training);
        if (resident) dataset.set_storage_mode(Dataset::StorageMode::GPUPersistantData);

        set_seed(29);
        ApproximationNetwork eager_network({2}, {5}, {1});
        ApproximationNetwork graph_network({2}, {5}, {1});
        graph_network.set_parameters(VectorR(eager_network.get_parameters_map()));

        const auto train = [&](ApproximationNetwork& network, bool graph)
        {
            Loss loss(&network, &dataset);
            loss.set_error(Loss::Error::MeanSquaredError);
            Adam optimizer(&loss);
            optimizer.set_batch_size(batch_size);
            optimizer.set_maximum_epochs(3);
            optimizer.set_display(false);
            optimizer.set_shuffle(false);
            optimizer.set_cuda_graph(graph);
            optimizer.set_joint_gradient_arena(true);

            // A callback between two epochs of replay forces eager steps
            // without resetting the Adam bias correction.
            Index callbacks = 0;
            if (resident)
                optimizer.post_epoch_callback = [&](Index epoch, float, float, Network*)
                {
                    if (epoch == 0) optimizer.post_batch_callback = [&](Network*) { ++callbacks; };
                    else optimizer.post_batch_callback = {};
                };
            const TrainingResult result = optimizer.train();
            EXPECT_EQ(callbacks, resident ? (samples + batch_size - 1) / batch_size : 0);
            EXPECT_FALSE(optimizer.get_cuda_graph_capture_failed());
            EXPECT_FALSE(dataset.is_device_resident());
            return result;
        };

        // Nonzero updates detect duplicated steps on the direct and grouped paths.
        const TrainingResult eager = train(eager_network, false);
        const TrainingResult graph = train(graph_network, true);
        ASSERT_EQ(eager.get_epochs_number(), 3);
        ASSERT_EQ(graph.get_epochs_number(), eager.get_epochs_number());
        for (Index epoch = 0; epoch < eager.get_epochs_number(); ++epoch)
            EXPECT_NEAR(graph.training_error_history(epoch), eager.training_error_history(epoch),
                        1.0e-4f * max(1.0f, abs(eager.training_error_history(epoch))));
        EXPECT_TRUE(logical_parameters_are_approx(
            eager_network.get_parameter_specs(), VectorR(eager_network.get_parameters_map()),
            VectorR(graph_network.get_parameters_map()), dtype == Type::BF16 ? 2.0e-4f : 2.0e-5f));
    }
}

TEST_F(AdamTest, GroupedAndTailGraphUpdatesMatchEagerFP32)
{
    expect_graph_replay_matches_eager_training(Type::FP32);
}

TEST_F(AdamTest, GroupedAndTailGraphUpdatesMatchEagerBF16)
{
    expect_graph_replay_matches_eager_training(Type::BF16);
}

// Graph slots take forecasting windows from a resident gather or from host
// staging, and validation reuses the first slot. A resident BF16 window once
// declined the gather, and the graph then trained on slots nothing wrote.
static void expect_forecasting_graph_replay_matches_eager_training(Type dtype)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    if (dtype == Type::BF16 && device::cuda_compute_capability() < 80)
        GTEST_SKIP() << "BF16 requires an Ampere or newer CUDA device.";
    Configuration::instance().set(Device::CUDA, dtype);

    // Batches above 64 samples train two per graph launch. About 155 training
    // windows give two full batches and a tail; 70 validation windows give a
    // full batch, which reuses the first slot, and a tail.
    constexpr Index batch_size = 65;
    constexpr Index rows = 230;
    constexpr Index validation_samples = batch_size + 5;

    for (bool resident : {false, true})
    {
        SCOPED_TRACE(testing::Message() << "resident=" << resident);
        TabularDataset dataset(rows, {2}, {1});
        MatrixR values(rows, 3);
        for (Index i = 0; i < rows; ++i)
            values.row(i) << float(i % 7) / 8.0f, float(i % 5) / 8.0f,
                             float(i % 3) / 4.0f;
        dataset.set_data(values);
        dataset.configure_forecasting(3);
        dataset.set_variable_scalers("None");
        dataset.set_sample_roles(SampleRole::Training);
        const Index samples = dataset.get_samples_number();
        for (Index i = samples - validation_samples; i < samples; ++i)
            dataset.set_sample_role(i, SampleRole::Validation);
        if (resident) dataset.set_storage_mode(Dataset::StorageMode::GPUPersistantData);

        set_seed(31);
        ForecastingNetwork eager_network(dataset.get_input_shape(), {4}, dataset.get_target_shape(),
                                         ForecastingNetwork::Cell::LSTM);
        ForecastingNetwork graph_network(dataset.get_input_shape(), {4}, dataset.get_target_shape(),
                                         ForecastingNetwork::Cell::LSTM);
        graph_network.set_parameters(VectorR(eager_network.get_parameters_map()));

        const auto train = [&](ForecastingNetwork& network, bool graph)
        {
            Loss loss(&network, &dataset);
            loss.set_error(Loss::Error::MeanSquaredError);
            Adam optimizer(&loss);
            optimizer.set_batch_size(batch_size);
            optimizer.set_maximum_epochs(3);
            optimizer.set_display(false);
            optimizer.set_shuffle(false);
            optimizer.set_restore_best(false);
            optimizer.set_cuda_graph(graph);
            const TrainingResult result = optimizer.train();
            EXPECT_FALSE(optimizer.get_cuda_graph_capture_failed());
            return result;
        };

        const TrainingResult eager = train(eager_network, false);
        const TrainingResult graph = train(graph_network, true);
        ASSERT_EQ(graph.get_epochs_number(), eager.get_epochs_number());
        for (Index epoch = 0; epoch < eager.get_epochs_number(); ++epoch)
        {
            EXPECT_NEAR(graph.training_error_history(epoch), eager.training_error_history(epoch),
                        1.0e-4f * max(1.0f, abs(eager.training_error_history(epoch))));
            EXPECT_NEAR(graph.validation_error_history(epoch), eager.validation_error_history(epoch),
                        1.0e-4f * max(1.0f, abs(eager.validation_error_history(epoch))));
        }
        EXPECT_TRUE(logical_parameters_are_approx(
            eager_network.get_parameter_specs(), VectorR(eager_network.get_parameters_map()),
            VectorR(graph_network.get_parameters_map()), dtype == Type::BF16 ? 2.0e-4f : 2.0e-5f));
    }
}

TEST_F(AdamTest, ForecastingGraphUpdatesMatchEagerFP32)
{
    expect_forecasting_graph_replay_matches_eager_training(Type::FP32);
}

TEST_F(AdamTest, ForecastingGraphUpdatesMatchEagerBF16)
{
    expect_forecasting_graph_replay_matches_eager_training(Type::BF16);
}

// A frozen y = x + 1 gives an independent error for every split, including
// validation batches that are wider than the entire training set.
TEST_F(AdamTest, OwnValidationPoolValidatesSeveralBatchesGPU)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    Configuration::instance().set(Device::CUDA, Type::FP32);

    for (const auto& [training, validation] : {pair{3, 20}, pair{3, 19}, pair{9, 3},
                                              pair{9, 4}, pair{3, 4}, pair{10, 7},
                                              pair{4, 4}, pair{5, 4}, pair{4, 20}, pair{20, 4}})
    for (bool resident : {false, true})
    for (bool graph : {false, true})
    {
        SCOPED_TRACE(testing::Message() << training << "/" << validation
                     << " resident=" << resident << " graph=" << graph);
        TabularDataset dataset(training + validation, {1}, {1});
        MatrixR data(training + validation, 2);
        for (Index i = 0; i < data.rows(); ++i)
            data.row(i) << float(i % 7), float(i % 5 + 1);
        dataset.set_data(data);
        dataset.set_variable_scalers("None");
        dataset.set_sample_roles(SampleRole::Training);
        for (Index i = training; i < data.rows(); ++i)
            dataset.set_sample_role(i, SampleRole::Validation);
        if (resident) dataset.set_storage_mode(Dataset::StorageMode::GPUPersistantData);

        Network network;
        network.add_layer(make_unique<opennn::Dense>(Shape{1}, Shape{1}, "Identity"));
        network.compile();
        network.set_parameters(VectorR::Ones(network.get_parameters_buffer_size()));
        Loss loss(&network, &dataset);
        loss.set_error(Loss::Error::MeanSquaredError);
        Adam optimizer(&loss);
        optimizer.set_learning_rate(0.0f);
        optimizer.set_batch_size(4);
        optimizer.set_device_batch_pool_size(1);
        optimizer.set_maximum_epochs(2);
        optimizer.set_shuffle(false);
        optimizer.set_cuda_graph(graph);
        optimizer.set_restore_best(false);
        optimizer.set_display(false);

        const TrainingResult result = optimizer.train();
        ASSERT_EQ(result.get_epochs_number(), 2);
        EXPECT_FALSE(optimizer.get_cuda_graph_capture_failed());
        const VectorR errors = data.col(0).array() + 1.0f - data.col(1).array();
        for (Index epoch = 0; epoch < 2; ++epoch)
        {
            EXPECT_NEAR(result.training_error_history(epoch), 0.5f * errors.head(training).squaredNorm() / training, 1.0e-5f);
            EXPECT_NEAR(result.validation_error_history(epoch), 0.5f * errors.tail(validation).squaredNorm() / validation, 1.0e-5f);
        }
    }
}

static void expect_prefetch_matches_synchronized_training(Type dtype)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    if (dtype == Type::BF16 && device::cuda_compute_capability() < 80)
        GTEST_SKIP() << "BF16 requires an Ampere or newer CUDA device.";
    Configuration::instance().set(Device::CUDA, dtype);

    for (bool resident : {false, true})
    {
        SCOPED_TRACE(testing::Message() << "resident=" << resident);
        TabularDataset dataset(77, {2}, {1});
        MatrixR values(77, 3);
        for (Index i = 0; i < 77; ++i)
            values.row(i) << float(i % 11) / 12.0f, float(i % 7) / 8.0f,
                             float(i % 5) / 6.0f;
        dataset.set_data(values);
        dataset.set_variable_scalers("None");
        dataset.set_sample_roles(SampleRole::Training);
        for (Index i = 70; i < 77; ++i)
            dataset.set_sample_role(i, SampleRole::Validation);
        if (resident) dataset.set_storage_mode(Dataset::StorageMode::GPUPersistantData);

        set_seed(41);
        ApproximationNetwork reference({2}, {7}, {1});
        const VectorR initial_parameters = reference.get_parameters_map();
        const auto train = [&](ApproximationNetwork& network, int device_pool, bool synchronize)
        {
            Loss loss(&network, &dataset);
            loss.set_error(Loss::Error::MeanSquaredError);
            Adam optimizer(&loss);
            optimizer.set_batch_size(4);
            optimizer.set_device_batch_pool_size(device_pool);
            optimizer.set_maximum_epochs(3);
            optimizer.set_display(false);
            optimizer.set_shuffle(false);
            optimizer.set_restore_best(false);
            optimizer.set_cuda_graph(false);
            if (synchronize)
                optimizer.post_batch_callback = [](Network*)
                { device::synchronize(device::get_compute_stream()); };
            return optimizer.train();
        };
        const TrainingResult expected = train(reference, 1, true);
        for (const int device_pool : {1, 2, 3, 6})
        {
            SCOPED_TRACE(testing::Message() << "device_pool=" << device_pool);
            ApproximationNetwork pipelined({2}, {7}, {1});
            pipelined.set_parameters(initial_parameters);
            const TrainingResult actual = train(pipelined, device_pool, false);
            ASSERT_EQ(actual.get_epochs_number(), expected.get_epochs_number());
            EXPECT_TRUE(actual.training_error_history.isApprox(expected.training_error_history, 1.0e-4f));
            EXPECT_TRUE(actual.validation_error_history.isApprox(expected.validation_error_history, 1.0e-4f));
            EXPECT_TRUE(logical_parameters_are_approx(
                reference.get_parameter_specs(), VectorR(reference.get_parameters_map()),
                VectorR(pipelined.get_parameters_map()), dtype == Type::BF16 ? 2.0e-4f : 2.0e-5f));
        }
    }
}

TEST_F(AdamTest, PipelinedTransfersMatchSynchronizedTrainingFP32)
{
    expect_prefetch_matches_synchronized_training(Type::FP32);
}

TEST_F(AdamTest, PipelinedTransfersMatchSynchronizedTrainingBF16)
{
    expect_prefetch_matches_synchronized_training(Type::BF16);
}

TEST_F(AdamTest, PipelinedImageTransfersMatchSynchronizedTraining)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    Configuration::instance().set(Device::CUDA, Type::FP32);
    const filesystem::path root = write_image_classification_dataset();
    ScopeExit cleanup([&] { remove_image_classification_dataset(root); });
    ImageDataset dataset(root);
    dataset.set_sample_roles(SampleRole::Training);
    set_seed(43);
    ImageClassificationNetwork reference(dataset.get_input_shape(), {4, 8, 4}, dataset.get_target_shape());
    ImageClassificationNetwork pipelined(dataset.get_input_shape(), {4, 8, 4}, dataset.get_target_shape());
    pipelined.set_parameters(VectorR(reference.get_parameters_map()));
    const auto train = [&](Network& network, bool synchronize)
    {
        Training training(&network, &dataset);
        Optimizer* optimizer = training.get_optimization_algorithm();
        optimizer->set_batch_size(1);
        optimizer->set_maximum_epochs(3);
        optimizer->set_display(false);
        optimizer->set_shuffle(false);
        optimizer->set_cuda_graph(false);
        if (synchronize)
            optimizer->post_batch_callback = [](Network*)
            { device::synchronize(device::get_compute_stream()); };
        return training.train();
    };
    const TrainingResult expected = train(reference, true);
    const TrainingResult actual = train(pipelined, false);
    EXPECT_TRUE(actual.training_error_history.isApprox(expected.training_error_history, 1.0e-4f));
    EXPECT_TRUE(logical_parameters_are_approx(
        reference.get_parameter_specs(), VectorR(reference.get_parameters_map()),
        VectorR(pipelined.get_parameters_map()), 2.0e-5f));
}

// Graph training uploads cached image bytes from the worker's pinned batch.
TEST_F(AdamTest, CudaGraphByteImageTrainingMatchesEager)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    const filesystem::path root = write_image_classification_dataset();
    ScopeExit cleanup([&] { remove_image_classification_dataset(root); });

    for (const pair<int, int>& sizes : {pair{8, 2}, pair{7, 2}, pair{5, 2}, pair{8, 8}})
    for (const Type dtype : {Type::FP32, Type::BF16})
    {
        const int training_samples = sizes.first, batch_size = sizes.second;
        if (dtype == Type::BF16 && device::cuda_compute_capability() < 80) continue;
        SCOPED_TRACE(dtype == Type::BF16 ? "BF16" : "FP32");
        Configuration::instance().set(Device::CUDA, dtype);
        ImageDataset dataset(root);
        dataset.set_sample_roles(SampleRole::Training);
        SCOPED_TRACE(testing::Message() << "samples=" << training_samples << " batch=" << batch_size);
        for (Index i = training_samples; i < 8; ++i)
            dataset.set_sample_role(i, SampleRole::Validation);
        ASSERT_TRUE(dataset.supports_byte_inputs());
        set_seed(47);
        ImageClassificationNetwork eager(dataset.get_input_shape(), {4, 8, 4}, dataset.get_target_shape());
        ImageClassificationNetwork graph(dataset.get_input_shape(), {4, 8, 4}, dataset.get_target_shape());
        graph.set_parameters(VectorR(eager.get_parameters_map()));
        const auto train = [&](Network& network, bool use_graph)
        {
            Training training(&network, &dataset);
            Optimizer* optimizer = training.get_optimization_algorithm();
            optimizer->set_batch_size(batch_size);
            optimizer->set_maximum_epochs(3);
            optimizer->set_display(false);
            optimizer->set_shuffle(false);
            optimizer->set_cuda_graph(use_graph);
            const TrainingResult result = training.train();
            EXPECT_FALSE(optimizer->get_cuda_graph_capture_failed());
            return result;
        };
        const TrainingResult expected = train(eager, false);
        const TrainingResult actual = train(graph, true);
        ASSERT_EQ(actual.get_epochs_number(), expected.get_epochs_number());
        EXPECT_TRUE(actual.training_error_history.isApprox(expected.training_error_history, 1.0e-4f));
        if (training_samples < 8)
            EXPECT_TRUE(actual.validation_error_history.isApprox(expected.validation_error_history, 1.0e-4f));
        EXPECT_TRUE(logical_parameters_are_approx(
            eager.get_parameter_specs(), VectorR(eager.get_parameters_map()),
            VectorR(graph.get_parameters_map()), dtype == Type::BF16 ? 2.0e-4f : 2.0e-5f));
    }
}

// The encoder-decoder Transformer's training step must capture into a CUDA
// graph: an exported valid-length record that took a host round trip
// (compute_token_valid_lengths D2H + stream sync) once broke every capture
// and left the whole run eager. Both attention paths are covered, fused
// (SDPA) and unfused, in the precision the benchmarks train in.
static void expect_transformer_step_captures(Type dtype, Index sdpa_min_sequence_length)
{
    Configuration::instance().set(Device::CUDA, dtype);

    string content;
    for (Index sample = 0; sample < 16; ++sample)
    {
        for (Index token = 0; token < 14; ++token)
            content += "w" + to_string((sample * 7 + token * 3) % 23) + (token + 1 < 14 ? " " : "");
        content += "\t";
        for (Index token = 0; token < 15; ++token)
            content += "t" + to_string((sample * 5 + token * 2) % 19) + (token + 1 < 15 ? " " : "");
        content += "\n";
    }
    const string file_path = (filesystem::temp_directory_path()
                              / ("opennn_adam_transformer_graph_" + to_string(int(dtype)) + ".txt")).string();
    { ofstream out(file_path); out << content; }

    set_seed(3);
    TextDataset dataset({.task = TextDataset::Task::SequenceToSequence});
    dataset.read_txt(file_path);
    dataset.set_display(false);
    dataset.split_samples(1.0f, 0.0f, 0.0f);

    Transformer transformer(dataset.get_shape("Input")[0], dataset.get_shape("Decoder")[0],
                            dataset.get_vocabulary_size(), dataset.get_vocabulary_size(VariableRole::Target),
                            32, 4, 64, 1);
    transformer.set_attention_sdpa_min_sequence_length(sdpa_min_sequence_length);

    Loss loss(&transformer, &dataset);
    loss.set_error(Loss::Error::CrossEntropy3d);

    Adam adam(&loss);
    adam.set_batch_size(2);           // 8 whole batches: one grouped graph
    adam.set_cuda_graph(true);
    adam.set_joint_gradient_arena(true);
    adam.set_maximum_epochs(1);
    adam.set_display(false);

    EXPECT_TRUE(isfinite(adam.train().get_training_error()));
    EXPECT_FALSE(adam.get_cuda_graph_capture_failed());

    filesystem::remove(file_path);
}

TEST_F(AdamTest, CudaGraphCapturesTransformerStepSdpaBf16)
{
    expect_transformer_step_captures(Type::BF16, 1);
}

TEST_F(AdamTest, CudaGraphCapturesTransformerStepUnfusedFp32)
{
    expect_transformer_step_captures(Type::FP32, 1 << 20);
}

// A device-resident dataset only takes the gathered fill when the columns are
// also contiguous. Dropping a middle input column leaves it resident but not
// gatherable, and the epoch has to notice: the gathered branch hands the host
// batch back before uploading, so choosing it here uploads a slot nobody
// filled. Both runs train the same model on the same data and must agree.
static float error_with_gap_column(bool resident)
{
    Configuration::instance().set(Device::CUDA, Type::FP32);

    set_seed(1);
    TabularDataset dataset(32, {2}, {1});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    // Put the target between the two inputs. The counts do not change, so the
    // model is identical; only features.inputs stops being contiguous.
    dataset.set_variable_role(Index(1), VariableRole::Target);
    dataset.set_variable_role(Index(2), VariableRole::Input);

    if (resident)
        dataset.set_storage_mode(Dataset::StorageMode::GPUPersistantData);

    ApproximationNetwork network({2}, {6}, {1});
    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);

    Adam adam(&loss);
    adam.set_batch_size(4);
    adam.set_cuda_graph(true);
    adam.set_maximum_epochs(1);
    adam.set_display(false);

    return adam.train().get_training_error();
}

TEST_F(AdamTest, ResidentNonContiguousInputsTrainOnTheirOwnData)
{
    const float host_error = error_with_gap_column(false);
    const float resident_error = error_with_gap_column(true);

    ASSERT_TRUE(isfinite(host_error));
    EXPECT_TRUE(isfinite(resident_error));
    EXPECT_NEAR(resident_error, host_error, 1.0e-4f * max(1.0f, abs(host_error)));
}

TEST_F(AdamTest, CudaGraphGroupedResidentBf16Replay)
{
    Configuration::instance().set(Device::CUDA, Type::BF16);

    set_seed(1);
    TabularDataset dataset(16, {2}, {1});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");
    dataset.set_storage_mode(Dataset::StorageMode::GPUPersistantData);
    const MatrixR raw = dataset.get_data();

    ApproximationNetwork network({2}, {6}, {1});
    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);

    Adam adam(&loss);
    adam.set_batch_size(1);
    adam.set_cuda_graph(true);
    adam.set_maximum_epochs(1);
    adam.set_display(false);

    bool resident_during_training = false;
    adam.post_epoch_callback = [&](Index, float, float, Network*)
    {
        resident_during_training = dataset.is_device_resident();
        EXPECT_TRUE(resident_during_training);
        EXPECT_EQ(dataset.get_device_data_columns(), raw.cols());
    };

    EXPECT_TRUE(isfinite(adam.train().get_training_error()));
    EXPECT_TRUE(resident_during_training);
    EXPECT_TRUE(dataset.get_data().isApprox(raw, 0.0f));
    EXPECT_TRUE(dataset.requests_device_residency());
    EXPECT_FALSE(dataset.is_device_resident());
}

TEST_F(AdamTest, ResidentDatasetCleanupSurvivesCallbackException)
{
    Configuration::instance().set(Device::CUDA, Type::FP32);

    TabularDataset dataset(4, {2}, {1});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");
    dataset.set_storage_mode(Dataset::StorageMode::GPUPersistantData);

    ApproximationNetwork network({2}, {4}, {1});
    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);

    Adam adam(&loss);
    adam.set_batch_size(2);
    adam.set_maximum_epochs(0);
    adam.set_display(false);
    adam.post_batch_callback = [](Network*)
    {
        throw runtime_error("intentional callback failure");
    };

    EXPECT_THROW(adam.train(), runtime_error);
    EXPECT_TRUE(dataset.requests_device_residency());
    EXPECT_FALSE(dataset.is_device_resident());
}
#endif

TEST_F(AdamTest, TrainClassificationCPU)
{
    const MatrixR classification_data = separable_classification_data(16, 3);

    set_seed(2);
    TabularDataset dataset_short(16, {3}, {1});
    dataset_short.set_data(classification_data);
    dataset_short.set_sample_roles("Training");
    ClassificationNetwork network_short({3}, {6}, {1});
    Loss loss_short(&network_short, &dataset_short);
    loss_short.set_error(Loss::Error::CrossEntropy);
    Adam adam_short(&loss_short);
    adam_short.set_learning_rate(0.01f);
    adam_short.set_maximum_epochs(2);
    adam_short.set_display(false);
    const type error_short = adam_short.train().get_training_error();

    set_seed(2);
    TabularDataset dataset_long(16, {3}, {1});
    dataset_long.set_data(classification_data);
    dataset_long.set_sample_roles("Training");
    ClassificationNetwork network_long({3}, {6}, {1});
    Loss loss_long(&network_long, &dataset_long);
    loss_long.set_error(Loss::Error::CrossEntropy);
    Adam adam_long(&loss_long);
    adam_long.set_learning_rate(0.01f);
    adam_long.set_maximum_epochs(300);
    adam_long.set_display(false);
    const type error_long = adam_long.train().get_training_error();

    EXPECT_LT(error_long, error_short);
}

#ifdef OPENNN_HAS_CUDA
TEST_F(AdamTest, TrainClassificationGPU)
{
    Configuration::instance().set(Device::CUDA, Type::FP32);

    const MatrixR classification_data = separable_classification_data(16, 3);

    set_seed(2);
    TabularDataset dataset_short(16, {3}, {1});
    dataset_short.set_data(classification_data);
    dataset_short.set_sample_roles("Training");
    ClassificationNetwork network_short({3}, {6}, {1});
    Loss loss_short(&network_short, &dataset_short);
    loss_short.set_error(Loss::Error::CrossEntropy);
    Adam adam_short(&loss_short);
    adam_short.set_learning_rate(0.01f);
    adam_short.set_maximum_epochs(2);
    adam_short.set_display(false);
    const type error_short = adam_short.train().get_training_error();

    set_seed(2);
    TabularDataset dataset_long(16, {3}, {1});
    dataset_long.set_data(classification_data);
    dataset_long.set_sample_roles("Training");
    ClassificationNetwork network_long({3}, {6}, {1});
    Loss loss_long(&network_long, &dataset_long);
    loss_long.set_error(Loss::Error::CrossEntropy);
    Adam adam_long(&loss_long);
    adam_long.set_learning_rate(0.01f);
    adam_long.set_maximum_epochs(300);
    adam_long.set_display(false);
    const type error_long = adam_long.train().get_training_error();

    EXPECT_LT(error_long, error_short);
}
#endif

static void expect_forecasting_training_reduces_error()
{
    set_seed(3);
    TabularDataset dataset(24, {1}, {1});
    dataset.set_data_random();
    dataset.configure_forecasting(3);
    dataset.set_sample_roles("Training");
    ForecastingNetwork network(dataset.get_input_shape(), {4}, dataset.get_target_shape());

    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);

    Adam adam(&loss);
    adam.set_display(false);

    adam.set_maximum_epochs(0);
    const type error_before = adam.train().get_training_error();

    adam.set_maximum_epochs(200);
    const type error_after = adam.train().get_training_error();

    EXPECT_LT(error_after, error_before);
}

TEST_F(AdamTest, TrainForecastingCPU)
{
    expect_forecasting_training_reduces_error();
}

#ifdef OPENNN_HAS_CUDA
TEST_F(AdamTest, TrainForecastingGPU)
{
    Configuration::instance().set(Device::CUDA, Type::FP32);
    expect_forecasting_training_reduces_error();
}
#endif

// Training names the network after the dataset. A forecasting window has one input
// per variable and lag and one output per variable and step ahead; the bare
// variable names left fewer names than neurons, which reports then indexed past.
TEST_F(AdamTest, ForecastingTrainingNamesEveryInputAndOutput)
{
    set_seed(3);
    TabularDataset dataset(24, {2}, {1});
    dataset.set_variable_names({"temperature", "pressure", "ozone"});
    dataset.set_data_random();
    dataset.configure_forecasting(3, 2, true);
    dataset.set_sample_roles("Training");
    ForecastingNetwork network(dataset.get_input_shape(), {4}, dataset.get_target_shape());

    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);
    Adam adam(&loss);
    adam.set_display(false);
    adam.set_maximum_epochs(1);
    adam.train();

    const vector<string> inputs = network.get_input_feature_names();
    ASSERT_EQ(Index(inputs.size()), network.get_inputs_number());
    EXPECT_EQ(inputs.front(), "temperature_lag0");
    EXPECT_EQ(inputs.back(), "pressure_lag2");
    EXPECT_EQ(network.get_output_feature_names(), (vector<string>{"ozone_ahead_t1", "ozone_ahead_t2"}));
}

TEST_F(AdamTest, TrainImageClassificationCPU)
{
    const filesystem::path root = write_image_classification_dataset();

    set_seed(4);
    ImageDataset dataset_short(root);
    dataset_short.set_sample_roles("Training");
    ImageClassificationNetwork network_short(dataset_short.get_input_shape(), {4}, dataset_short.get_target_shape());
    Loss loss_short(&network_short, &dataset_short);
    loss_short.set_error(Loss::Error::CrossEntropy);
    Adam adam_short(&loss_short);
    adam_short.set_learning_rate(0.01f);
    adam_short.set_maximum_epochs(1);
    adam_short.set_display(false);
    const type error_short = adam_short.train().get_training_error();

    set_seed(4);
    ImageDataset dataset_long(root);
    dataset_long.set_sample_roles("Training");
    ImageClassificationNetwork network_long(dataset_long.get_input_shape(), {4}, dataset_long.get_target_shape());
    Loss loss_long(&network_long, &dataset_long);
    loss_long.set_error(Loss::Error::CrossEntropy);
    Adam adam_long(&loss_long);
    adam_long.set_learning_rate(0.01f);
    adam_long.set_maximum_epochs(60);
    adam_long.set_display(false);
    const type error_long = adam_long.train().get_training_error();

    remove_image_classification_dataset(root);

    EXPECT_LT(error_long, error_short);
}

#ifdef OPENNN_HAS_CUDA
TEST_F(AdamTest, TrainImageClassificationGPU)
{
    Configuration::instance().set(Device::CUDA, Type::FP32);

    const filesystem::path root = write_image_classification_dataset();

    set_seed(4);
    ImageDataset dataset_short(root);
    dataset_short.set_sample_roles("Training");
    ImageClassificationNetwork network_short(dataset_short.get_input_shape(), {4}, dataset_short.get_target_shape());
    Loss loss_short(&network_short, &dataset_short);
    loss_short.set_error(Loss::Error::CrossEntropy);
    Adam adam_short(&loss_short);
    adam_short.set_learning_rate(0.01f);
    adam_short.set_maximum_epochs(1);
    adam_short.set_display(false);
    const type error_short = adam_short.train().get_training_error();

    set_seed(4);
    ImageDataset dataset_long(root);
    dataset_long.set_sample_roles("Training");
    ImageClassificationNetwork network_long(dataset_long.get_input_shape(), {4}, dataset_long.get_target_shape());
    Loss loss_long(&network_long, &dataset_long);
    loss_long.set_error(Loss::Error::CrossEntropy);
    Adam adam_long(&loss_long);
    adam_long.set_learning_rate(0.01f);
    adam_long.set_maximum_epochs(60);
    adam_long.set_display(false);
    const type error_long = adam_long.train().get_training_error();

    remove_image_classification_dataset(root);

    EXPECT_LT(error_long, error_short);
}
#endif

TEST_F(AdamTest, TrainTextClassificationCPU)
{
    const string file_path = write_text_classification_file();

    set_seed(5);
    TextDataset dataset_short;
    dataset_short.set_storage_mode(Dataset::StorageMode::Matrix);
    dataset_short.set_separator(Dataset::Separator::Tab);
    dataset_short.set_has_header(false);
    dataset_short.set_display(false);
    dataset_short.read_txt(file_path);
    dataset_short.set_sample_roles("Training");
    TextClassificationNetwork network_short(
        {dataset_short.get_vocabulary_size(), dataset_short.get_sequence_length(), 16},
        {2},
        {dataset_short.get_features_number(VariableRole::Target)});
    Loss loss_short(&network_short, &dataset_short);
    loss_short.set_error(Loss::Error::CrossEntropy);
    Adam adam_short(&loss_short);
    adam_short.set_maximum_epochs(2);
    adam_short.set_display(false);
    const type error_short = adam_short.train().get_training_error();

    set_seed(5);
    TextDataset dataset_long;
    dataset_long.set_storage_mode(Dataset::StorageMode::Matrix);
    dataset_long.set_separator(Dataset::Separator::Tab);
    dataset_long.set_has_header(false);
    dataset_long.set_display(false);
    dataset_long.read_txt(file_path);
    dataset_long.set_sample_roles("Training");
    TextClassificationNetwork network_long(
        {dataset_long.get_vocabulary_size(), dataset_long.get_sequence_length(), 16},
        {2},
        {dataset_long.get_features_number(VariableRole::Target)});
    Loss loss_long(&network_long, &dataset_long);
    loss_long.set_error(Loss::Error::CrossEntropy);
    Adam adam_long(&loss_long);
    adam_long.set_maximum_epochs(150);
    adam_long.set_display(false);
    const type error_long = adam_long.train().get_training_error();

    remove_text_classification_file(file_path);

    EXPECT_LT(error_long, error_short);
}

#ifdef OPENNN_HAS_CUDA
TEST_F(AdamTest, TrainTextClassificationGPU)
{
    Configuration::instance().set(Device::CUDA, Type::FP32);

    const string file_path = write_text_classification_file();

    set_seed(5);
    TextDataset dataset_short;
    dataset_short.set_storage_mode(Dataset::StorageMode::Matrix);
    dataset_short.set_separator(Dataset::Separator::Tab);
    dataset_short.set_has_header(false);
    dataset_short.set_display(false);
    dataset_short.read_txt(file_path);
    dataset_short.set_sample_roles("Training");
    TextClassificationNetwork network_short(
        {dataset_short.get_vocabulary_size(), dataset_short.get_sequence_length(), 16},
        {2},
        {dataset_short.get_features_number(VariableRole::Target)});
    Loss loss_short(&network_short, &dataset_short);
    loss_short.set_error(Loss::Error::CrossEntropy);
    Adam adam_short(&loss_short);
    adam_short.set_maximum_epochs(2);
    adam_short.set_display(false);
    const type error_short = adam_short.train().get_training_error();

    set_seed(5);
    TextDataset dataset_long;
    dataset_long.set_storage_mode(Dataset::StorageMode::Matrix);
    dataset_long.set_separator(Dataset::Separator::Tab);
    dataset_long.set_has_header(false);
    dataset_long.set_display(false);
    dataset_long.read_txt(file_path);
    dataset_long.set_sample_roles("Training");
    TextClassificationNetwork network_long(
        {dataset_long.get_vocabulary_size(), dataset_long.get_sequence_length(), 16},
        {2},
        {dataset_long.get_features_number(VariableRole::Target)});
    Loss loss_long(&network_long, &dataset_long);
    loss_long.set_error(Loss::Error::CrossEntropy);
    Adam adam_long(&loss_long);
    adam_long.set_maximum_epochs(150);
    adam_long.set_display(false);
    const type error_long = adam_long.train().get_training_error();

    remove_text_classification_file(file_path);

    EXPECT_LT(error_long, error_short);
}
#endif

TEST_F(AdamTest, LearningRateEffect)
{
    set_seed(6);
    TabularDataset dataset_trained(16, {2}, {1});
    dataset_trained.set_data_random();
    dataset_trained.set_sample_roles("Training");
    ApproximationNetwork network_trained({2}, {6}, {1});
    Loss loss_trained(&network_trained, &dataset_trained);
    loss_trained.set_error(Loss::Error::MeanSquaredError);
    Adam adam_trained(&loss_trained);
    adam_trained.set_learning_rate(0.01f);
    adam_trained.set_maximum_epochs(2);
    adam_trained.set_display(false);
    const type error_before = adam_trained.train().get_training_error();
    adam_trained.set_maximum_epochs(200);
    const type error_after = adam_trained.train().get_training_error();
    EXPECT_LT(error_after, error_before);

    set_seed(6);
    TabularDataset dataset_frozen(16, {2}, {1});
    dataset_frozen.set_data_random();
    dataset_frozen.set_sample_roles("Training");
    ApproximationNetwork network_frozen({2}, {6}, {1});
    Loss loss_frozen(&network_frozen, &dataset_frozen);
    loss_frozen.set_error(Loss::Error::MeanSquaredError);
    Adam adam_frozen(&loss_frozen);
    adam_frozen.set_learning_rate(0.0f);
    adam_frozen.set_maximum_epochs(2);
    adam_frozen.set_display(false);
    const type frozen_before = adam_frozen.train().get_training_error();
    adam_frozen.set_maximum_epochs(200);
    const type frozen_after = adam_frozen.train().get_training_error();
    EXPECT_FLOAT_EQ(frozen_after, frozen_before);
}

TEST_F(AdamTest, BetaSettersConverge)
{
    set_seed(7);
    TabularDataset dataset(16, {2}, {1});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");
    ApproximationNetwork network({2}, {6}, {1});
    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);
    Adam adam(&loss);
    adam.set_beta_1(0.9f);
    adam.set_beta_2(0.999f);
    adam.set_learning_rate(0.01f);
    adam.set_display(false);

    adam.set_maximum_epochs(2);
    const type error_short = adam.train().get_training_error();
    adam.set_maximum_epochs(200);
    const type error_long = adam.train().get_training_error();

    EXPECT_LT(error_long, error_short);
}

TEST_F(AdamTest, StoppingMaximumEpochs)
{
    set_seed(8);
    TabularDataset dataset(16, {2}, {1});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");
    ApproximationNetwork network({2}, {6}, {1});
    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);
    Adam adam(&loss);
    adam.set_maximum_epochs(5);
    adam.set_display(false);

    const TrainingResult training_results = adam.train();

    EXPECT_EQ(training_results.get_epochs_number(), 5);
    EXPECT_EQ(training_results.get_epochs_number(), training_results.training_error_history.size());
}

TEST_F(AdamTest, StoppingLossGoal)
{
    set_seed(9);
    TabularDataset dataset(4, {1}, {1});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");
    ApproximationNetwork network({1}, {6}, {1});
    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);
    Adam adam(&loss);

    const type training_loss_goal = type(0.1);
    adam.set_loss_goal(training_loss_goal);
    adam.set_learning_rate(0.05f);
    adam.set_maximum_epochs(10000);
    adam.set_maximum_time(1000.0);
    adam.set_display(false);

    const TrainingResult training_results = adam.train();

    EXPECT_LE(training_results.get_training_error(), training_loss_goal);
}

TEST_F(AdamTest, StoppingMaximumTime)
{
    set_seed(10);
    TabularDataset dataset(16, {2}, {1});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");
    ApproximationNetwork network({2}, {6}, {1});
    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);
    Adam adam(&loss);
    adam.set_maximum_epochs(1000000);
    adam.set_maximum_time(0.5);
    adam.set_display(false);

    const time_t start = time(nullptr);
    const TrainingResult training_results = adam.train();
    const double elapsed = difftime(time(nullptr), start);

    EXPECT_LT(training_results.get_epochs_number(), 1000000);
    EXPECT_LT(elapsed, 30.0);
}

TEST_F(AdamTest, Determinism)
{
    set_threads_number(1);

    set_seed(11);
    TabularDataset dataset_first(16, {2}, {1});
    dataset_first.set_data_random();
    dataset_first.set_sample_roles("Training");
    ApproximationNetwork network_first({2}, {6}, {1});
    Loss loss_first(&network_first, &dataset_first);
    loss_first.set_error(Loss::Error::MeanSquaredError);
    Adam adam_first(&loss_first);
    adam_first.set_batch_size(16);
    adam_first.set_maximum_epochs(50);
    adam_first.set_display(false);
    const type error_first = adam_first.train().get_training_error();

    set_seed(11);
    TabularDataset dataset_second(16, {2}, {1});
    dataset_second.set_data_random();
    dataset_second.set_sample_roles("Training");
    ApproximationNetwork network_second({2}, {6}, {1});
    Loss loss_second(&network_second, &dataset_second);
    loss_second.set_error(Loss::Error::MeanSquaredError);
    Adam adam_second(&loss_second);
    adam_second.set_batch_size(16);
    adam_second.set_maximum_epochs(50);
    adam_second.set_display(false);
    const type error_second = adam_second.train().get_training_error();

    EXPECT_FLOAT_EQ(error_first, error_second);
}

TEST_F(AdamTest, RepeatedTrainingResetsState)
{
    set_threads_number(1);
    set_seed(17);

    TabularDataset dataset(16, {2}, {1});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    ApproximationNetwork network({2}, {6}, {1});
    const VectorR initial_parameters = network.get_parameters_map();

    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);

    Adam adam(&loss);
    adam.set_batch_size(16);
    adam.set_maximum_epochs(20);
    adam.set_display(false);

    set_seed(19);
    const float first_error = adam.train().get_training_error();

    network.set_parameters(initial_parameters);
    set_seed(19);
    const float second_error = adam.train().get_training_error();

    EXPECT_FLOAT_EQ(first_error, second_error);
}

TEST_F(AdamTest, JsonKeepsTheSettingsThatChangeTheTrainedModel)
{
    Adam adam;
    adam.set_validation_period(5);
    adam.set_restore_best(false);
    adam.set_refit_scaling(false);
    adam.set_shuffle(false);

    Json written;
    adam.to_JSON(written);
    const Json& settings = written.at("Adam");
    EXPECT_EQ(settings.at("ValidationPeriod").as_long(), 5);
    EXPECT_FALSE(settings.at("RestoreBest").as_bool());
    EXPECT_FALSE(settings.at("RefitScaling").as_bool());
    EXPECT_FALSE(settings.at("Shuffle").as_bool());

    Adam loaded;
    loaded.from_JSON(Json::parse(written.dump()));
    Json rewritten;
    loaded.to_JSON(rewritten);
    EXPECT_EQ(rewritten.dump(), written.dump());

    // A file written before these keys existed keeps the defaults.
    Json older = Json::parse(written.dump());
    std::erase_if(older["Adam"].as_object(), [](const auto& member)
    {
        return member.first == "ValidationPeriod" || member.first == "RestoreBest"
            || member.first == "RefitScaling" || member.first == "Shuffle";
    });
    Adam from_older;
    from_older.from_JSON(older);
    Json defaults;
    from_older.to_JSON(defaults);
    EXPECT_EQ(defaults.at("Adam").at("ValidationPeriod").as_long(), 1);
    EXPECT_TRUE(defaults.at("Adam").at("RestoreBest").as_bool());
    EXPECT_TRUE(defaults.at("Adam").at("RefitScaling").as_bool());
    EXPECT_TRUE(defaults.at("Adam").at("Shuffle").as_bool());
}

TEST_F(AdamTest, AutomaticBatchSizeGrowsWithMemoryAndCountsValidationCPU)
{
    EXPECT_GT(available_host_memory(), size_t(0));

    set_seed(5);
    CapacityProblem validated(10, SampleRole::Validation);
    CapacityProblem unvalidated(10, SampleRole::None);
    const BatchCapacityProbe validated_probe(&validated.loss);
    const BatchCapacityProbe unvalidated_probe(&unvalidated.loss);

    // No budget leaves room for the fixed memory.
    EXPECT_ANY_THROW(validated_probe.capacity(0));

    // Enough memory takes every training sample in one batch.
    EXPECT_EQ(validated_probe.capacity(Index(1) << 40), 120);
    EXPECT_EQ(unvalidated_probe.capacity(Index(1) << 40), 120);

    const Index automatic = unvalidated_probe.get_maximum_batch_size();
    EXPECT_GE(automatic, 1);
    EXPECT_LE(automatic, 120);

    const auto without_validation = capacities(unvalidated_probe);
    expect_smaller_somewhere(capacities(validated_probe), without_validation);
    CapacityProblem shared(120, SampleRole::Validation);
    const BatchCapacityProbe shared_probe(&shared.loss);
    expect_smaller_somewhere(capacities(shared_probe), without_validation);

    // Two full batches share the same 60 rows. One more validation sample
    // needs exactly one additional row. CPU admits 80% of the budget.
    constexpr Index batch = 60;
    constexpr Index row_bytes = 65 * sizeof(float);
    const auto& network = shared.network;
    const Index fixed = (network.get_states_size() + 4 * network.get_parameters_buffer_size()) * sizeof(float);
    const Index bytes = fixed + batch * row_bytes + get_aligned_bytes(network.get_forward_specs(batch))
                      + get_aligned_bytes(network.get_backward_specs(batch)) + get_aligned_bytes(batch, Type::FP32);
    const Index budget = 5 * bytes / 4;
    EXPECT_EQ(shared_probe.capacity(budget), batch);
    EXPECT_LT(shared_probe.capacity(budget - 1), batch);

    CapacityProblem partial(121, SampleRole::Validation);
    const BatchCapacityProbe partial_probe(&partial.loss);
    EXPECT_LT(partial_probe.capacity(budget), batch);
    EXPECT_EQ(partial_probe.capacity(budget + 5 * row_bytes / 4), batch);
}

TEST_F(AdamTest, AutomaticBatchSizeCountsLocalTrainingRowsAndAllValidationRows)
{
    CapacityProblem problem(13, SampleRole::Validation);
    const BatchCapacityProbe probe(&problem.loss);
    const auto parallel = capacities(probe, 2);
    for (Index i = 60; i < 120; ++i) problem.dataset.set_sample_role(i, SampleRole::None);
    EXPECT_EQ(parallel, capacities(probe));
    EXPECT_EQ(parallel.back(), 60);
}

TEST_F(AdamTest, AutomaticBatchSizeCountsDeviceSlotsAndValidationPoolGPU)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    Configuration::instance().set(Device::CUDA, Type::FP32);

    set_seed(6);
    CapacityProblem shared(120, SampleRole::Validation);
    CapacityProblem small(10, SampleRole::Validation);
    CapacityProblem unvalidated(120, SampleRole::None);

    // Shared device slots still need space for a partial validation batch.
    // A smaller validation set needs one batch and its own propagation.
    const BatchCapacityProbe shared_probe(&shared.loss);
    const BatchCapacityProbe small_probe(&small.loss);
    const BatchCapacityProbe unvalidated_probe(&unvalidated.loss);
    const vector<Index> without_validation = capacities(unvalidated_probe);
    const auto with_shared_slots = capacities(shared_probe);
    EXPECT_EQ(with_shared_slots.back(), 120);
    expect_smaller_somewhere(with_shared_slots, without_validation);
    expect_smaller_somewhere(capacities(small_probe), without_validation);

    const auto& network = small.network;
    const auto propagation = [&](Index rows)
    {
        return get_aligned_bytes(network.get_forward_specs(rows))
             + get_aligned_bytes(network.get_backward_specs(rows)) + get_aligned_bytes(rows, Type::FP32);
    };
    const Index bytes = (network.get_states_size() + 4 * network.get_parameters_buffer_size()
                         + (120 + 10) * 65) * sizeof(float) + propagation(120) + propagation(10);
    EXPECT_EQ(small_probe.capacity(5 * bytes / 4), 120);
    EXPECT_LT(small_probe.capacity(5 * bytes / 4 - 1), 120);

    // A CUDA graph run allocates a slot per pipeline at least, more than an
    // eager ring of one device batch.
    BatchCapacityProbe graph_probe(&unvalidated.loss);
    graph_probe.set_cuda_graph(true);
    BatchCapacityProbe eager_probe(&unvalidated.loss);
    eager_probe.set_device_batch_pool_size(1);
    expect_smaller_somewhere(capacities(graph_probe), capacities(eager_probe));
}
