// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"
#include "opennn/core/configuration.h"
#include "opennn/dataset/text_dataset.h"
#include "opennn/core/random_utilities.h"
#include "opennn/network/back_propagation.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/models/models.h"
#include "opennn/training/sgd.h"
#include "opennn/dataset/tabular_dataset.h"
#include "opennn/dataset/image_dataset.h"
#include "opennn/training/loss.h"
#include "opennn/core/device_backend.h"

#include "tests/common/test_helpers.h"
#include "gtest/gtest.h"

using namespace opennn;
using namespace opennn_test;

namespace
{
    filesystem::path write_sgd_image_classification_dataset()
    {
        const filesystem::path root = filesystem::temp_directory_path() / "opennn_sgd_image_classification";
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

    void remove_sgd_image_classification_dataset(const filesystem::path& root)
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

    string write_sgd_text_classification_file()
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

        const string file_path = (filesystem::temp_directory_path() / "opennn_sgd_text_classification.txt").string();

        ofstream outfile(file_path);
        outfile << content;
        outfile.close();

        return file_path;
    }

    void remove_sgd_text_classification_file(const string& file_path)
    {
        error_code error;
        filesystem::remove(file_path, error);
        filesystem::remove_all(file_path + ".cache", error);
    }

    class GradientClipProbe final : public Optimizer
    {
    public:
        static void clip(BackPropagation& back_propagation, float max_norm)
        {
            clip_gradient_norm(back_propagation, max_norm);
        }
    };
}

class SGDTest : public ::testing::Test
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

TEST_F(SGDTest, GpuClipWorkspaceIsBackwardOwned)
{
    if (!device::has_cuda_device())
        GTEST_SKIP() << "No CUDA device.";

    Configuration::instance().set(Device::CUDA, Type::FP32);

    Network network;
    network.add_layer(
        make_unique<opennn::Dense>(Shape{2}, Shape{1}, "Identity"));
    network.compile(Device::CUDA);
    network.set_parameters_random();

    Loss loss(&network);
    BackPropagation first(1, loss);
    BackPropagation second(1, loss);

    const Index gradient_size = first.gradient.size_in_floats();
    vector<float> gradient(size_t(gradient_size), 2.0f);
    const Index gradient_bytes = gradient_size * Index(sizeof(float));
    device::copy_async(first.gradient.data(), gradient.data(), gradient_bytes,
                       device::CopyKind::HostToDevice);
    device::copy_async(second.gradient.data(), gradient.data(), gradient_bytes,
                       device::CopyKind::HostToDevice);

    GradientClipProbe::clip(first, 1.0f);
    GradientClipProbe::clip(second, 1.0f);

    vector<float> clipped(static_cast<size_t>(gradient_size), 0.0f);
    device::copy_async(clipped.data(), first.gradient.data(), gradient_bytes,
                       device::CopyKind::DeviceToHost);
    device::synchronize(device::get_compute_stream());

    ASSERT_FALSE(first.execution_workspace.empty());
    ASSERT_FALSE(second.execution_workspace.empty());
    EXPECT_NE(first.execution_workspace.data(), second.execution_workspace.data());

    const float clipped_norm = sqrt(inner_product(
        clipped.begin(), clipped.end(), clipped.begin(), 0.0f));
    EXPECT_NEAR(clipped_norm, 1.0f, 1.0e-5f);
}

TEST_F(SGDTest, GpuClipSupportsTailAndCudaGraph)
{
    if (!device::has_cuda_device())
        GTEST_SKIP() << "No CUDA device.";

    Configuration::instance().set(Device::CUDA, Type::FP32);

    TabularDataset dataset(10, {2}, {1});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    ApproximationNetwork network({2}, {4}, {1});
    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);

    SGD optimizer(&loss);
    optimizer.set_initial_learning_rate(0.01f);
    optimizer.set_batch_size(4);
    optimizer.set_gradient_clip_norm(0.5f);
    optimizer.set_joint_gradient_arena(true);
    optimizer.set_cuda_graph(true);
    optimizer.set_maximum_epochs(2);
    optimizer.set_display(false);

    EXPECT_TRUE(isfinite(optimizer.train().get_training_error()));
}

TEST_F(SGDTest, DefaultConstructor)
{
    SGD sgd;

    EXPECT_TRUE(sgd.get_loss() == nullptr);
}

TEST_F(SGDTest, GeneralConstructor)
{
    Loss loss;
    SGD sgd(&loss);

    EXPECT_TRUE(sgd.get_loss() != nullptr);
}

TEST_F(SGDTest, TrainApproximationCPU)
{
    set_seed(1);
    TabularDataset dataset_short(16, {2}, {1});
    dataset_short.set_data_random();
    dataset_short.set_sample_roles("Training");
    ApproximationNetwork network_short({2}, {6}, {1});
    Loss loss_short(&network_short, &dataset_short);
    loss_short.set_error(Loss::Error::MeanSquaredError);
    SGD sgd_short(&loss_short);
    sgd_short.set_initial_learning_rate(0.05f);
    sgd_short.set_maximum_epochs(2);
    sgd_short.set_display(false);
    const type error_short = sgd_short.train().get_training_error();

    set_seed(1);
    TabularDataset dataset_long(16, {2}, {1});
    dataset_long.set_data_random();
    dataset_long.set_sample_roles("Training");
    ApproximationNetwork network_long({2}, {6}, {1});
    Loss loss_long(&network_long, &dataset_long);
    loss_long.set_error(Loss::Error::MeanSquaredError);
    SGD sgd_long(&loss_long);
    sgd_long.set_initial_learning_rate(0.05f);
    sgd_long.set_maximum_epochs(300);
    sgd_long.set_display(false);
    const type error_long = sgd_long.train().get_training_error();

    EXPECT_LT(error_long, error_short);
}

#ifdef OPENNN_HAS_CUDA
TEST_F(SGDTest, TrainApproximationGPU)
{
    Configuration::instance().set(Device::CUDA, Type::FP32);

    set_seed(1);
    TabularDataset dataset_short(16, {2}, {1});
    dataset_short.set_data_random();
    dataset_short.set_sample_roles("Training");
    ApproximationNetwork network_short({2}, {6}, {1});
    Loss loss_short(&network_short, &dataset_short);
    loss_short.set_error(Loss::Error::MeanSquaredError);
    SGD sgd_short(&loss_short);
    sgd_short.set_initial_learning_rate(0.05f);
    sgd_short.set_maximum_epochs(2);
    sgd_short.set_display(false);
    const type error_short = sgd_short.train().get_training_error();

    set_seed(1);
    TabularDataset dataset_long(16, {2}, {1});
    dataset_long.set_data_random();
    dataset_long.set_sample_roles("Training");
    ApproximationNetwork network_long({2}, {6}, {1});
    Loss loss_long(&network_long, &dataset_long);
    loss_long.set_error(Loss::Error::MeanSquaredError);
    SGD sgd_long(&loss_long);
    sgd_long.set_initial_learning_rate(0.05f);
    sgd_long.set_maximum_epochs(300);
    sgd_long.set_display(false);
    const type error_long = sgd_long.train().get_training_error();

    EXPECT_LT(error_long, error_short);
}

TEST_F(SGDTest, CudaWarmupLeavesExactlyOneUpdatePerBatch)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";

    constexpr Index batch = 128;
    constexpr Index samples = 2 * batch + 1;
    MatrixR data = MatrixR::Zero(samples, 2);
    data.col(1).setOnes();

    for (Type dtype : {Type::FP32, Type::BF16})
    {
        if (dtype == Type::BF16 && device::cuda_compute_capability() < 80) continue;
        Configuration::instance().set(Device::CUDA, dtype);
        for (bool graph : {false, true})
        {
            SCOPED_TRACE(testing::Message() << "dtype=" << int(dtype) << " graph=" << graph);
            TabularDataset dataset(samples, {1}, {1});
            dataset.set_data(data);
            dataset.set_variable_scalers("None");
            dataset.set_sample_roles(SampleRole::Training);
            if (graph) dataset.set_storage_mode(Dataset::StorageMode::GPUPersistantData);

            Network network;
            auto dense = make_unique<opennn::Dense>(Shape{1}, Shape{1}, "Identity");
            const auto& projection = dense->get_projection();
            network.add_layer(std::move(dense));
            network.compile();
            network.set_parameters(VectorR::Zero(network.get_parameters_buffer_size()));

            Loss loss(&network, &dataset);
            loss.set_error(Loss::Error::MeanSquaredError);
            SGD optimizer(&loss);
            optimizer.set_batch_size(batch);
            optimizer.set_maximum_epochs(1);
            optimizer.set_shuffle(false);
            optimizer.set_display(false);
            optimizer.set_cuda_graph(graph);
            optimizer.set_initial_learning_rate(0.5f);
            optimizer.set_initial_decay(0.0f);
            optimizer.set_momentum(0.25f);
            optimizer.set_nesterov(false);
            EXPECT_EQ(optimizer.train().get_epochs_number(), 1);
            EXPECT_FALSE(optimizer.get_cuda_graph_capture_failed());

            // MSE gives db = bias - 1. The two full batches and one tail
            // add 0.5, 0.375 and 0.15625 to the bias, all exact in BF16.
            const Network::HostParametersGuard guard(network);
            EXPECT_EQ(projection.bias.as_vector()(0), 1.03125f);
            EXPECT_EQ(projection.weights.as_vector()(0), 0.0f);
        }
    }
}

TEST_F(SGDTest, CudaGraphTracksBatchCallbackChangesBetweenEpochs)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    Configuration::instance().set(Device::CUDA, Type::FP32);
    constexpr Index batch = 128;
    constexpr Index samples = 4 * batch;
    TabularDataset dataset(samples, {1}, {1});
    dataset.set_data_constant(1.0f);
    dataset.set_variable_scalers("None");
    dataset.set_sample_roles(SampleRole::Training);

    const auto run = [&](bool graph, bool initially_enabled)
    {
        ApproximationNetwork network({1}, {}, {1});
        network.set_parameters(VectorR::Zero(network.get_parameters_buffer_size()));
        Loss loss(&network, &dataset);
        loss.set_error(Loss::Error::MeanSquaredError);
        SGD optimizer(&loss);
        optimizer.set_batch_size(batch);
        optimizer.set_maximum_epochs(3);
        optimizer.set_initial_learning_rate(0.05f);
        optimizer.set_initial_decay(0.0f);
        optimizer.set_shuffle(false);
        optimizer.set_display(false);
        optimizer.set_cuda_graph(graph);

        vector<VectorR> trajectory;
        const auto record = [&](const Network* current)
        {
            auto& weights = trajectory.emplace_back(current->get_parameters_buffer_size());
            device::copy_async(weights.data(), current->get_parameters_data(), weights.size() * sizeof(float),
                               device::copy_kind(current->get_parameters_device(), Device::CPU), device::get_compute_stream());
            device::synchronize(device::get_compute_stream());
        };
        if (initially_enabled) optimizer.post_batch_callback = record;
        optimizer.post_epoch_callback = [&](Index, float, float, Network*)
        {
            if (optimizer.post_batch_callback) optimizer.post_batch_callback = {};
            else optimizer.post_batch_callback = record;
        };
        EXPECT_EQ(optimizer.train().get_epochs_number(), 3);
        EXPECT_FALSE(optimizer.get_cuda_graph_capture_failed());
        EXPECT_EQ(trajectory.size(), initially_enabled ? 8u : 4u);
        record(&network);
        return trajectory;
    };

    for (bool initially_enabled : {false, true})
    {
        SCOPED_TRACE(initially_enabled);
        const auto eager = run(false, initially_enabled);
        const auto captured = run(true, initially_enabled);
        ASSERT_EQ(captured.size(), eager.size());
        for (size_t i = 0; i < eager.size(); ++i)
            EXPECT_TRUE(captured[i].isApprox(eager[i], 1.0e-6f)) << "snapshot " << i;
    }
}

TEST_F(SGDTest, JointGradientArenaMatchesContiguousSgdGPU)
{
    Configuration::instance().set(Device::CUDA, Type::BF16);

    set_seed(19);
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

        SGD sgd(&loss);
        sgd.set_initial_learning_rate(0.01f);
        sgd.set_momentum(0.9f);
        sgd.set_nesterov(true);
        sgd.set_batch_size(8);
        sgd.set_maximum_epochs(0);
        sgd.set_display(false);
        sgd.set_shuffle(false);
        sgd.set_cuda_graph(false);
        sgd.set_joint_gradient_arena(joint_gradient_arena);
        EXPECT_TRUE(isfinite(sgd.train().get_training_error()));

        return VectorR(network.get_parameters_map());
    };

    const VectorR joint_parameters = train_once(joint_network, true);
    const VectorR contiguous_parameters = train_once(contiguous_network, false);

    ASSERT_EQ(joint_parameters.size(), contiguous_parameters.size());
    EXPECT_TRUE(logical_parameters_are_approx(
        joint_network.get_parameter_specs(),
        joint_parameters, contiguous_parameters, 1.0e-7f));
}

TEST_F(SGDTest, JointGradientArenaSupportsCudaGraphRemainderGPU)
{
    Configuration::instance().set(Device::CUDA, Type::BF16);

    set_seed(23);
    TabularDataset dataset(10, {3}, {2});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    ApproximationNetwork network({3}, {7}, {2});
    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);

    SGD sgd(&loss);
    sgd.set_initial_learning_rate(0.01f);
    sgd.set_momentum(0.9f);
    sgd.set_nesterov(true);
    sgd.set_batch_size(4);
    sgd.set_maximum_epochs(0);
    sgd.set_display(false);
    sgd.set_cuda_graph(true);
    sgd.set_joint_gradient_arena(true);

    Index batches_processed = 0;
    sgd.post_batch_callback = [&](Network*) { ++batches_processed; };

    EXPECT_TRUE(isfinite(sgd.train().get_training_error()));
    EXPECT_EQ(batches_processed, 3);
    EXPECT_FALSE(sgd.get_cuda_graph_capture_failed());
}
#endif

TEST_F(SGDTest, TrainClassificationCPU)
{
    const MatrixR classification_data = separable_classification_data(16, 3);

    set_seed(2);
    TabularDataset dataset_short(16, {3}, {1});
    dataset_short.set_data(classification_data);
    dataset_short.set_sample_roles("Training");
    ClassificationNetwork network_short({3}, {6}, {1});
    Loss loss_short(&network_short, &dataset_short);
    loss_short.set_error(Loss::Error::CrossEntropy);
    SGD sgd_short(&loss_short);
    sgd_short.set_initial_learning_rate(0.1f);
    sgd_short.set_maximum_epochs(2);
    sgd_short.set_display(false);
    const type error_short = sgd_short.train().get_training_error();

    set_seed(2);
    TabularDataset dataset_long(16, {3}, {1});
    dataset_long.set_data(classification_data);
    dataset_long.set_sample_roles("Training");
    ClassificationNetwork network_long({3}, {6}, {1});
    Loss loss_long(&network_long, &dataset_long);
    loss_long.set_error(Loss::Error::CrossEntropy);
    SGD sgd_long(&loss_long);
    sgd_long.set_initial_learning_rate(0.1f);
    sgd_long.set_maximum_epochs(400);
    sgd_long.set_display(false);
    const type error_long = sgd_long.train().get_training_error();

    EXPECT_LT(error_long, error_short);
}

#ifdef OPENNN_HAS_CUDA
TEST_F(SGDTest, TrainClassificationGPU)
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
    SGD sgd_short(&loss_short);
    sgd_short.set_initial_learning_rate(0.1f);
    sgd_short.set_maximum_epochs(2);
    sgd_short.set_display(false);
    const type error_short = sgd_short.train().get_training_error();

    set_seed(2);
    TabularDataset dataset_long(16, {3}, {1});
    dataset_long.set_data(classification_data);
    dataset_long.set_sample_roles("Training");
    ClassificationNetwork network_long({3}, {6}, {1});
    Loss loss_long(&network_long, &dataset_long);
    loss_long.set_error(Loss::Error::CrossEntropy);
    SGD sgd_long(&loss_long);
    sgd_long.set_initial_learning_rate(0.1f);
    sgd_long.set_maximum_epochs(400);
    sgd_long.set_display(false);
    const type error_long = sgd_long.train().get_training_error();

    EXPECT_LT(error_long, error_short);
}
#endif

TEST_F(SGDTest, TrainForecastingCPU)
{
    set_seed(3);
    TabularDataset dataset_short(24, {1}, {1});
    dataset_short.set_data_random();
    dataset_short.configure_forecasting(3);
    dataset_short.set_sample_roles("Training");
    ForecastingNetwork network_short(dataset_short.get_input_shape(), {4}, dataset_short.get_target_shape());
    Loss loss_short(&network_short, &dataset_short);
    loss_short.set_error(Loss::Error::MeanSquaredError);
    SGD sgd_short(&loss_short);
    sgd_short.set_initial_learning_rate(0.05f);
    sgd_short.set_maximum_epochs(2);
    sgd_short.set_display(false);
    const type error_short = sgd_short.train().get_training_error();

    set_seed(3);
    TabularDataset dataset_long(24, {1}, {1});
    dataset_long.set_data_random();
    dataset_long.configure_forecasting(3);
    dataset_long.set_sample_roles("Training");
    ForecastingNetwork network_long(dataset_long.get_input_shape(), {4}, dataset_long.get_target_shape());
    Loss loss_long(&network_long, &dataset_long);
    loss_long.set_error(Loss::Error::MeanSquaredError);
    SGD sgd_long(&loss_long);
    sgd_long.set_initial_learning_rate(0.05f);
    sgd_long.set_maximum_epochs(300);
    sgd_long.set_display(false);
    const type error_long = sgd_long.train().get_training_error();

    EXPECT_LT(error_long, error_short);
}

#ifdef OPENNN_HAS_CUDA
TEST_F(SGDTest, TrainForecastingGPU)
{
    Configuration::instance().set(Device::CUDA, Type::FP32);

    set_seed(3);
    TabularDataset dataset_short(24, {1}, {1});
    dataset_short.set_data_random();
    dataset_short.configure_forecasting(3);
    dataset_short.set_sample_roles("Training");
    ForecastingNetwork network_short(dataset_short.get_input_shape(), {4}, dataset_short.get_target_shape());
    Loss loss_short(&network_short, &dataset_short);
    loss_short.set_error(Loss::Error::MeanSquaredError);
    SGD sgd_short(&loss_short);
    sgd_short.set_initial_learning_rate(0.05f);
    sgd_short.set_maximum_epochs(2);
    sgd_short.set_display(false);
    const type error_short = sgd_short.train().get_training_error();

    set_seed(3);
    TabularDataset dataset_long(24, {1}, {1});
    dataset_long.set_data_random();
    dataset_long.configure_forecasting(3);
    dataset_long.set_sample_roles("Training");
    ForecastingNetwork network_long(dataset_long.get_input_shape(), {4}, dataset_long.get_target_shape());
    Loss loss_long(&network_long, &dataset_long);
    loss_long.set_error(Loss::Error::MeanSquaredError);
    SGD sgd_long(&loss_long);
    sgd_long.set_initial_learning_rate(0.05f);
    sgd_long.set_maximum_epochs(300);
    sgd_long.set_display(false);
    const type error_long = sgd_long.train().get_training_error();

    EXPECT_LT(error_long, error_short);
}
#endif

TEST_F(SGDTest, TrainImageClassificationCPU)
{
    const filesystem::path root = write_sgd_image_classification_dataset();

    set_seed(4);
    ImageDataset dataset_short(root);
    dataset_short.set_sample_roles("Training");
    ImageClassificationNetwork network_short(dataset_short.get_input_shape(), {4}, dataset_short.get_target_shape());
    Loss loss_short(&network_short, &dataset_short);
    loss_short.set_error(Loss::Error::CrossEntropy);
    SGD sgd_short(&loss_short);
    sgd_short.set_initial_learning_rate(0.05f);
    sgd_short.set_maximum_epochs(1);
    sgd_short.set_display(false);
    const type error_short = sgd_short.train().get_training_error();

    set_seed(4);
    ImageDataset dataset_long(root);
    dataset_long.set_sample_roles("Training");
    ImageClassificationNetwork network_long(dataset_long.get_input_shape(), {4}, dataset_long.get_target_shape());
    Loss loss_long(&network_long, &dataset_long);
    loss_long.set_error(Loss::Error::CrossEntropy);
    SGD sgd_long(&loss_long);
    sgd_long.set_initial_learning_rate(0.05f);
    sgd_long.set_maximum_epochs(80);
    sgd_long.set_display(false);
    const type error_long = sgd_long.train().get_training_error();

    remove_sgd_image_classification_dataset(root);

    EXPECT_LT(error_long, error_short);
}

#ifdef OPENNN_HAS_CUDA
TEST_F(SGDTest, TrainImageClassificationGPU)
{
    Configuration::instance().set(Device::CUDA, Type::FP32);

    const filesystem::path root = write_sgd_image_classification_dataset();

    set_seed(4);
    ImageDataset dataset_short(root);
    dataset_short.set_sample_roles("Training");
    ImageClassificationNetwork network_short(dataset_short.get_input_shape(), {4}, dataset_short.get_target_shape());
    Loss loss_short(&network_short, &dataset_short);
    loss_short.set_error(Loss::Error::CrossEntropy);
    SGD sgd_short(&loss_short);
    sgd_short.set_initial_learning_rate(0.05f);
    sgd_short.set_maximum_epochs(1);
    sgd_short.set_display(false);
    const type error_short = sgd_short.train().get_training_error();

    set_seed(4);
    ImageDataset dataset_long(root);
    dataset_long.set_sample_roles("Training");
    ImageClassificationNetwork network_long(dataset_long.get_input_shape(), {4}, dataset_long.get_target_shape());
    Loss loss_long(&network_long, &dataset_long);
    loss_long.set_error(Loss::Error::CrossEntropy);
    SGD sgd_long(&loss_long);
    sgd_long.set_initial_learning_rate(0.05f);
    sgd_long.set_maximum_epochs(80);
    sgd_long.set_display(false);
    const type error_long = sgd_long.train().get_training_error();

    remove_sgd_image_classification_dataset(root);

    EXPECT_LT(error_long, error_short);
}
#endif

TEST_F(SGDTest, TrainTextClassificationCPU)
{
    const string file_path = write_sgd_text_classification_file();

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
    SGD sgd_short(&loss_short);
    sgd_short.set_initial_learning_rate(0.05f);
    sgd_short.set_maximum_epochs(2);
    sgd_short.set_display(false);
    const type error_short = sgd_short.train().get_training_error();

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
    SGD sgd_long(&loss_long);
    sgd_long.set_initial_learning_rate(0.05f);
    sgd_long.set_maximum_epochs(200);
    sgd_long.set_display(false);
    const type error_long = sgd_long.train().get_training_error();

    remove_sgd_text_classification_file(file_path);

    EXPECT_LT(error_long, error_short);
}

#ifdef OPENNN_HAS_CUDA
TEST_F(SGDTest, TrainTextClassificationGPU)
{
    Configuration::instance().set(Device::CUDA, Type::FP32);

    const string file_path = write_sgd_text_classification_file();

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
    SGD sgd_short(&loss_short);
    sgd_short.set_initial_learning_rate(0.05f);
    sgd_short.set_maximum_epochs(2);
    sgd_short.set_display(false);
    const type error_short = sgd_short.train().get_training_error();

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
    SGD sgd_long(&loss_long);
    sgd_long.set_initial_learning_rate(0.05f);
    sgd_long.set_maximum_epochs(200);
    sgd_long.set_display(false);
    const type error_long = sgd_long.train().get_training_error();

    remove_sgd_text_classification_file(file_path);

    EXPECT_LT(error_long, error_short);
}
#endif

TEST_F(SGDTest, MomentumConverges)
{
    set_seed(6);
    TabularDataset dataset(16, {2}, {1});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");
    ApproximationNetwork network({2}, {6}, {1});
    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);
    SGD sgd(&loss);
    sgd.set_initial_learning_rate(0.05f);
    sgd.set_momentum(0.9f);
    sgd.set_display(false);

    sgd.set_maximum_epochs(2);
    const type error_short = sgd.train().get_training_error();
    sgd.set_maximum_epochs(300);
    const type error_long = sgd.train().get_training_error();

    EXPECT_LT(error_long, error_short);
}

TEST_F(SGDTest, NesterovConverges)
{
    set_seed(7);
    TabularDataset dataset(16, {2}, {1});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");
    ApproximationNetwork network({2}, {6}, {1});
    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);
    SGD sgd(&loss);
    sgd.set_initial_learning_rate(0.05f);
    sgd.set_momentum(0.9f);
    sgd.set_nesterov(true);
    sgd.set_display(false);

    sgd.set_maximum_epochs(2);
    const type error_short = sgd.train().get_training_error();
    sgd.set_maximum_epochs(300);
    const type error_long = sgd.train().get_training_error();

    EXPECT_LT(error_long, error_short);
}

TEST_F(SGDTest, InitialDecayConverges)
{
    set_seed(8);
    TabularDataset dataset(16, {2}, {1});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");
    ApproximationNetwork network({2}, {6}, {1});
    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);
    SGD sgd(&loss);
    sgd.set_initial_learning_rate(0.05f);
    sgd.set_initial_decay(0.01f);
    sgd.set_display(false);

    sgd.set_maximum_epochs(2);
    const type error_short = sgd.train().get_training_error();
    sgd.set_maximum_epochs(300);
    const type error_long = sgd.train().get_training_error();

    EXPECT_LT(error_long, error_short);
}

TEST_F(SGDTest, BatchSizeConverges)
{
    set_seed(9);
    TabularDataset dataset(16, {2}, {1});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");
    ApproximationNetwork network({2}, {6}, {1});
    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);
    SGD sgd(&loss);
    sgd.set_initial_learning_rate(0.05f);
    sgd.set_batch_size(4);
    sgd.set_display(false);

    sgd.set_maximum_epochs(2);
    const type error_short = sgd.train().get_training_error();
    sgd.set_maximum_epochs(300);
    const type error_long = sgd.train().get_training_error();

    EXPECT_LT(error_long, error_short);
}

TEST_F(SGDTest, StoppingMaximumEpochs)
{
    set_seed(10);
    TabularDataset dataset(16, {2}, {1});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");
    ApproximationNetwork network({2}, {6}, {1});
    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);
    SGD sgd(&loss);
    sgd.set_maximum_epochs(5);
    sgd.set_display(false);

    const TrainingResult training_results = sgd.train();

    EXPECT_EQ(training_results.get_epochs_number(), 5);
    EXPECT_EQ(training_results.get_epochs_number(), training_results.training_error_history.size());
}

TEST_F(SGDTest, StoppingLossGoal)
{
    set_seed(11);
    TabularDataset dataset(4, {1}, {1});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");
    ApproximationNetwork network({1}, {6}, {1});
    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);
    SGD sgd(&loss);

    const type training_loss_goal = type(0.1);
    sgd.set_loss_goal(training_loss_goal);
    sgd.set_initial_learning_rate(0.1f);
    sgd.set_maximum_epochs(10000);
    sgd.set_maximum_time(1000.0);
    sgd.set_display(false);

    const TrainingResult training_results = sgd.train();

    EXPECT_LE(training_results.get_training_error(), training_loss_goal);
}

TEST_F(SGDTest, StoppingMaximumTime)
{
    set_seed(12);
    TabularDataset dataset(16, {2}, {1});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");
    ApproximationNetwork network({2}, {6}, {1});
    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);
    SGD sgd(&loss);
    sgd.set_maximum_epochs(1000000);
    sgd.set_maximum_time(0.5);
    sgd.set_display(false);

    const time_t start = time(nullptr);
    const TrainingResult training_results = sgd.train();
    const double elapsed = difftime(time(nullptr), start);

    EXPECT_LT(training_results.get_epochs_number(), 1000000);
    EXPECT_LT(elapsed, 30.0);
}

TEST_F(SGDTest, Determinism)
{
    set_threads_number(1);

    set_seed(13);
    TabularDataset dataset_first(16, {2}, {1});
    dataset_first.set_data_random();
    dataset_first.set_sample_roles("Training");
    ApproximationNetwork network_first({2}, {6}, {1});
    Loss loss_first(&network_first, &dataset_first);
    loss_first.set_error(Loss::Error::MeanSquaredError);
    SGD sgd_first(&loss_first);
    sgd_first.set_initial_learning_rate(0.05f);
    sgd_first.set_batch_size(16);
    sgd_first.set_maximum_epochs(50);
    sgd_first.set_display(false);
    const type error_first = sgd_first.train().get_training_error();

    set_seed(13);
    TabularDataset dataset_second(16, {2}, {1});
    dataset_second.set_data_random();
    dataset_second.set_sample_roles("Training");
    ApproximationNetwork network_second({2}, {6}, {1});
    Loss loss_second(&network_second, &dataset_second);
    loss_second.set_error(Loss::Error::MeanSquaredError);
    SGD sgd_second(&loss_second);
    sgd_second.set_initial_learning_rate(0.05f);
    sgd_second.set_batch_size(16);
    sgd_second.set_maximum_epochs(50);
    sgd_second.set_display(false);
    const type error_second = sgd_second.train().get_training_error();

    EXPECT_FLOAT_EQ(error_first, error_second);
}

TEST_F(SGDTest, RepeatedTrainingResetsState)
{
    set_threads_number(1);
    set_seed(23);

    TabularDataset dataset(16, {2}, {1});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    ApproximationNetwork network({2}, {6}, {1});
    const VectorR initial_parameters = network.get_parameters_map();

    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);

    SGD sgd(&loss);
    sgd.set_initial_learning_rate(0.05f);
    sgd.set_initial_decay(0.01f);
    sgd.set_momentum(0.9f);
    sgd.set_batch_size(16);
    sgd.set_maximum_epochs(20);
    sgd.set_display(false);

    set_seed(29);
    const float first_error = sgd.train().get_training_error();

    network.set_parameters(initial_parameters);
    set_seed(29);
    const float second_error = sgd.train().get_training_error();

    EXPECT_FLOAT_EQ(first_error, second_error);
}


// initial_learning_rate and initial_decay used to be declared without an
// initialiser and filled in by set_default(). They now carry their values in
// the header, so this pins them: a default-constructed SGD must still report
// what set_default() used to assign.
TEST_F(SGDTest, HeaderDefaultsMatchWhatSetDefaultUsedToAssign)
{
    const SGD sgd;

    EXPECT_FLOAT_EQ(sgd.get_initial_learning_rate(), 0.001f);
    EXPECT_EQ(sgd.get_batch_size(), 0);
    EXPECT_EQ(sgd.get_maximum_epochs(), 1000);
}

// Optimizer::set_validation_period had no caller anywhere in opennn, its tests,
// its examples or Neural Designer, so the branch it controls -- epoch %
// validation_period == 0 -- had only ever run with the default period of 1,
// where it is always true. validation_error_history starts as NaN and is
// written only on an epoch that validates, which is what makes the period
// observable.
TEST(OptimizerKnobsTest, ValidationPeriodSkipsTheEpochsInBetween)
{
    Configuration::instance().set(Device::CPU, Type::FP32);

    const auto train_with_period = [](const Index period)
    {
        set_seed(1);
        TabularDataset dataset(32, {2}, {1});
        dataset.set_data_random();
        dataset.split_samples_sequential(0.75f, 0.25f, 0.0f);

        ApproximationNetwork network({2}, {4}, {1});
        Loss loss(&network, &dataset);
        loss.set_error(Loss::Error::MeanSquaredError);

        SGD optimizer(&loss);
        optimizer.set_initial_learning_rate(0.01f);
        optimizer.set_maximum_epochs(6);
        optimizer.set_validation_period(period);
        optimizer.set_display(false);

        return optimizer.train();
    };

    const TrainingResult every_epoch = train_with_period(1);
    const TrainingResult every_other = train_with_period(2);

    const auto skipped = [](const TrainingResult& result)
    {
        Index count = 0;
        for (Index i = 0; i < result.validation_error_history.size(); ++i)
            if (std::isnan(result.validation_error_history(i))) ++count;
        return count;
    };

    ASSERT_GT(every_epoch.validation_error_history.size(), 2);
    EXPECT_EQ(skipped(every_epoch), 0)
        << "a period of one should validate on every epoch";
    EXPECT_GT(skipped(every_other), 0)
        << "a period of two should leave the epochs in between unvalidated";
}

namespace
{
void expect_sample_weighted_epoch_metrics(Device device, Type dtype,
                                         bool graph, bool resident, bool callbacks)
{
    SCOPED_TRACE(testing::Message() << "dtype=" << int(dtype) << " graph=" << graph
                                   << " resident=" << resident << " callbacks=" << callbacks);
    Configuration::instance().set(device, dtype);

    // Batches above 64 samples train two per graph launch, so five complete
    // batches exercise both graph pipelines and a single remaining slot.
    // Distinct tail targets expose omitted or misweighted tails.
    constexpr Index batch_size = 65;
    constexpr Index training_samples = 5 * batch_size + 1;
    constexpr Index validation_samples = batch_size + 1;
    constexpr Index samples = training_samples + validation_samples;
    TabularDataset dataset(samples, {1}, {1});
    MatrixR data = MatrixR::Zero(samples, 2);
    for (Index i = 0; i < samples; ++i) data(i, 1) = float(1 + i % 5);
    data(training_samples - 1, 1) = 9.0f;
    data(samples - 1, 1) = 11.0f;
    dataset.set_data(data);
    dataset.set_variable_scalers("None");
    dataset.set_sample_roles(SampleRole::Training);
    for (Index i = training_samples; i < samples; ++i) dataset.set_sample_role(i, SampleRole::Validation);
    if (resident) dataset.set_storage_mode(Dataset::StorageMode::GPUPersistantData);

    ApproximationNetwork network({1}, {}, {1});
    network.set_parameters(VectorR::Zero(network.get_parameters_buffer_size()));
    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);
    SGD optimizer(&loss);
    optimizer.set_initial_learning_rate(0.0f);
    optimizer.set_batch_size(batch_size);
    optimizer.set_maximum_epochs(2);
    optimizer.set_display(false);
    optimizer.set_shuffle(false);
    optimizer.set_restore_best(false);
    optimizer.set_cuda_graph(graph);
    optimizer.set_joint_gradient_arena(true);
    Index batch_callbacks = 0;
    if (callbacks) optimizer.post_batch_callback = [&](Network*) { ++batch_callbacks; };

    const TrainingResult result = optimizer.train();
    ASSERT_EQ(result.get_epochs_number(), 2);
    const float expected_training =
        0.5f * data.col(1).head(training_samples).squaredNorm() / float(training_samples);
    const float expected_validation =
        0.5f * data.col(1).tail(validation_samples).squaredNorm() / float(validation_samples);
    for (Index epoch = 0; epoch < result.get_epochs_number(); ++epoch)
    {
        EXPECT_NEAR(result.training_error_history(epoch), expected_training, 2.0e-3f);
        EXPECT_NEAR(result.validation_error_history(epoch), expected_validation, 2.0e-3f);
    }
    EXPECT_EQ(batch_callbacks, callbacks ? 2 * (5 + 1) : 0);
    EXPECT_FALSE(optimizer.get_cuda_graph_capture_failed());
    EXPECT_TRUE(dataset.get_data().isApprox(data, 0.0f));
    EXPECT_FALSE(dataset.is_device_resident());

    if (callbacks) return;

    // Reuse the optimizer with all 392 rows in training. The new run has
    // three complete batches and a tail of eight, and no validation pass.
    dataset.set_sample_roles(SampleRole::Training);
    optimizer.set_cuda_graph(false);
    optimizer.set_batch_size(128);
    optimizer.set_maximum_epochs(1);
    optimizer.post_batch_callback = [&](Network*) { ++batch_callbacks; };
    const TrainingResult restarted = optimizer.train();
    ASSERT_EQ(restarted.get_epochs_number(), 1);
    EXPECT_EQ(batch_callbacks, 4);
    EXPECT_EQ(restarted.validation_error_history.size(), 0);
    EXPECT_NEAR(restarted.get_training_error(), 0.5f * data.col(1).squaredNorm() / float(samples), 2.0e-3f);
    EXPECT_FALSE(dataset.is_device_resident());
}
}

TEST_F(SGDTest, RemainderMetricsAndCallbacksMatchAllSamplesCPU)
{
    for (bool callbacks : {false, true})
        expect_sample_weighted_epoch_metrics(Device::CPU, Type::FP32, false, false, callbacks);
}

TEST_F(SGDTest, NaNTailNotifiesWithoutUpdatingParametersOrMetricsCPU)
{
    TabularDataset dataset(5, {1}, {1});
    MatrixR data(5, 2);
    data << 0, 1, 0, 1, 0, 1, 0, 1, 0, QUIET_NAN;
    dataset.set_data(data);
    dataset.set_sample_roles(SampleRole::Training);

    Network network;
    auto dense = make_unique<opennn::Dense>(Shape{1}, Shape{1}, "Identity");
    const auto& projection = dense->get_projection();
    network.add_layer(std::move(dense));
    network.compile(Device::CPU);
    network.get_parameters_map().setZero();

    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);
    SGD optimizer(&loss);
    optimizer.set_initial_learning_rate(0.5f);
    optimizer.set_batch_size(2);
    optimizer.set_maximum_epochs(1);
    optimizer.set_shuffle(false);
    optimizer.set_display(false);
    vector<float> biases;
    optimizer.post_batch_callback = [&](Network*) { biases.push_back(projection.bias.as_vector()(0)); };

    const TrainingResult result = optimizer.train();
    EXPECT_EQ(biases, (vector<float>{0.5f, 0.75f, 0.75f}));
    EXPECT_FLOAT_EQ(projection.weights.as_vector()(0), 0.0f);
    // The two complete batches have errors 0.5 and 0.125.
    EXPECT_FLOAT_EQ(result.get_training_error(), 0.3125f);
    EXPECT_FLOAT_EQ(result.loss, 0.3125f);

    // Skip the first full batch. The remaining two rows and the tail have errors 0.5 and 1.125.
    data.col(1) << QUIET_NAN, 1, 1, 1, 2;
    dataset.set_data(data);
    network.get_parameters_map().setZero();
    biases.clear();
    const TrainingResult skipped = optimizer.train();
    EXPECT_EQ(biases, (vector<float>{0.0f, 0.5f, 1.25f}));
    EXPECT_FLOAT_EQ(projection.weights.as_vector()(0), 0.0f);
    EXPECT_FLOAT_EQ(skipped.get_training_error(), 17.0f / 24.0f);
    EXPECT_FLOAT_EQ(skipped.loss, 17.0f / 24.0f);
}

// The host path skips a batch whose error is NaN. An epoch where every batch,
// the tail included, is NaN reports NaN rather than 0, so it cannot stop with
// LossGoal.
TEST_F(SGDTest, DivergedEpochReportsNaNAndNoLossGoalCPU)
{
    TabularDataset dataset(9, {2}, {1});
    dataset.set_data_random();
    dataset.set_sample_roles(SampleRole::Training);

    ApproximationNetwork network({2}, {3}, {1});
    network.set_parameters(VectorR::Constant(network.get_parameters_buffer_size(), QUIET_NAN));

    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);

    SGD optimizer(&loss);
    optimizer.set_batch_size(4);
    optimizer.set_maximum_epochs(2);
    optimizer.set_loss_goal(1.0e-3f);
    optimizer.set_display(false);

    const TrainingResult result = optimizer.train();

    ASSERT_TRUE(result.stopping_condition.has_value());
    EXPECT_EQ(*result.stopping_condition, StoppingCondition::MaximumEpochsNumber);
    ASSERT_EQ(result.get_epochs_number(), 2);
    for (Index epoch = 0; epoch < result.get_epochs_number(); ++epoch)
        EXPECT_TRUE(isnan(result.training_error_history(epoch))) << "epoch " << epoch;
}

TEST_F(SGDTest, RemainderMetricsAndCallbacksMatchAllSamplesCUDA)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    for (Type dtype : {Type::FP32, Type::BF16})
    {
        if (dtype == Type::BF16 && device::cuda_compute_capability() < 80) continue;
        for (bool resident : {false, true})
        {
            expect_sample_weighted_epoch_metrics(Device::CUDA, dtype, false, resident, false);
            expect_sample_weighted_epoch_metrics(Device::CUDA, dtype, true, resident, false);
            expect_sample_weighted_epoch_metrics(Device::CUDA, dtype, true, resident, true);
        }
    }
}

TEST_F(SGDTest, CudaGraphReplayKeepsTrainingAndValidationTailsSeparate)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    Configuration::instance().set(Device::CUDA, Type::FP32);

    // Two full training batches and two more samples. Validation has four
    // targets of one and a final batch of three targets of zero.
    TabularDataset dataset(17, {1}, {1});
    MatrixR data = MatrixR::Zero(17, 2);
    data.col(1).head(14).setOnes();
    dataset.set_data(data);
    dataset.set_variable_scalers("None");
    dataset.set_sample_roles(SampleRole::Training);
    for (Index i = 10; i < 17; ++i) dataset.set_sample_role(i, SampleRole::Validation);
    dataset.set_storage_mode(Dataset::StorageMode::GPUPersistantData);

    Network network;
    network.add_layer(make_unique<opennn::Dense>(Shape{1}, Shape{1}, "Identity"));
    network.compile();
    network.set_parameters(VectorR::Zero(network.get_parameters_buffer_size()));
    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);
    SGD optimizer(&loss);
    optimizer.set_initial_learning_rate(0.5f);
    optimizer.set_initial_decay(0.0f);
    optimizer.set_batch_size(4);
    optimizer.set_maximum_epochs(2);
    optimizer.set_shuffle(false);
    optimizer.set_display(false);
    optimizer.set_cuda_graph(true);

    const TrainingResult result = optimizer.train();
    ASSERT_EQ(result.get_epochs_number(), 2);
    ASSERT_EQ(result.validation_error_history.size(), 2);
    EXPECT_FALSE(optimizer.get_cuda_graph_capture_failed());

    // Only the bias changes. Each SGD update halves the residual to one.
    float residual = 1.0f;
    for (Index epoch = 0; epoch < 2; ++epoch)
    {
        float squared_error = 0.0f;
        for (int rows : {4, 4, 2})
        {
            squared_error += float(rows) * residual * residual;
            residual *= 0.5f;
        }
        const float bias = 1.0f - residual;
        const float validation_error = 0.5f * (4 * residual * residual + 3 * bias * bias) / 7;
        EXPECT_NEAR(result.training_error_history(epoch), 0.5f * squared_error / 10, 1.0e-6f);
        EXPECT_NEAR(result.validation_error_history(epoch), validation_error, 1.0e-6f);
    }
}
