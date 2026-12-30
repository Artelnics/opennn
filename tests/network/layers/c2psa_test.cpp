// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"
#include "tests/common/numerical_derivatives.h"

#include "opennn/network/layers/c2psa_layer.h"
#include "opennn/network/layers/flatten_layer.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/network/network.h"
#include "opennn/dataset/tabular_dataset.h"
#include "opennn/training/loss.h"
#include "opennn/core/configuration.h"
#include "opennn/core/device_backend.h"

using namespace opennn;

static constexpr Index H_GRID  = 2;
static constexpr Index W_GRID  = 2;
static constexpr Index CHAN    = 8;
static constexpr Index TARGETS = 1;
static constexpr Index SAMPLES = 3;

static constexpr Index HALF_CHAN = CHAN / 2;

TEST(C2PSA, QueryKeyValueAreHalfWidthAndTheOutputIsFull)
{
    C2PSA layer({H_GRID, W_GRID, CHAN});
    const auto specs = layer.get_parameter_specs();

    ASSERT_EQ(specs.size(), 4u);
    for (size_t i = 0; i < 3; ++i)
        EXPECT_EQ(specs[i].shape, (Shape{HALF_CHAN, HALF_CHAN}));
    EXPECT_EQ(specs[3].shape, (Shape{CHAN, CHAN}));
}

TEST(C2PSA, NoChannelsMeansNoParameters)
{
    C2PSA layer({H_GRID, W_GRID, 0});
    EXPECT_TRUE(layer.get_parameter_specs().empty());

    layer.set_input_shape({H_GRID, W_GRID, CHAN});
    EXPECT_EQ(layer.get_parameter_specs().size(), 4u);
    layer.set_input_shape({});
    EXPECT_TRUE(layer.get_parameter_specs().empty());
}

// Attention reads the first half of the channels and the rest passes through,
// so an odd count would leave one channel to neither.
TEST(C2PSA, OddChannelCountsAreRejected)
{
    const Shape odd{H_GRID, W_GRID, CHAN - 1};
    EXPECT_ANY_THROW(C2PSA{odd});

    C2PSA layer({H_GRID, W_GRID, CHAN});
    EXPECT_ANY_THROW(layer.set_input_shape({H_GRID, W_GRID, 1}));
}

TEST(C2PSA, LinkParametersBindsQkvThenOutput)
{
    C2PSA layer({H_GRID, W_GRID, CHAN});
    MatrixR weights[4];
    vector<TensorView> views;
    for (size_t i = 0; i < 4; ++i)
    {
        const Index width = i < 3 ? HALF_CHAN : CHAN;
        weights[i].resize(width, width);
        views.emplace_back(weights[i].data(), Shape{width, width});
    }
    layer.link_parameters(views);

    const auto slots = layer.parameter_slots();
    ASSERT_EQ(slots.size(), views.size());
    for (size_t i = 0; i < slots.size(); ++i)
    {
        ASSERT_NE(slots[i].parameter, nullptr);
        EXPECT_EQ(slots[i].parameter->get_data(), weights[i].data());
    }
}

TEST(C2PSA, GlorotUsesTheHalfLimitForQkvAndTheFullOneForOutput)
{
    Network network;
    network.add_layer(make_unique<C2PSA>(Shape{H_GRID, W_GRID, CHAN}));
    network.compile();
    network.set_parameters_glorot();

    const auto& weights = network.get_layer(0)->get_parameter_views();
    ASSERT_EQ(weights.size(), 4u);
    for (size_t i = 0; i < weights.size(); ++i)
    {
        const Index width = i < 3 ? HALF_CHAN : CHAN;
        const float limit = sqrt(6.0f / float(width + width));
        const float maximum = weights[i].as_vector().cwiseAbs().maxCoeff();
        EXPECT_GT(maximum, 0.0f);
        EXPECT_LE(maximum, limit + 1.0e-5f);
    }
}

struct C2PSANet
{
    TabularDataset dataset{SAMPLES, Shape{H_GRID, W_GRID, CHAN}, Shape{TARGETS}};
    Network  network;

    C2PSANet()
    {
        dataset.set_data_random();
        dataset.set_sample_roles("Training");

        network.add_layer(make_unique<C2PSA>(Shape{H_GRID, W_GRID, CHAN}, "c2psa"));

        const Shape c2psa_out = network.get_layer(0)->get_output_shape();
        network.add_layer(make_unique<Flatten>(c2psa_out));

        const Shape flat_out = network.get_layer(1)->get_output_shape();
        network.add_layer(make_unique<opennn::Dense>(flat_out, Shape{TARGETS}));

        network.compile();

        // Without this every parameter is zero, and a C2PSA with zero weights
        // emits zeros: Q, K and V are zero, so the attention gradient is zero
        // too and every check below compares zero against zero.
        network.set_parameters_random();
    }

    unique_ptr<Loss> make_loss()
    {
        auto l = make_unique<Loss>(&network, &dataset);
        l->set_error(Loss::Error::MeanSquaredError);
        return l;
    }
};

TEST(C2PSA, CpuGradientMatchesNumerical)
{
    Configuration::instance().set(Device::CPU, Type::FP32);

    C2PSANet net;
    auto loss = net.make_loss();

    const VectorR analytical = calculate_gradient(*loss);
    const VectorR numerical  = calculate_numerical_gradient(*loss);

    ASSERT_EQ(analytical.size(), numerical.size());
    const float max_diff = (analytical - numerical).array().abs().maxCoeff();
    EXPECT_LT(max_diff, 1e-3f)
        << "Max element-wise diff (CPU): " << max_diff;
}

// The gradient is written once at setup and every backward pass overwrites
// it, so a second pass over the same batch must leave what the first left.
static void expect_repeated_backward_matches(Device device)
{
    Configuration::instance().set(device, Type::FP32);

    C2PSANet net;
    auto loss = net.make_loss();
    Dataset& dataset = net.dataset;

    Batch batch(SAMPLES, &net.dataset, net.network.get_config());
    batch.fill(dataset.get_sample_indices("Training"), dataset.get_feature_selection());
#ifdef OPENNN_HAS_CUDA
    if (net.network.is_gpu())
    {
        batch.upload_to_device_batch_async(batch, device::get_transfer_stream());
        batch.wait_h2d_complete();
    }
#endif

    ForwardPropagation forward(SAMPLES, &net.network);
    BackPropagation backward(SAMPLES, *loss);

    const auto gradient = [&]
    {
        net.network.forward_propagate(batch.get_inputs(), forward, ForwardPropagationMode::Training);
        loss->back_propagate(batch, forward, backward);

        VectorR host(backward.gradient.byte_size() / Index(sizeof(float)));
        device::copy_async(host.data(), backward.gradient.data(), backward.gradient.byte_size(),
                           device::copy_kind(backward.gradient.get_device(), Device::CPU));
        device::synchronize();
        return host;
    };

    const VectorR first = gradient();
    const VectorR second = gradient();

    Configuration::instance().set(Device::CPU, Type::FP32);

    const float largest = first.cwiseAbs().maxCoeff();
    ASSERT_GT(largest, 0.0f);
    EXPECT_LT((second - first).cwiseAbs().maxCoeff(), 1e-4f * largest);
}

TEST(C2PSA, CpuRepeatedBackwardLeavesTheSameGradient)
{
    expect_repeated_backward_matches(Device::CPU);
}

TEST(C2PSA, GpuRepeatedBackwardLeavesTheSameGradient)
{
    if (!opennn::device::has_cuda_device())
        GTEST_SKIP() << "No CUDA device.";

    expect_repeated_backward_matches(Device::CUDA);
}

TEST(C2PSA, GpuGradientMatchesNumerical)
{
    if (!opennn::device::has_cuda_device())
        GTEST_SKIP() << "No CUDA device.";

    Configuration::instance().set(Device::CUDA, Type::FP32);

    C2PSANet net;
    auto loss = net.make_loss();

    const VectorR analytical = calculate_gradient(*loss);
    const VectorR numerical  = calculate_numerical_gradient(*loss);

    ASSERT_EQ(analytical.size(), numerical.size());
    Index worst = 0;
    const float max_diff = (analytical - numerical).array().abs().maxCoeff(&worst);
    EXPECT_LT(max_diff, 1e-3f)
        << "Max element-wise diff (CUDA): " << max_diff
        << " parameter " << worst << " analytical " << analytical(worst)
        << " numerical " << numerical(worst);
}

TEST(C2PSA, CpuAndGpuForwardOutputsMatch)
{
    if (!opennn::device::has_cuda_device())
        GTEST_SKIP() << "No CUDA device.";

    const Index batch_size = SAMPLES;

    Configuration::instance().set(Device::CPU, Type::FP32);

    C2PSANet cpu_net;
    const VectorR parameters = cpu_net.network.get_parameters_map();
    const vector<Index> training_idx = cpu_net.dataset.get_sample_indices("Training");
    const vector<Index> input_idx    = cpu_net.dataset.get_feature_indices("Input");

    Batch batch(batch_size, &cpu_net.dataset, cpu_net.network.get_config());
    batch.fill(training_idx, FeatureSelection{input_idx, {}, {}});
    ForwardPropagation fp(batch_size, &cpu_net.network);
    cpu_net.network.forward_propagate(batch.get_inputs(), fp, ForwardPropagationMode::Inference);

    const TensorView out = fp.get_outputs();
    const Index n = out.size();
    vector<float> cpu_out(n);
    copy_n(out.as<float>(), n, cpu_out.data());

    Configuration::instance().set(Device::CUDA, Type::FP32);

    C2PSANet gpu_net;
    gpu_net.network.set_parameters(parameters);

    Batch batch_gpu(batch_size, &cpu_net.dataset, gpu_net.network.get_config());
    batch_gpu.fill(training_idx, FeatureSelection{input_idx, {}, {}});
    ForwardPropagation fp_gpu(batch_size, &gpu_net.network);
    gpu_net.network.forward_propagate(batch_gpu.get_inputs(), fp_gpu, ForwardPropagationMode::Inference);
    const TensorView out_gpu = fp_gpu.get_outputs();

    vector<float> gpu_out(n);
#ifdef OPENNN_HAS_CUDA
    device::copy_async(gpu_out.data(), out_gpu.as<float>(), n * Index(sizeof(float)),
                       device::CopyKind::DeviceToHost);
#endif
    Configuration::instance().set(Device::CPU, Type::FP32);

    float max_diff = 0.0f;
    for (Index i = 0; i < n; ++i)
        max_diff = max(max_diff, abs(cpu_out[i] - gpu_out[i]));

    EXPECT_LT(max_diff, 1e-4f)
        << "Max CPU vs GPU forward output diff: " << max_diff;
}

TEST(C2PSA, GpuScratchIsPropagationOwned)
{
    if (!opennn::device::has_cuda_device())
        GTEST_SKIP() << "No CUDA device.";

    Configuration::instance().set(Device::CUDA, Type::FP32);

    C2PSANet net;
    auto loss = net.make_loss();

    ForwardPropagation first_forward(SAMPLES, &net.network);
    ForwardPropagation second_forward(SAMPLES, &net.network);
    BackPropagation first_backward(SAMPLES, *loss);
    BackPropagation second_backward(SAMPLES, *loss);

    const TensorView& first_forward_scratch =
        first_forward.slots[0][first_forward.slots[0].size() - 2];
    const TensorView& second_forward_scratch =
        second_forward.slots[0][second_forward.slots[0].size() - 2];
    const TensorView& first_backward_scratch = first_backward.slots[0].back();
    const TensorView& second_backward_scratch = second_backward.slots[0].back();

    ASSERT_FALSE(first_forward_scratch.empty());
    ASSERT_FALSE(first_backward_scratch.empty());
    EXPECT_NE(first_forward_scratch.get_data(), second_forward_scratch.get_data());
    EXPECT_NE(first_backward_scratch.get_data(), second_backward_scratch.get_data());
}

// The numerical checks above compare against an absolute 1e-3, and this network
// is small enough that its gradient sits near that -- loose enough to let a
// wrong constant factor on the attention gradient pass. The CPU backward is the
// reference for the GPU one here: same data, same weights, compared component
// by component relative to the size of the component, so an error in one block
// of the gradient cannot hide behind a larger block somewhere else.
TEST(C2PSA, CpuAndGpuGradientsMatch)
{
    if (!opennn::device::has_cuda_device())
        GTEST_SKIP() << "No CUDA device.";

    // The comparison is CPU fp32 against GPU fp32 at a tolerance TF32's 10-bit
    // mantissa cannot meet, so the GPU runs IEEE fp32 for this test.
    struct Fp32Guard
    {
        Fp32Guard()  { opennn::device::set_allow_tf32(false); }
        ~Fp32Guard() { opennn::device::set_allow_tf32(true); }
    } fp32_guard;

    Configuration::instance().set(Device::CPU, Type::FP32);

    C2PSANet cpu_net;
    const VectorR parameters = cpu_net.network.get_parameters_map();
    auto cpu_loss = cpu_net.make_loss();
    const VectorR cpu_gradient = calculate_gradient(*cpu_loss);

    Configuration::instance().set(Device::CUDA, Type::FP32);

    C2PSANet gpu_net;
    gpu_net.network.set_parameters(parameters);

    Loss gpu_loss(&gpu_net.network, &cpu_net.dataset);
    gpu_loss.set_error(Loss::Error::MeanSquaredError);
    const VectorR gpu_gradient = calculate_gradient(gpu_loss);

    Configuration::instance().set(Device::CPU, Type::FP32);

    ASSERT_EQ(cpu_gradient.size(), gpu_gradient.size());
    ASSERT_GT(cpu_gradient.size(), 0);

    // Components far below the largest one carry no signal worth holding the
    // two backends to; everything above that is compared on its own scale.
    const float largest = cpu_gradient.array().abs().maxCoeff();
    ASSERT_GT(largest, 0.0f);
    const float floor_value = 1e-3f * largest;

    float worst = 0.0f;
    Index worst_index = 0;

    for (Index i = 0; i < cpu_gradient.size(); ++i)
    {
        const float relative = abs(cpu_gradient(i) - gpu_gradient(i))
                             / max(floor_value, abs(cpu_gradient(i)));

        if (relative > worst) { worst = relative; worst_index = i; }
    }

    EXPECT_LT(worst, 5e-3f)
        << "Worst relative CPU vs GPU gradient difference " << worst
        << " at parameter " << worst_index
        << " (cpu " << cpu_gradient(worst_index)
        << ", gpu " << gpu_gradient(worst_index) << ")";
}
