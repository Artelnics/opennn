// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"
#include "tests/common/numerical_derivatives.h"
#include "tests/common/device_test_helpers.h"
#include "tests/common/test_helpers.h"

#ifdef OPENNN_HAS_CUDA

#include <cstdlib>

#include "opennn/core/configuration.h"
#include "opennn/core/device_backend.h"
#include "opennn/core/log.h"
#include "opennn/core/tensor_types.h"
#include "opennn/dataset/tabular_dataset.h"
#include "opennn/network/forward_propagation.h"
#include "opennn/network/layers/convolution_kernel.h"
#include "opennn/network/layers/convolutional_layer.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/network/layers/flatten_layer.h"
#include "opennn/network/network.h"
#include "opennn/training/loss.h"

using namespace opennn;
using opennn_test::DeviceBlock;

// The convolution and batch normalization layers keep the cuDNN graphs they
// build and reuse them at the same batch size. The first test checks that a
// replayed backward writes the bias gradient, which no graph computes. Each
// test after it changes
// something else a graph is built from, keeps the batch, and checks the layer
// against a CPU network built for the new configuration.

namespace
{

// The CPU references are IEEE fp32, closer than TF32's 10-bit mantissa comes.
struct Tf32Off
{
    bool original = device::allow_tf32();

    Tf32Off() { device::set_allow_tf32(false); }
    ~Tf32Off() { device::set_allow_tf32(original); }
};

struct ForwardRungRestore
{
    ~ForwardRungRestore() { device::set_rung(device::BatchNormForwardRung::Auto); }
};

}

// The largest difference as a fraction of the reference's largest magnitude.
template<typename Values>
static float relative_difference(const Values& reference, const Values& other)
{
    return (reference - other).array().abs().maxCoeff() / reference.array().abs().maxCoeff();
}

TEST(ConvBnGraphCacheTest, BiasGradientOverwritesEveryChannelOnReplay)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    const Tf32Off tf32_off;
    constexpr Index batch = 8, side = 6, channels = 8;
    const Shape shape{batch, side, side, channels};
    const Shape kernel{channels, 1, 1, channels};
    // Eighths that vary with the pixel and the channel: every sum is exact in
    // any order, and one over the wrong pixels comes out another value.
    vector<float> delta(size_t(shape.size()));
    for (size_t i = 0; i < delta.size(); ++i)
        delta[i] = float((i / channels) % 7 + 1) * float(i % channels + 1) / 8.0f;
    double pixel_weights = 0.0;
    for (Index pixel = 0; pixel < batch * side * side; ++pixel) pixel_weights += double(pixel % 7 + 1);

    for (Type type : {Type::FP32, Type::BF16})
    {
        if (type == Type::BF16 && device::cuda_compute_capability() < 80) continue;
        const DeviceBlock input(shape.size(), type, 0.125f), dy(delta, type);
        const DeviceBlock weights(kernel.size(), type, 0.25f), dw(kernel.size(), Type::FP32, 0.0f);
        const DeviceBlock db(channels, Type::FP32, -42.0f);
        ConvolutionKernel op;
        op.input_height = op.input_width = side;
        op.kernel_channels = op.kernels_number = channels;
        op.kernel_height = op.kernel_width = 1;
        op.compute_dtype = op.weights_dtype = type;
        op.weights = weights.view(kernel);
        op.weight_gradient = dw.view(kernel);
        op.bias_gradient = db.view({channels});
        TensorView dx;
        const auto backward = [&] { op.backward(input.view(shape), dy.view(shape), dx, {}); };
        backward();
        device::synchronize();

        const auto stream = device::get_compute_stream();
        device::GraphExecHandle graph;
        device::capture_graph(graph, stream, backward);
        for (int replay = 0; replay < 2; ++replay)
        {
            device::launch_graph(graph, stream);
            const auto observed = db.download();
            for (Index c = 0; c < channels; ++c)
                EXPECT_FLOAT_EQ(observed[size_t(c)], float(pixel_weights * double(c + 1) / 8.0));
        }
    }
}

TEST(ConvBnGraphCacheTest, ConvolutionFollowsTheComputeTypeAtOneBatch)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";

    const Index batch = 32;
    Tensor4 inputs(batch, 8, 8, 8);
    inputs.setRandom();

    const auto build_network = [](Network& network)
    {
        network.add_layer(make_unique<Convolutional>(Shape{8, 8, 8}, Shape{3, 3, 8, 16}, "ReLU",
                                                     Shape{1, 1}, "Same", BatchNormalization::No),
                          {-1});
        network.add_layer(make_unique<Flatten>(Shape{8, 8, 16}), {0});
        network.compile();
    };

    Configuration::instance().set(Device::CPU, Type::FP32);
    Network cpu_network;
    build_network(cpu_network);
    cpu_network.set_parameters_random();
    const VectorR parameters = cpu_network.get_parameters_map();
    const MatrixR expected = cpu_network.calculate_outputs(inputs);

    Configuration::instance().set(Device::CUDA, Type::FP32);
    Network gpu_network;
    build_network(gpu_network);

    // fp32, bf16 where the card has bf16 convolutions, and fp32 again.
    vector<Type> dtypes{Type::FP32};
    if (device::cuda_compute_capability() >= 80) dtypes.push_back(Type::BF16);
    dtypes.push_back(Type::FP32);

    for (const Type dtype : dtypes)
    {
        SCOPED_TRACE(dtype == Type::BF16 ? "bf16" : "fp32");
        Configuration::instance().set(Device::CUDA, dtype);
        gpu_network.compile();
        gpu_network.set_parameters(parameters);

        const float tolerance = dtype == Type::BF16 ? 3.0e-2f : 1.0e-2f;
        EXPECT_LT(relative_difference(expected, gpu_network.calculate_outputs(inputs)), tolerance);
    }
}

TEST(ConvBnGraphCacheTest, ConvolutionFollowsTheInputShapeAtOneBatch)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";

    const Index batch = 16;

    const auto build_network = [](Network& network, Index side)
    {
        network.add_layer(make_unique<Convolutional>(Shape{side, side, 4}, Shape{3, 3, 4, 8}, "ReLU",
                                                     Shape{1, 1}, "Same", BatchNormalization::No),
                          {-1});
        network.add_layer(make_unique<Flatten>(Shape{side, side, 8}), {0});
        network.compile();
    };

    Configuration::instance().set(Device::CPU, Type::FP32);
    Network parameters_network;
    build_network(parameters_network, 10);
    parameters_network.set_parameters_random();
    const VectorR parameters = parameters_network.get_parameters_map();

    Configuration::instance().set(Device::CUDA, Type::FP32);
    Network gpu_network;
    build_network(gpu_network, 10);

    // The same extent, a smaller one and a larger one.
    for (const Index side : {Index(10), Index(6), Index(14)})
    {
        SCOPED_TRACE(side);

        Tensor4 inputs(batch, side, side, 4);
        inputs.setRandom();

        Configuration::instance().set(Device::CPU, Type::FP32);
        Network cpu_network;
        build_network(cpu_network, side);
        cpu_network.set_parameters(parameters);
        const MatrixR expected = cpu_network.calculate_outputs(inputs);

        Configuration::instance().set(Device::CUDA, Type::FP32);
        gpu_network.get_layer(0)->set_input_shape({side, side, 4});
        gpu_network.get_layer(1)->set_input_shape({side, side, 8});
        gpu_network.compile();
        gpu_network.set_parameters(parameters);

        EXPECT_LT(relative_difference(expected, gpu_network.calculate_outputs(inputs)), 1.0e-2f);
    }
}

// Both passes run inference, but only the inference arena has a widened input.
// Refreshing the fold in the other arena must leave the widened weights stale.
TEST(ConvBnGraphCacheTest, WidenedWeightsFollowAnUpdateBetweenInferenceArenas)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";

    Configuration::instance().set(Device::CUDA, Type::FP32);
    Network network;
    network.add_layer(make_unique<Convolutional>(Shape{4, 4, 3}, Shape{1, 1, 3, 8}, "Identity",
                                                 Shape{1, 1}, "Same", BatchNormalization::Yes));
    network.compile();

    const Shape shape{2, 4, 4, 3};
    const DeviceBlock input(shape.size(), Type::FP32, 1.0f);
    const vector<TensorView> inputs{input.view(shape)};
    ForwardPropagation inference(shape[0], &network, ForwardPropagationMode::Inference);
    ForwardPropagation training(shape[0], &network, ForwardPropagationMode::Training);
    MatrixR widened, plain;
    network.calculate_outputs(inputs, inference, widened);
    network.set_parameters(VectorR::Ones(network.get_parameters_buffer_size()));
    network.calculate_outputs(inputs, training, plain);
    ASSERT_GT((plain - widened).cwiseAbs().maxCoeff(), 1.0f);
    network.calculate_outputs(inputs, inference, widened);
    EXPECT_LT(relative_difference(plain, widened), 1.0e-5f);
}

// With batch normalization the layer's ReLU joins the normalization graphs in
// training and the graph that folds the normalization into the convolution
// for inference. Set to Identity after both ran, the layer applies no ReLU in
// either, whichever forward the normalization takes in training.
TEST(ConvBnGraphCacheTest, BatchNormalizedConvolutionFollowsItsActivation)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";

    const Tf32Off tf32_off;
    ForwardRungRestore rung_restore;

    // 16 values per channel and image: batch normalization statistics over
    // 512 values, which keep its fp32 backward well conditioned.
    const Index batch = 32;
    const Index channels = 8;
    const Shape input_shape{4, 4, channels};

    TabularDataset dataset(batch, input_shape, Shape{4 * 4 * channels});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    Tensor4 inputs(batch, 4, 4, channels);
    inputs.setRandom();

    const auto build_network = [&](Network& network, const string& activation)
    {
        network.add_layer(make_unique<Convolutional>(input_shape, Shape{3, 3, channels, channels}, activation,
                                                     Shape{1, 1}, "Same", BatchNormalization::Yes),
                          {-1});
        network.add_layer(make_unique<Flatten>(input_shape), {0});
        network.compile();
    };

    Configuration::instance().set(Device::CPU, Type::FP32);
    Network cpu_network;
    build_network(cpu_network, "Identity");
    cpu_network.set_parameters_random();
    const VectorR parameters = cpu_network.get_parameters_map();

    // Running statistics away from zero and one, so that the fold has a
    // scale and a shift to apply: the means, then the variances.
    VectorR states = VectorR::Zero(cpu_network.get_states_buffer_size());
    const Index variances = get_aligned_size(channels);
    for (Index channel = 0; channel < channels; ++channel)
    {
        states(channel) = 0.02f * float(channel) - 0.07f;
        states(variances + channel) = 0.5f + 0.125f * float(channel);
    }

    cpu_network.set_states(states);
    const MatrixR expected_outputs = cpu_network.calculate_outputs(inputs);
    Loss cpu_loss(&cpu_network, &dataset);
    cpu_loss.set_error(Loss::Error::MeanSquaredError);
    const VectorR expected_gradient = calculate_gradient(cpu_loss);

    for (const auto rung : {device::BatchNormForwardRung::Auto, device::BatchNormForwardRung::CudnnGraph})
    {
        SCOPED_TRACE(rung == device::BatchNormForwardRung::Auto ? "auto" : "cuDNN graph");
        device::set_rung(rung);

        Configuration::instance().set(Device::CUDA, Type::FP32);
        Network gpu_network;
        build_network(gpu_network, "ReLU");
        gpu_network.set_parameters(parameters);
        gpu_network.set_states(states);

        // A reusable arena has space for a mask even when the graph never writes one.
        ForwardPropagation fp(batch, &gpu_network, ForwardPropagationMode::Training);
        const DeviceBlock image(inputs.data(), batch * input_shape.size());
        for (const auto path : {device::BatchNormForwardRung::OwnKernel, device::BatchNormForwardRung::CudnnGraph})
        {
            device::set_rung(path);
            gpu_network.forward_propagate({image.view({batch, 4, 4, channels})}, fp, ForwardPropagationMode::Training);
            EXPECT_EQ(fp.relu_backward_by_layer[0] == ReluBackward::OwnMask,
                      path == device::BatchNormForwardRung::OwnKernel);
        }
        device::set_rung(rung);

        // Builds every graph with the ReLU.
        Loss relu_loss(&gpu_network, &dataset);
        relu_loss.set_error(Loss::Error::MeanSquaredError);
        gpu_network.calculate_outputs(inputs);
        calculate_gradient(relu_loss);

        static_cast<Convolutional&>(*gpu_network.get_layer(0)).set_activation_function("Identity");
        gpu_network.compile();
        gpu_network.set_parameters(parameters);
        gpu_network.set_states(states);

        EXPECT_LT(relative_difference(expected_outputs, gpu_network.calculate_outputs(inputs)), 1.0e-3f);

        Loss identity_loss(&gpu_network, &dataset);
        identity_loss.set_error(Loss::Error::MeanSquaredError);
        const VectorR gradient = calculate_gradient(identity_loss);
        ASSERT_EQ(gradient.size(), expected_gradient.size());
        EXPECT_LT(relative_difference(expected_gradient, gradient), 5.0e-3f);
    }
}

TEST(ConvBnGraphCacheTest, BatchNormalizationFollowsTheBackwardRungAtOneShape)
{
    if (!device::has_cuda_device() || device::cuda_compute_capability() < 80)
        GTEST_SKIP() << "cuDNN batch normalization graphs require SM 8.0.";

    // The trace reports each shape and winner only once per thread.
    constexpr Index channels = 8;
    const Shape shape{37, 4, 4, channels};
    // All channels pass ReLU. The first vector includes scales that erase
    // the normalized input in fp32, while the second retains it exactly.
    const vector<float> scales{0.0f, 1.e-8f, -0.5f, 0.5f, 0.25f, -0.25f, 0.5f, 0.25f};
    vector<float> values(shape.size()), outputs(shape.size());
    for (Index i = 0; i < shape.size(); ++i)
    {
        values[i] = (i / channels) % 2 ? 1.0f : -1.0f;
        outputs[i] = 1.0f + values[i] * scales[i % channels];
    }
    const DeviceBlock input(values), output(outputs), gamma(scales);
    const DeviceBlock zeros(channels, Type::FP32, 0.0f), ones(channels, Type::FP32, 1.0f);
    const DeviceBlock gradients(2 * channels, Type::FP32, 0.0f);
    BatchNorm norm;
    norm.set(channels);
    norm.fuse_relu = true;
    norm.gamma = gamma.view({channels});
    norm.beta = ones.view({channels});
    norm.gamma_gradient = gradients.view({channels});
    norm.beta_gradient = gradients.view({channels}, channels);

    using Rung = device::BatchNormBackwardRung;
    const auto previous = device::rung<Rung>();
    const auto level = logging::level();
    string trace;
    const ScopeExit restore([&]
    {
        device::set_rung(previous);
        logging::set_sink({});
        logging::set_level(level);
    });
    logging::set_level(logging::Level::Debug);
    logging::set_sink([&](logging::Level, std::string_view text)
    {
        if (text.find("BatchNorm backward") != string_view::npos) trace += text;
    });
    const auto backward = [&](Rung rung)
    {
        trace.clear();
        device::set_rung(rung);
        const DeviceBlock dy(values);
        TensorView delta = dy.view(shape);
        norm.backward(input.view(shape), output.view(shape), zeros.view({channels}), ones.view({channels}), delta);

        const auto result = gradients.download();
        for (Index c = 0; c < channels; ++c)
        {
            EXPECT_FLOAT_EQ(result[c], float(shape.size() / channels));
            EXPECT_FLOAT_EQ(result[channels + c], 0.0f);
        }
    };
    backward(Rung::OwnKernel);
    EXPECT_NE(trace.find("own fused kernel"), string::npos) << trace;
    backward(Rung::PlainNative);
    EXPECT_NE(trace.find("cuDNN graph"), string::npos) << trace;
}

// GrowingNeurons resizes a dense layer between trainings, through
// set_output_shape and compile: its batch normalization then normalizes
// another number of features at the same batch size.
TEST(ConvBnGraphCacheTest, DenseBatchNormalizationFollowsItsNeurons)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";

    const Tf32Off tf32_off;

    // Statistics over 256 values a feature keep the fp32 backward well conditioned.
    const Index samples_number = 256;
    const Index inputs_number = 5;

    TabularDataset dataset(samples_number, Shape{inputs_number}, Shape{1});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    const auto build_network = [&](Network& network, Index neurons)
    {
        network.add_layer(make_unique<opennn::Dense>(Shape{inputs_number}, Shape{neurons}, "HyperbolicTangent",
                                                     BatchNormalization::Yes),
                          {-1});
        network.add_layer(make_unique<opennn::Dense>(Shape{neurons}, Shape{1}, "Identity"), {0});
        network.compile();
    };

    Configuration::instance().set(Device::CUDA, Type::FP32);
    Network gpu_network;
    build_network(gpu_network, 6);

    // The same width, a wider one and a narrower one.
    for (const Index neurons : {Index(6), Index(10), Index(4)})
    {
        SCOPED_TRACE(neurons);

        Configuration::instance().set(Device::CPU, Type::FP32);
        Network cpu_network;
        build_network(cpu_network, neurons);
        cpu_network.set_parameters_random();
        const VectorR parameters = cpu_network.get_parameters_map();
        Loss cpu_loss(&cpu_network, &dataset);
        const VectorR expected = calculate_gradient(cpu_loss);

        Configuration::instance().set(Device::CUDA, Type::FP32);
        gpu_network.get_layer(0)->set_output_shape({neurons});
        gpu_network.get_layer(1)->set_input_shape({neurons});
        gpu_network.compile();
        gpu_network.set_parameters(parameters);
        Loss gpu_loss(&gpu_network, &dataset);
        const VectorR gradient = calculate_gradient(gpu_loss);

        ASSERT_EQ(gradient.size(), expected.size());
        EXPECT_LT(relative_difference(expected, gradient), 5.0e-3f);
    }
}

// The data gradient of a convolution adds the residual delta it is given, in
// its graph or after it. A backward at the same batch without one reads none,
// and one with it again adds it. Only the graph that adds the delta could read
// one that is not there, and it serves for certain only where nothing is timed
// against it: in deterministic mode, which is read once per process, so the
// backwards run in a child process. A card where cuDNN builds no such graph
// exits the child with RESIDUAL_GRAPH_REFUSED, and the test is skipped.
static constexpr int RESIDUAL_GRAPH_REFUSED = 3;

[[noreturn]] static void exit_residual_delta_child(int code)
{
    logging::set_sink({});
    std::exit(code);
}

[[noreturn]] static void run_residual_delta_child()
{
    const opennn_test::ScopedEnvironmentVariable deterministic("OPENNN_DETERMINISTIC", "1");
    if (!device::deterministic_algorithms())
    {
        std::cerr << "OPENNN_DETERMINISTIC=1 was not read.\n";
        std::exit(EXIT_FAILURE);
    }

    // A refused graph is reported at the debug level, by what serves instead.
    string debug_log;
    logging::set_level(logging::Level::Debug);
    logging::set_sink([&debug_log](logging::Level, std::string_view text) { debug_log += text; });

    const Tf32Off tf32_off;

    const Index batch = 8, side = 6, channels = 8, kernels = 16;
    const Shape input_shape{batch, side, side, channels};
    const Shape output_shape{batch, side, side, kernels};
    const Shape kernel_shape{kernels, 3, 3, channels};

    const auto configure = [&](ConvolutionKernel& convolution)
    {
        convolution.input_height = convolution.input_width = side;
        convolution.kernel_channels = channels;
        convolution.kernels_number = kernels;
        convolution.kernel_height = convolution.kernel_width = 3;
        convolution.padding_height = convolution.padding_width = 1;
        convolution.use_bias = false;
    };

    const auto values = [](Index count, float step)
    {
        VectorR filled(count);
        for (Index i = 0; i < count; ++i)
            filled(i) = step * float(i % 13 - 6);
        return filled;
    };

    VectorR input = values(input_shape.size(), 0.1f);
    VectorR weights = values(kernel_shape.size(), 0.03f);
    VectorR output_delta = values(output_shape.size(), 0.07f);
    const VectorR residual_delta = values(input_shape.size(), 0.5f);

    ConvolutionKernel cpu_convolution;
    configure(cpu_convolution);
    VectorR cpu_weight_gradient(weights.size());
    VectorR plain(input.size());
    cpu_convolution.weights = TensorView(weights.data(), kernel_shape);
    cpu_convolution.weight_gradient = TensorView(cpu_weight_gradient.data(), kernel_shape);
    TensorView plain_view(plain.data(), input_shape);
    cpu_convolution.backward(TensorView(input.data(), input_shape), TensorView(output_delta.data(), output_shape),
                             plain_view, TensorView{});

    ConvolutionKernel gpu_convolution;
    configure(gpu_convolution);
    const DeviceBlock device_input(input.data(), input.size());
    const DeviceBlock device_weights(weights.data(), weights.size());
    const DeviceBlock device_output_delta(output_delta.data(), output_delta.size());
    const DeviceBlock device_residual_delta(residual_delta.data(), residual_delta.size());
    const DeviceBlock device_weight_gradient(weights.size(), Type::FP32, 0.0f);
    const DeviceBlock device_input_delta(input.size(), Type::FP32, 0.0f);
    gpu_convolution.weights = device_weights.view(kernel_shape);
    gpu_convolution.weight_gradient = device_weight_gradient.view(kernel_shape);
    TensorView input_delta = device_input_delta.view(input_shape);

    for (const bool adds : {true, false, true})
    {
        gpu_convolution.backward(device_input.view(input_shape), device_output_delta.view(output_shape),
                                 input_delta, adds ? device_residual_delta.view(input_shape) : TensorView{});
        if (debug_log.find("residual delta added separately") != string::npos)
            exit_residual_delta_child(RESIDUAL_GRAPH_REFUSED);

        const VectorR observed = Map<const VectorR>(device_input_delta.download().data(), input.size());
        const VectorR expected = adds ? VectorR(plain + residual_delta) : plain;
        const float difference = relative_difference(expected, observed);
        if (!(difference < 1.0e-4f))
        {
            std::cerr << (adds ? "With" : "Without") << " the residual delta the input delta is off by "
                      << difference << " of its largest magnitude.\n";
            exit_residual_delta_child(EXIT_FAILURE);
        }
    }

    exit_residual_delta_child(EXIT_SUCCESS);
}

TEST(ConvBnGraphCacheDeathTest, DataGradientFollowsTheResidualDelta)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    GTEST_FLAG_SET(death_test_style, "threadsafe");

    bool refused = false;
    const auto passed = [&refused](int status)
    {
        refused = ::testing::ExitedWithCode(RESIDUAL_GRAPH_REFUSED)(status);
        return refused || ::testing::ExitedWithCode(EXIT_SUCCESS)(status);
    };
    EXPECT_EXIT(run_residual_delta_child(), passed, "");
    if (refused) GTEST_SKIP() << "cuDNN builds no data gradient that adds the residual delta here.";
}

#endif
