// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"
#include "tests/common/test_helpers.h"
#include "tests/common/device_test_helpers.h"

#ifndef OPENNN_NO_VISION

#include <cmath>
#include <filesystem>
#include <functional>
#include <limits>
#include <utility>

#include "opennn/core/configuration.h"
#include "opennn/core/device_backend.h"
#include "opennn/core/json.h"
#include "opennn/core/random_utilities.h"
#include "opennn/core/string_utilities.h"
#include "opennn/core/tensor_types.h"
#include "opennn/dataset/tabular_dataset.h"
#include "opennn/network/forward_propagation.h"
#include "opennn/network/layers/convolutional_layer.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/network/layers/flatten_layer.h"
#include "opennn/network/network.h"
#include "opennn/training/adam.h"
#include "opennn/training/loss.h"
#include "opennn/training/training_context.h"
#include "opennn/training/training_result.h"

using namespace opennn;

// A convolution's folded batch normalization is recomputed only once the
// network's parameters or states version has moved, and a captured inference
// graph is captured again then. These tests write the parameters and the
// statistics in every way the library offers and check that the next pass,
// eager or replayed, reads what was written.

namespace
{

struct Model
{
    VectorR parameters;
    VectorR states;
};

// Most device tests compare networks built apart, and each network times the
// engines of its convolutions on its own, so the same fp32 product can run on
// different engines in two networks. With TF32 allowed those differ by up to
// TF32's rounding; without it every fp32 product is full fp32, whichever
// engine serves it.
class FoldedInferenceVersionTest : public ::testing::Test
{
protected:

    void SetUp() override { device::set_allow_tf32(false); }
    void TearDown() override { device::set_allow_tf32(tf32); }

private:

    const bool tf32 = device::allow_tf32();
};

}

static constexpr Index batch_size = 4;
static const Shape image_shape{8, 8, 4};

// A stride-2 convolution and a residual block, each with batch normalization,
// and a dense head. Four input channels keep the input from being widened, and
// the block's eight let a bf16 deployment put the scale in its weights.
static void add_layers(Network& network)
{
    const Shape features{4, 4, 8};

    network.add_layer(make_unique<Convolutional>(image_shape, Shape{3, 3, 4, 8}, "ReLU", Shape{2, 2}, "Same",
                                                 BatchNormalization::Yes, "stem"),
                      {-1});
    auto block = make_unique<Convolutional>(features, Shape{3, 3, 8, 8}, "ReLU", Shape{1, 1}, "Same",
                                            BatchNormalization::Yes, "block");
    block->set_residual(true);
    network.add_layer(std::move(block), {0, 0});
    network.add_layer(make_unique<Flatten>(features), {1});
    network.add_layer(make_unique<opennn::Dense>(Shape{features.size()}, Shape{3}, "Identity"), {2});
    network.compile();
}

// Running means about zero and variances about one, a different set for each
// phase: each batch normalization holds its means, then its variances.
static VectorR batch_norm_states(const Network& network, float phase)
{
    VectorR states = VectorR::Zero(network.get_states_buffer_size());
    Index offset = 0;

    for (const auto& layer : network.get_layers())
    {
        const vector<TensorSpec> specs = layer->get_state_specs();
        for (size_t spec = 0; spec < specs.size(); ++spec)
        {
            const Index size = specs[spec].shape.size();
            for (Index i = 0; i < size; ++i)
            {
                const float wave = sin(phase + 0.7f * float(offset + i));
                states(offset + i) = spec % 2 == 0 ? 0.1f * wave : 1.0f + 0.4f * wave;
            }
            offset += get_aligned_size(size);
        }
    }

    return states;
}

static Model host_model()
{
    Configuration::instance().set(Device::CPU, Type::FP32);
    set_seed(37);

    Network network;
    add_layers(network);
    network.set_parameters_glorot();

    return {VectorR(network.get_parameters_map()), batch_norm_states(network, 0.0f)};
}

static void build(Network& network, Device device, Type type, const Model& model)
{
    Configuration::instance().set(device, type);
    add_layers(network);
    network.set_parameters(model.parameters);
    network.set_states(model.states);
}

static VectorR image_inputs()
{
    VectorR inputs(batch_size * image_shape.size());
    for (Index i = 0; i < inputs.size(); ++i)
        inputs(i) = sin(0.37f * float(i));
    return inputs;
}

// The largest difference, as a fraction of the largest reference value.
static float difference(const VectorR& reference, const VectorR& other)
{
    if (reference.size() != other.size() || reference.size() == 0) return numeric_limits<float>::infinity();
    return (reference - other).cwiseAbs().maxCoeff() / max(reference.cwiseAbs().maxCoeff(), 1.0e-6f);
}

static VectorR host_outputs(Network& network, VectorR& inputs)
{
    const MatrixR outputs = network.calculate_outputs(
        vector<TensorView>{TensorView(inputs.data(), Shape{batch_size}.append(image_shape), Type::FP32)});
    return Map<const VectorR>(outputs.data(), outputs.size());
}

TEST_F(FoldedInferenceVersionTest, StatesVersionMovesWithTheStatesAlone)
{
    const Model model = host_model();
    Network network;
    build(network, Device::CPU, Type::FP32, model);

    // Whether the operation moved the states version. None moves the
    // parameters version, so packed recurrent weights are never rebuilt for it.
    const auto moves = [&](const function<void()>& operation)
    {
        const uint64_t parameters_version = network.get_parameters_version();
        const uint64_t states_version = network.get_states_version();
        operation();
        EXPECT_EQ(network.get_parameters_version(), parameters_version);
        return network.get_states_version() != states_version;
    };

    EXPECT_FALSE(moves([&] { (void)as_const(network).get_states_data(); }));
    EXPECT_TRUE(moves([&] { (void)network.get_states_data(); }));
    EXPECT_TRUE(moves([&] { network.set_states(batch_norm_states(network, 1.0f)); }));
    EXPECT_TRUE(moves([&] { network.mark_states_changed(); }));

    VectorR inputs = image_inputs();
    const vector<TensorView> input_views{TensorView(inputs.data(), Shape{batch_size}.append(image_shape),
                                                    Type::FP32)};
    ForwardPropagation inference(batch_size, &network, ForwardPropagationMode::Inference);
    ForwardPropagation training(batch_size, &network, ForwardPropagationMode::Training);
    EXPECT_FALSE(moves([&] { network.forward_propagate(input_views, inference, ForwardPropagationMode::Inference); }));
    EXPECT_TRUE(moves([&] { network.forward_propagate(input_views, training, ForwardPropagationMode::Training); }));

    const opennn_test::TempDir directory("folded_inference_version");
    const filesystem::path path = directory.path / "states.bin";
    network.save_states_binary(path);
    EXPECT_TRUE(moves([&] { network.load_states_binary(path); }));
}

// The host applies the statistics in the convolution's epilogue on every
// pass, whichever way they were written.
TEST_F(FoldedInferenceVersionTest, HostInferenceReadsTheStatesOfEachPass)
{
    Model model = host_model();
    VectorR inputs = image_inputs();

    Network network;
    build(network, Device::CPU, Type::FP32, model);
    const VectorR first = host_outputs(network, inputs);
    ForwardPropagation forward(batch_size, &network, ForwardPropagationMode::Inference);
    const vector<TensorView> views{TensorView(inputs.data(), Shape{batch_size}.append(image_shape))};
    const TensorView resident = network.calculate_outputs_resident(views, forward);
    ASSERT_EQ(resident.size(), first.size());
    EXPECT_TRUE(Map<const VectorR>(resident.as<float>(), resident.size()).isApprox(first));

    const VectorR second_states = batch_norm_states(network, 2.0f);
    network.set_states(second_states);
    const VectorR second = host_outputs(network, inputs);
    const TensorView reused = network.calculate_outputs_resident(views, forward, false);
    EXPECT_EQ(reused.get_data(), resident.get_data());
    EXPECT_TRUE(Map<const VectorR>(reused.as<float>(), reused.size()).isApprox(second));

    const VectorR third_states = batch_norm_states(network, 4.0f);
    copy_n(third_states.data(), third_states.size(), network.get_states_data());
    const VectorR third = host_outputs(network, inputs);

    const auto reference = [&](const VectorR& states)
    {
        Network fresh;
        build(fresh, Device::CPU, Type::FP32, {model.parameters, states});
        return host_outputs(fresh, inputs);
    };

    const VectorR second_expected = reference(second_states);
    EXPECT_GT(difference(second_expected, first), 1.0e-2f);
    EXPECT_LT(difference(second_expected, second), 1.0e-6f);
    EXPECT_LT(difference(reference(third_states), third), 1.0e-6f);

    // Keep using the same propagation across parameter writes, a layer-local
    // reset (which leaves both network versions alone) and a training pass.
    VectorR previous = third;
    const auto check_fold = [&](const char* change)
    {
        SCOPED_TRACE(change);
        const TensorView output = network.calculate_outputs_resident(views, forward, false);
        const VectorR expected = reference(Map<const VectorR>(as_const(network).get_states_data(),
                                                             network.get_states_buffer_size()));
        EXPECT_GT(difference(expected, previous), 1.0e-4f);
        EXPECT_LT(difference(expected, output.as_vector()), 1.0e-6f);
        previous = expected;
    };

    model.parameters *= 1.5f;
    network.set_parameters(model.parameters);
    check_fold("set_parameters");
    network.get_layer(0)->initialize_states();
    check_fold("initialize_states");
    ForwardPropagation training(batch_size, &network, ForwardPropagationMode::Training);
    network.forward_propagate(views, training, ForwardPropagationMode::Training);
    check_fold("training");
}

TEST_F(FoldedInferenceVersionTest, ShortDarknetRecordLeavesTheConvolutionUnchanged)
{
    Configuration::instance().set(Device::CPU, Type::FP32);
    Network network;
    network.add_layer(make_unique<Convolutional>(Shape{1, 1, 1}, Shape{1, 1, 1, 1}, "Identity",
                                                 Shape{1, 1}, "Same", BatchNormalization::Yes));
    network.compile();
    auto& layer = static_cast<Convolutional&>(*network.get_layer(0));
    const opennn_test::TempDir directory("folded_darknet");
    unique_ptr<FILE, decltype(&fclose)> file(fopen((directory.path / "weights").string().c_str(), "w+b"), &fclose);
    ASSERT_TRUE(file);

    const float record[] = {3.0f, 2.0f, 7.0f, 4.0f, 0.5f};
    ASSERT_EQ(fwrite(record, sizeof(float), 4, file.get()), 4u);
    rewind(file.get());
    vector<float> kernel, bias, before_kernel, before_bias;
    layer.get_folded_parameters(before_kernel, before_bias);
    EXPECT_THROW(layer.load_darknet_weights(file.get()), runtime_error);
    layer.get_folded_parameters(kernel, bias);
    EXPECT_EQ(kernel, before_kernel);
    EXPECT_EQ(bias, before_bias);

    rewind(file.get());
    ASSERT_EQ(fwrite(record, sizeof(float), 5, file.get()), 5u);
    rewind(file.get());
    layer.load_darknet_weights(file.get());
    layer.get_folded_parameters(kernel, bias);
    EXPECT_FLOAT_EQ(kernel.at(0), 1.0f / sqrt(1.0f + BN_EPSILON));
    EXPECT_FLOAT_EQ(bias.at(0), 3.0f);
}

// A dense layer with batch normalization, and a dense head.
static void add_dense_layers(Network& network)
{
    network.add_layer(make_unique<opennn::Dense>(Shape{6}, Shape{5}, "Tanh", BatchNormalization::Yes, "normalized"));
    network.add_layer(make_unique<opennn::Dense>(Shape{5}, Shape{3}, "Identity", BatchNormalization::No, "head"));
    network.compile();
}

static VectorR dense_outputs(Network& network, const MatrixR& inputs)
{
    const MatrixR outputs = network.calculate_outputs(inputs);
    return Map<const VectorR>(outputs.data(), outputs.size());
}

// A dense layer's batch normalization keeps the scale and shift that host
// inference applies between passes. Whichever way the network's parameters or
// statistics are written, the next pass gives what a network built from the
// written values gives.
TEST_F(FoldedInferenceVersionTest, HostDenseBatchNormalizationReadsWhatTheNetworkWrote)
{
    Configuration::instance().set(Device::CPU, Type::FP32);
    set_seed(43);

    Network network;
    add_dense_layers(network);
    network.set_parameters_glorot();
    Model model{VectorR(as_const(network).get_parameters_map()), batch_norm_states(network, 0.0f)};
    network.set_states(model.states);

    MatrixR inputs(batch_size, 6);
    for (Index i = 0; i < inputs.size(); ++i)
        inputs.data()[i] = sin(0.53f * float(i));

    VectorR previous = dense_outputs(network, inputs);

    // `write` changes the model and writes it into the network.
    const auto expect_follows = [&](const char* way, const function<void()>& write)
    {
        SCOPED_TRACE(way);
        write();
        const VectorR outputs = dense_outputs(network, inputs);

        Network reference;
        add_dense_layers(reference);
        reference.set_parameters(model.parameters);
        reference.set_states(model.states);
        const VectorR expected = dense_outputs(reference, inputs);

        EXPECT_GT(difference(expected, previous), 1.0e-2f);
        EXPECT_LT(difference(expected, outputs), 1.0e-6f);
        previous = outputs;
    };

    expect_follows("set_parameters", [&]
    {
        model.parameters.array() = 1.5f * model.parameters.array() + 0.1f;
        network.set_parameters(model.parameters);
    });
    expect_follows("set_states", [&]
    {
        model.states = batch_norm_states(network, 1.0f);
        network.set_states(model.states);
    });
    expect_follows("the parameters handle", [&]
    {
        model.parameters.array() = 0.5f * model.parameters.array() - 0.05f;
        copy_n(model.parameters.data(), model.parameters.size(), network.get_parameters_data());
    });
    expect_follows("the states handle", [&]
    {
        model.states = batch_norm_states(network, 2.0f);
        copy_n(model.states.data(), model.states.size(), network.get_states_data());
    });

    // A handle kept across a pass has the version marked after the write.
    float* const states = network.get_states_data();
    previous = dense_outputs(network, inputs);
    expect_follows("a retained states handle", [&]
    {
        model.states = batch_norm_states(network, 3.0f);
        copy_n(model.states.data(), model.states.size(), states);
        network.mark_states_changed();
    });
}

#ifdef OPENNN_HAS_CUDA

static VectorR to_host(const TensorView& view)
{
    VectorR host(view.size());
    device::synchronize();
    copy_device_to_host_float(view.get_data(), view.get_type(), view.size(), host.data(),
                              device::get_compute_stream());
    return host;
}

// The outputs of an eager pass on a propagation of its own.
static VectorR eager_outputs(Network& network, const TensorView& input)
{
    ForwardPropagation propagation(batch_size, &network);
    return to_host(network.calculate_outputs_resident({input}, propagation, true));
}

// Two warmup calls capture the graph; the third replays it.
static VectorR replayed_outputs(Network& network, const TensorView& input, ForwardPropagation& propagation)
{
    propagation.set_cuda_graph(true);
    network.calculate_outputs_resident({input}, propagation, true);
    network.calculate_outputs_resident({input}, propagation, false);
    EXPECT_TRUE(propagation.get_cuda_graph());
    return to_host(network.calculate_outputs_resident({input}, propagation, false));
}

static std::array<uint64_t, 2> versions(const Network& network)
{
    return {network.get_parameters_version(), network.get_states_version()};
}

// The types that run on this device. bf16 convolutions need compute capability 8.0.
static vector<Type> device_types()
{
    vector<Type> types{Type::FP32};
    if (device::cuda_compute_capability() >= 80) types.push_back(Type::BF16);
    return types;
}

// Between replays of a captured graph, `change` writes the parameters or the
// statistics and returns the model it wrote. The next call captures the graph
// again, and it and the replays after it give what an eager pass of a network
// holding that model gives.
static void expect_graph_follows(const function<Model(Network&, const Model&)>& change)
{
    const Model model = host_model();
    VectorR inputs = image_inputs();

    for (const Type type : device_types())
    {
        SCOPED_TRACE(type == Type::BF16 ? "bf16" : "fp32");

        Network network;
        build(network, Device::CUDA, type, model);
        const opennn_test::DeviceBlock device_inputs(inputs.data(), inputs.size(), network.get_activation_type());
        const TensorView input = device_inputs.view(Shape{batch_size}.append(image_shape));

        ForwardPropagation propagation(batch_size, &network);
        const VectorR before = replayed_outputs(network, input, propagation);

        const Model written = change(network, model);

        const VectorR recaptured = to_host(network.calculate_outputs_resident({input}, propagation, false));
        ASSERT_TRUE(propagation.get_cuda_graph());
        EXPECT_EQ(propagation.get_cuda_graph_versions(), versions(network));
        const VectorR replayed = to_host(network.calculate_outputs_resident({input}, propagation, false));

        Network reference;
        build(reference, Device::CUDA, type, written);
        const VectorR expected = eager_outputs(reference, input);

        const float tolerance = type == Type::BF16 ? 1.0e-3f : 1.0e-5f;
        EXPECT_GT(difference(expected, before), 1.0e-2f);
        EXPECT_LT(difference(expected, recaptured), tolerance);
        EXPECT_LT(difference(expected, replayed), tolerance);
    }
}

TEST_F(FoldedInferenceVersionTest, ResidentGraphFollowsSetStates)
{
    if (!device::has_cuda_device()) GTEST_SKIP();

    expect_graph_follows([](Network& network, const Model& model)
    {
        const Model written{model.parameters, batch_norm_states(network, 2.0f)};
        network.set_states(written.states);
        return written;
    });
}

TEST_F(FoldedInferenceVersionTest, ResidentGraphFollowsSetParameters)
{
    if (!device::has_cuda_device()) GTEST_SKIP();

    expect_graph_follows([](Network& network, const Model& model)
    {
        const Model written{1.5f * model.parameters, model.states};
        network.set_parameters(written.parameters);
        return written;
    });
}

// Copies through the mutable handles, as the training warmup restores the
// weights and the statistics it started from.
TEST_F(FoldedInferenceVersionTest, ResidentGraphFollowsWritesThroughTheMutableHandles)
{
    if (!device::has_cuda_device()) GTEST_SKIP();

    expect_graph_follows([](Network& network, const Model& model)
    {
        const Model written{0.5f * model.parameters, batch_norm_states(network, 3.0f)};
        const DeviceStream stream = device::get_compute_stream();
        device::copy_async(network.get_parameters_data(), written.parameters.data(),
                           written.parameters.size() * Index(sizeof(float)), device::CopyKind::HostToDevice, stream);
        network.cast_parameters_to_bf16();
        device::copy_async(network.get_states_data(), written.states.data(),
                           written.states.size() * Index(sizeof(float)), device::CopyKind::HostToDevice, stream);
        device::synchronize(stream);
        return written;
    });
}

// Neither an eager pass on another propagation nor uploading unchanged
// parameters moves a version, so the graph is replayed, not captured again.
TEST_F(FoldedInferenceVersionTest, ResidentGraphSurvivesPassesThatChangeNothing)
{
    if (!device::has_cuda_device()) GTEST_SKIP();

    const Model model = host_model();
    VectorR inputs = image_inputs();

    for (const Type type : device_types())
    {
        SCOPED_TRACE(type == Type::BF16 ? "bf16" : "fp32");

        Network network;
        build(network, Device::CUDA, type, model);
        const opennn_test::DeviceBlock device_inputs(inputs.data(), inputs.size(), network.get_activation_type());
        const TensorView input = device_inputs.view(Shape{batch_size}.append(image_shape));

        ForwardPropagation propagation(batch_size, &network);
        const VectorR first = replayed_outputs(network, input, propagation);
        const auto* const graph = propagation.get_cuda_graph();
        EXPECT_EQ(propagation.get_cuda_graph_versions(), versions(network));

        EXPECT_LT(difference(first, eager_outputs(network, input)), type == Type::BF16 ? 1.0e-3f : 1.0e-5f);
        network.calculate_outputs_resident({input}, propagation, true);
        for (Index call = 0; call < 3; ++call)
            EXPECT_LT(difference(first, to_host(network.calculate_outputs_resident({input}, propagation, false))),
                      1.0e-6f);

        EXPECT_EQ(propagation.get_cuda_graph(), graph);
        EXPECT_EQ(propagation.get_cuda_graph_versions(), versions(network));
    }
}

// The statistics loaded from JSON, into new layers or into a network's own,
// are what the next pass on the device folds. Loaded into its own layers, they
// reach, with nothing uploaded, the propagations that had folded the old ones:
// first one holding a graph, which is captured again, then an eager one.
TEST_F(FoldedInferenceVersionTest, InferenceAfterLoadingStatesFromJsonFoldsThem)
{
    if (!device::has_cuda_device()) GTEST_SKIP();

    const Model model = host_model();
    VectorR inputs = image_inputs();

    Network source;
    build(source, Device::CPU, Type::FP32, model);
    const Model written{model.parameters, batch_norm_states(source, 5.0f)};
    source.set_states(written.states);
    Json document;
    source.to_JSON(document);

    Network reference;
    build(reference, Device::CUDA, Type::FP32, written);
    const opennn_test::DeviceBlock device_inputs(inputs.data(), inputs.size());
    const TensorView input = device_inputs.view(Shape{batch_size}.append(image_shape));
    const VectorR expected = eager_outputs(reference, input);

    Network network;
    build(network, Device::CUDA, Type::FP32, model);
    {
        ForwardPropagation eager(batch_size, &network);
        ForwardPropagation replayed(batch_size, &network);
        EXPECT_GT(difference(expected, to_host(network.calculate_outputs_resident({input}, eager, true))), 1.0e-2f);
        EXPECT_GT(difference(expected, replayed_outputs(network, input, replayed)), 1.0e-2f);

        // Into the network's own layers, while its statistics are on the host;
        // they are back on the device before the calls.
        const uint64_t states_version = network.get_states_version();
        network.copy_states_host();
        for (Index layer = 0; layer < network.get_layers_number(); ++layer)
        {
            Json item;
            source.get_layer(layer)->to_JSON(item);
            network.get_layer(layer)->load_state_from_JSON(item);
        }
        network.copy_states_device();
        EXPECT_NE(network.get_states_version(), states_version);

        const VectorR recaptured = to_host(network.calculate_outputs_resident({input}, replayed, false));
        EXPECT_EQ(replayed.get_cuda_graph_versions(), versions(network));
        const VectorR replay = to_host(network.calculate_outputs_resident({input}, replayed, false));
        EXPECT_LT(difference(expected, recaptured), 1.0e-5f);
        EXPECT_LT(difference(expected, replay), 1.0e-5f);
        EXPECT_LT(difference(expected, to_host(network.calculate_outputs_resident({input}, eager, false))), 1.0e-5f);
    }

    // Into new layers, which have folded nothing yet.
    network.set_states(model.states);
    EXPECT_GT(difference(expected, eager_outputs(network, input)), 1.0e-2f);
    network.from_JSON(document);
    network.set_parameters(model.parameters);
    EXPECT_LT(difference(expected, eager_outputs(network, input)), 1.0e-5f);
}

// Deployed for bf16 inference, the block's weights take its batch
// normalization scale, and the stem, with four input channels, keeps it in its
// fold. Replays of the captured graph give what fp32 inference on the host
// gives, to bf16 rounding, and the same values every time.
TEST_F(FoldedInferenceVersionTest, Bf16DeploymentReplaysMatchFp32Inference)
{
    if (!device::has_cuda_device()) GTEST_SKIP();
    if (device::cuda_compute_capability() < 80) GTEST_SKIP() << "bf16 convolutions need compute capability 8.0.";

    const Model model = host_model();
    VectorR inputs = image_inputs();

    Network host_network;
    build(host_network, Device::CPU, Type::FP32, model);
    const VectorR expected = host_outputs(host_network, inputs);

    Network network;
    build(network, Device::CUDA, Type::BF16, model);
    network.upload_parameters_for_inference();

    const opennn_test::DeviceBlock device_inputs(inputs.data(), inputs.size(), Type::BF16);
    const TensorView input = device_inputs.view(Shape{batch_size}.append(image_shape));
    ForwardPropagation propagation(batch_size, &network);
    const VectorR replayed = replayed_outputs(network, input, propagation);
    const VectorR again = to_host(network.calculate_outputs_resident({input}, propagation, false));

    cout << "bf16 deployment replay vs fp32 host inference: " << difference(expected, replayed)
         << " of the largest output\n";
    EXPECT_LT(difference(expected, replayed), 3.0e-2f);
    EXPECT_LT(difference(replayed, again), 1.0e-6f);
}

// The states with each batch normalization's running means taken from `means`.
static VectorR with_running_means(const Network& network, VectorR states, const VectorR& means)
{
    Index offset = 0;

    for (const auto& layer : network.get_layers())
    {
        const vector<TensorSpec> specs = layer->get_state_specs();
        for (size_t spec = 0; spec < specs.size(); ++spec)
        {
            const Index size = specs[spec].shape.size();
            if (spec % 2 == 0) states.segment(offset, size) = means.segment(offset, size);
            offset += get_aligned_size(size);
        }
    }

    return states;
}

// Deployed for bf16 inference, the block's weights carry its batch
// normalization scale, and the fp32 weights it was applied to are gone.
// Statistics that keep that scale are served: the deployed ones written again,
// a round trip through the host, and new running means, whose shift is folded.
// New variances make every pass throw until the deployed ones are back.
TEST_F(FoldedInferenceVersionTest, Bf16DeploymentRefusesStatisticsItsWeightsDoNotCarry)
{
    if (!device::has_cuda_device()) GTEST_SKIP();
    if (device::cuda_compute_capability() < 80) GTEST_SKIP() << "bf16 convolutions need compute capability 8.0.";

    const Model model = host_model();
    VectorR inputs = image_inputs();

    Network host_network;
    build(host_network, Device::CPU, Type::FP32, model);
    const VectorR new_means = with_running_means(host_network, model.states, batch_norm_states(host_network, 2.0f));
    host_network.set_states(new_means);
    const VectorR new_means_expected = host_outputs(host_network, inputs);

    Network network;
    build(network, Device::CUDA, Type::BF16, model);
    network.upload_parameters_for_inference();

    const opennn_test::DeviceBlock device_inputs(inputs.data(), inputs.size(), Type::BF16);
    const TensorView input = device_inputs.view(Shape{batch_size}.append(image_shape));
    ForwardPropagation propagation(batch_size, &network);
    const VectorR deployed = to_host(network.calculate_outputs_resident({input}, propagation, true));
    const auto pass = [&] { return to_host(network.calculate_outputs_resident({input}, propagation, false)); };

    network.set_states(model.states);
    EXPECT_LT(difference(deployed, pass()), 1.0e-6f);

    network.copy_states_host();
    network.copy_states_device();
    EXPECT_LT(difference(deployed, pass()), 1.0e-6f);

    network.set_states(new_means);
    EXPECT_GT(difference(new_means_expected, deployed), 3.0e-2f);
    EXPECT_LT(difference(new_means_expected, pass()), 3.0e-2f);

    network.set_states(batch_norm_states(network, 2.0f));
    EXPECT_THROW((void)pass(), runtime_error);
    EXPECT_THROW((void)pass(), runtime_error);

    const DeviceStream stream = device::get_compute_stream();
    device::copy_async(network.get_states_data(), model.states.data(), model.states.size() * Index(sizeof(float)),
                       device::CopyKind::HostToDevice, stream);
    device::synchronize(stream);
    EXPECT_LT(difference(deployed, pass()), 1.0e-6f);
}

// The stem and the block frozen ahead of the dense head, the first trainable
// layer, so that training passes run them folded, in inference mode.
static void freeze_convolutions(Network& network)
{
    network.get_layer(0)->set_is_trainable(false);
    network.get_layer(1)->set_is_trainable(false);
}

// Eager and CUDA-graph training of a network holding the host model, its
// convolutions frozen when asked, give the same validation errors.
static void expect_graph_training_validates_as_eager_training(bool frozen)
{
    const Model model = host_model();

    for (const Type type : device_types())
    {
        SCOPED_TRACE(type == Type::BF16 ? "bf16" : "fp32");
        Configuration::instance().set(Device::CUDA, type);

        // Six training batches and two validation ones.
        TabularDataset dataset(32, image_shape, Shape{3});
        set_seed(29);
        dataset.set_data_random();
        dataset.set_variable_scalers("None");
        dataset.set_sample_roles(SampleRole::Training);
        for (Index i = 24; i < 32; ++i)
            dataset.set_sample_role(i, SampleRole::Validation);

        const auto train = [&](bool graph)
        {
            Network network;
            build(network, Device::CUDA, type, model);
            if (frozen) freeze_convolutions(network);
            Loss loss(&network, &dataset);
            loss.set_error(Loss::Error::MeanSquaredError);
            Adam adam(&loss);
            adam.set_batch_size(batch_size);
            adam.set_maximum_epochs(3);
            adam.set_display(false);
            adam.set_shuffle(false);
            adam.set_restore_best(false);
            adam.set_cuda_graph(graph);
            const TrainingResult result = adam.train();
            if (graph) EXPECT_FALSE(adam.get_cuda_graph_capture_failed());
            return result;
        };

        const TrainingResult eager = train(false);
        const TrainingResult graph = train(true);

        ASSERT_EQ(graph.get_epochs_number(), eager.get_epochs_number());
        const float tolerance = type == Type::BF16 ? 1.0e-2f : 1.0e-3f;
        for (Index epoch = 0; epoch < eager.get_epochs_number(); ++epoch)
            EXPECT_NEAR(graph.validation_error_history(epoch), eager.validation_error_history(epoch),
                        tolerance * max(1.0f, abs(eager.validation_error_history(epoch))))
                << "epoch " << epoch;
    }
}

// Training replays its steps from CUDA graphs without host code, so the end
// of each epoch marks the parameters and the statistics changed, and the
// validation after it folds the trained statistics as eager training does.
TEST_F(FoldedInferenceVersionTest, GraphTrainingValidatesAsEagerTrainingDoes)
{
    if (!device::has_cuda_device()) GTEST_SKIP();

    expect_graph_training_validates_as_eager_training(false);
}

// Frozen ahead of the trainable head, the convolutions run folded in the
// captured steps too, on the fold of the first step of the warmup or of the
// last validation, and validate as in eager training.
TEST_F(FoldedInferenceVersionTest, GraphTrainingOfFrozenConvolutionsValidatesAsEagerTrainingDoes)
{
    if (!device::has_cuda_device()) GTEST_SKIP();

    expect_graph_training_validates_as_eager_training(true);
}

// A replay writes the weights and the statistics without host code, so CUDA-graph
// training marks both versions before each post-batch callback. Inference from the
// callback then folds what that batch trained, as it does during eager training,
// whose steps move the versions themselves.
TEST_F(FoldedInferenceVersionTest, GraphTrainingCallbacksInferAsEagerTrainingCallbacksDo)
{
    if (!device::has_cuda_device()) GTEST_SKIP();

    const Model model = host_model();
    VectorR inputs = image_inputs();

    for (const Type type : device_types())
    {
        SCOPED_TRACE(type == Type::BF16 ? "bf16" : "fp32");
        Configuration::instance().set(Device::CUDA, type);

        // Six training batches.
        TabularDataset dataset(24, image_shape, Shape{3});
        set_seed(29);
        dataset.set_data_random();
        dataset.set_variable_scalers("None");
        dataset.set_sample_roles(SampleRole::Training);

        // The outputs on the fixed inputs after each batch of two epochs.
        const auto train = [&](bool graph)
        {
            Network network;
            build(network, Device::CUDA, type, model);
            const opennn_test::DeviceBlock device_inputs(inputs.data(), inputs.size(), network.get_activation_type());
            const TensorView input = device_inputs.view(Shape{batch_size}.append(image_shape));

            // Training allows no device allocation after its warmup, so the
            // callback's propagation is built, and has run once, before it.
            ForwardPropagation propagation(batch_size, &network, ForwardPropagationMode::Inference);
            network.calculate_outputs_resident({input}, propagation, true);

            Loss loss(&network, &dataset);
            loss.set_error(Loss::Error::MeanSquaredError);
            Adam adam(&loss);
            adam.set_batch_size(batch_size);
            adam.set_maximum_epochs(2);
            adam.set_display(false);
            adam.set_shuffle(false);
            adam.set_restore_best(false);
            adam.set_cuda_graph(graph);

            vector<VectorR> outputs;
            adam.post_batch_callback = [&](Network* trained)
            {
                outputs.push_back(to_host(trained->calculate_outputs_resident({input}, propagation, false)));
            };
            adam.train();
            if (graph) EXPECT_FALSE(adam.get_cuda_graph_capture_failed());
            return outputs;
        };

        const vector<VectorR> eager = train(false);
        const vector<VectorR> graph = train(true);

        ASSERT_EQ(eager.size(), size_t(12));
        ASSERT_EQ(graph.size(), eager.size());
        const float tolerance = type == Type::BF16 ? 1.0e-2f : 1.0e-3f;
        for (size_t batch = 0; batch < eager.size(); ++batch)
        {
            if (batch > 0)
                EXPECT_GT(difference(eager[batch], eager[batch - 1]), tolerance) << "batch " << batch;
            EXPECT_LT(difference(eager[batch], graph[batch]), tolerance) << "batch " << batch;
        }
    }
}

// The calls of the profiler's `section` during `work`.
static long calls_during(const string& section, const function<void()>& work)
{
    const opennn_test::ScopedProfiler profiling;
    const long before = profiler::stats().call_count(section);
    work();
    return profiler::stats().call_count(section) - before;
}

// The batch normalization folds the convolutions compute during `work`.
static long folds_during(const function<void()>& work)
{
    return calls_during("conv:bn_fold", work);
}

// The outputs of the last of `steps` training passes, each followed by the
// move of the parameters version an optimizer step makes when it takes the
// parameters' handle.
static VectorR training_outputs(Network& network, const TensorView& input, ForwardPropagation& training,
                                Index steps)
{
    for (Index step = 0; step < steps; ++step)
    {
        network.forward_propagate({input}, training, ForwardPropagationMode::Training);
        (void)network.get_parameters_data();
    }
    return to_host(training.get_outputs());
}

// What a training pass of a new network holding `model`, its convolutions
// frozen, gives.
static VectorR frozen_training_outputs(Type type, const Model& model, const TensorView& input)
{
    Network network;
    build(network, Device::CUDA, type, model);
    freeze_convolutions(network);
    ForwardPropagation training(batch_size, &network);
    return training_outputs(network, input, training, 1);
}

// The parameters and the statistics a network holds on the device, read
// through its constant handles, which move no version.
static Model device_model(const Network& network)
{
    Model model{VectorR(network.get_parameters_buffer_size()), VectorR(network.get_states_buffer_size())};
    const DeviceStream stream = device::get_compute_stream();
    copy_device_to_host_float(network.get_parameters_data(), Type::FP32, model.parameters.size(),
                              model.parameters.data(), stream);
    copy_device_to_host_float(network.get_states_data(), Type::FP32, model.states.size(), model.states.data(),
                              stream);
    return model;
}

// Frozen ahead of the trainable head, the convolutions fold once for all the
// passes of a training run's propagation, though each step moves the network's
// versions. Statistics written through the handle are folded by the first
// pass of the next run, or by a pass of a propagation no TrainingContext set,
// whose fold the run's passes after it take. Parameters set through the
// network are folded by the next pass.
TEST_F(FoldedInferenceVersionTest, FrozenConvolutionsFoldOnceForTheStepsOfATrainingContext)
{
    if (!device::has_cuda_device()) GTEST_SKIP();

    const Model model = host_model();
    VectorR inputs = image_inputs();

    for (const Type type : device_types())
    {
        SCOPED_TRACE(type == Type::BF16 ? "bf16" : "fp32");
        const float tolerance = type == Type::BF16 ? 1.0e-3f : 1.0e-5f;

        Network network;
        build(network, Device::CUDA, type, model);
        freeze_convolutions(network);
        const opennn_test::DeviceBlock device_inputs(inputs.data(), inputs.size(), network.get_activation_type());
        const TensorView input = device_inputs.view(Shape{batch_size}.append(image_shape));

        TabularDataset dataset(batch_size, image_shape, Shape{3});
        Loss loss(&network, &dataset);
        loss.set_error(Loss::Error::MeanSquaredError);
        optional<TrainingContext> run;
        run.emplace(batch_size, loss);
        ASSERT_EQ(run->forward.get_first_trainable_layer(), 3);

        VectorR outputs;
        EXPECT_EQ(folds_during([&] { outputs = training_outputs(network, input, run->forward, 4); }), 2);
        EXPECT_LT(difference(frozen_training_outputs(type, model, input), outputs), tolerance);

        // The model with the statistics of `phase`, written through the handle.
        const auto write_states = [&](float phase)
        {
            const Model written{model.parameters, batch_norm_states(network, phase)};
            const DeviceStream stream = device::get_compute_stream();
            device::copy_async(network.get_states_data(), written.states.data(),
                               written.states.size() * Index(sizeof(float)), device::CopyKind::HostToDevice, stream);
            device::synchronize(stream);
            return written;
        };

        const VectorR first = outputs;
        const Model second = write_states(2.0f);
        run.emplace(batch_size, loss);
        EXPECT_EQ(folds_during([&] { outputs = training_outputs(network, input, run->forward, 3); }), 2);
        const VectorR second_expected = frozen_training_outputs(type, second, input);
        EXPECT_GT(difference(second_expected, first), 1.0e-2f);
        EXPECT_LT(difference(second_expected, outputs), tolerance);

        const Model third = write_states(4.0f);
        ForwardPropagation inference(batch_size, &network, ForwardPropagationMode::Inference);
        EXPECT_EQ(folds_during([&]
        {
            network.forward_propagate({input}, inference, ForwardPropagationMode::Inference);
            outputs = training_outputs(network, input, run->forward, 2);
        }), 2);
        const VectorR third_expected = frozen_training_outputs(type, third, input);
        EXPECT_GT(difference(third_expected, second_expected), 1.0e-2f);
        EXPECT_LT(difference(third_expected, outputs), tolerance);

        const Model fourth{1.5f * model.parameters, third.states};
        network.set_parameters(fourth.parameters);
        EXPECT_EQ(folds_during([&] { outputs = training_outputs(network, input, run->forward, 2); }), 2);
        const VectorR fourth_expected = frozen_training_outputs(type, fourth, input);
        EXPECT_GT(difference(fourth_expected, third_expected), 1.0e-2f);
        EXPECT_LT(difference(fourth_expected, outputs), tolerance);
    }
}

// A pass of a training context that trains the block moves the block's
// running statistics and leaves its fold stale, also for a context begun
// before it that holds the block frozen ahead of its first trainable layer.
// That context's next pass folds the block again, and only the block, and
// gives what a network holding the trained statistics gives.
TEST_F(FoldedInferenceVersionTest, FrozenConvolutionsFoldWhatAnotherContextTrained)
{
    if (!device::has_cuda_device()) GTEST_SKIP();

    const Model model = host_model();
    VectorR inputs = image_inputs();

    for (const Type type : device_types())
    {
        SCOPED_TRACE(type == Type::BF16 ? "bf16" : "fp32");

        Network network;
        build(network, Device::CUDA, type, model);
        freeze_convolutions(network);
        const opennn_test::DeviceBlock device_inputs(inputs.data(), inputs.size(), network.get_activation_type());
        const TensorView input = device_inputs.view(Shape{batch_size}.append(image_shape));

        TabularDataset dataset(batch_size, image_shape, Shape{3});
        Loss loss(&network, &dataset);
        loss.set_error(Loss::Error::MeanSquaredError);

        // `unfrozen` trains the block, which `frozen` holds frozen. It is made
        // first, so that nothing but its training pass can touch the folds
        // `frozen` makes.
        Layer& block = *network.get_layer(1);
        block.set_is_trainable(true);
        TrainingContext unfrozen(batch_size, loss);
        ASSERT_EQ(unfrozen.forward.get_first_trainable_layer(), 1);
        block.set_is_trainable(false);
        TrainingContext frozen(batch_size, loss);
        ASSERT_EQ(frozen.forward.get_first_trainable_layer(), 3);

        const VectorR before = training_outputs(network, input, frozen.forward, 1);
        block.set_is_trainable(true);
        network.forward_propagate({input}, unfrozen.forward, ForwardPropagationMode::Training);
        block.set_is_trainable(false);

        VectorR after;
        EXPECT_EQ(folds_during([&] { after = training_outputs(network, input, frozen.forward, 1); }), 1);
        const VectorR expected = frozen_training_outputs(type, device_model(network), input);
        EXPECT_GT(difference(expected, before), 1.0e-2f);
        EXPECT_LT(difference(expected, after), type == Type::BF16 ? 1.0e-3f : 1.0e-5f);
    }
}

// A propagation made outside a training run, in the default training mode,
// holds every fold to the network's versions, also the folds of convolutions
// frozen ahead of the first trainable layer: inference on it follows a write
// through a retained states handle once the write is marked.
TEST_F(FoldedInferenceVersionTest, InferenceOutsideATrainingRunFollowsWritesToFrozenStatistics)
{
    if (!device::has_cuda_device()) GTEST_SKIP();

    const Model model = host_model();
    VectorR inputs = image_inputs();

    for (const Type type : device_types())
    {
        SCOPED_TRACE(type == Type::BF16 ? "bf16" : "fp32");

        Network network;
        build(network, Device::CUDA, type, model);
        freeze_convolutions(network);
        const opennn_test::DeviceBlock device_inputs(inputs.data(), inputs.size(), network.get_activation_type());
        const TensorView input = device_inputs.view(Shape{batch_size}.append(image_shape));

        ForwardPropagation propagation(batch_size, &network);
        ASSERT_EQ(propagation.get_first_trainable_layer(), 3);
        network.calculate_outputs_resident({input}, propagation, true);
        float* const states = network.get_states_data();
        const VectorR before = to_host(network.calculate_outputs_resident({input}, propagation, false));

        const Model written{model.parameters, batch_norm_states(network, 3.0f)};
        const DeviceStream stream = device::get_compute_stream();
        device::copy_async(states, written.states.data(), written.states.size() * Index(sizeof(float)),
                           device::CopyKind::HostToDevice, stream);
        device::synchronize(stream);
        network.mark_states_changed();
        const VectorR after = to_host(network.calculate_outputs_resident({input}, propagation, false));

        Network reference;
        build(reference, Device::CUDA, type, written);
        const VectorR expected = eager_outputs(reference, input);

        EXPECT_GT(difference(expected, before), 1.0e-2f);
        EXPECT_LT(difference(expected, after), type == Type::BF16 ? 1.0e-3f : 1.0e-5f);
    }
}

// Two epochs of eager Adam on the dataset's batches, in order.
static TrainingResult train_two_epochs(Network& network, TabularDataset& dataset)
{
    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);
    Adam adam(&loss);
    adam.set_batch_size(batch_size);
    adam.set_maximum_epochs(2);
    adam.set_display(false);
    adam.set_shuffle(false);
    adam.set_restore_best(false);
    adam.set_cuda_graph(false);
    return adam.train();
}

// Frozen ahead of the trainable head, the convolutions fold once a training
// run, at its first step, though every step moves the network's versions.
// Parameters and statistics set between two runs are what the steps of the
// next one fold: its errors are those of a network built with them.
TEST_F(FoldedInferenceVersionTest, FrozenConvolutionsFoldOnceATrainingRun)
{
    if (!device::has_cuda_device()) GTEST_SKIP();

    const Model model = host_model();
    Configuration::instance().set(Device::CUDA, Type::FP32);

    // Six training batches.
    TabularDataset dataset(24, image_shape, Shape{3});
    set_seed(29);
    dataset.set_data_random();
    dataset.set_variable_scalers("None");
    dataset.set_sample_roles(SampleRole::Training);

    Network network;
    build(network, Device::CUDA, Type::FP32, model);
    freeze_convolutions(network);
    const long first_run_folds = folds_during([&] { train_two_epochs(network, dataset); });

    const Model written{1.5f * VectorR(as_const(network).get_parameters_map()), batch_norm_states(network, 2.0f)};
    network.set_parameters(written.parameters);
    network.set_states(written.states);
    TrainingResult trained;
    const long second_run_folds = folds_during([&] { trained = train_two_epochs(network, dataset); });

    const auto trained_from = [&](const Model& start)
    {
        Network fresh;
        build(fresh, Device::CUDA, Type::FP32, start);
        freeze_convolutions(fresh);
        return train_two_epochs(fresh, dataset);
    };
    const TrainingResult expected = trained_from(written);
    const TrainingResult with_old_states = trained_from({written.parameters, model.states});

    ASSERT_EQ(trained.get_epochs_number(), expected.get_epochs_number());
    for (Index epoch = 0; epoch < expected.get_epochs_number(); ++epoch)
    {
        const float tolerance = 1.0e-3f * max(1.0f, abs(expected.training_error_history(epoch)));
        EXPECT_NEAR(trained.training_error_history(epoch), expected.training_error_history(epoch), tolerance)
            << "epoch " << epoch;
        EXPECT_GT(abs(with_old_states.training_error_history(epoch) - expected.training_error_history(epoch)),
                  tolerance) << "epoch " << epoch;
    }

    // Profiling enabled from the environment clears the profiler's counts at
    // every epoch of a training run.
    if (env_flag_enabled("OPENNN_PROFILE")) GTEST_SKIP() << "OPENNN_PROFILE clears the fold counts every epoch.";
    EXPECT_EQ(first_run_folds, 2);
    EXPECT_EQ(second_run_folds, 2);
}

// A callback's set_states() reaches the training steps after it: the
// convolutions frozen ahead of the trainable head fold the statistics written,
// in CUDA-graph training as in eager training, after a post-batch callback that
// writes them and in the epoch after a post-epoch callback that does. The
// write counts invalidations of their folds and the steps count none, so the
// replays go on after the eager step that folds.
TEST_F(FoldedInferenceVersionTest, GraphTrainingOfFrozenConvolutionsFoldsWhatCallbacksWrite)
{
    if (!device::has_cuda_device()) GTEST_SKIP();

    const Model model = host_model();
    const Index epochs = 2;
    const Index batches = 6;

    // Profiling enabled from the environment clears the profiler's counts at
    // every epoch of a training run.
    const bool profiled = env_flag_enabled("OPENNN_PROFILE");

    for (const Type type : device_types())
    {
        SCOPED_TRACE(type == Type::BF16 ? "bf16" : "fp32");
        Configuration::instance().set(Device::CUDA, type);

        TabularDataset dataset(batches * batch_size, image_shape, Shape{3});
        set_seed(29);
        dataset.set_data_random();
        dataset.set_variable_scalers("None");
        dataset.set_sample_roles(SampleRole::Training);

        // The invalidations counted at each batch of the last run that writes
        // after a batch.
        vector<uint64_t> invalidations;

        // Adam for a network holding the host model, its convolutions frozen,
        // whose callbacks write the statistics of phase 2 after the third
        // batch or after the first epoch, when asked.
        const auto train = [&](bool graph, bool after_batch, bool after_epoch)
        {
            Network network;
            build(network, Device::CUDA, type, model);
            freeze_convolutions(network);
            const VectorR written = batch_norm_states(network, 2.0f);

            Loss loss(&network, &dataset);
            loss.set_error(Loss::Error::MeanSquaredError);
            Adam adam(&loss);
            adam.set_batch_size(batch_size);
            adam.set_maximum_epochs(epochs);
            adam.set_display(false);
            adam.set_shuffle(false);
            adam.set_restore_best(false);
            adam.set_cuda_graph(graph);
            if (after_batch)
            {
                invalidations.clear();
                adam.post_batch_callback = [&](Network* trained)
                {
                    invalidations.push_back(ForwardPropagation::get_cache_invalidations());
                    if (invalidations.size() == 3) trained->set_states(written);
                };
            }
            if (after_epoch)
                adam.post_epoch_callback = [&](Index epoch, float, float, Network* trained)
                {
                    if (epoch == 0) trained->set_states(written);
                };

            const TrainingResult result = adam.train();
            if (graph) EXPECT_FALSE(adam.get_cuda_graph_capture_failed());
            return result;
        };

        // CUDA-graph training that writes once replays the captured graph of
        // every step but the one after the write.
        const auto train_with_graphs = [&](bool after_batch, bool after_epoch)
        {
            TrainingResult result;
            const long replays = calls_during("step:graph_launch",
                                              [&] { result = train(true, after_batch, after_epoch); });
            if (!profiled) EXPECT_EQ(replays, epochs * batches - 1);
            return result;
        };

        const TrainingResult unwritten = train(false, false, false);
        const float tolerance = type == Type::BF16 ? 1.0e-2f : 1.0e-3f;

        // Graph training gives the errors of eager training, which the write
        // changes from the epoch `changed` on, by far more than the two differ.
        const auto expect_follows = [&](const TrainingResult& eager, const TrainingResult& graph, Index changed)
        {
            ASSERT_EQ(eager.get_epochs_number(), unwritten.get_epochs_number());
            ASSERT_EQ(graph.get_epochs_number(), eager.get_epochs_number());
            for (Index epoch = 0; epoch < eager.get_epochs_number(); ++epoch)
            {
                const float error = eager.training_error_history(epoch);
                const float deviation = abs(graph.training_error_history(epoch) - error);
                EXPECT_LT(deviation, tolerance * max(1.0f, abs(error))) << "epoch " << epoch;
                if (epoch >= changed)
                    EXPECT_LT(deviation, 0.1f * abs(error - unwritten.training_error_history(epoch)))
                        << "epoch " << epoch;
            }
        };

        {
            SCOPED_TRACE("after the third batch");
            const TrainingResult eager = train(false, true, false);
            const TrainingResult graph = train_with_graphs(true, false);
            expect_follows(eager, graph, 0);

            ASSERT_EQ(invalidations.size(), size_t(epochs * batches));
            for (size_t batch = 1; batch < invalidations.size(); ++batch)
                EXPECT_EQ(invalidations[batch] > invalidations[batch - 1], batch == 3) << "batch " << batch;
        }

        SCOPED_TRACE("after the first epoch");
        const TrainingResult eager = train(false, false, true);
        const TrainingResult graph = train_with_graphs(false, true);
        expect_follows(eager, graph, 1);
    }

    if (profiled) GTEST_SKIP() << "OPENNN_PROFILE clears the replay counts every epoch.";
}

#endif

#endif
