// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"
#include <utility>

#include "opennn/core/tensor_types.h"
#include "opennn/core/tensor_operations.h"
#include "opennn/network/layers/dropout.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/network/network.h"
#include "opennn/core/random_utilities.h"
#include "opennn/core/configuration.h"
#include "opennn/core/device_backend.h"

using namespace opennn;

TEST(DropoutTest, ActiveFlagReflectsRate)
{
    Dropout dropout;

    EXPECT_FALSE(dropout.active());

    dropout.set_rate(0.5f);
    EXPECT_TRUE(dropout.active());

    dropout.set_rate(0.0f);
    EXPECT_FALSE(dropout.active());
}

TEST(DropoutTest, SetRateRejectsOutOfRange)
{
    Dropout dropout;

    EXPECT_THROW(dropout.set_rate(-0.1f), exception);
    EXPECT_THROW(dropout.set_rate(1.0f), exception);
    EXPECT_THROW(dropout.set_rate(1.5f), exception);

    EXPECT_NO_THROW(dropout.set_rate(0.999f));
}

TEST(DropoutForwardTest, ZeroRateIsIdentity)
{
    VectorR values(5);
    values << 1.0f, -2.0f, 3.5f, 0.25f, -0.75f;
    const VectorR original = values;

    TensorView output(values.data(), { Index(values.size()) });
    TensorView mask;

    dropout_forward(output, mask, 0.0f);

    for (Index i = 0; i < values.size(); ++i)
        EXPECT_FLOAT_EQ(values[i], original[i]);

    EXPECT_TRUE(mask.empty());
}

TEST(DropoutForwardTest, MaskValuesAreBinary)
{
    set_seed(123u);

    const Index element_count = 4096;
    const float rate = 0.5f;
    const float keep_scale = 1.0f / (1.0f - rate);

    VectorR values(element_count);
    values.setConstant(1.0f);
    TensorView output(values.data(), { element_count });
    vector<uint8_t> mask_storage(static_cast<size_t>(element_count));
    TensorView mask(mask_storage.data(), {element_count}, Type::INT8);

    dropout_forward(output, mask, rate);

    const uint8_t* mask_values = mask.as<uint8_t>();

    for (Index i = 0; i < element_count; ++i)
    {
        EXPECT_TRUE(mask_values[i] == 0 || mask_values[i] == 1);

        if (mask_values[i] == 0)
            EXPECT_FLOAT_EQ(values[i], 0.0f);
        else
            EXPECT_FLOAT_EQ(values[i], keep_scale);
    }
}

TEST(DropoutForwardTest, InvertedScalingPreservesMeanApproximately)
{
    set_seed(7u);

    const Index element_count = 100000;
    const float rate = 0.3f;
    const float input_value = 2.0f;

    VectorR values(element_count);
    values.setConstant(input_value);
    TensorView output(values.data(), { element_count });
    vector<uint8_t> mask_storage(static_cast<size_t>(element_count));
    TensorView mask(mask_storage.data(), {element_count}, Type::INT8);

    dropout_forward(output, mask, rate);

    double sum = 0.0;
    for (Index i = 0; i < element_count; ++i)
        sum += values[i];

    const float output_mean = float(sum / double(element_count));

    EXPECT_NEAR(output_mean, input_value, 0.05f);
}

TEST(DropoutForwardTest, DroppedFractionMatchesRate)
{
    set_seed(42u);

    const Index element_count = 100000;
    const float rate = 0.4f;

    VectorR values(element_count);
    values.setConstant(1.0f);
    TensorView output(values.data(), { element_count });
    vector<uint8_t> mask_storage(static_cast<size_t>(element_count));
    TensorView mask(mask_storage.data(), {element_count}, Type::INT8);

    dropout_forward(output, mask, rate);

    const uint8_t* mask_values = mask.as<uint8_t>();

    Index dropped = 0;
    for (Index i = 0; i < element_count; ++i)
        if (mask_values[i] == 0) ++dropped;

    const float dropped_fraction = float(dropped) / float(element_count);

    EXPECT_NEAR(dropped_fraction, rate, 0.02f);
}

// Out of place, the forward draws the mask the in-place one draws from the same
// seed, writes what the in-place one leaves behind, and keeps its input.
TEST(DropoutForwardTest, OutOfPlaceMatchesCopyThenInPlace)
{
    const Index element_count = 4096;
    const float rate = 0.3f;

    VectorR input(element_count);
    for (Index i = 0; i < element_count; ++i)
        input[i] = float(i % 13) - 6.25f;
    const VectorR original = input;

    VectorR in_place = input;
    vector<uint8_t> in_place_mask(static_cast<size_t>(element_count));
    TensorView in_place_view(in_place.data(), {element_count});
    TensorView in_place_mask_view(in_place_mask.data(), {element_count}, Type::INT8);
    set_seed(17u);
    dropout_forward(in_place_view, in_place_mask_view, rate);

    VectorR output(element_count);
    vector<uint8_t> mask(static_cast<size_t>(element_count));
    TensorView output_view(output.data(), {element_count});
    TensorView mask_view(mask.data(), {element_count}, Type::INT8);
    set_seed(17u);
    dropout_forward(TensorView(input.data(), {element_count}), output_view, mask_view, rate);

    EXPECT_EQ(mask, in_place_mask);
    EXPECT_EQ(input, original);
    for (Index i = 0; i < element_count; ++i)
        EXPECT_EQ(output[i], in_place[i]);
}

TEST(DropoutForwardTest, OutOfPlaceZeroRateCopies)
{
    VectorR input(4);
    input << 1.0f, -2.0f, 3.5f, 0.25f;
    VectorR output = VectorR::Zero(4);
    TensorView output_view(output.data(), {4});
    TensorView mask;

    dropout_forward(TensorView(input.data(), {4}), output_view, mask, 0.0f);

    EXPECT_EQ(output, input);
}

TEST(DropoutBackwardTest, AppliesSameMaskAsForward)
{
    set_seed(11u);

    const Index element_count = 256;
    const float rate = 0.5f;

    VectorR values(element_count);
    values.setConstant(1.0f);
    TensorView output(values.data(), { element_count });
    vector<uint8_t> mask_storage(static_cast<size_t>(element_count));
    TensorView mask(mask_storage.data(), {element_count}, Type::INT8);

    dropout_forward(output, mask, rate);

    vector<uint8_t> mask_snapshot(static_cast<size_t>(element_count));
    for (Index i = 0; i < element_count; ++i)
        mask_snapshot[size_t(i)] = mask.as<uint8_t>()[i];

    VectorR delta(element_count);
    for (Index i = 0; i < element_count; ++i)
        delta[i] = 3.0f;

    TensorView delta_view(delta.data(), { element_count });
    dropout_backward(delta_view, mask, rate);

    const float keep_scale = 1.0f / (1.0f - rate);
    for (Index i = 0; i < element_count; ++i)
        EXPECT_FLOAT_EQ(delta[i], mask_snapshot[size_t(i)] ? 3.0f * keep_scale : 0.0f);
}

TEST(DropoutBackwardTest, ZeroRateLeavesDeltaUnchanged)
{
    VectorR delta(4);
    delta << 1.0f, 2.0f, 3.0f, 4.0f;
    const VectorR original = delta;

    TensorView delta_view(delta.data(), { Index(delta.size()) });
    TensorView mask;

    dropout_backward(delta_view, mask, 0.0f);

    for (Index i = 0; i < delta.size(); ++i)
        EXPECT_FLOAT_EQ(delta[i], original[i]);
}

TEST(DropoutLayerTest, InferencePassIsIdentityWithDropout)
{
    const Index batch_size = 8;
    const Index inputs_number = 6;
    const Index outputs_number = 5;

    Network dropout_network;
    auto dense_with_dropout = make_unique<opennn::Dense>(Shape{inputs_number}, Shape{outputs_number}, "Identity");
    dense_with_dropout->set_dropout_rate(0.5f);
    dropout_network.add_layer(std::move(dense_with_dropout));
    dropout_network.compile();

    Network reference_network;
    reference_network.add_layer(make_unique<opennn::Dense>(Shape{inputs_number}, Shape{outputs_number}, "Identity"));
    reference_network.compile();

    set_seed(99u);
    dropout_network.set_parameters_random();

    const Index parameters_size = dropout_network.get_parameters_buffer_size();
    ASSERT_EQ(parameters_size, reference_network.get_parameters_buffer_size());

    const VectorR parameters = dropout_network.get_parameters_map();

    reference_network.set_parameters(parameters);

    MatrixR input(batch_size, inputs_number);
    set_random_uniform(input, -1.0f, 1.0f);

    const MatrixR dropout_output = dropout_network.calculate_outputs(input);
    const MatrixR reference_output = reference_network.calculate_outputs(input);

    ASSERT_EQ(dropout_output.rows(), reference_output.rows());
    ASSERT_EQ(dropout_output.cols(), reference_output.cols());

    for (Index r = 0; r < dropout_output.rows(); ++r)
        for (Index c = 0; c < dropout_output.cols(); ++c)
            EXPECT_NEAR(dropout_output(r, c), reference_output(r, c), 1e-5f);
}

TEST(DropoutLayerTest, TrainingPassDiffersFromInference)
{
    const Index batch_size = 32;
    const Index inputs_number = 8;
    const Index outputs_number = 8;

    Network network;
    auto dense = make_unique<opennn::Dense>(Shape{inputs_number}, Shape{outputs_number}, "Identity");
    dense->set_dropout_rate(0.5f);
    network.add_layer(std::move(dense));
    network.compile();

    set_seed(5u);
    network.set_parameters_random();

    MatrixR input(batch_size, inputs_number);
    input.setConstant(type(1.0));

    ForwardPropagation training_propagation(batch_size, &network);
    const auto training_mask = ranges::find_if(
        training_propagation.slots[0],
        [](const TensorView& slot) { return slot.is_int8() && !slot.empty(); });
    ASSERT_NE(training_mask, training_propagation.slots[0].end());
    ASSERT_EQ(training_mask->size(), batch_size * outputs_number);
    ASSERT_FALSE(training_mask->is_cuda());

    ForwardPropagation second_propagation(batch_size, &network);
    const auto second_mask = ranges::find_if(
        second_propagation.slots[0],
        [](const TensorView& slot) { return slot.is_int8() && !slot.empty(); });
    ASSERT_NE(second_mask, second_propagation.slots[0].end());
    EXPECT_NE(training_mask->get_data(), second_mask->get_data());

    vector<TensorView> training_views = { TensorView(input.data(), {batch_size, inputs_number}) };
    network.forward_propagate(training_views, training_propagation, ForwardPropagationMode::Training);

    const TensorView training_output = training_propagation.get_outputs();

    Index zero_count = 0;
    for (Index i = 0; i < training_output.size(); ++i)
        if (training_output.as<type>()[i] == 0.0f) ++zero_count;

    EXPECT_GT(zero_count, 0);
    EXPECT_LT(zero_count, training_output.size());
}


#ifdef OPENNN_HAS_CUDA

namespace
{

constexpr Index graph_elements = 8192;
constexpr float graph_rate = 0.5f;

vector<uint8_t> read_device_mask(const Buffer& mask)
{
    vector<uint8_t> host(size_t(graph_elements), uint8_t(0));
    device::copy_async(host.data(), mask.data(), Index(host.size()),
                       device::CopyKind::DeviceToHost,
                       device::get_compute_stream());
    device::synchronize(device::get_compute_stream());
    return host;
}

Index differing(const vector<uint8_t>& a, const vector<uint8_t>& b)
{
    Index n = 0;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i] != b[i]) ++n;
    return n;
}

}

// Two draws in a row have to differ, or the graph test below would pass for
// the wrong reason.
TEST(DropoutDeviceTest, ConsecutiveCallsDrawDifferentMasks)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";

    Configuration::instance().set(Device::CUDA, Type::FP32);

    Buffer values(Device::CUDA);
    Buffer mask(Device::CUDA);
    values.resize_bytes(graph_elements * Index(sizeof(float)), Device::CUDA);
    mask.resize_bytes(graph_elements, Device::CUDA);

    TensorView values_view(values.data(), Shape{graph_elements}, Type::FP32, Device::CUDA);
    TensorView mask_view(mask.data(), Shape{graph_elements}, Type::INT8, Device::CUDA);

    dropout_forward(values_view, mask_view, graph_rate);
    const vector<uint8_t> first = read_device_mask(mask);

    dropout_forward(values_view, mask_view, graph_rate);
    const vector<uint8_t> second = read_device_mask(mask);

    EXPECT_GT(differing(first, second), Index(graph_elements / 8))
        << "two consecutive dropout draws produced nearly the same mask";

    Configuration::instance().set(Device::CPU, Type::FP32);
}

// The CUDA draw advances its seed on every call, so the out-of-place result is
// checked against its own mask: what the in-place kernel would have written,
// with the input left as it was.
TEST(DropoutDeviceTest, OutOfPlaceKeepsTheInputAndAppliesItsMask)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";

    Configuration::instance().set(Device::CUDA, Type::FP32);

    vector<float> host_input(static_cast<size_t>(graph_elements));
    for (size_t i = 0; i < host_input.size(); ++i)
        host_input[i] = float(i % 13) - 6.25f;

    const Index bytes = graph_elements * Index(sizeof(float));
    Buffer input(Device::CUDA);
    Buffer output(Device::CUDA);
    Buffer mask(Device::CUDA);
    input.resize_bytes(bytes, Device::CUDA);
    output.resize_bytes(bytes, Device::CUDA);
    mask.resize_bytes(graph_elements, Device::CUDA);

    cudaStream_t compute = device::get_compute_stream();
    device::copy_async(input.data(), host_input.data(), bytes, device::CopyKind::HostToDevice, compute);

    const TensorView input_view(input.data(), Shape{graph_elements}, Type::FP32, Device::CUDA);
    TensorView output_view(output.data(), Shape{graph_elements}, Type::FP32, Device::CUDA);
    TensorView mask_view(mask.data(), Shape{graph_elements}, Type::INT8, Device::CUDA);

    dropout_forward(input_view, output_view, mask_view, graph_rate);

    vector<float> host_after(static_cast<size_t>(graph_elements)), host_output(static_cast<size_t>(graph_elements));
    device::copy_async(host_after.data(), input.data(), bytes, device::CopyKind::DeviceToHost, compute);
    device::copy_async(host_output.data(), output.data(), bytes, device::CopyKind::DeviceToHost, compute);
    device::synchronize(compute);
    const vector<uint8_t> host_mask = read_device_mask(mask);

    const float keep_scale = 1.0f / (1.0f - graph_rate);
    EXPECT_EQ(host_after, host_input);
    for (size_t i = 0; i < host_input.size(); ++i)
    {
        ASSERT_TRUE(host_mask[i] == 0 || host_mask[i] == 1);
        EXPECT_FLOAT_EQ(host_output[i], host_input[i] * float(host_mask[i]) * keep_scale);
    }

    Configuration::instance().set(Device::CPU, Type::FP32);
}

// A captured CUDA graph records the arguments its kernels were launched with,
// so a seed chosen on the host at call time is frozen into the graph and every
// replay redraws the mask it was captured with. Training under graphs would
// then hold one fixed dropout pattern for the whole run -- which is not
// dropout, and shows up only as a quiet loss of regularisation.
TEST(DropoutDeviceTest, GraphReplayDrawsANewMask)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";

    Configuration::instance().set(Device::CUDA, Type::FP32);

    Buffer values(Device::CUDA);
    Buffer mask(Device::CUDA);
    values.resize_bytes(graph_elements * Index(sizeof(float)), Device::CUDA);
    mask.resize_bytes(graph_elements, Device::CUDA);

    TensorView values_view(values.data(), Shape{graph_elements}, Type::FP32, Device::CUDA);
    TensorView mask_view(mask.data(), Shape{graph_elements}, Type::INT8, Device::CUDA);

    cudaStream_t compute = device::get_compute_stream();

    // Warm up outside the capture: a lazy allocation inside one aborts it.
    dropout_forward(values_view, mask_view, graph_rate);
    device::synchronize(compute);

    device::GraphExecHandle exec;
    {
        device::StreamCapture capture(compute);
        dropout_forward(values_view, mask_view, graph_rate);
        capture.end(exec);
    }
    ASSERT_TRUE(exec);

    device::launch_graph(exec, compute);
    device::synchronize(compute);
    const vector<uint8_t> first = read_device_mask(mask);

    device::launch_graph(exec, compute);
    device::synchronize(compute);
    const vector<uint8_t> second = read_device_mask(mask);

    EXPECT_GT(differing(first, second), Index(graph_elements / 8))
        << "replaying the captured graph reproduced the mask it was captured "
           "with, so a training run under CUDA graphs keeps one fixed pattern";

    Configuration::instance().set(Device::CPU, Type::FP32);
}

#endif
