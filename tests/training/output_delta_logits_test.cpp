// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"
#include "tests/common/numerical_derivatives.h"
#include "tests/common/device_test_helpers.h"

#include <cmath>
#include <limits>
#include <utility>

#include "opennn/core/configuration.h"
#include "opennn/core/device_backend.h"
#include "opennn/dataset/batch.h"
#include "opennn/dataset/tabular_dataset.h"
#include "opennn/network/layers/activation_layer.h"
#include "opennn/network/layers/clamping_layer.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/network/network.h"
#include "opennn/training/error_functions.h"
#include "opennn/training/loss.h"
#include "opennn/training/training_context.h"

using namespace opennn;

namespace
{

struct RestoreConfiguration
{
    EffectiveConfig previous = Configuration::instance().resolve();
    ~RestoreConfiguration() { Configuration::instance().set(previous.device, previous.training_type); }
};

}

constexpr Index samples_number = 6;
constexpr Index inputs_number = 4;
constexpr Index hidden_number = 5;

// Inputs in [-1, 1]. Several targets are one-hot in turn and a single one is 1 for a
// third of the samples, so the weighted squared error weighs the classes differently.
// Neither ever equals a sigmoid or softmax output, which keeps every residual off the
// kinks of the absolute and Minkowski errors.
static void fill_dataset(TabularDataset& dataset, Index targets_number)
{
    MatrixR data = MatrixR::Zero(samples_number, inputs_number + targets_number);
    for (Index row = 0; row < samples_number; ++row)
    {
        for (Index column = 0; column < inputs_number; ++column)
            data(row, column) = std::sin(float(1 + row * inputs_number + column));
        if (targets_number == 1)
            data(row, inputs_number) = row % 3 == 0 ? 1.0f : 0.0f;
        else
            data(row, inputs_number + row % targets_number) = 1.0f;
    }
    dataset.set_data(data);
    dataset.set_sample_roles("Training");
}

// A Tanh layer before the head: one Sigmoid output, or a Softmax over several, fused
// into the Dense or in an Activation layer of its own.
static void build_network(Network& network, Index targets_number, bool softmax_layer = false)
{
    network.add_layer(make_unique<opennn::Dense>(Shape{inputs_number}, Shape{hidden_number}, "Tanh"));
    const string head = targets_number == 1 ? "Sigmoid" : softmax_layer ? "Identity" : "Softmax";
    network.add_layer(make_unique<opennn::Dense>(Shape{hidden_number}, Shape{targets_number}, head));
    if (softmax_layer)
        network.add_layer(make_unique<Activation>(Shape{targets_number}, "Softmax"));
    network.compile();
}

// Only the cross-entropies write a Softmax head's delta with respect to its logits; the
// others differentiate its outputs, which then go through the Softmax's Jacobian.
static void expect_softmax_head_gradients(Device device_kind, float tolerance)
{
    RestoreConfiguration restore;
    constexpr Index targets_number = 3;
    TabularDataset dataset(samples_number, {inputs_number}, {targets_number});
    fill_dataset(dataset, targets_number);

    using enum Loss::Error;
    for (const bool softmax_layer : {false, true})
        for (const Loss::Error error : {MeanSquaredError, MeanAbsoluteError, NormalizedSquaredError,
                                        WeightedSquaredError, MinkowskiError, CrossEntropy,
                                        WeightedCrossEntropy})
        {
            Configuration::instance().set(Device::CPU, Type::FP32);
            Network reference;
            build_network(reference, targets_number, softmax_layer);
            reference.set_parameters_random();
            const VectorR parameters = reference.get_parameters_map();
            Loss reference_loss(&reference, &dataset);
            reference_loss.set_error(error);
            SCOPED_TRACE(reference_loss.get_name() + (softmax_layer ? ", Activation head" : ", Dense head"));
            reference_loss.set_normalization_coefficient();
            const VectorR numerical_gradient = calculate_numerical_gradient(reference_loss);

            Configuration::instance().set(device_kind, Type::FP32);
            Network network;
            build_network(network, targets_number, softmax_layer);
            network.set_parameters(parameters);
            Loss loss(&network, &dataset);
            loss.set_error(error);
            loss.set_normalization_coefficient();
            const VectorR gradient = calculate_gradient(loss);

            ASSERT_EQ(gradient.size(), numerical_gradient.size());
            EXPECT_LT((gradient - numerical_gradient).array().abs().maxCoeff(), tolerance);
        }
}

// The gradient as training takes it: the context captures the logits of a sigmoid head
// under the cross-entropy, which the loss then differentiates.
static VectorR captured_logits_gradient(Loss& loss, Dataset& dataset)
{
    Network& network = *loss.get_network();
    Batch batch(samples_number, &dataset, network.get_config());
    batch.fill(dataset.get_sample_indices("Training"), dataset.get_feature_selection());
#ifdef OPENNN_HAS_CUDA
    if (network.is_gpu())
    {
        batch.upload_to_device_batch_async(batch, device::get_compute_stream());
        batch.wait_h2d_on_compute_stream();
    }
#endif
    TrainingContext context(samples_number, loss);
    EXPECT_FALSE(context.forward.binary_logits.empty());
    network.forward_propagate(batch.get_inputs(), context.forward, ForwardPropagationMode::Training);
    loss.back_propagate(batch, context.forward, context.backward);
    context.backward.gradient.migrate_to(Device::CPU);
    return context.backward.gradient.as_vector();
}

// The binary cross-entropy differentiates the logits when training captured them and the
// probabilities otherwise: both gradients are the central differences'.
static void expect_sigmoid_head_cross_entropy_gradients(Device device_kind, float tolerance)
{
    RestoreConfiguration restore;
    TabularDataset dataset(samples_number, {inputs_number}, {1});
    fill_dataset(dataset, 1);

    Configuration::instance().set(Device::CPU, Type::FP32);
    Network reference;
    build_network(reference, 1);
    reference.set_parameters_random();
    const VectorR parameters = reference.get_parameters_map();
    Loss reference_loss(&reference, &dataset);
    reference_loss.set_error(Loss::Error::CrossEntropy);
    const VectorR numerical_gradient = calculate_numerical_gradient(reference_loss);

    Configuration::instance().set(device_kind, Type::FP32);
    Network network;
    build_network(network, 1);
    network.set_parameters(parameters);
    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::CrossEntropy);

    const VectorR probability_gradient = calculate_gradient(loss);
    const VectorR logit_gradient = captured_logits_gradient(loss, dataset);

    ASSERT_EQ(probability_gradient.size(), numerical_gradient.size());
    ASSERT_EQ(logit_gradient.size(), numerical_gradient.size());
    EXPECT_LT((probability_gradient - numerical_gradient).array().abs().maxCoeff(), tolerance);
    EXPECT_LT((logit_gradient - numerical_gradient).array().abs().maxCoeff(), tolerance);
}

TEST(OutputDeltaLogits, SoftmaxHeadGradientMatchesNumericalUnderEachError)
{
    expect_softmax_head_gradients(Device::CPU, 1.0e-3f);
}

TEST(OutputDeltaLogits, SigmoidHeadCrossEntropyGradientWithAndWithoutLogits)
{
    expect_sigmoid_head_cross_entropy_gradients(Device::CPU, 1.0e-3f);
}

#ifdef OPENNN_HAS_CUDA

using opennn_test::DeviceBlock;

static float relative_difference(const VectorR& reference, const VectorR& other)
{
    return (reference - other).array().abs().maxCoeff() / max(1.0f, reference.array().abs().maxCoeff());
}

TEST(OutputDeltaLogits, SoftmaxHeadGradientMatchesNumericalUnderEachErrorCUDA)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    expect_softmax_head_gradients(Device::CUDA, 2.0e-3f);
}

TEST(OutputDeltaLogits, SigmoidHeadCrossEntropyGradientWithAndWithoutLogitsCUDA)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    expect_sigmoid_head_cross_entropy_gradients(Device::CUDA, 2.0e-3f);
}

// A trainable Clamping ends a BF16 network: the loss reads a BF16 output and writes a BF16
// delta, and each residual error's gradient matches the CPU FP32 one. Outputs and deltas of
// different dtypes are ResidualGradientsWriteTheDeltaDtypeCUDA's.
TEST(OutputDeltaLogits, ResidualGradientsMatchFp32InABf16NetworkCUDA)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    if (device::cuda_compute_capability() < 80) GTEST_SKIP() << "BF16 needs compute capability 8.0.";

    RestoreConfiguration restore;
    TabularDataset dataset(samples_number, {inputs_number}, {1});
    fill_dataset(dataset, 1);

    const auto build = [](Network& network)
    {
        network.add_layer(make_unique<opennn::Dense>(Shape{inputs_number}, Shape{1}, "Sigmoid"));
        network.add_layer(make_unique<Clamping>(Shape{1}, Clamping::ClampingMethod::NoClamping));
        network.compile();
        network.get_layer(1)->set_is_trainable(true);
    };

    using enum Loss::Error;
    const vector<Loss::Error> errors = {MeanAbsoluteError, MinkowskiError, WeightedSquaredError};

    Configuration::instance().set(Device::CPU, Type::FP32);
    Network reference;
    build(reference);
    reference.set_parameters_random();
    const VectorR parameters = reference.get_parameters_map();
    vector<VectorR> expected;
    for (const Loss::Error error : errors)
    {
        Loss loss(&reference, &dataset);
        loss.set_error(error);
        loss.set_normalization_coefficient();
        expected.push_back(calculate_gradient(loss));
    }

    Configuration::instance().set(Device::CUDA, Type::BF16);
    Network network;
    build(network);
    network.set_parameters(parameters);
    for (size_t i = 0; i < errors.size(); ++i)
    {
        Loss loss(&network, &dataset);
        loss.set_error(errors[i]);
        loss.set_normalization_coefficient();
        SCOPED_TRACE(loss.get_name());
        const VectorR gradient = calculate_gradient(loss);
        ASSERT_EQ(gradient.size(), expected[i].size());
        EXPECT_LT(relative_difference(expected[i], gradient), 3.0e-2f);
    }
}

static void expect_values(const vector<float>& actual, const vector<float>& expected, const string& what)
{
    ASSERT_EQ(actual.size(), expected.size()) << what;
    for (size_t i = 0; i < actual.size(); ++i)
        EXPECT_NEAR(actual[i], expected[i], 1.0e-6f + 8.0e-3f * std::abs(expected[i])) << what << " at " << i;
}

// The absolute, Minkowski and weighted squared error gradients read the outputs in their
// dtype and write the deltas in theirs, whichever of FP32 and BF16 each one is.
TEST(OutputDeltaLogits, ResidualGradientsWriteTheDeltaDtypeCUDA)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    if (device::cuda_compute_capability() < 80) GTEST_SKIP() << "BF16 needs compute capability 8.0.";

    // Outputs exact in BF16; the targets are FP32 always.
    const vector<float> outputs = {0.25f, 0.75f, 0.5f, 0.125f, 0.875f, 0.375f};
    const vector<float> targets = {0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 0.0f};
    const Shape shape{3, 2};
    constexpr float power = 1.5f;
    constexpr float positive_weight = 2.0f;
    constexpr float negative_weight = 0.5f;
    constexpr float coefficient = 0.25f;

    // The mean absolute error averages over every value, the Minkowski error over the samples.
    vector<float> absolute;
    vector<float> minkowski;
    vector<float> weighted;
    for (size_t i = 0; i < outputs.size(); ++i)
    {
        const float difference = outputs[i] - targets[i];
        const float sign = difference > 0.0f ? 1.0f : -1.0f;
        absolute.push_back(sign / float(outputs.size()));
        minkowski.push_back(sign * std::pow(std::abs(difference), power - 1.0f) / float(shape[0]));
        weighted.push_back((targets[i] >= 0.5f ? positive_weight : negative_weight) * difference * coefficient);
    }

    const DeviceBlock target(targets);
    for (const pair<Type, Type>& types : {pair{Type::FP32, Type::BF16}, pair{Type::BF16, Type::FP32},
                                          pair{Type::BF16, Type::BF16}})
    {
        const Type delta_type = types.second;
        SCOPED_TRACE(string(types.first == Type::BF16 ? "bf16" : "fp32") + " outputs, "
                     + (delta_type == Type::BF16 ? "bf16" : "fp32") + " deltas");
        const DeviceBlock output(outputs, types.first);
        const auto deltas = [&](const auto& write)
        {
            const DeviceBlock delta(Index(outputs.size()), delta_type, numeric_limits<float>::quiet_NaN());
            write(output.view(shape), target.view(shape), delta.view(shape));
            return delta.download();
        };

        expect_values(deltas([](const TensorView& o, const TensorView& t, const TensorView& d)
                             { mean_absolute_error_gradient(o, t, d); }),
                      absolute, "mean absolute error");
        expect_values(deltas([&](const TensorView& o, const TensorView& t, const TensorView& d)
                             { minkowski_error_gradient(o, t, power, d); }),
                      minkowski, "Minkowski error");
        expect_values(deltas([&](const TensorView& o, const TensorView& t, const TensorView& d)
                             { weighted_squared_error_gradient(o, t, positive_weight, negative_weight, coefficient, d); }),
                      weighted, "weighted squared error");
    }
}

#endif
