// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"
#include "tests/common/numerical_derivatives.h"
#include "tests/common/test_helpers.h"

#include <utility>

#include "opennn/core/tensor_types.h"
#include "opennn/core/profiler.h"
#include "opennn/network/layers/lstm_layer.h"
#include "opennn/dataset/tabular_dataset.h"
#include "opennn/network/network.h"
#include "opennn/training/loss.h"
#include "opennn/dataset/batch.h"
#include "opennn/network/forward_propagation.h"
#include "opennn/network/back_propagation.h"

#include <cmath>
#include <cstring>
#include <cstdio>
#include <string>

using namespace opennn;
using opennn_test::ScopedEnvironmentVariable;

namespace {

vector<double> reference_constant_outputs(const Index features,
                                          const Index neurons,
                                          const Index time_steps,
                                          const double c,
                                          const bool identity_cell)
{
    vector<double> outputs(time_steps);
    double h = 0.0;
    double cell = 0.0;

    for (Index t = 0; t < time_steps; ++t)
    {
        const double z = c * (1.0 + double(features) + double(neurons) * h);
        const double s = 1.0 / (1.0 + std::exp(-z));
        const double g = identity_cell ? z : std::tanh(z);
        cell = s * cell + s * g;
        const double a = identity_cell ? cell : std::tanh(cell);
        h = s * a;
        outputs[t] = h;
    }

    return outputs;
}

void check_constant_forward(const Index neurons, const string& cell_activation)
{
    const Index samples_number = 2;
    const Index features       = 8;
    const Index time_steps     = 6;
    const type  c              = type(0.02);

    Network network;
    auto layer = make_unique<LSTM>(
        Shape{time_steps, features}, Shape{neurons});
    layer->set_activation_function(cell_activation);
    layer->set_recurrent_activation_function("Sigmoid");
    layer->set_return_sequences(true);
    network.add_layer(std::move(layer));
    network.compile();

    network.get_parameters_map().setConstant(c);

    Tensor3 inputs(samples_number, time_steps, features);
    inputs.setConstant(type(1));

    ForwardPropagation forward_propagation(samples_number, &network);
    vector<TensorView> input_views = {
        TensorView(inputs.data(), {samples_number, time_steps, features})};
    network.forward_propagate(input_views, forward_propagation, ForwardPropagationMode::Inference);

    const TensorView outputs_view = forward_propagation.get_outputs();
    ASSERT_EQ(outputs_view.get_shape().size(), samples_number * time_steps * neurons);

    const vector<double> reference = reference_constant_outputs(
        features, neurons, time_steps, double(c), cell_activation == "Identity");

    const type* outputs = outputs_view.as<type>();
    double max_difference = 0.0;

    for (Index b = 0; b < samples_number; ++b)
        for (Index t = 0; t < time_steps; ++t)
            for (Index h = 0; h < neurons; ++h)
                max_difference = max(max_difference,
                    abs(double(outputs[(b * time_steps + t) * neurons + h])
                             - reference[t]));

    EXPECT_LT(max_difference, 1.0e-4)
        << "H=" << neurons << " cell activation=" << cell_activation;
}

void set_varied_parameters(Network& network)
{
    VectorMap parameters = network.get_parameters_map();

    for (Index i = 0; i < parameters.size(); ++i)
        parameters(i) = 0.05f * sin(0.7f * float(i) + 0.3f);
}

void check_gradient(const Index neurons, const bool return_sequences)
{
    const Index samples_number = 4;
    const Index inputs_number  = 3;
    const Index time_steps     = 3;

    Shape target_shape{neurons};
    if (return_sequences) target_shape = Shape{time_steps, neurons};

    TabularDataset dataset(samples_number, {time_steps, inputs_number}, target_shape);
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    Network network;
    auto layer = make_unique<LSTM>(
        Shape{time_steps, inputs_number}, Shape{neurons});
    layer->set_return_sequences(return_sequences);
    network.add_layer(std::move(layer));
    network.compile();
    set_varied_parameters(network);

    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);

    EXPECT_GE(calculate_numerical_error(loss), 0);

    const VectorR gradient = calculate_gradient(loss);
    const VectorR numerical_gradient = calculate_numerical_gradient(loss);

    EXPECT_LT((gradient - numerical_gradient).array().abs().maxCoeff(), type(1.0e-3))
        << "H=" << neurons << " return_sequences=" << return_sequences;
}

class ScopedProfiler
{
public:
    ScopedProfiler() : was_enabled(profiler::is_enabled())
    {
        profiler::set_enabled(true);
    }

    ~ScopedProfiler()
    {
        profiler::set_enabled(was_enabled);
    }

private:
    bool was_enabled;
};

// With slice rows given, oneDNN trains the batch in slices of that many
// samples, each run forward again in the backward pass.
void check_onednn_gradient_against_scalar(const bool return_sequences,
                                          const Index samples_number = 4,
                                          const char* slice_rows = nullptr)
{
    const Index inputs_number  = 3;
    const Index time_steps     = 3;
    const Index neurons        = 128;

    Shape target_shape{neurons};
    if (return_sequences) target_shape = Shape{time_steps, neurons};

    TabularDataset dataset(samples_number, {time_steps, inputs_number}, target_shape);
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    Network network;
    auto layer = make_unique<LSTM>(
        Shape{time_steps, inputs_number}, Shape{neurons});
    layer->set_return_sequences(return_sequences);
    network.add_layer(std::move(layer));
    network.compile();
    set_varied_parameters(network);

    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);

    ScopedProfiler profile;
    const long forward_calls =
        profiler::stats().call_count("rnn:onednn_forward");
    const long backward_calls =
        profiler::stats().call_count("rnn:onednn_backward");

    VectorR onednn_gradient;
    {
        const ScopedEnvironmentVariable enable_onednn(
            "OPENNN_NO_ONEDNN_LSTM", nullptr);
        const ScopedEnvironmentVariable rows("OPENNN_RNN_ONEDNN_ROWS", slice_rows);
        onednn_gradient = calculate_gradient(loss);
    }

    EXPECT_GT(profiler::stats().call_count("rnn:onednn_forward"),
              forward_calls);
    EXPECT_GT(profiler::stats().call_count("rnn:onednn_backward"),
              backward_calls);

    VectorR scalar_gradient;
    {
        const ScopedEnvironmentVariable disable_onednn(
            "OPENNN_NO_ONEDNN_LSTM", "1");
        scalar_gradient = calculate_gradient(loss);
    }

    EXPECT_LT((onednn_gradient - scalar_gradient).array().abs().maxCoeff(),
              type(1.0e-3))
        << "return_sequences=" << return_sequences
        << " samples=" << samples_number;
}

void check_onednn_inference_cache(const bool return_sequences)
{
    const Index samples_number = 3;
    const Index inputs_number  = 4;
    const Index time_steps     = 5;
    const Index neurons        = 128;

    Network network;
    auto layer = make_unique<LSTM>(
        Shape{time_steps, inputs_number}, Shape{neurons});
    layer->set_return_sequences(return_sequences);
    network.add_layer(std::move(layer));
    network.compile();
    set_varied_parameters(network);

    Tensor3 inputs(samples_number, time_steps, inputs_number);
    for (Index i = 0; i < inputs.size(); ++i)
        inputs.data()[i] = 0.1f * sin(0.13f * float(i) - 0.2f);

    const vector<TensorView> input_views{
        TensorView(inputs.data(), {samples_number, time_steps, inputs_number})};
    ForwardPropagation first(samples_number, &network,
                             ForwardPropagationMode::Inference);
    ForwardPropagation second(samples_number, &network,
                              ForwardPropagationMode::Inference);

    const auto run = [&](ForwardPropagation& forward_propagation)
    {
        network.forward_propagate(
            input_views, forward_propagation, ForwardPropagationMode::Inference);
        const TensorView output = forward_propagation.get_outputs();
        VectorR snapshot(output.size());
        memcpy(snapshot.data(), output.get_data(),
               size_t(output.byte_size()));
        return snapshot;
    };

    ScopedProfiler profile;
    const long forward_calls =
        profiler::stats().call_count("rnn:onednn_forward");
    const long pack_calls =
        profiler::stats().call_count("rnn:onednn_pack_weights");

    VectorR original;
    VectorR repeated;
    VectorR second_original;
    VectorR updated;
    VectorR second_updated;
    {
        const ScopedEnvironmentVariable enable_onednn(
            "OPENNN_NO_ONEDNN_LSTM", nullptr);

        original = run(first);
        EXPECT_EQ(profiler::stats().call_count("rnn:onednn_forward")
                      - forward_calls, 1);
        EXPECT_EQ(profiler::stats().call_count("rnn:onednn_pack_weights")
                      - pack_calls, 1);

        repeated = run(first);
        EXPECT_EQ(profiler::stats().call_count("rnn:onednn_forward")
                      - forward_calls, 2);
        EXPECT_EQ(profiler::stats().call_count("rnn:onednn_pack_weights")
                      - pack_calls, 1);

        second_original = run(second);
        EXPECT_EQ(profiler::stats().call_count("rnn:onednn_forward")
                      - forward_calls, 3);
        EXPECT_EQ(profiler::stats().call_count("rnn:onednn_pack_weights")
                      - pack_calls, 2);

        {
            VectorMap parameters = network.get_parameters_map();
            // Leave the four gate biases unchanged so a stale matrix cache
            // cannot be masked by the bias vector, which is packed every call.
            const Index biases_number = 4 * neurons;
            parameters.tail(parameters.size() - biases_number) =
                parameters.tail(parameters.size() - biases_number).array()
                    * -0.5f + 0.003f;
        }

        updated = run(first);
        EXPECT_EQ(profiler::stats().call_count("rnn:onednn_forward")
                      - forward_calls, 4);
        EXPECT_EQ(profiler::stats().call_count("rnn:onednn_pack_weights")
                      - pack_calls, 3);

        second_updated = run(second);
        EXPECT_EQ(profiler::stats().call_count("rnn:onednn_forward")
                      - forward_calls, 5);
        EXPECT_EQ(profiler::stats().call_count("rnn:onednn_pack_weights")
                      - pack_calls, 4);
    }

    EXPECT_LT((original - repeated).array().abs().maxCoeff(), 1.0e-7f);
    EXPECT_LT((original - second_original).array().abs().maxCoeff(), 1.0e-7f);

    EXPECT_GT((original - updated).array().abs().maxCoeff(), 1.0e-4f);
    EXPECT_LT((updated - second_updated).array().abs().maxCoeff(), 1.0e-7f);

    // Planned with oneDNN off: only the scalar path keeps the gate slots.
    VectorR scalar_updated;
    {
        const ScopedEnvironmentVariable disable_onednn(
            "OPENNN_NO_ONEDNN_LSTM", "1");
        ForwardPropagation scalar(samples_number, &network,
                                  ForwardPropagationMode::Inference);
        scalar_updated = run(scalar);
    }

    EXPECT_LT((updated - scalar_updated).array().abs().maxCoeff(), 2.0e-4f)
        << "return_sequences=" << return_sequences;
}

// Inference in slices of 64 rows, the last one 8 rows short, against the
// whole batch at once and the scalar path.
void check_onednn_inference_slices(const bool return_sequences)
{
    const Index samples_number = 200;
    const Index inputs_number  = 4;
    const Index time_steps     = 5;
    const Index neurons        = 128;

    Network network;
    auto layer = make_unique<LSTM>(
        Shape{time_steps, inputs_number}, Shape{neurons});
    layer->set_return_sequences(return_sequences);
    network.add_layer(std::move(layer));
    network.compile();
    set_varied_parameters(network);

    Tensor3 inputs(samples_number, time_steps, inputs_number);
    for (Index i = 0; i < inputs.size(); ++i)
        inputs.data()[i] = 0.1f * sin(0.07f * float(i) + 0.3f);

    const vector<TensorView> input_views{
        TensorView(inputs.data(), {samples_number, time_steps, inputs_number})};

    const auto run = [&](const char* rows, const char* no_onednn)
    {
        const ScopedEnvironmentVariable slice_rows("OPENNN_RNN_ONEDNN_ROWS", rows);
        const ScopedEnvironmentVariable onednn("OPENNN_NO_ONEDNN_LSTM", no_onednn);
        ForwardPropagation forward_propagation(samples_number, &network,
                                               ForwardPropagationMode::Inference);
        network.forward_propagate(
            input_views, forward_propagation, ForwardPropagationMode::Inference);
        const TensorView output = forward_propagation.get_outputs();
        VectorR snapshot(output.size());
        memcpy(snapshot.data(), output.get_data(), size_t(output.byte_size()));
        return snapshot;
    };

    const VectorR sliced = run("64", nullptr);
    const VectorR whole = run("0", nullptr);
    const VectorR scalar = run("0", "1");

    EXPECT_LT((sliced - whole).array().abs().maxCoeff(), 1.0e-5f)
        << "return_sequences=" << return_sequences;
    EXPECT_LT((sliced - scalar).array().abs().maxCoeff(), 2.0e-4f)
        << "return_sequences=" << return_sequences;
}

}

TEST(LstmFusedPath, ForwardMatchesAcrossBoundary)
{
    check_constant_forward(64, "Tanh");
    check_constant_forward(96, "Tanh");
    check_constant_forward(64, "Identity");

    check_gradient(64, false);
    check_gradient(64, true);
    check_gradient(96, false);
}

TEST(LstmFusedPath, ScalarAndFusedAgree)
{

    check_constant_forward(95, "Tanh");
    check_constant_forward(96, "Tanh");

    check_gradient(95, false);
    check_gradient(96, false);
}

TEST(LstmFusedPath, OneDnnAnalyticGradientMatchesScalar)
{
#ifndef OPENNN_TEST_HAS_ONEDNN
    GTEST_SKIP() << "oneDNN support is disabled in this build";
#else
    check_constant_forward(128, "Tanh");
    check_onednn_gradient_against_scalar(false);
    check_onednn_gradient_against_scalar(true);
#endif
}

TEST(LstmFusedPath, OneDnnSlicedGradientMatchesScalar)
{
#ifndef OPENNN_TEST_HAS_ONEDNN
    GTEST_SKIP() << "oneDNN support is disabled in this build";
#else
    // Four slices of 64, the last one 8 short.
    check_onednn_gradient_against_scalar(false, 200, "64");
    check_onednn_gradient_against_scalar(true, 200, "64");
#endif
}

TEST(LstmFusedPath, OneDnnInferenceCacheTracksParameters)
{
#ifndef OPENNN_TEST_HAS_ONEDNN
    GTEST_SKIP() << "oneDNN support is disabled in this build";
#else
    check_onednn_inference_cache(false);
    check_onednn_inference_cache(true);
#endif
}

TEST(LstmFusedPath, OneDnnInferenceSlicesMatchWholeBatch)
{
#ifndef OPENNN_TEST_HAS_ONEDNN
    GTEST_SKIP() << "oneDNN support is disabled in this build";
#else
    check_onednn_inference_slices(false);
    check_onednn_inference_slices(true);
#endif
}
