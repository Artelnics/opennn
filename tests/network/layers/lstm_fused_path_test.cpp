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
using opennn_test::ScopedProfiler;

static vector<double> reference_constant_outputs(const Index features,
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

static void check_constant_forward(const Index neurons, const string& cell_activation)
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

// One LSTM layer over steps x inputs, compiled, its parameters small and all
// different.
static LSTM& build_lstm(Network& network, const Index steps, const Index inputs, const Index neurons,
                        const bool return_sequences, const string& cell_activation = "Tanh")
{
    auto layer = make_unique<LSTM>(Shape{steps, inputs}, Shape{neurons}, cell_activation);
    LSTM& lstm = *layer;
    layer->set_return_sequences(return_sequences);
    network.add_layer(std::move(layer));
    network.compile();

    VectorMap parameters = network.get_parameters_map();
    for (Index i = 0; i < parameters.size(); ++i)
        parameters(i) = 0.05f * sin(0.7f * float(i) + 0.3f);

    return lstm;
}

// The outputs of one inference pass, copied out of the propagation.
static VectorR infer(Network& network, const vector<TensorView>& inputs, ForwardPropagation& forward_propagation)
{
    network.forward_propagate(inputs, forward_propagation, ForwardPropagationMode::Inference);
    const TensorView output = forward_propagation.get_outputs();
    VectorR snapshot(output.size());
    memcpy(snapshot.data(), output.get_data(), size_t(output.byte_size()));
    return snapshot;
}

static void check_gradient(const Index neurons, const bool return_sequences)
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
    build_lstm(network, time_steps, inputs_number, neurons, return_sequences);

    Loss loss(&network, &dataset);

    EXPECT_GE(calculate_numerical_error(loss), 0);

    const VectorR gradient = calculate_gradient(loss);
    const VectorR numerical_gradient = calculate_numerical_gradient(loss);

    EXPECT_LT((gradient - numerical_gradient).array().abs().maxCoeff(), type(1.0e-3))
        << "H=" << neurons << " return_sequences=" << return_sequences;
}

// With slice rows given, oneDNN trains the batch in slices of that many
// samples, each run forward again in the backward pass.
static void check_onednn_gradient_against_scalar(const bool return_sequences,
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
    build_lstm(network, time_steps, inputs_number, neurons, return_sequences);

    Loss loss(&network, &dataset);

    const ScopedProfiler profile;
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

static void check_onednn_inference_cache(const bool return_sequences)
{
    const ScopedEnvironmentVariable enable_onednn("OPENNN_NO_ONEDNN_LSTM", nullptr);
    const Index samples_number = 3;
    const Index inputs_number  = 4;
    const Index time_steps     = 5;
    const Index neurons        = 128;

    Network network;
    build_lstm(network, time_steps, inputs_number, neurons, return_sequences);

    Tensor3 inputs(samples_number, time_steps, inputs_number);
    for (Index i = 0; i < inputs.size(); ++i)
        inputs.data()[i] = 0.1f * sin(0.13f * float(i) - 0.2f);

    const vector<TensorView> input_views{
        TensorView(inputs.data(), {samples_number, time_steps, inputs_number})};
    ForwardPropagation first(samples_number, &network,
                             ForwardPropagationMode::Inference);
    ForwardPropagation second(samples_number, &network,
                              ForwardPropagationMode::Inference);

    const ScopedProfiler profile;
    const long forward_calls =
        profiler::stats().call_count("rnn:onednn_forward");
    const long pack_calls =
        profiler::stats().call_count("rnn:onednn_pack_weights");

    const auto run = [&](ForwardPropagation& fp, long forwards, long packs)
    {
        VectorR result = infer(network, input_views, fp);
        EXPECT_EQ(profiler::stats().call_count("rnn:onednn_forward") - forward_calls, forwards);
        EXPECT_EQ(profiler::stats().call_count("rnn:onednn_pack_weights") - pack_calls, packs);
        return result;
    };

    const VectorR original = run(first, 1, 1);
    const VectorR repeated = run(first, 2, 1);
    const VectorR second_original = run(second, 3, 2);
    EXPECT_LT((original - repeated).array().abs().maxCoeff(), 1.0e-7f);
    EXPECT_LT((original - second_original).array().abs().maxCoeff(), 1.0e-7f);

    // Keep the biases unchanged so repacking them cannot mask stale matrices.
    VectorMap parameters = network.get_parameters_map();
    auto matrices = parameters.tail(parameters.size() - 4 * neurons);
    matrices = matrices.array() * -0.5f + 0.003f;

    const VectorR updated = run(first, 4, 3);
    const VectorR second_updated = run(second, 5, 4);
    EXPECT_GT((original - updated).array().abs().maxCoeff(), 1.0e-4f);
    EXPECT_LT((updated - second_updated).array().abs().maxCoeff(), 1.0e-7f);

    // The setting affects new allocations. Each propagation keeps its own path.
    ForwardPropagation gemm;
    {
        const ScopedEnvironmentVariable disable_onednn("OPENNN_NO_ONEDNN_LSTM", "1");
        gemm.set(samples_number, &network, nullptr, ForwardPropagationMode::Inference);
        EXPECT_LT((updated - run(first, 6, 4)).array().abs().maxCoeff(), 1.0e-7f);
    }
    EXPECT_LT((updated - run(gemm, 6, 4)).array().abs().maxCoeff(), 2.0e-4f)
        << "return_sequences=" << return_sequences;
}

// Inference in slices of 64 rows, the last one 8 rows short, against the
// whole batch at once and the scalar path.
static void check_onednn_inference_slices(const bool return_sequences)
{
    const Index samples_number = 200;
    const Index inputs_number  = 4;
    const Index time_steps     = 5;
    const Index neurons        = 128;

    Network network;
    build_lstm(network, time_steps, inputs_number, neurons, return_sequences);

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
        return infer(network, input_views, forward_propagation);
    };

    const VectorR sliced = run("64", nullptr);
    const VectorR whole = run("0", nullptr);
    const VectorR scalar = run("0", "1");

    EXPECT_LT((sliced - whole).array().abs().maxCoeff(), 1.0e-5f)
        << "return_sequences=" << return_sequences;
    EXPECT_LT((sliced - scalar).array().abs().maxCoeff(), 2.0e-4f)
        << "return_sequences=" << return_sequences;
}

// The layer worked out in double precision from its own parameters, a sample
// at a time, with Sigmoid gates and a Tanh or identity cell activation: every
// step's hidden state, or only the last step's.
static vector<double> reference_outputs(LSTM& lstm, const Tensor3& inputs, const bool identity_cell)
{
    const Index samples_number = inputs.dimension(0);
    const Index time_steps     = lstm.get_time_steps();
    const Index features       = lstm.get_input_features();
    const Index neurons        = lstm.get_output_features();
    const Index gates          = LSTM::GateCount;

    // Four slots each, in gate order: biases, input weights, recurrent
    // weights, every weight matrix a row per input and a column per neuron.
    const vector<ParameterSlot> slots = lstm.parameter_slots();
    const auto parameters = [&](const Index slot) -> const float* { return slots[slot].parameter->as<float>(); };

    const auto sigmoid = [](const double z) { return 1.0 / (1.0 + std::exp(-z)); };
    const auto activation = [=](const double z) { return identity_cell ? z : std::tanh(z); };

    vector<double> outputs;
    vector<double> z(gates * neurons);

    for (Index b = 0; b < samples_number; ++b)
    {
        vector<double> hidden(neurons, 0.0);
        vector<double> cell(neurons, 0.0);

        for (Index t = 0; t < time_steps; ++t)
        {
            const float* x = inputs.data() + (b * time_steps + t) * features;

            for (Index gate = 0; gate < gates; ++gate)
            {
                const float* bias = parameters(gate);
                const float* weight = parameters(gates + gate);
                const float* recurrent = parameters(2 * gates + gate);

                for (Index j = 0; j < neurons; ++j)
                {
                    double sum = bias[j];

                    for (Index k = 0; k < features; ++k)
                        sum += double(x[k]) * weight[k * neurons + j];

                    for (Index k = 0; k < neurons; ++k)
                        sum += hidden[k] * recurrent[k * neurons + j];

                    z[gate * neurons + j] = sum;
                }
            }

            for (Index j = 0; j < neurons; ++j)
            {
                const double f = sigmoid(z[LSTM::ForgetGate * neurons + j]);
                const double i = sigmoid(z[LSTM::InputGate * neurons + j]);
                const double g = activation(z[LSTM::CandidateGate * neurons + j]);
                const double o = sigmoid(z[LSTM::OutputGate * neurons + j]);

                cell[j] = f * cell[j] + i * g;
                hidden[j] = o * activation(cell[j]);
            }

            if (lstm.get_return_sequences() || t == time_steps - 1)
                outputs.insert(outputs.end(), hidden.begin(), hidden.end());
        }
    }

    return outputs;
}

// The GEMM path against reference_outputs, in inference and in training, on
// the default threads and on 3, oneDNN off. On the default threads, one per
// CPU, each member runs the products of its own samples: under 4 one thread
// takes them all; 45 go in groups of 4, the last member taking the one left
// over. On 3 threads of a machine with more CPUs, every batch here is under
// the neurons, so each step's product is split by columns instead: 144, 144
// and 96 of the 384 at 96 neurons, 360, 360 and 320 of the 1040 at 260. Two
// samples over 48 steps with 512 inputs make an input projection of 18.9M
// multiply-adds, which the whole team shares out by rows.
static void check_gemm_forward(const Index samples_number, const Index neurons, const string& cell_activation,
                               const bool return_sequences, const Index inputs_number = 5,
                               const Index time_steps = 6)
{
    const ScopedEnvironmentVariable no_onednn("OPENNN_NO_ONEDNN_LSTM", "1");

    Network network;
    LSTM& lstm = build_lstm(network, time_steps, inputs_number, neurons, return_sequences, cell_activation);

    Tensor3 inputs(samples_number, time_steps, inputs_number);
    for (Index i = 0; i < inputs.size(); ++i)
        inputs.data()[i] = sin(0.37f * float(i) - 0.2f);

    const vector<TensorView> input_views{
        TensorView(inputs.data(), {samples_number, time_steps, inputs_number})};

    const vector<double> reference = reference_outputs(lstm, inputs, cell_activation == "Identity");

    const int default_threads = get_threads_number();
    const ScopeExit restore_threads([=] { set_threads_number(default_threads); });
    const ScopedProfiler profile;

    for (const int threads : {default_threads, 3})
        for (const ForwardPropagationMode mode :
             {ForwardPropagationMode::Inference, ForwardPropagationMode::Training})
        {
            set_threads_number(threads);

            const long calls = profiler::stats().call_count("rnn:gemm_forward");
            ForwardPropagation forward_propagation(samples_number, &network, mode);
            network.forward_propagate(input_views, forward_propagation, mode);
            EXPECT_EQ(profiler::stats().call_count("rnn:gemm_forward") - calls, 1);

            const TensorView outputs = forward_propagation.get_outputs();
            ASSERT_EQ(outputs.size(), Index(reference.size()));

            double max_difference = 0.0;
            for (Index k = 0; k < outputs.size(); ++k)
                max_difference = max(max_difference, abs(double(outputs.as<float>()[k]) - reference[k]));

            EXPECT_LT(max_difference, 1.0e-5)
                << "samples=" << samples_number << " H=" << neurons << " cell activation=" << cell_activation
                << " return_sequences=" << return_sequences << " threads=" << threads
                << " training=" << is_training(mode);
        }
}

// The gates the GEMM path keeps for the backward pass: on 3 threads 45 samples
// take their gates forward in three blocks, and on a machine with more CPUs
// each step's product in three blocks of columns, on 1 thread both in one, and
// the gradients agree.
static void check_gemm_gradient_across_threads(const Index neurons, const bool return_sequences,
                                               const string& cell_activation)
{
    const Index samples_number = 45;
    const Index inputs_number  = 5;
    const Index time_steps     = 6;

    const ScopedEnvironmentVariable no_onednn("OPENNN_NO_ONEDNN_LSTM", "1");

    Shape target_shape{neurons};
    if (return_sequences) target_shape = Shape{time_steps, neurons};

    TabularDataset dataset(samples_number, {time_steps, inputs_number}, target_shape);
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    Network network;
    build_lstm(network, time_steps, inputs_number, neurons, return_sequences, cell_activation);

    Loss loss(&network, &dataset);

    const int default_threads = get_threads_number();
    const ScopeExit restore_threads([=] { set_threads_number(default_threads); });

    set_threads_number(1);
    const VectorR one_block = calculate_gradient(loss);

    set_threads_number(3);
    const VectorR three_blocks = calculate_gradient(loss);

    EXPECT_LT((three_blocks - one_block).array().abs().maxCoeff(), type(1.0e-5))
        << "H=" << neurons << " return_sequences=" << return_sequences << " cell activation=" << cell_activation;
}

TEST(LstmFusedPath, ForwardMatchesAcrossBoundary)
{
    const ScopedEnvironmentVariable enable_onednn("OPENNN_NO_ONEDNN_LSTM", nullptr);
    check_constant_forward(64, "Tanh");
    check_constant_forward(96, "Tanh");
    check_constant_forward(127, "Tanh");
    check_constant_forward(64, "Identity");

    check_gradient(64, false);
    check_gradient(64, true);
    check_gradient(96, false);
}

TEST(LstmFusedPath, ScalarAndFusedAgree)
{
    check_constant_forward(95, "Tanh");
    check_gradient(95, false);
}

TEST(LstmFusedPath, GemmForwardMatchesReference)
{
    for (const Index neurons : {96, 260})
        for (const Index samples_number : {1, 3, 45})
            for (const bool return_sequences : {false, true})
            {
                check_gemm_forward(samples_number, neurons, "Tanh", return_sequences);
                check_gemm_forward(samples_number, neurons, "Identity", return_sequences);
            }

    check_gemm_forward(2, 96, "Tanh", false, 512, 48);
}

TEST(LstmFusedPath, GemmGradientMatchesAcrossThreads)
{
    check_gemm_gradient_across_threads(96, false, "Tanh");
    check_gemm_gradient_across_threads(96, true, "Tanh");
    check_gemm_gradient_across_threads(96, false, "Identity");
    check_gemm_gradient_across_threads(260, false, "Tanh");
}

// The oneDNN paths, skipped in a build without oneDNN.
class LstmOneDnnPath : public ::testing::Test
{
protected:
    void SetUp() override
    {
#ifndef OPENNN_TEST_HAS_ONEDNN
        GTEST_SKIP() << "oneDNN support is disabled in this build";
#endif
    }
};

TEST_F(LstmOneDnnPath, AnalyticGradientMatchesScalar)
{
    check_constant_forward(128, "Tanh");
    check_onednn_gradient_against_scalar(false);
    check_onednn_gradient_against_scalar(true);
}

TEST_F(LstmOneDnnPath, SlicedGradientMatchesScalar)
{
    // Four slices of 64, the last one 8 short.
    check_onednn_gradient_against_scalar(false, 200, "64");
    check_onednn_gradient_against_scalar(true, 200, "64");
}

TEST_F(LstmOneDnnPath, InferenceCacheTracksParameters)
{
    check_onednn_inference_cache(false);
    check_onednn_inference_cache(true);
}

TEST_F(LstmOneDnnPath, BackwardUsesTheAllocatedForwardPath)
{
    const ScopedEnvironmentVariable enable_onednn("OPENNN_NO_ONEDNN_LSTM", nullptr);
    Network network;
    LSTM& layer = build_lstm(network, 3, 4, 128, false);
    TabularDataset dataset(2, {3, 4}, {128});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");
    Loss loss(&network, &dataset);
    Batch batch(2, &dataset, network.get_batch_config(dataset.get_input_source_index()));
    batch.fill(dataset.get_sample_indices("Training"), dataset.get_feature_selection());
    ForwardPropagation fp(2, &network);
    network.forward_propagate(batch.get_inputs(), fp, ForwardPropagationMode::Training);

    const ScopedEnvironmentVariable disable_onednn("OPENNN_NO_ONEDNN_LSTM", "1");
    BackPropagation bp(2, loss);
    const ScopedProfiler profile;
    const long calls = profiler::stats().call_count("rnn:onednn_backward");
    loss.back_propagate(batch, fp, bp);
    EXPECT_EQ(profiler::stats().call_count("rnn:onednn_backward") - calls, 1);
    const VectorR gradient = bp.gradient.as_vector();
    EXPECT_LT((gradient - calculate_gradient(loss)).array().abs().maxCoeff(), 1.0e-3f);

    layer.set_activation_function("Identity");
    EXPECT_THROW(network.forward_propagate(batch.get_inputs(), fp), std::exception);
}

TEST_F(LstmOneDnnPath, InferenceSlicesMatchWholeBatch)
{
    check_onednn_inference_slices(false);
    check_onednn_inference_slices(true);
}
