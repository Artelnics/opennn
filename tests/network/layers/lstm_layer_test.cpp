// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"
#include "opennn/core/random_utilities.h"
#include "tests/common/numerical_derivatives.h"

#include <utility>

#include "opennn/core/json.h"
#include "opennn/core/tensor_types.h"
#include "opennn/network/layers/activation_layer.h"
#include "opennn/network/layers/lstm_layer.h"
#include "opennn/dataset/tabular_dataset.h"
#include "opennn/network/network.h"
#include "opennn/training/loss.h"

using namespace opennn;

TEST(LSTMLayerTest, DefaultConstructor)
{
    LSTM lstm_layer;

    EXPECT_EQ(lstm_layer.get_inputs_number(), 0);
    EXPECT_EQ(lstm_layer.get_outputs_number(), 0);
}

TEST(LSTMLayerTest, GeneralConstructor)
{
    const Index inputs_number   = random_integer(1, 10);
    const Index neurons_number  = random_integer(1, 10);
    const Index time_steps      = random_integer(1, 10);

    LSTM lstm_layer({ time_steps, inputs_number }, { neurons_number });

    const Index parameters_number =
        4 * neurons_number * (1 + inputs_number + neurons_number);

    EXPECT_GE(lstm_layer.get_parameters_number(), parameters_number);
    EXPECT_EQ(lstm_layer.get_input_shape(),  Shape({ time_steps, inputs_number }));
    EXPECT_EQ(lstm_layer.get_output_shape(), Shape({ neurons_number }));
}

TEST(LSTMLayerTest, ReturnSequencesOutputShape)
{
    const Index inputs_number  = 4;
    const Index neurons_number = 6;
    const Index time_steps     = 5;

    LSTM lstm_layer({ time_steps, inputs_number }, { neurons_number });

    EXPECT_FALSE(lstm_layer.get_return_sequences());
    EXPECT_EQ(lstm_layer.get_output_shape(), Shape({ neurons_number }));

    lstm_layer.set_return_sequences(true);
    EXPECT_TRUE(lstm_layer.get_return_sequences());
    EXPECT_EQ(lstm_layer.get_output_shape(), Shape({ time_steps, neurons_number }));
}

TEST(LSTMLayerTest, ForwardPropagate)
{
    const Index outputs_number = 8;
    const Index samples_number = 3;
    const Index inputs_number  = 8;
    const Index time_steps     = 3;

    const vector<string> cell_activations = {"Tanh", "Sigmoid", "Identity"};

    for (const string& act : cell_activations)
    {
        Network network;
        auto layer = make_unique<LSTM>(
            Shape{time_steps, inputs_number}, Shape{outputs_number});
        layer->set_activation_function(act);
        layer->set_recurrent_activation_function("Sigmoid");
        network.add_layer(std::move(layer));
        network.compile();

        network.get_parameters_map().setConstant(type(0.1));

        Tensor3 inputs(samples_number, time_steps, inputs_number);
        inputs.setConstant(type(1));

        ForwardPropagation forward_propagation(samples_number, &network);
        vector<TensorView> input_views = {
            TensorView(inputs.data(),
                       {samples_number, time_steps, inputs_number})
        };
        network.forward_propagate(input_views, forward_propagation, ForwardPropagationMode::Training);

        TensorView outputs_view = forward_propagation.get_outputs();
        EXPECT_EQ(outputs_view.get_shape()[0], samples_number)
            << "cell activation=" << act;
        EXPECT_EQ(outputs_view.get_shape()[1], outputs_number)
            << "cell activation=" << act;
    }
}

TEST(LSTMLayerTest, ForwardPropagateValues)
{
    const Index samples_number = 2;
    const Index inputs_number  = 2;
    const Index outputs_number = 2;
    const Index time_steps     = 2;

    const type expected_t0 = type(0.09524119);
    const type expected_t1 = type(0.15569832);

    {
        Network network;
        auto layer = make_unique<LSTM>(
            Shape{time_steps, inputs_number}, Shape{outputs_number});
        layer->set_activation_function("Tanh");
        layer->set_recurrent_activation_function("Sigmoid");
        network.add_layer(std::move(layer));
        network.compile();

        network.get_parameters_map().setConstant(type(0.1));

        Tensor3 inputs(samples_number, time_steps, inputs_number);
        inputs.setConstant(type(1));

        ForwardPropagation forward_propagation(samples_number, &network);
        vector<TensorView> input_views = {
            TensorView(inputs.data(), {samples_number, time_steps, inputs_number})
        };
        network.forward_propagate(input_views, forward_propagation, ForwardPropagationMode::Inference);

        const TensorView outputs_view = forward_propagation.get_outputs();
        ASSERT_EQ(outputs_view.get_shape().get_rank(), size_t(2));
        EXPECT_EQ(outputs_view.get_shape()[0], samples_number);
        EXPECT_EQ(outputs_view.get_shape()[1], outputs_number);

        const float* output_data = outputs_view.as<type>();
        for (Index i = 0; i < samples_number * outputs_number; ++i)
            EXPECT_NEAR(output_data[i], expected_t1, type(1.0e-5));
    }

    {
        Network network;
        auto layer = make_unique<LSTM>(
            Shape{time_steps, inputs_number}, Shape{outputs_number});
        layer->set_activation_function("Tanh");
        layer->set_recurrent_activation_function("Sigmoid");
        layer->set_return_sequences(true);
        network.add_layer(std::move(layer));
        network.compile();

        network.get_parameters_map().setConstant(type(0.1));

        Tensor3 inputs(samples_number, time_steps, inputs_number);
        inputs.setConstant(type(1));

        ForwardPropagation forward_propagation(samples_number, &network);
        vector<TensorView> input_views = {
            TensorView(inputs.data(), {samples_number, time_steps, inputs_number})
        };
        network.forward_propagate(input_views, forward_propagation, ForwardPropagationMode::Inference);

        const TensorView outputs_view = forward_propagation.get_outputs();
        ASSERT_EQ(outputs_view.get_shape().get_rank(), size_t(3));
        EXPECT_EQ(outputs_view.get_shape()[0], samples_number);
        EXPECT_EQ(outputs_view.get_shape()[1], time_steps);
        EXPECT_EQ(outputs_view.get_shape()[2], outputs_number);

        const float* output_data = outputs_view.as<type>();
        for (Index b = 0; b < samples_number; ++b)
            for (Index h = 0; h < outputs_number; ++h)
            {
                const Index base = (b * time_steps + 0) * outputs_number + h;
                EXPECT_NEAR(output_data[base], expected_t0, type(1.0e-5));
                const Index base1 = (b * time_steps + 1) * outputs_number + h;
                EXPECT_NEAR(output_data[base1], expected_t1, type(1.0e-5));
            }
    }
}

TEST(LSTMLayerTest, BackPropagate)
{
    const Index samples_number = 4;
    const Index inputs_number  = 3;
    const Index targets_number = 2;
    const Index time_steps     = 3;

    TabularDataset dataset(samples_number, {time_steps, inputs_number}, {targets_number});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    Network network;
    network.add_layer(make_unique<LSTM>(
        Shape{time_steps, inputs_number}, Shape{targets_number}));
    network.compile();

    network.get_parameters_map().setConstant(type(0.05));

    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);

    const type error = calculate_numerical_error(loss);
    EXPECT_GE(error, 0);

    const VectorR gradient = calculate_gradient(loss);
    const VectorR numerical_gradient = calculate_numerical_gradient(loss);

    EXPECT_LT((gradient - numerical_gradient).array().abs().maxCoeff(), type(1.0e-3));
}

TEST(LSTMLayerTest, BackPropagateReturnSequences)
{
    const Index samples_number = 4;
    const Index inputs_number  = 3;
    const Index neurons_number = 2;
    const Index time_steps     = 3;

    const Shape input_shape{time_steps, inputs_number};

    TabularDataset dataset(samples_number, input_shape, {time_steps, neurons_number});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    Network network;
    auto layer = make_unique<LSTM>(input_shape, Shape{neurons_number});
    layer->set_return_sequences(true);
    network.add_layer(std::move(layer));
    network.compile();

    network.get_parameters_map().setConstant(type(0.05));

    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);

    const type error = calculate_numerical_error(loss);
    EXPECT_GE(error, 0);

    const VectorR gradient = calculate_gradient(loss);
    const VectorR numerical_gradient = calculate_numerical_gradient(loss);

    EXPECT_LT((gradient - numerical_gradient).array().abs().maxCoeff(), type(1.0e-3));
}

TEST(LSTMLayerTest, StackedBackPropagateThroughActivation)
{
    // The Tanh activation's backward reads its own output, and the first
    // LSTM's reads its hidden states, so that LSTM's output is released once
    // the activation has read it forward.
    const Index samples_number = 4;
    const Index inputs_number  = 3;
    const Index neurons_number = 4;
    const Index time_steps     = 3;

    TabularDataset dataset(samples_number, {time_steps, inputs_number}, {2});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    Network network;
    auto first = make_unique<LSTM>(Shape{time_steps, inputs_number}, Shape{neurons_number});
    first->set_return_sequences(true);
    network.add_layer(std::move(first));
    network.add_layer(make_unique<Activation>(Shape{time_steps, neurons_number}, "Tanh"));
    network.add_layer(make_unique<LSTM>(Shape{time_steps, neurons_number}, Shape{2}));
    network.compile();

    network.set_parameters_random();

    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);

    const VectorR gradient = calculate_gradient(loss);
    const VectorR numerical_gradient = calculate_numerical_gradient(loss);

    EXPECT_LT((gradient - numerical_gradient).array().abs().maxCoeff(), type(1.0e-3));
}

TEST(LSTMLayerTest, UnsupportedActivationThrows)
{
    LSTM lstm_layer(Shape{3, 4}, Shape{5});

    EXPECT_THROW(lstm_layer.set_activation_function("Softmax"), runtime_error);
    EXPECT_THROW(lstm_layer.set_recurrent_activation_function("Softmax"), runtime_error);
}

TEST(LSTMLayerTest, InputShapeWithoutOutputShapeThrows)
{
    EXPECT_THROW({ LSTM lstm_layer(Shape{3, 4}, Shape{}); }, runtime_error);
}

TEST(LSTMLayerTest, OutputActivationIsIdentity)
{
    // The output o * act(c) is no activation of a combination of the inputs,
    // whichever the cell activation is.
    for (const char* activation : {"Tanh", "Sigmoid"})
        EXPECT_EQ(LSTM(Shape{3, 4}, Shape{5}, activation).get_output_activation(),
                  ActivationFunction::Identity) << activation;
}

// One LSTM as Neural Designer's editor writes it: the dimensions as text with a
// trailing space, ReturnSequences as "1" or "0", and no Trainable. A null
// return_sequences leaves the field out.
static Json editor_lstm(const char* input_dimensions, const char* output_dimensions,
                        const char* return_sequences)
{
    Json layer = Json::make_object();
    layer.set({{"Label", "long_short_term_memory_layer"},
               {"InputDimensions", input_dimensions},
               {"OutputDimensions", output_dimensions},
               {"Activation", "Tanh"},
               {"RecurrentActivation", "Sigmoid"}});
    if (return_sequences) layer.set("ReturnSequences", return_sequences);
    return Json::wrap("LSTM", std::move(layer));
}

TEST(LSTMLayerTest, LoadsTheStackedLayersOfNeuralDesigner)
{
    LSTM first;
    first.from_JSON(editor_lstm("5 3 ", "5 6 ", "1"));
    EXPECT_TRUE(first.get_return_sequences());
    EXPECT_EQ(first.get_output_shape(), Shape({5, 6}));

    LSTM last;
    last.from_JSON(editor_lstm("5 6 ", "4 ", "0"));
    EXPECT_FALSE(last.get_return_sequences());
    EXPECT_EQ(last.get_output_shape(), Shape({4}));

    LSTM unflagged;
    unflagged.from_JSON(editor_lstm("5 3 ", "5 6 ", nullptr));
    EXPECT_TRUE(unflagged.get_return_sequences());
    EXPECT_EQ(unflagged.get_output_shape(), Shape({5, 6}));
}

TEST(LSTMLayerTest, InconsistentJsonThrows)
{
    // A sequence with ReturnSequences off, one step with it on, and a sequence
    // of another length than the input's.
    for (const auto& [output_dimensions, return_sequences] :
         {pair{"5 6 ", "0"}, pair{"6 ", "1"}, pair{"4 6 ", "1"}})
    {
        LSTM lstm_layer;
        EXPECT_THROW(lstm_layer.from_JSON(editor_lstm("5 3 ", output_dimensions, return_sequences)),
                     runtime_error)
            << "OutputDimensions \"" << output_dimensions << "\", ReturnSequences " << return_sequences;
    }
}

TEST(LSTMLayerTest, ForgetBiasInitialisedToOne)
{
    Network network;
    network.add_layer(make_unique<LSTM>(Shape{3, 2}, Shape{4}));
    network.compile();
    network.set_parameters_glorot();

    const auto* lstm = dynamic_cast<const LSTM*>(network.get_layer(0).get());
    ASSERT_NE(lstm, nullptr);

    const TensorView& bf = lstm->get_forget_bias();
    ASSERT_NE(bf.get_data(), nullptr);
    ASSERT_GT(bf.get_shape().size(), 0);
    const float* bf_data = bf.as<float>();
    for (Index i = 0; i < bf.get_shape().size(); ++i)
        EXPECT_FLOAT_EQ(bf_data[i], 1.0f);
}

TEST(LSTMLayerTest, StackedReturnSequencesSurvivesSaveLoad)
{
    const filesystem::path path =
        filesystem::temp_directory_path() / "opennn_lstm_return_sequences_test.json";

    Network network;

    auto first = make_unique<LSTM>(Shape{5, 3}, Shape{6}, "Tanh", "Sigmoid", "lstm_1");
    first->set_return_sequences(true);
    network.add_layer(std::move(first));

    network.add_layer(make_unique<LSTM>(Shape{5, 6}, Shape{4}, "Tanh", "Sigmoid", "lstm_2"));
    network.compile();
    network.save(path);

    Network loaded;
    loaded.load(path);
    loaded.compile();

    const auto* loaded_first = dynamic_cast<const LSTM*>(loaded.get_layer(0).get());
    const auto* loaded_second = dynamic_cast<const LSTM*>(loaded.get_layer(1).get());
    ASSERT_NE(loaded_first, nullptr);
    ASSERT_NE(loaded_second, nullptr);

    EXPECT_TRUE(loaded_first->get_return_sequences());
    EXPECT_FALSE(loaded_second->get_return_sequences());
    EXPECT_EQ(loaded_first->get_output_shape(), Shape({5, 6}));
    EXPECT_EQ(loaded_second->get_output_shape(), Shape({4}));

    filesystem::remove(path);
}
