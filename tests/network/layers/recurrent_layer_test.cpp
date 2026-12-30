// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"
#include "opennn/core/random_utilities.h"
#include "tests/common/numerical_derivatives.h"

#include <utility>

#include "opennn/core/device_backend.h"
#include "opennn/core/json.h"
#include "opennn/core/tensor_types.h"
#include "opennn/network/layers/recurrent_layer.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/network/layers/flatten_layer.h"
#include "opennn/dataset/tabular_dataset.h"
#include "opennn/network/network.h"
#include "opennn/training/loss.h"

#ifdef OPENNN_HAS_CUDA
#include "opennn/core/configuration.h"
#include "opennn/network/layers/lstm_layer.h"
#endif

using namespace opennn;

namespace
{

struct RecurrentStack
{
    Recurrent* first = nullptr;
    Recurrent* second = nullptr;
};

// Two Recurrent layers on [time steps, inputs] sequences, the first handing
// its whole sequence to the second, then an identity Dense layer: every
// output and delta path of the layer in one network.
RecurrentStack add_recurrent_stack(Network& network, const Shape& input_shape,
                                   Index first_features, Index second_features,
                                   Index outputs_number, const string& activation)
{
    auto first = make_unique<Recurrent>(input_shape, Shape{first_features}, activation);
    first->set_return_sequences(true);
    auto second = make_unique<Recurrent>(Shape{input_shape[0], first_features},
                                         Shape{second_features}, activation);
    const RecurrentStack stack{first.get(), second.get()};

    network.add_layer(std::move(first));
    network.add_layer(std::move(second));
    network.add_layer(make_unique<opennn::Dense>(Shape{second_features}, Shape{outputs_number}, "Identity"));
    network.compile();

    return stack;
}

// Weights in [0.05, 0.15] scaled by the width they sum over, and biases of
// 0.1 but -2 on the first neuron. On positive inputs every pre-activation is
// then at least 0.1 from ReLU's kink, which finite differences would
// otherwise straddle, and the first neuron stays dead throughout.
void set_kink_free_parameters(Recurrent& layer)
{
    vector<TensorView>& parameters = layer.get_parameter_views();
    TensorView& bias = parameters[0];
    TensorView& input_weights = parameters[1];
    TensorView& recurrent_weights = parameters[2];

    bias.as_vector().setConstant(type(0.1));
    bias.as_vector()(0) = type(-2);

    set_random_uniform(input_weights.as_vector(), type(0.05), type(0.15));
    input_weights.as_vector() *= type(4) / type(input_weights.get_shape()[0]);

    set_random_uniform(recurrent_weights.as_vector(), type(0.05), type(0.15));
    recurrent_weights.as_vector() *= type(2) / type(recurrent_weights.get_shape()[0]);
}

// The mean squared error of the stack on positive inputs, with kink-free
// parameters, over samples_number sequences of input_shape, handed to check.
template<typename Check>
void check_kink_free_loss(const string& activation, const Shape& input_shape,
                          Index first_features, Index second_features,
                          Index samples_number, const Check& check)
{
    const Index targets_number = 2;

    TabularDataset dataset(samples_number, input_shape, {targets_number});
    MatrixR data = dataset.get_data();
    set_random_uniform(data, type(0.2), type(1));
    dataset.set_data(data);
    dataset.set_sample_roles("Training");

    Network network;
    const RecurrentStack stack = add_recurrent_stack(network, input_shape, first_features,
                                                     second_features, targets_number, activation);
    set_random_uniform(network.get_parameters_map(), type(0.05), type(0.15));
    set_kink_free_parameters(*stack.first);
    set_kink_free_parameters(*stack.second);

    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);
    check(loss);
}

// The analytical gradient against finite differences on positive inputs, for
// a batch of samples_number sequences.
void expect_gradient_matches_numerical(const string& activation,
                                       Index first_features, Index second_features,
                                       Index samples_number = 4)
{
    const Index time_steps = 3;
    const Index inputs_number = 4;

    check_kink_free_loss(activation, {time_steps, inputs_number}, first_features, second_features,
                         samples_number, [](Loss& loss)
    {
        const VectorR gradient = calculate_gradient(loss);
        const VectorR numerical_gradient = calculate_numerical_gradient(loss);

        ASSERT_EQ(gradient.size(), numerical_gradient.size());
        EXPECT_LT((gradient - numerical_gradient).array().abs().maxCoeff(), type(1.0e-3));
    });
}

}

TEST(RecurrentLayerTest, DefaultConstructor)
{
    Recurrent recurrent_layer;

    EXPECT_EQ(recurrent_layer.get_inputs_number(), 0);
    EXPECT_EQ(recurrent_layer.get_outputs_number(), 0);
}

TEST(RecurrentLayerTest, GeneralConstructor)
{
    const Index inputs_number = random_integer(1, 10);
    const Index neurons_number = random_integer(1, 10);
    const Index time_steps = random_integer(1, 10);

    Recurrent recurrent_layer({ time_steps, inputs_number }, { neurons_number });

    const Index parameters_number = neurons_number + (inputs_number + neurons_number) * neurons_number;

    EXPECT_GE(recurrent_layer.get_parameters_number(), parameters_number);
    EXPECT_EQ(recurrent_layer.get_input_shape(), Shape({ time_steps, inputs_number }));
    EXPECT_EQ(recurrent_layer.get_output_shape(), Shape({ neurons_number }));
}

TEST(RecurrentLayerTest, ActivationContract)
{
    for (const char* activation : {"Identity", "Sigmoid", "Tanh", "ReLU"})
    {
        SCOPED_TRACE(activation);
        EXPECT_NO_THROW(Recurrent(Shape{2, 2}, Shape{2}, activation));
    }

    for (const char* activation : {"Softmax", "LeakyReLU", "GELU", "GELUTanh", "SiLU"})
    {
        SCOPED_TRACE(activation);
        EXPECT_THROW(Recurrent(Shape{2, 2}, Shape{2}, activation), runtime_error);
    }
}

TEST(RecurrentLayerTest, EmptySetKeepsActivationAndLabel)
{
    Recurrent recurrent_layer;
    recurrent_layer.set({}, {}, "ReLU", "my_rnn");

    EXPECT_EQ(recurrent_layer.get_activation_function(), "ReLU");
    EXPECT_EQ(recurrent_layer.get_label(), "my_rnn");
    EXPECT_EQ(recurrent_layer.get_inputs_number(), 0);
}

TEST(RecurrentLayerTest, InputShapeWithoutOutputShapeThrows)
{
    EXPECT_THROW({ Recurrent recurrent_layer(Shape{3, 4}, Shape{}); }, runtime_error);
}

// One Recurrent layer as Neural Designer's editor writes it: the dimensions as
// text with a trailing space, ReturnSequences as "1" or "0", and no Trainable.
// A null return_sequences leaves the field out.
static Json editor_recurrent(const char* input_dimensions, const char* output_dimensions,
                             const char* return_sequences)
{
    Json layer = Json::make_object();
    layer.set({{"Label", "recurrent_layer"},
               {"InputDimensions", input_dimensions},
               {"OutputDimensions", output_dimensions},
               {"Activation", "Tanh"}});
    if (return_sequences) layer.set("ReturnSequences", return_sequences);
    return Json::wrap("Recurrent", std::move(layer));
}

TEST(RecurrentLayerTest, LoadsTheStackedLayersOfNeuralDesigner)
{
    Recurrent first;
    first.from_JSON(editor_recurrent("5 3 ", "5 6 ", "1"));
    EXPECT_EQ(first.get_output_shape(), Shape({5, 6}));

    Recurrent last;
    last.from_JSON(editor_recurrent("5 6 ", "4 ", "0"));
    EXPECT_EQ(last.get_output_shape(), Shape({4}));

    Recurrent unflagged;
    unflagged.from_JSON(editor_recurrent("5 3 ", "5 6 ", nullptr));
    EXPECT_EQ(unflagged.get_output_shape(), Shape({5, 6}));
}

TEST(RecurrentLayerTest, InconsistentJsonThrows)
{
    // A sequence with ReturnSequences off, one step with it on, and a sequence
    // of another length than the input's.
    for (const auto& [output_dimensions, return_sequences] :
         {pair{"5 6 ", "0"}, pair{"6 ", "1"}, pair{"4 6 ", "1"}})
    {
        Recurrent recurrent_layer;
        EXPECT_THROW(recurrent_layer.from_JSON(editor_recurrent("5 3 ", output_dimensions,
                                                                return_sequences)),
                     runtime_error)
            << "OutputDimensions \"" << output_dimensions << "\", ReturnSequences " << return_sequences;
    }
}

TEST(RecurrentLayerTest, ForwardPropagateValues)
{
    const Index samples_number = 1;
    const Index inputs_number = 2;
    const Index outputs_number = 2;
    const Index time_steps = 3;

    {
        Network network;
        network.add_layer(make_unique<Recurrent>(Shape{time_steps, inputs_number}, Shape{outputs_number}, "Identity"));
        network.compile();

        network.get_parameters_map().setConstant(type(0.1));

        Tensor3 inputs(samples_number, time_steps, inputs_number);
        inputs.setConstant(type(1));

        ForwardPropagation forward_propagation(samples_number, &network);
        vector<TensorView> input_views = { TensorView(inputs.data(), {samples_number, time_steps, inputs_number}) };
        network.forward_propagate(input_views, forward_propagation, ForwardPropagationMode::Inference);

        const TensorView outputs_view = forward_propagation.get_outputs();

        ASSERT_EQ(outputs_view.get_shape().get_rank(), 2);
        EXPECT_EQ(outputs_view.get_shape()[0], samples_number);
        EXPECT_EQ(outputs_view.get_shape()[1], outputs_number);

        const float* output_data = outputs_view.as<type>();

        type h = type(0.1) * type(1) * type(inputs_number) + type(0.1);
        for (Index t = 1; t < time_steps; ++t)
            h = type(0.1) * type(1) * type(inputs_number) + type(0.1) + h * type(0.1) * type(outputs_number);

        for (Index j = 0; j < outputs_number; ++j)
            EXPECT_NEAR(output_data[j], h, 1.0e-5f);
    }

    {
        Network network;
        network.add_layer(make_unique<Recurrent>(Shape{time_steps, inputs_number}, Shape{outputs_number}, "Tanh"));
        network.compile();

        network.get_parameters_map().setConstant(type(0.1));

        Tensor3 inputs(samples_number, time_steps, inputs_number);
        inputs.setConstant(type(1));

        ForwardPropagation forward_propagation(samples_number, &network);
        vector<TensorView> input_views = { TensorView(inputs.data(), {samples_number, time_steps, inputs_number}) };
        network.forward_propagate(input_views, forward_propagation, ForwardPropagationMode::Inference);

        const TensorView outputs_view = forward_propagation.get_outputs();

        const float* output_data = outputs_view.as<type>();

        type h = std::tanh(type(0.1) * type(1) * type(inputs_number) + type(0.1));
        for (Index t = 1; t < time_steps; ++t)
            h = std::tanh(type(0.1) * type(1) * type(inputs_number) + type(0.1) + h * type(0.1) * type(outputs_number));

        for (Index j = 0; j < outputs_number; ++j)
            EXPECT_NEAR(output_data[j], h, 1.0e-5f);
    }
}

TEST(RecurrentLayerTest, ReturnSequences)
{
    const Index samples_number = 1;
    const Index inputs_number = 2;
    const Index outputs_number = 2;
    const Index time_steps = 3;

    auto layer = make_unique<Recurrent>(Shape{time_steps, inputs_number}, Shape{outputs_number}, "Identity");
    layer->set_return_sequences(true);

    EXPECT_EQ(layer->get_output_shape(), Shape({time_steps, outputs_number}));

    Network network;
    network.add_layer(std::move(layer));
    network.compile();

    network.get_parameters_map().setConstant(type(0.1));

    Tensor3 inputs(samples_number, time_steps, inputs_number);
    inputs.setConstant(type(1));

    ForwardPropagation forward_propagation(samples_number, &network);
    vector<TensorView> input_views = { TensorView(inputs.data(), {samples_number, time_steps, inputs_number}) };
    network.forward_propagate(input_views, forward_propagation, ForwardPropagationMode::Inference);

    const TensorView outputs_view = forward_propagation.get_outputs();

    ASSERT_EQ(outputs_view.get_shape().get_rank(), 3);
    EXPECT_EQ(outputs_view.get_shape()[0], samples_number);
    EXPECT_EQ(outputs_view.get_shape()[1], time_steps);
    EXPECT_EQ(outputs_view.get_shape()[2], outputs_number);

    const float* output_data = outputs_view.as<type>();

    type h = type(0.1) * type(1) * type(inputs_number) + type(0.1);
    for (Index t = 0; t < time_steps; ++t)
    {
        if (t > 0)
            h = type(0.1) * type(1) * type(inputs_number) + type(0.1) + h * type(0.1) * type(outputs_number);

        for (Index j = 0; j < outputs_number; ++j)
            EXPECT_NEAR(output_data[t * outputs_number + j], h, 1.0e-5f);
    }
}

TEST(RecurrentLayerTest, BackwardGradientMatchesNumerical)
{
    const Index samples_number = 5;
    const Index time_steps = 3;
    const Index inputs_number = 4;
    const Index outputs_number = 3;
    const Index targets_number = 2;

    const Shape input_shape{time_steps, inputs_number};

    TabularDataset dataset(samples_number, input_shape, {targets_number});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    Network network;

    network.add_layer(make_unique<Recurrent>(input_shape, Shape{outputs_number}, "Tanh"));
    network.add_layer(make_unique<opennn::Dense>(Shape{outputs_number}, Shape{targets_number}, "Identity"));

    network.compile();
    network.set_parameters_random();

    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);

    const type error = calculate_numerical_error(loss);
    EXPECT_GE(error, 0);

    const VectorR gradient = calculate_gradient(loss);
    const VectorR numerical_gradient = calculate_numerical_gradient(loss);

    EXPECT_LT((gradient - numerical_gradient).array().abs().maxCoeff(), type(1.0e-3));
}

TEST(RecurrentLayerTest, EveryActivationGradientMatchesNumerical)
{
    for (const char* activation : {"Identity", "Sigmoid", "Tanh", "ReLU"})
    {
        SCOPED_TRACE(activation);
        expect_gradient_matches_numerical(activation, 5, 3);
    }
}

TEST(RecurrentLayerTest, WideGradientMatchesNumerical)
{
    for (const char* activation : {"Tanh", "ReLU"})
    {
        SCOPED_TRACE(activation);
        {
            SCOPED_TRACE("wide sequence");
            expect_gradient_matches_numerical(activation, 96, 3);
        }
        {
            SCOPED_TRACE("wide last step");
            expect_gradient_matches_numerical(activation, 3, 96);
        }
    }
}

// More samples than the CPU passes' team has members, and no multiple of it:
// each member runs several whole sequences, some one more than the rest.
TEST(RecurrentLayerTest, BatchLargerThanTheTeamGradientMatchesNumerical)
{
    const Index samples_number = 2 * Index(get_threads_number()) + 3;

    for (const char* activation : {"Tanh", "ReLU"})
    {
        SCOPED_TRACE(activation);
        expect_gradient_matches_numerical(activation, 5, 3, samples_number);
    }
}

// One sample, small enough that both passes run it on the calling thread.
TEST(RecurrentLayerTest, OneSampleGradientMatchesNumerical)
{
    for (const char* activation : {"Tanh", "ReLU"})
    {
        SCOPED_TRACE(activation);
        expect_gradient_matches_numerical(activation, 5, 3, 1);
    }
}

// The CPU passes share a batch's products out over the whole team once that
// takes enough work off the busiest member, into partials or, for wide
// layers, into slices of each gradient; on one thread nothing is shared. On
// three, one sample of a long sequence and one of a wide layer are shared,
// and three samples of a wide layer stay one per member, in slices.
TEST(RecurrentLayerTest, SharedProductsMatchOneThread)
{
    struct Case { Index samples_number, time_steps, inputs_number, features; };

    const int default_threads = get_threads_number();
    const ScopeExit restore_threads([=] { set_threads_number(default_threads); });

    for (const Case& c : {Case{1, 256, 32, 256}, Case{1, 16, 1024, 512}, Case{3, 8, 512, 1024}})
    {
        SCOPED_TRACE("samples " + to_string(c.samples_number) + ", features " + to_string(c.features));

        check_kink_free_loss("Tanh", {c.time_steps, c.inputs_number}, c.features, 3, c.samples_number,
                             [](Loss& loss)
        {
            set_threads_number(1);
            const VectorR one_thread = calculate_gradient(loss);
            set_threads_number(3);
            const VectorR three_threads = calculate_gradient(loss);

            ASSERT_EQ(one_thread.size(), three_threads.size());
            const type scale = max(type(1), one_thread.cwiseAbs().maxCoeff());
            EXPECT_LT((three_threads - one_thread).cwiseAbs().maxCoeff() / scale, type(1.0e-5));
        });
    }
}

// A batch runs on the whole team, each member some whole sequences, and one
// sample on the calling thread: both must give each sample the same outputs.
TEST(RecurrentLayerTest, BatchOutputsMatchOneSampleAtATime)
{
    const Index samples_number = 2 * Index(get_threads_number()) + 3;
    const Index time_steps = 4;
    const Index inputs_number = 3;

    Network network;
    add_recurrent_stack(network, {time_steps, inputs_number}, 6, 4, 2, "Tanh");
    network.set_parameters_random();

    Tensor3 inputs(samples_number, time_steps, inputs_number);
    inputs.setRandom();
    const MatrixR outputs = network.calculate_outputs(inputs);

    for (Index sample = 0; sample < samples_number; ++sample)
    {
        const vector<TensorView> sequence = {
            TensorView(inputs.data() + sample * time_steps * inputs_number, {1, time_steps, inputs_number})};
        const MatrixR sample_outputs = network.calculate_outputs(sequence);
        EXPECT_LT((sample_outputs.row(0) - outputs.row(sample)).cwiseAbs().maxCoeff(), 1.0e-5f)
            << "sample " << sample;
    }
}

#ifdef OPENNN_HAS_CUDA

template<typename Values>
static float relative_difference(const Values& reference, const Values& other)
{
    if (reference.size() == 0
        || reference.rows() != other.rows() || reference.cols() != other.cols())
        return numeric_limits<float>::infinity();

    const float scale = max(1.0f, reference.array().abs().maxCoeff());
    return (reference - other).array().abs().maxCoeff() / scale;
}

// cuDNN's descriptor is built for one cell, so a Tanh layer switched to ReLU
// between two calls must run ReLU on the second.
TEST(RecurrentLayerTest, CudaActivationSwitchRunsTheNewCell)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";

    const Index samples_number = 6;
    const Index time_steps = 4;
    const Index inputs_number = 3;
    const Index outputs_number = 5;
    const Shape input_shape{time_steps, inputs_number};

    Tensor3 inputs(samples_number, time_steps, inputs_number);
    inputs.setRandom();

    const auto build = [&](Network& network, const string& activation)
    {
        network.add_layer(make_unique<Recurrent>(input_shape, Shape{outputs_number}, activation));
        network.compile();
    };

    Configuration::instance().set(Device::CPU, Type::FP32);
    Network cpu_network;
    build(cpu_network, "ReLU");
    // Large enough weights that Tanh and ReLU part ways on either sign.
    set_random_uniform(cpu_network.get_parameters_map(), type(-0.5), type(0.5));
    const VectorR parameters = cpu_network.get_parameters_map();
    const MatrixR reference = cpu_network.calculate_outputs(inputs);

    Configuration::instance().set(Device::CUDA, Type::FP32);
    Network gpu_network;
    build(gpu_network, "Tanh");
    gpu_network.set_parameters(parameters);
    const MatrixR tanh_outputs = gpu_network.calculate_outputs(inputs);

    static_cast<Recurrent&>(*gpu_network.get_layer(0)).set_activation_function("ReLU");
    const MatrixR relu_outputs = gpu_network.calculate_outputs(inputs);

    EXPECT_GT(relative_difference(reference, tanh_outputs), 1.0e-2f);
    EXPECT_LT(relative_difference(reference, relu_outputs), 1.0e-3f);
}

// Sigmoid and Identity run on the layer's own kernels rather than cuDNN:
// their outputs and gradients against the CPU's, through a whole returned
// sequence and a last step.
TEST(RecurrentLayerTest, CudaOwnKernelsMatchCpu)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";

    const Index samples_number = 7;
    const Index time_steps = 5;
    const Index inputs_number = 3;
    const Index targets_number = 2;
    const Shape input_shape{time_steps, inputs_number};

    Tensor3 inputs(samples_number, time_steps, inputs_number);
    inputs.setRandom();

    for (const char* activation : {"Sigmoid", "Identity"})
    {
        SCOPED_TRACE(activation);

        Configuration::instance().set(Device::CPU, Type::FP32);
        TabularDataset dataset(samples_number, input_shape, {targets_number});
        dataset.set_data_random();
        dataset.set_sample_roles("Training");

        Network cpu_network;
        add_recurrent_stack(cpu_network, input_shape, 6, 4, targets_number, activation);
        cpu_network.set_parameters_random();
        const VectorR parameters = cpu_network.get_parameters_map();
        const MatrixR cpu_outputs = cpu_network.calculate_outputs(inputs);

        Loss cpu_loss(&cpu_network, &dataset);
        cpu_loss.set_error(Loss::Error::MeanSquaredError);
        const VectorR cpu_gradient = calculate_gradient(cpu_loss);

        Configuration::instance().set(Device::CUDA, Type::FP32);
        Network gpu_network;
        add_recurrent_stack(gpu_network, input_shape, 6, 4, targets_number, activation);
        gpu_network.set_parameters(parameters);
        const MatrixR gpu_outputs = gpu_network.calculate_outputs(inputs);

        Loss gpu_loss(&gpu_network, &dataset);
        gpu_loss.set_error(Loss::Error::MeanSquaredError);
        const VectorR gpu_gradient = calculate_gradient(gpu_loss);

        EXPECT_LT(relative_difference(cpu_outputs, gpu_outputs), 1.0e-3f);
        EXPECT_LT(relative_difference(cpu_gradient, gpu_gradient), 1.0e-3f);
    }
}

// Every calculate_outputs builds its propagation anew, so the storage one
// network's call frees can be the next network's: weights packed at an
// address are only this layer's if it wrote them there in this call. Two
// networks of one shape, called in turns, must each keep their own outputs.
TEST(RecurrentLayerTest, CudaAlternatingNetworksKeepTheirOwnWeights)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";

    const Index samples_number = 6;
    const Index time_steps = 4;
    const Index inputs_number = 3;
    const Index outputs_number = 5;
    const Shape input_shape{time_steps, inputs_number};

    Tensor3 inputs(samples_number, time_steps, inputs_number);
    inputs.setRandom();

    const auto check = [&](const auto& make_layer)
    {
        Configuration::instance().set(Device::CPU, Type::FP32);
        VectorR parameters[2];
        MatrixR references[2];
        for (int i = 0; i < 2; ++i)
        {
            Network network;
            network.add_layer(make_layer());
            network.compile();
            network.set_parameters_random();
            parameters[i] = network.get_parameters_map();
            references[i] = network.calculate_outputs(inputs);
        }

        Configuration::instance().set(Device::CUDA, Type::FP32);
        Network first;
        Network second;
        Network* const networks[2] = {&first, &second};
        for (int i = 0; i < 2; ++i)
        {
            networks[i]->add_layer(make_layer());
            networks[i]->compile();
            networks[i]->set_parameters(parameters[i]);
        }

        for (int round = 0; round < 3; ++round)
            for (int i = 0; i < 2; ++i)
            {
                SCOPED_TRACE("round " + to_string(round) + ", network " + to_string(i));
                EXPECT_LT(relative_difference(references[i], networks[i]->calculate_outputs(inputs)),
                          1.0e-3f);
            }
    };

    {
        SCOPED_TRACE("Recurrent");
        check([&] { return make_unique<Recurrent>(input_shape, Shape{outputs_number}, "Tanh"); });
    }
    {
        SCOPED_TRACE("LSTM");
        check([&] { return make_unique<LSTM>(input_shape, Shape{outputs_number}); });
    }
}

#endif
