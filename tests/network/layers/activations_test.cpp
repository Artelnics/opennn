// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"
#include "tests/common/device_test_helpers.h"
#include "tests/common/numerical_derivatives.h"

#include <cmath>

#include "opennn/core/json.h"
#include "opennn/core/tensor_types.h"
#include "opennn/core/tensor_operations.h"
#include "opennn/core/configuration.h"
#include "opennn/dataset/tabular_dataset.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/network/layers/addition_layer.h"
#include "opennn/network/layers/flatten_layer.h"
#include "opennn/network/layers/activation_layer.h"
#include "opennn/network/layers/convolutional_layer.h"
#include "opennn/network/network.h"
#include "opennn/training/loss.h"

using namespace opennn;

namespace
{
double gelu_ref(double x)
{
    return 0.5 * x * (1.0 + erf(x * 0.70710678118654752440));
}

double gelu_tanh_ref(double x)
{
    constexpr double sqrt_2_over_pi = 0.7978845608028654;
    return 0.5 * x * (1.0 + std::tanh(sqrt_2_over_pi * (x + 0.044715 * x * x * x)));
}

double silu_ref(double x)
{
    return x / (1.0 + std::exp(-x));
}
}

TEST(ActivationsTest, DefaultConstructor)
{
    Activation activation_layer;

    EXPECT_EQ(activation_layer.get_name(), "Activation");
    EXPECT_EQ(activation_layer.get_output_activation(), ActivationFunction::ReLU);
}

TEST(ActivationsTest, GeneralConstructor)
{
    const Shape input_shape{ 5 };

    Activation activation_layer(input_shape, "Tanh", "act");

    EXPECT_EQ(activation_layer.get_input_shape(), input_shape);
    EXPECT_EQ(activation_layer.get_output_shape(), input_shape);
    EXPECT_EQ(activation_layer.get_label(), "act");
    EXPECT_EQ(activation_layer.get_output_activation(), ActivationFunction::Tanh);
}

TEST(ActivationsTest, RestoresLegacyActivationAndWritesCanonicalName)
{
    Json document = Json::make_object();
    Activation(Shape{3}, "ReLU", "act").to_JSON(document);
    document["Activation"].set("Activation", "HyperbolicTangent");

    Activation layer;
    layer.from_JSON(document);
    EXPECT_EQ(layer.get_output_activation(), ActivationFunction::Tanh);

    Json saved = Json::make_object();
    layer.to_JSON(saved);
    EXPECT_EQ(saved.at("Activation").at("Activation").as_string(), "Tanh");
}

TEST(ActivationsTest, ForwardPropagateReLU)
{
    const Index batch_size = 2;
    const Index features = 3;

    Network network;
    network.add_layer(make_unique<Activation>(Shape{ features }, "ReLU", "act"));
    network.compile();

    MatrixR input_data(batch_size, features);
    input_data(0, 0) = type(-2.0); input_data(0, 1) = type(0.0); input_data(0, 2) = type(3.0);
    input_data(1, 0) = type(1.5);  input_data(1, 1) = type(-0.5); input_data(1, 2) = type(-4.0);

    MatrixR expected(batch_size, features);
    expected(0, 0) = type(0.0); expected(0, 1) = type(0.0); expected(0, 2) = type(3.0);
    expected(1, 0) = type(1.5); expected(1, 1) = type(0.0); expected(1, 2) = type(0.0);

    ForwardPropagation forward_propagation(batch_size, &network);
    vector<TensorView> input_views = { TensorView(input_data.data(), {batch_size, features}) };
    network.forward_propagate(input_views, forward_propagation, ForwardPropagationMode::Inference);

    TensorView output_view = forward_propagation.get_outputs();

    ASSERT_EQ(output_view.get_shape().get_rank(), 2);
    EXPECT_EQ(output_view.get_shape()[0], batch_size);
    EXPECT_EQ(output_view.get_shape()[1], features);
    ASSERT_EQ(output_view.size(), batch_size * features);

    const type* output_data = output_view.as<type>();
    for (Index i = 0; i < output_view.size(); ++i)
        EXPECT_NEAR(output_data[i], expected.data()[i], 1e-6f);
}

TEST(ActivationsTest, ForwardPropagateTanh)
{
    const Index batch_size = 2;
    const Index features = 3;

    Network network;
    network.add_layer(make_unique<Activation>(Shape{ features }, "Tanh", "act"));
    network.compile();

    MatrixR input_data(batch_size, features);
    input_data(0, 0) = type(-1.0); input_data(0, 1) = type(0.0); input_data(0, 2) = type(2.0);
    input_data(1, 0) = type(0.5);  input_data(1, 1) = type(-0.25); input_data(1, 2) = type(1.0);

    ForwardPropagation forward_propagation(batch_size, &network);
    vector<TensorView> input_views = { TensorView(input_data.data(), {batch_size, features}) };
    network.forward_propagate(input_views, forward_propagation, ForwardPropagationMode::Inference);

    TensorView output_view = forward_propagation.get_outputs();

    ASSERT_EQ(output_view.get_shape().get_rank(), 2);
    EXPECT_EQ(output_view.get_shape()[0], batch_size);
    EXPECT_EQ(output_view.get_shape()[1], features);
    ASSERT_EQ(output_view.size(), batch_size * features);

    const type* output_data = output_view.as<type>();
    for (Index i = 0; i < output_view.size(); ++i)
        EXPECT_NEAR(output_data[i], std::tanh(input_data.data()[i]), 1e-6f);
}

TEST(ActivationsTest, ForwardPropagateSigmoid)
{
    const Index batch_size = 1;
    const Index features = 4;

    Network network;
    network.add_layer(make_unique<Activation>(Shape{ features }, "Sigmoid", "act"));
    network.compile();

    MatrixR input_data(batch_size, features);
    input_data(0, 0) = type(0.0); input_data(0, 1) = type(2.0);
    input_data(0, 2) = type(-2.0); input_data(0, 3) = type(1.0);

    ForwardPropagation forward_propagation(batch_size, &network);
    vector<TensorView> input_views = { TensorView(input_data.data(), {batch_size, features}) };
    network.forward_propagate(input_views, forward_propagation, ForwardPropagationMode::Inference);

    TensorView output_view = forward_propagation.get_outputs();

    ASSERT_EQ(output_view.size(), batch_size * features);

    const type* output_data = output_view.as<type>();
    for (Index i = 0; i < output_view.size(); ++i)
    {
        const float expected = 1.0f / (1.0f + std::exp(-input_data.data()[i]));
        EXPECT_NEAR(output_data[i], expected, 1e-6f);
    }
}

TEST(ActivationsTest, ForwardPropagateSoftmax)
{
    const Index batch_size = 2;
    const Index features = 3;

    Network network;
    network.add_layer(make_unique<Activation>(Shape{ features }, "Softmax", "act"));
    network.compile();

    MatrixR input_data(batch_size, features);
    input_data(0, 0) = type(1.0); input_data(0, 1) = type(2.0); input_data(0, 2) = type(3.0);
    input_data(1, 0) = type(0.0); input_data(1, 1) = type(0.0); input_data(1, 2) = type(0.0);

    ForwardPropagation forward_propagation(batch_size, &network);
    vector<TensorView> input_views = { TensorView(input_data.data(), {batch_size, features}) };
    network.forward_propagate(input_views, forward_propagation, ForwardPropagationMode::Inference);

    TensorView output_view = forward_propagation.get_outputs();

    ASSERT_EQ(output_view.get_shape().get_rank(), 2);
    EXPECT_EQ(output_view.get_shape()[0], batch_size);
    EXPECT_EQ(output_view.get_shape()[1], features);
    ASSERT_EQ(output_view.size(), batch_size * features);

    const type* output_data = output_view.as<type>();

    const float e1 = std::exp(1.0f);
    const float e2 = std::exp(2.0f);
    const float e3 = std::exp(3.0f);
    const float denom = e1 + e2 + e3;

    EXPECT_NEAR(output_data[0], e1 / denom, 1e-6f);
    EXPECT_NEAR(output_data[1], e2 / denom, 1e-6f);
    EXPECT_NEAR(output_data[2], e3 / denom, 1e-6f);

    EXPECT_NEAR(output_data[3], 1.0f / 3.0f, 1e-6f);
    EXPECT_NEAR(output_data[4], 1.0f / 3.0f, 1e-6f);
    EXPECT_NEAR(output_data[5], 1.0f / 3.0f, 1e-6f);

    for (Index i = 0; i < batch_size; ++i)
    {
        float row_sum = 0.0f;
        for (Index j = 0; j < features; ++j)
            row_sum += output_data[i * features + j];
        EXPECT_NEAR(row_sum, 1.0f, 1e-6f);
    }
}

TEST(ActivationsTest, BackwardGradientMatchesNumerical)
{
    const Index samples_number = 5;
    const Index inputs_number = 4;
    const Index features = 3;
    const Index targets_number = 3;

    const Shape input_shape{ inputs_number };

    TabularDataset dataset(samples_number, input_shape, { targets_number });
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    Network network;

    const Index dense_index = network.add_layer(make_unique<opennn::Dense>(input_shape, Shape{ features }, "Identity"),
                                                       { -1 });

    network.add_layer(make_unique<Activation>(Shape{ features }, "Tanh", "act"),
                             { dense_index });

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

// A layer read by two Dense consumers: one of them sums the other's delta
// inside its input-delta GEMM (BackPropagation::plan_delta_addends +
// Dense::folds_input_delta_addend). The gradient must match the numerical one
// on both devices.
static void expect_dense_fanout_gradient(Device device)
{
    Configuration::instance().set(device, Type::FP32);

    // Sequences of 2 tokens with 5 features: the Dense layers act per token
    // and the Addition layer merges the two branches (rank-2 samples).
    const Index samples_number = 6;
    const Shape input_shape{2, 5};

    TabularDataset dataset(samples_number, input_shape, {3});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    Network network;
    network.add_layer(make_unique<opennn::Dense>(input_shape, Shape{4}, "Tanh"), {-1});
    network.add_layer(make_unique<opennn::Dense>(Shape{2, 4}, Shape{4}, "Tanh", BatchNormalization::No, "branch_a"), {0});
    network.add_layer(make_unique<opennn::Dense>(Shape{2, 4}, Shape{4}, "Identity", BatchNormalization::No, "branch_b"), {0});
    network.add_layer(make_unique<Addition>(Shape{2, 4}, "merge", 2), {1, 2});
    network.add_layer(make_unique<Flatten>(Shape{2, 4}), {3});
    network.add_layer(make_unique<opennn::Dense>(Shape{8}, Shape{3}, "Identity"), {4});
    network.compile();
    network.set_parameters_random();

    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);

    const VectorR gradient = calculate_gradient(loss);
    const VectorR numerical_gradient = calculate_numerical_gradient(loss);

    Index worst = 0;
    const float difference = (gradient - numerical_gradient).array().abs().maxCoeff(&worst);
    EXPECT_LT(difference, type(1.0e-3))
        << "parameter " << worst << " analytical " << gradient(worst)
        << " numerical " << numerical_gradient(worst);
}

TEST(ActivationsTest, DenseFanoutFoldedResidualGradientCPU)
{
    expect_dense_fanout_gradient(Device::CPU);
}

#ifdef OPENNN_HAS_CUDA
TEST(ActivationsTest, DenseFanoutFoldedResidualGradientGPU)
{
    // The numerical gradient is checked to 1e-3, about TF32's 10-bit mantissa,
    // so whether it passed depended on the GEMM engine picked; run IEEE fp32.
    struct Fp32Guard
    {
        Fp32Guard()  { opennn::device::set_allow_tf32(false); }
        ~Fp32Guard() { opennn::device::set_allow_tf32(true); }
    } fp32_guard;

    expect_dense_fanout_gradient(Device::CUDA);
}
#endif

TEST(ActivationsTest, LeakyReLUForwardPassesPositiveAndScalesNegative)
{
    VectorR buffer(5);
    buffer << -2.0f, -0.5f, 0.0f, 0.5f, 2.0f;
    TensorView view(buffer.data(), {buffer.size()});

    activation_forward(view, ActivationFunction::LeakyReLU);

    EXPECT_FLOAT_EQ(buffer[0], -0.2f);
    EXPECT_FLOAT_EQ(buffer[1], -0.05f);
    EXPECT_FLOAT_EQ(buffer[2],  0.0f);
    EXPECT_FLOAT_EQ(buffer[3],  0.5f);
    EXPECT_FLOAT_EQ(buffer[4],  2.0f);
}

TEST(ActivationsTest, LeakyReLUBackwardGatesByOutputSign)
{
    VectorR outputs(5);
    outputs << -0.2f, -0.05f, 0.0f, 0.5f, 2.0f;
    VectorR delta(5);
    delta << 1.0f, 2.0f, 3.0f, 4.0f, 5.0f;

    TensorView outputs_view(outputs.data(), {outputs.size()});
    TensorView delta_view  (delta.data(),   {delta.size()});

    activation_backward(outputs_view, delta_view, ActivationFunction::LeakyReLU);

    EXPECT_FLOAT_EQ(delta[0], 0.1f);
    EXPECT_FLOAT_EQ(delta[1], 0.2f);
    EXPECT_FLOAT_EQ(delta[2], 3.0f);
    EXPECT_FLOAT_EQ(delta[3], 4.0f);
    EXPECT_FLOAT_EQ(delta[4], 5.0f);
}

TEST(ActivationsTest, GeluForwardClosedForm)
{
    VectorR x(11);
    x << -4.f, -2.f, -1.f, -0.5f, -0.1f, 0.f, 0.1f, 0.5f, 1.f, 2.f, 4.f;
    VectorR y = x;

    TensorView view(y.data(), {y.size()});
    activation_forward(view, ActivationFunction::GELU);

    for (Index i = 0; i < x.size(); ++i)
        EXPECT_NEAR(y[i], float(gelu_ref(x[i])), 1e-5f);
}

TEST(ActivationsTest, GeluBackwardMatchesFiniteDifference)
{
    vector<float> x = {-4.f, -2.f, -1.f, -0.5f, -0.1f, 0.f, 0.1f, 0.5f, 1.f, 2.f, 4.f};

    for (float xi : x)
    {
        float xv = xi;
        float dv = 1.0f;
        TensorView xview(&xv, {1});
        TensorView dview(&dv, {1});
        activation_backward(xview, dview, ActivationFunction::GELU);

        const double h = 1e-3;
        const double numeric = (gelu_ref(xi + h) - gelu_ref(xi - h)) / (2.0 * h);

        EXPECT_NEAR(dv, float(numeric), 2e-3f) << "x = " << xi;
    }
}

TEST(ActivationsTest, GeluTanhForwardClosedForm)
{
    VectorR x(11);
    x << -4.f, -2.f, -1.f, -0.5f, -0.1f, 0.f, 0.1f, 0.5f, 1.f, 2.f, 4.f;
    VectorR y = x;

    TensorView view(y.data(), {y.size()});
    activation_forward(view, ActivationFunction::GELUTanh);

    for (Index i = 0; i < x.size(); ++i)
        EXPECT_NEAR(y[i], float(gelu_tanh_ref(x[i])), 1e-5f);
}

TEST(ActivationsTest, GeluTanhBackwardMatchesFiniteDifference)
{
    vector<float> x = {-4.f, -2.f, -1.f, -0.5f, -0.1f, 0.f, 0.1f, 0.5f, 1.f, 2.f, 4.f};

    for (float xi : x)
    {
        float xv = xi;
        float dv = 1.0f;
        TensorView xview(&xv, {1});
        TensorView dview(&dv, {1});
        activation_backward(xview, dview, ActivationFunction::GELUTanh);

        const double h = 1e-3;
        const double numeric = (gelu_tanh_ref(xi + h) - gelu_tanh_ref(xi - h)) / (2.0 * h);

        EXPECT_NEAR(dv, float(numeric), 2e-3f) << "x = " << xi;
    }
}

TEST(ActivationsTest, GeluTanhFromString)
{
    EXPECT_EQ(ActivationFunction::GELUTanh, activation_function_from_string("GELUTanh"));
}

TEST(ActivationsTest, GeluActivationLayerForward)
{
    const Index batch_size = 2;
    const Index features = 5;

    Network network;
    network.add_layer(make_unique<opennn::Activation>(Shape{features}, "GELU"));
    network.compile();

    MatrixR input_data(batch_size, features);
    input_data << -2.0f, -0.5f, 0.0f, 0.5f, 2.0f,
                   1.0f, -1.0f, 3.0f, -3.0f, 0.25f;

    MatrixR result = network.calculate_outputs(input_data);

    ASSERT_EQ(result.rows(), batch_size);
    ASSERT_EQ(result.cols(), features);

    for (Index i = 0; i < batch_size; ++i)
        for (Index j = 0; j < features; ++j)
            EXPECT_NEAR(result(i, j), float(gelu_ref(input_data(i, j))), 1e-5f);
}

TEST(ActivationsTest, GeluGradientCheckThroughActivationLayer)
{
    const Index samples_number = 6;
    const Index inputs_number = 4;
    const Index hidden_number = 5;
    const Index targets_number = 3;

    TabularDataset dataset(samples_number, {inputs_number}, {targets_number});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    Network network;
    network.add_layer(make_unique<opennn::Dense>(Shape{inputs_number}, Shape{hidden_number}, "Identity"));
    network.add_layer(make_unique<opennn::Activation>(Shape{hidden_number}, "GELU"));
    network.add_layer(make_unique<opennn::Dense>(Shape{hidden_number}, Shape{targets_number}, "Identity"));
    network.compile();
    network.set_parameters_random();

    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);

    const VectorR gradient = calculate_gradient(loss);
    const VectorR numerical_gradient = calculate_numerical_gradient(loss);

    EXPECT_LT((gradient - numerical_gradient).array().abs().maxCoeff(), type(5.0e-3));
}

TEST(ActivationsTest, GeluDenseFusedGradientCheck)
{
    const Index samples_number = 6;
    const Index inputs_number  = 4;
    const Index hidden_number  = 5;
    const Index targets_number = 3;

    TabularDataset dataset(samples_number, {inputs_number}, {targets_number});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    Network network;
    network.add_layer(make_unique<opennn::Dense>(Shape{inputs_number}, Shape{hidden_number}, "GELU"));
    network.add_layer(make_unique<opennn::Dense>(Shape{hidden_number}, Shape{targets_number}, "Identity"));
    network.compile();
    network.set_parameters_random();

    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);

    const VectorR gradient = calculate_gradient(loss);
    const VectorR numerical_gradient = calculate_numerical_gradient(loss);

    EXPECT_LT((gradient - numerical_gradient).array().abs().maxCoeff(), type(5.0e-3));
}

TEST(ActivationsTest, GeluDenseFusedRejectsBatchNorm)
{
    EXPECT_THROW(opennn::Dense(Shape{4}, Shape{5}, "GELU", BatchNormalization::Yes), exception);
}

TEST(ActivationsTest, ConvolutionalRejectsInputDerivativeActivations)
{
    EXPECT_THROW(Convolutional(Shape{8, 8, 1}, Shape{3, 3, 1, 2}, "GELU"), exception);
    EXPECT_THROW(Convolutional(Shape{8, 8, 1}, Shape{3, 3, 1, 2}, "GELUTanh"), exception);
    EXPECT_THROW(Convolutional(Shape{8, 8, 1}, Shape{3, 3, 1, 2}, "SiLU"), exception);

    Convolutional convolutional(Shape{8, 8, 1}, Shape{3, 3, 1, 2}, "ReLU");
    EXPECT_THROW(convolutional.set_activation_function("SiLU"), exception);
}

TEST(ActivationsTest, GeluTanhDenseGradientCheck)
{
    const Index samples_number = 6;
    const Index inputs_number  = 4;
    const Index hidden_number  = 8;
    const Index targets_number = 3;

    TabularDataset dataset(samples_number, {inputs_number}, {targets_number});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    Network network;
    network.add_layer(make_unique<opennn::Dense>(Shape{inputs_number}, Shape{hidden_number}, "GELUTanh"));
    network.add_layer(make_unique<opennn::Dense>(Shape{hidden_number}, Shape{targets_number}, "Identity"));
    network.compile();
    network.set_parameters_random();

    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);

    const VectorR gradient = calculate_gradient(loss);
    const VectorR numerical_gradient = calculate_numerical_gradient(loss);

    EXPECT_LT((gradient - numerical_gradient).array().abs().maxCoeff(), type(5.0e-3));
}

TEST(ActivationsTest, SiluForwardClosedForm)
{
    VectorR x(11);
    x << -4.f, -2.f, -1.f, -0.5f, -0.1f, 0.f, 0.1f, 0.5f, 1.f, 2.f, 4.f;
    VectorR y = x;

    TensorView view(y.data(), {y.size()});
    activation_forward(view, ActivationFunction::SiLU);

    for (Index i = 0; i < x.size(); ++i)
        EXPECT_NEAR(y[i], float(silu_ref(x[i])), 1e-5f);
}

TEST(ActivationsTest, SiluBackwardMatchesFiniteDifference)
{
    vector<float> x = {-4.f, -2.f, -1.f, -0.5f, -0.1f, 0.f, 0.1f, 0.5f, 1.f, 2.f, 4.f};

    for (float xi : x)
    {
        float xv = xi;
        float dv = 1.0f;
        TensorView xview(&xv, {1});
        TensorView dview(&dv, {1});
        activation_backward(xview, dview, ActivationFunction::SiLU);

        const double h = 1e-3;
        const double numeric = (silu_ref(xi + h) - silu_ref(xi - h)) / (2.0 * h);

        EXPECT_NEAR(dv, float(numeric), 2e-3f) << "x = " << xi;
    }
}

TEST(ActivationsTest, SiluFromString)
{
    EXPECT_EQ(ActivationFunction::SiLU, activation_function_from_string("SiLU"));
}

// SELU is not implemented: a file that names it must fail to load instead of
// silently running ReLU, which the old alias did. The exact legacy aliases stay.
TEST(ActivationsTest, LegacyNamesLoadOnlyWhenTheyAreExactAliases)
{
    EXPECT_EQ(ActivationFunction::Identity, activation_function_from_string("Linear"));
    EXPECT_EQ(ActivationFunction::Sigmoid, activation_function_from_string("Logistic"));
    EXPECT_EQ(ActivationFunction::Tanh, activation_function_from_string("HyperbolicTangent"));
    EXPECT_EQ(ActivationFunction::ReLU, activation_function_from_string("RectifiedLinear"));
    EXPECT_ANY_THROW(activation_function_from_string("ScaledExponentialLinear"));
}

TEST(ActivationsTest, SiluActivationLayerForward)
{
    const Index batch_size = 2;
    const Index features = 5;

    Network network;
    network.add_layer(make_unique<opennn::Activation>(Shape{features}, "SiLU"));
    network.compile();

    MatrixR input_data(batch_size, features);
    input_data << -2.0f, -0.5f, 0.0f, 0.5f, 2.0f,
                   1.0f, -1.0f, 3.0f, -3.0f, 0.25f;

    MatrixR result = network.calculate_outputs(input_data);

    ASSERT_EQ(result.rows(), batch_size);
    ASSERT_EQ(result.cols(), features);

    for (Index i = 0; i < batch_size; ++i)
        for (Index j = 0; j < features; ++j)
            EXPECT_NEAR(result(i, j), float(silu_ref(input_data(i, j))), 1e-5f);
}

TEST(ActivationsTest, SiluGradientCheckThroughActivationLayer)
{
    const Index samples_number = 6;
    const Index inputs_number = 4;
    const Index hidden_number = 5;
    const Index targets_number = 3;

    TabularDataset dataset(samples_number, {inputs_number}, {targets_number});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    Network network;
    network.add_layer(make_unique<opennn::Dense>(Shape{inputs_number}, Shape{hidden_number}, "Identity"));
    network.add_layer(make_unique<opennn::Activation>(Shape{hidden_number}, "SiLU"));
    network.add_layer(make_unique<opennn::Dense>(Shape{hidden_number}, Shape{targets_number}, "Identity"));
    network.compile();
    network.set_parameters_random();

    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);

    const VectorR gradient = calculate_gradient(loss);
    const VectorR numerical_gradient = calculate_numerical_gradient(loss);

    EXPECT_LT((gradient - numerical_gradient).array().abs().maxCoeff(), type(5.0e-3));
}

TEST(ActivationsTest, SiluDenseFusedGradientCheck)
{
    const Index samples_number = 6;
    const Index inputs_number  = 4;
    const Index hidden_number  = 5;
    const Index targets_number = 3;

    TabularDataset dataset(samples_number, {inputs_number}, {targets_number});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    Network network;
    network.add_layer(make_unique<opennn::Dense>(Shape{inputs_number}, Shape{hidden_number}, "SiLU"));
    network.add_layer(make_unique<opennn::Dense>(Shape{hidden_number}, Shape{targets_number}, "Identity"));
    network.compile();
    network.set_parameters_random();

    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);

    const VectorR gradient = calculate_gradient(loss);
    const VectorR numerical_gradient = calculate_numerical_gradient(loss);

    EXPECT_LT((gradient - numerical_gradient).array().abs().maxCoeff(), type(5.0e-3));
}

TEST(ActivationsTest, OutOfPlaceBackwardMatchesInPlaceAndKeepsOutputDelta)
{
    const VectorR outputs = (VectorR(6) << -1.5f, -0.25f, 0.0f, 0.3f, 0.75f, 2.0f).finished();
    const VectorR output_delta = (VectorR(6) << 0.5f, -1.0f, 2.0f, 0.25f, -0.75f, 1.5f).finished();

    for (ActivationFunction function : {
             ActivationFunction::Identity, ActivationFunction::Sigmoid, ActivationFunction::Tanh,
             ActivationFunction::ReLU, ActivationFunction::LeakyReLU, ActivationFunction::GELU,
             ActivationFunction::SiLU})
    {
        SCOPED_TRACE(int(function));

        VectorR in_place = output_delta;
        TensorView in_place_view(in_place.data(), {6});
        activation_backward(TensorView(const_cast<float*>(outputs.data()), {6}), in_place_view, function);

        VectorR kept = output_delta;
        VectorR input_delta = VectorR::Constant(6, 37.0f);
        TensorView input_delta_view(input_delta.data(), {6});
        activation_backward(TensorView(const_cast<float*>(outputs.data()), {6}),
                            TensorView(kept.data(), {6}), input_delta_view, function);

        EXPECT_EQ(kept, output_delta);
        for (Index i = 0; i < 6; ++i)
            EXPECT_FLOAT_EQ(input_delta(i), in_place(i));
    }
}

// Only an output Softmax receives its delta with respect to the logits from
// the loss; a hidden one must apply its Jacobian, as an Activation layer or
// fused into a Dense.
static void expect_hidden_softmax_gradient(bool fused_into_dense)
{
    Configuration::instance().set(Device::CPU, Type::FP32);

    const Index samples_number = 6;
    const Index inputs_number = 4;
    const Index hidden_number = 5;
    const Index targets_number = 3;

    TabularDataset dataset(samples_number, {inputs_number}, {targets_number});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    Network network;
    network.add_layer(make_unique<opennn::Dense>(Shape{inputs_number}, Shape{hidden_number},
                                                 fused_into_dense ? "Softmax" : "Identity"));
    if (!fused_into_dense)
        network.add_layer(make_unique<Activation>(Shape{hidden_number}, "Softmax"));
    network.add_layer(make_unique<opennn::Dense>(Shape{hidden_number}, Shape{targets_number}, "Identity"));
    network.compile();
    network.set_parameters_random();

    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);

    const VectorR gradient = calculate_gradient(loss);
    const VectorR numerical_gradient = calculate_numerical_gradient(loss);

    EXPECT_LT((gradient - numerical_gradient).array().abs().maxCoeff(), type(1.0e-3));
}

TEST(ActivationsTest, HiddenSoftmaxLayerGradientMatchesNumerical)
{
    expect_hidden_softmax_gradient(false);
}

TEST(ActivationsTest, HiddenSoftmaxDenseGradientMatchesNumerical)
{
    expect_hidden_softmax_gradient(true);
}

TEST(ActivationsTest, SoftmaxBackwardUsesLastAxisAndPreservesSource)
{
    vector<float> probabilities{0.25f, 0.75f, 0.5f, 0.5f}, incoming{2, -2, 1, 3}, target(5, 37);
    TensorView y(probabilities.data(), {1, 2, 2}), dy(incoming.data(), {1, 2, 2});
    TensorView dx(target.data() + 1, {1, 2, 2});

    EXPECT_THROW(activation_backward({}, dy, dx, ActivationFunction::Softmax), runtime_error);
    activation_backward(y, dy, dx, ActivationFunction::Softmax);
    EXPECT_EQ(incoming, (vector<float>{2, -2, 1, 3}));
    EXPECT_EQ(target, (vector<float>{37, 0.75f, -0.75f, -0.5f, 0.5f}));

    activation_backward(y, dy, ActivationFunction::Softmax);
    EXPECT_EQ(incoming, (vector<float>{0.75f, -0.75f, -0.5f, 0.5f}));
}

TEST(ActivationsTest, ScaledSoftmaxBackwardAcceptsFlattenedRows)
{
    vector<float> probabilities{0.25f, 0.75f, 0.5f, 0.5f}, incoming{2, -2, 1, 3};
    TensorView y(probabilities.data(), {1, 2, 2}), delta(incoming.data(), {2, 2});
    softmax_backward(y, delta, 0.5f);
    EXPECT_EQ(incoming, (vector<float>{0.375f, -0.375f, -0.25f, 0.25f}));
}

#ifdef OPENNN_HAS_CUDA
TEST(ActivationsTest, CudaSoftmaxBackwardUsesLastAxisAndPreservesSource)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";

    const vector<float> incoming{2, -2, 1, 3}, expected{0.75f, -0.75f, -0.5f, 0.5f};
    for (Type precision : {Type::FP32, Type::BF16})
    {
        if (precision == Type::BF16 && device::cuda_compute_capability() < 80) continue;

        opennn_test::DeviceBlock probabilities(vector<float>{0.25f, 0.75f, 0.5f, 0.5f}, precision);
        opennn_test::DeviceBlock source(incoming, precision), target(4, precision, 37);
        auto y = probabilities.view({1, 2, 2}), dy = source.view({1, 2, 2}), dx = target.view({1, 2, 2});
        activation_backward(y, dy, dx, ActivationFunction::Softmax);
        EXPECT_EQ(source.download(), incoming);
        EXPECT_EQ(target.download(), expected);

        activation_backward(y, dy, ActivationFunction::Softmax);
        EXPECT_EQ(source.download(), expected);
    }
}

TEST(ActivationsTest, CudaOutOfPlaceRequiresMatchingShapesAndStorage)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";

    Buffer storage(Device::CUDA);
    storage.ensure<float>(8);
    TensorView input(storage.as<float>(), {2, 2}, Type::FP32, Device::CUDA);
    TensorView output(storage.as<float>() + 4, {1, 4}, Type::FP32, Device::CUDA);
    EXPECT_THROW(activation_forward(input, output, ActivationFunction::Tanh), runtime_error);

    TensorView missing(nullptr, {1, 4}, Type::FP32, Device::CUDA);
    EXPECT_THROW(activation_forward(missing, output, ActivationFunction::Tanh), runtime_error);
}

TEST(ActivationsTest, CudaVectorAndScalarPathsMatchCpuAcrossPrecisions)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";

    for (Type precision : {Type::FP32, Type::BF16})
    visit_type<Type::FP32, Type::BF16>(precision, [&]<typename T>()
    {
        if (precision == Type::BF16 && device::cuda_compute_capability() < 80) return;

        // Offset one forces scalar access; aligned sizes exercise full vectors and tails.
        for (Index offset : {Index(0), Index(1)})
        for (Index count : {Index(0), Index(1), Index(16), Index(19), Index(2051)})
        for (ActivationFunction function : {
                 ActivationFunction::Sigmoid, ActivationFunction::Tanh,
                 ActivationFunction::ReLU, ActivationFunction::LeakyReLU,
                 ActivationFunction::GELU, ActivationFunction::GELUTanh, ActivationFunction::SiLU})
        {
            SCOPED_TRACE(format("precision={}, offset={}, count={}, activation={}",
                                int(precision), offset, count, int(function)));
            const Index total = count + offset + 1;
            vector<T> input(size_t(total), T(37.0f));
            vector<T> delta(size_t(total), T(37.0f));
            for (Index i = 0; i < count; ++i)
            {
                input[size_t(offset + i)] = T(float(i % 17 - 8) * 0.25f);
                delta[size_t(offset + i)] = T(float(i % 7 + 1) * 0.125f);
            }

            const auto upload = [&](const vector<T>& host)
            {
                Buffer buffer(Device::CUDA);
                buffer.resize_bytes(total * Index(sizeof(T)), Device::CUDA);
                device::copy_async(buffer.data(), host.data(), buffer.byte_size(), device::CopyKind::HostToDevice);
                return buffer;
            };
            const auto download = [&](const Buffer& buffer)
            {
                vector<T> host(static_cast<size_t>(total));
                device::copy_async(host.data(), buffer.data(), buffer.byte_size(), device::CopyKind::DeviceToHost);
                device::synchronize();
                return host;
            };
            Buffer saved = upload(input), values = upload(input), gradients = upload(delta);
            TensorView gpu_values(values.as<T>() + offset, {count}, precision, Device::CUDA);
            TensorView gpu_gradients(gradients.as<T>() + offset, {count}, precision, Device::CUDA);

            VectorR expected(total);
            for (Index i = 0; i < total; ++i) expected(i) = float(input[size_t(i)]);
            TensorView cpu_values(expected.data() + offset, {count});
            activation_forward(cpu_values, function);
            activation_forward(gpu_values, function);
            const vector<T> actual = download(values);
            const float tolerance = precision == Type::FP32 ? 2.0e-6f : 8.0e-3f;
            for (Index i = 0; i < total; ++i)
                EXPECT_NEAR(float(actual[size_t(i)]), expected(i), tolerance);

            const bool needs_input = activation_needs_input(function);
            const vector<T>& derivative_values = needs_input ? input : actual;
            VectorR cpu_saved(total), cpu_delta(total);
            for (Index i = 0; i < total; ++i)
            {
                cpu_saved(i) = float(derivative_values[size_t(i)]);
                cpu_delta(i) = float(delta[size_t(i)]);
            }
            TensorView cpu_saved_view(cpu_saved.data() + offset, {count});
            TensorView cpu_delta_view(cpu_delta.data() + offset, {count});
            TensorView gpu_saved((needs_input ? saved : values).as<T>() + offset,
                                 {count}, precision, Device::CUDA);
            Buffer separate = upload(vector<T>(size_t(total), T(37.0f)));
            TensorView gpu_separate(separate.as<T>() + offset, {count}, precision, Device::CUDA);
            activation_backward(gpu_saved, gpu_gradients, gpu_separate, function);

            activation_backward(cpu_saved_view, cpu_delta_view, function);
            activation_backward(gpu_saved, gpu_gradients, function);
            const vector<T> actual_delta = download(gradients);
            const vector<T> separate_delta = download(separate);
            for (Index i = 0; i < total; ++i)
            {
                EXPECT_NEAR(float(actual_delta[size_t(i)]), cpu_delta(i), tolerance);
                EXPECT_NEAR(float(separate_delta[size_t(i)]), float(actual_delta[size_t(i)]), tolerance);
            }
        }
    });
}
#endif
