// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"

#include "opennn/core/configuration.h"
#include "opennn/core/device_backend.h"
#include "opennn/core/tensor_types.h"
#include "opennn/network/layers/clamping_layer.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/network/layers/scaling_layer.h"
#include "opennn/network/network.h"

using namespace opennn;

const type tolerance = 1e-9;

TEST(ClampingTest, Constructor)
{
    Clamping clamping_layer;

    EXPECT_EQ(clamping_layer.get_output_shape(), Shape{0});
    EXPECT_EQ(clamping_layer.get_clamping_method(), Clamping::ClampingMethod::Clamping);
}

TEST(ClampingTest, GeneralConstructor)
{
    const Index features = 4;

    Clamping clamping_layer(Shape{features},
                            Clamping::ClampingMethod::NoClamping,
                            "my_clamping");

    EXPECT_EQ(clamping_layer.get_name(), "Clamping");
    EXPECT_EQ(clamping_layer.get_label(), "my_clamping");
    EXPECT_EQ(clamping_layer.get_input_shape(), Shape{features});
    EXPECT_EQ(clamping_layer.get_output_shape(), Shape{features});
    EXPECT_EQ(clamping_layer.get_clamping_method(), Clamping::ClampingMethod::NoClamping);
}

TEST(ClampingTest, InputShapeChangeKeepsMethodAndBounds)
{
    const Index features = 3;

    Network network;
    network.add_layer(make_unique<Clamping>(Shape{features},
                                                   Clamping::ClampingMethod::NoClamping,
                                                   "my_clamping"));
    network.compile();

    Clamping* layer = static_cast<Clamping*>(network.get_layer(0).get());

    for (Index j = 0; j < features; ++j)
    {
        layer->set_lower_bound(j, type(-1.0));
        layer->set_upper_bound(j, type(1.0));
    }

    network.set_input_shape(Shape{features});

    EXPECT_EQ(layer->get_label(), "my_clamping");
    EXPECT_EQ(layer->get_clamping_method(), Clamping::ClampingMethod::NoClamping);

    for (Index j = 0; j < features; ++j)
    {
        EXPECT_NEAR(layer->get_lower_bounds()(j), type(-1.0), tolerance);
        EXPECT_NEAR(layer->get_upper_bounds()(j), type(1.0), tolerance);
    }
}

TEST(ClampingTest, RejectsSuccessors)
{
    Network network;
    auto clamping = make_unique<Clamping>(Shape{2});
    auto dense = make_unique<opennn::Dense>(Shape{2}, Shape{1}, "Identity");

    EXPECT_FALSE(clamping->allows_successors());
    EXPECT_TRUE(dense->allows_successors());

    network.add_layer(std::move(clamping));
    EXPECT_THROW(network.add_layer(std::move(dense)), runtime_error);
    EXPECT_EQ(network.get_layers_number(), 1);
}

TEST(ClampingTest, ForwardPropagate)
{
    const Index columns_number = 3;
    const Index rows_number = 2;

    MatrixR input_data(rows_number, columns_number);
    input_data << type(2.5),  type(-1.0), type(0.25),
                  type(-0.5), type(1.0),  type(-4.0);

    Network network;
    network.add_layer(make_unique<Clamping>(Shape{columns_number}));
    network.compile();

    Clamping* layer = static_cast<Clamping*>(network.get_layer(0).get());
    layer->set_clamping_method(Clamping::ClampingMethod::Clamping);
    for (Index j = 0; j < columns_number; ++j)
    {
        layer->set_lower_bound(j, type(-1.0));
        layer->set_upper_bound(j, type(1.0));
    }

    ForwardPropagation forward_propagation(rows_number, &network);
    vector<TensorView> inputs = { TensorView(input_data.data(), {rows_number, columns_number}) };
    network.forward_propagate(inputs, forward_propagation, ForwardPropagationMode::Inference);

    TensorView output_view = forward_propagation.get_outputs();
    MatrixMap outputs = output_view.as_matrix();

    EXPECT_EQ(outputs.rows(), rows_number);
    EXPECT_EQ(outputs.cols(), columns_number);

    MatrixR expected_outputs(rows_number, columns_number);
    expected_outputs << type(1.0),  type(-1.0), type(0.25),
                        type(-0.5), type(1.0),  type(-1.0);

    for (Index i = 0; i < rows_number; ++i)
        for (Index j = 0; j < columns_number; ++j)
            EXPECT_NEAR(outputs(i, j), expected_outputs(i, j), tolerance)
                << "sample " << i << ", feature " << j << ", input " << input_data(i, j);

    EXPECT_EQ(layer->get_output_shape(), Shape{ columns_number });

    layer->set(Shape{columns_number});
    network.forward_propagate(inputs, forward_propagation, ForwardPropagationMode::Inference);
    EXPECT_EQ(forward_propagation.get_outputs().as_matrix(), input_data);
}

TEST(ClampingTest, NoClampingModePassThrough)
{
    const Index columns_number = 3;
    const Index rows_number = 2;

    MatrixR input_data(rows_number, columns_number);
    input_data(0, 0) = type(-5.0); input_data(0, 1) = type(0.5); input_data(0, 2) = type(10.0);
    input_data(1, 0) = type(-1.0); input_data(1, 1) = type(0.0); input_data(1, 2) = type(1.0);

    Network network;
    network.add_layer(make_unique<Clamping>(Shape{columns_number}));
    network.compile();

    Clamping* layer = static_cast<Clamping*>(network.get_layer(0).get());
    layer->set_clamping_method(Clamping::ClampingMethod::NoClamping);
    for (Index j = 0; j < columns_number; ++j)
    {
        layer->set_lower_bound(j, type(-1.0));
        layer->set_upper_bound(j, type(1.0));
    }

    ForwardPropagation forward_propagation(rows_number, &network);
    vector<TensorView> inputs = { TensorView(input_data.data(), {rows_number, columns_number}) };
    network.forward_propagate(inputs, forward_propagation, ForwardPropagationMode::Inference);

    TensorView output_view = forward_propagation.get_outputs();
    MatrixMap outputs = output_view.as_matrix();

    EXPECT_EQ(outputs.rows(), rows_number);
    EXPECT_EQ(outputs.cols(), columns_number);

    for (Index row = 0; row < rows_number; ++row)
        for (Index column = 0; column < columns_number; ++column)
            EXPECT_NEAR(outputs(row, column), input_data(row, column), tolerance)
                << "row " << row << ", column " << column;
}

TEST(ClampingTest, ForwardPassesNaNThrough)
{
    MatrixR input_data(1, 2);
    input_data << numeric_limits<type>::quiet_NaN(), type(3.0);

    Network network;
    network.add_layer(make_unique<Clamping>(Shape{2}));
    network.compile();

    Clamping* layer = static_cast<Clamping*>(network.get_layer(0).get());
    for (Index j = 0; j < 2; ++j)
    {
        layer->set_lower_bound(j, type(-1.0));
        layer->set_upper_bound(j, type(1.0));
    }

    ForwardPropagation forward_propagation(1, &network);
    vector<TensorView> inputs = { TensorView(input_data.data(), {1, 2}) };
    network.forward_propagate(inputs, forward_propagation, ForwardPropagationMode::Inference);

    const MatrixMap outputs = forward_propagation.get_outputs().as_matrix();
    EXPECT_TRUE(isnan(outputs(0, 0)));
    EXPECT_EQ(outputs(0, 1), type(1.0));
}

// One feature clamps the batch as one column: every row gets the bounds, also
// the rows after the last whole packet, and a NaN passes through.
TEST(ClampingTest, ClampsEveryRowOfASingleFeature)
{
    const Index rows = 37;

    MatrixR input_data(rows, 1);
    for (Index row = 0; row < rows; ++row)
        input_data(row, 0) = type(0.25) * type(row - 18);
    input_data(5, 0) = numeric_limits<type>::quiet_NaN();
    input_data(36, 0) = numeric_limits<type>::quiet_NaN();
    input_data(35, 0) = -numeric_limits<type>::infinity();

    Network network;
    network.add_layer(make_unique<Clamping>(Shape{1}));
    network.compile();

    Clamping* layer = static_cast<Clamping*>(network.get_layer(0).get());
    layer->set_lower_bound(0, type(-1.5));
    layer->set_upper_bound(0, type(2.0));

    ForwardPropagation forward_propagation(rows, &network);
    vector<TensorView> inputs = { TensorView(input_data.data(), {rows, 1}) };
    network.forward_propagate(inputs, forward_propagation, ForwardPropagationMode::Inference);

    const MatrixMap outputs = forward_propagation.get_outputs().as_matrix();
    ASSERT_EQ(outputs.rows(), rows);
    for (Index row = 0; row < rows; ++row)
    {
        const type x = input_data(row, 0);
        if (isnan(x))
            EXPECT_TRUE(isnan(outputs(row, 0))) << "row " << row;
        else
            EXPECT_EQ(outputs(row, 0), clamp(x, type(-1.5), type(2.0))) << "row " << row;
    }
}

// On the CPU, 2 to 16 features hold their bounds repeated for a block of 16 to
// 128 rows, by the features, and every batch is clamped a block at a time: one
// row, a part of a block, a whole block, one row more and several blocks, also
// once the bounds change. 17 features clamp one row at a time. Every value gets
// its feature's bounds, an infinity is clamped and a NaN passes through.
TEST(ClampingTest, ClampsEveryFeatureOfEveryRow)
{
    for (const Index features : {2, 3, 6, 12, 16, 17})
    {
        SCOPED_TRACE(to_string(features) + " features");

        Network network;
        network.add_layer(make_unique<Clamping>(Shape{features}));
        network.compile();

        Clamping* layer = static_cast<Clamping*>(network.get_layer(0).get());
        type shift = 0;
        const auto lower = [&](Index feature) { return shift - type(1) - type(0.25) * type(feature); };
        const auto upper = [&](Index feature) { return shift + type(0.5) + type(0.125) * type(feature); };
        const auto set_bounds = [&]
        {
            for (Index feature = 0; feature < features; ++feature)
            {
                layer->set_lower_bound(feature, lower(feature));
                layer->set_upper_bound(feature, upper(feature));
            }
        };

        const auto expect_clamped = [&](Index rows)
        {
            SCOPED_TRACE(to_string(rows) + " rows");

            MatrixR input_data(rows, features);
            for (Index row = 0; row < rows; ++row)
                for (Index feature = 0; feature < features; ++feature)
                    input_data(row, feature) = type(0.125) * type((row * 7 + feature * 5) % 61 - 30);
            input_data(rows / 2, 0) = numeric_limits<type>::infinity();
            input_data(0, 1) = -numeric_limits<type>::infinity();
            input_data(rows - 1, features - 1) = numeric_limits<type>::quiet_NaN();
            input_data(rows / 3, 1) = numeric_limits<type>::quiet_NaN();

            ForwardPropagation forward_propagation(rows, &network);
            network.forward_propagate({TensorView(input_data.data(), {rows, features})}, forward_propagation,
                                      ForwardPropagationMode::Inference);

            const MatrixMap outputs = forward_propagation.get_outputs().as_matrix();
            ASSERT_EQ(outputs.rows(), rows);
            ASSERT_EQ(outputs.cols(), features);
            for (Index row = 0; row < rows; ++row)
                for (Index feature = 0; feature < features; ++feature)
                {
                    const type x = input_data(row, feature);
                    if (isnan(x))
                        ASSERT_TRUE(isnan(outputs(row, feature))) << "row " << row << ", feature " << feature;
                    else
                        ASSERT_EQ(outputs(row, feature), clamp(x, lower(feature), upper(feature)))
                            << "row " << row << ", feature " << feature;
                }
        };

        set_bounds();
        for (const Index rows : {1, 2, 8, 9, 16, 17, 32, 33, 80, 81, 128, 129, 300})
            expect_clamped(rows);

        shift = type(0.75);
        set_bounds();
        expect_clamped(129);
    }
}

TEST(ClampingTest, ExpressionCoversEveryPositionOfARank2Input)
{
    Clamping layer(Shape{2, 3});
    for (Index j = 0; j < 3; ++j)
    {
        layer.set_lower_bound(j, type(-1 - j));
        layer.set_upper_bound(j, type(1 + j));
    }

    const vector<string> inputs{"x0", "x1", "x2", "x3", "x4", "x5"};
    const vector<string> outputs{"y0", "y1", "y2", "y3", "y4", "y5"};
    const string expression = layer.write_expression(inputs, outputs);

    EXPECT_NE(expression.find("y4 = max(-2, x4)\n"), string::npos) << expression;
    EXPECT_NE(expression.find("y4 = min(2, y4)\n"), string::npos) << expression;
    EXPECT_NE(expression.find("y5 = max(-3, x5)\n"), string::npos) << expression;

    layer.set_clamping_method(Clamping::ClampingMethod::NoClamping);
    EXPECT_TRUE(layer.write_expression(inputs, outputs).empty());
}

// The outputs are physical values, FP32 in a BF16 network; a trainable layer's are read by
// the loss and keep the compute dtype, under NoClamping too. Frozen, NoClamping plans no output.
TEST(ClampingTest, PlansAnFp32OutputUnlessTrainable)
{
    Clamping layer(Shape{3});
    layer.set_compute_dtype(Type::BF16);
    EXPECT_EQ(layer.get_forward_specs(2), (vector<TensorSpec>{{Shape{2, 3}, Type::FP32}}));

    layer.set_is_trainable(true);
    EXPECT_EQ(layer.get_forward_specs(2), (vector<TensorSpec>{{Shape{2, 3}, Type::BF16}}));

    layer.set_clamping_method(Clamping::ClampingMethod::NoClamping);
    EXPECT_FALSE(layer.is_passthrough());
    EXPECT_EQ(layer.get_forward_specs(2), (vector<TensorSpec>{{Shape{2, 3}, Type::BF16}}));

    layer.set_is_trainable(false);
    EXPECT_TRUE(layer.is_passthrough());
    EXPECT_TRUE(layer.get_forward_specs(2).empty());
}

// Without an output of its own, the network's output is that of the layer before.
TEST(ClampingTest, NoClampingOutputIsItsInput)
{
    Network network;
    network.add_layer(make_unique<Scaling>(Scaling::Direction::Inverse, Shape{2}));
    network.add_layer(make_unique<Clamping>(Shape{2}, Clamping::ClampingMethod::NoClamping));
    network.compile();

    auto* unscaling = static_cast<Scaling*>(network.get_layer(0).get());
    unscaling->set_feature_scaling({{Descriptives(0, 10, 5, 1), Descriptives(-4, 4, 0, 1)},
                                    vector<ScalerMethod>(2, ScalerMethod::MinimumMaximum), 0, 1});

    MatrixR inputs(3, 2);
    inputs << type(0), type(0),
              type(0.5), type(0.25),
              type(1), type(1);

    ForwardPropagation forward_propagation(3, &network, ForwardPropagationMode::Inference);
    network.forward_propagate({TensorView(inputs.data(), {3, 2})}, forward_propagation,
                              ForwardPropagationMode::Inference);

    EXPECT_TRUE(forward_propagation.slots[1].back().empty());
    const TensorView output = forward_propagation.get_outputs();
    EXPECT_EQ(output.get_data(), forward_propagation.slots[0].back().get_data());
    ASSERT_EQ(output.get_shape(), (Shape{3, 2}));

    const vector<float> expected = {0, -4, 5, -2, 10, 4};
    for (size_t i = 0; i < expected.size(); ++i)
        EXPECT_FLOAT_EQ(output.as<float>()[i], expected[i]) << "value " << i;
}

// The forward pass follows its plan: an output slot is written even once the method is
// NoClamping, and a plan without one throws once the layer clamps, until it is set again.
TEST(ClampingTest, ForwardFollowsItsPlanWhenTheMethodChanges)
{
    Network network;
    network.add_layer(make_unique<Clamping>(Shape{2}));
    network.compile();

    auto* clamping = static_cast<Clamping*>(network.get_layer(0).get());
    for (Index j = 0; j < 2; ++j)
    {
        clamping->set_lower_bound(j, type(-1));
        clamping->set_upper_bound(j, type(1));
    }

    MatrixR inputs(1, 2);
    inputs << type(-3), type(0.5);
    const vector<TensorView> input_views = {TensorView(inputs.data(), {1, 2})};
    const auto outputs = [&](ForwardPropagation& forward_propagation)
    {
        network.forward_propagate(input_views, forward_propagation, ForwardPropagationMode::Inference);
        const TensorView output = forward_propagation.get_outputs();
        return vector<float>(output.as<float>(), output.as<float>() + 2);
    };

    ForwardPropagation planned_with_output(1, &network, ForwardPropagationMode::Inference);
    EXPECT_EQ(outputs(planned_with_output), (vector<float>{-1, 0.5f}));
    clamping->set_clamping_method(Clamping::ClampingMethod::NoClamping);
    EXPECT_EQ(outputs(planned_with_output), (vector<float>{-3, 0.5f}));

    ForwardPropagation planned_without_output(1, &network, ForwardPropagationMode::Inference);
    EXPECT_EQ(outputs(planned_without_output), (vector<float>{-3, 0.5f}));
    clamping->set_clamping_method(Clamping::ClampingMethod::Clamping);
    EXPECT_THROW(outputs(planned_without_output), runtime_error);

    ForwardPropagation set_again(1, &network, ForwardPropagationMode::Inference);
    EXPECT_EQ(outputs(set_again), (vector<float>{-1, 0.5f}));
}

#ifdef OPENNN_HAS_CUDA

// Every feature is clamped to its own bounds on the GPU, a NaN passes through, and the
// output is FP32 in a BF16 network too, whose input arrives in BF16. Planned with an
// output, NoClamping copies its input there.
TEST(ClampingTest, ClampsEveryFeatureOnTheGpu)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";

    const Index rows = 5;
    const Index features = 3;

    // Values exact in BF16.
    MatrixR inputs(rows, features);
    inputs << type(-3),    type(0.5),  type(7),
              type(1),     type(-2.5), type(2.5),
              type(-0.25), type(4),    type(-6),
              numeric_limits<type>::quiet_NaN(), type(0), type(-5),
              type(1.75),  type(-1.5), numeric_limits<type>::quiet_NaN();

    vector<Type> dtypes = {Type::FP32};
    if (device::cuda_compute_capability() >= 80) dtypes.push_back(Type::BF16);

    for (const Type dtype : dtypes)
    {
        SCOPED_TRACE(dtype == Type::BF16 ? "bf16" : "fp32");
        Configuration::instance().set(Device::CUDA, dtype);

        Network network;
        network.add_layer(make_unique<Clamping>(Shape{features}));
        network.compile();

        auto* clamping = static_cast<Clamping*>(network.get_layer(0).get());
        for (Index j = 0; j < features; ++j)
        {
            clamping->set_lower_bound(j, float(-1 - j));
            clamping->set_upper_bound(j, float(1 + j));
        }

        ForwardPropagation forward_propagation(rows, &network, ForwardPropagationMode::Inference);
        const auto outputs = [&]
        {
            network.forward_propagate({TensorView(inputs.data(), {rows, features})}, forward_propagation,
                                      ForwardPropagationMode::Inference);
            const TensorView output = forward_propagation.get_outputs();
            EXPECT_EQ(output.get_type(), Type::FP32);
            vector<float> host(size_t(output.size()));
            device::synchronize();
            copy_device_to_host_float(output.get_data(), output.get_type(), output.size(), host.data(),
                                      device::get_compute_stream());
            return host;
        };

        const auto expect_outputs = [&](const vector<float>& observed, bool clamped)
        {
            ASSERT_EQ(Index(observed.size()), rows * features);
            for (Index i = 0; i < rows; ++i)
                for (Index j = 0; j < features; ++j)
                {
                    const float x = inputs(i, j);
                    const float y = observed[size_t(i * features + j)];
                    if (isnan(x))
                        EXPECT_TRUE(isnan(y)) << "row " << i << ", feature " << j;
                    else
                        EXPECT_EQ(y, clamped ? clamp(x, float(-1 - j), float(1 + j)) : x)
                            << "row " << i << ", feature " << j;
                }
        };

        expect_outputs(outputs(), true);

        clamping->set_clamping_method(Clamping::ClampingMethod::NoClamping);
        expect_outputs(outputs(), false);
    }
}

// The loss reads a trainable layer's output and writes its deltas in the compute dtype, so
// under NoClamping it keeps an output of its own: the FP32 Unscaling output narrowed to BF16.
TEST(ClampingTest, TrainableNoClampingKeepsTheComputeDtypeOnTheGpu)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    if (device::cuda_compute_capability() < 80) GTEST_SKIP() << "BF16 needs compute capability 8.0.";

    Configuration::instance().set(Device::CUDA, Type::BF16);

    Network network;
    network.add_layer(make_unique<Scaling>(Scaling::Direction::Inverse, Shape{2}));
    network.add_layer(make_unique<Clamping>(Shape{2}, Clamping::ClampingMethod::NoClamping));
    network.compile();

    auto* unscaling = static_cast<Scaling*>(network.get_layer(0).get());
    unscaling->set_feature_scaling({{Descriptives(0, 10, 5, 1), Descriptives(-4, 4, 0, 1)},
                                    vector<ScalerMethod>(2, ScalerMethod::MinimumMaximum), 0, 1});
    network.get_layer(1)->set_is_trainable(true);

    // Values exact in BF16, before and after the unscaling.
    MatrixR inputs(3, 2);
    inputs << type(0), type(0),
              type(0.5), type(0.25),
              type(1), type(1);

    ForwardPropagation forward_propagation(3, &network, ForwardPropagationMode::Inference);
    network.forward_propagate({TensorView(inputs.data(), {3, 2})}, forward_propagation,
                              ForwardPropagationMode::Inference);

    EXPECT_EQ(forward_propagation.slots[0].back().get_type(), Type::FP32);
    const TensorView output = forward_propagation.get_outputs();
    EXPECT_EQ(output.get_data(), forward_propagation.slots[1].back().get_data());
    ASSERT_EQ(output.get_type(), Type::BF16);

    vector<float> host(size_t(output.size()));
    device::synchronize();
    copy_device_to_host_float(output.get_data(), output.get_type(), output.size(), host.data(),
                              device::get_compute_stream());
    EXPECT_EQ(host, (vector<float>{0, -4, 5, -2, 10, 4}));
}

#endif
