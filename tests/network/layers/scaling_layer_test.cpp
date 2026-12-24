// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"

#include "opennn/network/network.h"
#include "opennn/network/layers/scaling_layer.h"
#include "opennn/core/statistics.h"

using namespace opennn;

TEST(ScalingLayerTest, DefaultConstructor)
{
    Scaling scaling_layer_2d({0});

    EXPECT_EQ(scaling_layer_2d.get_input_shape(), Shape{0});
    EXPECT_EQ(scaling_layer_2d.get_output_shape(), Shape{0});
}

TEST(ScalingLayerTest, GeneralConstructor)
{
    Scaling scaling_layer_2d({1});

    EXPECT_EQ(scaling_layer_2d.get_input_shape(), Shape{ 1 });
    EXPECT_EQ(scaling_layer_2d.get_output_shape(), Shape{ 1 });
    EXPECT_EQ(scaling_layer_2d.get_name(), "Scaling");

    Scaling image_scaling({2, 3, 4}, ScalerMethod::ImageMinMax);
    EXPECT_EQ(image_scaling.get_scalers(),
              vector<ScalerMethod>(4, ScalerMethod::ImageMinMax));
}

TEST(ScalingLayerTest, ImplementsFeatureScalingEndpoint)
{
    Scaling scaling({1});
    Scaling unscaling(Scaling::Direction::Inverse, {1});

    FeatureScalingEndpoint& input_endpoint = scaling;
    FeatureScalingEndpoint& target_endpoint = unscaling;

    EXPECT_EQ(input_endpoint.get_scaling_role(), VariableRole::Input);
    EXPECT_EQ(target_endpoint.get_scaling_role(), VariableRole::Target);

    FeatureScaling configured = input_endpoint.get_feature_scaling();
    configured.descriptives = {Descriptives(1.0f, 3.0f, 2.0f, 1.0f)};
    configured.scalers = {ScalerMethod::MeanStandardDeviation};
    configured.min_range = 0.0f;
    configured.max_range = 1.0f;
    configured.keep_descriptives = true;
    input_endpoint.set_feature_scaling(configured);

    const FeatureScaling& actual = input_endpoint.get_feature_scaling();
    EXPECT_EQ(&actual.scalers, &scaling.get_scalers());
    EXPECT_FALSE(actual.keep_descriptives);
    EXPECT_EQ(actual.scalers, configured.scalers);
    EXPECT_FLOAT_EQ(actual.descriptives[0].minimum, 1.0f);
    EXPECT_FLOAT_EQ(actual.min_range, 0.0f);
    EXPECT_FLOAT_EQ(actual.max_range, 1.0f);
}

TEST(ScalingLayerTest, ScalingAndUnscalingExpressionsShareAffineFormatting)
{
    const vector<Descriptives> descriptives = {
        Descriptives(1.0f, 9.0f, 5.0f, 2.0f)
    };

    Scaling scaling({1});
    scaling.set_descriptives(descriptives);
    scaling.set_scalers("MeanStandardDeviation");

    Scaling unscaling(Scaling::Direction::Inverse, {1});
    unscaling.set_descriptives(descriptives);
    unscaling.set_scalers("MeanStandardDeviation");

    EXPECT_EQ(scaling.write_expression({"x"}, {}),
              "scaled_x = x*0.5-2.5;\n");
    EXPECT_EQ(unscaling.write_expression({"x"}, {"y"}),
              "y=x*2.0+5.0;\n");
}

TEST(ScalingLayerTest, ExpressionUsesExplicitOutputsAndRejectsMissingBindings)
{
    Scaling scaling({2});
    scaling.set_scalers("None");
    EXPECT_EQ(scaling.write_expression({"x", "y"}, {"left", "right"}),
              "left = x;\nright = y;\n");
    EXPECT_THROW(scaling.write_expression({"x"}, {"left", "right"}), runtime_error);
    EXPECT_THROW(scaling.write_expression({"x", "y"}, {"left"}), runtime_error);
    Scaling unscaling(Scaling::Direction::Inverse, {2});
    EXPECT_THROW(unscaling.write_expression({"x", "y"}, {}), runtime_error);
}

TEST(ScalingLayerTest, ForwardPropagate)
{
    Index inputs_number = 3;
    Index samples_number = 2;

    const type TOLERANCE = type(1.0e-4);

    {
        Network network;
        network.add_layer(make_unique<Scaling>(Shape{inputs_number}));
        network.compile();

        Scaling* layer = static_cast<Scaling*>(network.get_layer(0).get());
        layer->set_scalers("None");

        Tensor2 inputs(samples_number, inputs_number);
        inputs.setConstant(type(10));

        ForwardPropagation forward_propagation(samples_number, &network);
        vector<TensorView> input_views = { TensorView(inputs.data(), {samples_number, inputs_number}) };
        network.forward_propagate(input_views, forward_propagation, ForwardPropagationMode::Inference);

        TensorView output_view = forward_propagation.get_outputs();
        EXPECT_NEAR(output_view.as<type>()[0], 10.0, TOLERANCE);
    }

    {
        inputs_number = 1;
        samples_number = 3;

        Network network;
        network.add_layer(make_unique<Scaling>(Shape{inputs_number}));
        network.compile();

        Scaling* layer = static_cast<Scaling*>(network.get_layer(0).get());
        layer->set_scalers("MinimumMaximum");

        Tensor2 inputs(samples_number, inputs_number);
        inputs.setValues({{type(2)},{type(4)},{type(6)}});

        ForwardPropagation forward_propagation(samples_number, &network);
        vector<TensorView> input_views = { TensorView(inputs.data(), {samples_number, inputs_number}) };
        network.forward_propagate(input_views, forward_propagation, ForwardPropagationMode::Inference);

        TensorView output_view = forward_propagation.get_outputs();
        EXPECT_NEAR(output_view.as<type>()[0], type(2), TOLERANCE);
        EXPECT_NEAR(output_view.as<type>()[2], type(6), TOLERANCE);
    }
}

TEST(ScalingLayerTest, ForwardPropagateScalesValues)
{
    const Index samples_number = 3;
    const type TOLERANCE = type(1.0e-4);

    {
        Network network;
        network.add_layer(make_unique<Scaling>(Shape{1}));
        network.compile();

        Scaling* layer = static_cast<Scaling*>(network.get_layer(0).get());
        layer->set_scalers("MeanStandardDeviation");
        layer->set_descriptives({Descriptives(type(2), type(6), type(4), type(2))});

        Tensor2 inputs(samples_number, 1);
        inputs.setValues({{type(2)}, {type(4)}, {type(6)}});

        ForwardPropagation forward_propagation(samples_number, &network);
        vector<TensorView> input_views = { TensorView(inputs.data(), {samples_number, 1}) };
        network.forward_propagate(input_views, forward_propagation, ForwardPropagationMode::Inference);

        TensorView output_view = forward_propagation.get_outputs();
        EXPECT_NEAR(output_view.as<type>()[0], type(-1), TOLERANCE);
        EXPECT_NEAR(output_view.as<type>()[1], type(0), TOLERANCE);
        EXPECT_NEAR(output_view.as<type>()[2], type(1), TOLERANCE);
    }

    {
        Network network;
        network.add_layer(make_unique<Scaling>(Shape{1}));
        network.compile();

        Scaling* layer = static_cast<Scaling*>(network.get_layer(0).get());
        layer->set_scalers("MinimumMaximum");
        layer->set_descriptives({Descriptives(type(2), type(6), type(4), type(2))});

        Tensor2 inputs(samples_number, 1);
        inputs.setValues({{type(2)}, {type(4)}, {type(6)}});

        ForwardPropagation forward_propagation(samples_number, &network);
        vector<TensorView> input_views = { TensorView(inputs.data(), {samples_number, 1}) };
        network.forward_propagate(input_views, forward_propagation, ForwardPropagationMode::Inference);

        TensorView output_view = forward_propagation.get_outputs();
        EXPECT_NEAR(output_view.as<type>()[0], type(-1), TOLERANCE);
        EXPECT_NEAR(output_view.as<type>()[1], type(0), TOLERANCE);
        EXPECT_NEAR(output_view.as<type>()[2], type(1), TOLERANCE);
    }
}

TEST(ScalingLayerTest, ForwardPropagateScalerModes)
{
    const Index samples_number = 3;
    const type TOLERANCE = type(1.0e-4);

    {
        Network network;
        network.add_layer(make_unique<Scaling>(Shape{1}));
        network.compile();

        Scaling* layer = static_cast<Scaling*>(network.get_layer(0).get());
        layer->set_scalers("StandardDeviation");
        layer->set_descriptives({Descriptives(type(2), type(6), type(4), type(2))});

        Tensor2 inputs(samples_number, 1);
        inputs.setValues({{type(2)}, {type(4)}, {type(6)}});

        ForwardPropagation forward_propagation(samples_number, &network);
        vector<TensorView> input_views = { TensorView(inputs.data(), {samples_number, 1}) };
        network.forward_propagate(input_views, forward_propagation, ForwardPropagationMode::Inference);

        TensorView output_view = forward_propagation.get_outputs();
        EXPECT_NEAR(output_view.as<type>()[0], type(1), TOLERANCE);
        EXPECT_NEAR(output_view.as<type>()[1], type(2), TOLERANCE);
        EXPECT_NEAR(output_view.as<type>()[2], type(3), TOLERANCE);
    }

    {
        Network network;
        network.add_layer(make_unique<Scaling>(Shape{1}));
        network.compile();

        Scaling* layer = static_cast<Scaling*>(network.get_layer(0).get());
        layer->set_scalers("Logarithm");

        Tensor2 inputs(samples_number, 1);
        inputs.setValues({{type(1)}, {type(2)}, {type(4)}});

        ForwardPropagation forward_propagation(samples_number, &network);
        vector<TensorView> input_views = { TensorView(inputs.data(), {samples_number, 1}) };
        network.forward_propagate(input_views, forward_propagation, ForwardPropagationMode::Inference);

        TensorView output_view = forward_propagation.get_outputs();
        EXPECT_NEAR(output_view.as<type>()[0], type(0), TOLERANCE);
        EXPECT_NEAR(output_view.as<type>()[1], type(0.6931472), TOLERANCE);
        EXPECT_NEAR(output_view.as<type>()[2], type(1.3862944), TOLERANCE);
    }

    {
        Network network;
        network.add_layer(make_unique<Scaling>(Shape{1}));
        network.compile();

        Scaling* layer = static_cast<Scaling*>(network.get_layer(0).get());
        layer->set_scalers("ImageMinMax");

        Tensor2 inputs(samples_number, 1);
        inputs.setValues({{type(0)}, {type(255)}, {type(510)}});

        ForwardPropagation forward_propagation(samples_number, &network);
        vector<TensorView> input_views = { TensorView(inputs.data(), {samples_number, 1}) };
        network.forward_propagate(input_views, forward_propagation, ForwardPropagationMode::Inference);

        TensorView output_view = forward_propagation.get_outputs();
        EXPECT_NEAR(output_view.as<type>()[0], type(0), TOLERANCE);
        EXPECT_NEAR(output_view.as<type>()[1], type(1), TOLERANCE);
        EXPECT_NEAR(output_view.as<type>()[2], type(2), TOLERANCE);
    }
}
