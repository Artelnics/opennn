// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"

#include "opennn/core/json.h"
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

TEST(ScalingLayerTest, ExposesItsFeatureScalingByRole)
{
    Scaling scaling({1});
    Scaling unscaling(Scaling::Direction::Inverse, {1});

    EXPECT_EQ(scaling.get_scaling_role(), VariableRole::Input);
    EXPECT_EQ(unscaling.get_scaling_role(), VariableRole::Target);

    FeatureScaling configured = scaling.get_feature_scaling();
    configured.descriptives = {Descriptives(1.0f, 3.0f, 2.0f, 1.0f)};
    configured.scalers = {ScalerMethod::MeanStandardDeviation};
    configured.min_range = 0.0f;
    configured.max_range = 1.0f;
    configured.keep_descriptives = true;
    scaling.set_feature_scaling(configured);

    const FeatureScaling& actual = scaling.get_feature_scaling();
    EXPECT_EQ(&actual.scalers, &scaling.get_scalers());
    EXPECT_FALSE(actual.keep_descriptives);
    EXPECT_EQ(actual.scalers, configured.scalers);
    EXPECT_FLOAT_EQ(actual.descriptives[0].minimum, 1.0f);
    EXPECT_FLOAT_EQ(actual.min_range, 0.0f);
    EXPECT_FLOAT_EQ(actual.max_range, 1.0f);
}

TEST(ScalingLayerTest, ReshapingPreservesPredictionsAndSavedConfiguration)
{
    for (const auto direction : {Scaling::Direction::Direct, Scaling::Direction::Inverse})
    {
        Network network;
        auto layer = make_unique<Scaling>(direction, Shape{1}, "temperature");
        Scaling& scaling = *layer;
        network.add_layer(std::move(layer));
        network.compile(Device::CPU);
        scaling.set_feature_scaling({{Descriptives(10, 20, 15, 2)}, {ScalerMethod::MinimumMaximum}, 0, 1});
        MatrixR input(1, 1);
        input(0, 0) = scaling.is_inverse() ? 0.0f : 10.0f;
        const float expected = scaling.is_inverse() ? 10.0f : 0.0f;
        EXPECT_FLOAT_EQ(network.calculate_outputs(input)(0, 0), expected);

        network.set_input_shape({1});
        network.compile(Device::CPU);
        EXPECT_FLOAT_EQ(network.calculate_outputs(input)(0, 0), expected);
        Json document;
        scaling.to_JSON(document);
        Scaling loaded(direction);
        loaded.from_JSON(document);
        EXPECT_EQ(loaded.get_label(), "temperature");
        EXPECT_FLOAT_EQ(loaded.get_min_range(), 0.0f);
        EXPECT_FLOAT_EQ(loaded.get_max_range(), 1.0f);
        ASSERT_EQ(loaded.get_scalers(), vector<ScalerMethod>{ScalerMethod::MinimumMaximum});
        EXPECT_FLOAT_EQ(loaded.get_descriptives().front().minimum, 10.0f);

        scaling.set_input_shape({3});
        EXPECT_EQ(scaling.get_label(), "temperature");
        EXPECT_FLOAT_EQ(scaling.get_min_range(), -1.0f);
        EXPECT_EQ(scaling.get_scalers(), vector<ScalerMethod>(3, scaling.is_inverse()
                  ? ScalerMethod::MinimumMaximum : ScalerMethod::MeanStandardDeviation));
    }
}

// Both directions keep a sequence shape, so a layer writes as many values as it reads.
TEST(ScalingLayerTest, ConstructionAndReshapingUseTheLastDimensionForFeatures)
{
    for (const Shape shape : {Shape{2, 5}, Shape{2, 3, 5}})
    {
        for (const auto direction : {Scaling::Direction::Direct, Scaling::Direction::Inverse})
        {
            Scaling layer(direction, shape);
            EXPECT_EQ(layer.get_input_shape(), shape);
            EXPECT_EQ(layer.get_output_shape(), shape);
            EXPECT_EQ(layer.get_feature_scaling().size(), 5);
        }
        Scaling inverse(Scaling::Direction::Inverse, shape);
        inverse.set_input_shape({7, 5});
        EXPECT_EQ(inverse.get_output_shape(), (Shape{7, 5}));
        EXPECT_EQ(inverse.get_feature_scaling().size(), 5);
        inverse.set_input_shape({});
        EXPECT_EQ(inverse.get_input_shape(), Shape{});
        EXPECT_EQ(inverse.get_feature_scaling().size(), 0);
    }
}

TEST(ScalingLayerTest, UnscalingOfASequenceUnscalesEveryStep)
{
    Network network;
    network.add_layer(make_unique<Scaling>(Scaling::Direction::Inverse, Shape{2, 3}));
    network.compile(Device::CPU);

    auto* unscaling = static_cast<Scaling*>(network.get_layer(0).get());
    unscaling->set_feature_scaling({{Descriptives(0, 2, 1, 1), Descriptives(0, 4, 2, 1), Descriptives(0, 8, 4, 1)},
                                    vector<ScalerMethod>(3, ScalerMethod::MinimumMaximum), 0, 1});

    Tensor3 inputs(1, 2, 3);
    inputs.setConstant(type(1));
    ForwardPropagation forward_propagation(1, &network);
    vector<TensorView> input_views = {TensorView(inputs.data(), {1, 2, 3})};
    network.forward_propagate(input_views, forward_propagation, ForwardPropagationMode::Inference);

    const TensorView output = forward_propagation.get_outputs();
    ASSERT_EQ(output.get_shape(), (Shape{1, 2, 3}));
    EXPECT_EQ(vector<float>(output.as<float>(), output.as<float>() + 6), (vector<float>{2, 4, 8, 2, 4, 8}));
}

// The forward pass follows its plan: an output slot is written even once every scaler is
// None, and a plan without one reads the input directly.
TEST(ScalingLayerTest, ForwardFollowsItsPlanWhenTheScalersChange)
{
    Network network;
    network.add_layer(make_unique<Scaling>(Shape{2}, ScalerMethod::ImageMinMax));
    network.compile(Device::CPU);
    auto* scaling = static_cast<Scaling*>(network.get_layer(0).get());

    Tensor2 inputs(1, 2);
    inputs.setValues({{type(255), type(510)}});
    vector<TensorView> input_views = {TensorView(inputs.data(), {1, 2})};
    const auto outputs = [&](ForwardPropagation& forward_propagation)
    {
        network.forward_propagate(input_views, forward_propagation, ForwardPropagationMode::Inference);
        const TensorView output = forward_propagation.get_outputs();
        return vector<float>(output.as<float>(), output.as<float>() + 2);
    };

    ForwardPropagation planned_with_output(1, &network);
    EXPECT_EQ(outputs(planned_with_output), (vector<float>{1, 2}));
    scaling->set_scalers(ScalerMethod::None);
    EXPECT_EQ(outputs(planned_with_output), (vector<float>{255, 510}));

    ForwardPropagation planned_without_output(1, &network);
    scaling->set_scalers(ScalerMethod::ImageMinMax);
    EXPECT_EQ(outputs(planned_without_output), (vector<float>{255, 510}));
}

// The inverse writes the physical outputs, in FP32 whatever the compute dtype; the
// forward direction writes the network's own dtype. Untrainable, set_is_trainable
// leaves either one frozen, with the same plan.
TEST(ScalingLayerTest, InversePlansAnFp32Output)
{
    for (const auto direction : {Scaling::Direction::Direct, Scaling::Direction::Inverse})
    {
        Scaling layer(direction, {3});
        layer.set_compute_dtype(Type::BF16);
        const Type dtype = layer.is_inverse() ? Type::FP32 : Type::BF16;
        EXPECT_EQ(layer.get_forward_specs(2), (vector<TensorSpec>{{Shape{2, 3}, dtype}}));

        layer.set_is_trainable(true);
        EXPECT_FALSE(layer.get_is_trainable());
        EXPECT_EQ(layer.get_forward_specs(2), (vector<TensorSpec>{{Shape{2, 3}, dtype}}));
    }
}

TEST(ScalingLayerTest, LoadsFrozenWhateverItsSavedTrainableFlag)
{
    for (const auto direction : {Scaling::Direction::Direct, Scaling::Direction::Inverse})
    {
        Scaling saved(direction, {2});
        Json document;
        saved.to_JSON(document);
        document[saved.get_name()].set("Trainable", true);

        Scaling loaded(direction);
        loaded.from_JSON(document);
        EXPECT_FALSE(loaded.get_is_trainable());

        Json written;
        loaded.to_JSON(written);
        EXPECT_FALSE(read_json_bool(&written[loaded.get_name()], "Trainable", true));
    }
}

TEST(ScalingLayerTest, UnknownScalerNameLeavesTheScalersAsTheyWere)
{
    Scaling layer({2}, ScalerMethod::MinimumMaximum);
    EXPECT_THROW(layer.set_scalers(vector<string>{"None", "UnknownMethod"}), runtime_error);
    EXPECT_EQ(layer.get_scalers(), vector<ScalerMethod>(2, ScalerMethod::MinimumMaximum));
}

TEST(ScalingLayerTest, InvalidScalerMethodLeavesTheScalersAsTheyWere)
{
    Scaling layer({2}, ScalerMethod::MinimumMaximum);
    auto config = layer.get_feature_scaling();
    config.scalers[1] = static_cast<ScalerMethod>(42);
    EXPECT_THROW(layer.set_feature_scaling(config), runtime_error);
    EXPECT_EQ(layer.get_scalers(), vector<ScalerMethod>(2, ScalerMethod::MinimumMaximum));
}

// Descriptives are finite with the minimum at most the maximum, set directly or loaded. An
// empty column, as running extremes leave it (+inf over -inf), reads as zeros.
TEST(ScalingLayerTest, RejectsInvalidDescriptivesAndReadsEmptyColumnsAsZeros)
{
    const float infinity = numeric_limits<float>::infinity();
    const float nan = numeric_limits<float>::quiet_NaN();
    const Descriptives valid(1, 3, 2, 1);

    for (const auto direction : {Scaling::Direction::Direct, Scaling::Direction::Inverse})
    {
        Scaling layer(direction, {1});
        layer.set_descriptives({valid});

        for (const Descriptives& invalid : {Descriptives(nan, 3, 2, 1), Descriptives(1, infinity, 2, 1),
                                            Descriptives(1, 3, nan, 1), Descriptives(1, 3, 2, -infinity),
                                            Descriptives(3, 1, 2, 1)})
        {
            EXPECT_THROW(layer.set_descriptives({invalid}), runtime_error);
            EXPECT_FLOAT_EQ(layer.get_descriptives().front().minimum, valid.minimum);
        }

        const auto saved_with = [&](const string& minimum, const string& maximum)
        {
            Json document;
            layer.to_JSON(document);
            Json& body = document[layer.get_name()];
            if (layer.is_inverse())
                body["Neurons"].as_array().front().set("Descriptives", minimum + " " + maximum + " 0 0");
            else
            {
                body.set("Minimums", minimum);
                body.set("Maximums", maximum);
            }
            return document;
        };

        EXPECT_THROW(layer.from_JSON(saved_with("nan", "3")), runtime_error);
        EXPECT_THROW(layer.from_JSON(saved_with("3", "1")), runtime_error);
        EXPECT_FLOAT_EQ(layer.get_descriptives().front().minimum, valid.minimum);

        layer.from_JSON(saved_with("inf", "-inf"));
        const Descriptives& empty = layer.get_descriptives().front();
        EXPECT_EQ(empty.minimum, 0.0f);
        EXPECT_EQ(empty.maximum, 0.0f);
        EXPECT_EQ(empty.mean, 0.0f);
        EXPECT_EQ(empty.standard_deviation, 0.0f);

        layer.set_descriptives({Descriptives(infinity, -infinity, 0, 0)});
        EXPECT_EQ(layer.get_descriptives().front().maximum, 0.0f);
    }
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
              "scaled_x = (x-5.0)/2.0;\n");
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

TEST(ScalingLayerTest, ValidatesRangeBeforeChangingConfiguration)
{
    for (const auto direction : {Scaling::Direction::Direct, Scaling::Direction::Inverse})
    {
        Scaling layer(direction, {1});
        auto config = layer.get_feature_scaling();
        config.min_range = 0;
        config.max_range = EPSILON;
        ASSERT_NO_THROW(layer.set_feature_scaling(config));
        Json saved;
        layer.to_JSON(saved);
        Scaling restored(direction);
        ASSERT_NO_THROW(restored.from_JSON(saved));
        EXPECT_FLOAT_EQ(restored.get_max_range(), EPSILON);
        saved[layer.get_name()].set("MaxRange", 0.0f);
        EXPECT_THROW(restored.from_JSON(saved), runtime_error);
        EXPECT_FLOAT_EQ(restored.get_max_range(), EPSILON);
        for (const float high : {0.0f, nextafter(EPSILON, 0.0f), numeric_limits<float>::infinity()})
        {
            config.max_range = high;
            EXPECT_THROW(layer.set_feature_scaling(config), runtime_error);
            EXPECT_FLOAT_EQ(layer.get_max_range(), EPSILON);
        }
    }
}

// scale_to_bf16 rounds what apply writes, value for value, across tiles of rows and of
// features, for every scaler and a constant feature.
TEST(ScalingLayerTest, ScaleToBf16RoundsWhatApplyWrites)
{
    const vector<ScalerMethod> methods = {ScalerMethod::None, ScalerMethod::MinimumMaximum,
                                          ScalerMethod::MeanStandardDeviation, ScalerMethod::StandardDeviation,
                                          ScalerMethod::Logarithm, ScalerMethod::ImageMinMax};

    for (const auto direction : {Scaling::Direction::Direct, Scaling::Direction::Inverse})
        for (const auto& [rows, features] : {pair<Index, Index>{70, 130}, pair<Index, Index>{2000, 3}})
        {
            Scaling layer(direction, {features});
            auto config = layer.get_feature_scaling();
            for (Index j = 0; j < features; ++j)
            {
                config.scalers[size_t(j)] = methods[size_t(j) % methods.size()];
                config.descriptives[size_t(j)] = j == 1
                    ? Descriptives(5.0f, 5.0f, 5.0f, 0.0f)
                    : Descriptives(2000.0f - float(j), 2030.0f + float(j), 2015.0f, 10.0f + float(j));
            }
            layer.set_feature_scaling(config);

            MatrixR inputs(rows, features);
            for (Index i = 0; i < rows; ++i)
                for (Index j = 0; j < features; ++j)
                    inputs(i, j) = 2000.0f + 0.37f * float(i % 97) + 0.21f * float(j);

            MatrixR scaled(rows, features);
            TensorView scaled_view(scaled.data(), {rows, features});
            layer.apply(TensorView(inputs.data(), {rows, features}), scaled_view);

            vector<uint16_t> rounded(size_t(rows * features));
            layer.scale_to_bf16(inputs.data(), rows * features, rounded.data());

            for (Index k = 0; k < rows * features; ++k)
                ASSERT_EQ(rounded[size_t(k)], float_to_bfloat16_host(scaled.data()[k])) << k;
            EXPECT_THROW(layer.scale_to_bf16(inputs.data(), features + 1, rounded.data()), runtime_error);
        }
}

TEST(ScalingLayerTest, SavedFormatsPreservePredictionsAndRejectPartialUpdates)
{
    const auto columns = Json::parse(R"({
        "Scaling":{"Label":"inputs","InputDimensions":"2","OutputDimensions":"2","Trainable":false,
        "MinRange":-2,"MaxRange":2,"Minimums":"10 -3","Maximums":"20 9","Means":"15 1",
        "StandardDeviations":"5 2","Scalers":"MinimumMaximum MeanStandardDeviation"}})");
    const auto neurons = Json::parse(R"({
        "Unscaling":{"Label":"outputs","InputDimensions":"2","OutputDimensions":"2","Trainable":false,
        "MinRange":-2,"MaxRange":2,"Neurons":[{"Descriptives":"10 20 15 5","Scaler":"MinimumMaximum"},
        {"Descriptives":"-3 9 1 2","Scaler":"MeanStandardDeviation"}]}})");
    MatrixR physical(1, 2), normalized(1, 2);
    physical << 15, 7;
    normalized << 0, 3;
    for (bool inverse : {false, true})
    {
        const auto direction = inverse ? Scaling::Direction::Inverse : Scaling::Direction::Direct;
        Json saved = inverse ? neurons : columns;
        const auto& input = inverse ? normalized : physical;
        const auto& expected = inverse ? physical : normalized;
        for (int load = 0; load < 2; ++load)
        {
            Network network;
            auto layer = make_unique<Scaling>(direction);
            Scaling& scaling = *layer;
            scaling.from_JSON(saved);
            network.add_layer(std::move(layer));
            network.compile(Device::CPU);
            EXPECT_EQ(scaling.get_scalers(), (vector<ScalerMethod>{ScalerMethod::MinimumMaximum,
                                                                   ScalerMethod::MeanStandardDeviation}));
            EXPECT_FLOAT_EQ(scaling.get_min_range(), -2);
            EXPECT_FLOAT_EQ(scaling.get_max_range(), 2);
            EXPECT_TRUE(network.calculate_outputs(input).isApprox(expected));
            Json written;
            scaling.to_JSON(written);
            saved = Json::parse(written.dump());
            auto broken = saved;
            auto& body = broken[scaling.get_name()];
            body.set("MinRange", -8);
            body.set("Label", "invalid");
            body.set("Trainable", true);
            if (inverse) body["Neurons"].as_array().back().set("Descriptives", "0 1 bad 4");
            else body.set("Scalers", "None UnknownMethod");
            for (const string width : {"2", "3"})
            {
                body.set("InputDimensions", width);
                EXPECT_THROW(scaling.from_JSON(broken), runtime_error);
                Json after;
                scaling.to_JSON(after);
                EXPECT_EQ(after.dump(), written.dump());
                EXPECT_TRUE(network.calculate_outputs(input).isApprox(expected));
            }
        }
    }
}
