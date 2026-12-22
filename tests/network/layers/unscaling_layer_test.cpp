// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"

#include "opennn/core/statistics.h"
#include "opennn/core/tensor_types.h"
#include "opennn/network/layers/scaling_layer.h"
#include "opennn/network/network.h"

using namespace opennn;

TEST(UnscalingTest, DefaultConstructor)
{
    Scaling unscaling_layer(Scaling::Direction::Inverse);

    EXPECT_EQ(unscaling_layer.get_name(), "Unscaling");
    EXPECT_EQ(unscaling_layer.get_input_shape(), Shape{ 0 });
    EXPECT_EQ(unscaling_layer.get_output_shape(), Shape{ 0 });
}

TEST(UnscalingTest, GeneralConstructor)
{
    Scaling unscaling_layer(Scaling::Direction::Inverse, { 3 });

    EXPECT_EQ(unscaling_layer.get_input_shape(), Shape{ 3 });
    EXPECT_EQ(unscaling_layer.get_output_shape(), Shape{ 3 });
    EXPECT_EQ(unscaling_layer.get_name(), "Unscaling");
}

TEST(UnscalingTest, ForwardPropagate)
{
    Index inputs_number;
    Index samples_number;
    const type TOLERANCE = type(1e-4);

    {
        inputs_number = 3;
        samples_number = 1;

        Network network;
        network.add_layer(make_unique<Scaling>(Scaling::Direction::Inverse, Shape{inputs_number}));
        network.compile();

        Scaling* layer = static_cast<Scaling*>(network.get_layer(0).get());
        layer->set_scalers("None");

        Tensor2 data_to_unscale(samples_number, inputs_number);
        data_to_unscale.setConstant(type(10));

        ForwardPropagation forward_propagation(samples_number, &network);
        vector<TensorView> input_views = { TensorView(data_to_unscale.data(), {samples_number, inputs_number}) };
        network.forward_propagate(input_views, forward_propagation, ForwardPropagationMode::Inference);

        TensorView output_view = forward_propagation.get_outputs();

        EXPECT_NEAR(output_view.as<type>()[0], type(10), TOLERANCE);
        EXPECT_NEAR(output_view.as<type>()[1], type(10), TOLERANCE);
        EXPECT_NEAR(output_view.as<type>()[2], type(10), TOLERANCE);
    }

    {
        inputs_number = 1;
        samples_number = 3;

        Network network;
        network.add_layer(make_unique<Scaling>(Scaling::Direction::Inverse, Shape{inputs_number}));
        network.compile();

        Scaling* layer = static_cast<Scaling*>(network.get_layer(0).get());
        layer->set_scalers("MinimumMaximum");

        MatrixR original_data(samples_number, inputs_number);
        original_data << type(2), type(4), type(6);

        vector<Descriptives> actual_descriptives = descriptives(original_data);
        layer->set_descriptives(actual_descriptives);

        MatrixR scaled_data(samples_number, inputs_number);
        scaled_data << type(-1), type(0), type(1);

        ForwardPropagation forward_propagation(samples_number, &network);
        vector<TensorView> input_views = { TensorView(scaled_data.data(), {samples_number, inputs_number}) };
        network.forward_propagate(input_views, forward_propagation, ForwardPropagationMode::Inference);

        TensorView output_view = forward_propagation.get_outputs();

        EXPECT_NEAR(output_view.as<type>()[0], original_data(0, 0), TOLERANCE);
        EXPECT_NEAR(output_view.as<type>()[1], original_data(1, 0), TOLERANCE);
        EXPECT_NEAR(output_view.as<type>()[2], original_data(2, 0), TOLERANCE);
    }
}
