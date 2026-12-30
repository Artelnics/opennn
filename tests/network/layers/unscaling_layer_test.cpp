// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"
#include "tests/common/device_test_helpers.h"

#include "opennn/core/configuration.h"
#include "opennn/core/device_backend.h"
#include "opennn/core/statistics.h"
#include "opennn/core/tensor_types.h"
#include "opennn/network/layers/clamping_layer.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/network/layers/scaling_layer.h"
#include "opennn/network/network.h"

using namespace opennn;

TEST(UnscalingTest, DefaultConstructor)
{
    Scaling unscaling_layer(Scaling::Direction::Inverse);

    EXPECT_EQ(unscaling_layer.get_name(), "Unscaling");
    EXPECT_EQ(unscaling_layer.get_input_shape(), Shape{});
    EXPECT_EQ(unscaling_layer.get_output_shape(), Shape{});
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

#ifdef OPENNN_HAS_CUDA

// A BF16 network keeps its physical outputs in FP32, so they match an FP32 network's.
// BF16 keeps 8 significant bits: stored in it, these outputs near 1000 would land on
// multiples of 4 and 8 (1012, 1040, 1064, 1088).
TEST(UnscalingTest, Bf16NetworkOutputsMatchFp32)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    if (device::cuda_compute_capability() < 80) GTEST_SKIP() << "BF16 needs compute capability 8.0.";

    // Exact in BF16, as are the Dense outputs x + 1, which the Unscaling maps to
    // 1012.5, 1037.5, 1062.5 and 1087.5.
    const vector<float> inputs = {-1.75f, -1.25f, -0.75f, -0.25f};
    const Index samples = Index(inputs.size());
    const opennn_test::DeviceBlock device_inputs(inputs);

    const auto outputs = [&](Type dtype, Clamping::ClampingMethod method)
    {
        Configuration::instance().set(Device::CUDA, dtype);

        Network network;
        network.add_layer(make_unique<opennn::Dense>(Shape{1}, Shape{1}, "Identity"));
        network.add_layer(make_unique<Scaling>(Scaling::Direction::Inverse, Shape{1}));
        network.add_layer(make_unique<Clamping>(Shape{1}, method));
        network.compile();

        // A weight and a bias of 1, whichever comes first.
        network.set_parameters(VectorR::Ones(network.get_parameters_buffer_size()));
        static_cast<Scaling*>(network.get_layer(1).get())->set_descriptives({Descriptives(1000, 1100, 1050, 30)});
        auto* clamping = static_cast<Clamping*>(network.get_layer(2).get());
        clamping->set_lower_bound(0, 1020);
        clamping->set_upper_bound(0, 1080);

        ForwardPropagation forward_propagation(samples, &network, ForwardPropagationMode::Inference);
        const TensorView output =
            network.calculate_outputs_resident({device_inputs.view({samples, 1})}, forward_propagation, true);

        EXPECT_EQ(output.get_type(), Type::FP32);
        // Without clamping, the output is the Unscaling's own.
        if (method == Clamping::ClampingMethod::NoClamping)
            EXPECT_EQ(output.get_data(), forward_propagation.slots[1].back().get_data());

        vector<float> host(size_t(output.size()));
        device::synchronize();
        copy_device_to_host_float(output.get_data(), output.get_type(), output.size(), host.data(),
                                  device::get_compute_stream());
        return host;
    };

    for (const auto method : {Clamping::ClampingMethod::NoClamping, Clamping::ClampingMethod::Clamping})
    {
        const bool clamps = method == Clamping::ClampingMethod::Clamping;
        SCOPED_TRACE(clamps ? "Clamping" : "NoClamping");

        const vector<float> expected = clamps ? vector<float>{1020.0f, 1037.5f, 1062.5f, 1080.0f}
                                              : vector<float>{1012.5f, 1037.5f, 1062.5f, 1087.5f};
        EXPECT_EQ(outputs(Type::FP32, method), expected);
        EXPECT_EQ(outputs(Type::BF16, method), expected);
    }
}

#endif
