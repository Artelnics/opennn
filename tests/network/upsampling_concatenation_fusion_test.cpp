// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"

#include "opennn/core/configuration.h"
#include "opennn/network/forward_propagation.h"
#include "opennn/network/layers/concatenation_layer.h"
#include "opennn/network/layers/convolutional_layer.h"
#include "opennn/network/layers/upsampling_layer.h"
#include "opennn/network/network.h"

#ifdef OPENNN_HAS_CUDA
#include "opennn/core/device_backend.h"
#include "tests/common/device_test_helpers.h"
#endif

using namespace opennn;

namespace
{

struct NeckLevel
{
    Index upsampling = -1;
    Index concatenation = -1;
};

}

static constexpr Index side = 8;
static constexpr Index batch_size = 2;

// One top-down level of a YOLO neck, as add_top_down builds it: a strided
// convolution of the skip map is upsampled back to the skip's grid and joined
// with the skip, then a head convolution reads the join. NHWC throughout. The
// head has fewer channels than the skip, so the join holds the most values.
static NeckLevel build_neck(Network& network, Index skip_channels, Index lateral_channels, bool upsampled_first)
{
    const Index skip = network.add_layer(make_unique<Convolutional>(
        Shape{side, side, 3}, Shape{3, 3, 3, skip_channels}, "ReLU", Shape{1, 1}, "Same",
        BatchNormalization::No, "skip"), {-1});
    const Index lateral = network.add_layer(make_unique<Convolutional>(
        Shape{side, side, skip_channels}, Shape{3, 3, skip_channels, lateral_channels}, "ReLU", Shape{2, 2}, "Same",
        BatchNormalization::No, "lateral"), {skip});

    NeckLevel level;
    level.upsampling = network.add_layer(make_unique<Upsampling>(
        network.get_layer(lateral)->get_output_shape(), 2, "upsampling"), {lateral});
    level.concatenation = network.add_layer(make_unique<Concatenation>(
        network.get_layer(skip)->get_output_shape(),
        upsampled_first ? vector<Index>{lateral_channels, skip_channels} : vector<Index>{skip_channels, lateral_channels},
        "concatenation"),
        upsampled_first ? vector<Index>{level.upsampling, skip} : vector<Index>{skip, level.upsampling});

    const Index joined = skip_channels + lateral_channels;
    network.add_layer(make_unique<Convolutional>(
        Shape{side, side, joined}, Shape{1, 1, joined, 2}, "Identity", Shape{1, 1}, "Same",
        BatchNormalization::No, "head"), {level.concatenation});

    network.compile();
    network.set_parameters_random();
    return level;
}

static vector<float> to_host(const TensorView& view)
{
    vector<float> host(size_t(view.size()));
#ifdef OPENNN_HAS_CUDA
    if (view.is_cuda())
    {
        copy_device_to_host_float(view.get_data(), view.get_type(), view.size(), host.data(),
                                  device::get_compute_stream());
        return host;
    }
#endif
    copy_n(view.as<float>(), host.size(), host.data());
    return host;
}

static InferenceShapePolicy retaining(vector<Index> layers)
{
    InferenceShapePolicy policy;
    policy.retained_output_layers = std::move(layers);
    return policy;
}

// At inference the Upsampling writes straight into its channels of the
// Concatenation's output and its own output keeps no room. Retaining that
// output makes a pass write and store it, as an unfused step does; it then
// lives to the end of the pass, which adds nothing to the values live at the
// join, which reads it anyway. Both passes must give the same bits, the
// fused pass must leave the output without its room, which a joined step
// that declined gives back, and the fused plan must be smaller: the join
// holds the upsampling's input instead of its output, four times larger.
// 8 upsampled channels next to 4 take the upsampling's float4 kernel, 6 next
// to 3 its scalar one; the upsampled input comes first or after the skip.
TEST(UpsamplingConcatenationFusion, MatchesTheStoredPassAndPlansNoMoreMemory)
{
    for (const Device device_kind : {Device::CPU, Device::CUDA})
    {
#ifdef OPENNN_HAS_CUDA
        if (device_kind == Device::CUDA && !device::has_cuda_device()) continue;
#else
        if (device_kind == Device::CUDA) continue;
#endif
        for (const auto& [skip_channels, lateral_channels] : {pair<Index, Index>{4, 8}, pair<Index, Index>{3, 6}})
            for (const bool upsampled_first : {true, false})
            {
                SCOPED_TRACE(format("{}, {} + {} channels, upsampled {}", device_kind == Device::CUDA ? "CUDA" : "CPU",
                                    lateral_channels, skip_channels, upsampled_first ? "first" : "second"));

                Configuration::instance().set(device_kind, Type::FP32);
                Network network;
                const NeckLevel level = build_neck(network, skip_channels, lateral_channels, upsampled_first);
                const Index last = network.get_layers_number() - 1;

                Tensor4 inputs(batch_size, side, side, 3);
                inputs.setRandom();
                const vector<TensorView> views{TensorView(inputs.data(), {batch_size, side, side, 3})};

                ForwardPropagation fused(batch_size, &network, ForwardPropagationMode::Inference,
                                         retaining({level.concatenation}));
                ForwardPropagation stored(batch_size, &network, ForwardPropagationMode::Inference,
                                          retaining({level.upsampling, level.concatenation}));
                ASSERT_TRUE(fused.output_holds_only_scratch(level.upsampling));
                ASSERT_FALSE(stored.output_may_stay_unwritten(level.upsampling));
                EXPECT_LT(fused.arena.byte_size(), stored.arena.byte_size());

                network.forward_propagate(views, fused, ForwardPropagationMode::Inference);
                network.forward_propagate(views, stored, ForwardPropagationMode::Inference);
                ASSERT_TRUE(fused.output_holds_only_scratch(level.upsampling));

                for (const Index layer : {level.concatenation, last})
                {
                    const vector<float> expected = to_host(stored.slots[size_t(layer)].back());
                    const vector<float> output = to_host(fused.slots[size_t(layer)].back());
                    ASSERT_EQ(output.size(), expected.size());
                    for (size_t i = 0; i < expected.size(); ++i)
                        ASSERT_EQ(output[i], expected[i]) << "layer " << layer << ", element " << i;
                }
            }
    }

    Configuration::instance().set(Device::CPU, Type::FP32);
}

// A Concatenation that reads a network input runs its own step, which binds
// that input, so the Upsampling before it still writes its own output.
TEST(UpsamplingConcatenationFusion, AJoinOfANetworkInputRunsItsOwnStep)
{
    Configuration::instance().set(Device::CPU, Type::FP32);
    constexpr Index half = side / 2;
    Network network;
    const Index upsampling = network.add_layer(make_unique<Upsampling>(Shape{half, half, 4}, 2), {-1});
    network.add_layer(make_unique<Concatenation>(Shape{side, side, 3}, vector<Index>{4, 3}), {upsampling, -2});
    network.compile();

    Tensor4 low(batch_size, half, half, 4);
    Tensor4 high(batch_size, side, side, 3);
    low.setRandom();
    high.setRandom();

    ForwardPropagation forward_propagation(batch_size, &network, ForwardPropagationMode::Inference);
    EXPECT_FALSE(forward_propagation.output_may_stay_unwritten(upsampling));
    network.forward_propagate({TensorView(low.data(), {batch_size, half, half, 4}),
                               TensorView(high.data(), {batch_size, side, side, 3})},
                              forward_propagation, ForwardPropagationMode::Inference);

    const float* output = forward_propagation.get_outputs().as<float>();
    for (Index pixel = 0; pixel < batch_size * side * side; ++pixel)
    {
        const float* joined = output + pixel * 7;
        const Index low_pixel = pixel / side / 2 * half + pixel % side / 2;
        EXPECT_TRUE(equal(joined, joined + 4, low.data() + low_pixel * 4)) << "pixel " << pixel;
        EXPECT_TRUE(equal(joined + 4, joined + 7, high.data() + pixel * 3)) << "pixel " << pixel;
    }
}

#ifdef OPENNN_HAS_CUDA

// The fused step is captured with the rest of the pass: every replay of the
// graph gives the bits of the eager pass that stores the upsampled output, and
// the passes up to the capture ran the joined step, so that output still has
// no room of its own.
TEST(UpsamplingConcatenationFusion, CudaGraphReplayMatchesTheStoredPass)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";

    Configuration::instance().set(Device::CUDA, Type::FP32);
    Network network;
    const NeckLevel level = build_neck(network, 4, 8, true);

    Tensor4 inputs(batch_size, side, side, 3);
    inputs.setRandom();
    const opennn_test::DeviceBlock device_inputs(inputs.data(), inputs.size());
    const TensorView input_view = device_inputs.view({batch_size, side, side, 3});

    ForwardPropagation stored(batch_size, &network, ForwardPropagationMode::Inference,
                              retaining({level.upsampling}));
    const vector<float> expected = to_host(network.calculate_outputs_resident({input_view}, stored, true));

    ForwardPropagation fused(batch_size, &network, ForwardPropagationMode::Inference);
    ASSERT_TRUE(fused.output_holds_only_scratch(level.upsampling));
    fused.set_cuda_graph(true);
    network.calculate_outputs_resident({input_view}, fused, true);
    network.calculate_outputs_resident({input_view}, fused, false);
    ASSERT_TRUE(fused.get_cuda_graph());
    ASSERT_TRUE(fused.output_holds_only_scratch(level.upsampling));

    for (int replay = 0; replay < 3; ++replay)
    {
        const vector<float> output = to_host(network.calculate_outputs_resident({input_view}, fused, false));
        ASSERT_EQ(output.size(), expected.size());
        for (size_t i = 0; i < expected.size(); ++i)
            ASSERT_EQ(output[i], expected[i]) << "replay " << replay << ", element " << i;
    }

    Configuration::instance().set(Device::CPU, Type::FP32);
}

#endif
