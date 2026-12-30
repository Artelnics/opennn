// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"
#include "tests/common/numerical_derivatives.h"

#include <fstream>
#include <sstream>

#include "opennn/network/layers/concatenation_layer.h"
#include "opennn/network/layers/convolutional_layer.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/network/layers/flatten_layer.h"
#include "opennn/network/layers/upsampling_layer.h"
#include "opennn/dataset/tabular_dataset.h"
#include "opennn/network/network.h"
#include "opennn/training/loss.h"

#ifdef OPENNN_HAS_CUDA
#include "tests/common/device_test_helpers.h"
#include "opennn/network/layers/kernel_concat.cuh"
#endif

using namespace opennn;

class ConcatenationLayerTest : public ::testing::Test
{
protected:
    const Index height = 3;
    const Index width = 2;
    const Index channels_a = 2;
    const Index channels_b = 3;
    const Shape input_shape{ height, width, channels_a };
    const vector<Index> per_input_channels{ channels_a, channels_b };
};

TEST_F(ConcatenationLayerTest, Constructor)
{
    Concatenation concatenation(input_shape, per_input_channels, "concat");

    EXPECT_EQ(concatenation.get_input_shape(), input_shape);
    EXPECT_EQ(concatenation.get_sources_number(), 2);
    EXPECT_EQ(concatenation.get_name(), "Concatenation");
    EXPECT_EQ(concatenation.get_label(), "concat");

    const Shape output_shape = concatenation.get_output_shape();
    ASSERT_EQ(output_shape.get_rank(), 3);
    EXPECT_EQ(output_shape[0], height);
    EXPECT_EQ(output_shape[1], width);
    EXPECT_EQ(output_shape[2], channels_a + channels_b);
}

TEST_F(ConcatenationLayerTest, OutputChannelsAreSumOfInputChannels)
{
    Concatenation concatenation(Shape{ 4, 5, 7 }, vector<Index>{ 1, 6, 2 }, "concat");

    EXPECT_EQ(concatenation.get_sources_number(), 3);

    const Shape output_shape = concatenation.get_output_shape();
    ASSERT_EQ(output_shape.get_rank(), 3);
    EXPECT_EQ(output_shape[0], 4);
    EXPECT_EQ(output_shape[1], 5);
    EXPECT_EQ(output_shape[2], 9);
}

TEST_F(ConcatenationLayerTest, NonPositiveChannelCountsAreRejected)
{
    EXPECT_ANY_THROW(Concatenation(input_shape, vector<Index>({channels_a, 0})));
    EXPECT_ANY_THROW(Concatenation(input_shape, vector<Index>({-1, channels_b})));
}

TEST_F(ConcatenationLayerTest, DefaultConstructorHasEmptyOutput)
{
    Concatenation concatenation;

    EXPECT_TRUE(concatenation.get_output_shape().empty());
    EXPECT_EQ(concatenation.get_sources_number(), 0);
}

TEST_F(ConcatenationLayerTest, ForwardPropagateConcatenatesAlongChannels)
{
    const Index batch_size = 2;

    Network network;
    network.add_layer(make_unique<Concatenation>(input_shape, per_input_channels, "concat"),
                             vector<Index>{ -1, -2 });
    network.compile();

    Tensor4 inputs_a(batch_size, height, width, channels_a);
    Tensor4 inputs_b(batch_size, height, width, channels_b);

    for (Index i = 0; i < inputs_a.size(); ++i)
        inputs_a.data()[i] = float(i);
    for (Index i = 0; i < inputs_b.size(); ++i)
        inputs_b.data()[i] = float(1000 + i);

    ForwardPropagation forward_propagation(batch_size, &network);
    vector<TensorView> input_views = {
        TensorView(inputs_a.data(), { batch_size, height, width, channels_a }),
        TensorView(inputs_b.data(), { batch_size, height, width, channels_b })
    };
    network.forward_propagate(input_views, forward_propagation, ForwardPropagationMode::Inference);

    TensorView output_view = forward_propagation.get_outputs();
    const Shape& output_dims = output_view.get_shape();

    ASSERT_EQ(output_dims.get_rank(), 4);
    EXPECT_EQ(output_dims[0], batch_size);
    EXPECT_EQ(output_dims[1], height);
    EXPECT_EQ(output_dims[2], width);
    EXPECT_EQ(output_dims[3], channels_a + channels_b);

    const Index total_channels = channels_a + channels_b;
    const float* output_data = output_view.as<type>();
    const float* a_data = inputs_a.data();
    const float* b_data = inputs_b.data();

    for (Index b = 0; b < batch_size; ++b)
        for (Index h = 0; h < height; ++h)
            for (Index w = 0; w < width; ++w)
            {
                const Index out_base = ((b * height + h) * width + w) * total_channels;
                const Index a_base = ((b * height + h) * width + w) * channels_a;
                const Index b_base = ((b * height + h) * width + w) * channels_b;

                for (Index c = 0; c < channels_a; ++c)
                    EXPECT_NEAR(output_data[out_base + c], a_data[a_base + c], 1e-6f);

                for (Index c = 0; c < channels_b; ++c)
                    EXPECT_NEAR(output_data[out_base + channels_a + c], b_data[b_base + c], 1e-6f);
            }
}

TEST_F(ConcatenationLayerTest, ForwardPropagateThreeInputs)
{
    const Index batch_size = 1;
    const Index c0 = 1;
    const Index c1 = 2;
    const Index c2 = 1;
    const Index total_channels = c0 + c1 + c2;

    Network network;
    network.add_layer(make_unique<Concatenation>(Shape{ height, width, c0 },
                                                        vector<Index>{ c0, c1, c2 }, "concat"),
                             vector<Index>{ -1, -2, -3 });
    network.compile();

    Tensor4 in0(batch_size, height, width, c0);
    Tensor4 in1(batch_size, height, width, c1);
    Tensor4 in2(batch_size, height, width, c2);
    in0.setConstant(10.0f);
    in1.setConstant(20.0f);
    in2.setConstant(30.0f);

    ForwardPropagation forward_propagation(batch_size, &network);
    vector<TensorView> input_views = {
        TensorView(in0.data(), { batch_size, height, width, c0 }),
        TensorView(in1.data(), { batch_size, height, width, c1 }),
        TensorView(in2.data(), { batch_size, height, width, c2 })
    };
    network.forward_propagate(input_views, forward_propagation, ForwardPropagationMode::Inference);

    TensorView output_view = forward_propagation.get_outputs();

    ASSERT_EQ(output_view.get_shape().get_rank(), 4);
    EXPECT_EQ(output_view.get_shape()[3], total_channels);

    const float* output_data = output_view.as<type>();

    for (Index h = 0; h < height; ++h)
        for (Index w = 0; w < width; ++w)
        {
            const Index out_base = (h * width + w) * total_channels;
            EXPECT_NEAR(output_data[out_base + 0], 10.0f, 1e-6f);
            EXPECT_NEAR(output_data[out_base + 1], 20.0f, 1e-6f);
            EXPECT_NEAR(output_data[out_base + 2], 20.0f, 1e-6f);
            EXPECT_NEAR(output_data[out_base + 3], 30.0f, 1e-6f);
        }
}

TEST_F(ConcatenationLayerTest, LegacyConcatenateTagLoads)
{
    const Index batch_size = 2;

    Network network;
    network.add_layer(make_unique<Concatenation>(input_shape, per_input_channels, "concat"),
                             vector<Index>{ -1, -2 });
    network.compile();

    Tensor4 inputs_a(batch_size, height, width, channels_a);
    Tensor4 inputs_b(batch_size, height, width, channels_b);
    for (Index i = 0; i < inputs_a.size(); ++i)
        inputs_a.data()[i] = float(i);
    for (Index i = 0; i < inputs_b.size(); ++i)
        inputs_b.data()[i] = float(1000 + i);

    auto make_inputs = [&]() {
        return vector<TensorView>{
            TensorView(inputs_a.data(), { batch_size, height, width, channels_a }),
            TensorView(inputs_b.data(), { batch_size, height, width, channels_b })
        };
    };

    ForwardPropagation forward_before(batch_size, &network);
    vector<TensorView> inputs_before = make_inputs();
    network.forward_propagate(inputs_before, forward_before, ForwardPropagationMode::Inference);
    const TensorView out_before = forward_before.get_outputs();
    const vector<float> expected(out_before.as<float>(), out_before.as<float>() + out_before.size());

    const string path = (filesystem::temp_directory_path() / "opennn_concat_legacy_tag.json").string();
    network.save(path);

    {
        ifstream in(path);
        stringstream buffer;
        buffer << in.rdbuf();
        string text = buffer.str();
        const size_t at = text.find("\"Concatenation\"");
        ASSERT_NE(at, string::npos);
        text.replace(at, string("\"Concatenation\"").size(), "\"Concatenate\"");
        ofstream out(path);
        out << text;
    }

    Network loaded;
    loaded.load(path);

    const auto* concatenation = dynamic_cast<const Concatenation*>(loaded.get_layer(Index(0)).get());
    ASSERT_NE(concatenation, nullptr);
    EXPECT_EQ(concatenation->get_name(), "Concatenation");
    EXPECT_EQ(concatenation->get_sources_number(), 2);

    ForwardPropagation forward_after(batch_size, &loaded);
    vector<TensorView> inputs_after = make_inputs();
    loaded.forward_propagate(inputs_after, forward_after, ForwardPropagationMode::Inference);
    const TensorView out_after = forward_after.get_outputs();

    ASSERT_EQ(out_after.size(), Index(expected.size()));
    for (Index i = 0; i < out_after.size(); ++i)
        EXPECT_NEAR(out_after.as<float>()[i], expected[size_t(i)], 1.0e-6f);

    error_code file_error;
    filesystem::remove(path, file_error);
    filesystem::remove(filesystem::path(path).replace_extension(".bin"), file_error);
}

TEST_F(ConcatenationLayerTest, ConcatBackwardGradientMatchesNumerical)
{
    const Index samples_number = 4;
    const Index targets_number = 2;

    const Index in_height = 3;
    const Index in_width = 3;
    const Index in_channels = 2;
    const Shape data_input_shape{ in_height, in_width, in_channels };

    const Index branch_a_channels = 2;
    const Index branch_b_channels = 3;

    TabularDataset dataset(samples_number, data_input_shape, { targets_number });
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    Network network;

    const Index branch_a_index = network.add_layer(make_unique<Convolutional>(data_input_shape,
                                                                                     Shape{ 1, 1, in_channels, branch_a_channels },
                                                                                     "Identity", Shape{ 1, 1 }, "Same", BatchNormalization::Yes,
                                                                                     "branch_a"),
                                                          vector<Index>{ -1 });

    const Index branch_b_index = network.add_layer(make_unique<Convolutional>(data_input_shape,
                                                                                     Shape{ 1, 1, in_channels, branch_b_channels },
                                                                                     "Identity", Shape{ 1, 1 }, "Same", BatchNormalization::Yes,
                                                                                     "branch_b"),
                                                          vector<Index>{ -1 });

    const Index concat_index = network.add_layer(make_unique<Concatenation>(Shape{ in_height, in_width, branch_a_channels },
                                                                                   vector<Index>{ branch_a_channels, branch_b_channels },
                                                                                   "concat"),
                                                        vector<Index>{ branch_a_index, branch_b_index });

    network.add_layer(make_unique<Flatten>(network.get_layer(concat_index)->get_output_shape()),
                             vector<Index>{ concat_index });

    network.add_layer(make_unique<opennn::Dense>(network.get_output_shape(),
                                                        Shape{ targets_number }, "Identity"));

    network.compile();
    network.set_parameters_random();

    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);

    const VectorR gradient = calculate_gradient(loss);
    const VectorR numerical_gradient = calculate_numerical_gradient(loss);

    EXPECT_LT((gradient - numerical_gradient).array().abs().maxCoeff(), type(1.0e-3));
}

TEST_F(ConcatenationLayerTest, SetStoresGeometry)
{
    Concatenation layer;
    layer.set(input_shape, per_input_channels, "concat");

    const auto specs = layer.get_backward_specs(1);
    ASSERT_EQ(specs.size(), 2u);
    EXPECT_EQ(specs[0].shape, Shape({1, height, width, channels_a}));
    EXPECT_EQ(specs[1].shape, Shape({1, height, width, channels_b}));
}

TEST(ConcatenationPropagationTest, ForwardConcatenatesChannels)
{
    const Index batch_size = 2;
    const Index height = 1;
    const Index width = 1;
    const vector<Index> per_input_channels = {2, 3};
    const Index total_channels = 5;

    Tensor4 input_a(batch_size, height, width, 2);
    Tensor4 input_b(batch_size, height, width, 3);

    for (Index i = 0; i < input_a.size(); ++i) input_a.data()[i] = float(i + 1);
    for (Index i = 0; i < input_b.size(); ++i) input_b.data()[i] = float(100 + i);

    Tensor4 output(batch_size, height, width, total_channels);
    output.setConstant(-1.0f);

    ForwardPropagation fp;
    fp.inputs.resize(1);
    fp.slots.resize(1);

    fp.inputs[0] = {
        TensorView(input_a.data(), {batch_size, height, width, 2}),
        TensorView(input_b.data(), {batch_size, height, width, 3})
    };

    fp.slots[0].resize(2);
    fp.slots[0][1] = TensorView(output.data(), {batch_size, height, width, total_channels});

    Concatenation layer({height, width, per_input_channels.front()}, per_input_channels);
    layer.forward_propagate(fp, 0, ForwardPropagationMode::Inference);

    EXPECT_NEAR(output.data()[0], input_a.data()[0], 1e-6f);
    EXPECT_NEAR(output.data()[1], input_a.data()[1], 1e-6f);
    EXPECT_NEAR(output.data()[2], input_b.data()[0], 1e-6f);
    EXPECT_NEAR(output.data()[3], input_b.data()[1], 1e-6f);
    EXPECT_NEAR(output.data()[4], input_b.data()[2], 1e-6f);

    EXPECT_NEAR(output.data()[5], input_a.data()[2], 1e-6f);
    EXPECT_NEAR(output.data()[6], input_a.data()[3], 1e-6f);
    EXPECT_NEAR(output.data()[7], input_b.data()[3], 1e-6f);
    EXPECT_NEAR(output.data()[8], input_b.data()[4], 1e-6f);
    EXPECT_NEAR(output.data()[9], input_b.data()[5], 1e-6f);
}

TEST(ConcatenationPropagationTest, ForwardSpatialLayout)
{
    const Index batch_size = 1;
    const Index height = 2;
    const Index width = 2;
    const vector<Index> per_input_channels = {1, 1};
    const Index total_channels = 2;

    Tensor4 input_a(batch_size, height, width, 1);
    Tensor4 input_b(batch_size, height, width, 1);

    for (Index i = 0; i < input_a.size(); ++i) input_a.data()[i] = float(i);
    for (Index i = 0; i < input_b.size(); ++i) input_b.data()[i] = float(10 + i);

    Tensor4 output(batch_size, height, width, total_channels);
    output.setConstant(-1.0f);

    ForwardPropagation fp;
    fp.inputs.resize(1);
    fp.slots.resize(1);

    fp.inputs[0] = {
        TensorView(input_a.data(), {batch_size, height, width, 1}),
        TensorView(input_b.data(), {batch_size, height, width, 1})
    };

    fp.slots[0].resize(2);
    fp.slots[0][1] = TensorView(output.data(), {batch_size, height, width, total_channels});

    Concatenation layer({height, width, per_input_channels.front()}, per_input_channels);
    layer.forward_propagate(fp, 0, ForwardPropagationMode::Inference);

    for (Index spatial = 0; spatial < height * width; ++spatial)
    {
        EXPECT_NEAR(output.data()[spatial * total_channels + 0], input_a.data()[spatial], 1e-6f);
        EXPECT_NEAR(output.data()[spatial * total_channels + 1], input_b.data()[spatial], 1e-6f);
    }
}

TEST(ConcatenationPropagationTest, ForwardRejectsAnInputOfTheWrongSize)
{
    Tensor4 input_a(1, 1, 1, 2);
    Tensor4 input_b(1, 1, 1, 2);
    Tensor4 output(1, 1, 1, 5);
    input_a.setZero();
    input_b.setZero();

    ForwardPropagation fp;
    fp.inputs = {{TensorView(input_a.data(), {1, 1, 1, 2}), TensorView(input_b.data(), {1, 1, 1, 2})}};
    fp.slots = {{TensorView{}, TensorView(output.data(), {1, 1, 1, 5})}};

    Concatenation layer({1, 1, 2}, {2, 3});
    EXPECT_ANY_THROW(layer.forward_propagate(fp, 0, ForwardPropagationMode::Inference));
}

TEST(ConcatenationPropagationTest, BackwardSplitsDelta)
{
    const Index batch_size = 2;
    const Index height = 1;
    const Index width = 1;
    const vector<Index> per_input_channels = {2, 3};
    const Index total_channels = 5;

    Tensor4 output_delta(batch_size, height, width, total_channels);
    for (Index i = 0; i < output_delta.size(); ++i) output_delta.data()[i] = float(i + 1);

    Tensor4 delta_a(batch_size, height, width, 2);
    Tensor4 delta_b(batch_size, height, width, 3);
    delta_a.setConstant(0.0f);
    delta_b.setConstant(0.0f);

    Network network;
    network.add_layer(make_unique<Concatenation>(Shape{height, width, per_input_channels.front()}, per_input_channels),
                      {-1, -2});
    network.compile();

    Loss loss(&network, nullptr);

    BackPropagation bp(batch_size, loss);

    bp.output_deltas[0] = TensorView(output_delta.data(), {batch_size, height, width, total_channels});

    bp.slots[0].assign(3, TensorView());
    bp.slots[0][1] = TensorView(delta_a.data(), {batch_size, height, width, 2});
    bp.slots[0][2] = TensorView(delta_b.data(), {batch_size, height, width, 3});

    ForwardPropagation fp;
    network.get_layer(0)->back_propagate(fp, bp, 0);

    EXPECT_NEAR(delta_a.data()[0], output_delta.data()[0], 1e-6f);
    EXPECT_NEAR(delta_a.data()[1], output_delta.data()[1], 1e-6f);
    EXPECT_NEAR(delta_b.data()[0], output_delta.data()[2], 1e-6f);
    EXPECT_NEAR(delta_b.data()[1], output_delta.data()[3], 1e-6f);
    EXPECT_NEAR(delta_b.data()[2], output_delta.data()[4], 1e-6f);

    EXPECT_NEAR(delta_a.data()[2], output_delta.data()[5], 1e-6f);
    EXPECT_NEAR(delta_a.data()[3], output_delta.data()[6], 1e-6f);
    EXPECT_NEAR(delta_b.data()[3], output_delta.data()[7], 1e-6f);
    EXPECT_NEAR(delta_b.data()[4], output_delta.data()[8], 1e-6f);
    EXPECT_NEAR(delta_b.data()[5], output_delta.data()[9], 1e-6f);
}

TEST(ConcatenationPropagationTest, BackwardSkipsEmptyInputDelta)
{
    const Index batch_size = 1;
    const Index height = 1;
    const Index width = 1;
    const vector<Index> per_input_channels = {2, 2};
    const Index total_channels = 4;

    Tensor4 output_delta(batch_size, height, width, total_channels);
    for (Index i = 0; i < output_delta.size(); ++i) output_delta.data()[i] = float(i + 1);

    Tensor4 delta_b(batch_size, height, width, 2);
    delta_b.setConstant(0.0f);

    Network network;
    network.add_layer(make_unique<Concatenation>(Shape{height, width, per_input_channels.front()}, per_input_channels),
                      {-1, -2});
    network.compile();

    Loss loss(&network, nullptr);

    BackPropagation bp(batch_size, loss);

    bp.output_deltas[0] = TensorView(output_delta.data(), {batch_size, height, width, total_channels});

    bp.slots[0].assign(3, TensorView());
    bp.slots[0][1] = TensorView();
    bp.slots[0][2] = TensorView(delta_b.data(), {batch_size, height, width, 2});

    ForwardPropagation fp;
    network.get_layer(0)->back_propagate(fp, bp, 0);

    EXPECT_NEAR(delta_b.data()[0], output_delta.data()[2], 1e-6f);
    EXPECT_NEAR(delta_b.data()[1], output_delta.data()[3], 1e-6f);
}

// Layer 0 is an Upsampling and layer 1 joins a skip input with its output,
// which is never written, so it holds a poison here: the joined step writes
// the upsampled values into their channels, after the skip's, and must give
// the bits of upsampling first and joining after. It declines, writing
// nothing, when the Upsampling's output is not one of its inputs.
TEST(ConcatenationPropagationTest, ForwardWithUpsamplingFillsItsChannelsDirectly)
{
    const Index batch_size = 2;
    const Index height = 2;
    const Index width = 3;
    const Index scale = 2;
    const Index upsampled_channels = 3;
    const Index skip_channels = 2;
    const Shape grid{batch_size, height * scale, width * scale};

    Tensor4 lateral(batch_size, height, width, upsampled_channels);
    Tensor4 skip(batch_size, height * scale, width * scale, skip_channels);
    Tensor4 upsampled(batch_size, height * scale, width * scale, upsampled_channels);
    lateral.setRandom();
    skip.setRandom();
    upsampled.setConstant(NAN);

    const Upsampling upsampling({height, width, upsampled_channels}, scale);
    Concatenation concatenation({height * scale, width * scale, skip_channels}, {skip_channels, upsampled_channels});
    const TensorView skip_view(skip.data(), Shape(grid).append({skip_channels}));
    const TensorView upsampled_view(upsampled.data(), Shape(grid).append({upsampled_channels}));
    const Shape output_shape = Shape(grid).append({skip_channels + upsampled_channels});

    vector<float> expected(size_t(output_shape.size()));
    {
        Tensor4 stored(batch_size, height * scale, width * scale, upsampled_channels);
        upsampling.upsample(TensorView(lateral.data(), {batch_size, height, width, upsampled_channels}),
                            stored.data(), upsampled_channels);
        ForwardPropagation fp;
        fp.inputs = {{skip_view, TensorView(stored.data(), upsampled_view.get_shape())}};
        fp.slots = {{TensorView{}, TensorView(expected.data(), output_shape)}};
        concatenation.forward_propagate(fp, 0, ForwardPropagationMode::Inference);
    }

    vector<float> output(expected.size(), -1.0f);
    ForwardPropagation fp;
    fp.inputs = {{TensorView(lateral.data(), {batch_size, height, width, upsampled_channels})},
                 {skip_view, upsampled_view}};
    fp.slots = {{TensorView{}, upsampled_view}, {TensorView{}, TensorView(output.data(), output_shape)}};
    ASSERT_TRUE(concatenation.forward_propagate_with_upsampling(fp, 1, upsampling, 0));
    EXPECT_EQ(output, expected);

    ranges::fill(output, -1.0f);
    fp.slots[0][1] = TensorView(lateral.data(), upsampled_view.get_shape());
    EXPECT_FALSE(concatenation.forward_propagate_with_upsampling(fp, 1, upsampling, 0));
    EXPECT_EQ(ranges::count(output, -1.0f), ssize(output));
}

#ifdef OPENNN_HAS_CUDA

// A launch copies up to ConcatSlices::capacity slices, so these inputs make a
// full launch and a remainder of three. Inputs 2 and 9, one in each group,
// have no delta: the backward skips them while the channel offset still moves
// past them, which leaves it a full launch with a gap and a remainder of one.
TEST(ConcatenationPropagationTest, GpuMatchesTheHostAcrossLaunchGroups)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";

    const Index batch_size = 2;
    const Index height = 3;
    const Index width = 2;
    const Index pixels = batch_size * height * width;
    const vector<Index> channels = {1, 6, 5, 4, 3, 2, 1, 6, 5, 4, 3};
    const size_t inputs_number = channels.size();
    ASSERT_EQ(inputs_number, size_t(ConcatSlices::capacity) + 3);
    const auto has_delta = [](size_t input) { return input != 2 && input != 9; };

    // Every input, and every input delta, follows the previous one in a single buffer.
    vector<Index> starts(inputs_number + 1, 0);
    for (size_t i = 0; i < inputs_number; ++i)
        starts[i + 1] = starts[i] + pixels * channels[i];
    const Shape output_shape{batch_size, height, width, starts.back() / pixels};

    vector<float> inputs(size_t(starts.back()));
    for (size_t i = 0; i < inputs_number; ++i)
        for (Index j = starts[i]; j < starts[i + 1]; ++j)
            inputs[size_t(j)] = float(1000 * Index(i + 1) + j - starts[i]);

    vector<float> output_delta(size_t(output_shape.size()));
    for (size_t j = 0; j < output_delta.size(); ++j) output_delta[j] = float(j);

    vector<Index> sources(inputs_number);
    for (size_t i = 0; i < inputs_number; ++i) sources[i] = -Index(i + 1);

    // The network only provides the BackPropagation the backward reads its views from.
    Network network;
    network.add_layer(make_unique<Concatenation>(Shape{height, width, channels[0]}, channels), sources);
    network.compile();
    Layer& layer = *network.get_layer(0);
    Loss loss(&network, nullptr);
    BackPropagation bp(batch_size, loss);

    const auto slices = [&](float* base, Device device, bool deltas)
    {
        vector<TensorView> views(inputs_number);
        for (size_t i = 0; i < inputs_number; ++i)
            if (!deltas || has_delta(i))
                views[i] = TensorView(base + starts[i], {batch_size, height, width, channels[i]},
                                      Type::FP32, device);
        return views;
    };

    const auto propagate = [&](float* input_base, float* output, float* delta, float* input_delta_base,
                               Device device)
    {
        ForwardPropagation fp;
        fp.inputs = {slices(input_base, device, false)};
        fp.slots = {{TensorView{}, TensorView(output, output_shape, Type::FP32, device)}};
        layer.forward_propagate(fp, 0, ForwardPropagationMode::Inference);

        bp.output_deltas[0] = TensorView(delta, output_shape, Type::FP32, device);
        bp.slots[0] = slices(input_delta_base, device, true);
        bp.slots[0].insert(bp.slots[0].begin(), TensorView{});
        layer.back_propagate(fp, bp, 0);
    };

    // The host writes every output and every delta it is given, and nothing else.
    vector<float> expected_output(size_t(output_shape.size()), -1.0f);
    vector<float> expected_deltas(inputs.size(), -1.0f);
    propagate(inputs.data(), expected_output.data(), output_delta.data(), expected_deltas.data(), Device::CPU);
    ASSERT_EQ(ranges::count(expected_output, -1.0f), 0);
    ASSERT_EQ(ranges::count(expected_deltas, -1.0f), pixels * (channels[2] + channels[9]));

    const opennn_test::DeviceBlock device_inputs(inputs);
    const opennn_test::DeviceBlock device_output(output_shape.size(), Type::FP32, -1.0f);
    const opennn_test::DeviceBlock device_output_delta(output_delta);
    const opennn_test::DeviceBlock device_deltas(Index(inputs.size()), Type::FP32, -1.0f);
    propagate(device_inputs.as<float>(), device_output.as<float>(), device_output_delta.as<float>(),
              device_deltas.as<float>(), Device::CUDA);

    const vector<float> output = device_output.download();
    const vector<float> deltas = device_deltas.download();
    ASSERT_EQ(output.size(), expected_output.size());
    ASSERT_EQ(deltas.size(), expected_deltas.size());
    for (size_t i = 0; i < output.size(); ++i)
        EXPECT_EQ(output[i], expected_output[i]) << "forward element " << i;
    for (size_t i = 0; i < deltas.size(); ++i)
        EXPECT_EQ(deltas[i], expected_deltas[i]) << "backward element " << i;
}

#endif
