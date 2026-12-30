// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"
#include "tests/common/numerical_derivatives.h"

#include "opennn/network/layers/upsampling_layer.h"
#include "opennn/network/layers/convolutional_layer.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/network/layers/flatten_layer.h"
#include "opennn/dataset/tabular_dataset.h"
#include "opennn/network/network.h"
#include "opennn/training/loss.h"

#ifdef OPENNN_HAS_CUDA
#include "tests/common/device_test_helpers.h"
#include "opennn/core/device_backend.h"
#include "opennn/network/layers/kernel_upsampling.cuh"
#endif

using namespace opennn;

class UpsamplingLayerTest : public ::testing::Test
{
protected:
    const Index height = 2;
    const Index width = 3;
    const Index channels = 2;
    const Index scale_factor = 2;
    const Shape input_shape{ height, width, channels };
};

TEST_F(UpsamplingLayerTest, Constructor)
{
    Upsampling upsampling_layer(input_shape, scale_factor, "upsampling_test");

    EXPECT_EQ(upsampling_layer.get_name(), "Upsampling");
    EXPECT_EQ(upsampling_layer.get_input_shape(), input_shape);

    const Shape output_shape = upsampling_layer.get_output_shape();

    ASSERT_EQ(output_shape.get_rank(), 3);
    EXPECT_EQ(output_shape[0], height * scale_factor);
    EXPECT_EQ(output_shape[1], width * scale_factor);
    EXPECT_EQ(output_shape[2], channels);
}

TEST_F(UpsamplingLayerTest, GeneralConstructorLabel)
{
    Upsampling upsampling_layer(input_shape, scale_factor, "upsampling_test");

    EXPECT_EQ(upsampling_layer.get_name(), "Upsampling");
    EXPECT_EQ(upsampling_layer.get_label(), "upsampling_test");
    EXPECT_EQ(upsampling_layer.get_input_shape(), input_shape);

    const Shape output_shape = upsampling_layer.get_output_shape();

    ASSERT_EQ(output_shape.get_rank(), 3);
    EXPECT_EQ(output_shape[0], height * scale_factor);
    EXPECT_EQ(output_shape[1], width * scale_factor);
    EXPECT_EQ(output_shape[2], channels);
}

TEST_F(UpsamplingLayerTest, EmptyInputShapeOutputEmpty)
{
    Upsampling upsampling_layer;

    EXPECT_TRUE(upsampling_layer.get_output_shape().empty());
}

TEST_F(UpsamplingLayerTest, ForwardPropagateNearestNeighborReplication)
{
    const Index batch_size = 1;
    const Index single_channel = 1;
    const Index in_h = 2;
    const Index in_w = 2;
    const Index scale = 2;
    const Shape shape{ in_h, in_w, single_channel };

    Network network;
    auto layer = make_unique<Upsampling>(shape, 1);
    layer->set_scale_factor(scale);
    network.add_layer(std::move(layer));
    network.compile();

    Tensor4 inputs_data(batch_size, in_h, in_w, single_channel);
    inputs_data(0, 0, 0, 0) = 1.0f;
    inputs_data(0, 0, 1, 0) = 2.0f;
    inputs_data(0, 1, 0, 0) = 3.0f;
    inputs_data(0, 1, 1, 0) = 4.0f;

    ForwardPropagation forward_propagation(batch_size, &network);
    vector<TensorView> input_views = { TensorView(inputs_data.data(),
        { batch_size, in_h, in_w, single_channel }) };
    network.forward_propagate(input_views, forward_propagation, ForwardPropagationMode::Inference);

    TensorView output_view = forward_propagation.get_outputs();

    ASSERT_EQ(output_view.get_shape().get_rank(), 4);
    ASSERT_EQ(output_view.get_shape()[1], in_h * scale);
    ASSERT_EQ(output_view.get_shape()[2], in_w * scale);

    const Index out_w = in_w * scale;
    const float* out = output_view.as<type>();

    const float expected[4][4] = {
        { 1.0f, 1.0f, 2.0f, 2.0f },
        { 1.0f, 1.0f, 2.0f, 2.0f },
        { 3.0f, 3.0f, 4.0f, 4.0f },
        { 3.0f, 3.0f, 4.0f, 4.0f }
    };

    for (Index oh = 0; oh < in_h * scale; ++oh)
        for (Index ow = 0; ow < out_w; ++ow)
            EXPECT_NEAR(out[oh * out_w + ow], expected[oh][ow], 1e-6f);
}

TEST_F(UpsamplingLayerTest, ForwardPropagateChannelsPreserved)
{
    const Index batch_size = 1;
    const Index in_h = 1;
    const Index in_w = 1;
    const Index ch = 3;
    const Index scale = 3;
    const Shape shape{ in_h, in_w, ch };

    Network network;
    network.add_layer(make_unique<Upsampling>(shape, scale, "upsampling_test"));
    network.compile();

    Tensor4 inputs_data(batch_size, in_h, in_w, ch);
    inputs_data(0, 0, 0, 0) = 10.0f;
    inputs_data(0, 0, 0, 1) = 20.0f;
    inputs_data(0, 0, 0, 2) = 30.0f;

    ForwardPropagation forward_propagation(batch_size, &network);
    vector<TensorView> input_views = { TensorView(inputs_data.data(),
        { batch_size, in_h, in_w, ch }) };
    network.forward_propagate(input_views, forward_propagation, ForwardPropagationMode::Inference);

    TensorView output_view = forward_propagation.get_outputs();

    ASSERT_EQ(output_view.get_shape()[1], in_h * scale);
    ASSERT_EQ(output_view.get_shape()[2], in_w * scale);
    ASSERT_EQ(output_view.get_shape()[3], ch);

    const float* out = output_view.as<type>();
    const Index spatial = (in_h * scale) * (in_w * scale);

    for (Index s = 0; s < spatial; ++s)
    {
        EXPECT_NEAR(out[s * ch + 0], 10.0f, 1e-6f);
        EXPECT_NEAR(out[s * ch + 1], 20.0f, 1e-6f);
        EXPECT_NEAR(out[s * ch + 2], 30.0f, 1e-6f);
    }
}

TEST_F(UpsamplingLayerTest, UpsamplingBackwardGradientMatchesNumerical)
{
    const Index samples_number = 5;
    const Index in_h = 2;
    const Index in_w = 2;
    const Index ch = 2;
    const Index kernels_number = 2;
    const Index scale = 2;
    const Index targets_number = 2;

    const Shape spatial_shape{ in_h, in_w, ch };

    TabularDataset dataset(samples_number, spatial_shape, { targets_number });
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    Network network;

    const Index conv_index = network.add_layer(make_unique<Convolutional>(spatial_shape,
                                                                                 Shape{ 3, 3, ch, kernels_number },
                                                                                 "Identity",
                                                                                 Shape{ 1, 1 },
                                                                                 "Same"),
                                                      { -1 });

    const Index upsampling_index = network.add_layer(make_unique<Upsampling>(network.get_layer(conv_index)->get_output_shape(), scale, "upsampling_test"),
                                                            { conv_index });

    network.add_layer(make_unique<Flatten>(network.get_layer(upsampling_index)->get_output_shape()),
                             { upsampling_index });

    network.add_layer(make_unique<opennn::Dense>(network.get_output_shape(), Shape{ targets_number }, "Identity"));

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

TEST_F(UpsamplingLayerTest, ScaleFactorBelowOneIsRejected)
{
    Upsampling unconfigured;
    EXPECT_ANY_THROW(unconfigured.set_scale_factor(0));

    Upsampling configured(input_shape, scale_factor);
    EXPECT_ANY_THROW(configured.set_scale_factor(-1));
}

#ifdef OPENNN_HAS_CUDA

// The kernels move four channels at a time when the channel count and the
// pointers allow it and one at a time otherwise. Both must reproduce the CPU
// layer's forward and, backward, the sum of each pixel's output block.
TEST_F(UpsamplingLayerTest, GpuKernelsMatchTheHostWithAndWithoutVectorChannels)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";

    const int batch = 2;
    const int in_h = 3;
    const int in_w = 2;
    const int scale = 2;
    const int out_h = in_h * scale;
    const int out_w = in_w * scale;

    for (const int ch : {3, 8})
    {
        SCOPED_TRACE(ch);

        Tensor4 input(batch, in_h, in_w, ch);
        input.setRandom();
        Tensor4 expected_output(batch, out_h, out_w, ch);

        Upsampling layer({in_h, in_w, ch}, scale);
        ForwardPropagation fp;
        fp.inputs = {{TensorView(input.data(), {batch, in_h, in_w, ch})}};
        fp.slots = {{TensorView{}, TensorView(expected_output.data(), {batch, out_h, out_w, ch})}};
        layer.forward_propagate(fp, 0, ForwardPropagationMode::Inference);

        const opennn_test::DeviceBlock input_device(input.data(), input.size());
        const opennn_test::DeviceBlock output_device(expected_output.size(), Type::FP32, -1.0f);
        upsampling_forward_cuda(batch, in_h, in_w, ch, scale,
                                input_device.as<float>(), output_device.as<float>(), ch);

        const vector<float> output = output_device.download();
        for (Index i = 0; i < expected_output.size(); ++i)
            EXPECT_EQ(output[size_t(i)], expected_output.data()[i]) << "forward element " << i;

        Tensor4 output_delta(batch, out_h, out_w, ch);
        output_delta.setRandom();

        vector<float> expected_delta(size_t(input.size()), 0.0f);
        for (int b = 0; b < batch; ++b)
            for (int oh = 0; oh < out_h; ++oh)
                for (int ow = 0; ow < out_w; ++ow)
                    for (int c = 0; c < ch; ++c)
                        expected_delta[size_t(((b * in_h + oh / scale) * in_w + ow / scale) * ch + c)]
                            += output_delta(b, oh, ow, c);

        const opennn_test::DeviceBlock output_delta_device(output_delta.data(), output_delta.size());
        const opennn_test::DeviceBlock input_delta_device(input.size(), Type::FP32, -1.0f);
        upsampling_backward_cuda(batch, in_h, in_w, ch, scale,
                                 output_delta_device.as<float>(), input_delta_device.as<float>());

        const vector<float> input_delta = input_delta_device.download();
        for (size_t i = 0; i < expected_delta.size(); ++i)
            EXPECT_NEAR(input_delta[i], expected_delta[i], 1e-5f) << "backward element " << i;
    }
}

#endif

// Written into channels [lead, lead + ch) of a wider tensor, as when it fills
// its slice of a Concatenation, the forward leaves every other channel as it
// was. With 8 channels, leads 0 and 4 take the device's float4 path and lead
// 1 the scalar one, which 3 channels always take.
TEST_F(UpsamplingLayerTest, ForwardIntoAWiderTensorWritesOnlyItsChannels)
{
    const Index batch = 2;
    const Index in_h = 3;
    const Index in_w = 2;
    const Index scale = 2;
    const Index out_pixels = batch * in_h * scale * in_w * scale;

    for (const Index ch : {Index(3), Index(8)})
        for (const Index lead : {Index(0), Index(1), Index(4)})
        {
            SCOPED_TRACE(format("{} channels after {}", ch, lead));
            const Index wide = lead + ch + 4;

            Tensor4 input(batch, in_h, in_w, ch);
            input.setRandom();
            const Upsampling layer({in_h, in_w, ch}, scale);

            vector<float> dense(size_t(out_pixels * ch));
            layer.upsample(TensorView(input.data(), {batch, in_h, in_w, ch}), dense.data(), ch);

            vector<float> expected(size_t(out_pixels * wide), -1.0f);
            for (Index pixel = 0; pixel < out_pixels; ++pixel)
                copy_n(dense.data() + pixel * ch, ch, expected.data() + pixel * wide + lead);

            vector<float> host(expected.size(), -1.0f);
            layer.upsample(TensorView(input.data(), {batch, in_h, in_w, ch}), host.data() + lead, wide);
            EXPECT_EQ(host, expected);

#ifdef OPENNN_HAS_CUDA
            if (!device::has_cuda_device()) continue;

            const opennn_test::DeviceBlock input_device(input.data(), input.size());
            const opennn_test::DeviceBlock output_device(Index(expected.size()), Type::FP32, -1.0f);
            layer.upsample(input_device.view({batch, in_h, in_w, ch}), output_device.as<float>() + lead, wide);
            EXPECT_EQ(output_device.download(), expected);
#endif
        }
}

class UpsamplingPropagationTest : public ::testing::Test
{
protected:
    const Index height = 3;
    const Index width = 2;
    const Index channels = 2;
    const Index scale_factor = 2;
    const Shape input_shape{ height, width, channels };

    Network model;
    ForwardPropagation fp;

    TensorView forward(Tensor4& inputs, Index scale)
    {
        const Index batch_size = inputs.dimension(0);
        model.add_layer(make_unique<Upsampling>(input_shape, scale));
        model.compile();
        fp.set(batch_size, &model);
        vector<TensorView> views{TensorView(inputs.data(), {batch_size, height, width, channels})};
        model.forward_propagate(views, fp, ForwardPropagationMode::Inference);
        return fp.get_outputs();
    }
};

TEST_F(UpsamplingPropagationTest, Constructor)
{
    Upsampling upsampling_layer(input_shape, scale_factor);

    EXPECT_EQ(upsampling_layer.get_name(), "Upsampling");
    EXPECT_EQ(upsampling_layer.get_input_shape(), input_shape);
    EXPECT_EQ(upsampling_layer.get_output_shape(),
              Shape({ height * scale_factor, width * scale_factor, channels }));
}

TEST_F(UpsamplingPropagationTest, OutputShapeDependsOnScaleFactor)
{
    Upsampling upsampling_layer(input_shape, 3);

    EXPECT_EQ(upsampling_layer.get_output_shape(),
              Shape({ height * 3, width * 3, channels }));

    upsampling_layer.set_scale_factor(1);
    EXPECT_EQ(upsampling_layer.get_output_shape(), input_shape);
}

TEST_F(UpsamplingPropagationTest, EmptyInputShapeGivesEmptyOutputShape)
{
    Upsampling upsampling_layer;

    EXPECT_TRUE(upsampling_layer.get_input_shape().empty());
    EXPECT_TRUE(upsampling_layer.get_output_shape().empty());
}

TEST_F(UpsamplingPropagationTest, ForwardOutputShape)
{
    const Index batch_size = 2;

    Tensor4 inputs_data(batch_size, height, width, channels);
    inputs_data.setConstant(0.0f);

    const TensorView output_view = forward(inputs_data, scale_factor);

    ASSERT_EQ(output_view.get_shape().get_rank(), 4);
    EXPECT_EQ(output_view.get_shape()[0], batch_size);
    EXPECT_EQ(output_view.get_shape()[1], height * scale_factor);
    EXPECT_EQ(output_view.get_shape()[2], width * scale_factor);
    EXPECT_EQ(output_view.get_shape()[3], channels);
}

TEST_F(UpsamplingPropagationTest, ForwardConstantReplication)
{
    const Index batch_size = 1;

    Tensor4 inputs_data(batch_size, height, width, channels);
    inputs_data.setConstant(2.5f);

    const TensorView output_view = forward(inputs_data, scale_factor);

    for (Index i = 0; i < output_view.size(); ++i)
        EXPECT_NEAR(output_view.as<type>()[i], 2.5f, 1e-6f);
}

TEST_F(UpsamplingPropagationTest, ForwardPixelReplication)
{
    const Index batch_size = 1;
    const Index out_h = height * scale_factor;
    const Index out_w = width * scale_factor;

    Tensor4 inputs_data(batch_size, height, width, channels);

    for (Index ih = 0; ih < height; ++ih)
        for (Index iw = 0; iw < width; ++iw)
            for (Index c = 0; c < channels; ++c)
                inputs_data(0, ih, iw, c) = type((ih * width + iw) * channels + c);

    const TensorView output_view = forward(inputs_data, scale_factor);
    const type* dst = output_view.as<type>();

    for (Index oh = 0; oh < out_h; ++oh)
        for (Index ow = 0; ow < out_w; ++ow)
            for (Index c = 0; c < channels; ++c)
            {
                const Index ih = oh / scale_factor;
                const Index iw = ow / scale_factor;
                const type expected = inputs_data(0, ih, iw, c);
                const Index out_idx = (oh * out_w + ow) * channels + c;
                EXPECT_NEAR(dst[out_idx], expected, 1e-6f);
            }
}

TEST_F(UpsamplingPropagationTest, ForwardBatchIndependence)
{
    const Index batch_size = 2;
    const Index out_h = height * scale_factor;
    const Index out_w = width * scale_factor;

    Tensor4 inputs_data(batch_size, height, width, channels);
    inputs_data.setZero();

    for (Index iw = 0; iw < width; ++iw)
        for (Index c = 0; c < channels; ++c)
            inputs_data(1, 0, iw, c) = 7.0f;

    const TensorView output_view = forward(inputs_data, scale_factor);
    const type* dst = output_view.as<type>();

    const Index sample_size = out_h * out_w * channels;

    for (Index i = 0; i < sample_size; ++i)
        EXPECT_NEAR(dst[i], 0.0f, 1e-6f);

    type second_sum = 0.0f;
    for (Index i = sample_size; i < 2 * sample_size; ++i)
        second_sum += dst[i];

    EXPECT_NEAR(second_sum, 7.0f * scale_factor * width * scale_factor * channels, 1e-4f);
}

TEST_F(UpsamplingPropagationTest, ScaleFactorOneIsIdentity)
{
    const Index batch_size = 1;

    Tensor4 inputs_data(batch_size, height, width, channels);

    for (Index ih = 0; ih < height; ++ih)
        for (Index iw = 0; iw < width; ++iw)
            for (Index c = 0; c < channels; ++c)
                inputs_data(0, ih, iw, c) = type((ih * width + iw) * channels + c) + 0.5f;

    const TensorView output_view = forward(inputs_data, 1);

    ASSERT_EQ(output_view.size(), inputs_data.size());

    const type* dst = output_view.as<type>();
    const type* src = inputs_data.data();

    for (Index i = 0; i < output_view.size(); ++i)
        EXPECT_NEAR(dst[i], src[i], 1e-6f);
}

TEST_F(UpsamplingPropagationTest, BackPropagateDeltaAccumulation)
{
    const Index samples_number = 5;
    const Index targets_number = 1;

    TabularDataset dataset(samples_number, input_shape, { targets_number });
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    Network network;
    network.add_layer(make_unique<Upsampling>(input_shape, scale_factor));

    const Shape flatten_input_shape = network.get_layer(0)->get_output_shape();
    network.add_layer(make_unique<Flatten>(flatten_input_shape));

    const Shape dense_input_shape = network.get_layer(1)->get_output_shape();
    network.add_layer(make_unique<opennn::Dense>(dense_input_shape, dataset.get_target_shape()));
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
