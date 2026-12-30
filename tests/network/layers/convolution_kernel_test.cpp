// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"
#include "tests/common/numerical_derivatives.h"

#include "opennn/core/configuration.h"
#include "opennn/core/tensor_types.h"
#include "opennn/dataset/tabular_dataset.h"
#include "opennn/network/layers/convolutional_layer.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/network/layers/flatten_layer.h"
#include "opennn/network/network.h"

using namespace opennn;

namespace
{

constexpr Index kernels_number = 4;
constexpr Index kernel_height = 3;
constexpr Index kernel_width = 5;
constexpr Index kernel_channels = 2;

const Shape image_shape{kernel_height, kernel_width, kernel_channels};
const Shape kernel_shape{kernel_height, kernel_width, kernel_channels, kernels_number};
const Shape weight_shape{kernels_number, kernel_height, kernel_width, kernel_channels};

}

TEST(ConvolutionKernelTest, KernelShapeIsKernelsHeightWidthChannels)
{
    Convolutional layer(image_shape, kernel_shape);
    layer.set_batch_normalization(true);
    const auto specs = layer.get_parameter_specs();

    // Batch normalization replaces the bias with gamma and beta after the kernel.
    ASSERT_EQ(specs.size(), 3u);
    EXPECT_EQ(specs[0].shape, weight_shape);
    const auto quantization = layer.get_parameter_quantization();
    ASSERT_EQ(quantization.size(), specs.size());
    EXPECT_EQ(quantization[0].channels, kernels_number);
    EXPECT_EQ(quantization[0].axis, 0);
}

TEST(ConvolutionKernelTest, BiasComesFirstAndIsOnePerKernel)
{
    const Convolutional layer(image_shape, kernel_shape);
    const auto specs = layer.get_parameter_specs();

    ASSERT_EQ(specs.size(), 2u);
    EXPECT_EQ(specs[0].shape, (Shape{kernels_number}));
    EXPECT_EQ(specs[1].shape, weight_shape);
}

TEST(ConvolutionKernelTest, LinkParametersBindsInSpecOrder)
{
    VectorR bias = VectorR::Zero(kernels_number);
    VectorR weights = VectorR::Zero(weight_shape.size());
    const TensorView bias_view(bias.data(), {kernels_number});
    const TensorView weight_view(weights.data(), weight_shape);

    Convolutional layer(image_shape, kernel_shape);
    layer.link_parameters(std::array{bias_view, weight_view});
    auto slots = layer.parameter_slots();
    ASSERT_GE(slots.size(), 2u);
    EXPECT_EQ(slots[0].parameter->get_data(), bias.data());
    EXPECT_EQ(slots[1].parameter->get_data(), weights.data());

    VectorR gamma = VectorR::Ones(kernels_number);
    VectorR beta = VectorR::Zero(kernels_number);
    layer.set_batch_normalization(true);
    layer.link_parameters(std::array{weight_view, TensorView(gamma.data(), {kernels_number}),
                                     TensorView(beta.data(), {kernels_number})});
    slots = layer.parameter_slots();
    ASSERT_GE(slots.size(), 2u);
    EXPECT_FALSE(slots[0].present);
    EXPECT_TRUE(slots[0].parameter->empty());
    EXPECT_EQ(slots[1].parameter->get_data(), weights.data());
}

TEST(ConvolutionKernelTest, GlorotCountsTheKernelAreaInBothFans)
{
    VectorR bias_storage = VectorR::Constant(kernels_number, 5.0f);
    VectorR weight_storage = VectorR::Zero(weight_shape.size());
    Convolutional convolution(image_shape, kernel_shape);
    convolution.link_parameters(std::array{TensorView(bias_storage.data(), {kernels_number}),
                                           TensorView(weight_storage.data(), weight_shape)});
    convolution.set_parameters_glorot();

    // fan_in = area * channels, fan_out = area * kernels. Dropping the area --
    // the easy mistake, since a Dense layer has none -- gives a limit several
    // times larger.
    const float area = float(kernel_height * kernel_width);
    const float limit = sqrt(6.0f / (area * kernel_channels + area * kernels_number));

    const float limit_without_area = sqrt(6.0f / float(kernel_channels + kernels_number));
    EXPECT_GT(limit_without_area, limit * 2.0f)
        << "the two candidate limits must differ enough for this to discriminate";

    EXPECT_GT(weight_storage.cwiseAbs().maxCoeff(), 0.0f);
    for (Index i = 0; i < weight_storage.size(); ++i)
        EXPECT_LE(abs(weight_storage(i)), limit + 1.0e-6f) << "at index " << i;

    for (Index i = 0; i < bias_storage.size(); ++i)
        EXPECT_FLOAT_EQ(bias_storage(i), 0.0f) << "at index " << i;
}

TEST(ConvolutionKernelTest, RectangularStridedPatchGradientsWithAndWithoutPadding)
{
    Configuration::instance().set(Device::CPU, Type::FP32);
    const Shape input_shape{5, 8, 1};
    TabularDataset dataset(3, input_shape, Shape{1});
    MatrixR data(3, 41);
    for (Index i = 0; i < data.size(); ++i)
        data.data()[i] = float((i * 7) % 19 + 1) / 32.0f;
    dataset.set_data(std::move(data));
    dataset.set_sample_roles("Training");

    for (const string padding : {"Valid", "Same"})
    {
        SCOPED_TRACE(padding);
        Network network;
        network.add_layer(make_unique<Convolutional>(
            input_shape, Shape{1, 1, 1, 2}, "Identity"));

        // The trainable stem makes this test observe the second convolution's
        // input gradient: its overlapping patches must accumulate correctly.
        network.add_layer(make_unique<Convolutional>(
            network.get_layer(0)->get_output_shape(), Shape{3, 5, 2, 1}, "Identity",
            Shape{2, 3}, padding));
        const Shape output_shape = network.get_layer(1)->get_output_shape();
        const Index side = padding == "Same" ? 3 : 2;
        ASSERT_EQ(output_shape, (Shape{side, side, 1}));
        const auto& convolution = static_cast<const Convolutional&>(*network.get_layer(1));
        EXPECT_EQ(convolution.get_padding_height(), padding == "Same" ? 1 : 0);
        EXPECT_EQ(convolution.get_padding_width(), padding == "Same" ? 2 : 0);

        network.add_layer(make_unique<Flatten>(output_shape));
        network.add_layer(make_unique<opennn::Dense>(
            network.get_layer(2)->get_output_shape(), Shape{1}, "Identity"));
        network.compile();
        VectorMap parameters = network.get_parameters_map();
        for (Index i = 0; i < parameters.size(); ++i)
            parameters(i) = 0.05f + 0.01f * float(i % 7);

        Loss loss(&network, &dataset);
        loss.set_error(Loss::Error::MeanSquaredError);
        const VectorR gradient = calculate_gradient(loss);
        const VectorR numerical = calculate_numerical_gradient(loss);
        ASSERT_EQ(gradient.size(), numerical.size());
        EXPECT_GT(gradient.head(network.get_layer(0)->get_parameters_number()).cwiseAbs().maxCoeff(), 1.0e-5f);
        EXPECT_LT((gradient - numerical).cwiseAbs().maxCoeff(), 1.0e-4f);
    }
}
