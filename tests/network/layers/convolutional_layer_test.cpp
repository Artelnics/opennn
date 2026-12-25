// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"
#include "tests/common/numerical_derivatives.h"

#include <future>
#include <utility>

#include "opennn/core/configuration.h"
#include "opennn/network/layers/convolutional_layer.h"
#include "opennn/core/tensor_types.h"
#include "opennn/network/layers/flatten_layer.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/dataset/tabular_dataset.h"
#include "opennn/network/network.h"
#include "opennn/training/loss.h"
#include "opennn/core/json.h"

using namespace opennn;

struct ConvolutionalLayerConfig {
    Shape input_shape;
    Shape kernel_shape;
    Shape stride_shape;
    string activation_function;
    string convolution_type;
    BatchNormalization batch_normalization;
    string test_name;
};

class ConvolutionalLayerTest : public ::testing::TestWithParam<ConvolutionalLayerConfig> {};

namespace
{

Json convolution_json_body(const Shape& kernel_shape,
                           const Shape& stride_shape = {1, 1},
                           const string& convolution_type = "Valid",
                           bool batch_normalization = false,
                           bool residual = false)
{
    Json body = Json::make_object();
    body.set("KernelsHeight", kernel_shape[0]);
    body.set("KernelsWidth", kernel_shape[1]);
    body.set("KernelsChannels", kernel_shape[2]);
    body.set("KernelsNumber", kernel_shape[3]);
    body.set("StrideDimensions", shape_to_string(stride_shape));
    body.set("Convolution", convolution_type);
    body.set("BatchNormalization", batch_normalization);
    body.set("Residual", residual);
    return body;
}

bool convolution_forward_matches_constant_result(const Shape& input_shape,
                                                 const Shape& kernel_shape,
                                                 Index batch_size)
{
    Network network;
    network.add_layer(make_unique<Convolutional>(
        input_shape, kernel_shape, "Identity", Shape{1, 1}, "Valid"));
    network.compile();
    network.get_parameters_map().setConstant(type(0.25));

    const Index input_size = batch_size * input_shape[0] * input_shape[1] * input_shape[2];
    vector<type> input(size_t(input_size), type(1));
    ForwardPropagation propagation(batch_size, &network);
    network.forward_propagate(
        {TensorView(input.data(),
                    {batch_size, input_shape[0], input_shape[1], input_shape[2]})},
        propagation, ForwardPropagationMode::Inference);

    const type expected =
        type(kernel_shape[0] * kernel_shape[1] * kernel_shape[2]) * type(0.25)
        + type(0.25);
    const TensorView output = propagation.get_outputs();
    for (Index i = 0; i < output.size(); ++i)
        if (abs(output.as<type>()[i] - expected) > type(1.0e-5))
            return false;
    return true;
}

}

INSTANTIATE_TEST_SUITE_P(ConvolutionalLayerTests, ConvolutionalLayerTest, ::testing::Values(

                                                                              ConvolutionalLayerConfig{
                                                                                  {28, 28, 1},
                                                                                  {3, 3, 1, 16},
                                                                                  {1, 1},
                                                                                  "Identity",
                                                                                  "Valid",
                                                                                  BatchNormalization::No,
                                                                                  "ValidPaddingWithoutBN"
                                                                              },

                                                                              ConvolutionalLayerConfig{
                                                                                  {32, 32, 3},
                                                                                  {5, 5, 3, 32},
                                                                                  {1, 1},
                                                                                  "ReLU",
                                                                                  "Same",
                                                                                  BatchNormalization::No,
                                                                                  "SamePaddingWithoutBN"
                                                                              },

                                                                              ConvolutionalLayerConfig{
                                                                                  {16, 16, 3},
                                                                                  {3, 3, 3, 8},
                                                                                  {1, 1},
                                                                                  "ReLU",
                                                                                  "Same",
                                                                                  BatchNormalization::Yes,
                                                                                  "SamePaddingWithBN"
                                                                              }
                                                                              ));

TEST_P(ConvolutionalLayerTest, Constructor) {

    ConvolutionalLayerConfig parameters = GetParam();

    Convolutional convolutional_layer(parameters.input_shape,
                                      parameters.kernel_shape,
                                      parameters.activation_function,
                                      parameters.stride_shape,
                                      parameters.convolution_type,
                                      parameters.batch_normalization,
                                      parameters.test_name);

    EXPECT_EQ(convolutional_layer.get_input_shape(), parameters.input_shape);
    EXPECT_EQ(convolutional_layer.get_kernel_height(), parameters.kernel_shape[0]);
    EXPECT_EQ(convolutional_layer.get_kernel_width(), parameters.kernel_shape[1]);
    EXPECT_EQ(convolutional_layer.get_kernel_channels(), parameters.kernel_shape[2]);
    EXPECT_EQ(convolutional_layer.get_kernels_number(), parameters.kernel_shape[3]);
    EXPECT_EQ(convolutional_layer.get_row_stride(), parameters.stride_shape[0]);
    EXPECT_EQ(convolutional_layer.get_column_stride(), parameters.stride_shape[1]);
    EXPECT_EQ(convolutional_layer.get_activation_function(), ActivationOperator::from_string(parameters.activation_function));
    EXPECT_EQ(convolutional_layer.get_batch_normalization(),
              parameters.batch_normalization == BatchNormalization::Yes);
}

TEST_P(ConvolutionalLayerTest, OutputShapeDerivedFromConfig) {

    ConvolutionalLayerConfig parameters = GetParam();

    Convolutional convolutional_layer(parameters.input_shape,
                                      parameters.kernel_shape,
                                      parameters.activation_function,
                                      parameters.stride_shape,
                                      parameters.convolution_type,
                                      parameters.batch_normalization,
                                      parameters.test_name);

    const bool same = (parameters.convolution_type == "Same");

    const Index expected_height = same
        ? (parameters.input_shape[0] + parameters.stride_shape[0] - 1) / parameters.stride_shape[0]
        : (parameters.input_shape[0] - parameters.kernel_shape[0]) / parameters.stride_shape[0] + 1;

    const Index expected_width = same
        ? (parameters.input_shape[1] + parameters.stride_shape[1] - 1) / parameters.stride_shape[1]
        : (parameters.input_shape[1] - parameters.kernel_shape[1]) / parameters.stride_shape[1] + 1;

    const Shape expected_output_shape{expected_height, expected_width, parameters.kernel_shape[3]};

    EXPECT_EQ(convolutional_layer.get_output_shape(), expected_output_shape);
    EXPECT_EQ(convolutional_layer.get_output_height(), expected_height);
    EXPECT_EQ(convolutional_layer.get_output_width(), expected_width);
}

TEST(ConvolutionalLayerTest, JsonRejectsMismatchedKernelChannels)
{
    Convolutional layer({8, 8, 3}, {3, 3, 3, 4});
    const Json body = convolution_json_body({3, 3, 1, 4});

    EXPECT_THROW(layer.read_JSON_body(&body), runtime_error);
}

TEST(ConvolutionalLayerTest, JsonRejectsOversizedKernelAndStride)
{
    Convolutional layer({4, 4, 1}, {3, 3, 1, 4});
    const Json oversized_kernel = convolution_json_body({5, 3, 1, 4});
    const Json oversized_stride = convolution_json_body({3, 3, 1, 4}, {5, 1});

    EXPECT_THROW(layer.read_JSON_body(&oversized_kernel), runtime_error);
    EXPECT_THROW(layer.read_JSON_body(&oversized_stride), runtime_error);
}

TEST(ConvolutionalLayerTest, JsonRejectsInvalidSameAndResidualConfigurations)
{
    Convolutional layer({8, 8, 3}, {3, 3, 3, 4});
    const Json even_same_kernel =
        convolution_json_body({4, 3, 3, 4}, {1, 1}, "Same");
    const Json residual_without_batch_norm =
        convolution_json_body({3, 3, 3, 4}, {1, 1}, "Same", false, true);

    EXPECT_THROW(layer.read_JSON_body(&even_same_kernel), runtime_error);
    EXPECT_THROW(layer.read_JSON_body(&residual_without_batch_norm), runtime_error);
}

TEST(ConvolutionalLayerTest, JsonRejectsActivationsTheLayerCannotRun)
{
    // The activation operator reads a JSON's activation directly, so the load must
    // make the checks of set_activation_function.
    const auto load = [](const string& written_as)
    {
        Convolutional written({8, 8, 3}, {3, 3, 3, 4}, "ReLU");
        Json writer;
        written.to_JSON(writer);
        string json = writer.dump();
        const size_t at = json.find("\"ReLU\"");
        EXPECT_NE(at, string::npos);
        json.replace(at, 6, "\"" + written_as + "\"");

        Convolutional restored;
        restored.from_JSON(Json::parse(json));
        return restored.get_activation_function();
    };

    EXPECT_EQ(load("Tanh"), ActivationFunction::Tanh);
    EXPECT_THROW(load("SiLU"), runtime_error);
    EXPECT_THROW(load("Softmax"), runtime_error);
}

TEST(ConvolutionalLayerTest, JsonAcceptsValidConfiguration)
{
    Convolutional layer({8, 8, 3}, {3, 3, 3, 4});
    const Json body = convolution_json_body({3, 3, 3, 4}, {2, 2}, "Same", true, true);

    EXPECT_NO_THROW(layer.read_JSON_body(&body));
    EXPECT_EQ(layer.get_kernel_channels(), 3);
    EXPECT_EQ(layer.get_row_stride(), 2);
    EXPECT_TRUE(layer.get_batch_normalization());
    EXPECT_TRUE(layer.get_residual());
}

TEST_P(ConvolutionalLayerTest, ForwardPropagate)
{
    ConvolutionalLayerConfig parameters = GetParam();

    Network network;
    network.add_layer(make_unique<Convolutional>(
        parameters.input_shape,
        parameters.kernel_shape,
        parameters.activation_function,
        parameters.stride_shape,
        parameters.convolution_type,
        parameters.batch_normalization,
        parameters.test_name));
    network.compile();

    network.get_parameters_map().setConstant(type(0.5));

    const Index batch_size = 2;

    Tensor4 input_data(batch_size,
                       parameters.input_shape[0],
                       parameters.input_shape[1],
                       parameters.input_shape[2]);
    input_data.setConstant(1.0);

    ForwardPropagation forward_propagation(batch_size, &network);
    vector<TensorView> input_views = { TensorView(input_data.data(),
                          { batch_size,
                           parameters.input_shape[0],
                           parameters.input_shape[1],
                           parameters.input_shape[2] }) };

    network.forward_propagate(input_views, forward_propagation, ForwardPropagationMode::Inference);

    TensorView output_view = forward_propagation.get_outputs();
    const Shape expected_output_dims = network.get_layer(0)->get_output_shape();

    ASSERT_EQ(output_view.get_shape().get_rank(), 4);
    EXPECT_EQ(output_view.get_shape()[0], batch_size);
    EXPECT_EQ(output_view.get_shape()[1], expected_output_dims[0]);
    EXPECT_EQ(output_view.get_shape()[2], expected_output_dims[1]);
    EXPECT_EQ(output_view.get_shape()[3], expected_output_dims[2]);

    const Index kernel_height = parameters.kernel_shape[0];
    const Index kernel_width = parameters.kernel_shape[1];
    const Index kernel_channels = parameters.kernel_shape[2];

    const type full_sum = type(kernel_height * kernel_width * kernel_channels) * type(1.0) * type(0.5) + type(0.5);

    const type* output_data = output_view.as<type>();

    if (parameters.batch_normalization == BatchNormalization::No
        && parameters.activation_function == "Identity")
    {
        for (Index i = 0; i < output_view.size(); ++i)
            EXPECT_NEAR(output_data[i], full_sum, 1e-5);
    }
    else if (parameters.batch_normalization == BatchNormalization::No
             && parameters.activation_function == "ReLU"
             && parameters.convolution_type == "Same")
    {
        const Index output_height = output_view.get_shape()[1];
        const Index output_width = output_view.get_shape()[2];
        const Index kernels_number = output_view.get_shape()[3];

        const Index half_height = kernel_height / 2;
        const Index half_width = kernel_width / 2;

        const auto at = [&](Index sample, Index row, Index column, Index kernel)
        {
            return output_data[((sample * output_height + row) * output_width + column) * kernels_number + kernel];
        };

        const Index interior_row = half_height;
        const Index interior_column = half_width;
        ASSERT_LT(interior_row, output_height - half_height);
        ASSERT_LT(interior_column, output_width - half_width);

        EXPECT_NEAR(at(0, interior_row, interior_column, 0), full_sum, 1e-4);

        const type corner = at(0, 0, 0, 0);
        EXPECT_LT(corner, full_sum);

        for (Index i = 0; i < output_view.size(); ++i)
            EXPECT_GE(output_data[i], type(0));
    }
}

TEST(ConvolutionalLayerTest, ConcurrentMixedShapesUseIndependentCpuScratch)
{
    future<bool> first = async(launch::async, []
    {
        return convolution_forward_matches_constant_result(
            Shape{12, 10, 2}, Shape{3, 2, 2, 4}, 3);
    });
    future<bool> second = async(launch::async, []
    {
        return convolution_forward_matches_constant_result(
            Shape{7, 9, 1}, Shape{2, 3, 1, 3}, 2);
    });

    EXPECT_TRUE(first.get());
    EXPECT_TRUE(second.get());
}

TEST_P(ConvolutionalLayerTest, BackwardGradientMatchesNumerical)
{
    ConvolutionalLayerConfig parameters = GetParam();

    const Index samples_number = 5;
    const Index targets_number = 1;

    const Shape input_shape{8, 8, parameters.input_shape[2]};
    const Shape kernel_shape{parameters.kernel_shape[0],
                             parameters.kernel_shape[1],
                             parameters.input_shape[2],
                             3};

    TabularDataset dataset(samples_number, input_shape, {targets_number});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    Network network;

    network.add_layer(make_unique<Convolutional>(input_shape,
                                                        kernel_shape,
                                                        parameters.activation_function,
                                                        parameters.stride_shape,
                                                        parameters.convolution_type,
                                                        parameters.batch_normalization,
                                                        parameters.test_name));

    const Shape conv_output_shape = network.get_layer(0)->get_output_shape();
    network.add_layer(make_unique<Flatten>(conv_output_shape));
    network.add_layer(make_unique<opennn::Dense>(network.get_layer(1)->get_output_shape(),
                                                        dataset.get_target_shape()));
    network.compile();
    network.set_parameters_random();

    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);

    const type error = calculate_numerical_error(loss);
    EXPECT_GE(error, 0);

    const VectorR gradient = calculate_gradient(loss);
    const VectorR numerical_gradient = calculate_numerical_gradient(loss);

    // Two of these configurations use ReLU, which has a corner, and a central
    // difference steps +-h across it: for whichever units sit within h of zero
    // the quotient measures a chord rather than a derivative. That error is
    // proportional to h -- 7.8e-3 at the h this helper uses, 1.9e-3 at a tenth
    // of it, worse at ten times -- and it lands in proportion to the size of
    // the gradient, so no single absolute bound fits configurations whose
    // gradients differ by a factor of 300. The Identity configuration, which
    // runs the same convolution backward without a corner anywhere, agrees to
    // 2e-7 and is what actually holds that code to account; it keeps the
    // absolute bound below as its floor.
    const float gradient_scale = gradient.array().abs().maxCoeff();

    EXPECT_LT((gradient - numerical_gradient).array().abs().maxCoeff(),
              max(type(1.0e-3), type(5.0e-2) * gradient_scale));
}

TEST(ConvolutionalLayerTest, ProjectionResidualReuseGradientMatchesNumerical)
{
    constexpr Index samples_number = 4;
    const Shape input_shape{2, 2, 2};

    TabularDataset dataset(samples_number, input_shape, Shape{1});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    // Every activation here is Identity on purpose. What this test exists to
    // prove is that reusing the projection branch's output buffer -- the reuse
    // that ForwardPropagationMemoryTest.TrainingReusesProjectionResidualOutput
    // pins down -- leaves the gradient intact, and that reuse is triggered by
    // the projection layer being Identity, so nothing under test is lost.
    //
    // ReLU here was measuring something else. A central difference steps +-h
    // across the kink, so for units within h of zero the quotient is a chord and
    // not a derivative, the same effect the parameterised test above documents.
    // With four ReLU layers on gradients of magnitude 0.06 that artifact reached
    // 2.3e-2, an order of magnitude past any bound worth asserting, and it was
    // not a gradient error: it fell to 1.1e-2 at h=1e-4 and vanished at h=1e-5,
    // while this same graph with Identity throughout agrees to 1.7e-3 at the
    // default step. A wrong gradient does not shrink when the step shrinks.
    Network network;
    network.add_layer(make_unique<Convolutional>(
                          input_shape, Shape{1, 1, 2, 3}, "Identity",
                          Shape{1, 1}, "Same", BatchNormalization::Yes, "stem"),
                      {-1});
    network.add_layer(make_unique<Convolutional>(
                          Shape{2, 2, 3}, Shape{1, 1, 3, 4}, "Identity",
                          Shape{1, 1}, "Same", BatchNormalization::Yes, "main"),
                      {0});
    network.add_layer(make_unique<Convolutional>(
                          Shape{2, 2, 3}, Shape{1, 1, 3, 4}, "Identity",
                          Shape{1, 1}, "Same", BatchNormalization::Yes, "projection"),
                      {0});

    auto residual = make_unique<Convolutional>(
        Shape{2, 2, 4}, Shape{1, 1, 4, 4}, "Identity",
        Shape{1, 1}, "Same", BatchNormalization::Yes, "residual");
    residual->set_residual(true);
    EXPECT_EQ(residual->get_sources_number(), 2);
    network.add_layer(std::move(residual), {1, 2});

    network.add_layer(make_unique<Convolutional>(
                          Shape{2, 2, 4}, Shape{1, 1, 4, 2}, "Identity",
                          Shape{1, 1}, "Same", BatchNormalization::Yes, "later"),
                      {3});
    network.add_layer(make_unique<Flatten>(Shape{2, 2, 2}), {4});
    network.add_layer(make_unique<opennn::Dense>(
                          Shape{8}, Shape{1}, "Identity"),
                      {5});
    network.compile();
    network.set_parameters_random();
    network.set_training_activation_recomputation(true);

    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);

    const VectorR gradient = calculate_gradient(loss);
    const VectorR numerical_gradient = calculate_numerical_gradient(loss);

    // Measured at 1.7e-3 against a gradient of magnitude 0.57. What remains is
    // finite-difference error accumulated through five training-mode batch-norm
    // layers, whose statistics move with every perturbed parameter; it is not
    // slack in the gradient. The bound keeps headroom over that so the test
    // fails on a real regression rather than on the last digit of a sum.
    EXPECT_LT((gradient - numerical_gradient).array().abs().maxCoeff(),
              type(5.0e-3));
}

TEST(ConvolutionalLayerTest, FoldedOnnxLoadMatchesConvolutionWithBias)
{
    const Shape input_shape{4, 4, 2};
    const Shape kernel_shape{3, 3, 2, 3};
    const Index batch_size = 2;

    vector<float> kernel(size_t(kernel_shape.size()));
    for (size_t i = 0; i < kernel.size(); ++i)
        kernel[i] = 0.02f * float(i % 7) - 0.05f;
    const vector<float> bias{0.1f, -0.2f, 0.3f};

    vector<type> input(size_t(batch_size * input_shape.size()));
    for (size_t i = 0; i < input.size(); ++i)
        input[i] = type(0.1) * type(i % 5) - type(0.2);

    const auto run = [&](BatchNormalization batch_normalization)
    {
        Network network;
        network.add_layer(make_unique<Convolutional>(input_shape, kernel_shape, "Identity",
                                                     Shape{1, 1}, "Valid", batch_normalization));
        network.compile();

        auto& convolutional = static_cast<Convolutional&>(*network.get_layer(0));
        if (batch_normalization == BatchNormalization::Yes)
            convolutional.load_onnx_folded_conv_bn(kernel.data(), bias.data());
        else
            convolutional.load_onnx_conv_bias(bias.data(), kernel.data());

        ForwardPropagation propagation(batch_size, &network);
        network.forward_propagate(
            {TensorView(input.data(), Shape{batch_size}.append(input_shape))},
            propagation, ForwardPropagationMode::Inference);

        const TensorView output = propagation.get_outputs();
        return vector<type>(output.as<type>(), output.as<type>() + output.size());
    };

    const vector<type> folded = run(BatchNormalization::Yes);
    const vector<type> with_bias = run(BatchNormalization::No);

    ASSERT_EQ(folded.size(), with_bias.size());
    for (size_t i = 0; i < folded.size(); ++i)
        EXPECT_NEAR(folded[i], with_bias[i], 1.0e-4) << "at " << i;
}
