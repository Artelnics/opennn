// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"
#include "tests/common/numerical_derivatives.h"

#include <future>
#include <utility>

#include "opennn/core/configuration.h"
#include "opennn/core/device_backend.h"
#include "opennn/network/layers/convolutional_layer.h"
#include "opennn/core/tensor_types.h"
#include "opennn/network/layers/flatten_layer.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/network/layers/scaling_layer.h"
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
    EXPECT_EQ(convolutional_layer.get_activation_function(), activation_function_from_string(parameters.activation_function));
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

TEST(ConvolutionalLayerTest, ResidualLayerKeepsBatchNormalization)
{
    Convolutional layer({4, 4, 8}, {1, 1, 8, 8}, "ReLU", {1, 1}, "Same", BatchNormalization::Yes);
    layer.set_residual(true);

    EXPECT_THROW(layer.set_batch_normalization(false), runtime_error);
    EXPECT_TRUE(layer.get_batch_normalization());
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

namespace
{

// The extents of a convolution as ConvolutionKernel takes them.
struct ConvolutionCase
{
    Index batch = 1;
    Index height = 1;
    Index width = 1;
    Index channels = 1;
    Index kernels = 1;
    Index kernel_height = 1;
    Index kernel_width = 1;
    Index row_stride = 1;
    Index column_stride = 1;
    Index padding_height = 0;
    Index padding_width = 0;

    Index output_height() const { return (height + 2 * padding_height - kernel_height) / row_stride + 1; }
    Index output_width() const { return (width + 2 * padding_width - kernel_width) / column_stride + 1; }
    Shape input_shape() const { return {batch, height, width, channels}; }
    Shape output_shape() const { return {batch, output_height(), output_width(), kernels}; }
    Shape weight_shape() const { return {kernels, kernel_height, kernel_width, channels}; }
};

}

static string describe(const ConvolutionCase& c)
{
    return format("batch {} {}x{}x{} k{}x{}x{} s{}x{} p{}x{}", c.batch, c.height, c.width, c.channels,
                  c.kernel_height, c.kernel_width, c.kernels, c.row_stride, c.column_stride,
                  c.padding_height, c.padding_width);
}

// Padded and strided, rectangular, and 1x1 convolutions, from the largest
// scratch to the smallest, at batches below and above the team: some workers
// draw no image, others several, and each case finds the last one's data in
// the scratch the CPU convolutions share.
static vector<ConvolutionCase> cpu_convolution_cases()
{
    const Index team = Index(get_threads_number());
    return {{.batch = 3, .height = 7, .width = 6, .channels = 5, .kernels = 4,
             .kernel_height = 3, .kernel_width = 3, .padding_height = 1, .padding_width = 1},
            {.batch = 1, .height = 9, .width = 8, .channels = 2, .kernels = 3,
             .kernel_height = 5, .kernel_width = 3, .row_stride = 2, .padding_height = 2, .padding_width = 1},
            {.batch = 2 * team + 1, .height = 4, .width = 4, .channels = 3, .kernels = 8}};
}

// Values in [-1, 1], in steps of 1/1000, with no short period, in the
// aligned storage the kernel's vector maps require.
static VectorR pattern(Index count, uint32_t seed)
{
    VectorR values(count);
    for (Index i = 0; i < count; ++i)
    {
        uint32_t bits = (uint32_t(i) + 1u) * 2654435761u ^ (seed * 2246822519u);
        bits ^= bits >> 15;
        bits *= 2654435761u;
        bits ^= bits >> 13;
        values(i) = float(bits % 2001u) / 1000.0f - 1.0f;
    }
    return values;
}

// Calls tap(input, weight, output) with the flat indices of every product the
// convolution sums: NHWC images, OHWI kernels as ConvolutionKernel stores
// them, zero padding.
template<typename Tap>
static void for_each_tap(const ConvolutionCase& c, Tap&& tap)
{
    const Index output_height = c.output_height();
    const Index output_width = c.output_width();

    for (Index n = 0; n < c.batch; ++n)
        for (Index p = 0; p < output_height; ++p)
            for (Index q = 0; q < output_width; ++q)
                for (Index k = 0; k < c.kernels; ++k)
                    for (Index r = 0; r < c.kernel_height; ++r)
                        for (Index s = 0; s < c.kernel_width; ++s)
                        {
                            const Index h = p * c.row_stride - c.padding_height + r;
                            const Index w = q * c.column_stride - c.padding_width + s;
                            if (h < 0 || h >= c.height || w < 0 || w >= c.width) continue;
                            for (Index i = 0; i < c.channels; ++i)
                                tap(size_t(((n * c.height + h) * c.width + w) * c.channels + i),
                                    size_t(((k * c.kernel_height + r) * c.kernel_width + s) * c.channels + i),
                                    size_t(((n * output_height + p) * output_width + q) * c.kernels + k));
                        }
}

// The convolution in double, from its definition.
static vector<double> direct_convolution(const ConvolutionCase& c, const float* input, const float* weights)
{
    vector<double> output(size_t(c.output_shape().size()), 0.0);
    for_each_tap(c, [&](size_t x, size_t w, size_t y) { output[y] += double(input[x]) * double(weights[w]); });
    return output;
}

// A kernel in OIHW order, as get_folded_parameters gives it and the loaders
// take it, in OHWI order.
static vector<float> ohwi_from_oihw(const ConvolutionCase& c, const float* oihw)
{
    vector<float> ohwi(size_t(c.weight_shape().size()));
    for (Index o = 0; o < c.kernels; ++o)
        for (Index i = 0; i < c.channels; ++i)
            for (Index h = 0; h < c.kernel_height; ++h)
                for (Index w = 0; w < c.kernel_width; ++w)
                    ohwi[size_t(((o * c.kernel_height + h) * c.kernel_width + w) * c.channels + i)]
                        = oihw[size_t(((o * c.channels + i) * c.kernel_height + h) * c.kernel_width + w)];
    return ohwi;
}

// The extents of a layer's convolution at a batch.
static ConvolutionCase convolution_case(const Convolutional& layer, Index batch)
{
    const Shape input = layer.get_input_shape();
    return {.batch = batch, .height = input[0], .width = input[1], .channels = input[2],
            .kernels = layer.get_kernels_number(), .kernel_height = layer.get_kernel_height(),
            .kernel_width = layer.get_kernel_width(), .row_stride = layer.get_row_stride(),
            .column_stride = layer.get_column_stride(), .padding_height = layer.get_padding_height(),
            .padding_width = layer.get_padding_width()};
}

static void configure(ConvolutionKernel& kernel, const ConvolutionCase& c)
{
    tie(kernel.input_height, kernel.input_width, kernel.kernel_channels, kernel.kernels_number,
        kernel.kernel_height, kernel.kernel_width, kernel.row_stride, kernel.column_stride,
        kernel.padding_height, kernel.padding_width)
        = tie(c.height, c.width, c.channels, c.kernels, c.kernel_height, c.kernel_width,
              c.row_stride, c.column_stride, c.padding_height, c.padding_width);
}

// The largest difference from the reference as a fraction of the reference's
// largest magnitude; infinite when a value is not finite, as the NaN an
// unwritten output keeps.
static double relative_error(const float* observed, const vector<double>& reference)
{
    double worst = 0.0;
    double largest = 0.0;
    for (size_t i = 0; i < reference.size(); ++i)
    {
        if (!isfinite(observed[i])) return numeric_limits<double>::infinity();
        worst = max(worst, abs(double(observed[i]) - reference[i]));
        largest = max(largest, abs(reference[i]));
    }
    return largest > 0.0 ? worst / largest : worst;
}

TEST(ConvolutionalLayerTest, CpuForwardMatchesDirectConvolution)
{
    uint32_t seed = 1;
    for (const ConvolutionCase& c : cpu_convolution_cases())
        for (const bool use_bias : {false, true})
            for (const bool relu : {false, true})
            {
                SCOPED_TRACE(describe(c) + (use_bias ? " bias" : "") + (relu ? " relu" : ""));

                VectorR input = pattern(c.input_shape().size(), seed++);
                VectorR weights = pattern(c.weight_shape().size(), seed++);
                VectorR bias = pattern(c.kernels, seed++);
                VectorR output = VectorR::Constant(c.output_shape().size(), numeric_limits<float>::quiet_NaN());

                ConvolutionKernel kernel;
                configure(kernel, c);
                kernel.use_bias = use_bias;
                kernel.fuse_relu = relu;
                kernel.weights = TensorView(weights.data(), c.weight_shape());
                if (use_bias) kernel.bias = TensorView(bias.data(), Shape{c.kernels});

                TensorView output_view(output.data(), c.output_shape());
                kernel.forward(TensorView(input.data(), c.input_shape()), output_view);

                vector<double> expected = direct_convolution(c, input.data(), weights.data());
                for (size_t y = 0; y < expected.size(); ++y)
                {
                    if (use_bias) expected[y] += double(bias(Index(y) % c.kernels));
                    if (relu) expected[y] = max(expected[y], 0.0);
                }

                EXPECT_LT(relative_error(output.data(), expected), 1.0e-5);
            }
}

TEST(ConvolutionalLayerTest, CpuBackwardMatchesDirectConvolution)
{
    uint32_t seed = 100;
    for (const ConvolutionCase& c : cpu_convolution_cases())
        for (const bool with_input_delta : {false, true})
        {
            SCOPED_TRACE(describe(c) + (with_input_delta ? " with input delta" : ""));

            VectorR input = pattern(c.input_shape().size(), seed++);
            VectorR weights = pattern(c.weight_shape().size(), seed++);
            VectorR output_delta = pattern(c.output_shape().size(), seed++);
            VectorR addend = pattern(c.input_shape().size(), seed++);

            const float unwritten = numeric_limits<float>::quiet_NaN();
            VectorR weight_gradient = VectorR::Constant(weights.size(), unwritten);
            VectorR bias_gradient = VectorR::Constant(c.kernels, unwritten);
            VectorR input_delta = VectorR::Constant(input.size(), unwritten);

            ConvolutionKernel kernel;
            configure(kernel, c);
            kernel.use_bias = true;
            kernel.weights = TensorView(weights.data(), c.weight_shape());
            kernel.weight_gradient = TensorView(weight_gradient.data(), c.weight_shape());
            kernel.bias_gradient = TensorView(bias_gradient.data(), Shape{c.kernels});

            TensorView input_delta_view = with_input_delta ? TensorView(input_delta.data(), c.input_shape())
                                                           : TensorView{};
            kernel.backward(TensorView(input.data(), c.input_shape()),
                            TensorView(output_delta.data(), c.output_shape()), input_delta_view,
                            with_input_delta ? TensorView(addend.data(), c.input_shape()) : TensorView{});

            vector<double> expected_weight_gradient(size_t(weights.size()), 0.0);
            vector<double> expected_input_delta(addend.data(), addend.data() + addend.size());
            for_each_tap(c, [&](size_t x, size_t w, size_t y)
            {
                expected_weight_gradient[w] += double(output_delta(Index(y))) * double(input(Index(x)));
                expected_input_delta[x] += double(output_delta(Index(y))) * double(weights(Index(w)));
            });

            vector<double> expected_bias_gradient(size_t(c.kernels), 0.0);
            for (Index y = 0; y < output_delta.size(); ++y)
                expected_bias_gradient[size_t(y % c.kernels)] += double(output_delta(y));

            EXPECT_LT(relative_error(weight_gradient.data(), expected_weight_gradient), 1.0e-5);
            EXPECT_LT(relative_error(bias_gradient.data(), expected_bias_gradient), 1.0e-5);
            if (with_input_delta)
                EXPECT_LT(relative_error(input_delta.data(), expected_input_delta), 1.0e-5);
        }
}

// The CPU convolutions a thread runs share one scratch. Layers whose patches
// take more of it, then less, then more must each read only what they wrote,
// forward and backward.
TEST(ConvolutionalLayerTest, LayersOfDifferentSizesShareTheCpuScratch)
{
    const Shape input_shape{9, 9, 2};
    const auto add_convolutions = [&](Network& network, const string& activation)
    {
        network.add_layer(make_unique<Convolutional>(input_shape, Shape{5, 5, 2, 3}, activation));
        network.add_layer(make_unique<Convolutional>(Shape{5, 5, 3}, Shape{1, 1, 3, 4}, "Identity"));
        network.add_layer(make_unique<Convolutional>(Shape{5, 5, 4}, Shape{3, 3, 4, 6}, activation,
                                                     Shape{1, 1}, "Same"));
    };
    const auto set_parameters = [](Network& network)
    {
        VectorMap parameters = network.get_parameters_map();
        const VectorR values = pattern(parameters.size(), 7);
        for (Index i = 0; i < parameters.size(); ++i)
            parameters(i) = 0.3f * values(i);
    };

    {
        SCOPED_TRACE("inference against the convolutions in double, layer by layer");

        Network network;
        add_convolutions(network, "ReLU");
        network.compile(Device::CPU);
        set_parameters(network);

        const Index batch = 3;
        VectorR input = pattern(batch * input_shape.size(), 8);
        ForwardPropagation propagation(batch, &network, ForwardPropagationMode::Inference);
        network.forward_propagate({TensorView(input.data(), Shape{batch}.append(input_shape))},
                                  propagation, ForwardPropagationMode::Inference);

        vector<float> activations(input.data(), input.data() + input.size());
        vector<double> expected;
        for (Index index = 0; index < 3; ++index)
        {
            const auto& layer = static_cast<const Convolutional&>(*network.get_layer(index));
            const ConvolutionCase c = convolution_case(layer, batch);
            vector<float> kernel_oihw, bias;
            layer.get_folded_parameters(kernel_oihw, bias);

            const vector<float> kernel_ohwi = ohwi_from_oihw(c, kernel_oihw.data());
            expected = direct_convolution(c, activations.data(), kernel_ohwi.data());
            for (size_t y = 0; y < expected.size(); ++y)
            {
                expected[y] += double(bias[y % size_t(c.kernels)]);
                if (layer.get_activation_function() == ActivationFunction::ReLU)
                    expected[y] = max(expected[y], 0.0);
            }
            activations.assign(expected.begin(), expected.end());
        }

        const TensorView output = propagation.get_outputs();
        ASSERT_EQ(size_t(output.size()), expected.size());
        EXPECT_LT(relative_error(output.as<float>(), expected), 1.0e-5);
    }

    {
        // Identity throughout: a central difference across a ReLU's corner
        // measures a chord.
        SCOPED_TRACE("backward against finite differences");

        TabularDataset dataset(5, input_shape, Shape{1});
        dataset.set_data_random();
        dataset.set_sample_roles("Training");

        Network network;
        add_convolutions(network, "Identity");
        network.add_layer(make_unique<Flatten>(Shape{5, 5, 6}));
        network.add_layer(make_unique<opennn::Dense>(Shape{150}, Shape{1}, "Identity"));
        network.compile(Device::CPU);
        set_parameters(network);

        Loss loss(&network, &dataset);
        loss.set_error(Loss::Error::MeanSquaredError);

        const VectorR gradient = calculate_gradient(loss);
        const VectorR numerical_gradient = calculate_numerical_gradient(loss);
        const float gradient_scale = gradient.array().abs().maxCoeff();

        EXPECT_LT((gradient - numerical_gradient).array().abs().maxCoeff(),
                  max(type(1.0e-3), type(1.0e-2) * gradient_scale));
    }
}

// Inference on the host applies each batch normalization from its running
// statistics, then the residual and ReLU: a stem, a residual block over the
// stem's output and an Identity head, against the convolutions in double.
TEST(ConvolutionalLayerTest, CpuInferenceAppliesBatchNormalizationResidualAndRelu)
{
    const Index batch = 3;
    const Shape input_shape{5, 6, 3};
    const Shape features{5, 6, 4};

    Network network;
    network.add_layer(make_unique<Convolutional>(input_shape, Shape{3, 3, 3, 4}, "ReLU", Shape{1, 1}, "Same",
                                                 BatchNormalization::Yes, "stem"),
                      {-1});
    auto block = make_unique<Convolutional>(features, Shape{3, 3, 4, 4}, "ReLU", Shape{1, 1}, "Same",
                                            BatchNormalization::Yes, "block");
    block->set_residual(true);
    network.add_layer(std::move(block), {0, 0});
    network.add_layer(make_unique<Convolutional>(features, Shape{1, 1, 4, 2}, "Identity", Shape{1, 1}, "Valid",
                                                 BatchNormalization::Yes, "head"),
                      {1});
    network.compile(Device::CPU);

    // Each layer's kernel and statistics, loaded, and its inference affine in double.
    vector<vector<float>> kernels(3);
    vector<vector<double>> scales(3), shifts(3);
    uint32_t seed = 400;
    for (Index index = 0; index < 3; ++index)
    {
        auto& layer = static_cast<Convolutional&>(*network.get_layer(index));
        const ConvolutionCase c = convolution_case(layer, batch);

        const VectorR kernel_oihw = pattern(c.weight_shape().size(), seed++);
        const VectorR gamma = VectorR::Ones(c.kernels) + 0.5f * pattern(c.kernels, seed++);
        const VectorR beta = pattern(c.kernels, seed++);
        const VectorR mean = pattern(c.kernels, seed++);
        const VectorR variance = VectorR::Ones(c.kernels) + 0.75f * pattern(c.kernels, seed++);
        layer.load_conv_batch_normalization(kernel_oihw.data(), gamma.data(), beta.data(),
                                            mean.data(), variance.data());

        kernels[size_t(index)] = ohwi_from_oihw(c, kernel_oihw.data());
        for (Index k = 0; k < c.kernels; ++k)
        {
            const double scale = double(gamma(k)) / sqrt(double(variance(k)) + double(BN_EPSILON));
            scales[size_t(index)].push_back(scale);
            shifts[size_t(index)].push_back(double(beta(k)) - double(mean(k)) * scale);
        }
    }

    VectorR input = pattern(batch * input_shape.size(), 450);
    ForwardPropagation propagation(batch, &network, ForwardPropagationMode::Inference);
    network.forward_propagate({TensorView(input.data(), Shape{batch}.append(input_shape))},
                              propagation, ForwardPropagationMode::Inference);

    const auto normalized = [&](Index index, const vector<double>& x, const vector<double>* residual, bool relu)
    {
        const ConvolutionCase c =
            convolution_case(static_cast<const Convolutional&>(*network.get_layer(index)), batch);
        const vector<float> x_float(x.begin(), x.end());
        vector<double> y = direct_convolution(c, x_float.data(), kernels[size_t(index)].data());
        for (size_t i = 0; i < y.size(); ++i)
        {
            const size_t k = i % size_t(c.kernels);
            y[i] = scales[size_t(index)][k] * y[i] + shifts[size_t(index)][k] + (residual ? (*residual)[i] : 0.0);
            if (relu) y[i] = max(y[i], 0.0);
        }
        return y;
    };

    const vector<double> stem = normalized(0, vector<double>(input.data(), input.data() + input.size()), nullptr, true);
    const vector<double> block_output = normalized(1, stem, &stem, true);
    const vector<double> head = normalized(2, block_output, nullptr, false);

    const TensorView output = propagation.get_outputs();
    ASSERT_EQ(size_t(output.size()), head.size());
    EXPECT_LT(relative_error(output.as<float>(), head), 1.0e-5);
}

// Where inference folds the batch normalization into the convolution and
// widens the input, from the device and the declared type: on the host
// always; on CUDA with fp32 or bf16 weights, where an input of one to three
// channels is widened to four and, under a stride-2 convolution, also offered
// as two-by-two blocks of pixels of four times the channels, rounded up to
// multiples of 4 and of 16. The arena then leaves ConvolutionView out and
// plans the largest widened layout, in the activations' type.
TEST(ConvolutionalLayerTest, InferencePlanFollowsTheDeviceAndTheDeclaredType)
{
    const Index batch = 2;
    const Index height = 10;
    const Index width = 9;
    const size_t convolution_view = 1;
    const size_t widened_input = 5;

    for (const Device device_kind : {Device::CPU, Device::CUDA})
        for (const Type dtype : {Type::FP32, Type::BF16, Type::INT8})
            for (const bool batch_normalization : {false, true})
                for (const Index channels : {Index(1), Index(3), Index(4), Index(8)})
                    for (const Index stride : {Index(1), Index(2)})
                    {
                        SCOPED_TRACE(format("{} {}, {} batch normalization, {} channels, stride {}",
                                            device_kind == Device::CUDA ? "CUDA" : "CPU",
                                            dtype == Type::FP32 ? "fp32" : dtype == Type::BF16 ? "bf16" : "int8",
                                            batch_normalization ? "with" : "without", channels, stride));

                        Convolutional layer(Shape{height, width, channels}, Shape{3, 3, channels, 8}, "ReLU",
                                            Shape{stride, stride}, "Same",
                                            batch_normalization ? BatchNormalization::Yes : BatchNormalization::No);
                        layer.set_compute_device(device_kind);
                        layer.set_compute_dtype(dtype);

                        const bool folds = batch_normalization
                            && (device_kind == Device::CPU
                                || (device::is_cuda_build() && (dtype == Type::FP32 || dtype == Type::BF16)));
                        const bool widens = folds && device_kind == Device::CUDA && channels < 4;

                        // The "Same" output has ceil(n / 2) of an extent n, and the
                        // kernel halved to 2x2 reads one block more.
                        Index widened_size = height * width * 4;
                        if (stride == 2)
                            for (const Index multiple : {Index(4), Index(16)})
                                widened_size = max(widened_size, (ceil_div(height, 2) + 1) * (ceil_div(width, 2) + 1)
                                                                     * ceil_div(4 * channels, multiple) * multiple);
                        const Shape widened_shape = widens ? Shape{batch, widened_size} : Shape{};

                        const vector<TensorSpec> specs = layer.get_forward_specs(batch);
                        ASSERT_EQ(specs.size(), size_t(6));
                        EXPECT_EQ(specs[convolution_view - 1].inference_elidable, folds);
                        EXPECT_FALSE(specs[widened_input - 1].inference_elidable);
                        EXPECT_EQ(layer.widens_input(), widens);
                        EXPECT_EQ(specs[widened_input - 1].shape, widened_shape);
                        EXPECT_EQ(specs[widened_input - 1].dtype, dtype == Type::FP32 ? Type::FP32 : Type::BF16);
                    }
}

namespace
{

// A convolution of the residual image network below, for its reference in
// double: the kernel in OHWI order and each kernel's inference scale and
// shift, 1 and the bias without batch normalization.
struct ReferenceConvolution
{
    vector<float> kernel;
    vector<double> scale;
    vector<double> shift;
};

}

// An image network as ResNet starts one: images scaled from [0, 255], a 3x3
// stride-2 stem over their three channels, a 1x1 and a 3x3 convolution with
// the stem's output added back, each with batch normalization and ReLU, and a
// 1x1 head with bias.
static void add_residual_image_network(Network& network)
{
    const Shape image{10, 10, 3};
    const Shape features{5, 5, 8};

    network.add_layer(make_unique<Scaling>(image, ScalerMethod::ImageMinMax), {-1});
    network.add_layer(make_unique<Convolutional>(image, Shape{3, 3, 3, 8}, "ReLU", Shape{2, 2}, "Same",
                                                 BatchNormalization::Yes, "stem"),
                      {0});
    network.add_layer(make_unique<Convolutional>(features, Shape{1, 1, 8, 8}, "ReLU", Shape{1, 1}, "Same",
                                                 BatchNormalization::Yes, "expand"),
                      {1});
    auto block = make_unique<Convolutional>(features, Shape{3, 3, 8, 8}, "ReLU", Shape{1, 1}, "Same",
                                            BatchNormalization::Yes, "block");
    block->set_residual(true);
    network.add_layer(std::move(block), {2, 1});
    network.add_layer(make_unique<Convolutional>(features, Shape{1, 1, 8, 4}, "Identity", Shape{1, 1}, "Valid",
                                                 BatchNormalization::No, "head"),
                      {3});
}

// Loads that network's convolutions, after its compile and before its first
// pass, with the same values on every device, and returns them.
static vector<ReferenceConvolution> load_residual_image_network(Network& network)
{
    vector<ReferenceConvolution> references;
    uint32_t seed = 700;
    for (Index index = 1; index < network.get_layers_number(); ++index)
    {
        auto& layer = static_cast<Convolutional&>(*network.get_layer(index));
        const ConvolutionCase c = convolution_case(layer, 1);
        const VectorR kernel_oihw = pattern(c.weight_shape().size(), seed++);
        ReferenceConvolution reference{ohwi_from_oihw(c, kernel_oihw.data()), {}, {}};

        if (layer.get_batch_normalization())
        {
            const VectorR gamma = VectorR::Ones(c.kernels) + 0.5f * pattern(c.kernels, seed++);
            const VectorR beta = pattern(c.kernels, seed++);
            const VectorR mean = pattern(c.kernels, seed++);
            const VectorR variance = VectorR::Ones(c.kernels) + 0.75f * pattern(c.kernels, seed++);
            layer.load_conv_batch_normalization(kernel_oihw.data(), gamma.data(), beta.data(),
                                                mean.data(), variance.data());
            for (Index k = 0; k < c.kernels; ++k)
            {
                const double scale = double(gamma(k)) / sqrt(double(variance(k)) + double(BN_EPSILON));
                reference.scale.push_back(scale);
                reference.shift.push_back(double(beta(k)) - double(mean(k)) * scale);
            }
        }
        else
        {
            const VectorR bias = pattern(c.kernels, seed++);
            layer.load_onnx_conv_bias(bias.data(), kernel_oihw.data());
            reference.scale.assign(size_t(c.kernels), 1.0);
            reference.shift.assign(bias.data(), bias.data() + c.kernels);
        }

        references.push_back(std::move(reference));
    }
    return references;
}

// That network's outputs for `images` in double.
static vector<double> residual_image_reference(const Network& network,
                                               const vector<ReferenceConvolution>& references,
                                               const VectorR& images, Index batch)
{
    const auto convolve = [&](Index index, const vector<double>& x, const vector<double>* residual)
    {
        const auto& layer = static_cast<const Convolutional&>(*network.get_layer(index));
        const ConvolutionCase c = convolution_case(layer, batch);
        const ReferenceConvolution& reference = references[size_t(index - 1)];
        const bool relu = layer.get_activation_function() == ActivationFunction::ReLU;

        const vector<float> x_float(x.begin(), x.end());
        vector<double> y = direct_convolution(c, x_float.data(), reference.kernel.data());
        for (size_t i = 0; i < y.size(); ++i)
        {
            const size_t k = i % size_t(c.kernels);
            y[i] = reference.scale[k] * y[i] + reference.shift[k] + (residual ? (*residual)[i] : 0.0);
            if (relu) y[i] = max(y[i], 0.0);
        }
        return y;
    };

    vector<double> scaled(images.data(), images.data() + images.size());
    for (double& value : scaled) value /= 255.0;

    const vector<double> stem = convolve(1, scaled, nullptr);
    const vector<double> expand = convolve(2, stem, nullptr);
    const vector<double> block = convolve(3, expand, &stem);
    return convolve(4, block, nullptr);
}

// Images of 10x10 pixels of three channels, whole values in [0, 255], which
// bf16 holds exactly.
static VectorR residual_network_images(Index batch)
{
    VectorR images = pattern(batch * 10 * 10 * 3, 750);
    images.array() = ((images.array() + 1.0f) * 127.5f).round();
    return images;
}

// That network in inference on the host in fp32 and on CUDA in fp32 and bf16.
// Every batch normalization folds into its convolution, so the arena leaves
// ConvolutionView out, which training keeps. On CUDA the stem's input is
// widened, in the largest of its layouts: 10x10 pixels of 4 channels, or the
// 6x6 two-by-two blocks its kernel, halved to 2x2, reads for the 5x5 output,
// of 12 channels rounded up to 12 or 16. The scaling layer writes it in place
// of its own output, which may then stay unwritten. Both calls, the first of
// which times the layouts, match the network in double.
TEST(ConvolutionalLayerTest, ResidualImageNetworkFoldsAndWidensAsPlanned)
{
    const Index batch = 2;
    const size_t convolution_view = 1;
    const size_t widened_input = 5;
    const Index widened_size = max({Index(10 * 10 * 4), Index(6 * 6 * 12), Index(6 * 6 * 16)});
    VectorR images = residual_network_images(batch);

    for (const auto& [device_kind, dtype] : {pair{Device::CPU, Type::FP32}, pair{Device::CUDA, Type::FP32},
                                             pair{Device::CUDA, Type::BF16}})
    {
        if (device_kind == Device::CUDA && !device::has_cuda_device()) continue;
        if (dtype == Type::BF16 && device::cuda_compute_capability() < 80) continue;
        const bool cuda = device_kind == Device::CUDA;
        SCOPED_TRACE(format("{} {}", cuda ? "CUDA" : "CPU", dtype == Type::BF16 ? "bf16" : "fp32"));

        Configuration::instance().set(device_kind, dtype);
        Network network;
        add_residual_image_network(network);
        network.compile();
        const vector<double> expected =
            residual_image_reference(network, load_residual_image_network(network), images, batch);

        ForwardPropagation inference(batch, &network, ForwardPropagationMode::Inference);
        const ForwardPropagation training(batch, &network, ForwardPropagationMode::Training);
        for (size_t layer = 1; layer < 5; ++layer)
        {
            SCOPED_TRACE(network.get_layer(Index(layer))->get_label());
            const bool batch_normalization = layer < 4;
            const Shape widened_shape = cuda && layer == 1 ? Shape{batch, widened_size} : Shape{};
            // The product and both saved statistics are needed only to train a normalized layer.
            for (size_t slot = convolution_view; slot <= convolution_view + 2; ++slot)
            {
                EXPECT_TRUE(inference.slots[layer][slot].empty());
                EXPECT_EQ(training.slots[layer][slot].empty(), !batch_normalization);
            }
            EXPECT_EQ(inference.slots[layer][widened_input].get_shape(), widened_shape);
            EXPECT_TRUE(training.slots[layer][widened_input].empty());
        }
        if (cuda)
        {
            EXPECT_EQ(inference.slots[1][widened_input].get_type(), dtype);
        }
        EXPECT_EQ(inference.output_may_stay_unwritten(0), cuda);

        const double tolerance = !cuda ? 1.0e-5 : dtype == Type::BF16 ? 3.0e-2 : 5.0e-3;
        MatrixR outputs;
        for (int call = 0; call < 2; ++call)
        {
            network.calculate_outputs({TensorView(images.data(), Shape{batch, 10, 10, 3})}, inference, outputs);
            ASSERT_EQ(size_t(outputs.size()), expected.size());
            EXPECT_LT(relative_error(outputs.data(), expected), tolerance) << "call " << call;
        }
    }
}

// Deployed for bf16 inference, the convolutions whose input channels are a
// multiple of 8 take their batch normalization's scale into their weights;
// the stem, over three, keeps it in the graph. The outputs stay those of the
// network in double, and a training pass stops at the first layer whose
// weights took it.
TEST(ConvolutionalLayerTest, Bf16DeploymentTakesTheScaleWhereTheChannelsAreAMultipleOf8)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    if (device::cuda_compute_capability() < 80) GTEST_SKIP() << "bf16 needs compute capability 8.0.";

    const Index batch = 2;
    VectorR images = residual_network_images(batch);
    const TensorView input(images.data(), Shape{batch, 10, 10, 3});

    Configuration::instance().set(Device::CUDA, Type::BF16);
    Network network;
    add_residual_image_network(network);
    network.compile();
    const vector<double> expected =
        residual_image_reference(network, load_residual_image_network(network), images, batch);
    network.upload_parameters_for_inference();

    ForwardPropagation inference(batch, &network, ForwardPropagationMode::Inference);
    MatrixR outputs;
    for (int call = 0; call < 2; ++call)
    {
        network.calculate_outputs({input}, inference, outputs);
        ASSERT_EQ(size_t(outputs.size()), expected.size());
        EXPECT_LT(relative_error(outputs.data(), expected), 3.0e-2) << "call " << call;
    }

    ForwardPropagation training(batch, &network, ForwardPropagationMode::Training);
    try
    {
        network.forward_propagate({input}, training, ForwardPropagationMode::Training);
        ADD_FAILURE() << "a training pass ran on weights that carry the batch normalization scale";
    }
    catch (const exception& error)
    {
        const string message = error.what();
        EXPECT_NE(message.find("'expand'"), string::npos) << message;
        EXPECT_NE(message.find("folded in"), string::npos) << message;
    }
}

// A convolution reads the input a scaling layer widens for it only where its
// pass widens one: in a training pass, which plans no widened input, in a
// convolution over eight channels, which is not widened, and on the host, it
// declines without asking for the input. It declines as well when the input
// is not written. After these declines the network's next pass still matches
// the network in double.
TEST(ConvolutionalLayerTest, WidenedPassDeclinesWithoutAWidenedInput)
{
    const Index batch = 2;
    VectorR images = residual_network_images(batch);
    const TensorView input(images.data(), Shape{batch, 10, 10, 3});

    for (const Device device_kind : {Device::CPU, Device::CUDA})
    {
        if (device_kind == Device::CUDA && !device::has_cuda_device()) continue;
        const bool cuda = device_kind == Device::CUDA;
        SCOPED_TRACE(cuda ? "CUDA" : "CPU");

        Configuration::instance().set(device_kind, Type::FP32);
        Network network;
        add_residual_image_network(network);
        network.compile();
        const vector<double> expected =
            residual_image_reference(network, load_residual_image_network(network), images, batch);

        ForwardPropagation inference(batch, &network, ForwardPropagationMode::Inference);
        ForwardPropagation training(batch, &network, ForwardPropagationMode::Training);
        MatrixR outputs;
        network.calculate_outputs({input}, inference, outputs);

        int fills = 0;
        const auto fill = [&fills](bool written)
        {
            return function<bool(TensorView&, const SpaceToDepth*)>(
                [&fills, written](TensorView&, const SpaceToDepth*) { ++fills; return written; });
        };

        auto& stem = static_cast<Convolutional&>(*network.get_layer(1));
        auto& expand = static_cast<Convolutional&>(*network.get_layer(2));

        // A training pass holds the stem's input on the network's device, and
        // the stem's plan does not depend on the pass: on CUDA only the
        // widened input it lacks makes it decline.
        const size_t widened_input = 5;
        EXPECT_EQ(training.inputs[1][0].is_cuda(), cuda);
        EXPECT_TRUE(training.slots[1][widened_input].empty());
        EXPECT_FALSE(stem.forward_propagate_widened(training, 1, fill(true)));
        EXPECT_FALSE(expand.forward_propagate_widened(inference, 2, fill(true)));
        if (!cuda)
        {
            EXPECT_FALSE(stem.forward_propagate_widened(inference, 1, fill(true)));
        }
        EXPECT_EQ(fills, 0);

        if (cuda)
        {
            EXPECT_FALSE(stem.forward_propagate_widened(inference, 1, fill(false)));
            EXPECT_EQ(fills, 1);
        }

        network.calculate_outputs({input}, inference, outputs);
        ASSERT_EQ(size_t(outputs.size()), expected.size());
        EXPECT_LT(relative_error(outputs.data(), expected), cuda ? 5.0e-3 : 1.0e-5);
    }
}

// The convolution over a widened input keeps the kernels, steps, padding and
// configuration of the layer's, reads the widened extents and takes none of
// its weights. Over two-by-two blocks of pixels its kernel is halved,
// rounding up, and steps over them one by one with no padding.
TEST(ConvolutionalLayerTest, WidenedConvolutionKeepsTheLayersGeometry)
{
    const ConvolutionCase c{.height = 13, .width = 11, .channels = 3, .kernels = 8, .kernel_height = 7,
                            .kernel_width = 5, .row_stride = 2, .column_stride = 2, .padding_height = 3,
                            .padding_width = 2};
    // The source differs from a new kernel in every field checked below.
    VectorR weights = pattern(c.weight_shape().size(), 1);
    ConvolutionKernel source;
    configure(source, c);
    source.compute_dtype = Type::BF16;
    source.weights_dtype = Type::BF16;
    source.use_bias = false;
    source.fuse_relu = true;
    source.weights = TensorView(weights.data(), c.weight_shape());

    const unique_ptr<ConvolutionKernel> widened = source.widened(Shape{13, 11, 4}, false);
    EXPECT_EQ(widened->geometry(), (std::array<Index, 10>{13, 11, 4, 8, 7, 5, 2, 2, 3, 2}));

    // The 7x6 output reads 10x8 blocks with the kernel halved to 4x3.
    const unique_ptr<ConvolutionKernel> blocked = source.widened(Shape{10, 8, 16}, true);
    EXPECT_EQ(blocked->geometry(), (std::array<Index, 10>{10, 8, 16, 8, 4, 3, 1, 1, 0, 0}));

    for (const ConvolutionKernel* kernel : {widened.get(), blocked.get()})
    {
        EXPECT_EQ(kernel->compute_dtype, Type::BF16);
        EXPECT_EQ(kernel->weights_dtype, Type::BF16);
        EXPECT_FALSE(kernel->use_bias);
        EXPECT_TRUE(kernel->fuse_relu);
        EXPECT_TRUE(kernel->weights.empty());
    }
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

// The exported kernel and bias carry the batch normalization's inference
// affine: each kernel scaled by gamma over the root of its running variance,
// a negative one counting as zero, plus BN_EPSILON, and the bias beta less the
// running mean times that scale.
TEST(ConvolutionalLayerTest, FoldedParametersApplyTheBatchNormalizationAffine)
{
    const Index channels = 2;
    const Index kernels = 3;

    Network network;
    network.add_layer(make_unique<Convolutional>(Shape{2, 2, channels}, Shape{1, 1, channels, kernels},
                                                 "Identity", Shape{1, 1}, "Valid", BatchNormalization::Yes));
    network.compile();

    // A 1x1 kernel in OIHW layout is one row of input channels per kernel.
    const vector<float> kernel{0.5f, -1.0f, 2.0f, 0.25f, -0.75f, 1.5f};
    const vector<float> gamma{2.0f, -0.5f, 1.25f};
    const vector<float> beta{0.25f, 1.0f, -3.0f};
    const vector<float> mean{1.5f, -2.0f, 0.0f};
    const vector<float> variance{4.0f, -1.0f, 0.0625f};

    auto& convolutional = static_cast<Convolutional&>(*network.get_layer(0));
    convolutional.load_conv_batch_normalization(kernel.data(), gamma.data(), beta.data(),
                                                mean.data(), variance.data());

    vector<float> folded_kernel, folded_bias;
    convolutional.get_folded_parameters(folded_kernel, folded_bias);

    ASSERT_EQ(folded_kernel.size(), kernel.size());
    ASSERT_EQ(folded_bias.size(), size_t(kernels));

    for (size_t o = 0; o < size_t(kernels); ++o)
    {
        const float scale = gamma[o] / sqrt(max(variance[o], 0.0f) + BN_EPSILON);
        EXPECT_FLOAT_EQ(folded_bias[o], beta[o] - mean[o] * scale) << "kernel " << o;
        for (size_t i = 0; i < size_t(channels); ++i)
            EXPECT_FLOAT_EQ(folded_kernel[o * size_t(channels) + i], kernel[o * size_t(channels) + i] * scale)
                << "kernel " << o << ", channel " << i;
    }
}

// A batch normalization folded into the host convolution's epilogue, with and
// without a residual and ReLU, against the convolution in double.
TEST(ConvolutionalLayerTest, CpuFoldedEpilogueMatchesDirectConvolution)
{
    uint32_t seed = 200;
    for (const ConvolutionCase& c : cpu_convolution_cases())
        for (const bool with_residual : {false, true})
            for (const bool relu : {false, true})
            {
                SCOPED_TRACE(describe(c) + (with_residual ? " residual" : "") + (relu ? " relu" : ""));

                VectorR input = pattern(c.input_shape().size(), seed++);
                VectorR weights = pattern(c.weight_shape().size(), seed++);
                const VectorR scale = pattern(c.kernels, seed++);
                const VectorR shift = pattern(c.kernels, seed++);
                const VectorR residual = pattern(c.output_shape().size(), seed++);
                VectorR output = VectorR::Constant(c.output_shape().size(), numeric_limits<float>::quiet_NaN());

                ConvolutionKernel kernel;
                configure(kernel, c);
                kernel.use_bias = false;
                kernel.weights = TensorView(weights.data(), c.weight_shape());

                const ConvolutionKernel::FoldedEpilogue folded{scale.data(), shift.data(),
                                                               with_residual ? residual.data() : nullptr, relu};
                TensorView output_view(output.data(), c.output_shape());
                kernel.forward(TensorView(input.data(), c.input_shape()), output_view, &folded);

                vector<double> expected = direct_convolution(c, input.data(), weights.data());
                for (size_t y = 0; y < expected.size(); ++y)
                {
                    const Index k = Index(y) % c.kernels;
                    expected[y] = double(scale(k)) * expected[y] + double(shift(k))
                                + (with_residual ? double(residual(Index(y))) : 0.0);
                    if (relu) expected[y] = max(expected[y], 0.0);
                }

                EXPECT_LT(relative_error(output.data(), expected), 1.0e-5);
            }
}

// Inference on the host never writes ConvolutionView, so the arena leaves it
// out; training, which normalizes with the batch's own statistics, keeps it.
TEST(ConvolutionalLayerTest, CpuInferenceLeavesConvolutionViewOut)
{
    const Shape input_shape{6, 6, 3};

    Network network;
    network.add_layer(make_unique<Convolutional>(input_shape, Shape{3, 3, 3, 4}, "ReLU", Shape{1, 1}, "Same",
                                                 BatchNormalization::Yes),
                      {-1});
    auto block = make_unique<Convolutional>(Shape{6, 6, 4}, Shape{1, 1, 4, 4}, "ReLU", Shape{1, 1}, "Same",
                                            BatchNormalization::Yes);
    block->set_residual(true);
    network.add_layer(std::move(block), {0, 0});
    network.compile(Device::CPU);
    network.set_parameters_random();

    // A convolutional layer's forward slots start with its input, then ConvolutionView.
    const size_t convolution_view = 1;
    const Index batch = 2;
    ForwardPropagation inference(batch, &network, ForwardPropagationMode::Inference);
    const ForwardPropagation training(batch, &network, ForwardPropagationMode::Training);
    for (size_t layer = 0; layer < 2; ++layer)
    {
        EXPECT_TRUE(inference.slots[layer][convolution_view].empty()) << "layer " << layer;
        EXPECT_FALSE(training.slots[layer][convolution_view].empty()) << "layer " << layer;
    }

    VectorR input = pattern(batch * input_shape.size(), 300);
    network.forward_propagate({TensorView(input.data(), Shape{batch}.append(input_shape))},
                              inference, ForwardPropagationMode::Inference);

    const TensorView output = inference.get_outputs();
    ASSERT_GT(output.size(), 0);
    for (Index i = 0; i < output.size(); ++i)
        ASSERT_TRUE(isfinite(output.as<float>()[i])) << "at " << i;
}
