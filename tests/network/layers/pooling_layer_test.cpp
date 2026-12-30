// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"
#include "tests/common/numerical_derivatives.h"

#include "opennn/network/layers/pooling_layer.h"
#include "opennn/network/layers/pooling_layer_3d.h"
#include "opennn/core/tensor_types.h"
#include "opennn/core/statistics.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/dataset/tabular_dataset.h"
#include "opennn/network/network.h"
#include "opennn/training/loss.h"
#include "opennn/core/json.h"
#include "opennn/core/device_backend.h"

#include <limits>

using namespace opennn;

Tensor4 generate_input_tensor_pooling(const MatrixR& data,
                                      const vector<Index>& row_indices,
                                      const vector<Index>& column_indices,
                                      const Shape& input_shape)
{
    Tensor4 input_vector(row_indices.size(),
                         input_shape[0],
                         input_shape[1],
                         input_shape[2]);

    fill_tensor_data(data, row_indices, column_indices,
                     span<float>(input_vector.data(), size_t(input_vector.size())));

    return input_vector;
}

struct PoolingLayerConfig {
    Shape input_shape;
    Shape pool_dimensions;
    Shape stride_shape;
    Shape padding_dimensions;
    PoolingMethod pooling_method;
    string test_name;
    Tensor4 input_data;
    Tensor4 expected_output;
};

class PoolingLayerTest : public ::testing::TestWithParam<PoolingLayerConfig> {};

namespace
{

Json pooling_json_body(const Shape& pool_shape,
                       const Shape& stride_shape = {1, 1},
                       const Shape& padding_shape = {0, 0},
                       const string& pooling_method = "MaxPooling")
{
    Json body = Json::make_object();
    body.set("PoolHeight", pool_shape[0]);
    body.set("PoolWidth", pool_shape[1]);
    body.set("RowStride", stride_shape[0]);
    body.set("ColumnStride", stride_shape[1]);
    body.set("PaddingHeight", padding_shape[0]);
    body.set("PaddingWidth", padding_shape[1]);
    body.set("PoolingMethod", pooling_method);
    return body;
}

}

INSTANTIATE_TEST_SUITE_P(PoolingLayerTests, PoolingLayerTest, ::testing::Values(
                                                                  PoolingLayerConfig
                                                                  {
                                                                      {4, 4, 1}, {2, 2}, {2, 2}, {0, 0}, PoolingMethod::MaxPooling, "MaxPoolingNoPadding1Channel",
                                                                      ([] {
                                                                          MatrixR data(4, 16);
                                                                          data << 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
                                                                              16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1,
                                                                              1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4,
                                                                              0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3;
                                                                          const vector<Index> row_indices = {0, 1, 2, 3};
                                                                          const vector<Index> column_indices = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
                                                                          return generate_input_tensor_pooling(data, row_indices, column_indices, {4, 4, 1});
                                                                      })(),
                                                                      ([] {
                                                                          Tensor4 expected_output(4, 2, 2, 1);
                                                                          expected_output.setValues({{{{6}, {8}},{{14}, {16}}},{{{16}, {14}},{{8}, {6}}},{{{2}, {2}},{{4}, {4}}},{{{1}, {1}},{{3}, {3}}}});
                                                                          return expected_output;
                                                                      })()
                                                                  },
                                                                  PoolingLayerConfig
                                                                  {
                                                                      {4, 4, 1}, {2, 2}, {2, 2}, {0, 0}, PoolingMethod::AveragePooling, "AveragePoolingNoPadding1Channel",
                                                                      ([] {
                                                                          MatrixR data(4, 16);
                                                                          data << 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
                                                                              16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1,
                                                                              1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4,
                                                                              0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3;
                                                                          const vector<Index> row_indices = {0, 1, 2, 3};
                                                                          const vector<Index> column_indices = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
                                                                          return generate_input_tensor_pooling(data, row_indices, column_indices, {4, 4, 1});
                                                                      })(),
                                                                      ([] {
                                                                          Tensor4 expected_output(4, 2, 2, 1);
                                                                          expected_output.setValues({{{{3.5}, {5.5}},{{11.5}, {13.5}}},{{{13.5}, {11.5}},{{5.5}, {3.5}}},{{{1.5}, {1.5}},{{3.5}, {3.5}}},{{{0.5}, {0.5}},{{2.5}, {2.5}}}});
                                                                          return expected_output;
                                                                      })()
                                                                  }
                                                                  ));

TEST_P(PoolingLayerTest, Constructor)
{
    PoolingLayerConfig parameters = GetParam();
    Pooling pooling_layer(parameters.input_shape, parameters.pool_dimensions, parameters.stride_shape, parameters.padding_dimensions, parameters.pooling_method, parameters.test_name);

    EXPECT_EQ(pooling_layer.get_name(), "Pooling");
    EXPECT_EQ(pooling_layer.get_label(), parameters.test_name);
    EXPECT_EQ(pooling_layer.get_input_shape(), parameters.input_shape);
    EXPECT_EQ(pooling_layer.get_pooling_method(), parameters.pooling_method);

    const Index expected_output_height = (parameters.input_shape[0] - parameters.pool_dimensions[0] + 2 * parameters.padding_dimensions[0]) / parameters.stride_shape[0] + 1;
    const Index expected_output_width  = (parameters.input_shape[1] - parameters.pool_dimensions[1] + 2 * parameters.padding_dimensions[1]) / parameters.stride_shape[1] + 1;

    EXPECT_EQ(pooling_layer.get_output_shape(), (Shape{expected_output_height, expected_output_width, parameters.input_shape[2]}));
}

TEST(PoolingLayerTest, DefaultConstructorDerivedShapes)
{
    Pooling pooling_layer;

    EXPECT_EQ(pooling_layer.get_name(), "Pooling");
    EXPECT_EQ(pooling_layer.get_input_shape(), (Shape{2, 2, 1}));
    EXPECT_EQ(pooling_layer.get_pooling_method(), PoolingMethod::MaxPooling);

    EXPECT_EQ(pooling_layer.get_output_shape(), (Shape{1, 1, 1}));
}

TEST(PoolingLayerTest, UnitWindowIsPassthrough)
{
    constexpr Index batch_size = 2;
    const Shape input_shape{3, 4, 2};

    Pooling pooling_layer(
        input_shape, {1, 1}, {1, 1}, {0, 0},
        PoolingMethod::AveragePooling, "identity_pool");

    EXPECT_TRUE(pooling_layer.is_passthrough());
    EXPECT_TRUE(pooling_layer.get_forward_specs(batch_size).empty());
    EXPECT_TRUE(pooling_layer.get_backward_specs(batch_size).empty());

    Network network;
    network.add_layer(make_unique<Pooling>(
        input_shape, Shape{1, 1}, Shape{1, 1}, Shape{0, 0},
        PoolingMethod::AveragePooling, "identity_pool"));
    network.compile();

    Tensor4 inputs(batch_size, input_shape[0], input_shape[1], input_shape[2]);
    inputs.setRandom();

    ForwardPropagation forward_propagation(
        batch_size, &network, ForwardPropagationMode::Training);
    network.forward_propagate(
        {TensorView(inputs.data(), Shape{batch_size}.append(input_shape))},
        forward_propagation,
        ForwardPropagationMode::Training);

    const TensorView outputs = forward_propagation.get_outputs();
    EXPECT_EQ(outputs.get_data(), inputs.data());
    EXPECT_EQ(outputs.get_shape(), Shape({batch_size}).append(input_shape));
    EXPECT_EQ(forward_propagation.arena.byte_size(), 0);
}

TEST(PoolingLayerTest, JsonRejectsPoolLargerThanPaddedInput)
{
    Pooling layer({4, 4, 1}, {2, 2}, {1, 1});
    const Json body = pooling_json_body({5, 2});

    EXPECT_THROW(layer.read_JSON_body(&body), runtime_error);
}

TEST(PoolingLayerTest, JsonRejectsStrideLargerThanPaddedInput)
{
    Pooling layer({4, 4, 1}, {2, 2}, {1, 1});
    const Json body = pooling_json_body({2, 2}, {5, 1});

    EXPECT_THROW(layer.read_JSON_body(&body), runtime_error);
}

TEST(PoolingLayerTest, JsonUsesPaddingWhenValidatingDimensions)
{
    Pooling layer({4, 4, 1}, {2, 2}, {1, 1});
    const Json body = pooling_json_body({6, 6}, {6, 6}, {1, 1});

    EXPECT_NO_THROW(layer.read_JSON_body(&body));
    EXPECT_EQ(layer.get_output_shape(), (Shape{1, 1, 1}));
}

TEST_P(PoolingLayerTest, ForwardPropagate)
{
    PoolingLayerConfig parameters = GetParam();
    const Index batch_size = parameters.input_data.dimension(0);

    Network network;
    network.add_layer(make_unique<Pooling>(
        parameters.input_shape,
        parameters.pool_dimensions,
        parameters.stride_shape,
        parameters.padding_dimensions,
        parameters.pooling_method,
        parameters.test_name));
    network.compile();

    ForwardPropagation forward_propagation(batch_size, &network);
    vector<TensorView> input_views = { TensorView(
        const_cast<type*>(parameters.input_data.data()),
        { batch_size, parameters.input_shape[0], parameters.input_shape[1], parameters.input_shape[2] }) };

    network.forward_propagate(input_views, forward_propagation, ForwardPropagationMode::Inference);

    TensorView output_view = forward_propagation.get_outputs();

    ASSERT_EQ(output_view.get_shape().get_rank(), 4);
    EXPECT_EQ(output_view.get_shape()[0], batch_size);
    ASSERT_EQ(output_view.size(), parameters.expected_output.size());

    const float* output_data = output_view.as<type>();

    for (Index i = 0; i < parameters.expected_output.size(); ++i)
        EXPECT_NEAR(output_data[i], parameters.expected_output.data()[i], 1.0e-4f);
}

TEST(PoolingLayerTest, StridePaddingForwardValues)
{
    const Index batch_size = 1;
    const Shape input_shape{3, 3, 1};
    const Shape pool_dimensions{2, 2};
    const Shape stride_shape{1, 1};
    const Shape padding_dimensions{0, 0};

    Tensor4 input_data(batch_size, 3, 3, 1);
    input_data.setValues({{{{1}, {2}, {3}}, {{4}, {5}, {6}}, {{7}, {8}, {9}}}});

    Network network;
    network.add_layer(make_unique<Pooling>(
        input_shape, pool_dimensions, stride_shape, padding_dimensions, PoolingMethod::MaxPooling, "overlap_max"));
    network.compile();

    EXPECT_EQ(network.get_layer(0)->get_output_shape(), (Shape{2, 2, 1}));

    ForwardPropagation forward_propagation(batch_size, &network);
    vector<TensorView> input_views = { TensorView(input_data.data(), {batch_size, 3, 3, 1}) };
    network.forward_propagate(input_views, forward_propagation, ForwardPropagationMode::Inference);

    TensorView output_view = forward_propagation.get_outputs();
    ASSERT_EQ(output_view.size(), 4);

    const float* max_data = output_view.as<type>();
    const float expected_max[4] = {5, 6, 8, 9};
    for (Index i = 0; i < 4; ++i)
        EXPECT_NEAR(max_data[i], expected_max[i], 1.0e-4f);

    Network average_network;
    average_network.add_layer(make_unique<Pooling>(
        input_shape, pool_dimensions, stride_shape, padding_dimensions, PoolingMethod::AveragePooling, "overlap_average"));
    average_network.compile();

    ForwardPropagation average_forward(batch_size, &average_network);
    vector<TensorView> average_views = { TensorView(input_data.data(), {batch_size, 3, 3, 1}) };
    average_network.forward_propagate(average_views, average_forward, ForwardPropagationMode::Inference);

    TensorView average_view = average_forward.get_outputs();
    ASSERT_EQ(average_view.size(), 4);

    const float* average_data = average_view.as<type>();
    const float expected_average[4] = {3, 4, 6, 7};
    for (Index i = 0; i < 4; ++i)
        EXPECT_NEAR(average_data[i], expected_average[i], 1.0e-4f);
}

struct Pooling3dConfig {
    Shape input_shape;
    PoolingMethod method;
    string test_name;
};

class Pooling3dLayerTest : public ::testing::TestWithParam<Pooling3dConfig> {};

INSTANTIATE_TEST_SUITE_P(Pooling3dLayerTests, Pooling3dLayerTest, ::testing::Values(
                                                                      Pooling3dConfig{{3, 4}, PoolingMethod::MaxPooling, "MaxPooling3d"},
                                                                      Pooling3dConfig{{3, 4}, PoolingMethod::AveragePooling, "AveragePooling3d"}
                                                                      ));

TEST_P(Pooling3dLayerTest, Constructor)
{
    Pooling3dConfig params = GetParam();
    Pooling3d pooling_layer(params.input_shape, params.method, params.test_name);

    EXPECT_EQ(pooling_layer.get_name(), "Pooling3d");
    EXPECT_EQ(pooling_layer.get_label(), params.test_name);
    EXPECT_EQ(pooling_layer.get_input_shape(), params.input_shape);
    EXPECT_EQ(pooling_layer.get_pooling_method(), params.method);

    EXPECT_EQ(pooling_layer.get_output_shape(), (Shape{params.input_shape[1]}));
}

TEST_P(Pooling3dLayerTest, ForwardPropagate)
{
    Pooling3dConfig params = GetParam();
    const Index batch_size = 2;
    const Index seq = params.input_shape[0];
    const Index feat = params.input_shape[1];

    Network network;
    network.add_layer(make_unique<Pooling3d>(params.input_shape, params.method, params.test_name));
    network.compile();

    Tensor3 input_data(batch_size, seq, feat);
    input_data.setValues({{{1, 2, 3, 4}, {5, 6, 7, 8}, {2, 2, 2, 2}}, {{8, 7, 6, 5}, {4, 3, 2, 1}, {0, 0, 0, 0}}});

    ForwardPropagation forward_propagation(batch_size, &network);
    vector<TensorView> input_views = { TensorView(input_data.data(), {batch_size, seq, feat}) };
    network.forward_propagate(input_views, forward_propagation, ForwardPropagationMode::Inference);

    TensorView output_view = forward_propagation.get_outputs();
    ASSERT_EQ(output_view.get_shape()[0], batch_size);
    ASSERT_EQ(output_view.size(), batch_size * feat);

    const float* output_data = output_view.as<type>();

    MatrixR expected(batch_size, feat);
    if (params.method == PoolingMethod::MaxPooling)
        expected << 5, 6, 7, 8,
                    8, 7, 6, 5;
    else
        expected << 8.0f / 3.0f, 10.0f / 3.0f, 12.0f / 3.0f, 14.0f / 3.0f,
                    6, 5, 4, 3;

    for (Index sample = 0; sample < batch_size; ++sample)
        for (Index feature = 0; feature < feat; ++feature)
            EXPECT_NEAR(output_data[sample * feat + feature], expected(sample, feature), 1.0e-4f);
}

TEST_P(Pooling3dLayerTest, Pooling3dBackwardGradientMatchesNumerical)
{
    Pooling3dConfig params = GetParam();

    const Index samples_number = 5;
    const Index seq = params.input_shape[0];
    const Index feat = params.input_shape[1];
    const Index targets_number = 2;

    const Shape input_shape{seq, feat};

    TabularDataset dataset(samples_number, input_shape, {targets_number});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    Network network;

    network.add_layer(make_unique<opennn::Dense>(input_shape, Shape{feat}, "Identity"));
    network.add_layer(make_unique<Pooling3d>(network.get_output_shape(), params.method, params.test_name));
    network.add_layer(make_unique<opennn::Dense>(network.get_output_shape(), Shape{targets_number}, "Identity"));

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

TEST(PoolingLayerTest, FirstTokenIsSequenceSpecific)
{
    Pooling spatial;
    spatial.set_pooling_method(PoolingMethod::FirstToken);
    EXPECT_EQ(spatial.get_pooling_method(), PoolingMethod::AveragePooling);
    const Json body = pooling_json_body({2, 2}, {1, 1}, {0, 0}, "FirstToken");
    spatial.read_JSON_body(&body);
    EXPECT_EQ(spatial.get_pooling_method(), PoolingMethod::AveragePooling);

    Pooling3d sequence({4, 3}, PoolingMethod::FirstToken);
    sequence.apply_input_shape({6, 3});
    EXPECT_EQ(sequence.get_pooling_method(), PoolingMethod::FirstToken);
}

// A 4x4 image with NaN at the first, second, third and fourth position of its
// four 2x2 windows, and the max of what each window holds besides.
static Tensor4 image_with_nan_in_every_window()
{
    const type nan = numeric_limits<type>::quiet_NaN();
    Tensor4 image(1, 4, 4, 1);
    image.setValues({{{{nan}, {1}, {2}, {nan}},
                      {{3}, {2}, {1}, {0}},
                      {{5}, {4}, {7}, {8}},
                      {{nan}, {6}, {9}, {nan}}}});
    return image;
}

static const vector<float> max_of_windows_without_nan = {3, 2, 6, 9};

static vector<float> max_pool_image(Tensor4& image, ForwardPropagationMode mode)
{
    Network network;
    network.add_layer(make_unique<Pooling>(Shape{4, 4, 1}, Shape{2, 2}, Shape{2, 2}, Shape{0, 0},
                                           PoolingMethod::MaxPooling, "nan_pool"));
    network.compile();

    ForwardPropagation forward_propagation(1, &network, mode);
    const vector<TensorView> input_views = {TensorView(image.data(), {1, 4, 4, 1})};
    network.forward_propagate(input_views, forward_propagation, mode);

    const TensorView outputs = forward_propagation.get_outputs();
    if (!outputs.is_cuda())
        return vector<float>(outputs.as<float>(), outputs.as<float>() + outputs.size());

    vector<float> pooled(size_t(outputs.size()));
    device::copy_async(pooled.data(), outputs.get_data(), outputs.size() * Index(sizeof(float)),
                       device::CopyKind::DeviceToHost);
    device::synchronize();
    return pooled;
}

// NaN never compares greater, so a max window skips it wherever it sits.
TEST(PoolingLayerTest, MaxPoolingSkipsNaN)
{
    Tensor4 image = image_with_nan_in_every_window();

    EXPECT_EQ(max_pool_image(image, ForwardPropagationMode::Inference), max_of_windows_without_nan);
    EXPECT_EQ(max_pool_image(image, ForwardPropagationMode::Training), max_of_windows_without_nan);
}

#ifdef OPENNN_HAS_CUDA

// cuDNN, which serves inference, drops NaN as the CPU loop and the own kernel
// do, so the max of a window does not depend on which of them runs.
TEST(PoolingLayerTest, MaxPoolingSkipsNaNOnEveryGpuRung)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";

    struct RestoreRung
    {
        ~RestoreRung() { device::set_rung(device::MaxPoolingRung::Auto); }
    } restore;

    Tensor4 image = image_with_nan_in_every_window();

    for (const device::MaxPoolingRung rung : {device::MaxPoolingRung::Auto,
                                              device::MaxPoolingRung::Cudnn,
                                              device::MaxPoolingRung::OwnKernel})
    {
        device::set_rung(rung);
        Configuration::instance().set(Device::CUDA, Type::FP32);

        EXPECT_EQ(max_pool_image(image, ForwardPropagationMode::Inference), max_of_windows_without_nan)
            << "inference, rung " << int(rung);
        EXPECT_EQ(max_pool_image(image, ForwardPropagationMode::Training), max_of_windows_without_nan)
            << "training, rung " << int(rung);
    }
}

#endif
