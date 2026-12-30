// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"
#include "tests/common/numerical_derivatives.h"
#include "tests/common/device_test_helpers.h"

#include <limits>
#include <utility>

#include "opennn/core/tensor_types.h"
#include "opennn/core/device_backend.h"
#include "opennn/network/layers/pooling_layer.h"
#include "opennn/network/layers/pooling_layer_3d.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/network/layers/embedding_layer.h"
#include "opennn/network/layers/normalization_layer_3d.h"
#include "opennn/dataset/tabular_dataset.h"
#include "opennn/network/network.h"
#include "opennn/training/loss.h"

#ifdef OPENNN_HAS_CUDA
#include "opennn/network/layers/kernel_pool3d.cuh"
#endif

using namespace opennn;

TEST(Pooling3dTest, MaxConstructorShapes)
{
    const Shape input_shape{3, 4};
    Pooling3d layer(input_shape, PoolingMethod::MaxPooling, "max_pool_3d");

    EXPECT_EQ(layer.get_name(), "Pooling3d");
    EXPECT_EQ(layer.get_input_shape(), input_shape);
    EXPECT_EQ(layer.get_sequence_length(), 3);
    EXPECT_EQ(layer.get_input_features(), 4);
    EXPECT_EQ(layer.get_pooling_method(), PoolingMethod::MaxPooling);
    EXPECT_EQ(layer.get_output_shape(), Shape{4});
}

TEST(Pooling3dTest, AverageConstructorShapes)
{
    const Shape input_shape{5, 2};
    Pooling3d layer(input_shape, PoolingMethod::AveragePooling, "avg_pool_3d");

    EXPECT_EQ(layer.get_input_features(), 2);
    EXPECT_EQ(layer.get_sequence_length(), 5);
    EXPECT_EQ(layer.get_pooling_method(), PoolingMethod::AveragePooling);
    EXPECT_EQ(layer.get_output_shape(), Shape{2});
}

TEST(Pooling3dTest, SetPoolingMethodFromString)
{
    Pooling3d layer({3, 4}, PoolingMethod::MaxPooling, "pool");
    layer.set_pooling_method("AveragePooling");
    EXPECT_EQ(layer.get_pooling_method(), PoolingMethod::AveragePooling);
    layer.set_pooling_method("MaxPooling");
    EXPECT_EQ(layer.get_pooling_method(), PoolingMethod::MaxPooling);
}

TEST(Pooling3dTest, ForwardMaxValuesAndShape)
{
    const Index batch_size = 2;
    const Index seq = 3;
    const Index feat = 4;
    const Shape input_shape{seq, feat};

    Network network;
    network.add_layer(make_unique<Pooling3d>(input_shape, PoolingMethod::MaxPooling, "max_pool"));
    network.compile();

    Tensor3 input_data(batch_size, seq, feat);
    input_data.setValues({{{1, 2, 3, 4}, {5, 6, 7, 8}, {2, 2, 2, 2}},
                          {{8, 7, 6, 5}, {4, 3, 2, 1}, {0, 0, 0, 0}}});

    ForwardPropagation forward_propagation(batch_size, &network);
    vector<TensorView> input_views = { TensorView(input_data.data(), {batch_size, seq, feat}) };
    network.forward_propagate(input_views, forward_propagation, ForwardPropagationMode::Inference);

    TensorView output_view = forward_propagation.get_outputs();

    ASSERT_EQ(output_view.get_shape().get_rank(), 2);
    EXPECT_EQ(output_view.get_shape()[0], batch_size);
    EXPECT_EQ(output_view.get_shape()[1], feat);

    const float expected[8] = {5, 6, 7, 8, 8, 7, 6, 5};
    for (Index i = 0; i < output_view.size(); ++i)
        EXPECT_NEAR(output_view.as<type>()[i], expected[i], 1e-6f);
}

TEST(Pooling3dTest, ForwardAverageValuesWithPadding)
{
    const Index batch_size = 2;
    const Index seq = 3;
    const Index feat = 4;
    const Shape input_shape{seq, feat};

    Network network;
    network.add_layer(make_unique<Pooling3d>(input_shape, PoolingMethod::AveragePooling, "avg_pool"));
    network.compile();

    Tensor3 input_data(batch_size, seq, feat);
    input_data.setValues({{{1, 2, 3, 4}, {5, 6, 7, 8}, {2, 2, 2, 2}},
                          {{8, 7, 6, 5}, {4, 3, 2, 1}, {0, 0, 0, 0}}});

    ForwardPropagation forward_propagation(batch_size, &network);
    vector<TensorView> input_views = { TensorView(input_data.data(), {batch_size, seq, feat}) };
    network.forward_propagate(input_views, forward_propagation, ForwardPropagationMode::Inference);

    TensorView output_view = forward_propagation.get_outputs();

    ASSERT_EQ(output_view.get_shape().get_rank(), 2);
    EXPECT_EQ(output_view.get_shape()[0], batch_size);
    EXPECT_EQ(output_view.get_shape()[1], feat);

    const float expected[8] = {8.0f / 3.0f, 10.0f / 3.0f, 4.0f, 14.0f / 3.0f,
                               6.0f, 5.0f, 4.0f, 3.0f};
    for (Index i = 0; i < output_view.size(); ++i)
        EXPECT_NEAR(output_view.as<type>()[i], expected[i], 1e-5f);
}

TEST(Pooling3dTest, ForwardAverageAllPaddingIsZero)
{
    const Index batch_size = 1;
    const Index seq = 2;
    const Index feat = 3;
    const Shape input_shape{seq, feat};

    Network network;
    network.add_layer(make_unique<Pooling3d>(input_shape, PoolingMethod::AveragePooling, "avg_pool"));
    network.compile();

    Tensor3 input_data(batch_size, seq, feat);
    input_data.setZero();

    ForwardPropagation forward_propagation(batch_size, &network);
    vector<TensorView> input_views = { TensorView(input_data.data(), {batch_size, seq, feat}) };
    network.forward_propagate(input_views, forward_propagation, ForwardPropagationMode::Inference);

    TensorView output_view = forward_propagation.get_outputs();

    for (Index i = 0; i < output_view.size(); ++i)
        EXPECT_NEAR(output_view.as<type>()[i], 0.0f, 1e-7f);
}

TEST(Pooling3dTest, BackPropagateMaxGradient)
{
    const Index samples_number = 6;
    const Index seq = 4;
    const Index feat = 3;
    const Index targets_number = 2;

    TabularDataset dataset(samples_number, Shape{seq, feat}, Shape{targets_number});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    Network network;
    network.add_layer(make_unique<Pooling3d>(Shape{seq, feat}, PoolingMethod::MaxPooling, "max_pool"));
    const Shape pool_output_shape = network.get_layer(0)->get_output_shape();
    network.add_layer(make_unique<opennn::Dense>(pool_output_shape, dataset.get_target_shape()));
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

TEST(Pooling3dTest, BackPropagateAverageGradient)
{
    const Index samples_number = 6;
    const Index seq = 4;
    const Index feat = 3;
    const Index targets_number = 2;

    TabularDataset dataset(samples_number, Shape{seq, feat}, Shape{targets_number});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    Network network;
    network.add_layer(make_unique<Pooling3d>(Shape{seq, feat}, PoolingMethod::AveragePooling, "avg_pool"));
    const Shape pool_output_shape = network.get_layer(0)->get_output_shape();
    network.add_layer(make_unique<opennn::Dense>(pool_output_shape, dataset.get_target_shape()));
    network.compile();
    network.set_parameters_random();

    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);

    const type error = calculate_numerical_error(loss);
    EXPECT_GE(error, 0);

    const VectorR gradient = calculate_gradient(loss);
    const VectorR numerical_gradient = calculate_numerical_gradient(loss);

    const type max_abs_diff = (gradient - numerical_gradient).array().abs().maxCoeff();
    const type gradient_scale = max(type(1), numerical_gradient.array().abs().maxCoeff());
    EXPECT_LT(max_abs_diff / gradient_scale, type(2.0e-2));
}

namespace
{

const Index padded_sequence_length = 8;
const Index padded_embedding_dimension = 6;
const Index padded_vocabulary_size = 16;

// Token id 0 is the padding token, so a prefix of nonzero ids is a shorter
// sequence -- the same convention the Embedding exports its lengths from.
void write_padded_token_ids(MatrixR& data, const vector<Index>& valid_lengths)
{
    for (Index sample = 0; sample < Index(valid_lengths.size()); ++sample)
        for (Index position = 0; position < padded_sequence_length; ++position)
            data(sample, position) = position < valid_lengths[size_t(sample)]
                ? type(1 + (sample * padded_sequence_length + position) % (padded_vocabulary_size - 1))
                : type(0);
}

void add_padded_average_pooling_stack(Network& network)
{
    auto embedding = make_unique<Embedding>(Shape{padded_vocabulary_size, padded_sequence_length},
                                            padded_embedding_dimension, "embedding");
    embedding->set_add_positional_encoding(true);
    network.add_layer(std::move(embedding), {-1});

    network.add_layer(make_unique<Normalization3d>(
                          Shape{padded_sequence_length, padded_embedding_dimension},
                          "normalization"), {0});

    network.add_layer(make_unique<Pooling3d>(Shape{padded_sequence_length, padded_embedding_dimension},
                                             PoolingMethod::AveragePooling, "avg_pool"), {1});
}

// A normalization starts at gamma = 1, beta = 0, which maps the zero row the
// Embedding writes for a padding token back to zero, leaving the padding
// visible to the scan after all. Training moves the shift off zero, and that is
// the state these tests need: the padded rows are then ordinary values and the
// exported lengths are the only thing that still knows they are padding.
void shift_normalization(Network& network)
{
    network.get_layer(1)->get_parameter_views()[1].as_vector().setConstant(type(0.25));
}

}

// Average pooling recovers the sequence length by scanning for all-zero token
// rows, which holds only while a padded row is still the zero row the Embedding
// wrote. One layer with a nonzero shift in between -- a normalization is the
// usual one -- replaces that row with its own bias, and the scan then counts
// padding as data and divides by the wrong number. The Embedding already
// exports the exact lengths, and attention already consumes them; this states
// that pooling has to average over those rows and no others.
TEST(Pooling3dTest, AverageIgnoresPaddingBehindANonzeroShift)
{
    const vector<Index> valid_lengths{padded_sequence_length, 5, 2, 1};
    const Index batch_size = Index(valid_lengths.size());

    Network network;
    add_padded_average_pooling_stack(network);
    network.compile();
    network.set_parameters_random();
    shift_normalization(network);

    MatrixR token_ids(batch_size, padded_sequence_length);
    write_padded_token_ids(token_ids, valid_lengths);

    ForwardPropagation forward_propagation(batch_size, &network);
    vector<TensorView> input_views = { TensorView(token_ids.data(), {batch_size, padded_sequence_length}) };
    network.forward_propagate(input_views, forward_propagation, ForwardPropagationMode::Inference);

    // The reference is built from what pooling actually receives, so it states
    // the averaging rule alone and does not reimplement the normalization.
    const type* pooled_input = forward_propagation.inputs[2][0].as<type>();

    const TensorView output_view = forward_propagation.get_outputs();

    ASSERT_EQ(output_view.get_shape().get_rank(), 2);
    ASSERT_EQ(output_view.get_shape()[0], batch_size);
    ASSERT_EQ(output_view.get_shape()[1], padded_embedding_dimension);

    for (Index sample = 0; sample < batch_size; ++sample)
    {
        const Index valid_length = valid_lengths[size_t(sample)];

        for (Index feature = 0; feature < padded_embedding_dimension; ++feature)
        {
            type sum = 0;
            for (Index position = 0; position < valid_length; ++position)
                sum += pooled_input[(sample * padded_sequence_length + position) * padded_embedding_dimension + feature];

            EXPECT_NEAR(output_view.as<type>()[sample * padded_embedding_dimension + feature],
                        sum / type(valid_length), type(1.0e-5))
                << "sample " << sample << " (valid length " << valid_length << "), feature " << feature;
        }
    }
}

// The backward pass re-derives the sequence lengths from its own copy of the
// same scan, so the fix has to land in both directions or the gradient stops
// being the gradient of the forward pass. Note what the padded rows here are
// and are not: the Embedding writes an explicit zero row for the padding token
// id, weights and positional encoding both skipped, so nothing upstream of the
// normalization can move them. It is the normalization's own shift that makes
// them nonzero, and from there they are ordinary values that the average has no
// way to tell from data.
TEST(Pooling3dTest, AverageGradientAgreesWithItsForwardOnPaddedBatches)
{
    const vector<Index> valid_lengths{padded_sequence_length, 5, 2, 1};
    const Index samples_number = Index(valid_lengths.size());
    const Index targets_number = 2;

    TabularDataset dataset(samples_number, Shape{padded_sequence_length}, Shape{targets_number});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    MatrixR data = dataset.get_data();
    write_padded_token_ids(data, valid_lengths);
    dataset.set_data(std::move(data));

    Network network;
    add_padded_average_pooling_stack(network);
    network.add_layer(make_unique<opennn::Dense>(network.get_layer(2)->get_output_shape(),
                                                        dataset.get_target_shape()), {2});
    network.compile();
    network.set_parameters_random();
    shift_normalization(network);

    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);

    // This passes today, and is meant to: both directions read the same wrong
    // count, so they agree with each other. What it pins is that they go on
    // agreeing. A forward pass that averaged over the exported lengths while the
    // backward still counted nonzero rows would divide the same deltas by
    // different numbers -- 8 against 1 for the shortest sequence here -- so this
    // is what catches a fix applied to one direction only.
    const VectorR gradient = calculate_gradient(loss);
    const VectorR numerical_gradient = calculate_numerical_gradient(loss);

    const type max_abs_diff = (gradient - numerical_gradient).array().abs().maxCoeff();
    const type gradient_scale = max(type(1), numerical_gradient.array().abs().maxCoeff());
    EXPECT_LT(max_abs_diff / gradient_scale, type(2.0e-2));
}

static constexpr type pooling_3d_poison = type(-123456);

// Runs the first layer of network, a max Pooling3d, outside
// Network::forward_propagate: no layer before it exports lengths, so every
// step of every sequence is valid. The indices start out as 1e9, which is
// what an arena might hold before the first pass writes it.
static void forward_max_pooling_3d(Network& network, ForwardPropagation& forward_propagation,
                                   Tensor3& inputs, MatrixR& outputs, MatrixR& indices)
{
    const Index batch_size = inputs.dimension(0);
    const Index sequence_length = inputs.dimension(1);
    const Index features = inputs.dimension(2);

    outputs.setZero(batch_size, features);
    indices.setConstant(batch_size, features, type(1e9));

    // Forward slots of a Pooling3d: input, maximal indices, output.
    forward_propagation.inputs = {{TensorView(inputs.data(), {batch_size, sequence_length, features})}};
    forward_propagation.slots = {{TensorView(),
                                  TensorView(indices.data(), {batch_size, features}),
                                  TensorView(outputs.data(), {batch_size, features})}};

    network.get_layer(0)->forward_propagate(forward_propagation, 0, ForwardPropagationMode::Training);
}

// The input delta that the backward pass of layer writes for output_delta,
// into a buffer poisoned first so that an element it skips shows.
static Tensor3 back_propagate_pooling_3d(Network& network, ForwardPropagation& forward_propagation, size_t layer,
                                         MatrixR& output_delta, Index sequence_length)
{
    const Index batch_size = output_delta.rows();
    const Index features = output_delta.cols();

    Tensor3 input_delta(batch_size, sequence_length, features);
    input_delta.setConstant(pooling_3d_poison);

    Loss loss(&network, nullptr);
    BackPropagation back_propagation(batch_size, loss);
    back_propagation.output_deltas[layer] = TensorView(output_delta.data(), {batch_size, features});
    back_propagation.slots[layer].assign(2, TensorView());
    back_propagation.slots[layer][1] = TensorView(input_delta.data(), {batch_size, sequence_length, features});

    network.get_layer(layer)->back_propagate(forward_propagation, back_propagation, layer);

    return input_delta;
}

// A feature that never compares greater than -inf, being -inf or NaN at every
// step, still names a step, the first, so its delta lands inside the sequence
// rather than at whatever row the indices held before the pass.
TEST(Pooling3dTest, MaxNamesAStepForAFeatureNeverAboveMinusInfinity)
{
    const Index batch_size = 1;
    const Index sequence_length = 3;
    const Index features = 3;
    const type nan = numeric_limits<type>::quiet_NaN();

    Network network;
    network.add_layer(make_unique<Pooling3d>(Shape{sequence_length, features}, PoolingMethod::MaxPooling, "max_pool"));
    network.compile();

    Tensor3 inputs(batch_size, sequence_length, features);
    inputs.setValues({{{NEG_INFINITY, nan, 1}, {NEG_INFINITY, nan, 4}, {NEG_INFINITY, nan, 2}}});

    ForwardPropagation forward_propagation;
    MatrixR outputs;
    MatrixR indices;
    forward_max_pooling_3d(network, forward_propagation, inputs, outputs, indices);

    EXPECT_EQ(outputs(0, 0), NEG_INFINITY);
    EXPECT_EQ(outputs(0, 1), NEG_INFINITY);
    EXPECT_EQ(outputs(0, 2), type(4));
    EXPECT_EQ(indices(0, 0), type(0));
    EXPECT_EQ(indices(0, 1), type(0));
    EXPECT_EQ(indices(0, 2), type(1));

    MatrixR output_delta(batch_size, features);
    output_delta << 1, 2, 3;
    const Tensor3 input_delta = back_propagate_pooling_3d(network, forward_propagation, 0, output_delta, sequence_length);

    const type expected[3][3] = {{1, 2, 0}, {0, 0, 3}, {0, 0, 0}};
    for (Index step = 0; step < sequence_length; ++step)
        for (Index feature = 0; feature < features; ++feature)
            EXPECT_EQ(input_delta(0, step, feature), expected[step][feature])
                << "step " << step << ", feature " << feature;
}

// A sequence of padding tokens only has no step to take a maximum over: it
// pools to zero, stores step -1, and its delta reaches no step at all.
TEST(Pooling3dTest, MaxOfAnEmptySequenceIsZeroAndPassesNoGradient)
{
    const Index batch_size = 2;
    const Index sequence_length = 4;
    const Index embedding_dimension = 3;
    const Index vocabulary_size = 8;

    Network network;
    network.add_layer(make_unique<Embedding>(Shape{vocabulary_size, sequence_length}, embedding_dimension,
                                             "embedding"), {-1});
    network.add_layer(make_unique<Pooling3d>(Shape{sequence_length, embedding_dimension},
                                             PoolingMethod::MaxPooling, "max_pool"), {0});
    network.compile();
    network.set_parameters_random();

    MatrixR token_ids(batch_size, sequence_length);
    token_ids << 1, 2, 3, 4,
                 0, 0, 0, 0;

    ForwardPropagation forward_propagation(batch_size, &network, ForwardPropagationMode::Training);
    const vector<TensorView> input_views = {TensorView(token_ids.data(), {batch_size, sequence_length})};
    network.forward_propagate(input_views, forward_propagation, ForwardPropagationMode::Training);

    // Forward slots of a Pooling3d: input, maximal indices, output.
    const MatrixMap indices = forward_propagation.slots[1][1].as_matrix();
    const MatrixMap outputs = forward_propagation.slots[1][2].as_matrix();

    for (Index feature = 0; feature < embedding_dimension; ++feature)
    {
        EXPECT_EQ(outputs(1, feature), type(0));
        EXPECT_EQ(indices(1, feature), type(-1));
        EXPECT_GE(indices(0, feature), type(0));
        EXPECT_LT(indices(0, feature), type(sequence_length));
    }

    MatrixR output_delta(batch_size, embedding_dimension);
    output_delta.setConstant(type(1));
    const Tensor3 input_delta = back_propagate_pooling_3d(network, forward_propagation, 1, output_delta, sequence_length);

    for (Index step = 0; step < sequence_length; ++step)
        for (Index feature = 0; feature < embedding_dimension; ++feature)
        {
            EXPECT_EQ(input_delta(0, step, feature), type(step) == indices(0, feature) ? type(1) : type(0))
                << "step " << step << ", feature " << feature;
            EXPECT_EQ(input_delta(1, step, feature), type(0))
                << "empty sequence, step " << step << ", feature " << feature;
        }
}

#ifdef OPENNN_HAS_CUDA

namespace
{

using opennn_test::DeviceBlock;

// Device lengths as a length-exporting layer leaves them for the next one.
struct DeviceLengths
{
    Buffer storage{Device::CUDA};

    explicit DeviceLengths(const vector<int>& lengths)
    {
        const Index bytes = Index(lengths.size() * sizeof(int));
        storage.resize_bytes(bytes, Device::CUDA);
        device::copy_async(storage.data(), lengths.data(), bytes, device::CopyKind::HostToDevice);
        device::synchronize();
    }

    const int* get() const { return static_cast<const int*>(storage.data()); }
};

}

// The GPU kernel starts from -inf, as the CPU loop does: a value below any
// finite starting point still pools to itself, and a feature that never
// compares greater pools to -inf at step 0.
TEST(Pooling3dTest, MaxGpuMatchesCpuOnExtremeValues)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";

    const Index batch_size = 2;
    const Index sequence_length = 3;
    const Index features = 4;
    const type nan = numeric_limits<type>::quiet_NaN();

    Tensor3 inputs(batch_size, sequence_length, features);
    inputs.setValues({{{type(-3e30), NEG_INFINITY, nan, nan},
                       {type(-1e30), NEG_INFINITY, nan, 5},
                       {type(-2e30), NEG_INFINITY, nan, 7}},
                      {{1, 2, 3, 4}, {4, 3, 2, 1}, {0, 9, 0, 9}}});

    Network network;
    network.add_layer(make_unique<Pooling3d>(Shape{sequence_length, features}, PoolingMethod::MaxPooling, "max_pool"));
    network.compile();

    ForwardPropagation forward_propagation;
    MatrixR cpu_outputs;
    MatrixR cpu_indices;
    forward_max_pooling_3d(network, forward_propagation, inputs, cpu_outputs, cpu_indices);

    const DeviceBlock input_device(inputs.data(), inputs.size());
    const DeviceBlock output_device(batch_size * features, Type::FP32, 0.0f);
    const DeviceBlock indices_device(batch_size * features, Type::FP32, 1e9f);

    max_pooling_3d_forward_cuda<float>(batch_size * features, input_device.as<float>(), output_device.as<float>(),
                                       indices_device.as<float>(), int(sequence_length), int(features), nullptr);

    const vector<float> gpu_outputs = output_device.download();
    const vector<float> gpu_indices = indices_device.download();

    const float expected_outputs[] = {-1e30f, NEG_INFINITY, NEG_INFINITY, 7, 4, 9, 3, 9};
    const float expected_indices[] = {1, 0, 0, 2, 1, 2, 0, 2};

    for (Index i = 0; i < batch_size * features; ++i)
    {
        EXPECT_EQ(gpu_outputs[size_t(i)], expected_outputs[i]) << "GPU output " << i;
        EXPECT_EQ(gpu_indices[size_t(i)], expected_indices[i]) << "GPU index " << i;
        EXPECT_EQ(cpu_outputs.data()[i], expected_outputs[i]) << "CPU output " << i;
        EXPECT_EQ(cpu_indices.data()[i], expected_indices[i]) << "CPU index " << i;
    }
}

// An empty sequence stores step -1 on the GPU too. The backward kernel writes
// every step, so the poisoned delta comes back zero for that sequence, the
// delta at the argmax elsewhere, and at step 0 for a first-token pooling.
TEST(Pooling3dTest, SelectedStepGpuBackwardWritesEveryStep)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";

    const int batch_size = 2;
    const int sequence_length = 3;
    const int features = 2;
    const Index outputs_number = batch_size * features;

    const vector<float> inputs = {1, 6,  5, 2,  3, 4,
                                  9, 9,  9, 9,  9, 9};
    const DeviceLengths lengths({sequence_length, 0});

    const DeviceBlock input_device(inputs);
    const DeviceBlock output_device(outputs_number, Type::FP32, 1.0f);
    const DeviceBlock indices_device(outputs_number, Type::FP32, 1e9f);

    max_pooling_3d_forward_cuda<float>(outputs_number, input_device.as<float>(), output_device.as<float>(),
                                       indices_device.as<float>(), sequence_length, features, lengths.get());

    const vector<float> outputs = output_device.download();
    const vector<float> indices = indices_device.download();
    EXPECT_EQ(outputs, (vector<float>{5, 6, 0, 0}));
    EXPECT_EQ(indices, (vector<float>{1, 0, -1, -1}));

    const DeviceBlock output_delta_device(vector<float>{1, 2, 3, 4});
    const DeviceBlock max_delta_device(Index(inputs.size()), Type::FP32, pooling_3d_poison);
    const DeviceBlock first_delta_device(Index(inputs.size()), Type::FP32, pooling_3d_poison);

    selected_step_3d_backward_cuda<float>(outputs_number, output_delta_device.as<float>(), max_delta_device.as<float>(),
                                          indices_device.as<float>(), sequence_length, features);
    selected_step_3d_backward_cuda<float>(outputs_number, output_delta_device.as<float>(), first_delta_device.as<float>(),
                                          nullptr, sequence_length, features);

    EXPECT_EQ(max_delta_device.download(), (vector<float>{0, 2,  1, 0,  0, 0,
                                                          0, 0,  0, 0,  0, 0}));
    EXPECT_EQ(first_delta_device.download(), (vector<float>{1, 2,  0, 0,  0, 0,
                                                            3, 4,  0, 0,  0, 0}));
}

// With exported lengths the average reads the first length steps and nothing
// after them: a NaN in the padding reaches neither the output nor the delta.
TEST(Pooling3dTest, AverageGpuWithLengthsIgnoresThePadding)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";

    const int batch_size = 2;
    const int sequence_length = 3;
    const int features = 2;
    const float nan = numeric_limits<float>::quiet_NaN();

    const vector<float> inputs = {1, 2,  3, 4,  nan, nan,
                                  5, 6,  nan, nan,  nan, nan};
    const DeviceLengths lengths({2, 1});

    const DeviceBlock input_device(inputs);
    const DeviceBlock output_device(Index(batch_size * features), Type::FP32, pooling_3d_poison);

    average_pooling_3d_forward_cuda<float>(Index(batch_size * features), input_device.as<float>(),
                                           output_device.as<float>(), sequence_length, features, lengths.get());

    EXPECT_EQ(output_device.download(), (vector<float>{2, 3, 5, 6}));

    const DeviceBlock output_delta_device(vector<float>{2, 4, 6, 8});
    const DeviceBlock input_delta_device(Index(inputs.size()), Type::FP32, pooling_3d_poison);

    const Shape input_shape{batch_size, sequence_length, features};
    TensorView input_delta_view = input_delta_device.view(input_shape);
    average_pooling_3d_backward(input_device.view(input_shape), output_delta_device.view({batch_size, features}),
                                input_delta_view, SequenceLengths{nullptr, lengths.get()});

    EXPECT_EQ(input_delta_device.download(), (vector<float>{1, 2,  1, 2,  0, 0,
                                                            6, 8,  0, 0,  0, 0}));
}

// First-token pooling takes step 0 of every sequence, on either device.
TEST(Pooling3dTest, FirstTokenGpuMatchesCpu)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";

    const Index batch_size = 3;
    const Index sequence_length = 4;
    const Index features = 5;

    Tensor3 inputs(batch_size, sequence_length, features);
    for (Index i = 0; i < inputs.size(); ++i)
        inputs.data()[i] = type(i);

    const auto pooled = [&](Device device)
    {
        Configuration::instance().set(device, Type::FP32);
        Network network;
        network.add_layer(make_unique<Pooling3d>(Shape{sequence_length, features},
                                                 PoolingMethod::FirstToken, "first_token"));
        network.compile();
        return network.calculate_outputs(inputs);
    };

    const MatrixR cpu_outputs = pooled(Device::CPU);
    const MatrixR gpu_outputs = pooled(Device::CUDA);

    ASSERT_EQ(gpu_outputs.rows(), batch_size);
    ASSERT_EQ(gpu_outputs.cols(), features);
    for (Index sample = 0; sample < batch_size; ++sample)
        for (Index feature = 0; feature < features; ++feature)
        {
            EXPECT_EQ(cpu_outputs(sample, feature), inputs(sample, 0, feature));
            EXPECT_EQ(gpu_outputs(sample, feature), inputs(sample, 0, feature));
        }
}

#endif
