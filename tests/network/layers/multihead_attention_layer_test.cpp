// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"
#include "tests/common/numerical_derivatives.h"

#include <cmath>
#include <utility>

#include "opennn/core/configuration.h"
#include "opennn/core/device_backend.h"
#include "opennn/core/profiler.h"
#include "opennn/core/random_utilities.h"
#include "opennn/core/tensor_types.h"
#include "opennn/network/layers/multihead_attention_layer.h"
#include "opennn/network/layers/embedding_layer.h"
#include "opennn/network/layers/flatten_layer.h"
#include "opennn/dataset/tabular_dataset.h"
#include "opennn/network/network.h"
#include "opennn/training/loss.h"

using namespace opennn;

namespace
{

void set_identity_projections(Layer* layer, Index embedding_dimension)
{
    vector<TensorView>& parameter_views = layer->get_parameter_views();

    for (size_t projection = 0; projection < 4; ++projection)
    {
        VectorMap bias = parameter_views[2 * projection].as_vector();
        bias.setZero();

        MatrixMap weights = parameter_views[2 * projection + 1].as_matrix();
        weights.setZero();
        for (Index diagonal = 0; diagonal < embedding_dimension; ++diagonal)
            weights(diagonal, diagonal) = type(1.0);
    }
}

}

TEST(MultiHeadAttentionTest, DefaultConstructors)
{
    MultiHeadAttention mha_self;
    EXPECT_EQ(mha_self.get_query_sequence_length(), 0);
    EXPECT_EQ(mha_self.get_source_sequence_length(), 0);
    EXPECT_EQ(mha_self.get_embedding_dimension(), 0);
}

TEST(MultiHeadAttentionTest, GeneralConstructors)
{
    MultiHeadAttention mha_self_config({ 10, 32 }, 4);
    EXPECT_EQ(mha_self_config.get_query_sequence_length(), 10);
    EXPECT_EQ(mha_self_config.get_source_sequence_length(), 10);
    EXPECT_EQ(mha_self_config.get_embedding_dimension(), 32);
    EXPECT_EQ(mha_self_config.get_heads_number(), 4);
    EXPECT_EQ(mha_self_config.get_sources_number(), 1);

    MultiHeadAttention mha_cross({ 5, 16 }, { 8, 16 }, 2);
    EXPECT_EQ(mha_cross.get_query_sequence_length(), 5);
    EXPECT_EQ(mha_cross.get_source_sequence_length(), 8);
    EXPECT_EQ(mha_cross.get_embedding_dimension(), 16);
    EXPECT_EQ(mha_cross.get_heads_number(), 2);
    EXPECT_EQ(mha_cross.get_sources_number(), 2);

    MultiHeadAttention mha_equal_length_cross({ 5, 16 }, { 5, 16 }, 2);
    EXPECT_EQ(mha_equal_length_cross.get_sources_number(), 2);
}

TEST(MultiHeadAttentionTest, GeneralConstructorOutputAndInputShape)
{
    MultiHeadAttention mha_self({ 10, 32 }, 4);
    EXPECT_EQ(mha_self.get_input_shape(), (Shape{ 10, 32 }));
    EXPECT_EQ(mha_self.get_output_shape(), (Shape{ 10, 32 }));

    MultiHeadAttention mha_cross({ 5, 16 }, { 8, 16 }, 2);
    EXPECT_EQ(mha_cross.get_input_shape(), (Shape{ 5, 16 }));
    EXPECT_EQ(mha_cross.get_output_shape(), (Shape{ 5, 16 }));
    EXPECT_EQ(mha_cross.get_source_sequence_length(), 8);
}

// Self-attention reads its one input as query and source, so a new input
// length is the length of both: the key and value slots are planned for the
// length the projections write.
TEST(MultiHeadAttentionTest, SelfAttentionTakesANewInputLengthForQueryAndSource)
{
    constexpr Index batch_size = 2, short_length = 3, long_length = 7, width = 8, heads = 2;

    Network network;
    network.add_layer(make_unique<MultiHeadAttention>(Shape{short_length, width}, heads));
    network.compile();
    set_seed(3);
    network.set_parameters_random();

    network.set_input_shape({long_length, width});

    const auto* attention = static_cast<const MultiHeadAttention*>(network.get_layer(0).get());
    ASSERT_EQ(attention->get_query_sequence_length(), long_length);
    ASSERT_EQ(attention->get_source_sequence_length(), long_length);

    Network reference;
    reference.add_layer(make_unique<MultiHeadAttention>(Shape{long_length, width}, heads));
    reference.compile();
    const VectorR parameters = network.get_parameters_map();
    reference.set_parameters(parameters);

    const Layer& planned = *reference.get_layer(0);
    ASSERT_EQ(attention->get_forward_specs(batch_size), planned.get_forward_specs(batch_size));
    ASSERT_EQ(attention->get_backward_specs(batch_size), planned.get_backward_specs(batch_size));

    Tensor3 input(batch_size, long_length, width);
    for (Index i = 0; i < input.size(); ++i)
        input.data()[i] = float(i % 11) / 11.0f - 0.5f;
    const vector<TensorView> inputs{TensorView(input.data(), {batch_size, long_length, width})};

    ForwardPropagation forward_propagation(batch_size, &network);
    network.forward_propagate(inputs, forward_propagation, ForwardPropagationMode::Inference);
    ForwardPropagation reference_propagation(batch_size, &reference);
    reference.forward_propagate(inputs, reference_propagation, ForwardPropagationMode::Inference);

    const TensorView output = forward_propagation.get_outputs();
    const TensorView expected = reference_propagation.get_outputs();
    ASSERT_EQ(output.get_shape(), (Shape{batch_size, long_length, width}));
    ASSERT_EQ(expected.size(), output.size());
    for (Index i = 0; i < output.size(); ++i)
        EXPECT_NEAR(output.as<float>()[i], expected.as<float>()[i], 1.0e-6f);
}

// The input deltas are the backward slots after the output delta, one per
// input: self-attention has one input, so it plans no source delta.
TEST(MultiHeadAttentionTest, OnlyCrossAttentionPlansASourceDelta)
{
    constexpr Index batch_size = 2;

    const auto self_specs = MultiHeadAttention(Shape{4, 8}, 2).get_backward_specs(batch_size);
    const auto cross_specs = MultiHeadAttention(Shape{4, 8}, Shape{6, 8}, 2).get_backward_specs(batch_size);

    EXPECT_EQ(self_specs[0].shape, (Shape{batch_size, 4, 8}));
    EXPECT_TRUE(self_specs[1].shape.empty());
    EXPECT_EQ(cross_specs[0].shape, (Shape{batch_size, 4, 8}));
    EXPECT_EQ(cross_specs[1].shape, (Shape{batch_size, 6, 8}));
}

#ifdef OPENNN_HAS_CUDA
TEST(MultiHeadAttentionTest, EqualLengthCrossAttentionOnGpuMatchesCpu)
{
    if (!device::has_cuda_device() || device::cuda_compute_capability() < 80)
        GTEST_SKIP() << "BF16 CUDA device unavailable.";
    const ScopeExit restore_configuration([] { Configuration::instance().set(Device::CPU, Type::FP32); });

    // Each head queries a different source position, even though the shapes match.
    constexpr Index length = 3, width = 64, heads = 2;
    Tensor3 query(1, length, width), source(1, length, width);
    query.setZero();
    source.setZero();
    for (Index h = 0; h < heads; ++h)
        for (Index t = 0; t < length; ++t)
        {
            const Index offset = h * (width / heads);
            source(0, t, offset + t) = 1.0f;
            query(0, t, offset + (t + h + 1) % length) = 8.0f;
        }

    const auto run = [&](Device target, Type precision)
    {
        Configuration::instance().set(target, precision);
        Network network;
        const Shape shape{length, width};
        network.add_layer(make_unique<MultiHeadAttention>(shape, shape, heads), {-1, -2});
        network.compile();
        Layer* layer = network.get_layer(0).get();
        set_identity_projections(layer, width);
        const auto projections = layer->get_projections();
        projections[0]->weights.as_matrix() *= 2.0f; // V
        projections[1]->weights.as_matrix() *= 0.5f; // K
        if (target == Device::CUDA) network.upload_parameters_for_inference();
        return network.calculate_outputs(query, source);
    };

    const Tensor3 expected = run(Device::CPU, Type::FP32);
    ASSERT_GT(expected(0, 0, 1), expected(0, 0, 0));
    for (const Type precision : {Type::BF16, Type::INT8})
    {
        SCOPED_TRACE(precision == Type::BF16 ? "BF16" : "INT8");
        const Tensor3 output = run(Device::CUDA, precision);
        ASSERT_EQ(output.size(), expected.size());
        for (Index i = 0; i < expected.size(); ++i)
            EXPECT_NEAR(output.data()[i], expected.data()[i], 1.0e-2f) << "at " << i;
    }
}

TEST(MultiHeadAttentionTest, SdpaMinimumSequenceLengthIsInclusive)
{
    MultiHeadAttention attention({128, 64}, 8);
    attention.set_compute_device(Device::CUDA);
    attention.set_sdpa_min_sequence_length(128);

    EXPECT_TRUE(attention.should_use_sdpa());

    attention.set_sdpa_min_sequence_length(129);
    EXPECT_FALSE(attention.should_use_sdpa());
}

TEST(MultiHeadAttentionTest, ReusedPropagationKeepsItsAttentionBuffers)
{
    if (!device::has_cuda_device() || !MultiHeadAttention::sdpa_supported(Type::FP32, Device::CUDA))
        GTEST_SKIP() << "SDPA is not available.";
    const ScopeExit restore([] { Configuration::instance().set(Device::CPU, Type::FP32); });
    Configuration::instance().set(Device::CUDA, Type::FP32);

    constexpr Index length = 16, width = 32;
    Network network;
    network.add_layer(make_unique<MultiHeadAttention>(Shape{length, width}, 2));
    network.compile();
    auto& attention = static_cast<MultiHeadAttention&>(*network.get_layer(0));
    set_identity_projections(&attention, width);

    // Each pass must use its own storage even after changing the threshold.
    attention.set_sdpa_min_sequence_length(length);
    ForwardPropagation fused(1, &network, ForwardPropagationMode::Inference);
    attention.set_sdpa_min_sequence_length(length + 1);
    ForwardPropagation separate(1, &network, ForwardPropagationMode::Training);

    Tensor3 data(1, length, width);
    for (Index i = 0; i < data.size(); ++i) data.data()[i] = float(i % 23 - 11) / 16.0f;
    const vector<TensorView> inputs{{data.data(), {1, length, width}}};
    MatrixR first, second;
    network.calculate_outputs(inputs, fused, first);
    attention.set_sdpa_min_sequence_length(length);
    network.calculate_outputs(inputs, separate, second);

    ASSERT_EQ(first.size(), data.size());
    ASSERT_EQ(second.size(), data.size());
    EXPECT_GT(first.cwiseAbs().maxCoeff(), 0.01f);
    EXPECT_LT((first - second).cwiseAbs().maxCoeff(), 0.005f);

    // Unlike the threshold, this setting changes the required result.
    attention.set_zero_padded_queries(true);
    EXPECT_THROW(network.calculate_outputs(inputs, fused, first), runtime_error);
}

TEST(MultiHeadAttentionTest, CompactSequenceCannotChangeTheHeadCount)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "CUDA unavailable.";
    const ScopeExit restore([] { Configuration::instance().set(Device::CPU, Type::FP32); });
    Configuration::instance().set(Device::CUDA, Type::FP32);

    // Shortening the head axis instead of the sequence leaves the same element count.
    Network network;
    network.add_layer(make_unique<MultiHeadAttention>(Shape{8, 128}, 8));
    network.compile();
    network.set_attention_sdpa_min_sequence_length(1);
    ForwardPropagation compact(1, &network, ForwardPropagationMode::Inference, {.sequence_capacity = 4});
    Tensor3 data(1, 4, 128);
    data.setZero();
    MatrixR outputs;
    const vector<TensorView> inputs{{data.data(), {1, 4, 128}}};
    EXPECT_THROW(network.calculate_outputs(inputs, compact, outputs), runtime_error);
}

// Dropout runs inside the cuDNN SDPA graph, so it must not bring back the
// batch x heads x seq x seq scratch: with SDPA active, the forward specs of a
// layer with dropout are byte-identical to the same layer without it.
TEST(MultiHeadAttentionTest, SdpaElidesUnfusedScratchEvenWithDropout)
{
    const Index batch_size = 4;

    const auto make_layer = [](const float dropout_rate)
    {
        auto layer = make_unique<MultiHeadAttention>(Shape{192, 64}, 8);
        layer->set_compute_device(Device::CUDA);
        layer->set_dropout_rate(dropout_rate);
        return layer;
    };

    const auto layer_with_dropout = make_layer(0.1f);
    const auto layer_without_dropout = make_layer(0.0f);

    EXPECT_EQ(get_aligned_bytes(layer_with_dropout->get_forward_specs(batch_size)),
              get_aligned_bytes(layer_without_dropout->get_forward_specs(batch_size)));

    // FP32 SDPA reuses the forward pack in backward, even when K and V are longer than Q.
    MultiHeadAttention cross({192, 64}, {256, 64}, 8);
    cross.set_compute_device(Device::CUDA);
    for (const auto* layer : {layer_with_dropout.get(), layer_without_dropout.get(), &cross})
    {
        ASSERT_TRUE(layer->should_use_sdpa());
        const Index stride = batch_size * layer->get_embedding_dimension();
        const MultiHeadAttention::SdpaBf16Pack pack{stride * layer->get_query_sequence_length(),
                                                   stride * layer->get_source_sequence_length()};
        const TensorSpec expected{{pack.total_elements()}, Type::BF16, ForwardSlotKind::Transient};
        EXPECT_EQ(ranges::count(layer->get_forward_specs(batch_size), expected), 1);
        for (const auto& spec : layer->get_backward_specs(batch_size))
            EXPECT_TRUE(spec.dtype != Type::BF16 || spec.shape.empty());
    }
}

// Layers with one SDPA problem share one built cuDNN plan: two networks of two
// layers each cost one forward build.
TEST(MultiHeadAttentionTest, SdpaPlanIsBuiltOncePerProblemGpu)
{
    if (!device::has_cuda_device() || !MultiHeadAttention::sdpa_supported(Type::FP32, Device::CUDA))
        GTEST_SKIP() << "SDPA is not available.";

    Configuration::instance().set(Device::CUDA, Type::FP32);

    const Index batch_size = 3, sequence_length = 40, embedding_dimension = 48, heads_number = 3;

    const auto build = [&]
    {
        auto network = make_unique<Network>();
        for (Index layer = 0; layer < 2; ++layer)
        {
            auto attention = make_unique<MultiHeadAttention>(
                Shape{sequence_length, embedding_dimension}, heads_number);
            attention->set_sdpa_min_sequence_length(1);
            network->add_layer(std::move(attention), layer == 0 ? vector<Index>{} : vector<Index>{0});
        }
        network->compile();
        return network;
    };

    const auto first = build();
    const auto second = build();
    VectorR parameters(first->get_parameters_number());
    for (Index i = 0; i < parameters.size(); ++i)
        parameters[i] = 0.02f * float(i % 13) - 0.12f;
    first->set_parameters(parameters);
    second->set_parameters(parameters);

    Tensor3 inputs(batch_size, sequence_length, embedding_dimension);
    for (Index i = 0; i < inputs.size(); ++i)
        inputs.data()[i] = 0.05f * float(i % 11) - 0.25f;

    const bool profiler_was_enabled = profiler::is_enabled();
    profiler::stats().clear();
    profiler::set_enabled(true);
    const MatrixR first_outputs = first->calculate_outputs(inputs);
    const MatrixR second_outputs = second->calculate_outputs(inputs);
    profiler::set_enabled(profiler_was_enabled);

    const long builds = profiler::stats().call_count("cudnn:build sdpa fwd");
    profiler::stats().clear();

    Configuration::instance().set(Device::CPU, Type::FP32);

    EXPECT_EQ(builds, 1);
    ASSERT_EQ(first_outputs.size(), second_outputs.size());
    ASSERT_GT(first_outputs.array().abs().maxCoeff(), 1.0e-6f);
    EXPECT_LT((first_outputs - second_outputs).array().abs().maxCoeff(),
              1.0e-2f * first_outputs.array().abs().maxCoeff());
}
#endif

TEST(MultiHeadAttentionTest, ForwardSelfAttentionMatchesHandComputed)
{
    const Index batch_size = 1;
    const Index sequence_length = 2;
    const Index embedding_dimension = 2;
    const Index heads_number = 1;

    Network network;
    network.add_layer(make_unique<MultiHeadAttention>(Shape{ sequence_length, embedding_dimension }, heads_number));
    network.compile();

    set_identity_projections(network.get_layer(0).get(), embedding_dimension);

    Tensor3 input_data(batch_size, sequence_length, embedding_dimension);
    input_data(0, 0, 0) = type(1.0);  input_data(0, 0, 1) = type(0.0);
    input_data(0, 1, 0) = type(0.0);  input_data(0, 1, 1) = type(1.0);

    ForwardPropagation forward_propagation(batch_size, &network);
    vector<TensorView> inputs = { TensorView(input_data.data(), { batch_size, sequence_length, embedding_dimension }) };
    network.forward_propagate(inputs, forward_propagation, ForwardPropagationMode::Inference);

    const TensorView output_view = forward_propagation.get_outputs();

    ASSERT_EQ(output_view.get_shape().get_rank(), 3);
    EXPECT_EQ(output_view.get_shape()[0], batch_size);
    EXPECT_EQ(output_view.get_shape()[1], sequence_length);
    EXPECT_EQ(output_view.get_shape()[2], embedding_dimension);

    const float scale = type(1.0) / std::sqrt(type(embedding_dimension));
    const float exp_score = std::exp(scale);
    const float high = exp_score / (exp_score + type(1.0));
    const float low = type(1.0) / (exp_score + type(1.0));

    const float* output_data = output_view.as<type>();

    EXPECT_NEAR(output_data[0], high, 1.0e-5f);
    EXPECT_NEAR(output_data[1], low,  1.0e-5f);
    EXPECT_NEAR(output_data[2], low,  1.0e-5f);
    EXPECT_NEAR(output_data[3], high, 1.0e-5f);
}

// A sample of padding alone has no source position to attend to. Its attention is
// zero, so the layer gives the output projection's bias at each of its positions,
// and nothing flows back through the attention to the query, key and value
// projections or the embedding. Attending evenly to the padding instead trained
// them on padding.
TEST(MultiHeadAttentionTest, EmptySampleAttendsToNothing)
{
    constexpr Index sequence = 6, width = 8, heads = 2, vocabulary = 10;

    TabularDataset dataset(1, Shape{sequence}, Shape{sequence * width});
    set_seed(5);
    dataset.set_data_random();
    dataset.set_sample_roles("Training");
    MatrixR data = dataset.get_data();
    data.leftCols(sequence).setZero();   // token id 0 is padding
    dataset.set_data(std::move(data));

    Network network;
    auto embedding = make_unique<Embedding>(Shape{vocabulary, sequence}, width, "embedding");
    embedding->set_add_positional_encoding(true);
    network.add_layer(std::move(embedding));
    network.add_layer(make_unique<MultiHeadAttention>(Shape{sequence, width}, heads));
    network.add_layer(make_unique<Flatten>(network.get_output_shape()));
    network.compile();
    network.set_parameters_random();

    const VectorR output_bias = network.get_layer(1)->get_parameter_views()[6].as_vector();
    const MatrixR outputs = network.calculate_outputs(MatrixR(dataset.get_data().leftCols(sequence)));
    for (Index position = 0; position < sequence; ++position)
        for (Index feature = 0; feature < width; ++feature)
            EXPECT_NEAR(outputs(0, position * width + feature), output_bias(feature), 1.0e-5f);

    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);
    const VectorR gradient = calculate_gradient(loss);

    // The attention's parameters are the query, key, value and output
    // projections in turn, each a bias then its weights. The gradient is laid
    // out as the parameters are, alignment gaps included.
    const vector<TensorView>& attention_parameters = network.get_layer(1)->get_parameter_views();
    const Index output_bias_offset = attention_parameters[6].as<float>() - network.get_parameters_data();
    const Index output_weights_offset = attention_parameters[7].as<float>() - network.get_parameters_data();
    ASSERT_LE(output_weights_offset + width * width, gradient.size());
    EXPECT_EQ(gradient.head(output_bias_offset).cwiseAbs().maxCoeff(), 0.0f);
    EXPECT_GT(gradient.segment(output_bias_offset, width).cwiseAbs().maxCoeff(), 0.0f);
    EXPECT_EQ(gradient.segment(output_weights_offset, width * width).cwiseAbs().maxCoeff(), 0.0f);
}

TEST(MultiHeadAttentionTest, CausalMaskForward)
{
    const Index batch_size = 1;
    const Index sequence_length = 2;
    const Index embedding_dimension = 2;
    const Index heads_number = 1;

    auto mha = make_unique<MultiHeadAttention>(Shape{ sequence_length, embedding_dimension }, heads_number);
    mha->set(sequence_length, sequence_length, embedding_dimension, heads_number, CausalMask::Yes);

    Network network;
    network.add_layer(std::move(mha));
    network.compile();

    set_identity_projections(network.get_layer(0).get(), embedding_dimension);

    Tensor3 input_data(batch_size, sequence_length, embedding_dimension);
    input_data(0, 0, 0) = type(1.0);  input_data(0, 0, 1) = type(0.0);
    input_data(0, 1, 0) = type(0.0);  input_data(0, 1, 1) = type(1.0);

    ForwardPropagation forward_propagation(batch_size, &network);
    vector<TensorView> inputs = { TensorView(input_data.data(), { batch_size, sequence_length, embedding_dimension }) };
    network.forward_propagate(inputs, forward_propagation, ForwardPropagationMode::Inference);

    const TensorView output_view = forward_propagation.get_outputs();
    const float* output_data = output_view.as<type>();

    EXPECT_NEAR(output_data[0], type(1.0), 1.0e-5f);
    EXPECT_NEAR(output_data[1], type(0.0), 1.0e-5f);

    const float scale = type(1.0) / std::sqrt(type(embedding_dimension));
    const float exp_score = std::exp(scale);
    const float high = exp_score / (exp_score + type(1.0));
    const float low = type(1.0) / (exp_score + type(1.0));

    EXPECT_NEAR(output_data[2], low,  1.0e-5f);
    EXPECT_NEAR(output_data[3], high, 1.0e-5f);
}

static void check_visible_sources(CausalMask mask)
{
    constexpr Index queries = 3;
    constexpr Index sources = 5;
    constexpr Index width = 8;
    constexpr Index heads = 2;

    auto attention = make_unique<MultiHeadAttention>(Shape{queries, width}, Shape{sources, width}, heads);
    attention->set(queries, sources, width, heads, mask);

    Network network;
    network.add_layer(std::move(attention), {-1, -2});
    network.compile();
    set_identity_projections(network.get_layer(0).get(), width);

    // Every visible key gets the same score. Each source carries its own
    // coordinate, so averaging the visible prefix exposes the mask direction.
    Tensor3 query(1, queries, width);
    query.setZero();
    Tensor3 source(1, sources, width);
    for (Index i = 0; i < sources; ++i)
        for (Index j = 0; j < width; ++j)
            source(0, i, j) = float(i + j + 1);

    ForwardPropagation fp(1, &network);
    const vector<TensorView> inputs{{query.data(), {1, queries, width}}, {source.data(), {1, sources, width}}};
    network.forward_propagate(inputs, fp, ForwardPropagationMode::Inference);
    const float* output = fp.get_outputs().as<float>();
    for (Index i = 0; i < queries; ++i)
    {
        const Index last = mask == CausalMask::Yes ? i : sources - 1;
        for (Index j = 0; j < width; ++j)
            EXPECT_NEAR(output[i * width + j], float(j + 1) + 0.5f * float(last), 1.0e-5f);
    }
}

TEST(MultiHeadAttentionTest, CausalMaskLetsAQueryReadOnlyItselfAndThePast)
{
    check_visible_sources(CausalMask::Yes);
}

TEST(MultiHeadAttentionTest, WithoutCausalMaskingEveryQuerySeesEverySource)
{
    check_visible_sources(CausalMask::No);
}

// The causal mask is written by index over every sample and head: with
// identity projections, query i of each head averages the values of positions
// 0 to i, weighted by the softmax of their scaled dot products.
TEST(MultiHeadAttentionTest, CausalMaskHoldsForEverySampleAndHead)
{
    constexpr Index batch = 3, length = 5, width = 4, heads = 2, head_width = width / heads;

    auto attention = make_unique<MultiHeadAttention>(Shape{length, width}, heads);
    attention->set(length, length, width, heads, CausalMask::Yes);

    Network network;
    network.add_layer(std::move(attention));
    network.compile();
    set_identity_projections(network.get_layer(0).get(), width);

    Tensor3 input(batch, length, width);
    for (Index i = 0; i < input.size(); ++i)
        input.data()[i] = std::sin(0.37f * float(i) + 0.1f);

    ForwardPropagation forward_propagation(batch, &network);
    const vector<TensorView> inputs{TensorView(input.data(), {batch, length, width})};
    network.forward_propagate(inputs, forward_propagation, ForwardPropagationMode::Inference);
    const float* output = forward_propagation.get_outputs().as<float>();

    const float scale = 1.0f / std::sqrt(float(head_width));
    for (Index sample = 0; sample < batch; ++sample)
        for (Index head = 0; head < heads; ++head)
            for (Index query = 0; query < length; ++query)
            {
                const auto feature = [&](Index position, Index index)
                {
                    return input(sample, position, head * head_width + index);
                };

                vector<float> weights(size_t(query + 1));
                for (Index key = 0; key <= query; ++key)
                {
                    float score = 0.0f;
                    for (Index index = 0; index < head_width; ++index)
                        score += feature(query, index) * feature(key, index);
                    weights[size_t(key)] = std::exp(scale * score);
                }
                float total = 0.0f;
                for (const float weight : weights) total += weight;

                for (Index index = 0; index < head_width; ++index)
                {
                    float expected = 0.0f;
                    for (Index key = 0; key <= query; ++key)
                        expected += weights[size_t(key)] / total * feature(key, index);

                    EXPECT_NEAR(output[(sample * length + query) * width + head * head_width + index],
                                expected, 1.0e-5f)
                        << "sample " << sample << ", head " << head << ", query " << query;
                }
            }
}

TEST(MultiHeadAttentionTest, CrossAttentionForwardOrGradient)
{
    const Index batch_size = 1;
    const Index query_sequence_length = 1;
    const Index source_sequence_length = 2;
    const Index embedding_dimension = 2;
    const Index heads_number = 1;

    Network network;
    network.add_layer(make_unique<MultiHeadAttention>(Shape{ query_sequence_length, embedding_dimension },
                                                             Shape{ source_sequence_length, embedding_dimension },
                                                             heads_number),
                             { -1, -2 });
    network.compile();

    EXPECT_EQ(network.get_layer(0)->get_output_shape(), (Shape{ query_sequence_length, embedding_dimension }));

    set_identity_projections(network.get_layer(0).get(), embedding_dimension);

    Tensor3 query_data(batch_size, query_sequence_length, embedding_dimension);
    query_data(0, 0, 0) = type(1.0);  query_data(0, 0, 1) = type(0.0);

    Tensor3 source_data(batch_size, source_sequence_length, embedding_dimension);
    source_data(0, 0, 0) = type(1.0);  source_data(0, 0, 1) = type(0.0);
    source_data(0, 1, 0) = type(0.0);  source_data(0, 1, 1) = type(1.0);

    ForwardPropagation forward_propagation(batch_size, &network);
    vector<TensorView> inputs = {
        TensorView(query_data.data(),  { batch_size, query_sequence_length, embedding_dimension }),
        TensorView(source_data.data(), { batch_size, source_sequence_length, embedding_dimension })
    };
    network.forward_propagate(inputs, forward_propagation, ForwardPropagationMode::Inference);

    const TensorView output_view = forward_propagation.get_outputs();

    ASSERT_EQ(output_view.get_shape().get_rank(), 3);
    EXPECT_EQ(output_view.get_shape()[1], query_sequence_length);
    EXPECT_EQ(output_view.get_shape()[2], embedding_dimension);

    const float scale = type(1.0) / std::sqrt(type(embedding_dimension));
    const float exp_score = std::exp(scale);
    const float high = exp_score / (exp_score + type(1.0));
    const float low = type(1.0) / (exp_score + type(1.0));

    const float* output_data = output_view.as<type>();

    EXPECT_NEAR(output_data[0], high, 1.0e-5f);
    EXPECT_NEAR(output_data[1], low,  1.0e-5f);
}

TEST(MultiHeadAttentionTest, BackwardGradientMatchesNumerical)
{
    const Index samples_number = 4;
    const Index sequence_length = 3;
    const Index heads_number = 2;
    const Index head_dimension = 2;
    const Index embedding_dimension = heads_number * head_dimension;

    const Shape input_shape{ sequence_length, embedding_dimension };

    TabularDataset dataset(samples_number, input_shape, { sequence_length * embedding_dimension });
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    Network network;
    network.add_layer(make_unique<MultiHeadAttention>(input_shape, heads_number));
    network.add_layer(make_unique<Flatten>(network.get_output_shape()));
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
