// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"

#include <utility>

#include "opennn/core/tensor_types.h"
#include "opennn/network/layers/embedding_layer.h"
#include "opennn/network/network.h"
#include "opennn/training/loss.h"
#include "opennn/core/random_utilities.h"
#include <cmath>
#include <iostream>

using namespace opennn;

struct EmbeddingLayerConfig {
    Index batch_size;
    Index vocabulary_size;
    Index sequence_length;
    Index embedding_dimension;
    bool scale_embedding;
    bool add_positional_encoding;
    string test_name;
};

class EmbeddingLayerTest : public ::testing::TestWithParam<EmbeddingLayerConfig> {};

INSTANTIATE_TEST_SUITE_P(EmbeddingLayerTests, EmbeddingLayerTest, ::testing::Values(
                                                                      EmbeddingLayerConfig{ 2, 10, 5, 8, false, false, "Basic" },
                                                                      EmbeddingLayerConfig{ 3, 20, 7, 16, true, false, "Scaled" },
                                                                      EmbeddingLayerConfig{ 4, 15, 6, 12, false, true, "PositionalEncoding" },
                                                                      EmbeddingLayerConfig{ 2, 12, 8, 32, true, true, "ScaledAndPositionalEncoding" }
                                                                      ));

TEST(Embedding, DefaultConstructor)
{
    Embedding embedding_layer;

    EXPECT_EQ(embedding_layer.get_vocabulary_size(), 0);
    EXPECT_EQ(embedding_layer.get_sequence_length(), 0);
    EXPECT_EQ(embedding_layer.get_embedding_dimension(), 0);
}

TEST(Embedding, GeneralConstructor)
{
    const Shape input_shape{ 15, 5 };
    const Index embedding_dimension = 8;

    Embedding embedding_layer(input_shape, embedding_dimension);

    EXPECT_EQ(embedding_layer.get_vocabulary_size(), input_shape[0]);
    EXPECT_EQ(embedding_layer.get_sequence_length(), input_shape[1]);
    EXPECT_EQ(embedding_layer.get_embedding_dimension(), embedding_dimension);
    EXPECT_EQ(embedding_layer.get_input_shape(), (Shape{input_shape[1]}));
    EXPECT_EQ(embedding_layer.get_output_shape(), (Shape{input_shape[1], embedding_dimension}));
}

TEST(Embedding, DropoutSurvivesJsonAndReusesTheTrainingMaskInBackward)
{
    constexpr Index width = 32;
    Embedding source({3, 2}, width);
    source.set_dropout_rate(0.5f);
    Json json = Json::make_object();
    source.to_JSON(json);

    auto embedding = make_unique<Embedding>();
    embedding->from_JSON(json);
    ASSERT_TRUE(embedding->has_active_dropout());
    Network network;
    network.add_layer(std::move(embedding));
    network.compile();
    Layer& layer = *network.get_layer(0);
    layer.get_parameter_views()[0].as_matrix().setOnes();

    MatrixR indices(1, 2);
    indices << 1.0f, 2.0f;
    vector<TensorView> inputs{TensorView(indices.data(), {1, 2})};
    ForwardPropagation fp(1, &network);
    network.forward_propagate(inputs, fp, ForwardPropagationMode::Training);
    const MatrixR output = fp.get_outputs().as_flat_matrix();
    EXPECT_EQ(output.minCoeff(), 0.0f);
    EXPECT_EQ(output.maxCoeff(), 2.0f);

    Loss loss(&network);
    BackPropagation bp(1, loss);
    MatrixR delta = MatrixR::Ones(2, width);
    bp.output_deltas[0] = TensorView(delta.data(), {1, 2, width});
    layer.back_propagate(fp, bp, 0);
    const auto slots = layer.parameter_slots();
    const MatrixMap gradient = slots.front().gradient->as_matrix();
    EXPECT_TRUE(gradient.row(0).isZero());
    EXPECT_EQ(gradient.bottomRows(2), output);

    network.forward_propagate(inputs, fp, ForwardPropagationMode::Inference);
    EXPECT_TRUE(fp.get_outputs().as_flat_matrix().isOnes());
}

TEST(Embedding, RejectsNegativeDimensions)
{
    Embedding embedding;
    EXPECT_THROW(embedding.set(-1, 3, 4), runtime_error);
    EXPECT_THROW(embedding.set(5, 3, -4), runtime_error);
    EXPECT_NO_THROW(embedding.set(0, 0, 0));
}

TEST(Embedding, RemovingThePositionalEncodingRemovesTheLearnedTable)
{
    Embedding embedding({5, 3}, 4);
    embedding.set_learned_positional(true);
    EXPECT_EQ(embedding.get_parameters_number(), 5 * 4 + 3 * 4);

    embedding.set_add_positional_encoding(false);
    EXPECT_FALSE(embedding.get_learned_positional());
    EXPECT_EQ(embedding.get_parameters_number(), 5 * 4);
    EXPECT_TRUE(embedding.get_state_specs().empty());
}

TEST(Embedding, LearnedPositionalFromJsonAddsThePositionalEncoding)
{
    Embedding source({5, 3}, 4);
    source.set_learned_positional(true);
    Json json = Json::make_object();
    source.to_JSON(json);
    json["Embedding"].set("AddPositionalEncoding", false);

    Embedding learned;
    learned.from_JSON(json);
    EXPECT_TRUE(learned.get_learned_positional());
    EXPECT_EQ(learned.get_parameters_number(), 5 * 4 + 3 * 4);
    Json written = Json::make_object();
    learned.to_JSON(written);
    EXPECT_TRUE(read_json_bool(written.find("Embedding"), "AddPositionalEncoding"));

    source.set_learned_positional(false);
    source.set_add_positional_encoding(true);
    Json fixed_json = Json::make_object();
    source.to_JSON(fixed_json);

    Embedding fixed;
    fixed.from_JSON(fixed_json);
    EXPECT_FALSE(fixed.get_learned_positional());
    EXPECT_EQ(fixed.get_parameters_number(), 5 * 4);
    EXPECT_EQ(fixed.get_state_specs().size(), 1u);
}

TEST(Embedding, PositionalEncodingRejectsACachedPrefix)
{
    Network network;
    auto layer = make_unique<Embedding>(Shape{4, 2}, 4);
    layer->set_add_positional_encoding(true);
    network.add_layer(std::move(layer));
    network.compile();
    network.set_parameters_random();

    MatrixR indices(1, 2);
    indices << 1.0f, 2.0f;
    vector<TensorView> inputs{TensorView(indices.data(), {1, 2})};
    ForwardPropagation forward_propagation(1, &network, ForwardPropagationMode::Inference);

    EXPECT_NO_THROW(network.forward_propagate(inputs, forward_propagation, ForwardPropagationMode::Inference));

    forward_propagation.past_length = 1;
    EXPECT_THROW(network.forward_propagate(inputs, forward_propagation, ForwardPropagationMode::Inference),
                 runtime_error);
}

TEST_P(EmbeddingLayerTest, ForwardPropagate)
{
    EmbeddingLayerConfig parameters = GetParam();

    Network network;
    auto layer = make_unique<Embedding>(
        Shape{parameters.vocabulary_size, parameters.sequence_length},
        parameters.embedding_dimension);
    layer->set_scale_embedding(parameters.scale_embedding);
    layer->set_add_positional_encoding(parameters.add_positional_encoding);
    network.add_layer(std::move(layer));
    network.compile();
    network.set_parameters_random();

    const Index batch_size = parameters.batch_size;

    MatrixR inputs_mat(batch_size, parameters.sequence_length);
    for (Index i = 0; i < batch_size; ++i)
        for (Index j = 0; j < parameters.sequence_length; ++j)
            inputs_mat(i, j) = static_cast<type>(random_integer(0, parameters.vocabulary_size - 1));

    ForwardPropagation forward_propagation(batch_size, &network);
    vector<TensorView> input_views = { TensorView(inputs_mat.data(), {batch_size, parameters.sequence_length}) };
    network.forward_propagate(input_views, forward_propagation, ForwardPropagationMode::Inference);

    TensorView output_view = forward_propagation.get_outputs();

    ASSERT_EQ(output_view.get_shape().get_rank(), 3);
    EXPECT_EQ(output_view.get_shape()[0], batch_size);
    EXPECT_EQ(output_view.get_shape()[1], parameters.sequence_length);
    EXPECT_EQ(output_view.get_shape()[2], parameters.embedding_dimension);
}

TEST(Embedding, ForwardValuesMatchExpected)
{
    const Index vocabulary_size = 4;
    const Index sequence_length = 2;
    const Index embedding_dimension = 3;
    const Index batch_size = 1;

    Network network;
    auto layer = make_unique<Embedding>(
        Shape{vocabulary_size, sequence_length}, embedding_dimension);
    layer->set_scale_embedding(false);
    layer->set_add_positional_encoding(false);
    network.add_layer(std::move(layer));
    network.compile();

    const float weights[] = { 0.0f, 0.0f, 0.0f,
                              1.0f, 2.0f, 3.0f,
                              4.0f, 5.0f, 6.0f,
                              7.0f, 8.0f, 9.0f };
    VectorR table = VectorR::Zero(network.get_parameters_buffer_size());
    for (Index i = 0; i < vocabulary_size * embedding_dimension; ++i)
        table(i) = weights[i];
    network.set_parameters(table);

    MatrixR inputs_mat(batch_size, sequence_length);
    inputs_mat(0, 0) = 1.0f;
    inputs_mat(0, 1) = 3.0f;

    ForwardPropagation forward_propagation(batch_size, &network);
    vector<TensorView> input_views = { TensorView(inputs_mat.data(), {batch_size, sequence_length}) };
    network.forward_propagate(input_views, forward_propagation, ForwardPropagationMode::Inference);

    const TensorView output_view = forward_propagation.get_outputs();
    ASSERT_EQ(output_view.get_shape().get_rank(), 3);
    ASSERT_EQ(output_view.size(), batch_size * sequence_length * embedding_dimension);

    const float* output = output_view.as<type>();

    EXPECT_NEAR(output[0], 1.0f, 1.0e-5f);
    EXPECT_NEAR(output[1], 2.0f, 1.0e-5f);
    EXPECT_NEAR(output[2], 3.0f, 1.0e-5f);
    EXPECT_NEAR(output[3], 7.0f, 1.0e-5f);
    EXPECT_NEAR(output[4], 8.0f, 1.0e-5f);
    EXPECT_NEAR(output[5], 9.0f, 1.0e-5f);
}

TEST(Embedding, ScaleEmbeddingForwardValues)
{
    const Index vocabulary_size = 4;
    const Index sequence_length = 2;
    const Index embedding_dimension = 4;
    const Index batch_size = 1;

    Network network;
    auto layer = make_unique<Embedding>(
        Shape{vocabulary_size, sequence_length}, embedding_dimension);
    layer->set_scale_embedding(true);
    layer->set_add_positional_encoding(false);
    network.add_layer(std::move(layer));
    network.compile();

    const float weights[] = { 0.0f, 0.0f, 0.0f, 0.0f,
                              1.0f, 2.0f, 3.0f, 4.0f,
                              5.0f, 6.0f, 7.0f, 8.0f,
                              9.0f, 10.0f, 11.0f, 12.0f };
    VectorR table = VectorR::Zero(network.get_parameters_buffer_size());
    for (Index i = 0; i < vocabulary_size * embedding_dimension; ++i)
        table(i) = weights[i];
    network.set_parameters(table);

    MatrixR inputs_mat(batch_size, sequence_length);
    inputs_mat(0, 0) = 1.0f;
    inputs_mat(0, 1) = 2.0f;

    ForwardPropagation forward_propagation(batch_size, &network);
    vector<TensorView> input_views = { TensorView(inputs_mat.data(), {batch_size, sequence_length}) };
    network.forward_propagate(input_views, forward_propagation, ForwardPropagationMode::Inference);

    const TensorView output_view = forward_propagation.get_outputs();
    ASSERT_EQ(output_view.size(), batch_size * sequence_length * embedding_dimension);

    const float* output = output_view.as<type>();
    const float scale = std::sqrt(static_cast<float>(embedding_dimension));

    EXPECT_NEAR(output[0], 1.0f * scale, 1.0e-4f);
    EXPECT_NEAR(output[1], 2.0f * scale, 1.0e-4f);
    EXPECT_NEAR(output[2], 3.0f * scale, 1.0e-4f);
    EXPECT_NEAR(output[3], 4.0f * scale, 1.0e-4f);
    EXPECT_NEAR(output[4], 5.0f * scale, 1.0e-4f);
    EXPECT_NEAR(output[5], 6.0f * scale, 1.0e-4f);
    EXPECT_NEAR(output[6], 7.0f * scale, 1.0e-4f);
    EXPECT_NEAR(output[7], 8.0f * scale, 1.0e-4f);
}

TEST(Embedding, PositionalEncodingForwardValues)
{
    const Index vocabulary_size = 4;
    const Index sequence_length = 2;
    const Index embedding_dimension = 4;
    const Index batch_size = 1;

    Network network;
    auto layer = make_unique<Embedding>(
        Shape{vocabulary_size, sequence_length}, embedding_dimension);
    layer->set_scale_embedding(false);
    layer->set_add_positional_encoding(true);
    network.add_layer(std::move(layer));
    network.compile();

    const float weights[] = { 0.0f, 0.0f, 0.0f, 0.0f,
                              1.0f, 2.0f, 3.0f, 4.0f,
                              5.0f, 6.0f, 7.0f, 8.0f,
                              9.0f, 10.0f, 11.0f, 12.0f };
    VectorR table = VectorR::Zero(network.get_parameters_buffer_size());
    for (Index i = 0; i < vocabulary_size * embedding_dimension; ++i)
        table(i) = weights[i];
    network.set_parameters(table);

    MatrixR inputs_mat(batch_size, sequence_length);
    inputs_mat(0, 0) = 1.0f;
    inputs_mat(0, 1) = 2.0f;

    ForwardPropagation forward_propagation(batch_size, &network);
    vector<TensorView> input_views = { TensorView(inputs_mat.data(), {batch_size, sequence_length}) };
    network.forward_propagate(input_views, forward_propagation, ForwardPropagationMode::Inference);

    const TensorView output_view = forward_propagation.get_outputs();
    ASSERT_EQ(output_view.size(), batch_size * sequence_length * embedding_dimension);

    const float* output = output_view.as<type>();

    const Index half = embedding_dimension / 2;
    const float half_f = static_cast<float>(embedding_dimension) / 2.0f;

    auto positional = [&](Index position, Index dimension) -> float
    {
        const float divisor = std::pow(10000.0f,
            (dimension < half ? static_cast<float>(dimension)
                              : static_cast<float>(dimension - half)) / half_f);
        return (dimension < half)
            ? std::sin(static_cast<float>(position) / divisor)
            : std::cos(static_cast<float>(position) / divisor);
    };

    const float row1[embedding_dimension] = { 1.0f, 2.0f, 3.0f, 4.0f };
    const float row2[embedding_dimension] = { 5.0f, 6.0f, 7.0f, 8.0f };

    for (Index dimension = 0; dimension < embedding_dimension; ++dimension)
    {
        EXPECT_NEAR(output[dimension], row1[dimension] + positional(0, dimension), 1.0e-5f);
        EXPECT_NEAR(output[embedding_dimension + dimension],
                    row2[dimension] + positional(1, dimension), 1.0e-5f);
    }
}
