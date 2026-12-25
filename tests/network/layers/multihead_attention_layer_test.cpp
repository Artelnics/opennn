// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"
#include "tests/common/numerical_derivatives.h"

#include <cmath>
#include <utility>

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

#ifdef OPENNN_HAS_CUDA
TEST(MultiHeadAttentionTest, SdpaMinimumSequenceLengthIsInclusive)
{
    MultiHeadAttention attention({128, 64}, 8);
    attention.set_compute_device(Device::CUDA);
    attention.set_sdpa_min_sequence_length(128);

    EXPECT_TRUE(attention.should_use_sdpa());

    attention.set_sdpa_min_sequence_length(129);
    EXPECT_FALSE(attention.should_use_sdpa());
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
        layer->set_compute_dtype(Type::FP32); // refreshes use_sdpa, as compile does
        return layer;
    };

    const auto layer_with_dropout = make_layer(0.1f);
    const auto layer_without_dropout = make_layer(0.0f);

    ASSERT_TRUE(layer_with_dropout->should_use_sdpa());

    EXPECT_EQ(get_aligned_bytes(layer_with_dropout->get_forward_specs(batch_size)),
              get_aligned_bytes(layer_without_dropout->get_forward_specs(batch_size)));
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
    embedding->set_export_valid_lengths(true);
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
