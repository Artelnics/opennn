// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

// Padding and invalid tokens produce zeros. Valid tokens are scaled before
// adding the positional encoding.

#include "tests/common/pch.h"

#include "opennn/core/tensor_types.h"
#include "opennn/network/layers/embedding_layer.h"

using namespace opennn;

static constexpr Index vocabulary_size = 5;
static constexpr Index sequence_length = 3;
static constexpr Index embedding_dimension = 2;
static constexpr Index batch = 2;
static constexpr Index tokens = batch * sequence_length;


// Row v of the table is {v, -v}, so a looked-up row names the token it came from.
static MatrixR embedding_table()
{
    MatrixR weights(vocabulary_size, embedding_dimension);

    for (Index v = 0; v < vocabulary_size; ++v)
    {
        weights(v, 0) = float(v);
        weights(v, 1) = -float(v);
    }

    return weights;
}


static TensorView matrix_view(MatrixR& values)
{
    return TensorView(values.data(), {values.rows(), values.cols()}, Type::FP32, Device::CPU);
}


TEST(EmbeddingLookupTest, LooksUpRowsAndZeroesPaddingTokens)
{
    MatrixR weights = embedding_table();

    // Token 0 is padding, and appears mid-sequence as well as at the end so a
    // "stop at the first zero" mistake would show.
    VectorR indices(tokens);
    indices << 1.0f, 0.0f, 3.0f,
               4.0f, 2.0f, 0.0f;

    MatrixR output = MatrixR::Constant(tokens, embedding_dimension, -999.0f);

    const TensorView indices_view(indices.data(), {batch, sequence_length}, Type::FP32, Device::CPU);
    TensorView output_view = matrix_view(output);
    const TensorView no_positional;

    embedding_lookup_forward(indices_view, matrix_view(weights), no_positional, output_view, 1.0f);

    for (Index i = 0; i < tokens; ++i)
    {
        const Index token = Index(indices(i));

        SCOPED_TRACE("token index " + to_string(i) + ", id " + to_string(token));

        EXPECT_FLOAT_EQ(output(i, 0), token == 0 ? 0.0f : float(token));
        EXPECT_FLOAT_EQ(output(i, 1), token == 0 ? 0.0f : -float(token));
    }
}


TEST(EmbeddingLookupTest, OutOfRangeTokensAreZeroedNotReadOutOfBounds)
{
    MatrixR weights = embedding_table();

    // Above the table and negative: both must be refused rather than indexed.
    VectorR indices(tokens);
    indices << 1.0f, 99.0f, 2.0f,
               -4.0f, 3.0f, 1.0f;

    MatrixR output = MatrixR::Constant(tokens, embedding_dimension, -999.0f);

    const TensorView indices_view(indices.data(), {batch, sequence_length}, Type::FP32, Device::CPU);
    TensorView output_view = matrix_view(output);
    const TensorView no_positional;

    embedding_lookup_forward(indices_view, matrix_view(weights), no_positional, output_view, 1.0f);

    for (Index i = 0; i < tokens; ++i)
    {
        const Index token = Index(indices(i));
        const bool in_range = token > 0 && token < vocabulary_size;

        SCOPED_TRACE("token index " + to_string(i) + ", id " + to_string(token));

        EXPECT_FLOAT_EQ(output(i, 0), in_range ? float(token) : 0.0f);
        EXPECT_FLOAT_EQ(output(i, 1), in_range ? -float(token) : 0.0f);
    }
}


TEST(EmbeddingLookupTest, ScalingIsAppliedBeforeThePositionalTerm)
{
    MatrixR weights = embedding_table();

    // Row p of the positional table is {100+p, 200+p}, distinguishable from any
    // embedding, so the two contributions can be told apart in the sum.
    MatrixR positional(sequence_length, embedding_dimension);
    for (Index p = 0; p < sequence_length; ++p)
    {
        positional(p, 0) = 100.0f + float(p);
        positional(p, 1) = 200.0f + float(p);
    }

    VectorR indices(tokens);
    indices << 1.0f, 2.0f, 3.0f,
               4.0f, 1.0f, 2.0f;

    MatrixR output = MatrixR::Constant(tokens, embedding_dimension, -999.0f);

    const TensorView indices_view(indices.data(), {batch, sequence_length}, Type::FP32, Device::CPU);
    TensorView output_view = matrix_view(output);

    const float scale = sqrt(float(embedding_dimension));

    embedding_lookup_forward(indices_view, matrix_view(weights), matrix_view(positional), output_view, scale);

    for (Index i = 0; i < tokens; ++i)
    {
        const Index token = Index(indices(i));
        const Index position = i % sequence_length;

        SCOPED_TRACE("token index " + to_string(i));

        // scale first, then add: the other order would scale the positional
        // term too, which is a different model.
        EXPECT_NEAR(output(i, 0), float(token) * scale + positional(position, 0), 1.0e-4f);
        EXPECT_NEAR(output(i, 1), -float(token) * scale + positional(position, 1), 1.0e-4f);
    }
}


TEST(EmbeddingLookupTest, ValidLengthsCountNonPaddingTokensPerRow)
{
    VectorR indices(tokens);
    indices << 1.0f, 2.0f, 0.0f,     // two real tokens
               0.0f, 0.0f, 0.0f;     // all padding

    const TensorView indices_view(indices.data(), {batch, sequence_length}, Type::FP32, Device::CPU);

    vector<Index> valid_lengths;
    compute_token_valid_lengths(indices_view, vocabulary_size, valid_lengths);

    ASSERT_EQ(valid_lengths.size(), size_t(batch));
    EXPECT_EQ(valid_lengths[0], 2);
    EXPECT_EQ(valid_lengths[1], 0);
}

TEST(EmbeddingLookupTest, ValidLengthsEndAtTheLastTokenInsideTheTable)
{
    // Consumers mask everything past the length, so an interior padding id
    // stays inside it and a trailing id the lookup zeroes falls outside.
    VectorR indices(tokens);
    indices << 1.0f, 0.0f, 3.0f,
               2.0f, 0.0f, 99.0f;

    const TensorView indices_view(indices.data(), {batch, sequence_length}, Type::FP32, Device::CPU);

    vector<Index> valid_lengths;
    compute_token_valid_lengths(indices_view, vocabulary_size, valid_lengths);

    ASSERT_EQ(valid_lengths.size(), size_t(batch));
    EXPECT_EQ(valid_lengths[0], 3);
    EXPECT_EQ(valid_lengths[1], 1);
}


TEST(EmbeddingLookupTest, PositionsAndLengthsFollowTheIdsShape)
{
    // A propagation can hand the layer fewer positions than its table holds;
    // each sequence of the ids then starts again at position 0.
    MatrixR weights = embedding_table();

    MatrixR positional(sequence_length, embedding_dimension);
    for (Index p = 0; p < sequence_length; ++p)
    {
        positional(p, 0) = 100.0f + float(p);
        positional(p, 1) = 200.0f + float(p);
    }

    constexpr Index short_sequence = sequence_length - 1;
    VectorR indices(batch * short_sequence);
    indices << 1.0f, 2.0f,
               3.0f, 0.0f;

    MatrixR output = MatrixR::Constant(batch * short_sequence, embedding_dimension, -999.0f);
    const TensorView indices_view(indices.data(), {batch, short_sequence}, Type::FP32, Device::CPU);
    TensorView output_view = matrix_view(output);

    embedding_lookup_forward(indices_view, matrix_view(weights), matrix_view(positional), output_view, 1.0f);

    for (Index i = 0; i < batch * short_sequence; ++i)
    {
        const Index token = Index(indices(i));
        const Index position = i % short_sequence;

        SCOPED_TRACE("token index " + to_string(i));

        EXPECT_FLOAT_EQ(output(i, 0), token == 0 ? 0.0f : float(token) + positional(position, 0));
        EXPECT_FLOAT_EQ(output(i, 1), token == 0 ? 0.0f : -float(token) + positional(position, 1));
    }

    vector<Index> valid_lengths;
    compute_token_valid_lengths(indices_view, vocabulary_size, valid_lengths);

    ASSERT_EQ(valid_lengths.size(), size_t(batch));
    EXPECT_EQ(valid_lengths[0], 2);
    EXPECT_EQ(valid_lengths[1], 1);
}

TEST(EmbeddingLookupTest, CudaPositionalEncodingKeepsInvalidTokensZeroAcrossPrecisions)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";

    MatrixR weights = embedding_table();
    MatrixR positional(sequence_length, embedding_dimension);
    positional << 10.0f, 20.0f, 30.0f, 40.0f, 50.0f, 60.0f;
    VectorR indices(tokens);
    indices << 0.0f, float(vocabulary_size), 99.0f, -4.0f, 1.0f, 4.0f;
    const TensorView host_indices(indices.data(), {batch, sequence_length});
    MatrixR expected(tokens, embedding_dimension);
    TensorView expected_view = matrix_view(expected);
    embedding_lookup_forward(host_indices, matrix_view(weights), matrix_view(positional),
                             expected_view, 1.0f);
    EXPECT_TRUE(expected.topRows(4).isZero());

    const auto upload = [](const void* data, Index bytes)
    {
        Buffer result(Device::CUDA);
        result.resize_bytes(bytes, Device::CUDA);
        device::copy_async(result.data(), data, bytes, device::CopyKind::HostToDevice);
        return result;
    };
    const VectorR scales = VectorR::Ones(vocabulary_size);
    vector<uint16_t> bf16_weights(size_t(weights.size()));
    float_2_bfloat16_host(weights.size(), weights.data(), bf16_weights.data());
    vector<int8_t> int8_weights(size_t(weights.size()));
    for (Index i = 0; i < weights.size(); ++i) int8_weights[size_t(i)] = int8_t(weights.data()[i]);

    Buffer gpu_indices = upload(indices.data(), indices.size() * Index(sizeof(float)));
    Buffer gpu_positional = upload(positional.data(), positional.size() * Index(sizeof(float)));
    Buffer gpu_scales = upload(scales.data(), scales.size() * Index(sizeof(float)));
    Buffer gpu_fp32_weights = upload(weights.data(), weights.size() * Index(sizeof(float)));
    Buffer gpu_bf16_weights = upload(bf16_weights.data(), weights.size() * Index(sizeof(uint16_t)));
    Buffer gpu_int8_weights = upload(int8_weights.data(), weights.size() * Index(sizeof(int8_t)));
    const TensorView device_indices(gpu_indices.data(), {batch, sequence_length}, Type::FP32, Device::CUDA);
    const TensorView device_positional(gpu_positional.data(), {sequence_length, embedding_dimension}, Type::FP32, Device::CUDA);
    const TensorView device_scales(gpu_scales.data(), {vocabulary_size}, Type::FP32, Device::CUDA);

    for (const Type weight_type : {Type::FP32, Type::BF16, Type::INT8})
    {
        const Buffer& weight_buffer = weight_type == Type::FP32 ? gpu_fp32_weights
                                    : weight_type == Type::BF16 ? gpu_bf16_weights : gpu_int8_weights;
        const TensorView device_weights(weight_buffer.data(), {vocabulary_size, embedding_dimension}, weight_type, Device::CUDA);
        for (const Type output_type : {Type::FP32, Type::BF16})
        {
            SCOPED_TRACE(format("weights={}, outputs={}", int(weight_type), int(output_type)));
            Buffer gpu_output(Device::CUDA);
            gpu_output.resize_bytes(expected.size() * type_bytes(output_type), Device::CUDA);
            TensorView output(gpu_output.data(), {batch, sequence_length, embedding_dimension}, output_type, Device::CUDA);
            embedding_lookup_forward(device_indices, device_weights, device_positional, output,
                                     1.0f, device_scales);

            MatrixR actual(tokens, embedding_dimension);
            if (output_type == Type::FP32)
            {
                device::copy_async(actual.data(), gpu_output.data(), actual.size() * Index(sizeof(float)),
                                   device::CopyKind::DeviceToHost);
                device::synchronize();
            }
            else
            {
                vector<uint16_t> host_output(size_t(actual.size()));
                device::copy_async(host_output.data(), gpu_output.data(), actual.size() * Index(sizeof(uint16_t)),
                                   device::CopyKind::DeviceToHost);
                device::synchronize();
                for (Index i = 0; i < actual.size(); ++i)
                    actual.data()[i] = bfloat16_to_float_host(host_output[size_t(i)]);
            }
            EXPECT_TRUE(actual.isApprox(expected, 0.0f));
        }
    }
}
