// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"

#include <cmath>
#include <utility>

#include "opennn/core/configuration.h"
#include "opennn/core/device_backend.h"
#include "opennn/core/json.h"
#include "opennn/core/random_utilities.h"
#include "opennn/core/tensor_types.h"
#include "opennn/network/layers/embedding_layer.h"
#include "opennn/network/layers/multihead_attention_layer.h"
#include "opennn/network/layers/pooling_layer_3d.h"
#include "opennn/network/network.h"

using namespace opennn;

// Padding is told from tokens by the lengths the Embedding exports: one past
// the last id inside the table. An id 0 before that point, at the front of a
// sequence or inside it, is a token like any other. Attention masks the keys
// at or past the length on every path and device, and an empty sample attends
// to nothing. Only without lengths does average pooling look at its input, and
// then it skips the steps whose every feature is within PADDING_EPSILON of zero.

static constexpr Index vocabulary = 6;
static constexpr Index sequence = 4;
static constexpr Index width = 4;

static float table_value(Index token, Index feature)
{
    return token == 0 ? 0.0f : std::sin(float(token * width + feature));
}

static Index valid_length(const MatrixR& ids, Index sample)
{
    Index length = ids.cols();
    while (length > 0 && ids(sample, length - 1) == 0.0f) --length;
    return length;
}

// The Embedding rows from table_value, then identity projections and zero
// biases for the attention after it.
static void set_identity_parameters(Network& network)
{
    MatrixMap table = network.get_layer(0)->get_parameter_views()[0].as_matrix();
    for (Index token = 0; token < vocabulary; ++token)
        for (Index feature = 0; feature < width; ++feature)
            table(token, feature) = table_value(token, feature);

    vector<TensorView>& projections = network.get_layer(1)->get_parameter_views();
    for (size_t projection = 0; projection < 4; ++projection)
    {
        projections[2 * projection].as_vector().setZero();
        projections[2 * projection + 1].as_matrix().setIdentity();
    }
}

// An Embedding without positional term or scale, then one head of attention,
// over sequences of the given length and with set_identity_parameters.
static unique_ptr<Network> make_identity_attention(CausalMask mask, Index length = sequence)
{
    auto network = make_unique<Network>();
    network->add_layer(make_unique<Embedding>(Shape{vocabulary, length}, width, "embedding"));
    auto attention = make_unique<MultiHeadAttention>(Shape{length, width}, 1);
    attention->set(length, length, width, 1, mask, "attention");
    network->add_layer(std::move(attention));
    network->compile();
    set_identity_parameters(*network);
    return network;
}

static Json& embedding_body(Json& network_document)
{
    return network_document["Network"]["Layers"]["Items"].as_array().front()["Embedding"];
}

// make_identity_attention saved with ExportValidLengths false and loaded back.
// Without ValidLengthsMaskAttention the file is one of a version whose
// attention masked the keys of zero rows itself.
static unique_ptr<Network> reload_without_lengths(bool keep_marker)
{
    const unique_ptr<Network> saved = make_identity_attention(CausalMask::No);
    static_cast<Embedding&>(*saved->get_layer(0)).set_export_valid_lengths(false);

    Json document;
    saved->to_JSON(document);
    if (!keep_marker)
        erase_if(embedding_body(document).as_object(),
                 [](const auto& field) { return field.first == "ValidLengthsMaskAttention"; });

    auto loaded = make_unique<Network>();
    loaded->from_JSON(document);
    set_identity_parameters(*loaded);
    return loaded;
}

// How far the outputs of two sequences that end in a pad id are, at their
// tokens, from those of the same tokens without the pad.
static float trailing_padding_effect(Network& network)
{
    MatrixR padded(2, sequence);
    padded << 1, 2, 3, 0,
              5, 4, 1, 0;
    const MatrixR unpadded = padded.leftCols(sequence - 1);

    const MatrixR reference = make_identity_attention(CausalMask::No, sequence - 1)->calculate_outputs(unpadded);
    const MatrixR outputs = network.calculate_outputs(padded);
    return (outputs.leftCols(reference.cols()) - reference).cwiseAbs().maxCoeff();
}

// The outputs of make_identity_attention: each query mixes the embedded rows
// of the keys before its sample's length, and with the mask only those up to
// itself. A query with no key left gives zero.
static MatrixR expected_outputs(const MatrixR& ids, CausalMask mask)
{
    const float scale = 1.0f / std::sqrt(float(width));
    MatrixR outputs = MatrixR::Zero(ids.rows(), sequence * width);

    for (Index sample = 0; sample < ids.rows(); ++sample)
    {
        const auto row = [&](Index position, Index feature)
        {
            return table_value(Index(ids(sample, position)), feature);
        };
        const Index length = valid_length(ids, sample);

        for (Index query = 0; query < sequence; ++query)
        {
            const Index keys = mask == CausalMask::Yes ? min(length, query + 1) : length;

            vector<float> weights(size_t(keys), 0.0f);
            float total = 0.0f;
            for (Index key = 0; key < keys; ++key)
            {
                float score = 0.0f;
                for (Index feature = 0; feature < width; ++feature)
                    score += row(query, feature) * row(key, feature);
                weights[size_t(key)] = std::exp(scale * score);
                total += weights[size_t(key)];
            }

            for (Index key = 0; key < keys; ++key)
                for (Index feature = 0; feature < width; ++feature)
                    outputs(sample, query * width + feature) += weights[size_t(key)] / total * row(key, feature);
        }
    }

    return outputs;
}

TEST(PaddingRuleTest, EmbeddingExportsLengthsUnlessToldNot)
{
    EXPECT_TRUE(Embedding(Shape{vocabulary, sequence}, width).get_export_valid_lengths());
}

// A file without ValidLengthsMaskAttention exports lengths whatever its
// ExportValidLengths says, so attention masks the padding a sequence ends with.
TEST(PaddingRuleTest, EmbeddingFilesWithoutTheMarkerExportLengths)
{
    const unique_ptr<Network> network = reload_without_lengths(false);

    EXPECT_TRUE(static_cast<const Embedding&>(*network->get_layer(0)).get_export_valid_lengths());
    EXPECT_LT(trailing_padding_effect(*network), 1.0e-5f);
}

// A file written with the marker keeps an explicit false, and its attention
// then masks no key.
TEST(PaddingRuleTest, EmbeddingFilesWithTheMarkerKeepAnExplicitFalse)
{
    const unique_ptr<Network> network = reload_without_lengths(true);

    EXPECT_FALSE(static_cast<const Embedding&>(*network->get_layer(0)).get_export_valid_lengths());
    EXPECT_GT(trailing_padding_effect(*network), 1.0e-2f);

    Json document;
    network->to_JSON(document);
    EXPECT_FALSE(read_json_bool(&embedding_body(document), "ExportValidLengths", true));
    EXPECT_TRUE(read_json_bool(&embedding_body(document), "ValidLengthsMaskAttention"));
}

// Sample 0 has an interior pad id and sample 1 a leading one; both end in a
// pad, so both are 3 tokens long. Without an empty sample the non-causal batch
// takes the CPU prefix path, with one it takes the masked path; the causal
// batches take the masked path too.
TEST(PaddingRuleTest, CpuAttentionCountsPadIdsBeforeTheLastToken)
{
    MatrixR prefixes(2, sequence);
    prefixes << 1, 0, 2, 0,
                0, 1, 2, 0;

    MatrixR with_empty(3, sequence);
    with_empty << 1, 0, 2, 0,
                  0, 1, 2, 0,
                  0, 0, 0, 0;

    for (const CausalMask mask : {CausalMask::No, CausalMask::Yes})
    {
        const unique_ptr<Network> network = make_identity_attention(mask);

        for (const MatrixR* ids : {&prefixes, &with_empty})
        {
            const MatrixR outputs = network->calculate_outputs(*ids);
            const MatrixR expected = expected_outputs(*ids, mask);

            ASSERT_EQ(outputs.rows(), expected.rows());
            ASSERT_EQ(outputs.cols(), expected.cols());
            EXPECT_LT((outputs - expected).cwiseAbs().maxCoeff(), 1.0e-5f)
                << (mask == CausalMask::Yes ? "causal" : "not causal") << ", " << ids->rows() << " samples";
        }
    }
}

TEST(PaddingRuleTest, CpuAveragePoolingWithoutLengthsSkipsZeroStepsAnywhere)
{
    constexpr Index steps = 5, features = 2;
    constexpr float below = PADDING_EPSILON / 2.0f, above = 4.0f * PADDING_EPSILON;

    Tensor3 inputs(2, steps, features);
    inputs.setValues({{{1, 2}, {0, 0}, {3, 4}, {below, -below}, {5, -6}},
                      {{0, 0}, {0, above}, {2, 2}, {0, 0}, {0, 0}}});

    Network network;
    network.add_layer(make_unique<Pooling3d>(Shape{steps, features}, PoolingMethod::AveragePooling, "average"));
    network.compile();

    const MatrixR outputs = network.calculate_outputs(inputs);

    EXPECT_NEAR(outputs(0, 0), 3.0f, 1.0e-6f);
    EXPECT_NEAR(outputs(0, 1), 0.0f, 1.0e-6f);
    EXPECT_NEAR(outputs(1, 0), 1.0f, 1.0e-6f);
    EXPECT_NEAR(outputs(1, 1), (above + 2.0f) / 2.0f, 1.0e-6f);
}

#ifdef OPENNN_HAS_CUDA

static float relative_difference(const MatrixR& reference, const MatrixR& other)
{
    const float max_abs_diff = (reference - other).array().abs().maxCoeff();
    return max_abs_diff / max(1.0f, reference.array().abs().maxCoeff());
}

// With random weights the CPU, the unfused CUDA kernels and fused attention
// agree on interior and leading pad ids and on a sample of padding alone.
// Fused attention stages fp32 through bf16, which sets its tolerance.
TEST(PaddingRuleTest, AttentionAgreesAcrossDevicesAndPaths)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";

    constexpr Index length = 8, model_width = 16, heads = 2, tokens = 10;

    MatrixR ids(4, length);
    ids << 3, 0, 5, 7, 0, 2, 0, 0,
           0, 0, 4, 9, 1, 0, 0, 0,
           6, 8, 2, 4, 1, 3, 5, 7,
           0, 0, 0, 0, 0, 0, 0, 0;

    for (const CausalMask mask : {CausalMask::No, CausalMask::Yes})
    {
        const auto make_network = [&](bool fused)
        {
            auto network = make_unique<Network>();
            auto embedding = make_unique<Embedding>(Shape{tokens, length}, model_width, "embedding");
            embedding->set_add_positional_encoding(true);
            network->add_layer(std::move(embedding));

            auto attention = make_unique<MultiHeadAttention>(Shape{length, model_width}, heads);
            attention->set(length, length, model_width, heads, mask, "attention");
            attention->set_sdpa_auto(fused);
            attention->set_sdpa_min_sequence_length(1);
            network->add_layer(std::move(attention));
            network->compile();
            return network;
        };

        Configuration::instance().set(Device::CPU, Type::FP32);
        set_seed(11);
        const unique_ptr<Network> cpu = make_network(false);
        cpu->set_parameters_random();
        const VectorR parameters = cpu->get_parameters_map();
        const MatrixR cpu_outputs = cpu->calculate_outputs(ids);

        for (const bool fused : {false, true})
        {
            if (fused && !MultiHeadAttention::sdpa_supported(Type::FP32, Device::CUDA)) continue;

            Configuration::instance().set(Device::CUDA, Type::FP32);
            const unique_ptr<Network> gpu = make_network(fused);
            ASSERT_EQ(static_cast<const MultiHeadAttention*>(gpu->get_layer(1).get())->should_use_sdpa(), fused);
            gpu->set_parameters(parameters);
            const MatrixR gpu_outputs = gpu->calculate_outputs(ids);

            ASSERT_EQ(cpu_outputs.size(), gpu_outputs.size());
            EXPECT_LT(relative_difference(cpu_outputs, gpu_outputs), fused ? 2.0e-2f : 1.0e-3f)
                << (mask == CausalMask::Yes ? "causal" : "not causal") << (fused ? ", fused" : ", unfused");
        }
    }
}

// Average pooling agrees across devices on the lengths an Embedding exports,
// pad ids inside included, and on the zero steps it finds without them.
TEST(PaddingRuleTest, AveragePoolingAgreesAcrossDevices)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";

    MatrixR ids(3, sequence);
    ids << 1, 0, 2, 0,
           0, 0, 3, 5,
           0, 0, 0, 0;

    constexpr float below = PADDING_EPSILON / 2.0f;
    Tensor3 steps(2, sequence, width);
    steps.setValues({{{1, 2, 3, 4}, {0, 0, 0, 0}, {below, 0, 0, -below}, {4, 3, 2, 1}},
                     {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}}});

    VectorR table;
    const auto pooled = [&](Device device)
    {
        Configuration::instance().set(device, Type::FP32);

        Network embedded;
        embedded.add_layer(make_unique<Embedding>(Shape{vocabulary, sequence}, width, "embedding"));
        embedded.add_layer(make_unique<Pooling3d>(Shape{sequence, width}, PoolingMethod::AveragePooling, "average"));
        embedded.compile();
        if (table.size() == 0)
        {
            set_seed(5);
            embedded.set_parameters_random();
            table = embedded.get_parameters_map();
        }
        else
            embedded.set_parameters(table);

        Network scanned;
        scanned.add_layer(make_unique<Pooling3d>(Shape{sequence, width}, PoolingMethod::AveragePooling, "average"));
        scanned.compile();

        return pair{embedded.calculate_outputs(ids), scanned.calculate_outputs(steps)};
    };

    const auto [cpu_embedded, cpu_scanned] = pooled(Device::CPU);
    const auto [gpu_embedded, gpu_scanned] = pooled(Device::CUDA);

    EXPECT_LT(relative_difference(cpu_embedded, gpu_embedded), 1.0e-5f);
    EXPECT_LT(relative_difference(cpu_scanned, gpu_scanned), 1.0e-6f);
    EXPECT_NEAR(cpu_scanned(0, 0), 2.5f, 1.0e-6f);
    EXPECT_EQ(cpu_scanned.row(1).cwiseAbs().maxCoeff(), 0.0f);
}

#endif
