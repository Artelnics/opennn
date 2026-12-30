// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"

#include <random>

#include "opennn/core/configuration.h"
#include "opennn/core/device_backend.h"
#include "opennn/core/tensor_types.h"
#include "opennn/models/models.h"
#include "opennn/network/forward_propagation.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/network/layers/embedding_layer.h"
#include "opennn/network/layers/grouped_query_attention_layer.h"
#include "opennn/network/layers/pooling_layer_3d.h"
#include "opennn/network/network.h"

using namespace opennn;

// A pass whose sequence capacity is below the model length shortens what runs
// along the sequence: the internal slots of the layers that read it and the
// outputs of the layers that keep it. A pooled output, and the layers after the
// pooling, keep their widths even when one equals the sequence length or the
// capacity.
//
// A decoder keeps the sequence through every layer, so its compact plan
// shortens every slot along it. Its compact passes are compared with full ones
// by Qwen3NetworkTest (CompactLogitsEqualFullLastRowCpu and GpuBf16,
// ChunkedPrefillAndDecodeEqualFullPassCpu and GpuBf16,
// CompactPoolDependsOnBlockNotModelContext,
// CompactOutputWindowMatchesSelectedFullRowsCpu,
// KeyValueStagingSlotsExistOnlyForBatches,
// KvBucketsPreserveBothHalvesAndFailedGrowth, MultiTurnGrowingPrefillGpu,
// DecodeGraphSurvivesFiveSuffixPrefillsGpu), ForwardPropagationRetainedOutputsTest
// (SequenceCapacityDoesNotRequireCompactFinalOutput,
// OutputWindowMatchesFullForwardForEverySample,
// DecoderOnlyPlanUnchangedByRetainedField),
// Int8InferenceTest.Int8ChunkedPrefillAndDecodeEqualFullPassGpu,
// GroupedQueryAttentionTest (PrefillAfterDecodeRestartsCache,
// KvCacheIsIsolatedUntilExplicitlyShared), the CUDA ChatSessionTest sessions
// and PlanDumpTest.

static constexpr Index VOCABULARY = 11;
static constexpr Index SEQUENCE = 8;
static constexpr Index BATCH = 2;
static constexpr Index CLASSES = 3;

// Embedding, causal grouped-query attention, max pooling over the valid steps
// and two dense layers, with parameters drawn from a fixed seed.
static unique_ptr<Network> make_sequence_classifier(const Index width, const Index units)
{
    auto network = make_unique<Network>();
    network->add_layer(make_unique<Embedding>(Shape{VOCABULARY, SEQUENCE}, width, "embedding"));
    network->add_layer(make_unique<GroupedQueryAttention>(
        Shape{SEQUENCE, width}, 2, 1, 8, 1000000.0f, 1.0e-6f, true, "attention"));
    network->add_layer(make_unique<Pooling3d>(Shape{SEQUENCE, width}, PoolingMethod::MaxPooling, "pooling"));
    network->add_layer(make_unique<opennn::Dense>(Shape{width}, Shape{units}, "Tanh",
                                                  BatchNormalization::No, "hidden"));
    network->add_layer(make_unique<opennn::Dense>(Shape{units}, Shape{CLASSES}, "Identity",
                                                  BatchNormalization::No, "output"));
    network->compile();

    mt19937 generator(3);
    normal_distribution<float> distribution(0.0f, 0.5f);
    for (const auto& layer : network->get_layers())
        for (auto& view : layer->get_parameter_views())
            for (Index i = 0; i < view.size(); ++i)
                view.as<float>()[i] = distribution(generator);

    return network;
}

// Runs `length` tokens a sample through a pass of the given capacity, and the
// same tokens, padded with id 0 to the model length, through a full pass. The
// attention is causal and the pooling stops at the valid length, so the two
// agree.
static void expect_compact_matches_padded(const Index width, const Index units,
                                          const Index capacity, const Index length)
{
    SCOPED_TRACE(testing::Message() << "width " << width << ", units " << units
                                    << ", capacity " << capacity << ", length " << length);

    const unique_ptr<Network> network = make_sequence_classifier(width, units);

    vector<float> tokens(size_t(BATCH * length));
    MatrixR padded = MatrixR::Zero(BATCH, SEQUENCE);
    for (Index sample = 0; sample < BATCH; ++sample)
        for (Index step = 0; step < length; ++step)
        {
            const float token = float(1 + (3 * sample + 5 * step) % (VOCABULARY - 1));
            tokens[size_t(sample * length + step)] = token;
            padded(sample, step) = token;
        }

    const MatrixR expected = network->calculate_outputs(padded);

    InferenceShapePolicy policy;
    policy.sequence_capacity = capacity;
    ForwardPropagation compact(BATCH, network.get(), ForwardPropagationMode::Inference, policy);
    compact.set_active_sequence_length(length);

    ASSERT_EQ(compact.slots[1].back().get_shape(), (Shape{BATCH, length, width}));
    ASSERT_EQ(compact.slots[2].back().get_shape(), (Shape{BATCH, width}));
    ASSERT_EQ(compact.inputs[3][0].get_shape(), (Shape{BATCH, width}));
    ASSERT_EQ(compact.slots[3].back().get_shape(), (Shape{BATCH, units}));
    ASSERT_EQ(compact.inputs[4][0].get_shape(), (Shape{BATCH, units}));

    MatrixR outputs;
    network->calculate_outputs({TensorView(tokens.data(), {BATCH, length})}, compact, outputs);

    ASSERT_EQ(outputs.rows(), BATCH);
    ASSERT_EQ(outputs.cols(), CLASSES);
    EXPECT_GT(expected.cwiseAbs().maxCoeff(), 1.0e-2f);
    EXPECT_LT((outputs - expected).cwiseAbs().maxCoeff(), 1.0e-4f);
}

// Pooled features as many as the sequence steps, dense units as many, and
// both as many as the capacity at a shorter length.
static void expect_widths_kept()
{
    expect_compact_matches_padded(SEQUENCE, 5, 4, 4);
    expect_compact_matches_padded(12, SEQUENCE, 4, 4);
    expect_compact_matches_padded(4, 4, 4, 3);
}

TEST(CompactSequenceShapeTest, WidthsEqualToTheSequenceOrTheCapacityKeepTheirShapesCpu)
{
    Configuration::instance().set(Device::CPU, Type::FP32);
    expect_widths_kept();
}

TEST(CompactSequenceShapeTest, WidthsEqualToTheSequenceOrTheCapacityKeepTheirShapesGpu)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";

    // The two passes multiply matrices of different heights, and cuBLAS may
    // take a TF32 kernel for one of them and an IEEE one for the other.
    const bool tf32 = device::allow_tf32();
    const ScopeExit restore_configuration([tf32]
    {
        device::set_allow_tf32(tf32);
        Configuration::instance().set(Device::CPU, Type::FP32);
    });

    device::set_allow_tf32(false);
    Configuration::instance().set(Device::CUDA, Type::FP32);
    expect_widths_kept();
}

// The pooling leaves the classifier's output without a sequence axis, so a
// final output capacity is refused even when the output width, CLASSES, equals
// the sequence capacity.
static void expect_final_output_capacity_refused()
{
    const auto network = make_sequence_classifier(4, 4);

    InferenceShapePolicy policy;
    policy.sequence_capacity = CLASSES;
    EXPECT_NO_THROW(ForwardPropagation(BATCH, network.get(), ForwardPropagationMode::Inference, policy));

    policy.final_output_capacity = 1;
    EXPECT_THROW(ForwardPropagation(BATCH, network.get(), ForwardPropagationMode::Inference, policy), runtime_error);
}

TEST(CompactSequenceShapeTest, PooledOutputRefusesAFinalOutputCapacityCpu)
{
    Configuration::instance().set(Device::CPU, Type::FP32);
    expect_final_output_capacity_refused();
}

TEST(CompactSequenceShapeTest, PooledOutputRefusesAFinalOutputCapacityGpu)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    const ScopeExit restore_configuration([] { Configuration::instance().set(Device::CPU, Type::FP32); });

    Configuration::instance().set(Device::CUDA, Type::FP32);
    expect_final_output_capacity_refused();
}

// Qwen3 keeps the sequence through every layer: each slot along it shortens to
// the capacity, the last output to the final capacity, and every other slot
// keeps the shape of a full pass.
static void expect_decoder_slots_follow_capacity()
{
    const Index context = 16;
    const Index capacity = 4;
    Qwen3 network(context, 50, 32, 2, 4, 2, 8, 64);

    InferenceShapePolicy policy;
    policy.sequence_capacity = capacity;
    policy.final_output_capacity = 1;

    const ForwardPropagation full(1, &network, ForwardPropagationMode::Inference);
    const ForwardPropagation compact(1, &network, ForwardPropagationMode::Inference, policy);

    const size_t last_layer = network.get_layers().size() - 1;
    ASSERT_EQ(compact.slots.size(), full.slots.size());

    for (size_t i = 0; i < full.slots.size(); ++i)
    {
        ASSERT_EQ(compact.slots[i].size(), full.slots[i].size());

        for (size_t j = 0; j < full.slots[i].size(); ++j)
        {
            Shape expected = full.slots[i][j].get_shape();
            if (expected.get_rank() >= 2 && expected[1] == context)
                expected.set_dimension(1, i == last_layer && j + 1 == full.slots[i].size() ? 1 : capacity);
            EXPECT_EQ(compact.slots[i][j].get_shape(), expected) << "layer " << i << ", slot " << j;
        }
    }
}

TEST(CompactSequenceShapeTest, DecoderSlotsAlongTheSequenceFollowTheCapacityCpu)
{
    Configuration::instance().set(Device::CPU, Type::FP32);
    expect_decoder_slots_follow_capacity();
}

TEST(CompactSequenceShapeTest, DecoderSlotsAlongTheSequenceFollowTheCapacityGpu)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    const ScopeExit restore_configuration([] { Configuration::instance().set(Device::CPU, Type::FP32); });

    for (const Type type : {Type::FP32, Type::BF16})
    {
        if (type == Type::BF16 && device::cuda_compute_capability() < 80) continue;
        SCOPED_TRACE(type == Type::BF16 ? "BF16" : "FP32");
        Configuration::instance().set(Device::CUDA, type);
        expect_decoder_slots_follow_capacity();
    }
}
