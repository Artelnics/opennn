// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"

#include "opennn/core/tensor_types.h"
#include "opennn/network/layers/convolutional_layer.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/network/layers/embedding_layer.h"
#include "opennn/network/layers/grouped_query_attention_layer.h"
#include "opennn/network/layers/lstm_layer.h"
#include "opennn/network/layers/multihead_attention_layer.h"
#include "opennn/network/layers/normalization_layer_3d.h"
#include "opennn/network/layers/pooling_layer.h"
#include "opennn/network/layers/pooling_layer_3d.h"

using namespace opennn;

// How each layer's forward specs tell the planner to hold its slots, slot 1
// first: the kind of every slot, and the one slot a convolution with batch
// normalization lets a training pass recompute.

static constexpr ForwardSlotKind pooled = ForwardSlotKind::Pooled;
static constexpr ForwardSlotKind transient = ForwardSlotKind::Transient;
static constexpr ForwardSlotKind training_only = ForwardSlotKind::TrainingOnly;
static constexpr ForwardSlotKind inference_only = ForwardSlotKind::InferenceOnly;

static vector<ForwardSlotKind> kinds_of(const vector<TensorSpec>& specs)
{
    vector<ForwardSlotKind> kinds;
    for (const TensorSpec& spec : specs) kinds.push_back(spec.kind);
    return kinds;
}

static size_t flagged(span<const TensorSpec> specs)
{
    return size_t(ranges::count_if(specs, [](const TensorSpec& spec)
                                   { return spec.inference_elidable || spec.recomputable; }));
}

TEST(ForwardSlotSpecTest, BindingsTakeTheShapeAndTheTypeAndEqualityEveryField)
{
    const TensorSpec spec{Shape{2, 3}, Type::BF16, transient};
    const auto& [shape, dtype] = spec;
    EXPECT_EQ(shape, (Shape{2, 3}));
    EXPECT_EQ(dtype, Type::BF16);
    EXPECT_NE(spec, (TensorSpec{Shape{2, 3}, Type::BF16}));
    EXPECT_EQ(TensorSpec{}.kind, pooled);
}

// Without a gate ActivationView keeps the activation before dropout for the
// backward; with one it holds the up projection, which inference reads.
TEST(ForwardSlotSpecTest, DenseKeepsItsMasksForTraining)
{
    opennn::Dense dense(Shape{4}, Shape{8}, "Identity");
    const vector<TensorSpec> ungated = dense.get_forward_specs(3);
    EXPECT_EQ(kinds_of(ungated),
              (vector{pooled, training_only, training_only, training_only, training_only, training_only, pooled}));
    EXPECT_EQ(flagged(ungated), 0u);

    dense.set_gated(true);
    EXPECT_EQ(kinds_of(dense.get_forward_specs(3)),
              (vector{pooled, training_only, training_only, pooled, training_only, training_only, pooled}));
}

TEST(ForwardSlotSpecTest, SequenceLayersKeepTheirBackwardSlotsForTraining)
{
    const Embedding embedding(Shape{10, 4}, 8);
    EXPECT_EQ(kinds_of(embedding.get_forward_specs(2)), (vector{training_only, pooled}));

    const Normalization3d normalization(Shape{2, 4});
    EXPECT_EQ(kinds_of(normalization.get_forward_specs(2)), (vector{pooled, pooled, training_only, pooled}));

    const Pooling3d pooling(Shape{3, 4}, PoolingMethod::MaxPooling);
    EXPECT_EQ(kinds_of(pooling.get_forward_specs(2)), (vector{training_only, pooled}));
}

TEST(ForwardSlotSpecTest, AttentionHoldsItsScratchOnlyAroundItsOwnSteps)
{
    const MultiHeadAttention attention(Shape{4, 8}, 2);
    const vector<TensorSpec> specs = attention.get_forward_specs(2);
    EXPECT_EQ(kinds_of(specs),
              (vector{pooled, pooled, pooled, training_only, pooled, pooled, transient, transient,
                      training_only, pooled, pooled, training_only, training_only, pooled, pooled}));
    EXPECT_EQ(flagged(specs), 0u);

    // Every slot but the output, whether a batch stages its keys and values
    // or a single sequence writes them straight into the KV cache.
    const GroupedQueryAttention grouped({16, 32}, 4, 2, 8);
    vector<ForwardSlotKind> expected(9, transient);
    expected.push_back(pooled);
    for (const Index batch : {Index(1), Index(2)})
        EXPECT_EQ(kinds_of(grouped.get_forward_specs(batch)), expected);
}

// From 96 features the host runs an LSTM as GEMMs, which write the gates and
// the cell activation for the backward only; the per-sample kernels below
// write them in inference too.
TEST(ForwardSlotSpecTest, LstmKeepsItsGemmGatesForTraining)
{
    const LSTM gemm(Shape{3, 4}, Shape{96});
    EXPECT_EQ(kinds_of(gemm.get_forward_specs(2)),
              (vector{training_only, training_only, training_only, training_only, pooled, pooled,
                      training_only, pooled, pooled, pooled}));

    const LSTM per_sample(Shape{3, 4}, Shape{95});
    EXPECT_EQ(kinds_of(per_sample.get_forward_specs(2)), vector<ForwardSlotKind>(10, pooled));
}

TEST(ForwardSlotSpecTest, ConvolutionRecomputesItsConvolutionViewWithBatchNormalization)
{
    for (const bool batch_normalization : {false, true})
    {
        SCOPED_TRACE(batch_normalization ? "with batch normalization" : "without batch normalization");
        const Convolutional layer(Shape{6, 6, 4}, Shape{3, 3, 4, 8}, "ReLU", Shape{1, 1}, "Same",
                                  batch_normalization ? BatchNormalization::Yes : BatchNormalization::No);
        const vector<TensorSpec> specs = layer.get_forward_specs(2);
        ASSERT_EQ(specs.size(), size_t(6));
        EXPECT_EQ(kinds_of(specs), (vector{pooled, training_only, training_only, training_only, inference_only, pooled}));
        EXPECT_EQ(specs.front().recomputable, batch_normalization);
        EXPECT_EQ(flagged(span(specs).subspan(1)), 0u);
    }

    const Pooling pooling(Shape{4, 4, 2});
    EXPECT_EQ(kinds_of(pooling.get_forward_specs(2)), (vector{training_only, pooled}));
}
