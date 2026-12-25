// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/network/layers/layer.h"
#include "opennn/network/operators/attention_operator.h"
#include "opennn/network/operators/combination_operator.h"
#include "opennn/network/operators/multihead_projection_operator.h"

namespace opennn
{

class MultiHeadAttention final : public Layer
{
public:

    MultiHeadAttention(const Shape& = Shape({0, 0}),
                       Index = 0,
                       const string& = {});

    MultiHeadAttention(const Shape&,
                       const Shape&,
                       Index = 0,
                       const string& = {});

    Shape get_input_shape() const noexcept override;
    Shape get_output_shape() const override { return get_input_shape(); }

    Index get_query_sequence_length() const noexcept { return query_sequence_length; }
    Index get_source_sequence_length() const noexcept { return source_sequence_length; }
    Index get_embedding_dimension() const noexcept { return embedding_dimension; }
    Index get_heads_number() const noexcept { return heads_number; }
    Index get_head_dimension() const noexcept
    {
        return (heads_number == 0) ? 0 : Index(embedding_dimension / heads_number);
    }
    Index get_sources_number() const noexcept override { return cross_attention ? 2 : 1; }
    vector<TensorSpec> get_forward_specs(Index) const override;
    vector<TensorSpec> get_backward_specs(Index) const override;

    ForwardSlotKind get_forward_slot_kind(size_t slot) const override
    {
        if (slot == TransposeScratch || slot == SdpaQkvPack)
            return ForwardSlotKind::Transient;
        if (slot == AttentionWeightsDropped
            || slot == SdpaStats
            || slot == SdpaDropoutState
            || slot == DropoutMask)
            return ForwardSlotKind::TrainingOnly;
        return ForwardSlotKind::Pooled;
    }
    bool backward_uses_forward_output() const noexcept override { return false; }
    bool preserves_output_delta_during_backward() const noexcept override { return true; }
    bool folds_input_delta_addend(size_t input) const noexcept override
    {
        return input == 0 || (cross_attention && input == 1);
    }

    void set(Index = 0,
             Index = 0,
             Index = 0,
             Index = 0,
             CausalMask = CausalMask::No,
             const string& = "multihead_attention_layer");

    bool accepts_input_rank(Index rank) const override { return is_one_of(rank, 2); }

    void apply_input_shape(const Shape&) override;
    void on_compute_dtype_changed() override;

    void forward_propagate(ForwardPropagation&, size_t, ForwardPropagationMode) override;

    void set_dropout_rate(float new_dropout_rate) { attention.dropout.set_rate(new_dropout_rate); }

    void set_zero_padded_queries(bool new_zero_padded_queries);

    // 192 kept the fused attention path off for every sequence the transformer
    // benchmark runs (max_tokens caps them at 128), so attention ran as three
    // kernels -- QK^T, a softmax pass, then PV -- while PyTorch's
    // TransformerEncoderLayer dispatches to fused scaled_dot_product_attention
    // by default. OPENNN_SDPA_MIN_SEQUENCE overrides it so the threshold is
    // measurable rather than assumed.
    static const Index default_sdpa_min_sequence_length;

    void set_sdpa_auto(bool new_sdpa_auto);
    void set_sdpa_min_sequence_length(Index);

    bool should_use_sdpa() const;

    void apply_sdpa_choice();

    void read_JSON_body(const Json*) override;
    void write_JSON_body(Json&) const override;

private:

    // set() with the heads, mask and label the layer already has.
    void reconfigure(Index query_length, Index source_length, Index embedding)
    {
        set(query_length, source_length, embedding, heads_number,
            attention.use_causal_mask ? CausalMask::Yes : CausalMask::No, label);
    }

    Index embedding_dimension = 0;
    Index heads_number = 0;
    Index query_sequence_length = 0;
    Index source_sequence_length = 0;

    bool  sdpa_auto = true;
    Index sdpa_min_sequence_length = default_sdpa_min_sequence_length;
    bool  cross_attention = false;

    MultiHeadProjectionOperator query_projection;
    MultiHeadProjectionOperator key_projection;
    MultiHeadProjectionOperator value_projection;
    CombinationOperator         output_projection;
    AttentionOperator           attention;

    // The projections that read the same input -- value, key and, in
    // self-attention, query -- land side by side in one block, so that one
    // launch can write all of them when the heads stay interleaved; the Value,
    // Key and Query slots view into it. 0 when the block is not planned.
    // Whether the one launch beats the projections in turn is timed per shape.
    Index packed_projections_number() const noexcept;
    void bind_projection_pack(ForwardPropagation&, size_t) const;
    bool project_packed(ForwardPropagation&, size_t) const;
    bool packing_pays(ForwardPropagation&, size_t, const function<void()>& project_separately) const;

    enum Forward {Input, Query, Key, AttentionWeights, AttentionWeightsDropped,
                  ConcatenatedAttentionOutputs, Value, TransposeScratch, SdpaQkvPack,
                  SdpaStats, SdpaQueryLengths, SdpaSourceLengths, SdpaDropoutState,
                  DropoutMask, ProjectionPack, Output};
    enum Backward {
        OutputDelta,
        InputQueryDelta,
        InputSourceDelta,
        AttentionWeightDelta,
        ValueHeadDelta,
        ConcatenatedOutputDelta,
        QueryHeadDelta,
        KeyHeadDelta,
        SdpaOutputGradBF16,
        SdpaQueryGradBF16,
        SdpaKeyGradBF16,
        SdpaValueGradBF16,
        SdpaQueryRematBF16,
        SdpaKeyRematBF16,
        SdpaValueRematBF16,
        SdpaOutputRematBF16
    };
};

}
