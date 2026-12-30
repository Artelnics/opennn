// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/network/layers/layer.h"
#include "opennn/network/layers/dropout.h"
#include "opennn/network/layers/linear_projection.h"

namespace opennn
{

enum class CausalMask { No, Yes };

void split_heads(const TensorView&, TensorView&);
void concatenate_heads(const TensorView&, TensorView&);

class MultiHeadAttention final : public Layer
{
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
        KeyHeadDelta
    };

public:

    MultiHeadAttention(const Shape& = Shape({0, 0}),
                       Index = 0,
                       const string& = {});

    MultiHeadAttention(const Shape&,
                       const Shape&,
                       Index = 0,
                       const string& = {});

    ~MultiHeadAttention() override;

    Shape get_input_shape() const noexcept override;
    Shape get_output_shape() const override { return get_input_shape(); }

    Index get_query_sequence_length() const noexcept { return query_sequence_length; }
    Index get_source_sequence_length() const noexcept { return source_sequence_length; }
    Index get_embedding_dimension() const noexcept { return embedding_dimension; }
    Index get_heads_number() const noexcept { return heads_number; }
    Index get_head_dimension() const noexcept { return head_dimension; }
    Index get_sources_number() const noexcept override { return cross_attention ? 2 : 1; }

    vector<ParameterSlot> parameter_slots() override;
    vector<LinearProjection*> get_projections() override;
    void set_parameters_random() override;
    void set_parameters_glorot() override;
    void set_parameters_pytorch() override;

    vector<TensorSpec> get_forward_specs(Index) const override;
    vector<TensorSpec> get_backward_specs(Index) const override;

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
    void back_propagate(ForwardPropagation&, BackPropagation&, size_t) const override;

    static constexpr size_t dropout_mask_slot = DropoutMask;
    bool has_active_dropout() const noexcept override { return dropout.active(); }
    float get_dropout_rate() const noexcept { return dropout.rate; }
    void set_dropout_rate(float new_dropout_rate) { dropout.set_rate(new_dropout_rate); }

    void set_zero_padded_queries(bool new_zero_padded_queries);

    // 192 kept the fused attention path off for every sequence the transformer
    // benchmark runs (max_tokens caps them at 128), so attention ran as three
    // kernels -- QK^T, a softmax pass, then PV -- while PyTorch's
    // TransformerEncoderLayer dispatches to fused scaled_dot_product_attention
    // by default.
    static constexpr Index default_sdpa_min_sequence_length = 192;

    void set_sdpa_auto(bool new_sdpa_auto);
    void set_sdpa_min_sequence_length(Index);

    static bool sdpa_supported(Type, Device);
    bool should_use_sdpa() const;

    void read_JSON_body(const Json*) override;
    void write_JSON_body(Json&) const override;

    struct SdpaBf16Pack
    {
        Index query_elements = 0;
        Index source_elements = 0;

        static Index slot_elements(Index elements)
        {
            return get_aligned_bytes(elements * Index(sizeof(bfloat16))) / Index(sizeof(bfloat16));
        }

        Index total_elements() const
        {
            return 2 * slot_elements(query_elements) + 2 * slot_elements(source_elements);
        }

        struct Pointers { bfloat16* query; bfloat16* key; bfloat16* value; bfloat16* output; };

        Pointers over(bfloat16* base) const
        {
            bfloat16* const key   = base + slot_elements(query_elements);
            bfloat16* const value = key  + slot_elements(source_elements);
            return {base, key, value, value + slot_elements(source_elements)};
        }
    };

    struct SDPACache;

private:

    // set() with the heads, mask and label the layer already has.
    void reconfigure(Index query_length, Index source_length, Index embedding)
    {
        set(query_length, source_length, embedding, heads_number,
            use_causal_mask ? CausalMask::Yes : CausalMask::No, label);
    }

    Index embedding_dimension = 0;
    Index heads_number = 0;
    Index head_dimension = 0;
    Index query_sequence_length = 0;
    Index source_sequence_length = 0;

    bool  sdpa_auto = true;
    Index sdpa_min_sequence_length = default_sdpa_min_sequence_length;
    bool  cross_attention = false;

    LinearProjection query_projection;
    LinearProjection key_projection;
    LinearProjection value_projection;
    LinearProjection output_projection;

    bool use_causal_mask = false;
    bool zero_padded_queries = false;
    Dropout dropout;

    Index source_projections_number() const noexcept { return cross_attention ? 2 : 3; }
    void bind_projection_pack(vector<TensorView>& slots) const;
    void project_source(const TensorView&, vector<TensorView>& slots, bool interleaved) const;

    Shape attention_scores_shape(Index batch_size, bool sdpa) const;

    // Both training and inference reserve sequence lengths exactly when SDPA
    // replaces the score matrix. Use that allocation for both passes.
    static bool planned_sdpa(const vector<TensorView>& slots) { return !slots[SdpaQueryLengths].empty(); }
    void attention_backward(ForwardPropagation&, BackPropagation&, size_t, bool sdpa) const;

    // The attention between the projections, on the layer's forward and
    // backward slots. `output` takes the heads, interleaved or not.
    void apply_unfused(vector<TensorView>& slots, const TensorView& source_input, TensorView& output,
                       bool is_training, bool interleaved, SequenceLengths) const;

    void apply_delta_without_sdpa(const vector<TensorView>& slots, vector<TensorView>& deltas,
                                  const TensorView& output_delta, const vector<Index>* valid_lengths) const;

#ifdef OPENNN_HAS_CUDA
    void trace_attention(const TensorView&, bool training, string_view route) const;
    static pair<SdpaBf16Pack::Pointers, SdpaBf16Pack::Pointers>
    prepare_sdpa(const vector<TensorView>& slots, span<const TensorView> deltas = {});

    bool apply_sdpa_forward(const vector<TensorView>& slots, bool is_training, const int* lengths);

    void apply_sdpa_backward(const vector<TensorView>& slots, vector<TensorView>& deltas, const int* lengths) const;

    unique_ptr<SDPACache> sdpa_cache;
    static constexpr uint64_t sdpa_dropout_seed = 0x9E3779B97F4A7C15ULL;
    uint64_t sdpa_dropout_offset = 0;
#endif
};

}
