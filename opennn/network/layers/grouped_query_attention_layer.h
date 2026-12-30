// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/network/layers/layer.h"

namespace opennn
{

void rotary_build_tables(TensorView&, TensorView&, Index sequence_length, Index rotary_dim, float base);
void rotary_forward(const TensorView&, const TensorView&, const TensorView&,
                    TensorView&, Index head_dim, Index rotary_dim, Index position_offset);
void grouped_attention_forward(const TensorView& query, const TensorView& key, const TensorView& value,
                               TensorView& output, Index n_query_heads, Index n_kv_heads, Index head_dim,
                               bool causal, float scale, Index query_position_offset = 0,
                               float* decode_partials = nullptr, const int* position_device = nullptr);
void qk_norm_forward(const TensorView& input, const TensorView& weight, TensorView& output,
                     Index head_dim, float epsilon);

class GroupedQueryAttention final : public Layer
{
public:

    struct GraphCache;

    GroupedQueryAttention(const Shape& = Shape({0, 0}),
                          Index q_heads = 0, Index kv_heads = 0, Index head_dim = 0,
                          float rope_theta = 1000000.0f, float rms_epsilon = 1.0e-6f,
                          bool use_qk_norm = true,
                          const string& = "grouped_query_attention");

    ~GroupedQueryAttention() override;

    Shape get_output_shape() const override { return get_input_shape(); }

    Index get_sequence_length() const { return input_shape[0]; }
    Index get_hidden() const { return input_shape[1]; }
    Index get_q_heads() const { return q_heads; }
    Index get_kv_heads() const { return kv_heads; }
    Index get_head_dim() const { return head_dim; }
    bool  get_use_qk_norm() const { return use_qk_norm; }

    vector<TensorSpec> get_forward_specs(Index) const override;

    bool uses_compact_inference() const noexcept { return compact_inference; }

    // A one-token decode step that takes the past length from the device
    // position alone, so a CUDA graph captured at one position replays at any.
    bool decode_reads_device_length() const noexcept;

    void set(const Shape&, Index, Index, Index, float, float, bool new_use_qk_norm, const string&);
    bool accepts_input_rank(Index rank) const override { return is_one_of(rank, 2, 3); }
    bool uses_sequence_position() const noexcept override { return true; }

    void apply_input_shape(const Shape&) override;

    void read_JSON_body(const Json*) override;
    void write_JSON_body(Json&) const override;

    vector<ParameterSlot> parameter_slots() override;
    void on_parameters_linked() override;

    // Inference only: the projections are loaded, never trained, so every
    // initializer leaves them at zero and only sets the QK-norm weights to one.
    void set_parameters_random() override;
    void set_parameters_glorot() override { set_parameters_random(); }

    const Buffer* get_rope_tables() const noexcept { return rope_tables.get(); }

    // A compact BF16 session's KV cache holds the rows reserved for it
    // (ForwardPropagation::reserve_kv_cache); any other holds the whole context.
    bool grows_kv_cache(Type activations) const noexcept
    {
        return compact_inference && activations == Type::BF16 && weights_dtype == Type::BF16;
    }

    // Writes to `grown` a cache for `tokens` tokens that keeps the first
    // `preserved` of each half of `cache`. Its rows double from 256 up to the
    // context, so a growing session reallocates only a few times. False, with
    // `grown` untouched, when `cache` holds those rows already.
    bool grow_kv_cache(const Buffer& cache, Buffer& grown, Index tokens, Index preserved,
                       DeviceStream) const;

    void forward_propagate(ForwardPropagation&, size_t, ForwardPropagationMode) override;
    void back_propagate(ForwardPropagation&, BackPropagation&, size_t) const override;

private:

    friend class Qwen3;
    void enable_compact_inference() { compact_inference = true; }

    enum Forward : size_t
    {
        Input,
        Query,
        Key,
        Value,
        RotatedQuery,
        RotatedKey,
        AttentionOutput,
        FusedQkv,
        DecodePartials,
        SdpaLengths,
        Output
    };

    struct Pass;

    Index q_dim()  const { return q_heads  * head_dim; }
    Index kv_dim() const { return kv_heads * head_dim; }

    void prepare_rope_tables(Device);
    Pass prepare_pass(ForwardPropagation&, size_t layer);
    void prepare_qkv(Pass&, const TensorView& input, TensorView& rotated_query) const;

    Index q_heads         = 0;
    Index kv_heads        = 0;
    Index head_dim        = 0;
    float rope_theta      = 1000000.0f;
    float rms_epsilon     = 1.0e-6f;
    bool use_qk_norm      = true;

    TensorView q_proj, k_proj, v_proj, o_proj, q_norm, k_norm;
    TensorView q_scale, k_scale, v_scale, o_scale, qkv_scale;
    bool qkv_fused = false;
    bool compact_inference = false;

    shared_ptr<const Buffer> rope_tables;
    unique_ptr<GraphCache> graph_cache;
};

}
