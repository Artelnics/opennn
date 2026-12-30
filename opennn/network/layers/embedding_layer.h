// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/network/layers/layer.h"
#include "opennn/network/layers/dropout.h"

namespace opennn
{

// Token ids are [batch, sequence] and the table is [vocabulary, dimension].
// Ids outside (0, vocabulary) give zero rows. Each looked-up row is multiplied
// by scale, then the row of its position is added unless the positional view
// is empty.
void embedding_lookup_forward(const TensorView& indices, const TensorView& weights,
                              const TensorView& positional_encoding, TensorView& output,
                              float scale, const TensorView& weight_scale = {});
// Per sequence, one past its last id inside (0, vocabulary): the prefix that
// attention and pooling treat as real tokens.
void compute_token_valid_lengths(const TensorView& indices, Index vocabulary_size, vector<Index>&);

class Embedding final : public Layer
{
public:

    Embedding(const Shape& = {0, 0},
              Index = 0,
              const string& = "embedding_layer");

    bool accepts_input_rank(Index rank) const override { return is_one_of(rank, 1); }
    bool allows_bf16_input_cast(size_t) const noexcept override { return false; }

    Shape get_input_shape() const noexcept override { return {sequence_length}; }

    void apply_input_shape(const Shape& new_input_shape) override
    {
        set(vocabulary_size, new_input_shape.dim_or_zero(0), embedding_dimension, label);
    }
    void set_output_shape(const Shape& shape) override
    {
        set(vocabulary_size, shape.dim_or_zero(0), shape.dim_or_zero(1), label);
    }
    Shape get_output_shape() const override;

    Index get_vocabulary_size() const { return vocabulary_size; }
    Index get_sequence_length() const { return sequence_length; }
    Index get_embedding_dimension() const { return embedding_dimension; }

    vector<ParameterSlot> parameter_slots() override;
    vector<TensorSpec> get_state_specs() const override;
    using Layer::link_states;
    void link_states(span<const TensorView>) override;
    void initialize_states() override;
    void set_parameters_random() override;
    void set_parameters_glorot() override;

    void forward_propagate(ForwardPropagation&, size_t, ForwardPropagationMode) override;
    void back_propagate(ForwardPropagation&, BackPropagation&, size_t) const override;

    vector<TensorSpec> get_forward_specs(Index) const override;
    vector<TensorSpec> get_backward_specs(Index) const override { return {}; }
    // The backward reads the ids, the output delta and the dropout mask; only
    // dropout writes into the delta.
    bool backward_uses_forward_output() const noexcept override { return false; }
    bool preserves_output_delta_during_backward() const noexcept override { return !dropout.active(); }

    void set(Index = 0,
             Index = 0,
             Index = 0,
             const string& = "embedding_layer");

    void set_scale_embedding(bool enabled) { scale_embedding = enabled; }

    // A learned table is a positional encoding, so removing the encoding
    // removes the table too.
    void set_add_positional_encoding(bool enabled)
    {
        mark_parameter_layout_changed();
        add_positional_encoding = enabled;
        positional_trainable    = positional_trainable && enabled;
    }

    void set_learned_positional(bool enabled)
    {
        mark_parameter_layout_changed();
        add_positional_encoding = enabled;
        positional_trainable    = enabled;
    }
    bool get_learned_positional() const { return positional_trainable; }

    // Attention tells padding from tokens only by the exported lengths, and
    // without them masks no key; average pooling then skips the zero steps.
    // Turning them off saves counting them where no later layer reads them.
    void set_export_valid_lengths(bool enabled) { export_valid_lengths = enabled; }
    bool get_export_valid_lengths() const { return export_valid_lengths; }
    void set_weights_follow_compute_dtype(bool enabled) { weights_follow_compute_dtype = enabled; }
    void set_dropout_rate(float rate) { dropout.set_rate(rate); }
    float get_dropout_rate() const noexcept { return dropout.rate; }
    bool has_active_dropout() const noexcept override { return dropout.active(); }

    void read_JSON_body(const Json*) override;
    void write_JSON_body(Json&) const override;

private:

    Index vocabulary_size = 0;
    Index sequence_length = 0;
    Index embedding_dimension = 0;

    bool scale_embedding = false;
    bool add_positional_encoding = false;
    bool positional_trainable = false;
    bool export_valid_lengths = true;
    bool weights_follow_compute_dtype = false;

    TensorView weights;
    TensorView weight_scale;
    TensorView positional_encoding;
    TensorView weight_gradient;
    TensorView positional_gradient;
    Dropout dropout;

    float get_scale() const { return scale_embedding ? std::sqrt(float(embedding_dimension)) : 1.0f; }
    void init_trainable_positional();

    enum Forward {Input, DropoutMask, Output};
public:
    static constexpr size_t dropout_mask_slot = DropoutMask;
};

}
