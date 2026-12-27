// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/network/layers/layer.h"
#include "opennn/network/operators/activation_operator.h"
#include "opennn/network/operators/batch_norm_operator.h"
#include "opennn/network/operators/combination_operator.h"
#include "opennn/network/operators/dropout_operator.h"
#include "opennn/network/operators/swiglu_operator.h"

namespace opennn
{

class Dense final : public Layer
{
public:

    Dense(const Shape& = {},
          const Shape& = {},
          const string& = "Tanh",
          BatchNormalization = BatchNormalization::No,
          const string& = "dense_layer");

    Shape get_output_shape() const override;

    Index get_input_features() const { return input_shape.empty() ? 0 : input_shape.back(); }

    const ActivationFunction& get_activation_function() const { return activation_operator.activation_function; }
    ActivationFunction get_output_activation() const override { return activation_operator.activation_function; }

    bool get_batch_normalization() const { return batch_norm.active(); }

    vector<TensorSpec> get_forward_specs(Index) const override;
    vector<TensorSpec> get_backward_specs(Index) const override;
    bool backward_uses_forward_output() const noexcept override { return gated || batch_norm.active() || activation_operator.activation_function != ActivationFunction::Identity; }
    bool preserves_output_delta_during_backward() const noexcept override { return !backward_uses_forward_output() && !dropout.active(); }
    bool folds_input_delta_addend(size_t input) const noexcept override
    {
        return input == 0 && combination.folds_input_delta_addend && !gated && !tied_source
            && !combination.accumulate_input_delta && !combination.drelu_source;
    }

    ForwardSlotKind get_forward_slot_kind(size_t slot) const override
    {
        if ((!gated && slot == ActivationView)
            || slot == DreluMask
            || slot == DropoutMask)
            return ForwardSlotKind::TrainingOnly;
        return ForwardSlotKind::Pooled;
    }

    void set(const Shape& = {},
             const Shape& = {},
             const string& = "Tanh",
             BatchNormalization = BatchNormalization::No,
             const string& = "dense_layer");

    bool accepts_input_rank(Index rank) const override { return is_one_of(rank, 1, 2); }

    void apply_input_shape(const Shape&) override;
    void set_output_shape(const Shape&) override;
    void on_compute_dtype_changed() override { configure_operators(); }

    void set_activation_function(const string&);
    void set_batch_normalization(bool enable);

    void set_use_bias(bool use_bias) { combination.use_bias = use_bias; up_combination.use_bias = use_bias; }
    bool get_use_bias() const { return combination.use_bias; }

    void set_gated(bool new_gated);
    bool get_gated() const { return gated; }

    void set_transposed_inference(bool v) { combination.transposed_inference_preferred = v; }
    bool get_transposed_inference() const { return combination.transposed_inference_preferred; }

    void set_tied_weight_source(const Layer*);
    void set_tied_weight(const TiedWeight&) override;
    TiedWeight get_tied_weight() const override
    {
        return tied_source ? TiedWeight{tied_source, 0, 0} : TiedWeight{};
    }
    void set_dropout_rate(float new_rate)
    {
        const bool was_active = dropout.active();
        dropout.set_rate(new_rate);
        if (was_active != dropout.active())
            configure_operators();
    }
    void set_momentum(float);

    bool try_wire_drelu_fusion(Dense& producer, Index producer_layer);
    bool try_own_relu_mask(Type training_type);

    bool try_wire_single_output_relu_fusion(Dense& producer, Index producer_layer);
    // Inference of this one-output layer and the ReLU layer wired before it as
    // one kernel that never stores the ReLU layer's output, which the caller
    // must not need, when that pays. false leaves the two layers to run in turn.
    bool forward_propagate_with_producer(ForwardPropagation&, size_t layer, Dense& producer, size_t producer_layer);
    // The bytes producer's output then needs, when an earlier timing found
    // computing through it faster: the partials only; 0 otherwise.
    Index producer_output_bytes(const Dense& producer, size_t producer_layer,
                                const TensorSpec& producer_output) const;
    void reset_single_output_relu_fusion();
    bool single_output_relu_fusion_wired() const { return combination.fuse_input_relu; }
    void reset_drelu_fusion();
    bool drelu_fusion_wired() const { return combination.drelu_source != nullptr; }

    Dense* drelu_producer = nullptr;

    void read_JSON_body(const Json*) override;
    void write_JSON_body(Json&) const override;
    // The activation operator has read the JSON's activation by now, as it is, so the
    // single-output mapping set_activation_function makes has to be applied again.
    void on_loaded() override { apply_activation(get_activation_function()); }

    string write_expression(const vector<string>&,
                            const vector<string>&) const override;

private:

    void apply_activation(ActivationFunction);

    Index output_features = 0;

    bool gated = false;

    const Layer* tied_source = nullptr;

    CombinationOperator combination;
    CombinationOperator up_combination;
    SwiGLUOperator      swiglu;
    ActivationOperator  activation_operator;
    BatchNormalizationOperator   batch_norm;
    DropoutOperator     dropout;

    enum Forward
    {
        Input,
        CombinationView,
        BatchNormMean,
        BatchNormInverseVariance,
        ActivationView,
        DreluMask,
        DropoutMask,
        Output
    };

    void configure_operators();
    bool saves_pre_dropout_activation() const;
    // Whether, by both layers' settings, this layer computes through producer's ReLU output.
    bool fuses_with_producer(const Dense& producer, size_t producer_layer) const;
};

}
