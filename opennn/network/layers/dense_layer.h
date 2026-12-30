// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/network/layers/layer.h"
#include "opennn/network/layers/batch_norm.h"
#include "opennn/network/layers/linear_projection.h"
#include "opennn/network/layers/dropout.h"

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

    const ActivationFunction& get_activation_function() const { return activation_function; }
    ActivationFunction get_output_activation() const override { return activation_function; }

    float get_dropout_rate() const noexcept { return dropout.rate; }
    bool has_active_dropout() const noexcept override { return dropout.active(); }
    const LinearProjection& get_projection() const noexcept { return combination; }
    vector<LinearProjection*> get_projections() override;
    bool get_batch_normalization() const { return batch_norm.active(); }
    // Whether the forward can also write this layer's logits, before its
    // Sigmoid (ForwardPropagation::enable_binary_logits): one Sigmoid output
    // computed straight from the stored weights.
    bool exposes_binary_logits() const noexcept
    {
        return output_features == 1 && activation_function == ActivationFunction::Sigmoid && !gated
            && !batch_norm.active() && !tied_source && !combination.transposed_inference_preferred
            && !dropout.active();
    }

    vector<TensorSpec> get_forward_specs(Index) const override;
    vector<TensorSpec> get_backward_specs(Index) const override;
    bool backward_uses_forward_output() const noexcept override
    {
        return activation_function != ActivationFunction::Identity
            && !activation_needs_input(activation_function) && !saves_pre_dropout_activation();
    }
    bool preserves_output_delta_during_backward() const noexcept override
    {
        return !gated && !batch_norm.active() && !dropout.active() && activation_function == ActivationFunction::Identity;
    }
    bool folds_input_delta_addend(size_t input) const noexcept override
    {
        return input == 0 && !gated && !tied_source;
    }

    void set(const Shape& = {},
             const Shape& = {},
             const string& = "Tanh",
             BatchNormalization = BatchNormalization::No,
             const string& = "dense_layer");

    bool accepts_input_rank(Index rank) const override { return is_one_of(rank, 1, 2); }

    void apply_input_shape(const Shape&) override;
    void set_output_shape(const Shape&) override;
    void on_compute_dtype_changed() override { configure_projection(); }

    void set_activation_function(const string&);
    void set_batch_normalization(bool enable);

    void set_use_bias(bool use_bias)
    {
        mark_parameter_layout_changed();
        combination.use_bias = up_combination.use_bias = use_bias;
    }
    bool get_use_bias() const { return combination.use_bias; }

    void set_gated(bool new_gated);
    bool get_gated() const { return gated; }

    void set_transposed_inference(bool v) { combination.transposed_inference_preferred = v; }
    bool get_transposed_inference() const { return combination.transposed_inference_preferred; }
    // Whether inference holds one of this layer's projections transposed,
    // [outputs, inputs]:
    // - INT8, with neither a bias nor a fused activation, gate and up alike;
    // - in a non-gated layer, one configured for it;
    // - in a non-gated layer, fp32 with more than one output, unless a
    //   one-output layer computes through this one (head_producer) and its
    //   fused kernels cannot read that layout.
    // fp32 is held so only where the device prefers it (fp32_inference_weights_transposed).
    bool holds_transposed_for_inference(const LinearProjection& projection, bool head_producer) const;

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
            configure_projection();
    }
    void set_momentum(float);

    void try_own_relu_mask(Type training_type);

    void try_wire_single_output_relu_fusion(Dense& producer, Index producer_layer);
    Index get_relu_source_layer() const noexcept { return relu_source_layer; }
    bool single_output_relu_fusion_wired() const noexcept { return relu_source_layer >= 0; }
    // Whether producer is still the plain ReLU layer the link was wired for: a
    // setter on it after compile may have changed that.
    bool relu_link_holds(const Dense& producer) const noexcept
    {
        return single_output_relu_fusion_wired() && producer.plain_relu();
    }
    // The wired producer among the network's layers, while the link holds.
    const Dense* relu_link_producer(const vector<unique_ptr<Layer>>& layers) const;
    // Inference of this one-output layer and the ReLU layer wired before it as
    // one kernel that never stores the ReLU layer's output, which the caller
    // must not need, when that pays. false leaves the two layers to run in turn.
    bool forward_propagate_with_producer(ForwardPropagation&, size_t layer, Dense& producer, size_t producer_layer);
    // The bytes producer's output then needs, when an earlier timing found
    // computing through it faster: the partials only; 0 otherwise.
    Index producer_output_bytes(const Dense& producer, size_t producer_layer,
                                const TensorSpec& producer_output) const;
    // Undoes both ReLU fusions before the network wires them again.
    void reset_relu_fusions();

    void read_JSON_body(const Json*) override;
    void write_JSON_body(Json&) const override;
    vector<ParameterSlot> parameter_slots() override;
    vector<TensorSpec> get_state_specs() const override { return batch_norm.state_specs(); }
    void initialize_states() override { batch_norm.initialize_states(); }
    using Layer::link_states;
    void link_states(span<const TensorView> views) override { batch_norm.link_states(views); }
    void on_parameters_linked() override;
    void read_state(const Json* root) override { batch_norm.load_state_from_JSON(root); }
    void set_parameters_random() override;
    void set_parameters_glorot() override;
    void forward_propagate(ForwardPropagation&, size_t, ForwardPropagationMode) override;
    void back_propagate(ForwardPropagation&, BackPropagation&, size_t) const override;
    void set_parameters_pytorch() override;

    string write_expression(const vector<string>&,
                            const vector<string>&) const override;

private:

    // A ReLU layer with nothing between its product and the ReLU, as the ReLU
    // fusions need; they are wired for a trainable one and stay once it is frozen.
    bool plain_relu() const noexcept
    {
        return !gated && !batch_norm.active() && !dropout.active() && !tied_source
            && activation_function == ActivationFunction::ReLU;
    }

    Index output_features = 0;

    bool gated = false;

    const Layer* tied_source = nullptr;

    LinearProjection combination;
    LinearProjection up_combination;
    ActivationFunction activation_function = ActivationFunction::Identity;
    BatchNorm batch_norm;
    Dropout dropout;

    bool emit_relu_mask = false;
    bool relu_mask_fusion_disabled = false;
    // The ReLU layer whose derivative this one-output layer applies in its own
    // backward, as wired at compile; -1 when none.
    Index relu_source_layer = -1;

    enum Backward {OutputDelta, InputDelta, CombinationDelta, UpDelta};
    enum Forward
    {
        Input,
        CombinationView,
        BatchNormMean,
        BatchNormInverseVariance,
        ActivationView,
        ReluMask,
        DropoutMask,
        Output
    };

    void configure_projection();
    void reset_relu_mask();
    // True when the projection also wrote the activated output.
    bool project(ForwardPropagation&, size_t, ForwardPropagationMode, TensorView&);
    const TensorView& fused_relu_backward(const ForwardPropagation&, size_t, TensorView&) const;
    void project_backward(ForwardPropagation&, BackPropagation&, size_t, TensorView& delta,
                          const TensorView& bias_gradient) const;
    bool saves_pre_dropout_activation() const;
    // Whether, by both layers' settings, this layer computes through producer's ReLU output.
    bool fuses_with_producer(const Dense& producer, size_t producer_layer) const;
public:
    static constexpr size_t dropout_mask_slot = DropoutMask;
};

}
