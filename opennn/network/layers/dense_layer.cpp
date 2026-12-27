// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/network/layers/dense_layer.h"
#include "opennn/core/string_utilities.h"
#include "opennn/network/layers/layer_registry.h"

namespace opennn
{

Dense::Dense(const Shape& new_input_shape,
             const Shape& new_output_shape,
             const string& new_activation_function,
             BatchNormalization new_batch_normalization,
             const string& new_label)
    : Layer(LayerType::Dense)
{
    operators = {&combination, &batch_norm, &activation_operator, &dropout};

    set(new_input_shape,
        new_output_shape,
        new_activation_function,
        new_batch_normalization,
        new_label);
}

Shape Dense::get_output_shape() const
{
    if (input_shape.empty()) return {output_features};
    Shape output_shape = input_shape;
    output_shape.set_dimension(output_shape.get_rank() - 1, output_features);
    return output_shape;
}

vector<TensorSpec> Dense::get_forward_specs(Index batch_size) const
{
    const Shape full   = Shape{batch_size}.append(get_output_shape());
    const bool normalize = !gated && batch_norm.active();
    const Shape stats = normalize ? Shape{output_features} : Shape{};
    const Shape dropout_mask = dropout.active() ? full : Shape{};
    const Index rows = output_features > 0 ? full.size() / output_features : 0;
    const Shape drelu_mask = !gated && combination.emit_relu_mask
        ? Shape{rows, output_features / 8}
        : Shape{};

    const bool keep_pre_activation = gated || normalize
        || activation_needs_input(activation_operator.activation_function);

    return {
        {keep_pre_activation ? full  : Shape{}, compute_dtype},
        {stats, Type::FP32},
        {stats, Type::FP32},
        {gated || saves_pre_dropout_activation() ? full : Shape{}, compute_dtype},
        {drelu_mask,                             Type::INT8   },
        {dropout_mask,                           Type::INT8   },
        {full,                                  compute_dtype},
    };
}

bool Dense::saves_pre_dropout_activation() const
{

    return dropout.active()
        && !activation_needs_input(activation_operator.activation_function)
        && activation_operator.activation_function != ActivationFunction::ReLU;
}

vector<TensorSpec> Dense::get_backward_specs(Index batch_size) const
{
    if (!is_trainable) return {};

    vector<TensorSpec> specs = {{Shape{batch_size}.append(get_input_shape()), compute_dtype}};

    const size_t intermediates = gated ? 2
        : activation_needs_input(activation_operator.activation_function) ? 1 : 0;
    if (intermediates > 0)
        specs.insert(specs.end(), intermediates,
                     {Shape{batch_size}.append(get_output_shape()), compute_dtype});

    return specs;
}

void Dense::configure_operators()
{

    reset_drelu_fusion();
    combination.folds_input_delta_addend = false;

    if (gated)
    {
        throw_if(batch_norm.active(),
                 "Dense: gated (SwiGLU) mode cannot be combined with batch normalization.");
        throw_if(activation_operator.activation_function != ActivationFunction::Identity,
                 "Dense: gated (SwiGLU) mode has a fixed SiLU gate; set the activation to Identity.");

        operators = {&combination, &up_combination, &swiglu, &dropout};

        combination.set(get_input_features(), output_features, compute_dtype);
        up_combination.set(get_input_features(), output_features, compute_dtype);
        up_combination.use_bias = combination.use_bias;

        combination.fused_activation = ActivationFunction::Identity;

        combination.input_slots     = {Input};
        combination.output_slots    = {CombinationView};
        up_combination.input_slots  = {Input};
        up_combination.output_slots = {ActivationView};

        swiglu.input_slots  = {CombinationView, ActivationView};
        swiglu.output_slots = {Output};

        swiglu.output_delta_slots = {0};
        swiglu.input_delta_slots  = {2, 3};

        up_combination.output_delta_slots     = {3};
        up_combination.input_delta_slots      = {1};
        up_combination.accumulate_input_delta = false;

        combination.output_delta_slots     = {2};
        combination.input_delta_slots      = {1};
        combination.accumulate_input_delta = true;

        dropout.input_slots  = {Output};
        dropout.output_slots = {Output};
        dropout.mask_slot = DropoutMask;
        combination.relu_mask_slot = DreluMask;

        activation_operator.forward_fused = false;
        activation_operator.backward_fused = false;
        combination.fuse_relu_backward = false;
        activation_operator.saved_output_slot.reset();
        return;
    }

    operators = {&combination, &batch_norm, &activation_operator, &dropout};
    combination.accumulate_input_delta = false;
    combination.folds_input_delta_addend = true;

    const bool input_deriv = activation_needs_input(activation_operator.activation_function);

    throw_if(input_deriv && batch_norm.active(),
             "Dense: input-derivative activations (e.g. GELU) cannot be fused with "
             "batch normalization. Use a standalone Activation layer after the Dense.");

    combination.set(get_input_features(), output_features, compute_dtype);

    if (batch_norm.active())
        batch_norm.set(output_features, batch_norm.momentum);

    const bool keep_pre_activation = batch_norm.active() || input_deriv;
    combination.output_slots = keep_pre_activation ? vector<size_t>{CombinationView}
                                                   : vector<size_t>{Output};

    if (batch_norm.active())
    {
        batch_norm.input_slots  = {CombinationView};
        batch_norm.output_slots = {Output, BatchNormMean, BatchNormInverseVariance};
    }

    combination.input_delta_slots  = {1};
    combination.output_delta_slots = {0};
    activation_operator.input_delta_slots   = {1};
    activation_operator.output_delta_slots  = {0};

    if (input_deriv)
    {
        activation_operator.input_slots       = {CombinationView};
        activation_operator.output_slots      = {Output};
        activation_operator.input_delta_slots = {2};
        combination.output_delta_slots        = {2};
    }
    else
    {
        activation_operator.input_slots  = {Output};
        activation_operator.output_slots = {Output};
    }

    const bool fuse_relu = (activation_operator.activation_function == ActivationFunction::ReLU)
                           && !batch_norm.active();

    const bool fuse_gelu_tanh = (activation_operator.activation_function == ActivationFunction::GELUTanh)
                                && !batch_norm.active()
                                && output_features % 8 == 0
                                && get_compute_device() == Device::CUDA;

    static const bool fuse_single_output_enabled =
        env_flag_enabled("OPENNN_SINGLE_OUTPUT_ACTIVATION", true);

    const bool fuse_single_output = fuse_single_output_enabled
                                    && output_features == 1
                                    && !batch_norm.active()
                                    && !input_deriv
                                    && !saves_pre_dropout_activation()
                                    && activation_operator.activation_function != ActivationFunction::Softmax
                                    && activation_operator.activation_function != ActivationFunction::Identity;

    combination.fused_activation = fuse_relu          ? ActivationFunction::ReLU
                                 : fuse_gelu_tanh     ? ActivationFunction::GELUTanh
                                 : fuse_single_output ? activation_operator.activation_function
                                                      : ActivationFunction::Identity;

    if (fuse_gelu_tanh)
        combination.output_slots = {CombinationView, Output};

    activation_operator.forward_fused = fuse_relu || fuse_gelu_tanh || fuse_single_output;
    activation_operator.backward_fused = fuse_relu;
    combination.fuse_relu_backward = fuse_relu;

    dropout.input_slots  = {Output};
    dropout.output_slots = {Output};
    dropout.mask_slot = DropoutMask;
    combination.relu_mask_slot = DreluMask;

    activation_operator.saved_output_slot = saves_pre_dropout_activation()
        ? optional<size_t>{ActivationView}
        : nullopt;
}

void Dense::set_batch_normalization(bool enable)
{
    batch_norm.set_enabled(enable, output_features);
    configure_operators();
}

bool Dense::try_wire_drelu_fusion(Dense& producer, Index producer_layer)
{
    const bool producer_eligible = !producer.gated
        && !producer.batch_norm.active() && !producer.dropout.active()
        && producer.combination.use_bias && !producer.tied_source && producer.is_trainable
        && producer.activation_operator.activation_function == ActivationFunction::ReLU
        && producer.output_features > 0 && producer.output_features % 128 == 0;

    const bool consumer_eligible = !gated && !tied_source && is_trainable
        && !combination.accumulate_input_delta;

    if (!producer_eligible || !consumer_eligible) return false;

    producer.combination.emit_relu_mask = true;
    producer.activation_operator.backward_fused_by_consumer = true;
    combination.drelu_source = &producer.combination;
    combination.drelu_source_layer = producer_layer;
    drelu_producer = &producer;
    return true;
}

// A narrow BF16 ReLU layer that no consumer takes the derivative from writes
// its ReLU bitmask from the small-K kernel as it writes its output, and its
// own backward reads one bit a value instead of the 16-bit output.
bool Dense::try_own_relu_mask(Type training_type)
{
    const bool eligible = !gated && !batch_norm.active() && !dropout.active()
        && combination.use_bias && !tied_source && is_trainable
        && activation_operator.activation_function == ActivationFunction::ReLU
        && !activation_operator.backward_fused_by_consumer && !combination.emit_relu_mask
        && linear_writes_free_relu_mask(get_input_features(), output_features, training_type);

    if (!eligible) return false;

    combination.emit_relu_mask = true;
    combination.own_relu_mask = true;
    return true;
}

bool Dense::try_wire_single_output_relu_fusion(Dense& producer, Index producer_layer)
{
    const bool producer_eligible = !producer.gated
        && !producer.batch_norm.active() && !producer.dropout.active()
        && !producer.tied_source && producer.is_trainable
        && producer.activation_operator.activation_function == ActivationFunction::ReLU;

    const bool consumer_eligible = !gated && !tied_source && is_trainable
        && output_features == 1 && !combination.accumulate_input_delta
        && !combination.drelu_source;

    if (!producer_eligible || !consumer_eligible) return false;

    combination.fuse_input_relu = true;
    combination.input_relu_source_layer = producer_layer;
    combination.input_relu_source = &producer.combination;
    producer.activation_operator.backward_fused_by_consumer = true;
    return true;
}

bool Dense::fuses_with_producer(const Dense& producer, size_t producer_layer) const
{
    const ActivationFunction activation = activation_operator.activation_function;
    return combination.fuse_input_relu
        && combination.input_relu_source_layer == Index(producer_layer)
        && producer.combination.fused_activation == ActivationFunction::ReLU
        && !batch_norm.active() && !gated && !tied_source
        && activation != ActivationFunction::Softmax && !activation_needs_input(activation)
        && !combination.transposed_inference_active
        && (!producer.combination.transposed_inference_active
            || relu_head_reads_transposed_weights(producer.combination.weights.get_type()))
        && combination.weight_scale.empty() && producer.combination.weight_scale.empty();
}

Index Dense::producer_output_bytes(const Dense& producer, size_t producer_layer,
                                   const TensorSpec& producer_output) const
{
    const TensorView& weights = producer.combination.weights;
    if (!fuses_with_producer(producer, producer_layer) || weights.get_rank() != 2) return 0;

    // The verdict of the layout inference will hold the hidden weights in.
    const bool transposed = producer.combination.transposed_inference_active
        || (producer_output.dtype == Type::FP32 && fp32_inference_weights_transposed()
            && relu_head_reads_transposed_weights(Type::FP32));
    const Index inputs = weights.get_shape()[0];
    const Index hidden = weights.get_shape()[1];
    return hidden > 0 ? relu_head_remembered_scratch_bytes(producer_output.shape.size() / hidden, inputs, hidden,
                                                           producer_output.dtype, transposed)
                      : 0;
}

bool Dense::forward_propagate_with_producer(ForwardPropagation& forward_propagation, size_t layer,
                                            Dense& producer, size_t producer_layer)
{
    if (!fuses_with_producer(producer, producer_layer) || Index(layer) == forward_propagation.binary_logits_layer)
        return false;

    TensorView& hidden = producer.combination.get_output(forward_propagation, producer_layer);
    if (combination.get_input(forward_propagation, layer).get_data() != hidden.get_data()) return false;

    const auto in_turn = [&]
    {
        producer.forward_propagate(forward_propagation, producer_layer, ForwardPropagationMode::Inference);
        forward_propagate(forward_propagation, layer, ForwardPropagationMode::Inference);
    };

    // A hidden output planned with room only for the partials cannot take the
    // two layers in turn, so there is nothing to time the fused kernel against.
    const bool only_partials = forward_propagation.output_holds_only_scratch(Index(producer_layer));
    return relu_head_forward(producer.combination.get_input(forward_propagation, producer_layer),
                             producer.combination.weights, producer.combination.bias,
                             combination.weights, combination.bias, activation_operator.activation_function,
                             hidden, combination.get_output(forward_propagation, layer),
                             only_partials ? function<void()>{} : function<void()>(in_turn),
                             producer.combination.transposed_inference_active);
}

void Dense::reset_single_output_relu_fusion()
{
    combination.fuse_input_relu = false;
    combination.input_relu_source_layer = -1;
    combination.input_relu_source = nullptr;
    activation_operator.backward_fused_by_consumer = false;
}

void Dense::reset_drelu_fusion()
{
    if (drelu_producer)
    {
        drelu_producer->combination.emit_relu_mask = false;
        drelu_producer->activation_operator.backward_fused_by_consumer = false;
        drelu_producer = nullptr;
    }

    combination.emit_relu_mask = false;
    combination.own_relu_mask = false;
    combination.relu_mask_fusion_disabled = false;
    combination.drelu_source = nullptr;
    combination.drelu_source_layer = -1;
    activation_operator.backward_fused_by_consumer = false;
}

void Dense::set_gated(bool new_gated)
{
    gated = new_gated;
    configure_operators();
}

void Dense::set_tied_weight_source(const Layer* source)
{
    throw_if(source && (combination.use_bias || gated || batch_norm.active() || dropout.active()
                        || activation_operator.activation_function != ActivationFunction::Identity),
             "Dense::set_tied_weight_source: only a bias-free, non-gated, identity Dense can tie its weight.");
    tied_source = source;
    combination.tied_transposed = source != nullptr;
}

void Dense::set_tied_weight(const TiedWeight& tied_weight)
{
    throw_if(tied_weight.spec_index != 0 || tied_weight.source_spec_index != 0,
             "Dense::set_tied_weight: Dense only supports tying weight specification 0 to source specification 0.");
    set_tied_weight_source(tied_weight.source);
}

void Dense::set(const Shape& new_input_shape,
                const Shape& new_output_shape,
                const string& new_activation_function,
                BatchNormalization new_batch_normalization,
                const string& new_label)
{
    check_input_rank(new_input_shape);
    check_rank(new_output_shape, {1}, "Dense", "output");

    input_shape = new_input_shape;
    output_features = new_output_shape.empty() ? 0 : new_output_shape.back();

    batch_norm.set_enabled(new_batch_normalization == BatchNormalization::Yes, output_features);
    set_label(new_label);
    set_activation_function(new_activation_function);
}

void Dense::apply_input_shape(const Shape& new_input_shape)
{
    input_shape = new_input_shape;
    configure_operators();
}

void Dense::set_output_shape(const Shape& new_output_shape)
{
    output_features = new_output_shape.back();
    configure_operators();
}

void Dense::set_activation_function(const string& name)
{
    apply_activation(ActivationOperator::from_string(name));
}

void Dense::apply_activation(ActivationFunction function)
{
    // Softmax over a single output is constantly one.
    if (function == ActivationFunction::Softmax && get_outputs_number() == 1)
        function = ActivationFunction::Sigmoid;

    activation_operator.set_activation_function(function);
    configure_operators();
}

void Dense::set_momentum(float new_momentum)
{
    throw_if(new_momentum < 0.0f || new_momentum >= 1.0f,
             "Batch normalization momentum must be in [0,1).");

    batch_norm.momentum = new_momentum;
    if (batch_norm.active())
        batch_norm.set(output_features, batch_norm.momentum);
}

string Dense::write_expression(const vector<string>& input_names,
                               const vector<string>& output_names) const
{
    const vector<TensorView>& parameter_views = get_parameter_views();

    const size_t weight_slot = get_use_bias() ? 1 : 0;
    throw_if(parameter_views.size() <= weight_slot || !parameter_views[weight_slot].get_data()
             || (get_use_bias() && !parameter_views[0].get_data()),
             "Dense::write_expression: layer not configured.");

    throw_if(batch_norm.active(),
             "Dense::write_expression: batch normalization is not supported in the exported expression.");

    throw_if(gated,
             "Dense::write_expression: gated (SwiGLU) mode is not supported in the exported expression.");

    const Index inputs_number = get_inputs_number();
    const Index outputs_number = get_outputs_number();

    throw_if(ssize(input_names) != inputs_number || ssize(output_names) != outputs_number,
             "Dense::write_expression: names must match the layer dimensions.");

    const auto weights = parameter_views[weight_slot].as_matrix();
    throw_if(weights.rows() == 0 || weights.cols() == 0
             || inputs_number % weights.rows() != 0
             || outputs_number != (inputs_number / weights.rows()) * weights.cols(),
             "Dense::write_expression: incompatible parameter dimensions.");

    // Assemble affine rows separately from activation and assignment syntax.
    // Repeated leading dimensions share the same feature weights and biases.
    vector<vector<string>> terms(size_t(outputs_number), vector<string>{});
    for (Index output = 0; output < outputs_number; ++output)
        terms[output].push_back(get_use_bias()
            ? format("{:.10g}", parameter_views[0].as<float>()[output % weights.cols()]) : "0");

    for (Index input = 0; input < inputs_number; ++input)
    {
        const Index block = input / weights.rows();
        const Index feature = input % weights.rows();
        for (Index output = 0; output < weights.cols(); ++output)
            terms[block * weights.cols() + output].push_back(
                format("({:.10g}*{})", weights(feature, output), input_names[input]));
    }

    const string activation = ActivationOperator::to_string(get_activation_function());
    string expression;
    for (Index output = 0; output < outputs_number; ++output)
        expression += format("{} = {}( {} );\n", output_names[output], activation,
                             join_strings(terms[output], " + "));
    return expression;
}

void Dense::read_JSON_body(const Json* dense_layer_element)
{
    batch_norm.set_enabled(read_json_bool(dense_layer_element, "BatchNormalization"), output_features);

    set_use_bias(read_json_bool(dense_layer_element, "UseBias", get_use_bias()));

    if (dense_layer_element->has("Activation"))
        set_activation_function(read_json_string(dense_layer_element, "Activation"));

    set_gated(read_json_bool(dense_layer_element, "Gated", gated));

    set_transposed_inference(read_json_bool(dense_layer_element, "TransposedInference", get_transposed_inference()));
}

void Dense::write_JSON_body(Json& json) const
{
    json.set({
        {"BatchNormalization", batch_norm.active()},
        {"UseBias", combination.use_bias},
        {"Activation", ActivationOperator::to_string(get_activation_function())},
        {"Gated", gated},
        {"TransposedInference", combination.transposed_inference_preferred}
    });
}

}
