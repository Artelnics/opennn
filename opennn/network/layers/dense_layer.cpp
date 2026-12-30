// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/network/layers/dense_layer.h"
#include "opennn/core/string_utilities.h"
#include "opennn/core/profiler.h"
#include "opennn/core/log.h"
#include "opennn/network/layers/layer_registry.h"
#include "opennn/network/network.h"
#ifdef OPENNN_HAS_CUDA
#include "opennn/core/cuda/kernel_activation.cuh"
#endif

namespace opennn
{

Dense::Dense(const Shape& new_input_shape,
             const Shape& new_output_shape,
             const string& new_activation_function,
             BatchNormalization new_batch_normalization,
             const string& new_label)
    : Layer(LayerType::Dense)
{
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
    const Shape full = Shape{batch_size}.append(get_output_shape());
    const bool product = gated || batch_norm.active() || activation_needs_input(activation_function);
    const TensorSpec stats = batch_norm.saved_statistic();
    const Shape dropout_mask = dropout.active() ? full : Shape{};
    const Index rows = output_features > 0 ? full.size() / output_features : 0;
    const Shape relu_mask = emit_relu_mask ? Shape{rows, output_features / 8} : Shape{};

    // With a gate, ActivationView holds the up projection, which inference
    // reads too; without one it keeps the activation from before dropout,
    // which, like the two masks, only the backward reads.
    const ForwardSlotKind activation_kind = gated ? ForwardSlotKind::Pooled : ForwardSlotKind::TrainingOnly;

    return {
        {product ? full : Shape{}, compute_dtype, batch_norm.active() ? ForwardSlotKind::TrainingOnly : ForwardSlotKind::Pooled},
        stats, stats,
        {gated || saves_pre_dropout_activation() ? full : Shape{}, compute_dtype, activation_kind},
        {relu_mask,                              Type::INT8, ForwardSlotKind::TrainingOnly},
        {dropout_mask,                           Type::INT8, ForwardSlotKind::TrainingOnly},
        {full,                                  compute_dtype},
    };
}

// The derivatives of Sigmoid, Tanh and a hidden Softmax are read from the
// output's value, which dropout then scales, so those layers keep the output
// from before it. The other activations read nothing, their input, or only
// the output's sign, which dropout keeps.
bool Dense::saves_pre_dropout_activation() const
{
    return dropout.active()
        && is_one_of(activation_function, ActivationFunction::Sigmoid, ActivationFunction::Tanh,
                     ActivationFunction::Softmax);
}

vector<TensorSpec> Dense::get_backward_specs(Index batch_size) const
{
    vector<TensorSpec> specs = {{Shape{batch_size}.append(get_input_shape()), compute_dtype}};

    // The gated mode's deltas of its two products.
    if (gated)
        specs.insert(specs.end(), 2, {Shape{batch_size}.append(get_output_shape()), compute_dtype});

    return specs;
}

vector<LinearProjection*> Dense::get_projections()
{
    if (gated) return {&combination, &up_combination};
    return {&combination};
}

vector<ParameterSlot> Dense::parameter_slots()
{
    auto slots = combination.parameter_slots();
    const auto extra = gated ? up_combination.parameter_slots() : batch_norm.parameter_slots();
    slots.insert(slots.end(), extra.begin(), extra.end());
    return slots;
}

void Dense::on_parameters_linked()
{
    batch_norm.invalidate_inference_cache();
}

void Dense::set_parameters_random()
{
    combination.set_parameters_random();
    if (gated) up_combination.set_parameters_random();
    if (batch_norm.active()) batch_norm.init_defaults();
}

void Dense::set_parameters_glorot()
{
    combination.set_parameters_glorot();
    if (gated) up_combination.set_parameters_glorot();
    if (batch_norm.active()) batch_norm.init_defaults();
}

void Dense::set_parameters_pytorch()
{
    combination.set_parameters_pytorch();
    if (gated) up_combination.set_parameters_pytorch();
    if (batch_norm.active()) batch_norm.init_defaults();
}

void Dense::configure_projection()
{
    mark_parameter_layout_changed();
    reset_relu_mask();
    // The one-output fusion wired at compile folds the producer's ReLU into
    // this layer's product, so it goes with a gate or another output count; a
    // new activation of this layer keeps it.
    if (gated || output_features != 1) relu_source_layer = -1;
    combination.set(get_input_features(), output_features, compute_dtype, weights_dtype);
    combination.fused_activation = ActivationFunction::Identity;

    if (gated)
    {
        throw_if(batch_norm.active(),
                 "Dense: gated (SwiGLU) mode cannot be combined with batch normalization.");
        throw_if(activation_function != ActivationFunction::Identity,
                 "Dense: gated (SwiGLU) mode requires Identity activation.");
        up_combination.set(get_input_features(), output_features, compute_dtype, weights_dtype);
        return;
    }

    const bool needs_input = activation_needs_input(activation_function);
    if (batch_norm.active())
    {
        throw_if(needs_input, "Dense: input-derivative activations cannot be combined with batch normalization.");
        batch_norm.set(output_features, batch_norm.momentum);
        return;
    }

    const bool fuse_gelu = activation_function == ActivationFunction::GELUTanh
        && output_features % 8 == 0 && get_compute_device() == Device::CUDA;
    const bool fuse_single = output_features == 1 && !needs_input
        && !saves_pre_dropout_activation() && activation_function != ActivationFunction::Softmax;
    if (activation_function == ActivationFunction::ReLU || fuse_gelu || fuse_single)
        combination.fused_activation = activation_function;
}

// The gated mode's activation, SwiGLU: output = SiLU(gate) * up.
static void swiglu_forward(const TensorView& gate, const TensorView& up, TensorView& output)
{
#ifdef OPENNN_HAS_CUDA
    if (gate.is_cuda())
        return output.dispatch([&]<typename T>()
        {
            swiglu_forward_cuda<T>(gate.size(), gate.as<T>(), up.as<T>(), output.as<T>());
        });
#endif
    const float* const g = gate.as<float>();
    const float* const u = up.as<float>();
    float* const o = output.as<float>();
    const Index n = gate.size();

    #pragma omp parallel for schedule(static) if(n >= 65536)
    for (Index i = 0; i < n; ++i)
        o[i] = silu_value(g[i]) * u[i];
}

static void swiglu_backward(const TensorView& output_delta, const TensorView& gate, const TensorView& up,
                            TensorView& gate_delta, TensorView& up_delta)
{
#ifdef OPENNN_HAS_CUDA
    if (output_delta.is_cuda())
        return output_delta.dispatch([&]<typename T>()
        {
            swiglu_backward_cuda<T>(output_delta.size(), output_delta.as<T>(), gate.as<T>(), up.as<T>(),
                                    gate_delta.as<T>(), up_delta.as<T>());
        });
#endif
    const float* const d = output_delta.as<float>();
    const float* const g = gate.as<float>();
    const float* const u = up.as<float>();
    float* const dg = gate_delta.as<float>();
    float* const du = up_delta.as<float>();
    const Index n = output_delta.size();

    #pragma omp parallel for schedule(static) if(n >= 65536)
    for (Index i = 0; i < n; ++i)
    {
        const float sigmoid = sigmoid_value(g[i]);
        du[i] = d[i] * (g[i] * sigmoid);
        dg[i] = d[i] * u[i] * sigmoid * (1.0f + g[i] * (1.0f - sigmoid));
    }
}

bool Dense::project(ForwardPropagation& fp, size_t layer, ForwardPropagationMode pass, TensorView& product)
{
    PROFILE_SCOPE("op:combination_fwd");
    const TensorView& input = fp.inputs[layer][Input];
    TensorView& output = fp.slots[layer][Output];
    auto& backward = fp.relu_backward_by_layer[layer];
    backward = ReluBackward::Pending;

    if (emit_relu_mask && !relu_mask_fusion_disabled && is_training(pass) && output.is_cuda()
        && !combination.transposed_inference_active)
    {
        TensorView& mask = fp.slots[layer][ReluMask];
        throw_if(mask.empty(), "Dense: fused ReLU mask slot was not planned.");
        try
        {
            combination.forward(input, product, &output, &mask);
            backward = ReluBackward::OwnMask;
            return true;
        }
        catch (const runtime_error& error)
        {
            static once_flag reported;
            call_once(reported, [&] {
                logging::warning() << "linear_forward: ReLU-mask epilogue unavailable ("
                                   << error.what() << "); ReLU backward runs unfused.\n";
            });
            relu_mask_fusion_disabled = true;
        }
    }

    return combination.forward(input, product, Index(layer) == fp.binary_logits_layer ? nullptr : &output);
}

void Dense::forward_propagate(ForwardPropagation& fp, size_t layer, ForwardPropagationMode pass)
{
    auto& slots = fp.slots[layer];
    TensorView& output = slots[Output];
    TensorView& product = Index(layer) == fp.binary_logits_layer ? fp.binary_logits
                        : slots[CombinationView].empty() ? output : slots[CombinationView];
    const bool activated = project(fp, layer, pass, product);

    if (gated)
    {
        {
            PROFILE_SCOPE("op:combination_fwd");
            up_combination.forward(fp.inputs[layer][Input], slots[ActivationView]);
        }
        swiglu_forward(product, slots[ActivationView], output);
    }
    else if (!activated)
    {
        if (batch_norm.active())
        {
            if (!is_training(pass) && !product.is_cuda()) batch_norm.key_inference_cache(fp, layer);
            batch_norm.forward(product, output, slots[BatchNormMean], slots[BatchNormInverseVariance],
                               is_training(pass), fp.get_conv_workspace_cap());
        }
        if (activation_function != ActivationFunction::Identity)
            activation_forward(batch_norm.active() ? output : product, output, activation_function);
    }

    if (is_training(pass) && dropout.active())
    {
        if (saves_pre_dropout_activation()) copy(output, slots[ActivationView]);
        dropout_forward(output, slots[DropoutMask], dropout.rate);
    }
}

// The ReLU fused into the forward product comes back here on CUDA: one sweep
// over the delta applies its derivative and reduces the bias gradient, so the
// weight-gradient product leaves the bias alone. It reads the layer's ReLU
// bitmask when the forward wrote one, else its output. A consumer that
// already applied the derivative leaves just the bias. Returns the bias
// gradient the product still has to reduce, empty when none.
const TensorView& Dense::fused_relu_backward(const ForwardPropagation& forward_propagation,
                                             size_t layer, TensorView& delta) const
{
    static const TensorView none;
    // A frozen layer reduces no bias gradient; given none, a sweep applies the derivative alone.
    const TensorView& bias_gradient = get_is_trainable() ? combination.bias_gradient : none;
    const ReluBackward state = forward_propagation.relu_backward_by_layer[layer];

    if (state == ReluBackward::AppliedWithBiasByConsumer) return none;
    if (state == ReluBackward::AppliedByConsumer) return bias_gradient;

    const auto& slots = forward_propagation.slots[layer];
    const TensorView* mask = state == ReluBackward::OwnMask ? &slots[ReluMask] : nullptr;
    if (relu_backward_bias_gradient(slots[Output], delta, bias_gradient, mask)) return none;
    activation_backward(slots[Output], delta, ActivationFunction::ReLU);
    return bias_gradient;
}

void Dense::back_propagate(ForwardPropagation& fp, BackPropagation& bp, size_t layer) const
{
    const auto& slots = fp.slots[layer];
    auto& gradients = bp.slots[layer];
    TensorView& delta = bp.output_deltas[layer];
    // A frozen layer whose inputs all come from outside the trainable range
    // has no backward slots: no layer reads its input delta.
    if (gradients.size() <= InputDelta) return;
    if (dropout.active()) dropout_backward(delta, slots[DropoutMask], dropout.rate);

    if (gated)
    {
        swiglu_backward(delta, slots[CombinationView], slots[ActivationView],
                        gradients[CombinationDelta], gradients[UpDelta]);
        {
            PROFILE_SCOPE("op:combination_bwd");
            up_combination.backward(gradients[UpDelta], fp.inputs[layer][Input], gradients[InputDelta],
                                    up_combination.bias_gradient, get_is_trainable());
        }
        return project_backward(fp, bp, layer, gradients[CombinationDelta], combination.bias_gradient);
    }

    // CUDA folds the ReLU derivative and bias reduction into the projection.
    if (delta.is_cuda() && combination.fused_activation == ActivationFunction::ReLU)
        return project_backward(fp, bp, layer, delta, fused_relu_backward(fp, layer, delta));

    if (!bp.logit_output_delta && activation_function != ActivationFunction::Identity)
    {
        const size_t derivative_source = activation_needs_input(activation_function) ? CombinationView
            : saves_pre_dropout_activation() ? ActivationView : Output;
        activation_backward(slots[derivative_source], delta, activation_function);
    }
    if (batch_norm.active())
        batch_norm.backward(slots[CombinationView], slots[Output], slots[BatchNormMean],
                            slots[BatchNormInverseVariance], delta, get_is_trainable(), fp.get_conv_workspace_cap());
    project_backward(fp, bp, layer, delta, combination.bias_gradient);
}

void Dense::project_backward(ForwardPropagation& fp, BackPropagation& bp, size_t layer, TensorView& delta,
                             const TensorView& bias_gradient) const
{
    PROFILE_SCOPE("op:combination_bwd");
    const auto& p = combination;
    throw_if(p.tied_transposed, "Dense: a tied projection is inference-only.");
    const TensorView& addend = bp.input_delta_addend(layer, 0);
    const Network* network = single_output_relu_fusion_wired() ? bp.get_network() : nullptr;
    const Dense* source = network ? relu_link_producer(network->get_layers()) : nullptr;
    // A producer frozen after compile keeps the range of the gradient that its
    // setup zeroed: its delta takes the derivative, its bias gradient nothing.
    const TensorView* source_bias_gradient =
        source && source->get_is_trainable() ? &source->combination.bias_gradient : nullptr;
    bool fused_input_relu = false;
    p.backward(delta, fp.inputs[layer][Input], bp.slots[layer][InputDelta], bias_gradient,
               get_is_trainable(), gated,
               {.addend = addend.empty() ? nullptr : &addend,
                .fused_input_relu = source ? &fused_input_relu : nullptr,
                .input_bias_gradient = source_bias_gradient});

    // A link that no longer holds leaves the producer its own derivative.
    if (single_output_relu_fusion_wired())
        fp.relu_backward_by_layer[size_t(relu_source_layer)] =
            !fused_input_relu ? ReluBackward::Pending
            : !source_bias_gradient || source_bias_gradient->empty() ? ReluBackward::AppliedByConsumer
            : ReluBackward::AppliedWithBiasByConsumer;
}

void Dense::set_batch_normalization(bool enable)
{
    batch_norm.set_enabled(enable, output_features);
    configure_projection();
}

// A narrow BF16 ReLU layer writes its ReLU bitmask from the small-K kernel as
// it writes its output, and its own backward reads one bit a value instead of
// the 16-bit output. A one-output layer wired after it takes the derivative
// instead and clears the mask.
void Dense::try_own_relu_mask(Type training_type)
{
    emit_relu_mask = plain_relu() && is_trainable && combination.use_bias
        && linear_writes_free_relu_mask(get_input_features(), output_features, training_type);
}

void Dense::try_wire_single_output_relu_fusion(Dense& producer, Index producer_layer)
{
    if (!producer.plain_relu() || !producer.is_trainable || gated || tied_source || !is_trainable
        || output_features != 1)
        return;

    relu_source_layer = producer_layer;
    producer.emit_relu_mask = false;
}

const Dense* Dense::relu_link_producer(const vector<unique_ptr<Layer>>& layers) const
{
    if (relu_source_layer < 0 || relu_source_layer >= ssize(layers)) return nullptr;
    const auto* producer = dynamic_cast<const Dense*>(layers[size_t(relu_source_layer)].get());
    return producer && relu_link_holds(*producer) ? producer : nullptr;
}

bool Dense::fuses_with_producer(const Dense& producer, size_t producer_layer) const
{
    return relu_source_layer == Index(producer_layer) && relu_link_holds(producer)
        && !batch_norm.active() && !gated && !tied_source
        && activation_function != ActivationFunction::Softmax && !activation_needs_input(activation_function)
        && !combination.transposed_inference_active
        && (!producer.combination.transposed_inference_active
            || relu_head_reads_transposed_weights(producer.combination.weights.get_type()))
        && combination.weight_scale.empty() && producer.combination.weight_scale.empty();
}

bool Dense::holds_transposed_for_inference(const LinearProjection& projection, bool head_producer) const
{
    const Type type = projection.weights_dtype;
    if (type == Type::INT8)
        return !projection.use_bias && projection.fused_activation == ActivationFunction::Identity;
    if (gated || (type == Type::FP32 && !fp32_inference_weights_transposed())) return false;
    // One fp32 output is the same bytes in either layout.
    return projection.transposed_inference_preferred
        || (type == Type::FP32 && projection.output_features > 1
            && (!head_producer || relu_head_reads_transposed_weights(Type::FP32)));
}

Index Dense::producer_output_bytes(const Dense& producer, size_t producer_layer,
                                   const TensorSpec& producer_output) const
{
    const TensorView& weights = producer.combination.weights;
    if (!fuses_with_producer(producer, producer_layer) || weights.get_rank() != 2) return 0;

    // The layout the hidden weights take once deployed for inference, which may come after this plan.
    const bool transposed = producer.combination.transposed_inference_active
        || producer.holds_transposed_for_inference(producer.combination, true);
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

    TensorView& hidden = forward_propagation.slots[producer_layer][Output];
    if (forward_propagation.inputs[layer][Input].get_data() != hidden.get_data()) return false;

    const auto in_turn = [&]
    {
        producer.forward_propagate(forward_propagation, producer_layer, ForwardPropagationMode::Inference);
        forward_propagate(forward_propagation, layer, ForwardPropagationMode::Inference);
    };

    // A hidden output planned with room only for the partials cannot take the
    // two layers in turn, so there is nothing to time the fused kernel against.
    const bool only_partials = forward_propagation.output_holds_only_scratch(Index(producer_layer));
    return relu_head_forward(forward_propagation.inputs[producer_layer][Input],
                             producer.combination.weights, producer.combination.bias,
                             combination.weights, combination.bias, activation_function,
                             hidden, forward_propagation.slots[layer][Output],
                             only_partials ? function<void()>{} : function<void()>(in_turn),
                             producer.combination.transposed_inference_active);
}

void Dense::reset_relu_fusions()
{
    reset_relu_mask();
    relu_source_layer = -1;
}

void Dense::reset_relu_mask()
{
    emit_relu_mask = false;
    relu_mask_fusion_disabled = false;
}

void Dense::set_gated(bool new_gated)
{
    gated = new_gated;
    configure_projection();
}

void Dense::set_tied_weight_source(const Layer* source)
{
    mark_parameter_layout_changed();
    throw_if(source && (combination.use_bias || gated || batch_norm.active() || dropout.active()
                        || activation_function != ActivationFunction::Identity),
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
    configure_projection();
}

void Dense::set_output_shape(const Shape& new_output_shape)
{
    output_features = new_output_shape.back();
    configure_projection();
}

void Dense::set_activation_function(const string& name)
{
    auto function = activation_function_from_string(name);
    // Softmax over a single output is constantly one.
    if (function == ActivationFunction::Softmax && get_outputs_number() == 1)
        function = ActivationFunction::Sigmoid;

    activation_function = function;
    configure_projection();
}

void Dense::set_momentum(float new_momentum)
{
    batch_norm.set(batch_norm.active() ? output_features : 0, new_momentum);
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

    const string activation = activation_function_to_string(get_activation_function());
    string expression;
    for (Index output = 0; output < outputs_number; ++output)
        expression += format("{} = {}( {} );\n", output_names[output], activation,
                             join_strings(terms[output], " + "));
    return expression;
}

void Dense::read_JSON_body(const Json* root)
{
    batch_norm.set_enabled(read_json_bool(root, "BatchNormalization"), output_features);
    set_use_bias(read_json_bool(root, "UseBias", get_use_bias()));
    gated = read_json_bool(root, "Gated", gated);
    set_transposed_inference(read_json_bool(root, "TransposedInference", get_transposed_inference()));
    if (!gated) batch_norm.from_JSON(root);
    dropout.from_JSON(root);

    if (root->has("Activation")) set_activation_function(read_json_string(root, "Activation"));
    else configure_projection();
}

void Dense::write_JSON_body(Json& json) const
{
    json.set({
        {"BatchNormalization", batch_norm.active()},
        {"UseBias", combination.use_bias},
        {"Activation", activation_function_to_string(get_activation_function())},
        {"Gated", gated},
        {"TransposedInference", combination.transposed_inference_preferred}
    });
    batch_norm.to_JSON(json);
    dropout.to_JSON(json);
}

}
