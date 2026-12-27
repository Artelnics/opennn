// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/network/operators/combination_operator.h"
#include "opennn/core/device_backend.h"
#include "opennn/core/random_utilities.h"
#include "opennn/core/tensor_operations.h"
#include "opennn/network/forward_propagation.h"
#include "opennn/network/back_propagation.h"
#include "opennn/core/profiler.h"

namespace opennn
{

void CombinationOperator::set(Index new_input_features, Index new_output_features, Type new_compute_dtype)
{
    input_features  = new_input_features;
    output_features = new_output_features;
    compute_dtype   = new_compute_dtype;
}

vector<Operator::ParameterSlot> CombinationOperator::parameter_slots()
{
    return {
        {.parameter = &bias, .gradient = &bias_gradient,
         .spec = {{output_features}, compute_dtype}, .present = use_bias},
        {.parameter = &weights, .gradient = &weight_gradient,
         .spec = {{input_features, output_features}, weights_dtype},
         .quantization = {output_features, 1}, .scale = &weight_scale},
    };
}

void CombinationOperator::set_parameters_random()
{
    if (!owns_initializable_weights()) return;
    set_random_uniform(weights.as_vector());
    if (!bias.empty()) bias.setZero();
}

void CombinationOperator::set_parameters_glorot()
{
    if (!owns_initializable_weights()) return;
    const float limit = glorot_limit(input_features, output_features);
    set_random_uniform(weights.as_vector(), -limit, limit);
    if (!bias.empty()) bias.setZero();
}

void CombinationOperator::set_parameters_pytorch()
{

    if (!owns_initializable_weights()) return;
    const float limit = pytorch_limit(input_features);
    set_random_uniform(weights.as_vector(), -limit, limit);
    if (!bias.empty()) set_random_uniform(bias.as_vector(), -limit, limit);
}

// The bias and a fused ReLU, as one epilogue of the product.
static LinearEpilogue bias_relu_epilogue(bool bias, bool relu)
{
    if (bias) return relu ? LinearEpilogue::ReluBias : LinearEpilogue::Bias;
    return relu ? LinearEpilogue::Relu : LinearEpilogue::Default;
}

void CombinationOperator::forward_propagate(ForwardPropagation& forward_propagation, size_t layer, ForwardPropagationMode pass)
{
    PROFILE_SCOPE("op:combination_fwd");
    const TensorView& input = get_input(forward_propagation, layer);
    TensorView& output = get_output(forward_propagation, layer);

    if (Index(layer) == forward_propagation.binary_logits_layer)
    {
        TensorView& logits = forward_propagation.binary_logits;
        linear_forward(input, weights, bias, logits, bias_relu_epilogue(use_bias, false), nullptr, weight_scale);
        if (fused_activation == ActivationFunction::Sigmoid)
            activation_forward(logits, output, ActivationFunction::Sigmoid);
        else
            copy(logits, output);
        return;
    }

    if (tied_transposed)
        return linear_forward_transposed(input, weights, output, weight_scale);

    if (transposed_inference_active)
        return forward_transposed_weights(forward_propagation, layer);

    if (fused_activation == ActivationFunction::GELUTanh
        && output_slots.size() > 1
        && output.is_cuda())
    {
        TensorView& activated = forward_propagation.slots[layer][output_slots[1]];
        return linear_forward(input, weights, bias, activated, LinearEpilogue::GeluAuxBias, &output, weight_scale);
    }

    if (forward_with_relu_mask(forward_propagation, layer, pass))
        return;

    const bool relu = fused_activation == ActivationFunction::ReLU;

    if (output_features == 1 && fused_activation != ActivationFunction::Identity)
        return linear_forward(input, weights, bias, output, bias_relu_epilogue(use_bias, false),
                              nullptr, weight_scale, fused_activation);

    linear_forward(input, weights, bias, output, bias_relu_epilogue(use_bias, relu), nullptr, weight_scale);
}

// Inference holds these weights transposed (Network::activate_transposed_inference_weights);
// the bias and the fused activation are applied as on the stored layout.
void CombinationOperator::forward_transposed_weights(ForwardPropagation& forward_propagation, size_t layer) const
{
    TensorView& output = get_output(forward_propagation, layer);
    const TensorView transposed(weights.get_data(), {output_features, input_features},
                                weights.get_type(), weights.get_device());
    const bool relu = fused_activation == ActivationFunction::ReLU;

    linear_forward_transposed(get_input(forward_propagation, layer), transposed, output, weight_scale,
                              use_bias ? bias : TensorView{}, bias_relu_epilogue(use_bias, relu));

    if (fused_activation == ActivationFunction::GELUTanh && output_slots.size() > 1)
        activation_forward(output, forward_propagation.slots[layer][output_slots[1]],
                           ActivationFunction::GELUTanh);
    else if (fused_activation != ActivationFunction::Identity && !relu)
        activation_forward(output, fused_activation);
}

// A training pass on CUDA writes the ReLU bitmask from the product's epilogue,
// so the backward reads one bit per element. Returns false when the layer
// does not emit the mask or the epilogue is unavailable; the caller then
// runs the plain product.
bool CombinationOperator::forward_with_relu_mask(ForwardPropagation& forward_propagation, size_t layer,
                                                 ForwardPropagationMode pass)
{
    if (!emit_relu_mask) return false;

    uint8_t& relu_mask_fused = forward_propagation.drelu_fused_by_layer[layer];
    relu_mask_fused = 0;

    TensorView& output = get_output(forward_propagation, layer);
    if (fused_activation != ActivationFunction::ReLU || relu_mask_fusion_disabled
        || !is_training(pass) || !output.is_cuda() || !(output.is_fp32() || output.is_bf16()))
        return false;

    try
    {
        throw_if(!relu_mask_slot,
                 "CombinationOperator: fused ReLU mask slot was not planned.");
        TensorView& relu_mask = forward_propagation.slots[layer][*relu_mask_slot];
        throw_if(relu_mask.empty(),
                 "CombinationOperator: fused ReLU mask slot was not planned.");
        linear_forward(get_input(forward_propagation, layer), weights, bias, output,
                       LinearEpilogue::ReluAuxBias, &relu_mask, weight_scale);
        relu_mask_fused = own_relu_mask ? relu_mask_for_own_backward : 1;
        return true;
    }
    catch (const runtime_error& error)
    {
        static once_flag reported;
        call_once(reported, [&]{
            logging::warning() << "linear_forward: ReLU-mask epilogue unavailable ("
                 << error.what() << "); ReLU backward runs unfused.\n"; });
        relu_mask_fusion_disabled = true;
    }
    return false;
}

// The ReLU fused into the forward product comes back here on CUDA: one sweep
// over the delta applies its derivative and reduces the bias gradient, so the
// weight-gradient product leaves the bias alone. It reads the layer's ReLU
// bitmask when the forward wrote one, else its output. A consumer that
// already applied the derivative leaves just the bias. Returns the bias
// gradient the product still has to reduce, empty when none.
const TensorView& CombinationOperator::apply_own_relu_backward(ForwardPropagation& forward_propagation,
                                                               size_t layer,
                                                               TensorView& output_delta) const
{
    static const TensorView no_bias_gradient;
    const uint8_t consumer_fused = layer < forward_propagation.drelu_fused_by_layer.size()
        ? forward_propagation.drelu_fused_by_layer[layer] : uint8_t{0};
    const bool own_mask = consumer_fused == relu_mask_for_own_backward;
    const bool relu_pending = fuse_relu_backward && output_delta.is_cuda()
        && (consumer_fused == 0 || own_mask);
    const TensorView& output = get_output(forward_propagation, layer);
    const bool bias_reduced = consumer_fused == relu_and_bias_fused_by_consumer
        || (relu_pending && own_mask
            && relu_mask_backward_bias_gradient(forward_propagation.slots[layer][*relu_mask_slot],
                                                output_delta, bias_gradient))
        || (relu_pending && relu_backward_bias_gradient(output, output_delta, bias_gradient));
    if (relu_pending && !bias_reduced)
        activation_backward(output, output_delta, ActivationFunction::ReLU);
    return bias_reduced ? no_bias_gradient : bias_gradient;
}

void CombinationOperator::back_propagate(ForwardPropagation& forward_propagation, BackPropagation& back_propagation, size_t layer) const
{
    PROFILE_SCOPE("op:combination_bwd");
    throw_if(tied_transposed, "CombinationOperator: a tied projection is inference-only.");
    auto& backward_slots = back_propagation.slots[layer];

    const TensorView& input  = get_input(forward_propagation, layer);
    TensorView& output_delta = get_output_delta(back_propagation, layer);

    TensorView empty_input_delta;
    TensorView& input_delta = slot_or(backward_slots, input_delta_slots, 0,
                                      empty_input_delta);

    const TensorView& unreduced_bias_gradient =
        apply_own_relu_backward(forward_propagation, layer, output_delta);

    bool recover_unfused = false;
    const bool drelu_fused = drelu_source && drelu_source_layer >= 0
        && size_t(drelu_source_layer) < forward_propagation.drelu_fused_by_layer.size()
        && forward_propagation.drelu_fused_by_layer[size_t(drelu_source_layer)] != 0;
    if (drelu_fused
        && input_delta.get_data() && !input_delta.empty())
    {
        try
        {
            throw_if(!drelu_source->relu_mask_slot,
                     "CombinationOperator: fused DReLU mask slot was not planned.");
            const TensorView& relu_mask =
                forward_propagation.slots[size_t(drelu_source_layer)][*drelu_source->relu_mask_slot];
            return linear_backward(output_delta, input, weights, weight_gradient,
                                   unreduced_bias_gradient, input_delta, accumulate_input_delta,
                                   {.drelu_mask = &relu_mask});
        }
        catch (const runtime_error& error)
        {
            static once_flag reported;
            call_once(reported, [&]{
                logging::warning() << "linear_backward: DReLU epilogue unavailable ("
                     << error.what() << "); ReLU backward runs unfused.\n"; });
            drelu_source->relu_mask_fusion_disabled = true;
            forward_propagation.drelu_fused_by_layer[size_t(drelu_source_layer)] = 0;
            recover_unfused = true;
        }
    }

    static const TensorView no_addend;
    const TensorView& addend = folds_input_delta_addend && !accumulate_input_delta && !recover_unfused
        ? back_propagation.input_delta_addend(layer, 0)
        : no_addend;

    bool fused_input_relu = false;
    const TensorView* input_bias_gradient = input_relu_source && input_relu_source->fuse_relu_backward
        ? &input_relu_source->bias_gradient : nullptr;
    linear_backward(output_delta, input, weights, weight_gradient, unreduced_bias_gradient,
                    input_delta, accumulate_input_delta,
                    {.addend = addend.empty() ? nullptr : &addend,
                     .fused_input_relu = fuse_input_relu ? &fused_input_relu : nullptr,
                     .input_bias_gradient = input_bias_gradient});

    if (fuse_input_relu && input_relu_source_layer >= 0
        && size_t(input_relu_source_layer) < forward_propagation.drelu_fused_by_layer.size())
        forward_propagation.drelu_fused_by_layer[size_t(input_relu_source_layer)] =
            !fused_input_relu ? 0
            : input_bias_gradient && !input_bias_gradient->empty() ? relu_and_bias_fused_by_consumer
                                                                   : 1;

    if (recover_unfused)
        activation_backward(input, input_delta, ActivationFunction::ReLU);
}

}
