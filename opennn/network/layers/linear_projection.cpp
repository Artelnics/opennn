// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/network/layers/linear_projection.h"
#include "opennn/core/random_utilities.h"

namespace opennn
{

void LinearProjection::set(Index new_input_features, Index new_output_features,
                           Type new_compute_dtype, Type new_weights_dtype)
{
    input_features  = new_input_features;
    output_features = new_output_features;
    compute_dtype   = new_compute_dtype;
    weights_dtype   = new_weights_dtype;
}

vector<ParameterSlot> LinearProjection::parameter_slots()
{
    return {
        {.parameter = &bias, .gradient = &bias_gradient,
         .spec = {{output_features}, compute_dtype}, .present = use_bias},
        {.parameter = &weights, .gradient = &weight_gradient,
         .spec = {{input_features, output_features}, weights_dtype},
         .quantization = {output_features, 1}, .scale = &weight_scale},
    };
}

bool LinearProjection::forward(const TensorView& input, TensorView& product, TensorView* activated,
                               TensorView* relu_mask) const
{
    if (tied_transposed)
    {
        linear_forward_transposed(input, weights, product, weight_scale);
        return false;
    }

    const auto activation = activated ? fused_activation : ActivationFunction::Identity;
    const bool direct = !transposed_inference_active;
    const bool relu = activation == ActivationFunction::ReLU;
    const bool gelu = direct && activation == ActivationFunction::GELUTanh && use_bias && product.is_cuda();
    // The single-output reduction takes the activation separately, even for ReLU.
    const bool head = direct && output_features == 1 && activation != ActivationFunction::Identity && !relu_mask;
    const bool fused = relu || gelu || head;
    TensorView& output = fused ? *activated : product;

    auto epilogue = use_bias ? LinearEpilogue::Bias : LinearEpilogue::Default;
    if (gelu) epilogue = LinearEpilogue::GeluAuxBias;
    else if (relu_mask) epilogue = LinearEpilogue::ReluAuxBias;
    else if (relu && !head) epilogue = use_bias ? LinearEpilogue::ReluBias : LinearEpilogue::Relu;

    if (direct)
        linear_forward(input, weights, bias, output, epilogue, gelu ? &product : relu_mask,
                       weight_scale, head ? activation : ActivationFunction::Identity);
    else
    {
        const TensorView transposed(weights.get_data(), {output_features, input_features},
                                    weights.get_type(), weights.get_device());
        linear_forward_transposed(input, transposed, output, weight_scale, bias, epilogue);
    }
    return fused;
}

void LinearProjection::backward(const TensorView& delta, const TensorView& input, TensorView& input_delta,
                                const TensorView& db, bool trainable, bool accumulate,
                                const LinearBackwardOptions& options) const
{
    static const TensorView none;
    throw_if(trainable && weight_gradient.empty(), "LinearProjection: missing weight gradient.");
    linear_backward(delta, input, weights, trainable ? weight_gradient : none, trainable ? db : none,
                    input_delta, accumulate, options);
}

void LinearProjection::set_parameters_random()
{
    if (!owns_initializable_weights()) return;
    set_random_uniform(weights.as_vector());
    if (!bias.empty()) bias.setZero();
}

void LinearProjection::set_parameters_glorot()
{
    if (!owns_initializable_weights()) return;
    const float limit = glorot_limit(input_features, output_features);
    set_random_uniform(weights.as_vector(), -limit, limit);
    if (!bias.empty()) bias.setZero();
}

void LinearProjection::set_parameters_pytorch()
{

    if (!owns_initializable_weights()) return;
    const float limit = pytorch_limit(input_features);
    set_random_uniform(weights.as_vector(), -limit, limit);
    if (!bias.empty()) set_random_uniform(bias.as_vector(), -limit, limit);
}

}
