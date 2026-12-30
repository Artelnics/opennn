// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/network/layers/normalization_layer_3d.h"

#include "opennn/core/json.h"
#include "opennn/network/forward_propagation.h"
#include "opennn/network/back_propagation.h"
#include "opennn/network/layers/layer_registry.h"

namespace opennn
{

Normalization3d::Normalization3d(const Shape& new_input_shape,
                                 const string& new_name)
    : Layer(LayerType::Normalization3d)
{
    set_input_shape(new_input_shape);
    set_label(new_name);
}

Normalization3d::Normalization3d(const Shape& new_input_shape,
                                 const NormalizationMethod new_method,
                                 const float new_epsilon,
                                 const string& new_name)
    : Normalization3d(new_input_shape, new_name)
{
    set_method(new_method);
    set_epsilon(new_epsilon);
}

Shape Normalization3d::get_input_shape() const noexcept
{
    return { sequence_length, embedding_dimension };
}

Shape Normalization3d::get_output_shape() const
{
    return get_input_shape();
}

vector<TensorSpec> Normalization3d::get_forward_specs(Index batch_size) const
{
    const Shape stats{batch_size, sequence_length};
    const Shape full{batch_size, sequence_length, embedding_dimension};
    // With fuse_add the forward keeps x + residual in Sum for back_propagate,
    // which normalizes it again; inference has no backward to read it.
    return {
        {method == NormalizationMethod::LayerNorm ? stats : Shape{}, Type::FP32},
        {stats, Type::FP32},
        {fuse_add ? full : Shape{}, compute_dtype, ForwardSlotKind::TrainingOnly},
        {full, compute_dtype},
    };
}

vector<TensorSpec> Normalization3d::get_backward_specs(Index batch_size) const
{
    return vector<TensorSpec>(size_t(get_sources_number()),
        {Shape{batch_size, sequence_length, embedding_dimension}, compute_dtype});
}

void Normalization3d::set_method(NormalizationMethod new_method)
{
    mark_parameter_layout_changed();
    throw_if(fuse_add && new_method == NormalizationMethod::RMS,
             "Normalization3d: fuse_add is not supported with the RMS method.");

    method = new_method;
}

void Normalization3d::set_epsilon(float new_epsilon)
{
    // Epsilon alone keeps 1 / sqrt(variance + epsilon) finite on a constant row.
    throw_if(!(new_epsilon > 0.0f) || !isfinite(new_epsilon),
             "Normalization3d: epsilon must be positive and finite, got {}.", new_epsilon);

    epsilon = new_epsilon;
}

void Normalization3d::set_fuse_add(bool on)
{
    throw_if(on && method == NormalizationMethod::RMS,
             "Normalization3d: fuse_add is not supported with the RMS method.");

    fuse_add = on;
}

void Normalization3d::apply_input_shape(const Shape& new_input_shape)
{
    mark_parameter_layout_changed();
    sequence_length     = new_input_shape.dim_or_zero(0);
    embedding_dimension = new_input_shape.dim_or_zero(1);
}

void Normalization3d::read_JSON_body(const Json* element)
{
    if (element->has("Method"))
    {
        const string method_name = read_json_string(element, "Method");
        throw_if(!is_one_of(method_name, "LayerNorm", "RMS"),
                 "Normalization3d: unknown normalization method '{}'.", method_name);
        set_method(method_name == "RMS" ? NormalizationMethod::RMS : NormalizationMethod::LayerNorm);
    }

    set_fuse_add(read_json_bool(element, "FuseAdd", fuse_add));
    set_epsilon(read_json_float(element, "Epsilon", epsilon));
}

void Normalization3d::write_JSON_body(Json& json) const
{
    const bool rms = method == NormalizationMethod::RMS;
    json.set("Method", rms ? "RMS" : "LayerNorm");
    if (!rms)
        json.set("FuseAdd", fuse_add);
    json.set("Epsilon", epsilon);
}

vector<ParameterSlot> Normalization3d::parameter_slots()
{
    const TensorSpec spec{Shape{embedding_dimension}, Type::FP32};

    return {
        {&gamma, &gamma_gradient, spec},
        {&beta,  &beta_gradient,  spec, method != NormalizationMethod::RMS},
    };
}

void Normalization3d::set_parameters_glorot()
{
    if (gamma.get_data()) gamma.as_vector().setOnes();
    if (beta.get_data())  beta.as_vector().setZero();
}

void Normalization3d::forward_propagate(ForwardPropagation& fp, size_t layer, ForwardPropagationMode)
{
    const auto& inputs = fp.inputs[layer];
    const auto& slots = fp.slots[layer];
    const TensorView& input = inputs[Input];
    const TensorView residual = fuse_add ? inputs[1] : TensorView{};

    // The kernels read as many parameters, and write as many outputs per row,
    // as the input has columns.
    throw_if(input.flat_columns() != embedding_dimension,
             "Normalization3d: input rows have {} values, the layer normalizes {}.",
             input.flat_columns(), embedding_dimension);
    throw_if(fuse_add && residual.get_shape() != input.get_shape(),
             "Normalization3d: the residual and the input differ in shape.");

    normalization_forward(input, residual, gamma, beta, slots[Means], slots[InverseDeviations],
                          slots[Sum], slots[Output], epsilon, method);
}

void Normalization3d::back_propagate(ForwardPropagation& fp, BackPropagation& bp, size_t layer) const
{
    const auto& slots = fp.slots[layer];
    // A frozen layer whose inputs all come from outside the trainable range
    // has no backward slots: no layer reads its input delta.
    if (bp.slots[layer].size() <= InputDelta) return;
    TensorView* input_delta = &bp.slots[layer][InputDelta];

    // Either input of a residual sum can be external. Write the shared
    // gradient once when the other branch is absent or aliases it.
    TensorView* residual_delta = nullptr;
    if (fuse_add)
    {
        TensorView& residual = bp.slots[layer][ResidualDelta];
        if (input_delta->empty())
            input_delta = &residual;
        else if (!residual.empty() && residual.get_data() != input_delta->get_data())
            residual_delta = &residual;
    }

    const TensorView& input = fuse_add ? slots[Sum] : fp.inputs[layer][Input];

    normalization_backward(bp.output_deltas[layer], input, slots[Means], slots[InverseDeviations], gamma,
                           gamma_gradient, beta_gradient, *input_delta,
                           residual_delta ? *residual_delta : TensorView{}, method);

    // The pass writes gamma's and beta's gradients with the delta. Quasi-Newton
    // reads the whole gradient, so a frozen layer's part of it stays zero.
    if (!get_is_trainable())
    {
        gamma_gradient.setZero();
        beta_gradient.setZero();
    }
}

}
