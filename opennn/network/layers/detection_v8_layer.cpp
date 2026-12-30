// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/network/layers/detection_v8_layer.h"
#include "opennn/network/layers/detection_math.h"
#include "opennn/network/layers/layer_registry.h"
#include "opennn/core/json.h"
#include "opennn/core/tensor_operations.h"

#include "opennn/network/forward_propagation.h"
#include "opennn/network/back_propagation.h"
#ifdef OPENNN_HAS_CUDA
#include "opennn/network/layers/kernel_detection.cuh"
#endif

namespace opennn
{

DetectionV8::DetectionV8(const Shape& new_input_shape, const string& new_label)
    : DetectionV8(new_input_shape, 1, new_label) {}

DetectionV8::DetectionV8(const Shape& new_input_shape, Index new_reg_max, const string& new_label)
    : Layer(LayerType::DetectionV8)
{
    set(new_input_shape, new_reg_max, new_label);
}

void DetectionV8::set(const Shape& new_input_shape, Index new_reg_max, const string& new_label)
{
    check_input_rank(new_input_shape);
    throw_if(new_reg_max <= 0, "DetectionV8: reg_max must be positive.");
    const Index channels = new_input_shape.dim_or_zero(2);
    throw_if(!new_input_shape.empty() && (channels < 5 || new_reg_max > (channels - 1) / 4),
             "DetectionV8: channels must be > 4*reg_max (need at least 1 class).");

    input_shape = new_input_shape;
    set_label(new_label);
    reg_max = new_reg_max;
    classes_number = input_shape.empty() ? 0 : channels - 4 * reg_max;
}

void DetectionV8::forward_propagate(ForwardPropagation& forward_propagation, size_t layer, ForwardPropagationMode)
{
    const TensorView& input  = forward_propagation.inputs[layer][Input];
    TensorView&       output = forward_propagation.slots[layer][Output];

    if (reg_max == 1)
        return activation_forward(input, output, ActivationFunction::Sigmoid);

    const Index channels = input.flat_columns();
    const Index sig_start = sigmoid_start();

#ifdef OPENNN_HAS_CUDA
    if (input.is_cuda())
        return detection_v8_forward_cuda(input.size(), channels, sig_start, input.as<float>(), output.as<float>());
#endif

    const Index cells_count = input.flat_rows();
    const float* src = input.as<float>();
    float*       dst = output.as<float>();

    #pragma omp parallel for
    for (Index cell = 0; cell < cells_count; ++cell)
    {
        const Index base = cell * channels;

        copy_n(src + base, sig_start, dst + base);
        for (Index ch = sig_start; ch < channels; ++ch)
            dst[base + ch] = detection_sigmoid(src[base + ch]);
    }
}

void DetectionV8::back_propagate(ForwardPropagation& forward_propagation,
                                 BackPropagation&    back_propagation,
                                 size_t              layer) const
{
    TensorView& input_delta = back_propagation.slots[layer][InputDelta];
    if (input_delta.empty()) return;

    const TensorView& output       = forward_propagation.slots[layer][Output];
    const TensorView& output_delta = back_propagation.output_deltas[layer];

    const Index channels = output.flat_columns();
    const Index derivative_begin = sigmoid_start();
    // Logit deltas already hold the class sigmoids' derivatives.
    const Index derivative_end = back_propagation.logit_output_delta ? 4 * reg_max : channels;

#ifdef OPENNN_HAS_CUDA
    if (output_delta.is_cuda())
        return detection_v8_backward_cuda(output.size(), channels, derivative_begin, derivative_end,
                                          output.as<float>(), output_delta.as<float>(), input_delta.as<float>());
#endif

    const Index cells_count = output.flat_rows();
    const float* out      = output.as<float>();
    const float* delta    = output_delta.as<float>();
    float*       in_delta = input_delta.as<float>();

    #pragma omp parallel for
    for (Index cell = 0; cell < cells_count; ++cell)
    {
        const Index base = cell * channels;

        copy_n(delta + base, derivative_begin, in_delta + base);
        for (Index ch = derivative_begin; ch < derivative_end; ++ch)
            in_delta[base + ch] = detection_sigmoid_backward(delta[base + ch], out[base + ch]);
        copy_n(delta + base + derivative_end, channels - derivative_end, in_delta + base + derivative_end);
    }
}

void DetectionV8::read_JSON_body(const Json* root)
{
    set(input_shape, read_json_index(root, "RegMax", 1), label);
}

void DetectionV8::write_JSON_body(Json& json) const
{
    json.set("ClassesNumber", to_string(classes_number));
    json.set("GridSize",      to_string(input_shape.dim_or_zero(0)));
    json.set("GridWidth",     to_string(input_shape.dim_or_zero(1)));
    json.set("RegMax",        to_string(reg_max));
}

}
