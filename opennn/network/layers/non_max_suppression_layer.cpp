// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/network/layers/non_max_suppression_layer.h"
#include "opennn/network/layers/layer_registry.h"
#include "opennn/core/json.h"

#include "opennn/core/box_geometry.h"
#include "opennn/core/device_backend.h"
#include "opennn/network/forward_propagation.h"

namespace opennn
{

// Scores and overlaps are fractions; NaN fails both comparisons.
static void check_threshold(float threshold, string_view name)
{
    throw_if(!(threshold >= 0.0f && threshold <= 1.0f),
             "NonMaxSuppression: the {} threshold must be finite and in [0, 1].", name);
}

NonMaxSuppression::NonMaxSuppression(const Shape& new_input_shape,
                                     Index new_boxes_per_cell,
                                     float new_confidence_threshold,
                                     float new_iou_threshold,
                                     const string& new_label)
    : Layer(LayerType::NonMaxSuppression, Trainability::Untrainable)
{
    set(new_input_shape, new_boxes_per_cell, new_confidence_threshold, new_iou_threshold, new_label);
}

Shape NonMaxSuppression::get_output_shape() const
{
    if (input_shape.get_rank() != 3) return {};
    return {input_shape[0] * input_shape[1] * boxes_per_cell, 6};
}

void NonMaxSuppression::set(const Shape& new_input_shape,
                            Index new_boxes_per_cell,
                            float new_confidence_threshold,
                            float new_iou_threshold,
                            const string& new_label)
{
    check_input_rank(new_input_shape);
    check_threshold(new_confidence_threshold, "confidence");
    check_threshold(new_iou_threshold, "IoU");

    Index new_classes_number = 0;
    if (!new_input_shape.empty())
    {
        const Index channels = new_input_shape[2];
        throw_if(new_boxes_per_cell <= 0,
                 "NonMaxSuppression: boxes_per_cell must be positive.");
        throw_if(channels % new_boxes_per_cell != 0,
                 "NonMaxSuppression: channels must be divisible by boxes_per_cell.");

        new_classes_number = channels / new_boxes_per_cell - 5;
        throw_if(new_classes_number <= 0,
                 "NonMaxSuppression: classes_number must be positive.");
    }

    input_shape = new_input_shape;
    boxes_per_cell = new_boxes_per_cell;
    classes_number = new_classes_number;
    confidence_threshold = new_confidence_threshold;
    iou_threshold = new_iou_threshold;
    set_label(new_label);
}

void NonMaxSuppression::set_confidence_threshold(float new_confidence_threshold)
{
    check_threshold(new_confidence_threshold, "confidence");
    confidence_threshold = new_confidence_threshold;
}

void NonMaxSuppression::apply_input_shape(const Shape& new_input_shape)
{
    set(new_input_shape, boxes_per_cell, confidence_threshold, iou_threshold, label);
}

void NonMaxSuppression::forward_propagate(ForwardPropagation& forward_propagation, size_t layer, ForwardPropagationMode pass)
{
    if (is_training(pass)) return;

    const TensorView& input = forward_propagation.inputs[layer][Input];
    TensorView& output = forward_propagation.slots[layer][Output];

    throw_if(input.get_type() != Type::FP32 || output.get_type() != Type::FP32,
             "NonMaxSuppression: input and output must use FP32.");

#ifdef OPENNN_HAS_CUDA
    if (input.is_cuda())
    {
        DeviceStream stream = device::get_compute_stream();
        auto& staging = forward_propagation.layer_pinned_storage[layer];
        const Index input_bytes = input.byte_size();
        const Index output_bytes = output.byte_size();
        staging.resize_bytes(input_bytes + output_bytes);

        float* const cpu_input = staging.as<float>();
        float* const cpu_output = cpu_input + input.size();

        device::copy_async(cpu_input, input.as<float>(), input_bytes,
                           device::CopyKind::DeviceToHost, stream);
        device::synchronize(stream);

        TensorView cpu_in{cpu_input, input.get_shape()};
        TensorView cpu_out{cpu_output, output.get_shape()};

        apply(cpu_in, cpu_out);

        return device::copy_async(output.as<float>(), cpu_output, output_bytes,
                                  device::CopyKind::HostToDevice, stream);
    }
#endif
    apply(input, output);
}

void NonMaxSuppression::apply(const TensorView& input, TensorView& output) const
{
    const Index batch_size = input.get_shape()[0];
    const Index grid_size = input_shape[0];
    const Index grid_width = input_shape[1];
    const Index sample_values = grid_size * grid_width * input_shape[2];
    const Index max_boxes = grid_size * grid_width * boxes_per_cell;

    const float* src = input.as<float>();
    float* dst = output.as<float>();
    fill_n(dst, output.size(), 0.0f);

    #pragma omp parallel for
    for (Index b = 0; b < batch_size; ++b)
    {
        vector<array<float, 6>> candidates;
        candidates.reserve(size_t(max_boxes));
        append_anchor_candidates(src + b * sample_values, grid_size, grid_width, boxes_per_cell,
                                 classes_number, confidence_threshold, candidates);

        suppress_yolo_overlaps(candidates, iou_threshold);
        float* out = dst + b * max_boxes * 6;
        for (const auto& candidate : candidates)
            out = ranges::copy(candidate, out).out;
    }
}

void NonMaxSuppression::read_JSON_body(const Json* root)
{
    set(input_shape, read_json_index(root, "BoxesPerCell"),
        read_json_float(root, "ConfidenceThreshold"), read_json_float(root, "IouThreshold"), label);
}

void NonMaxSuppression::write_JSON_body(Json& json) const
{
    json.set({
        {"BoxesPerCell", boxes_per_cell},
        {"ConfidenceThreshold", confidence_threshold},
        {"IouThreshold", iou_threshold}
    });
}

}
