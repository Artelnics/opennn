// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/network/layers/detection_layer.h"
#include "opennn/network/layers/detection_math.h"
#include "opennn/network/layers/layer_registry.h"
#include "opennn/core/enum_map.h"
#include "opennn/core/json.h"
#include "opennn/core/string_utilities.h"

#include "opennn/network/forward_propagation.h"
#include "opennn/network/back_propagation.h"
#ifdef OPENNN_HAS_CUDA
#include "opennn/network/layers/kernel_detection.cuh"
#endif

namespace opennn
{

// The class count of a head of this shape with these anchors, 0 when either is missing.
static Index anchor_classes_number(const Shape& input_shape, const vector<array<float, 2>>& anchors)
{
    throw_if(ssize(anchors) > DETECTION_MAX_ANCHORS,
             "Detection: a head takes at most {} anchors.", DETECTION_MAX_ANCHORS);
    throw_if(ranges::any_of(anchors | views::join, [](float size) { return !(isfinite(size) && size > 0.0f); }),
             "Detection: anchor sizes must be finite and positive.");
    if (input_shape.empty() || anchors.empty()) return 0;

    const Index boxes = ssize(anchors);
    throw_if(input_shape[2] % boxes != 0,
             "Detection: channels must be divisible by boxes_per_cell.");

    const Index classes = input_shape[2] / boxes - 5;
    throw_if(classes <= 0,
             "Detection: classes_number must be positive.");
    return classes;
}

#ifdef OPENNN_HAS_CUDA
static DetectionAnchors pack_anchors(const vector<array<float, 2>>& anchors)
{
    DetectionAnchors packed;
    ranges::copy(anchors | views::join, &packed.sizes[0][0]);
    return packed;
}
#endif

void Detection::forward_propagate(ForwardPropagation& forward_propagation, size_t layer, ForwardPropagationMode)
{
    throw_if(boxes_per_cell == 0, "Detection: missing input shape or anchors.");
    const TensorView& input = forward_propagation.inputs[layer][Input];
    TensorView& output = forward_propagation.slots[layer][Output];
    const bool sigmoid_classes = class_activation == ClassActivation::Sigmoid;
    const Index values_per_box = 5 + classes_number;
    throw_if(input.get_shape() != output.get_shape(), "Detection: logits and output must have the same shape.");
    const Index boxes = output.size() / values_per_box;

#ifdef OPENNN_HAS_CUDA
    if (input.is_cuda())
        return detection_forward_cuda(boxes, boxes_per_cell, classes_number, sigmoid_classes,
                                      pack_anchors(anchors), input.as<float>(), output.as<float>());
#endif

    // Every value but a softmax class maps on its own.
    const Index elementwise_values = sigmoid_classes ? values_per_box : 5;
    const float* src = input.as<float>();
    float* dst = output.as<float>();

    #pragma omp parallel for
    for (Index slot = 0; slot < boxes; ++slot)
    {
        const array<float, 2>& anchor = anchors[size_t(slot % boxes_per_cell)];
        const float* logits = src + slot * values_per_box;
        float* box = dst + slot * values_per_box;

        for (Index value = 0; value < elementwise_values; ++value)
            box[value] = detection_value_forward(logits[value], int(value), anchor[0], anchor[1]);

        if (!sigmoid_classes)
            detection_softmax_forward(logits + 5, box + 5, int(classes_number));
    }
}

void Detection::back_propagate(ForwardPropagation& forward_propagation, BackPropagation& back_propagation,
                               size_t layer) const
{
    TensorView& input_delta = back_propagation.slots[layer][InputDelta];
    if (input_delta.empty()) return;

    const TensorView& output = forward_propagation.slots[layer][Output];
    const TensorView& output_delta = back_propagation.output_deltas[layer];
    const bool logit_deltas = back_propagation.logit_output_delta;
    const bool sigmoid_classes = class_activation == ClassActivation::Sigmoid;
    const Index values_per_box = 5 + classes_number;
    const Index boxes = output.size() / values_per_box;

#ifdef OPENNN_HAS_CUDA
    if (output_delta.is_cuda())
        return detection_backward_cuda(boxes, boxes_per_cell, classes_number, sigmoid_classes, logit_deltas,
                                       pack_anchors(anchors), output.as<float>(), output_delta.as<float>(),
                                       input_delta.as<float>());
#endif

    const Index elementwise_values = sigmoid_classes ? values_per_box : 5;
    const float* out = output.as<float>();
    const float* delta = output_delta.as<float>();
    float* in_delta = input_delta.as<float>();

    #pragma omp parallel for
    for (Index slot = 0; slot < boxes; ++slot)
    {
        const array<float, 2>& anchor = anchors[size_t(slot % boxes_per_cell)];
        const Index base = slot * values_per_box;

        for (Index value = 0; value < elementwise_values; ++value)
            in_delta[base + value] = detection_value_backward(delta[base + value], out[base + value], int(value),
                                                              anchor[0], anchor[1], logit_deltas);

        if (!sigmoid_classes)
            detection_softmax_backward(out + base + 5, delta + base + 5, in_delta + base + 5, int(classes_number));
    }
}

static const EnumMap<Detection::ClassActivation>& class_activation_map()
{
    using ClassActivation = Detection::ClassActivation;
    static const EnumMap<ClassActivation> map{
        {ClassActivation::Softmax, "Softmax"},
        {ClassActivation::Sigmoid, "Sigmoid"}
    };
    return map;
}

static string anchors_to_string(const vector<array<float, 2>>& anchors)
{
    ostringstream buffer;
    for (size_t i = 0; i < anchors.size(); ++i)
    {
        if (i != 0) buffer << ' ';
        buffer << anchors[i][0] << ' ' << anchors[i][1];
    }
    return buffer.str();
}

static vector<array<float, 2>> string_to_anchors(string_view text)
{
    const vector<float> values = parse_number_list<float>(text, "Detection anchors");
    throw_if(values.size() % 2 != 0, "Detection anchors require width-height pairs.");

    vector<array<float, 2>> anchors(values.size() / 2);
    for (size_t i = 0; i < anchors.size(); ++i)
        anchors[i] = {values[2 * i], values[2 * i + 1]};

    return anchors;
}

Detection::Detection(const Shape& new_input_shape,
                     const vector<array<float, 2>>& new_anchors,
                     const string& new_label)
    : Layer(LayerType::Detection)
{
    set(new_input_shape, new_anchors, new_label);
}

void Detection::set(const Shape& new_input_shape,
                    const vector<array<float, 2>>& new_anchors,
                    const string& new_label)
{
    check_input_rank(new_input_shape);
    const Index new_classes_number = anchor_classes_number(new_input_shape, new_anchors);

    // The class count follows from the channels and the anchor count, so on the same input
    // another anchor count would change it without a word.
    throw_if(new_input_shape == input_shape && classes_number > 0 && new_classes_number > 0
             && new_classes_number != classes_number,
             "Detection: on the same input the anchors must keep the head's {} classes.", classes_number);

    input_shape = new_input_shape;
    set_label(new_label);
    anchors = new_anchors;
    classes_number = new_classes_number;
    boxes_per_cell = new_classes_number > 0 ? ssize(new_anchors) : 0;
}

void Detection::read_JSON_body(const Json* root)
{
    const vector<array<float, 2>> new_anchors = string_to_anchors(require_json_field(root, "Anchors")->as_string());
    throw_if(!input_shape.empty() && new_anchors.empty(),
             "Detection: a head with an input shape needs anchors.");
    const ClassActivation new_class_activation =
        class_activation_map().from_string(read_json_string(root, "ClassActivation"));

    set(input_shape, new_anchors, label);
    class_activation = new_class_activation;
}

void Detection::write_JSON_body(Json& json) const
{
    json.set("Anchors", anchors_to_string(anchors));
    json.set("ClassActivation", class_activation_map().to_string(class_activation));
}

}
