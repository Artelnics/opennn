// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include <cmath>

#include "opennn/core/activation_math.h"

// The per-value math of the detection heads, written once for the CPU loops in the layers and
// the CUDA kernels in kernel_detection.cu, so both backends compute the same numbers. An
// anchor-based box is x, y, w, h, objectness and the classes; x, y and the objectness pass a
// sigmoid, w and h scale their anchor.

namespace opennn
{

// The anchors reach the CUDA kernels by value, among the launch parameters: no device copy
// to keep alive, and a captured CUDA graph holds the values themselves.
constexpr int DETECTION_MAX_ANCHORS = 16;

struct DetectionAnchors
{
    float sizes[DETECTION_MAX_ANCHORS][2] = {};
};

constexpr float DETECTION_SIZE_LOGIT_LIMIT = 4.0f;
constexpr float DETECTION_SOFTMAX_EPSILON = 1e-7f;

// The size bounds the clamp reaches, e^4 and e^-4 anchor multiples, with a relative margin of
// 1e-5 that absorbs the rounding of either exponential. A size past them had its logit clamped.
constexpr float DETECTION_SIZE_UPPER_RATIO = 54.598150f * (1.0f - 1e-5f);
constexpr float DETECTION_SIZE_LOWER_RATIO = 0.018315639f * (1.0f + 1e-5f);

// __expf on the device, where these heads are memory bound and the intrinsic costs nothing in
// accuracy that matters; the host has no such intrinsic.
OPENNN_HOST_DEVICE float detection_fast_exp(float x)
{
#ifdef __CUDA_ARCH__
    return __expf(x);
#else
    return expf(x);
#endif
}

OPENNN_HOST_DEVICE float detection_sigmoid(float x)
{
    return sigmoid_value(x);
}

OPENNN_HOST_DEVICE float detection_sigmoid_backward(float delta, float output)
{
    return sigmoid_gradient(output, delta);
}

OPENNN_HOST_DEVICE bool detection_is_size(int value)
{
    return value == 2 || value == 3;
}

// Value v of a box from its logit, for every value but the softmax classes.
OPENNN_HOST_DEVICE float detection_value_forward(float logit, int value, float anchor_width, float anchor_height)
{
    if (!detection_is_size(value))
        return detection_sigmoid(logit);

    const float clamped = fminf(fmaxf(logit, -DETECTION_SIZE_LOGIT_LIMIT), DETECTION_SIZE_LOGIT_LIMIT);
    return (value == 2 ? anchor_width : anchor_height) * detection_fast_exp(clamped);
}

// The logit delta of value v from the delta of its output. A size s = a e^t has ds/dt = s,
// and none where the clamp held t. With logit_deltas the objectness and sigmoid-class deltas
// already are logit gradients, from a loss that differentiates through the sigmoid itself.
OPENNN_HOST_DEVICE float detection_value_backward(float delta, float output, int value,
                                                  float anchor_width, float anchor_height,
                                                  bool logit_deltas)
{
    if (detection_is_size(value))
    {
        const float anchor = value == 2 ? anchor_width : anchor_height;
        const bool clamped = output >= anchor * DETECTION_SIZE_UPPER_RATIO
                          || output <= anchor * DETECTION_SIZE_LOWER_RATIO;
        return clamped ? 0.0f : delta * output;
    }

    return logit_deltas && value >= 4 ? delta : detection_sigmoid_backward(delta, output);
}

OPENNN_HOST_DEVICE void detection_softmax_forward(const float* logits, float* probabilities, int classes_number)
{
    float max_logit = logits[0];
    for (int c = 1; c < classes_number; ++c)
        max_logit = fmaxf(max_logit, logits[c]);

    float sum = 0.0f;
    for (int c = 0; c < classes_number; ++c)
    {
        probabilities[c] = detection_fast_exp(logits[c] - max_logit);
        sum += probabilities[c];
    }

    const float inv_sum = 1.0f / (sum + DETECTION_SOFTMAX_EPSILON);
    for (int c = 0; c < classes_number; ++c)
        probabilities[c] *= inv_sum;
}

OPENNN_HOST_DEVICE void detection_softmax_backward(const float* probabilities, const float* delta,
                                                   float* logit_delta, int classes_number)
{
    float dot = 0.0f;
    for (int c = 0; c < classes_number; ++c)
        dot += delta[c] * probabilities[c];

    for (int c = 0; c < classes_number; ++c)
        logit_delta[c] = probabilities[c] * (delta[c] - dot);
}

}
