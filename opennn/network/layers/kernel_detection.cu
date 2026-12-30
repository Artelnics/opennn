// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/core/cuda/kernel_common.cuh"
#include "opennn/network/layers/kernel_detection.cuh"

using opennn::DetectionAnchors;

// Sigmoid classes: one thread per value, so a warp reads and writes consecutive floats.
static __global__ void detection_values_forward_kernel(const int n,
                                                       const int channels,
                                                       const int values_per_box,
                                                       const DetectionAnchors anchors,
                                                       const float* __restrict__ src,
                                                       float* __restrict__ dst)
{
    for (const Index i : grid_stride(n))
    {
        const int channel = int(i) % channels;
        const int box = channel / values_per_box;
        dst[i] = opennn::detection_value_forward(src[i], channel - box * values_per_box,
                                                 anchors.sizes[box][0], anchors.sizes[box][1]);
    }
}

// Softmax classes: one thread per box, which normalizes its classes.
static __global__ void detection_boxes_forward_kernel(const int n,
                                                      const int boxes_per_cell,
                                                      const int classes_number,
                                                      const DetectionAnchors anchors,
                                                      const float* __restrict__ src,
                                                      float* __restrict__ dst)
{
    const int values_per_box = 5 + classes_number;

    for (const Index i : grid_stride(n))
    {
        const int box = int(i) % boxes_per_cell;
        const float* logits = src + i * values_per_box;
        float* values = dst + i * values_per_box;

        for (int value = 0; value < 5; ++value)
            values[value] = opennn::detection_value_forward(logits[value], value,
                                                            anchors.sizes[box][0], anchors.sizes[box][1]);

        opennn::detection_softmax_forward(logits + 5, values + 5, classes_number);
    }
}

void detection_forward_cuda(const Index boxes,
                            const Index boxes_per_cell,
                            const Index classes_number,
                            const bool sigmoid_classes,
                            const DetectionAnchors& anchors,
                            const float* input,
                            float* output)
{
    const Index values_per_box = 5 + classes_number;

    if (sigmoid_classes)
        return launch_elementwise_strided(boxes * values_per_box, detection_values_forward_kernel,
                                          checked_int(boxes_per_cell * values_per_box), checked_int(values_per_box),
                                          anchors, input, output);

    launch_elementwise_strided(boxes, detection_boxes_forward_kernel,
                               checked_int(boxes_per_cell), checked_int(classes_number), anchors, input, output);
}

static __global__ void detection_values_backward_kernel(const int n,
                                                        const int channels,
                                                        const int values_per_box,
                                                        const bool logit_deltas,
                                                        const DetectionAnchors anchors,
                                                        const float* __restrict__ out,
                                                        const float* __restrict__ delta,
                                                        float* __restrict__ in_delta)
{
    for (const Index i : grid_stride(n))
    {
        const int channel = int(i) % channels;
        const int box = channel / values_per_box;
        in_delta[i] = opennn::detection_value_backward(delta[i], out[i], channel - box * values_per_box,
                                                       anchors.sizes[box][0], anchors.sizes[box][1],
                                                       logit_deltas);
    }
}

static __global__ void detection_boxes_backward_kernel(const int n,
                                                       const int boxes_per_cell,
                                                       const int classes_number,
                                                       const bool logit_deltas,
                                                       const DetectionAnchors anchors,
                                                       const float* __restrict__ out,
                                                       const float* __restrict__ delta,
                                                       float* __restrict__ in_delta)
{
    const int values_per_box = 5 + classes_number;

    for (const Index i : grid_stride(n))
    {
        const int box = int(i) % boxes_per_cell;
        const Index base = i * values_per_box;

        for (int value = 0; value < 5; ++value)
            in_delta[base + value] = opennn::detection_value_backward(delta[base + value], out[base + value], value,
                                                                      anchors.sizes[box][0], anchors.sizes[box][1],
                                                                      logit_deltas);

        opennn::detection_softmax_backward(out + base + 5, delta + base + 5, in_delta + base + 5, classes_number);
    }
}

void detection_backward_cuda(const Index boxes,
                             const Index boxes_per_cell,
                             const Index classes_number,
                             const bool sigmoid_classes,
                             const bool logit_deltas,
                             const DetectionAnchors& anchors,
                             const float* output,
                             const float* output_delta,
                             float* input_delta)
{
    const Index values_per_box = 5 + classes_number;

    if (sigmoid_classes)
        return launch_elementwise_strided(boxes * values_per_box, detection_values_backward_kernel,
                                          checked_int(boxes_per_cell * values_per_box), checked_int(values_per_box),
                                          logit_deltas, anchors, output, output_delta, input_delta);

    launch_elementwise_strided(boxes, detection_boxes_backward_kernel,
                               checked_int(boxes_per_cell), checked_int(classes_number), logit_deltas, anchors,
                               output, output_delta, input_delta);
}

__global__ void detection_v8_forward_kernel(const int n,
                                            const int channels,
                                            const int sigmoid_begin,
                                            const float* __restrict__ src,
                                            float* __restrict__ dst)
{
    for (const Index i : grid_stride(n))
        dst[i] = int(i) % channels >= sigmoid_begin ? opennn::detection_sigmoid(src[i]) : src[i];
}

void detection_v8_forward_cuda(const Index size,
                               const Index channels,
                               const Index sigmoid_begin,
                               const float* input,
                               float* output)
{
    launch_elementwise_strided(size, detection_v8_forward_kernel,
                               checked_int(channels), checked_int(sigmoid_begin), input, output);
}

__global__ void detection_v8_backward_kernel(const int n,
                                             const int channels,
                                             const int derivative_begin,
                                             const int derivative_end,
                                             const float* __restrict__ out,
                                             const float* __restrict__ delta,
                                             float* __restrict__ in_delta)
{
    for (const Index i : grid_stride(n))
    {
        const int channel = int(i) % channels;
        in_delta[i] = channel >= derivative_begin && channel < derivative_end
            ? opennn::detection_sigmoid_backward(delta[i], out[i])
            : delta[i];
    }
}

void detection_v8_backward_cuda(const Index size,
                                const Index channels,
                                const Index derivative_begin,
                                const Index derivative_end,
                                const float* output,
                                const float* output_delta,
                                float* input_delta)
{
    launch_elementwise_strided(size, detection_v8_backward_kernel,
                               checked_int(channels), checked_int(derivative_begin), checked_int(derivative_end),
                               output, output_delta, input_delta);
}
