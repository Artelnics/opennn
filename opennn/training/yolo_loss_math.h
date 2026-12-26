// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include <cmath>

#ifdef __CUDACC__
#define OPENNN_YOLO_INLINE __host__ __device__ __forceinline__
#else
#define OPENNN_YOLO_INLINE inline
#endif

// The YOLO box loss of one slot and its gradient, written once for the CPU loops in
// loss.cpp and the CUDA kernels in kernel_losses.cu, so both backends compute the same
// numbers. The anchor-free loss uses the same CIoU.

namespace opennn
{

struct YoloLambdas
{
    float giou            = 5.0f;
    float dfl             = 1.5f;
    float noobj           = 0.5f;
    float cls             = 1.0f;
    float focal_gamma     = 0.0f;
    float obj_focal_gamma = 0.0f;
};

// The epsilon of Ultralytics' bbox_iou, used in every YOLO denominator and logarithm.
constexpr float YOLO_EPSILON        = 1e-7f;
constexpr float YOLO_CORNER_EPSILON = 1e-6f;
constexpr float YOLO_GRADIENT_CLIP  = 10.0f;
constexpr float YOLO_INV_PI2        = 4.0f / (3.14159265f * 3.14159265f);

OPENNN_YOLO_INLINE float yolo_pow(float base, float exponent)
{
#ifdef __CUDA_ARCH__
    return __powf(base, exponent);
#else
    return powf(base, exponent);
#endif
}

// Clamp to [-clip, clip]; fminf maps a NaN to +clip before the lower bound applies.
OPENNN_YOLO_INLINE float yolo_clip_gradient(float gradient)
{
    return fmaxf(fminf(gradient, YOLO_GRADIENT_CLIP), -YOLO_GRADIENT_CLIP);
}

struct YoloCiouTerms
{
    float predicted_left, predicted_right, predicted_top, predicted_bottom;
    float ground_left, ground_right, ground_top, ground_bottom;
    float signed_overlap_width, signed_overlap_height;
    float overlap_width, overlap_height, intersection;
    float union_area, iou;
    float enclosing_width, enclosing_height, enclosing_area, giou;
    float dx, dy, rho2, c2;
    float v_diff, v, alpha;
};

// Boxes are (cx, cy, w, h); y grows downward, so top is the smaller value.
OPENNN_YOLO_INLINE YoloCiouTerms yolo_ciou_terms(const float* predicted, const float* ground)
{
    YoloCiouTerms t;

    t.predicted_left   = predicted[0] - 0.5f * predicted[2];
    t.predicted_right  = predicted[0] + 0.5f * predicted[2];
    t.predicted_top    = predicted[1] - 0.5f * predicted[3];
    t.predicted_bottom = predicted[1] + 0.5f * predicted[3];
    t.ground_left      = ground[0] - 0.5f * ground[2];
    t.ground_right     = ground[0] + 0.5f * ground[2];
    t.ground_top       = ground[1] - 0.5f * ground[3];
    t.ground_bottom    = ground[1] + 0.5f * ground[3];

    // Signed overlap (negative when disjoint), its clamp, and the enclosing box.
    t.signed_overlap_width  = fminf(t.predicted_right, t.ground_right) - fmaxf(t.predicted_left, t.ground_left);
    t.signed_overlap_height = fminf(t.predicted_bottom, t.ground_bottom) - fmaxf(t.predicted_top, t.ground_top);
    t.overlap_width    = fmaxf(t.signed_overlap_width, 0.0f);
    t.overlap_height   = fmaxf(t.signed_overlap_height, 0.0f);
    t.enclosing_width  = fmaxf(t.predicted_right, t.ground_right) - fminf(t.predicted_left, t.ground_left);
    t.enclosing_height = fmaxf(t.predicted_bottom, t.ground_bottom) - fminf(t.predicted_top, t.ground_top);

    t.intersection   = t.overlap_width * t.overlap_height;
    t.enclosing_area = t.enclosing_width * t.enclosing_height;
    t.union_area     = predicted[2] * predicted[3] + ground[2] * ground[3] - t.intersection;

    t.iou  = t.union_area > 0.0f ? t.intersection / t.union_area : 0.0f;
    t.giou = t.enclosing_area > 0.0f ? t.iou - (t.enclosing_area - t.union_area) / t.enclosing_area : t.iou;

    // Normalized centre distance.
    t.dx   = predicted[0] - ground[0];
    t.dy   = predicted[1] - ground[1];
    t.rho2 = t.dx * t.dx + t.dy * t.dy;
    t.c2   = t.enclosing_width * t.enclosing_width + t.enclosing_height * t.enclosing_height + YOLO_EPSILON;

    // Aspect-ratio consistency; atan2f(w, h) stays defined for h = 0.
    t.v_diff = atan2f(ground[2], ground[3]) - atan2f(predicted[2], predicted[3]);
    t.v      = YOLO_INV_PI2 * t.v_diff * t.v_diff;
    t.alpha  = t.union_area > 0.0f ? t.v / (1.0f - t.iou + t.v + YOLO_EPSILON) : 0.0f;

    return t;
}

// CIoU penalties on top of the GIoU base term; the box loss is 1 - CIoU.
OPENNN_YOLO_INLINE float yolo_ciou(const float* predicted, const float* ground)
{
    const YoloCiouTerms t = yolo_ciou_terms(predicted, ground);

    return t.giou - t.rho2 / t.c2 - t.alpha * t.v;
}

// Subgradient of max(a, b) with respect to a. Strict comparisons: the closed tie band and
// NaN inputs fall through to 1/2. The min subgradient is its complement, exactly.
OPENNN_YOLO_INLINE float yolo_max_subgradient(float a, float b)
{
    if (a > b + YOLO_CORNER_EPSILON) return 1.0f;
    if (a < b - YOLO_CORNER_EPSILON) return 0.0f;
    return 0.5f;
}

// d(1 - GIoU)/d(edge) from the edge derivatives of the intersection, the predicted area
// and the enclosure. The union moves with the area minus the intersection.
OPENNN_YOLO_INLINE float yolo_edge_gradient(const YoloCiouTerms& t,
                                            float d_intersection, float d_area, float d_enclosing)
{
    const float d_union = d_area - d_intersection;
    const float d_iou = t.union_area > 0.0f
        ? (d_intersection * t.union_area - t.intersection * d_union) / (t.union_area * t.union_area)
        : 0.0f;
    const float d_penalty = t.enclosing_area > 0.0f
        ? (t.union_area * d_enclosing - t.enclosing_area * d_union) / (t.enclosing_area * t.enclosing_area)
        : 0.0f;

    return d_penalty - d_iou;
}

struct YoloBoxGradient
{
    float cx = 0.0f;
    float cy = 0.0f;
    float w = 0.0f;
    float h = 0.0f;
};

// Gradient of 1 - CIoU with respect to the predicted (cx, cy, w, h).
OPENNN_YOLO_INLINE YoloBoxGradient yolo_ciou_gradient(const float* predicted, const float* ground)
{
    const YoloCiouTerms t = yolo_ciou_terms(predicted, ground);

    const float width  = predicted[2];
    const float height = predicted[3];

    const float left_max   = yolo_max_subgradient(t.predicted_left, t.ground_left);
    const float left_min   = 1.0f - left_max;
    const float right_max  = yolo_max_subgradient(t.predicted_right, t.ground_right);
    const float right_min  = 1.0f - right_max;
    const float top_max    = yolo_max_subgradient(t.predicted_top, t.ground_top);
    const float top_min    = 1.0f - top_max;
    const float bottom_max = yolo_max_subgradient(t.predicted_bottom, t.ground_bottom);
    const float bottom_min = 1.0f - bottom_max;

    // The intersection follows the edges only while the boxes overlap on both axes.
    const float overlapping = (t.signed_overlap_width > 0.0f && t.signed_overlap_height > 0.0f) ? 1.0f : 0.0f;

    const float left   = yolo_edge_gradient(t, -overlapping * left_max * t.overlap_height,   -height, -left_min * t.enclosing_height);
    const float right  = yolo_edge_gradient(t,  overlapping * right_min * t.overlap_height,   height,  right_max * t.enclosing_height);
    const float top    = yolo_edge_gradient(t, -overlapping * top_max * t.overlap_width,     -width,  -top_min * t.enclosing_width);
    const float bottom = yolo_edge_gradient(t,  overlapping * bottom_min * t.overlap_width,   width,   bottom_max * t.enclosing_width);

    // Edges to centre and size: left = cx - w/2, right = cx + w/2, likewise in y.
    YoloBoxGradient gradient;
    gradient.cx = left + right;
    gradient.cy = top + bottom;
    gradient.w  = 0.5f * (right - left);
    gradient.h  = 0.5f * (bottom - top);

    // Distance penalty rho^2 / c^2, where c^2 depends on the box through the enclosure.
    const float dew_dcx = right_max - left_min;
    const float dew_dw  = 0.5f * (right_max + left_min);
    const float deh_dcy = bottom_max - top_min;
    const float deh_dh  = 0.5f * (bottom_max + top_min);
    const float inv_c2_squared = 1.0f / (t.c2 * t.c2);

    gradient.cx += (2.0f * t.dx * t.c2 - t.rho2 * 2.0f * t.enclosing_width * dew_dcx) * inv_c2_squared;
    gradient.cy += (2.0f * t.dy * t.c2 - t.rho2 * 2.0f * t.enclosing_height * deh_dcy) * inv_c2_squared;
    gradient.w  -= t.rho2 * 2.0f * t.enclosing_width * dew_dw * inv_c2_squared;
    gradient.h  -= t.rho2 * 2.0f * t.enclosing_height * deh_dh * inv_c2_squared;

    // Aspect penalty alpha * v, with alpha held constant as in the CIoU paper.
    const float diagonal_squared = width * width + height * height + YOLO_EPSILON;
    const float aspect_factor = t.alpha * YOLO_INV_PI2 * 2.0f * t.v_diff / diagonal_squared;

    gradient.w -= aspect_factor * height;
    gradient.h += aspect_factor * width;

    return gradient;
}

// An anchor-based slot's box in image units: the centre offsets count in cells of the
// (square) grid, the size is as predicted.
OPENNN_YOLO_INLINE void yolo_decode_slot_box(const float* raw, float column, float row, float cells, float* box)
{
    box[0] = (raw[0] + column) / cells;
    box[1] = (raw[1] + row) / cells;
    box[2] = raw[2];
    box[3] = raw[3];
}

// Loss terms of a slot that holds an object, before the lambdas.
struct YoloObjectLoss
{
    float box = 0.0f;
    float objectness = 0.0f;
    float classes = 0.0f;
};

OPENNN_YOLO_INLINE YoloObjectLoss yolo_object_slot_loss(const float* output, const float* target,
                                                         float column, float row, float cells,
                                                         int classes_number, bool sigmoid_classes,
                                                         float focal_gamma)
{
    float predicted[4];
    float ground[4];
    yolo_decode_slot_box(output, column, row, cells, predicted);
    yolo_decode_slot_box(target, column, row, cells, ground);

    YoloObjectLoss loss;
    loss.box = 1.0f - yolo_ciou(predicted, ground);

    const float objectness = output[4];
    const float tau = target[4];
    loss.objectness = -(tau * logf(objectness + YOLO_EPSILON)
                        + (1.0f - tau) * logf(1.0f - objectness + YOLO_EPSILON));

    for (int c = 0; c < classes_number; ++c)
    {
        const float probability = output[5 + c];
        const float label = target[5 + c];

        if (sigmoid_classes)
        {
            const float correct_probability = label > 0.5f ? probability : 1.0f - probability;
            const float focal = yolo_pow(1.0f - correct_probability, focal_gamma);
            loss.classes += focal * -(label * logf(probability + YOLO_EPSILON)
                                      + (1.0f - label) * logf(1.0f - probability + YOLO_EPSILON));
        }
        else if (label > 0.0f)
            loss.classes -= logf(probability + YOLO_EPSILON);
    }

    return loss;
}

// scale * o^gamma * ln(1 - o) for a background slot, whose loss is minus this. The scale is
// the no-object lambda, or 1 for the unweighted term.
OPENNN_YOLO_INLINE float yolo_background_log_likelihood(float objectness, float obj_focal_gamma, float scale)
{
    const float weight = obj_focal_gamma > 0.0f ? yolo_pow(objectness, obj_focal_gamma) : 1.0f;

    return scale * weight * logf(1.0f - objectness + YOLO_EPSILON);
}

// Gradient of a slot that holds an object, written into its values. The box terms are
// clipped. The 1/(p(1-p)+eps) factors cancel the sigmoid derivative that the Detection
// layer applies afterwards. Softmax class entries without a label are not written.
OPENNN_YOLO_INLINE void yolo_object_slot_gradient(const float* output, const float* target,
                                                  float column, float row, float cells,
                                                  int classes_number, bool sigmoid_classes,
                                                  float inv_batch, const YoloLambdas& lambdas,
                                                  float* delta)
{
    float predicted[4];
    float ground[4];
    yolo_decode_slot_box(output, column, row, cells, predicted);
    yolo_decode_slot_box(target, column, row, cells, ground);

    const YoloBoxGradient box_gradient = yolo_ciou_gradient(predicted, ground);
    const float box_scale = lambdas.giou * inv_batch;
    const float center_scale = 1.0f / cells;

    delta[0] = box_scale * center_scale * yolo_clip_gradient(box_gradient.cx);
    delta[1] = box_scale * center_scale * yolo_clip_gradient(box_gradient.cy);
    delta[2] = box_scale * yolo_clip_gradient(box_gradient.w);
    delta[3] = box_scale * yolo_clip_gradient(box_gradient.h);

    const float objectness = output[4];
    const float tau = target[4];
    delta[4] = (objectness - tau) / (objectness * (1.0f - objectness) + YOLO_EPSILON) * inv_batch;

    for (int c = 0; c < classes_number; ++c)
    {
        const float probability = output[5 + c];
        const float label = target[5 + c];

        if (sigmoid_classes)
        {
            // Focal factor held constant.
            const float correct_probability = label > 0.5f ? probability : 1.0f - probability;
            const float focal = yolo_pow(1.0f - correct_probability, lambdas.focal_gamma);
            delta[5 + c] = lambdas.cls * focal * (probability - label)
                         / (probability * (1.0f - probability) + YOLO_EPSILON) * inv_batch;
        }
        else if (label > 0.0f)
            delta[5 + c] = -lambdas.cls * label / (probability + YOLO_EPSILON) * inv_batch;
    }
}

// Objectness gradient of a background slot: d/do of -lambda o^gamma ln(1 - o), with both
// arguments floored at eps when gamma > 0.
OPENNN_YOLO_INLINE float yolo_background_slot_gradient(float objectness, float inv_batch, const YoloLambdas& lambdas)
{
    float gradient;

    if (lambdas.obj_focal_gamma == 0.0f)
        gradient = lambdas.noobj * objectness / (objectness * (1.0f - objectness) + YOLO_EPSILON);
    else
    {
        const float complement = fmaxf(1.0f - objectness, YOLO_EPSILON);
        const float floored = fmaxf(objectness, YOLO_EPSILON);
        gradient = lambdas.noobj * yolo_pow(floored, lambdas.obj_focal_gamma - 1.0f)
                 * (-lambdas.obj_focal_gamma * logf(complement) + objectness / complement);
    }

    return gradient * inv_batch;
}

}
