// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include <cfloat>
#include <cmath>
#include <cstring>

#include "opennn/core/dfl_math.h"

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

// The epsilon of the CIoU denominators and of the anchor-based logarithms and divisions.
constexpr float YOLO_EPSILON        = 1e-7f;
constexpr float YOLO_CORNER_EPSILON = 1e-6f;
constexpr float YOLO_GRADIENT_CLIP  = 10.0f;
constexpr float YOLO_INV_PI2        = 4.0f / (3.14159265f * 3.14159265f);

// powf(x, 0) is 1 for every x, but __powf(0, 0) is NaN, and a class predicted right with
// certainty meets that base under the default exponent 0.
OPENNN_YOLO_INLINE float yolo_pow(float base, float exponent)
{
#ifdef __CUDA_ARCH__
    return exponent == 0.0f ? 1.0f : __powf(base, exponent);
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
// clipped. The objectness and sigmoid-class entries are gradients with respect to their
// logits, which the detection heads pass through when the loss sets
// BackPropagation::logit_output_delta: a saturated sigmoid keeps p - y. Softmax class entries
// without a label are not written.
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
    delta[4] = (objectness - tau) * inv_batch;

    for (int c = 0; c < classes_number; ++c)
    {
        const float probability = output[5 + c];
        const float label = target[5 + c];

        if (sigmoid_classes)
        {
            // Focal factor held constant.
            const float correct_probability = label > 0.5f ? probability : 1.0f - probability;
            const float focal = yolo_pow(1.0f - correct_probability, lambdas.focal_gamma);
            delta[5 + c] = lambdas.cls * focal * (probability - label) * inv_batch;
        }
        else if (label > 0.0f)
            delta[5 + c] = -lambdas.cls * label / (probability + YOLO_EPSILON) * inv_batch;
    }
}

// Objectness gradient of a background slot with respect to its logit: of -lambda o^gamma
// ln(1 - o), lambda o^gamma (o - gamma (1 - o) ln(1 - o)), with the power's base and the
// logarithm's argument floored at eps when gamma > 0.
OPENNN_YOLO_INLINE float yolo_background_slot_gradient(float objectness, float inv_batch, const YoloLambdas& lambdas)
{
    float gradient = objectness;

    if (lambdas.obj_focal_gamma != 0.0f)
    {
        const float complement = 1.0f - objectness;
        gradient = yolo_pow(fmaxf(objectness, YOLO_EPSILON), lambdas.obj_focal_gamma)
                 * (objectness - lambdas.obj_focal_gamma * complement * logf(fmaxf(complement, YOLO_EPSILON)));
    }

    return lambdas.noobj * gradient * inv_batch;
}

// The anchor-free (YOLOv8) loss. A head holds, for each of batch images, grid x grid cells of
// 4 * bins box values (four DFL distributions, or with one bin four sigmoid outputs) and the
// class probabilities. An image has slots target boxes: cx, cy, w, h and the class plus one.
struct YoloV8Head
{
    int batch = 0;
    int grid = 0;
    int bins = 1;
    int classes = 0;
    int slots = 0;

    OPENNN_YOLO_INLINE int cells() const { return grid * grid; }
    OPENNN_YOLO_INLINE int channels() const { return 4 * bins + classes; }
};

// The task-aligned assignment gives each box its ten best candidate cells.
constexpr int YOLO_TAL_TOP_K = 10;

// The epsilon of the class and DFL logarithms; the assignment's IoU keeps YOLO_EPSILON.
constexpr float YOLO_V8_LOG_EPSILON = FLT_EPSILON;

// A slot holds a box when its class field reaches 0.5, which a NaN field does not.
OPENNN_YOLO_INLINE bool yolo_v8_box_present(const float* ground)
{
    return ground[4] >= 0.5f;
}

// The class of a present slot; a field past the head's classes gives classes, no channel.
OPENNN_YOLO_INLINE int yolo_v8_box_class(const float* ground, int classes)
{
    return ground[4] < float(classes) + 1.0f ? int(ground[4]) - 1 : classes;
}

// The overlap of two intervals given by centre and size, compared as std::min and std::max
// compare with the predicted interval first: a NaN predicted edge overlaps nothing and a NaN
// target edge is passed over.
OPENNN_YOLO_INLINE float yolo_tal_overlap(float a_centre, float a_size, float b_centre, float b_size)
{
    const float a_high = a_centre + a_size * 0.5f;
    const float b_high = b_centre + b_size * 0.5f;
    const float a_low = a_centre - a_size * 0.5f;
    const float b_low = b_centre - b_size * 0.5f;
    const float overlap = (b_high < a_high ? b_high : a_high) - (a_low < b_low ? b_low : a_low);
    return 0.0f < overlap ? overlap : 0.0f;
}

// The IoU that ranks a box's candidates and is its owner's class target. The union is two
// fused multiply-adds, so that every compiler ranks the cells alike.
OPENNN_YOLO_INLINE float yolo_tal_iou(const DflBox& predicted, const float* ground)
{
    const float intersection = yolo_tal_overlap(predicted.cx, predicted.w, ground[0], ground[2])
                             * yolo_tal_overlap(predicted.cy, predicted.h, ground[1], ground[3]);
    return intersection / (fmaf(predicted.w, predicted.h, fmaf(ground[2], ground[3], -intersection))
                           + YOLO_EPSILON);
}

// The first and one past the last cell, along an axis of grid cells, whose centre can lie
// strictly between low and high: a cell wider on each side than yolo_tal_inside needs,
// which then decides. A NaN bound gives the whole axis, as that test keeps every centre.
OPENNN_YOLO_INLINE int yolo_tal_first(float low, int grid)
{
    const float t = low * float(grid) - 0.5f;
    return t > 0.0f ? (t < float(grid) ? int(t) : grid) : 0;
}

OPENNN_YOLO_INLINE int yolo_tal_end(float high, int grid)
{
    const float t = high * float(grid) + 0.5f;
    return t < float(grid) ? (t > 0.0f ? int(t) + 1 : 0) : grid;
}

OPENNN_YOLO_INLINE bool yolo_tal_inside(float centre, float low, float high)
{
    return !(centre <= low || centre >= high);
}

// A candidate packed for a maximum: the IoU's bits over the complemented index, so that the
// larger IoU wins and then the lower index. Assignment IoUs are +0 or positive, whose bits
// order as their values; -0 packs as +0, and the key 0 stands for no candidate.
OPENNN_YOLO_INLINE unsigned long long yolo_tal_key(float iou, int index)
{
    const float value = iou + 0.0f;
    unsigned int bits = 0;
    memcpy(&bits, &value, sizeof(bits));
    return (static_cast<unsigned long long>(bits) << 32) | (0xFFFFFFFFu - static_cast<unsigned int>(index));
}

OPENNN_YOLO_INLINE float yolo_tal_key_iou(unsigned long long key)
{
    const unsigned int bits = static_cast<unsigned int>(key >> 32);
    float iou = 0.0f;
    memcpy(&iou, &bits, sizeof(iou));
    return iou;
}

OPENNN_YOLO_INLINE int yolo_tal_key_index(unsigned long long key)
{
    return static_cast<int>(0xFFFFFFFFu - static_cast<unsigned int>(key));
}

// A box's best candidates, largest key first, whatever order the cells come in. A NaN IoU
// never ranks, nor a negative one, which only a box of negative size gives.
struct YoloTalTop
{
    int count = 0;
    unsigned long long key[YOLO_TAL_TOP_K];

    OPENNN_YOLO_INLINE void offer(float iou, int cell)
    {
        if (!(iou >= 0.0f)) return;

        const unsigned long long candidate = yolo_tal_key(iou, cell);
        if (count == YOLO_TAL_TOP_K && !(key[count - 1] < candidate)) return;

        int i = count < YOLO_TAL_TOP_K ? count++ : count - 1;
        for (; i > 0 && key[i - 1] < candidate; --i)
            key[i] = key[i - 1];
        key[i] = candidate;
    }
};

// visit(cell) for the candidates of a target slot, the cells whose centre lies strictly inside
// its box, row by row. An empty slot has none.
template<typename Visit>
OPENNN_YOLO_INLINE void yolo_tal_candidates(const YoloV8Head& head, const float* ground, Visit&& visit)
{
    if (!yolo_v8_box_present(ground)) return;

    const int grid = head.grid;
    const float inv_g = 1.0f / float(grid);
    const float left = ground[0] - ground[2] * 0.5f;
    const float right = ground[0] + ground[2] * 0.5f;
    const float top = ground[1] - ground[3] * 0.5f;
    const float bottom = ground[1] + ground[3] * 0.5f;

    const int first_column = yolo_tal_first(left, grid);
    const int end_column = yolo_tal_end(right, grid);
    const int end_row = yolo_tal_end(bottom, grid);

    for (int row = yolo_tal_first(top, grid); row < end_row; ++row)
    {
        if (!yolo_tal_inside((float(row) + 0.5f) * inv_g, top, bottom)) continue;

        for (int column = first_column; column < end_column; ++column)
            if (yolo_tal_inside((float(column) + 0.5f) * inv_g, left, right))
                visit(row * grid + column);
    }
}

// The best candidates of a target slot among the boxes its image's cells predict.
OPENNN_YOLO_INLINE YoloTalTop yolo_tal_top(const YoloV8Head& head, const DflBox* boxes, const float* ground)
{
    YoloTalTop best;
    yolo_tal_candidates(head, ground, [&](int cell) { best.offer(yolo_tal_iou(boxes[cell], ground), cell); });
    return best;
}

// std::clamp's rule, under which a NaN passes.
OPENNN_YOLO_INLINE float yolo_clamp(float value, float low, float high)
{
    return value < low ? low : (high < value ? high : value);
}

// The DFL targets of a cell: the distances from its centre to its box's left, top, right and
// bottom edges, in grid units, clamped to the bins.
OPENNN_YOLO_INLINE void yolo_dfl_targets(const float* ground, int column, int row, int grid, int bins,
                                         float* distance)
{
    const float inv_g = 1.0f / float(grid);
    const float cell_cx = (float(column) + 0.5f) * inv_g;
    const float cell_cy = (float(row) + 0.5f) * inv_g;
    const float last = float(bins - 1);

    distance[0] = yolo_clamp((cell_cx - (ground[0] - ground[2] * 0.5f)) * float(grid), 0.0f, last);
    distance[1] = yolo_clamp((cell_cy - (ground[1] - ground[3] * 0.5f)) * float(grid), 0.0f, last);
    distance[2] = yolo_clamp(((ground[0] + ground[2] * 0.5f) - cell_cx) * float(grid), 0.0f, last);
    distance[3] = yolo_clamp(((ground[1] + ground[3] * 0.5f) - cell_cy) * float(grid), 0.0f, last);
}

// The lower of the two bins a DFL target lies between; a NaN target gives bin 0.
OPENNN_YOLO_INLINE int yolo_dfl_lower_bin(float target, int bins)
{
    return target >= float(bins - 2) ? bins - 2 : (target >= 1.0f ? int(target) : 0);
}

// The DFL loss of one side, split between the two bins around its target distance, and with
// dlogit the side's logit gradient: the DFL term, and the box term through the softmax mean,
// box_derivative being the scaled box loss's derivative with respect to the side's distance.
// The probabilities are recomputed rather than stored.
OPENNN_YOLO_INLINE float yolo_dfl_side(const float* logits, int bins, float target,
                                       float dfl_scale, float box_derivative, float* dlogit)
{
    float max_logit = logits[0];
    for (int i = 1; i < bins; ++i)
        if (max_logit < logits[i]) max_logit = logits[i];

    float sum = 0.0f;
    for (int i = 0; i < bins; ++i) sum += expf(logits[i] - max_logit);

    const int lower = yolo_dfl_lower_bin(target, bins);
    const float lower_weight = float(lower + 1) - target;
    const float upper_weight = target - float(lower);
    const float lower_probability = expf(logits[lower] - max_logit) / sum;
    const float upper_probability = expf(logits[lower + 1] - max_logit) / sum;
    const float loss = -(lower_weight * logf(lower_probability + YOLO_V8_LOG_EPSILON)
                         + upper_weight * logf(upper_probability + YOLO_V8_LOG_EPSILON));
    if (!dlogit) return loss;

    float expected = 0.0f;
    for (int i = 0; i < bins; ++i) expected += float(i) * (expf(logits[i] - max_logit) / sum);

    for (int i = 0; i < bins; ++i)
    {
        const float p = expf(logits[i] - max_logit) / sum;
        const float weight = i == lower ? lower_weight : (i == lower + 1 ? upper_weight : 0.0f);
        dlogit[i] = dfl_scale * (p - weight) + box_derivative * p * (float(i) - expected);
    }

    return loss;
}

// The lambda-weighted box terms of a cell a target box owns: 1 - CIoU and, with bins, the DFL
// loss of its four sides. With delta, their gradient: the clipped CIoU gradient straight onto
// the four sigmoid box outputs, or through each side's softmax mean onto its logits.
OPENNN_YOLO_INLINE float yolo_v8_box_loss(const YoloV8Head& head, const float* output, const DflBox& box,
                                          const float* ground, int cell, const YoloLambdas& lambdas,
                                          float inv_batch, float* delta)
{
    const float predicted[4] = {box.cx, box.cy, box.w, box.h};
    const float loss = lambdas.giou * (1.0f - yolo_ciou(predicted, ground));
    if (!delta && head.bins <= 1) return loss;

    const float inv_g = 1.0f / float(head.grid);
    const float box_scale = lambdas.giou * inv_batch;
    YoloBoxGradient gradient;
    if (delta) gradient = yolo_ciou_gradient(predicted, ground);
    const float cx = yolo_clip_gradient(gradient.cx);
    const float cy = yolo_clip_gradient(gradient.cy);
    const float w = yolo_clip_gradient(gradient.w);
    const float h = yolo_clip_gradient(gradient.h);

    if (head.bins <= 1)
    {
        delta[0] = box_scale * inv_g * cx;
        delta[1] = box_scale * inv_g * cy;
        delta[2] = box_scale * w;
        delta[3] = box_scale * h;
        return loss;
    }

    float distance[4];
    yolo_dfl_targets(ground, cell % head.grid, cell / head.grid, head.grid, head.bins, distance);
    const float d_ciou_dd[4] = {cx * (-inv_g * 0.5f) + w * inv_g,
                                cy * (-inv_g * 0.5f) + h * inv_g,
                                cx * (inv_g * 0.5f) + w * inv_g,
                                cy * (inv_g * 0.5f) + h * inv_g};

    float dfl = 0.0f;
    for (int side = 0; side < 4; ++side)
        dfl += yolo_dfl_side(output + side * head.bins, head.bins, distance[side], lambdas.dfl * inv_batch,
                             box_scale * d_ciou_dd[side], delta ? delta + side * head.bins : nullptr);

    return loss + lambdas.dfl * dfl;
}

// The lambda-weighted class terms of a cell: -q ln p for its owner's class and
// -p^gamma ln(1 - p) for every other. With delta, their gradients with respect to the logits,
// which the detection heads pass through: -q (1 - p) and p^gamma (p - gamma (1 - p) ln(1 - p)).
// powf, unlike __powf, keeps 0^0 = 1; gamma 0 skips it.
OPENNN_YOLO_INLINE float yolo_v8_class_loss(const float* probabilities, int classes, int owner_class, float q,
                                            const YoloLambdas& lambdas, float inv_batch, float* delta)
{
    const float gamma = lambdas.focal_gamma;
    const float scale = lambdas.cls * inv_batch;
    float loss = 0.0f;

    for (int c = 0; c < classes; ++c)
    {
        const float p = probabilities[c];
        if (c == owner_class)
        {
            loss -= q * logf(p + YOLO_V8_LOG_EPSILON);
            if (delta) delta[c] = scale * (-q * (1.0f - p));
            continue;
        }

        const float power = gamma == 0.0f ? 1.0f : powf(p, gamma);
        const float log_complement = logf(1.0f - p + YOLO_V8_LOG_EPSILON);
        loss -= power * log_complement;
        if (delta) delta[c] = scale * (power * (p - gamma * (1.0f - p) * log_complement));
    }

    return lambdas.cls * loss;
}

// The lambda-weighted loss of a cell, given its predicted box, its image's target slots and
// the owner key the assignment left it, 0 for none. With delta, the gradient of every channel
// of the cell, so that the deltas need no clearing; the loss is the same either way.
OPENNN_YOLO_INLINE float yolo_v8_cell_loss(const YoloV8Head& head, const float* output, const DflBox& box,
                                           const float* targets, unsigned long long owner, int cell,
                                           const YoloLambdas& lambdas, float inv_batch, float* delta)
{
    const int box_channels = 4 * head.bins;
    int owner_class = -1;
    float q = 0.0f;
    float loss = 0.0f;

    if (owner != 0)
    {
        const float* ground = targets + 5 * yolo_tal_key_index(owner);
        owner_class = yolo_v8_box_class(ground, head.classes);
        q = yolo_tal_key_iou(owner);
        loss = yolo_v8_box_loss(head, output, box, ground, cell, lambdas, inv_batch, delta);
    }
    else if (delta)
        for (int i = 0; i < box_channels; ++i) delta[i] = 0.0f;

    return loss + yolo_v8_class_loss(output + box_channels, head.classes, owner_class, q, lambdas, inv_batch,
                                     delta ? delta + box_channels : nullptr);
}

}
