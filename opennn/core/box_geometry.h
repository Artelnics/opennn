// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include <array>

#include "opennn/core/opennn_types.h"

// Detection-box geometry shared by the YOLO dataset decoders, the detection layers and the
// YOLO loss. Boxes are (cx, cy, w, h) in image units.

namespace opennn
{

// Boxes are (cx, cy, w, h, score, class); an empty union gives 0.
inline float yolo_box_iou(const std::array<float, 6>& a, const std::array<float, 6>& b)
{
    const float a_left = a[0] - 0.5f * a[2];
    const float a_top = a[1] - 0.5f * a[3];
    const float a_right = a[0] + 0.5f * a[2];
    const float a_bottom = a[1] + 0.5f * a[3];

    const float b_left = b[0] - 0.5f * b[2];
    const float b_top = b[1] - 0.5f * b[3];
    const float b_right = b[0] + 0.5f * b[2];
    const float b_bottom = b[1] + 0.5f * b[3];

    const float inter_w = max(0.0f, min(a_right, b_right) - max(a_left, b_left));
    const float inter_h = max(0.0f, min(a_bottom, b_bottom) - max(a_top, b_top));
    const float inter = inter_w * inter_h;

    const float area = a[2] * a[3] + b[2] * b[3] - inter;

    return area > 0.0f ? inter / area : 0.0f;
}

inline void suppress_yolo_overlaps(vector<std::array<float, 6>>& candidates, float iou_threshold)
{
    ranges::sort(candidates, greater<>{}, [](const auto& box) { return box[4]; });
    auto kept_end = candidates.begin();
    for (const auto& candidate : candidates)
    {
        const auto overlaps = [&](const auto& kept)
        {
            return Index(kept[5]) == Index(candidate[5]) && yolo_box_iou(candidate, kept) > iou_threshold;
        };
        if (std::none_of(candidates.begin(), kept_end, overlaps))
            *kept_end++ = candidate;
    }
    candidates.erase(kept_end, candidates.end());
}

// Expected bin of a distribution-focal-loss distance: the softmax mean of the bin indices.
inline float dfl_decode(const float* logits, Index reg_max)
{
    const float max_logit = *max_element(logits, logits + reg_max);

    float sum = 0.0f;
    float weighted_sum = 0.0f;
    for (Index i = 0; i < reg_max; ++i)
    {
        const float exponential = expf(logits[i] - max_logit);
        sum += exponential;
        weighted_sum += float(i) * exponential;
    }

    return weighted_sum / sum;
}

// The box an anchor-free cell predicts: four DFL distances around the cell centre, in grid
// units; without bins (reg_max <= 1), centre offsets in cells and a raw size.
inline std::array<float, 4> dfl_decode_box(const float* box_logits, Index reg_max, Index column, Index row, Index grid)
{
    const float inv_g = 1.0f / float(grid);

    if (reg_max <= 1)
        return {(float(column) + box_logits[0]) * inv_g, (float(row) + box_logits[1]) * inv_g,
                box_logits[2], box_logits[3]};

    const float cell_cx = (float(column) + 0.5f) * inv_g;
    const float cell_cy = (float(row) + 0.5f) * inv_g;
    const float d_l = dfl_decode(box_logits, reg_max);
    const float d_t = dfl_decode(box_logits + reg_max, reg_max);
    const float d_r = dfl_decode(box_logits + 2 * reg_max, reg_max);
    const float d_b = dfl_decode(box_logits + 3 * reg_max, reg_max);

    return {cell_cx + (d_r - d_l) * inv_g * 0.5f, cell_cy + (d_b - d_t) * inv_g * 0.5f,
            (d_l + d_r) * inv_g, (d_t + d_b) * inv_g};
}

}
