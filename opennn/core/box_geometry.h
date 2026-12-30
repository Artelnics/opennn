// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include <array>

#include "opennn/core/dfl_math.h"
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

// The boxes of an anchor-based head whose objectness times best class probability reaches
// the threshold, which a NaN score does not, appended as (cx, cy, w, h, score, class) in
// image units. The head holds rows x columns cells of boxes_per_cell boxes, each x, y, w,
// h, objectness and the class probabilities; a tie keeps the first class.
inline void append_anchor_candidates(const float* head, Index rows, Index columns,
                                     Index boxes_per_cell, Index classes_number,
                                     float confidence_threshold,
                                     vector<std::array<float, 6>>& candidates)
{
    const Index values_per_box = 5 + classes_number;

    for (Index row = 0; row < rows; ++row)
        for (Index column = 0; column < columns; ++column)
            for (Index box = 0; box < boxes_per_cell; ++box)
            {
                const float* values = head + ((row * columns + column) * boxes_per_cell + box) * values_per_box;
                const float* best = max_element(values + 5, values + 5 + classes_number);
                const float score = values[4] * *best;
                if (!(score >= confidence_threshold)) continue;

                candidates.push_back({(float(column) + values[0]) / float(columns),
                                      (float(row) + values[1]) / float(rows),
                                      values[2],
                                      values[3],
                                      score,
                                      float(best - (values + 5))});
            }
}

// dfl_expected_bin and dfl_cell_box (dfl_math.h) for the decoders' Index arguments.
inline float dfl_decode(const float* logits, Index reg_max)
{
    return dfl_expected_bin(logits, int(reg_max));
}

inline std::array<float, 4> dfl_decode_box(const float* box_logits, Index reg_max, Index column, Index row, Index grid)
{
    const DflBox box = dfl_cell_box(box_logits, int(reg_max), int(column), int(row), int(grid));
    return {box.cx, box.cy, box.w, box.h};
}

}
