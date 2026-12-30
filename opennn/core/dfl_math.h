// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include <cmath>

#ifdef __CUDACC__
#define OPENNN_DFL_INLINE __host__ __device__ __forceinline__
#else
#define OPENNN_DFL_INLINE inline
#endif

// The box an anchor-free cell predicts, written once for the detection decoders, the CPU
// loss and its CUDA kernels.

namespace opennn
{

// (cx, cy, w, h) in image units, aligned so that a kernel moves it in one access.
struct alignas(16) DflBox
{
    float cx, cy, w, h;
};

// Expected bin of a distribution-focal-loss distance: the softmax mean of the bin indices.
// The maximum is the first of the largest logits, as max_element finds it.
OPENNN_DFL_INLINE float dfl_expected_bin(const float* logits, int bins)
{
    float max_logit = logits[0];
    for (int i = 1; i < bins; ++i)
        if (max_logit < logits[i]) max_logit = logits[i];

    float sum = 0.0f;
    float weighted_sum = 0.0f;
    for (int i = 0; i < bins; ++i)
    {
        const float exponential = expf(logits[i] - max_logit);
        sum += exponential;
        weighted_sum += float(i) * exponential;
    }

    return weighted_sum / sum;
}

// The box of a cell: four DFL distances around the cell centre, in grid units; without
// bins (bins <= 1), centre offsets in cells and a raw size.
OPENNN_DFL_INLINE DflBox dfl_cell_box(const float* box_logits, int bins, int column, int row, int grid)
{
    const float inv_g = 1.0f / float(grid);

    if (bins <= 1)
        return {(float(column) + box_logits[0]) * inv_g, (float(row) + box_logits[1]) * inv_g,
                box_logits[2], box_logits[3]};

    const float cell_cx = (float(column) + 0.5f) * inv_g;
    const float cell_cy = (float(row) + 0.5f) * inv_g;
    const float d_l = dfl_expected_bin(box_logits, bins);
    const float d_t = dfl_expected_bin(box_logits + bins, bins);
    const float d_r = dfl_expected_bin(box_logits + 2 * bins, bins);
    const float d_b = dfl_expected_bin(box_logits + 3 * bins, bins);

    return {cell_cx + (d_r - d_l) * inv_g * 0.5f, cell_cy + (d_b - d_t) * inv_g * 0.5f,
            (d_l + d_r) * inv_g, (d_t + d_b) * inv_g};
}

}

#undef OPENNN_DFL_INLINE
