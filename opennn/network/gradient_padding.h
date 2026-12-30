// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

namespace opennn
{

// Half-open ranges within one FP32 gradient slice. A bias and a weight
// tensor need at most two ranges. More complex layouts use explicit clearing.
struct GradientPadding
{
    int begin = 0;
    int end = 0;
    int second_begin = 0;
    int second_end = 0;
};

}
