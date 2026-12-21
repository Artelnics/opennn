// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

//   Test-side helpers for verifying analytical gradients against finite
//   differences. Not part of the runtime library.

#pragma once

#include "opennn/core/pch.h"
#include "opennn/training/loss.h"

namespace opennn
{

// Central-difference step for a value: 2^-10, scaled by |x| beyond 1.
float   central_difference_step(float x);

float   calculate_numerical_error(Loss& loss);
VectorR calculate_gradient(Loss& loss);

// A larger step_scale reduces the rounding noise of the difference, for smooth
// networks whose loss sums many terms. Keep 1 near activation kinks.
VectorR calculate_numerical_gradient(Loss& loss, float step_scale = 1.0f);

}
