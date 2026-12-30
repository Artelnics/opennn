// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/core/tensor_types.h"
#include "opennn/core/json.h"

namespace opennn
{

// In place: values, mask, rate.
void dropout_forward(TensorView&, TensorView&, float);
// Out of place: input, output, mask, rate. It draws what the in-place one
// draws, and at rate 0 it copies.
void dropout_forward(const TensorView&, TensorView&, TensorView&, float);
void dropout_backward(TensorView&, const TensorView&, float);

struct Dropout
{
    float rate = 0.0f;

    bool active() const noexcept { return rate > 0.0f; }

    void set_rate(float);

    void to_JSON(Json&) const;
    void from_JSON(const Json*);
};

}
