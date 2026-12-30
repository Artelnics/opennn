// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/core/tensor_types.h"

namespace opennn
{

struct SlotQuantization { Index channels = 0; int axis = 0; };

// Returned by value when inspecting or binding a layer. The pointers refer
// to the layer's current members and are never stored across copies.
struct ParameterSlot
{
    TensorView* parameter = nullptr;
    TensorView* gradient = nullptr;
    TensorSpec spec;
    bool present = true;
    SlotQuantization quantization = {};
    TensorView* scale = nullptr;
};

}
