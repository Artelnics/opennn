// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/core/box_geometry.h"

namespace opennn
{

enum class DetectionHeadKind { AnchorBased, AnchorFree };
enum class DetectionClassActivation { Softmax, Sigmoid };

struct DetectionHeadMetadata
{
    DetectionHeadKind kind = DetectionHeadKind::AnchorBased;
    Index boxes_per_cell = 1;
    Index classes_number = 0;
    Index regression_bins = 1;
    DetectionClassActivation class_activation = DetectionClassActivation::Softmax;

    bool is_anchor_free() const noexcept { return kind == DetectionHeadKind::AnchorFree; }
    bool uses_sigmoid_classes() const noexcept { return class_activation == DetectionClassActivation::Sigmoid; }
};

class DetectionHeadEndpoint
{
public:
    virtual ~DetectionHeadEndpoint() = default;

    virtual DetectionHeadMetadata get_detection_head_metadata() const noexcept = 0;
};

}
