// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/network/detection_head.h"
#include "opennn/network/layers/layer.h"

namespace opennn
{

class DetectionV8 final : public Layer, public DetectionHeadEndpoint
{
public:

    DetectionV8(const Shape& = {}, const string& = "detection_v8");
    DetectionV8(const Shape&, Index reg_max, const string& = "detection_v8");

    Shape get_output_shape() const override { return input_shape; }
    Index get_classes_number() const { return classes_number; }
    DetectionHeadMetadata get_detection_head_metadata() const noexcept override
    {
        return {DetectionHeadKind::AnchorFree, 1, classes_number, reg_max, DetectionClassActivation::Sigmoid};
    }

    void set(const Shape&, Index reg_max, const string&);
    bool accepts_input_rank(Index rank) const override { return is_one_of(rank, 3); }

    void on_compute_dtype_changed() override { require_fp32_compute(); }

    void apply_input_shape(const Shape& new_input_shape) override { set(new_input_shape, reg_max, label); }

    bool backward_uses_input(size_t) const noexcept override { return false; }

    void forward_propagate(ForwardPropagation&, size_t, ForwardPropagationMode) override;
    void back_propagate(ForwardPropagation&, BackPropagation&, size_t) const override;

    void read_JSON_body(const Json*) override;
    void write_JSON_body(Json&) const override;

private:

    Index classes_number = 0;
    Index reg_max = 1;

    // The first sigmoid channel: the DFL logits stay raw, and without bins the box goes
    // through the sigmoid with the classes.
    Index sigmoid_start() const noexcept { return reg_max > 1 ? 4 * reg_max : 0; }
};

}
