// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/network/layers/layer.h"

namespace opennn
{

class NonMaxSuppression final : public Layer
{
public:

    NonMaxSuppression(const Shape& = {},
                      Index boxes_per_cell = 1,
                      float confidence_threshold = 0.5f,
                      float iou_threshold = 0.4f,
                      const string& = "non_max_suppression_layer");

    Shape get_output_shape() const override;

    void set(const Shape&,
             Index,
             float,
             float,
             const string&);

    bool accepts_input_rank(Index rank) const override { return is_one_of(rank, 3); }

    void on_compute_dtype_changed() override { require_fp32_compute(); }

    void apply_input_shape(const Shape&) override;

    float get_confidence_threshold() const { return confidence_threshold; }
    void  set_confidence_threshold(float);

    void forward_propagate(ForwardPropagation&, size_t, ForwardPropagationMode) override;

    void read_JSON_body(const Json*) override;
    void write_JSON_body(Json&) const override;

private:

    Index boxes_per_cell = 1;
    Index classes_number = 0;
    float confidence_threshold = 0.5f;
    float iou_threshold = 0.4f;

    void apply(const TensorView&, TensorView&) const;
};

}
