// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/network/layers/layer.h"

namespace opennn
{

class Upsampling final : public Layer
{
public:

    Upsampling(const Shape& = {},
               Index scale_factor = 2,
               const string& = "upsampling_layer");

    Shape get_output_shape() const override;

    void forward_propagate(ForwardPropagation&, size_t, ForwardPropagationMode) override;
    void back_propagate(ForwardPropagation&, BackPropagation&, size_t) const override;

    // Writes the upsampled input with output_channels values per output pixel,
    // its own first: a whole output, or its channels of a wider one.
    void upsample(const TensorView& input, float* output, Index output_channels) const;

    // The backward sums the output delta and reads nothing else.
    bool backward_uses_forward_output() const noexcept override { return false; }
    bool backward_uses_input(size_t) const noexcept override { return false; }

    void set(const Shape&, Index, const string&);
    bool accepts_input_rank(Index rank) const override { return is_one_of(rank, 3); }

    void on_compute_dtype_changed() override { require_fp32_compute(); }

    void apply_input_shape(const Shape& new_input_shape) override { set(new_input_shape, scale_factor, label); }
    void set_scale_factor(Index);

    void read_JSON_body(const Json*) override;
    void write_JSON_body(Json&) const override;

private:

    Index scale_factor = 2;
};

}
