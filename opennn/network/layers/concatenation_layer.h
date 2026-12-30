// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/network/layers/layer.h"

namespace opennn
{

class Upsampling;

class Concatenation final : public Layer
{
public:

    Concatenation(const Shape& = {},
                  const vector<Index>& per_input_channels = {},
                  const string& = "concatenation_layer");

    Shape get_output_shape() const override;

    Index get_sources_number() const noexcept override { return ssize(input_channels); }

    vector<TensorSpec> get_backward_specs(Index) const override;

    // The backward only splits the output delta into the input deltas.
    bool backward_uses_forward_output() const noexcept override { return false; }
    bool backward_uses_input(size_t) const noexcept override { return false; }

    void forward_propagate(ForwardPropagation&, size_t, ForwardPropagationMode) override;
    void back_propagate(ForwardPropagation&, BackPropagation&, size_t) const override;

    // The inference step of the Upsampling before this layer and this layer:
    // the upsampled values go straight into their channels of the output, so
    // the Upsampling's own output is never written. False, doing nothing, when
    // that output is not an input or its channels are not that input's.
    bool forward_propagate_with_upsampling(ForwardPropagation&, size_t layer,
                                           const Upsampling&, size_t upsampling_layer) const;

    void set(const Shape&, const vector<Index>&, const string&);
    bool accepts_input_rank(Index rank) const override { return is_one_of(rank, 3); }

    void on_compute_dtype_changed() override { require_fp32_compute(); }

    void read_JSON_body(const Json*) override;
    void write_JSON_body(Json&) const override;

private:

    vector<Index> input_channels;
};

}
