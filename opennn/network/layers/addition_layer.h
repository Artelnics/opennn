// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/network/layers/layer.h"

namespace opennn
{

class Addition final : public Layer
{
public:

    Addition(const Shape& = {}, const string& = "", Index num_inputs = 2);

    Shape get_output_shape() const noexcept override { return input_shape; }

    vector<TensorSpec> get_backward_specs(Index) const override;

    // The backward copies the output delta to each input, reading nothing
    // else; the planner may give two inputs one delta.
    bool backward_uses_forward_output() const noexcept override { return false; }
    bool backward_uses_input(size_t) const noexcept override { return false; }
    bool preserves_output_delta_during_backward() const noexcept override { return true; }
    bool allows_input_delta_alias() const noexcept override { return true; }

    void forward_propagate(ForwardPropagation&, size_t, ForwardPropagationMode) override;
    void back_propagate(ForwardPropagation&, BackPropagation&, size_t) const override;

    void set(const Shape&, const string&, Index);
    bool accepts_input_rank(Index rank) const override { return is_one_of(rank, 1, 2, 3); }

    Index get_sources_number() const noexcept override { return inputs_number; }

    void read_JSON_body(const Json*) override;
    void write_JSON_body(Json&) const override;

private:

    Index inputs_number = 2;
};

}
