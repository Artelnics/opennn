// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/network/layers/layer.h"
#include "opennn/network/operators/operator.h"

namespace opennn
{

class AdditionOperator : public Operator
{
public:
    void forward_propagate(ForwardPropagation&, size_t, ForwardPropagationMode) override;
    void back_propagate(ForwardPropagation&, BackPropagation&, size_t) const override;
};

class Addition final : public Layer
{
public:

    Addition(const Shape& = {}, const string& = "", Index num_inputs = 2);

    Shape get_output_shape() const noexcept override { return input_shape; }

    vector<TensorSpec> get_backward_specs(Index) const override;

    void set(const Shape&, const string&, Index);
    bool accepts_input_rank(Index rank) const override { return is_one_of(rank, 2, 3); }

    void apply_input_shape(const Shape& shape) override { set(shape, label, inputs_number); }

    Index get_sources_number() const noexcept override { return inputs_number; }

    void read_JSON_body(const Json*) override;
    void write_JSON_body(Json&) const override;

private:

    AdditionOperator add;

    Index inputs_number = 2;
};

}
