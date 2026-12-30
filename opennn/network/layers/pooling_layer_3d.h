// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/network/layers/layer.h"
#include "opennn/network/layers/pooling_method.h"

namespace opennn
{

void average_pooling_3d_backward(const TensorView&, const TensorView&, TensorView&, SequenceLengths);

class Pooling3d final : public Layer
{
public:

    Pooling3d(const Shape& = {0, 0},
              const PoolingMethod& = PoolingMethod::MaxPooling,
              const string& = "sequence_pooling_layer");

    Shape get_output_shape() const override { return {get_input_features()}; }

    Index get_sequence_length() const { return input_shape[0]; }
    Index get_input_features() const { return input_shape[1]; }

    PoolingMethod get_pooling_method() const { return method; }

    vector<TensorSpec> get_forward_specs(Index) const override;

    // Max and first-token pooling send each delta to the step they selected;
    // only an average without exported lengths reads its input again.
    bool backward_uses_forward_output() const noexcept override { return false; }
    bool backward_uses_input(size_t) const noexcept override { return method == PoolingMethod::AveragePooling; }

    void forward_propagate(ForwardPropagation&, size_t, ForwardPropagationMode) override;
    void back_propagate(ForwardPropagation&, BackPropagation&, size_t) const override;

    void set(const Shape&, const PoolingMethod&, const string&);

    bool accepts_input_rank(Index rank) const override { return is_one_of(rank, 2); }

    void apply_input_shape(const Shape& new_input_shape) override
    {
        set(new_input_shape, method, get_label());
    }

    void set_pooling_method(PoolingMethod);
    void set_pooling_method(const string&);

    void read_JSON_body(const Json*) override;
    void write_JSON_body(Json&) const override;

private:

    PoolingMethod method = PoolingMethod::MaxPooling;

    enum Forward { Input, MaximalIndices, Output };
};

}
