// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/core/normalization.h"
#include "opennn/network/layers/layer.h"

namespace opennn
{

class Normalization3d final : public Layer
{
    enum Forward {Input, Means, InverseDeviations, Sum, Output};
    enum Backward {OutputDelta, InputDelta, ResidualDelta};

public:

    Normalization3d(const Shape& = Shape({0,0}),
                    const string& = "normalization_layer_3d");

    Normalization3d(const Shape&,
                    NormalizationMethod,
                    float epsilon = 1.0e-6f,
                    const string& = "normalization_layer_3d");

    Shape get_input_shape() const noexcept override;
    Shape get_output_shape() const override;

    Index get_sequence_length() const { return sequence_length; }
    Index get_embedding_dimension() const { return embedding_dimension; }

    NormalizationMethod get_method() const { return method; }

    void set_method(NormalizationMethod);

    float get_epsilon() const { return epsilon; }
    void set_epsilon(float);

    Index get_sources_number() const noexcept override { return fuse_add ? 2 : 1; }

    vector<TensorSpec> get_forward_specs(Index) const override;
    vector<TensorSpec> get_backward_specs(Index) const override;
    bool backward_uses_forward_output() const noexcept override { return false; }
    bool backward_uses_input(size_t) const noexcept override { return !fuse_add; }
    bool allows_input_delta_alias() const noexcept override { return fuse_add; }

    vector<ParameterSlot> parameter_slots() override;
    void set_parameters_random() override { set_parameters_glorot(); }
    void set_parameters_glorot() override;

    void forward_propagate(ForwardPropagation&, size_t, ForwardPropagationMode) override;
    void back_propagate(ForwardPropagation&, BackPropagation&, size_t) const override;

    void set_fuse_add(bool on);

    // The parameters are sized by the shape's second dimension and the kernels
    // take the row length from the input's last one: only at rank 2 are they
    // the same dimension.
    bool accepts_input_rank(Index rank) const override { return rank == 2; }

    void apply_input_shape(const Shape&) override;

    void read_JSON_body(const Json*) override;
    void write_JSON_body(Json&) const override;

private:

    Index sequence_length = 0;
    Index embedding_dimension = 0;

    NormalizationMethod method = NormalizationMethod::LayerNorm;
    float epsilon = 1.0e-6f;
    bool fuse_add = false;

    TensorView gamma;
    TensorView beta;
    TensorView gamma_gradient;
    TensorView beta_gradient;
};

}
