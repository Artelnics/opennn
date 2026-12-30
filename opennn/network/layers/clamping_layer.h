// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/network/layers/layer.h"

namespace opennn
{

class Clamping final : public Layer
{
public:

    enum class ClampingMethod { NoClamping, Clamping };

    Clamping(const Shape& = {0},
             ClampingMethod = ClampingMethod::Clamping,
             const string& = "clamping_layer");

    Shape get_output_shape() const noexcept override { return input_shape; }

    const ClampingMethod& get_clamping_method() const noexcept { return method; }

    VectorR get_lower_bounds() const { return Map<const VectorR>(lower_bounds.data(), ssize(lower_bounds)); }
    VectorR get_upper_bounds() const { return Map<const VectorR>(upper_bounds.data(), ssize(upper_bounds)); }

    void set(const Shape& = {0},
             ClampingMethod = ClampingMethod::Clamping,
             const string& = "clamping_layer");

    bool accepts_input_rank(Index rank) const override { return is_one_of(rank, 1, 2, 3); }
    bool allows_successors() const noexcept override { return false; }

    void apply_input_shape(const Shape&) override;

    void set_clamping_method(const ClampingMethod&);
    void set_clamping_method(const string&);

    void set_lower_bound(Index, float);

    void set_upper_bound(Index, float);

    // Frozen with NoClamping, the layer computes nothing: it plans no output, and
    // the network's output is the layer's input. A trainable one keeps its output,
    // the one the loss reads, in the compute dtype of the deltas the loss writes.
    bool is_passthrough() const noexcept
    {
        return method == ClampingMethod::NoClamping && !get_is_trainable();
    }

    // Physical outputs, in FP32 whatever the compute dtype, as an Unscaling
    // writes them. A trainable layer's stay in the compute dtype: the loss
    // reads them and writes its deltas in that dtype.
    vector<TensorSpec> get_forward_specs(Index) const override;

    float* link_states(float*, Device) override;

    // Writes the output it was planned with, whatever the method is now. Planned as a
    // passthrough, it throws once it clamps or trains: that plan holds no output for it.
    void forward_propagate(ForwardPropagation&, size_t, ForwardPropagationMode) override;

    // Frozen by default, with no parameters. Made trainable, it passes its
    // delta straight through: the exact derivative under NoClamping, and the
    // straight-through estimate where a bound clips.
    void back_propagate(ForwardPropagation&, BackPropagation&, size_t) const override;

    void read_JSON_body(const Json*) override;
    void write_JSON_body(Json&) const override;

    string write_expression(const vector<string>&,
                            const vector<string>&) const override;

private:

    ClampingMethod method = ClampingMethod::Clamping;

    vector<float> lower_bounds;
    vector<float> upper_bounds;

    Buffer bounds_storage;
    bool bounds_dirty = true;
    TensorView lower;
    TensorView upper;

    void refresh_bounds(Device);

    static const EnumMap<ClampingMethod>& clamping_method_map();
};

}
