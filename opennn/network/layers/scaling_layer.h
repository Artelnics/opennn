// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/core/scaling.h"
#include "opennn/network/layers/layer.h"

namespace opennn
{

class Network;
struct SpaceToDepth;

// Frozen when built and when loaded: it has no parameters and no backward pass.
class Scaling final : public Layer
{
public:

    enum class Direction { Direct, Inverse };

    Scaling(const Shape& = {});
    Scaling(Direction, const Shape& = {}, const string& label = {});
    Scaling(const Shape&, ScalerMethod);

    Shape get_output_shape() const noexcept override { return input_shape; }

    const vector<Descriptives>& get_descriptives() const noexcept { return config.descriptives; }
    const vector<ScalerMethod>& get_scalers()      const noexcept { return config.scalers; }

    VectorR get_minimums() const { return descriptives_field(config.descriptives, &Descriptives::minimum); }
    VectorR get_maximums() const { return descriptives_field(config.descriptives, &Descriptives::maximum); }
    VectorR get_means() const { return descriptives_field(config.descriptives, &Descriptives::mean); }
    VectorR get_standard_deviations() const
    {
        return descriptives_field(config.descriptives, &Descriptives::standard_deviation);
    }

    float get_min_range() const noexcept { return config.min_range; }
    float get_max_range() const noexcept { return config.max_range; }
    bool is_inverse() const noexcept;
    VariableRole get_scaling_role() const noexcept
    {
        return is_inverse() ? VariableRole::Target : VariableRole::Input;
    }

    const FeatureScaling& get_feature_scaling() const noexcept { return config; }

    bool accepts_input_rank(Index rank) const override { return is_one_of(rank, 1, 2, 3); }
    bool skip_for_pre_scaled_input() const noexcept override { return !is_inverse(); }

    // Features are the last dimension; a change of their number resets the configuration.
    void apply_input_shape(const Shape&) override;

    void set_descriptives(const vector<Descriptives>&);
    void set_scalers(ScalerMethod);
    void set_scalers(const vector<string>&);
    void set_scalers(const string&);
    void set_feature_scaling(FeatureScaling);

    bool is_passthrough() const;

    vector<TensorSpec> get_forward_specs(Index) const override;
    void apply(const TensorView& input, TensorView& output) const;
    void forward_propagate(ForwardPropagation&, size_t, ForwardPropagationMode) override;

    // Inference on the GPU: the layer's input scaled into `widened`, whose
    // rows are wider than the input's, each row's scaled channels followed
    // by zeros, in place of the layer's own output; with space_to_depth, the
    // input's images scaled into that layout. False, writing nothing, when
    // it cannot.
    bool scale_widened(ForwardPropagation&, size_t, TensorView& widened,
                       const SpaceToDepth* space_to_depth = nullptr) const;

    // The layer's FP32 transform of `count` host floats, rows of its features, rounded to
    // BF16 afterwards, as training rounds the inputs it scales.
    void scale_to_bf16(const float* input, Index count, uint16_t* output) const;

    float* link_states(float*, Device) override;

    void from_JSON(const Json&) override;
    void read_JSON_body(const Json*) override;
    void write_JSON_body(Json&) const override;

    string write_expression(const vector<string>&,
                            const vector<string>&) const override;

private:

    void refresh_features(Device);

    FeatureScaling config;

    // The configuration where the kernels read it: five columns of one float per feature,
    // the minimums, maximums, means, standard deviations and scaler codes.
    Buffer feature_storage;
    bool   feature_storage_dirty = true;
};

// The input endpoint reads the external input directly. The output endpoint follows the last trainable layer.
const Scaling* find_scaling_endpoint(const Network&, VariableRole, optional<Index> input_source = {});
Scaling* find_scaling_endpoint(Network&, VariableRole, optional<Index> input_source = {});

}
