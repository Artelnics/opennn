// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/core/image_transform.h"
#include "opennn/core/scaling.h"
#include "opennn/network/layers/layer.h"
#include "opennn/network/operators/operator.h"

namespace opennn
{

class Network;

// The input endpoint reads the external input directly. The output endpoint follows the last trainable layer.
const FeatureScalingEndpoint* find_scaling_endpoint(const Network&, VariableRole, optional<Index> input_source = {});
FeatureScalingEndpoint* find_scaling_endpoint(Network&, VariableRole, optional<Index> input_source = {});

void scale(const TensorView&,
           const TensorView&, const TensorView&,
           const TensorView&, const TensorView&,
           const TensorView&,
           float, float,
           TensorView&);

void unscale(const TensorView&,
             const TensorView&, const TensorView&,
             const TensorView&, const TensorView&,
             const TensorView&,
             float, float,
             TensorView&);

class ScaleOperator : public Operator
{
public:
    bool invert = false;

    float min_range = -1.0f;
    float max_range = 1.0f;

    TensorView minimums;
    TensorView maximums;
    TensorView means;
    TensorView standard_deviations;
    TensorView scalers;

    void forward_propagate(ForwardPropagation&, size_t, ForwardPropagationMode) override;
};

class Scaling final : public Layer, public FeatureScalingEndpoint
{
public:

    enum class Direction { Direct, Inverse };

    Scaling(const Shape& = {});
    Scaling(Direction, const Shape& = {0}, const string& label = {});
    Scaling(const Shape&, ScalerMethod);

    Shape get_output_shape() const noexcept override { return input_shape; }

    const vector<Descriptives>& get_descriptives() const noexcept { return config.descriptives; }
    const vector<ScalerMethod>& get_scalers()      const noexcept { return config.scalers; }

    VectorR get_minimums() const { return descriptives_field(config.descriptives, &Descriptives::minimum); }
    VectorR get_maximums() const { return descriptives_field(config.descriptives, &Descriptives::maximum); }
    VectorR get_means() const { return descriptives_field(config.descriptives, &Descriptives::mean); }
    VectorR get_standard_deviations() const;

    float get_min_range() const noexcept { return config.min_range; }
    float get_max_range() const noexcept { return config.max_range; }
    bool is_inverse() const noexcept { return scale_op.invert; }
    VariableRole get_scaling_role() const noexcept override
    {
        return is_inverse() ? VariableRole::Target : VariableRole::Input;
    }

    const FeatureScaling& get_feature_scaling() const override { return config; }

    void set(const Shape& = {});
    bool accepts_input_rank(Index rank) const override { return is_one_of(rank, 1, 2, 3); }
    bool skip_for_pre_scaled_input() const noexcept override { return !is_inverse(); }

    void apply_input_shape(const Shape&) override;

    void set_descriptives(const vector<Descriptives>&);
    void set_scalers(ScalerMethod);
    void set_scalers(const vector<string>&);
    void set_scalers(const string&);
    void set_feature_scaling(const FeatureScaling&) override;

    bool is_passthrough() const;

    vector<TensorSpec> get_forward_specs(Index) const override;
    void forward_propagate(ForwardPropagation&, size_t, ForwardPropagationMode) override;

    // Inference on the GPU: the layer's input scaled into `widened`, whose
    // rows are wider than the input's, each row's scaled channels followed
    // by zeros, in place of the layer's own output; with space_to_depth, the
    // input's images scaled into that layout. False, writing nothing, when
    // it cannot.
    bool scale_widened(ForwardPropagation&, size_t, TensorView& widened,
                       const SpaceToDepth* space_to_depth = nullptr) const;

    float* link_states(float*, Device) override;

    void from_JSON(const Json&) override;
    void read_JSON_body(const Json*) override;
    void write_JSON_body(Json&) const override;

    string write_expression(const vector<string>&,
                            const vector<string>&) const override;

private:

    void configure_shape(const Shape&, bool reset_scaling);
    void apply_feature_scaling(FeatureScaling);

    FeatureScaling config;

    Buffer op_storage;
    bool   op_storage_dirty = true;

    ScaleOperator scale_op;

    void refresh_op_storage(Device);
};

}
