// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/network/layers/parameter_slot.h"

namespace opennn
{

// Normalization and its fold into convolution weights must use the same epsilon.
inline constexpr float BN_EPSILON = 1e-5f;

class Json;
struct ForwardPropagation;

class BatchNorm
{
public:
    Index features = 0;
    float momentum = 0.1f;
    bool fuse_relu = false;
    bool fuse_add = false;

    TensorView gamma;
    TensorView beta;
    TensorView running_mean;
    TensorView running_variance;

    TensorView gamma_gradient;
    TensorView beta_gradient;

    bool active() const { return features > 0; }

    void set_enabled(bool enabled, Index feature_count) { features = enabled ? feature_count : 0; }

    BatchNorm();
    ~BatchNorm();

    BatchNorm(const BatchNorm&) = delete;
    BatchNorm& operator=(const BatchNorm&) = delete;

#ifdef OPENNN_HAS_CUDA
    struct BatchNormalizationGraphCache;
    unique_ptr<BatchNormalizationGraphCache> bn_graph_cache;
#endif

    void set(Index, float new_momentum = 0.1f);

    // Frees the cuDNN graphs built so far and lets the frontend be tried again
    // after a failure. The cache keys every input of a graph, so this is for
    // memory: set() calls it, and so does a layer whose configuration changes.
    void forget_graphs();

    // The per-feature scale and shift that inference applies, from gamma, beta
    // and the running statistics, which must be on the host. A convolution
    // folds the same numbers into its weights.
    void host_affine(VectorR& scale, VectorR& shift) const;

    vector<TensorSpec> state_specs() const;
    TensorSpec saved_statistic() const
    {
        return {active() ? Shape{features} : Shape{}, Type::FP32, ForwardSlotKind::TrainingOnly};
    }
    vector<ParameterSlot> parameter_slots();
    void link_states    (span<const TensorView>);

    void initialize_states();

    void init_defaults();

    // True only when this pass wrote the ReLU mask for backward.
    bool forward(const TensorView&, TensorView&, TensorView&, TensorView&, bool training,
                 int64_t workspace_cap = 0, const TensorView& residual = {}, TensorView mask = {});
    void backward(const TensorView&, const TensorView&, const TensorView&, const TensorView&,
                  TensorView&, bool trainable = true, int64_t workspace_cap = 0,
                  TensorView residual_delta = {}, const TensorView& mask = {}) const;

    void to_JSON(Json&) const;
    void from_JSON(const Json*);
    void load_state_from_JSON(const Json*);

    void invalidate_inference_cache() { inference_cache_dirty = true; }

    // A frozen prefix can reuse the same affine throughout a training run.
    void key_inference_cache(const ForwardPropagation&, size_t layer);
    pair<const VectorR&, const VectorR&> inference_affine();

private:
    VectorR inference_scale;
    VectorR inference_shift;
    bool    inference_cache_dirty = true;
    array<uint64_t, 2> inference_cache_versions{};

    void prepare_delta(const TensorView& output, TensorView& delta, TensorView& residual_delta) const;
    void apply_training_cpu(const TensorView&, TensorView&, TensorView&, TensorView&);
    void apply_delta_cpu(const TensorView&, const TensorView&, const TensorView&, TensorView&) const;

    void apply_inference_gpu(const TensorView&, TensorView&, const TensorView&);
    bool apply_training_gpu(const TensorView&, TensorView&, TensorView&, TensorView&,
                            const TensorView&, TensorView&, int64_t workspace_cap);
    void apply_delta_gpu(const TensorView&, const TensorView&, const TensorView&, const TensorView&,
                         const TensorView&, TensorView&, TensorView&, int64_t workspace_cap) const;
#ifdef OPENNN_HAS_CUDA
    void apply_delta_own_kernel_gpu(const TensorView&, const TensorView&, const TensorView&,
                                    const TensorView&, const uint8_t*, TensorView&, TensorView&) const;
#endif
};

}
