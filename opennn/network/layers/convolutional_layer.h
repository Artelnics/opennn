// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include <cstdio>
#include "opennn/core/image_transform.h"
#include "opennn/network/layers/layer.h"
#include "opennn/network/layers/batch_norm.h"
#include "opennn/network/layers/convolution_kernel.h"

namespace opennn
{

class Convolutional final : public Layer
{
public:

    Convolutional(const Shape& = {3, 3, 1},
                  const Shape& = {3, 3, 1, 1},
                  const string& = "Identity",
                  const Shape& = {1, 1},
                  const string& = "Valid",
                  BatchNormalization = BatchNormalization::No,
                  const string& = "convolutional_layer");

    Shape get_input_shape() const noexcept override
    { return {convolution.input_height, convolution.input_width, convolution.kernel_channels}; }
    Shape get_output_shape() const override;

    Index get_output_height() const;
    Index get_output_width() const;

    Index get_kernel_height() const noexcept { return convolution.kernel_height; }
    Index get_kernel_width() const noexcept { return convolution.kernel_width; }
    Index get_kernel_channels() const noexcept { return convolution.kernel_channels; }
    Index get_kernels_number() const noexcept { return convolution.kernels_number; }

    Index get_row_stride() const noexcept { return convolution.row_stride; }
    Index get_column_stride() const noexcept { return convolution.column_stride; }

    Index get_padding_height() const;
    Index get_padding_width() const;

    ActivationFunction get_activation_function() const noexcept { return activation_function; }
    ActivationFunction get_output_activation() const noexcept override { return activation_function; }

    bool get_batch_normalization() const { return batch_norm.active(); }

    void get_folded_parameters(vector<float>& kernel_oihw, vector<float>& bias) const;

    bool get_residual() const noexcept { return batch_norm.fuse_add; }
    Index get_sources_number() const noexcept override { return get_residual() ? 2 : 1; }
    void set_residual(bool new_residual);

    vector<TensorSpec> get_forward_specs(Index) const override;
    vector<TensorSpec> get_backward_specs(Index) const override;
    bool backward_uses_forward_output() const noexcept override { return get_output_activation() != ActivationFunction::Identity; }
    bool backward_uses_input(size_t input) const noexcept override { return input == 0; }
    bool folds_input_delta_addend(size_t input) const noexcept override { return input == 0; }

    void set(const Shape& = {0, 0, 0},
             const Shape& = {3, 3, 1, 1},
             const string& = "Identity",
             const Shape& = {1, 1},
             const string& = "Valid",
             BatchNormalization = BatchNormalization::No,
             const string& = "convolutional_layer");

    bool accepts_input_rank(Index rank) const override { return rank == 3; }

    void apply_input_shape(const Shape&) override;

    void on_compute_dtype_changed() override { configure_convolution(); }
#ifdef OPENNN_HAS_CUDA
    void on_inference_deployment(bool deployed) override;
#endif

    void set_activation_function(const string&);
    void set_batch_normalization(bool new_batch_normalization);

    void load_darknet_weights(FILE*);

    // ONNX weight loaders — kernels are expected in NCHW layout (Ultralytics/PyTorch).
    // Ultralytics ONNX export folds BN into conv: folded_conv_bn takes the BN-folded
    // kernel and bias (no separate BN tensors) and stores them with identity BN so
    // inference is mathematically equivalent.
    void load_onnx_folded_conv_bn(const float* kernel_nchw, const float* folded_bias);
    void load_onnx_conv_bias(const float* bias, const float* kernel_nchw);
    void reinit_onnx_cls_out(float prior_bias);

    // Loads a PyTorch convolution followed by its BatchNorm2d without folding:
    // the kernel in OIHW layout and the four per-channel BN tensors, running
    // statistics included, so a pretrained network keeps its inference output.
    void load_conv_batch_normalization(const float* kernel_oihw,
                                       const float* gamma,
                                       const float* beta,
                                       const float* running_mean,
                                       const float* running_variance);

    void read_JSON_body(const Json*) override;
    string write_expression(const vector<string>&, const vector<string>&) const override;
    void write_JSON_body(Json&) const override;
    vector<ParameterSlot> parameter_slots() override;
    vector<TensorSpec> get_state_specs() const override { return batch_norm.state_specs(); }
    void initialize_states() override { batch_norm.initialize_states(); invalidate_folded(); }
    using Layer::link_states;
    void link_states(span<const TensorView> views) override { batch_norm.link_states(views); invalidate_folded(); }
    void on_parameters_linked() override;
    void read_state(const Json* root) override { batch_norm.load_state_from_JSON(root); invalidate_folded(); }
    void set_parameters_random() override;
    void set_parameters_glorot() override;
    void forward_propagate(ForwardPropagation&, size_t, ForwardPropagationMode) override;
    void back_propagate(ForwardPropagation&, BackPropagation&, size_t) const override;

    bool widens_input() const noexcept;

    // Inference with the widened input written by fill in place of the
    // layer's input, which goes unread: a scaling layer before it then scales
    // and widens in one pass. fill writes the view it is given, in
    // space-to-depth layout when it is given one. False when the pass would
    // not widen or fill writes nothing; the layer then runs as usual.
    bool forward_propagate_widened(ForwardPropagation&, size_t,
                                   const function<bool(TensorView&, const SpaceToDepth*)>& fill);

private:

    // Whether inference on this device folds the batch normalization into the
    // convolution: on the host always, into the convolution's epilogue, and on
    // CUDA (forward_propagate_folded) with fp32 or bf16 weights.
    bool folds_inference(Device device) const noexcept
    {
#ifdef OPENNN_HAS_CUDA
        if (device == Device::CUDA)
            return batch_norm.active() && (weights_dtype == Type::FP32 || weights_dtype == Type::BF16);
#endif
        return batch_norm.active() && device == Device::CPU;
    }

#ifdef OPENNN_HAS_CUDA
    Buffer folded_parameters;
    // The network's parameters and states versions folded_parameters were
    // computed at, zero for none.
    array<uint64_t, 2> folded_versions{};
    // The deployed bf16 weights carry the batch normalization scale.
    bool   scale_in_weights = false;
    // That scale, on the host, and the network's versions at the last fold
    // found to give it again, zero for none.
    VectorR deployed_scale;
    array<uint64_t, 2> verified_versions{};

    void update_folded_parameters();
    // Throws when the fold just computed has another scale than the deployed weights carry.
    void check_deployed_scale(const array<uint64_t, 2>& versions);
    void apply_folded(const ConvolutionKernel& folded, const TensorView& input, bool weights_carry_scale,
                      ForwardPropagation&, size_t layer);
    bool forward_propagate_folded(ForwardPropagation&, size_t,
                                  const function<bool(TensorView&, const SpaceToDepth*)>* fill_widened_input = nullptr);

    // The layouts depend on the layer configuration. Their weights and
    // kernels are materialized only for candidates that actually run.
    struct WidenedConvolution
    {
        Shape image;
        bool space_to_depth = false;
        bool scale_in_weights = false;
        unique_ptr<ConvolutionKernel> convolution;
        Buffer weights;
        bool weights_stale = true;

        TensorView input(const TensorView& slot) const
        {
            return slot.reshape_prefix(Shape{slot.get_shape()[0]}.append(image));
        }
    };
    vector<WidenedConvolution> widened_convolutions;
    vector<pair<Index, int>> widened_choices;

    void configure_widened();
    WidenedConvolution& select_widened(ForwardPropagation&, size_t layer);
    const ConvolutionKernel& widened_convolution(WidenedConvolution&);
#endif

    // Weights or statistics written behind the network's versions, by a
    // relink, a loader, an initializer or a deployment, leave the folded
    // inference parameters stale. A frozen layer counts the invalidation
    // (ForwardPropagation::get_cache_invalidations): ahead of the first
    // trainable layer, its fold serves all the steps of a training run.
    void invalidate_folded() noexcept
    {
        batch_norm.invalidate_inference_cache();
#ifdef OPENNN_HAS_CUDA
        folded_versions = {};
        if (!get_is_trainable()) ForwardPropagation::count_cache_invalidation();
#endif
    }

    bool use_padding = false;

    ConvolutionKernel convolution;
    ActivationFunction activation_function = ActivationFunction::Identity;
    enum Backward {OutputDelta, InputDelta, ResidualDelta};
    BatchNorm batch_norm;

    enum Forward {Input, ConvolutionView, BatchNormMean, BatchNormInverseVariance, ReluMask, WidenedInput,
                  Output};

    void configure_convolution();
};

}
