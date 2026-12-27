// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include <cstdio>
#include "opennn/core/image_transform.h"
#include "opennn/network/layers/layer.h"
#include "opennn/network/operators/activation_operator.h"
#include "opennn/network/operators/batch_norm_operator.h"
#include "opennn/network/operators/convolution_operator.h"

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
    { return {convolution.input_height, convolution.input_width, input_channels}; }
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

    ActivationFunction get_activation_function() const noexcept { return activation_operator.activation_function; }
    ActivationFunction get_output_activation() const noexcept override { return activation_operator.activation_function; }

    bool get_batch_normalization() const { return batch_norm.active(); }

    void get_folded_parameters(vector<float>& kernel_oihw, vector<float>& bias) const;

    bool get_residual() const noexcept { return residual; }
    Index get_sources_number() const noexcept override { return residual ? 2 : 1; }
    void set_residual(bool new_residual);

    vector<TensorSpec> get_forward_specs(Index) const override;
    vector<TensorSpec> get_backward_specs(Index) const override;
    bool backward_uses_forward_output() const noexcept override { return get_output_activation() != ActivationFunction::Identity; }
    bool backward_uses_input(size_t input) const noexcept override { return input != 1 || !residual; }
    ForwardSlotKind get_forward_slot_kind(size_t slot) const override
    {
        if (slot == ReluMask) return ForwardSlotKind::TrainingOnly;
        return slot == PaddedInput ? ForwardSlotKind::InferenceOnly : ForwardSlotKind::Pooled;
    }
    // With batch normalization folded into the convolution, inference convolves
    // straight into the output slot and never writes ConvolutionView -- so the
    // arena was reserving a second full activation per layer that nothing
    // touched. The guard mirrors forward_propagate_folded's own, because the
    // unfolded fallback still writes the slot: no CUDA build, activations off
    // the device, or weights outside fp32/bf16 all keep it.
    bool is_forward_slot_inference_elidable(size_t slot, Device device) const noexcept override
    {
#ifdef OPENNN_HAS_CUDA
        return slot == ConvolutionView
            && batch_norm.active()
            && device == Device::CUDA
            && (weights_dtype == Type::FP32 || weights_dtype == Type::BF16);
#else
        (void)slot; (void)device;
        return false;
#endif
    }
    bool folds_input_delta_addend(size_t input) const noexcept override { return input == 0; }
    size_t get_recomputable_forward_slot() const noexcept override
    {
        return batch_norm.active() ? size_t(ConvolutionView) : SIZE_MAX;
    }
    void recompute_forward_slot(ForwardPropagation&, size_t) override;

    void set(const Shape& = {0, 0, 0},
             const Shape& = {3, 3, 1, 1},
             const string& = "Identity",
             const Shape& = {1, 1},
             const string& = "Valid",
             BatchNormalization = BatchNormalization::No,
             const string& = "convolutional_layer");

    bool accepts_input_rank(Index rank) const override { return is_one_of(rank, 3); }

    void apply_input_shape(const Shape&) override;

    void on_compute_dtype_changed() override { update_convolution_operator(); }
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
    // The activation operator reads the JSON's activation without the checks of
    // set_activation_function, so they run here.
    void on_loaded() override { apply_activation(get_activation_function()); }

    void forward_propagate(ForwardPropagation&, size_t, ForwardPropagationMode) override;

    // Whether inference widens the input to padded_input_channels().
    bool widens_input() const noexcept
    {
#ifdef OPENNN_HAS_CUDA
        return padded_input_channels() > 0 && !scale_in_weights;
#else
        return false;
#endif
    }

    // Inference with the widened input written by fill in place of the
    // layer's input, which goes unread: a scaling layer before it then scales
    // and widens in one pass. fill writes the view it is given, in
    // space-to-depth layout when it is given one. False when the pass would
    // not widen or fill writes nothing; the layer then runs as usual.
    bool forward_propagate_widened(ForwardPropagation&, size_t,
                                   const function<bool(TensorView&, const SpaceToDepth*)>& fill);

private:

    void apply_activation(ActivationFunction);

    // Folded inference on the GPU widens an input of one to three channels,
    // like an image's, to four with zeros, so that the convolution loads four
    // channels at a time: ResNet-50's first layer at batch 32 on an RTX 3060
    // Laptop took 1.54 ms with three channels and 1.14 ms with four in fp32,
    // 1.28 and 0.78 ms in bf16. 0 when the input is not widened.
    Index padded_input_channels() const noexcept;

    // A layout of the widened input: each pixel's channels followed by zeros
    // up to `channels`, or, with space_to_depth, each two-by-two block of
    // pixels as one pixel of `channels` values (space_to_depth_cuda), which a
    // stride-2 convolution reads with stride 1. With scale_in_weights that
    // convolution's weights carry the batch normalization scale.
    struct WidenedLayout
    {
        Index channels = 0;
        bool space_to_depth = false;
        bool scale_in_weights = false;
    };

    // The layouts the widened input can take, the first served until the
    // others are timed for a batch size. Empty when the input is not widened.
    vector<WidenedLayout> widened_layouts() const;

    // Rows, columns and channels of one image of the input in that layout.
    Shape widened_image_shape(const WidenedLayout&) const;

#ifdef OPENNN_HAS_CUDA
    Buffer folded_parameters;
    bool   folded_dirty = true;
    // The deployed bf16 weights carry the batch normalization scale.
    bool   scale_in_weights = false;

    void update_folded_parameters();
    void apply_folded(const ConvolutionOperator& folded, const TensorView& input, bool weights_carry_scale,
                      ForwardPropagation&, size_t layer);
    bool forward_propagate_folded(ForwardPropagation&, size_t,
                                  const function<bool(TensorView&, const SpaceToDepth*)>* fill_widened_input = nullptr);

    // The convolution over the input in each of widened_layouts(), with the
    // weights rearranged alike, built when first used; all of them, and the
    // layouts timed fastest per batch size, dropped when the layer's geometry
    // or its weights' type changes.
    struct WidenedConvolution
    {
        unique_ptr<ConvolutionOperator> convolution;
        Buffer weights;
        bool weights_stale = true;
    };
    vector<WidenedConvolution> widened_convolutions;
    vector<pair<Index, int>> widened_choices;
    array<Index, 14> widened_source{};
    const ConvolutionOperator& widened_convolution(const WidenedLayout&, size_t index);
#endif

    // Weights written from outside training leave the folded inference parameters stale.
    void invalidate_folded() noexcept
    {
#ifdef OPENNN_HAS_CUDA
        folded_dirty = true;
#endif
    }

    Index input_channels = 0;

    bool use_padding = false;
    bool residual = false;

    ConvolutionOperator convolution;
    ActivationOperator  activation_operator;
    BatchNormalizationOperator   batch_norm;

    enum Forward {Input, ConvolutionView, BatchNormMean, BatchNormInverseVariance, ReluMask, PaddedInput,
                  Output};

    void update_convolution_operator();
};

}
