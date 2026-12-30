// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/network/layers/parameter_slot.h"

namespace opennn
{

class ConvolutionKernel
{
public:
    Type compute_dtype = Type::FP32;
    Type weights_dtype = Type::FP32;
    Index input_height = 0;
    Index input_width = 0;

    Index kernels_number = 0;
    Index kernel_height = 0;
    Index kernel_width = 0;
    Index kernel_channels = 0;
    Index row_stride = 1;
    Index column_stride = 1;

    Index padding_height = 0;
    Index padding_width = 0;

    bool use_bias = true;

    TensorView weights;
    TensorView bias;
    TensorView weight_scale;

    TensorView weight_gradient;
    TensorView bias_gradient;

    bool fuse_relu = false;

#ifdef OPENNN_HAS_CUDA
    struct ConvGraphCache;
    unique_ptr<ConvGraphCache> conv_graph_cache;
#endif

    // The extents, steps and padding every graph of the convolution is built from.
    array<Index, 10> geometry() const noexcept
    {
        return {input_height, input_width, kernel_channels, kernels_number, kernel_height,
                kernel_width, row_stride, column_stride, padding_height, padding_width};
    }

    // The convolution's shape at a batch, as its kernel choices and failed builds report it.
    string describe(Index batch, Type activations) const;

    // Frees the graphs built so far and lets the frontend be tried again after
    // a failure. The cache keys every input of a graph, so this is for memory:
    // the layer calls it whenever its configuration changes.
    void forget_graphs();

    // This convolution over its input widened to `image`'s rows, columns and
    // channels. With space_to_depth that input holds each two-by-two block of
    // pixels as one pixel, which the halved kernel reads with stride 1 and no
    // padding. It has no weights or graphs yet.
    unique_ptr<ConvolutionKernel> widened(const Shape& image, bool space_to_depth) const;

#ifdef OPENNN_HAS_CUDA

    // Convolves with the stored weights, then applies a folded batch
    // normalization: per-channel fp32 scale and shift, or the shift alone,
    // in the activations' type, when the weights carry the scale.
    // scale_shift_pairs, for fp32 weights, is the scale and shift again,
    // interleaved, which lets a CUTLASS kernel serve the call when it times
    // faster than cuDNN. workspace_cap is as for forward().
    void apply_gpu_folded(const TensorView& input,
                          const TensorView* folded_scale,
                          const TensorView& folded_bias,
                          bool relu, TensorView& output,
                          const TensorView* residual = nullptr,
                          const float* scale_shift_pairs = nullptr,
                          int64_t workspace_cap = 0) const;
#endif

    vector<ParameterSlot> parameter_slots();

    void set_parameters_random();
    void set_parameters_glorot();

    ~ConvolutionKernel();

    ConvolutionKernel();
    ConvolutionKernel(const ConvolutionKernel&) = delete;
    ConvolutionKernel& operator=(const ConvolutionKernel&) = delete;

    // A batch normalization folded into the convolution on the host, for a
    // kernel without bias or fused ReLU: each channel scaled and shifted, the
    // residual added when there is one, then ReLU when asked, applied to each
    // image's output while it is still in cache.
    struct FoldedEpilogue
    {
        const float* scale = nullptr;
        const float* shift = nullptr;
        const float* residual = nullptr;
        bool relu = false;
    };

    // `folded` serves host inputs only. workspace_cap is the cap of the
    // propagation running the call (ForwardPropagation::get_conv_workspace_cap),
    // 0 outside one: a cuDNN plan the call builds takes it unless one is set
    // for every plan (device::conv_workspace_limit_bytes).
    void forward(const TensorView&, TensorView&, const FoldedEpilogue* folded = nullptr,
                 int64_t workspace_cap = 0) const;
    // Without parameter_gradients, for a frozen layer, the input delta alone.
    void backward(const TensorView&, const TensorView&, TensorView&, const TensorView&,
                  int64_t workspace_cap = 0, bool parameter_gradients = true) const;

private:
    void apply_cpu(const TensorView&, TensorView&, const FoldedEpilogue*) const;
    void apply_gpu(const TensorView&, TensorView&, int64_t workspace_cap) const;

    // Lower bound on what a convolution has to move: read the input, read the
    // weights, write the output. cuDNN may move more depending on the algorithm
    // it picks -- an implicit-GEMM pass over a workspace, say -- but never less,
    // so a scope reporting a high fraction of peak against this is genuinely
    // bandwidth-bound while a low one only says the bound is loose.
    double minimum_traffic_bytes(const TensorView& input, const TensorView& output) const;

    void apply_delta_cpu(const TensorView&, const TensorView&,
                         TensorView&, bool parameter_gradients) const;
    void apply_delta_gpu(const TensorView&, const TensorView&,
                         TensorView&, const TensorView&, int64_t workspace_cap, bool parameter_gradients) const;
};

}
