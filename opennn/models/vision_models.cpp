// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/models/models.h"
#include "opennn/core/log.h"

#include <array>
#include <cstdio>
#include <utility>

#include "opennn/core/io_utilities.h"
#include "opennn/core/string_utilities.h"
#include "opennn/network/layers/activation_layer.h"
#include "opennn/network/layers/addition_layer.h"
#include "opennn/network/layers/concatenation_layer.h"
#include "opennn/network/layers/convolutional_layer.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/network/layers/detection_layer.h"
#include "opennn/network/layers/detection_v8_layer.h"
#include "opennn/network/layers/flatten_layer.h"
#include "opennn/network/layers/non_max_suppression_layer.h"
#include "opennn/network/layers/pooling_layer.h"
#include "opennn/network/layers/scaling_layer.h"
#include "opennn/network/layers/upsampling_layer.h"

namespace opennn
{

static void bias_v8_class_logits(Network& network)
{
    constexpr float PRIOR_BIAS = -4.5951f;

    for (const unique_ptr<Layer>& layer : network.get_layers())
    {
        auto* const convolutional = dynamic_cast<Convolutional*>(layer.get());

        if (!convolutional || !convolutional->get_label().ends_with("_cls_out"))
            continue;

        vector<TensorView>& views = convolutional->get_parameter_views();

        if (views.empty() || views[0].empty())
            continue;

        float* const biases = views[0].as<float>();

        fill(biases, biases + convolutional->get_kernels_number(), PRIOR_BIAS);
    }
}

#ifndef OPENNN_NO_VISION

unique_ptr<ResNet> ResNet::from_pretrained(
    const filesystem::path& weights_path)
{
    auto model = make_unique<ResNet>(Depth::D50);
    model->load_parameters_binary(weights_path);
    return model;
}

static vector<Index> resnet_stages(ResNet::Depth depth)
{
    switch (depth)
    {
        case ResNet::Depth::D18:  return {2, 2, 2, 2};
        case ResNet::Depth::D34:
        case ResNet::Depth::D50:  return {3, 4, 6, 3};
        case ResNet::Depth::D101: return {3, 4, 23, 3};
        case ResNet::Depth::D152: return {3, 8, 36, 3};
    }
    throw invalid_argument("Unknown ResNet depth.");
}

ResNet::ResNet(Depth depth, const Shape& input_shape, const Shape& output_shape)
    : ResNet(input_shape, resnet_stages(depth), {64, 128, 256, 512}, output_shape,
             depth != Depth::D18 && depth != Depth::D34)
{
}

ImageClassificationNetwork::ImageClassificationNetwork(const Shape& input_shape,
                                                       const Shape& complexity_dimensions,
                                                       const Shape& output_shape)
    : Network(NetworkTask::ImageClassification)
{
    throw_if(input_shape.get_rank() != 3, "Input shape size is not 3.");

    add_layer(make_unique<Scaling>(input_shape, ScalerMethod::ImageMinMax));

    const Index complexity_size = complexity_dimensions.get_rank();

    for (Index i = 0; i < complexity_size; ++i)
    {
        const Shape kernel_shape = { 3, 3, get_output_shape()[2], complexity_dimensions[i] };
        const Shape stride_shape = { 1, 1 };

        add_layer(make_unique<Convolutional>(get_output_shape(),
                                             kernel_shape,
                                             "ReLU",
                                             stride_shape,
                                             "Same",
                                             BatchNormalization::No,
                                             format("convolutional_layer_{}", i + 1)));

        const Shape pool_dimensions = { 2, 2 };
        const Shape pooling_stride_shape = { 2, 2 };
        const Shape padding_dimensions = { 0, 0 };

        add_layer(make_unique<Pooling>(get_output_shape(),
                                       pool_dimensions,
                                       pooling_stride_shape,
                                       padding_dimensions,
                                       PoolingMethod::MaxPooling,
                                       format("pooling_layer_{}", i + 1)));
    }

    add_layer(make_unique<Flatten>(get_output_shape()));

    const Index flatten_size = get_output_shape()[0];
    const Shape hidden_shape = { min(flatten_size, Index(128)) };

    add_layer(make_unique<Dense>(get_output_shape(),
                                   hidden_shape,
                                   "ReLU",
                                   BatchNormalization::No,
                                   "dense_2d_layer_1"));

    add_layer(make_unique<Dense>(get_output_shape(),
                                   output_shape,
                                   output_shape[0] == 1 ? "Sigmoid" : "Softmax",
                                   BatchNormalization::No,
                                   "classification_layer"));

    finalize_build();
}

ResNet::ResNet(const Shape& input_shape,
               const vector<Index>& blocks_per_stage,
               const Shape& initial_filters,
               const Shape& output_shape,
               bool use_bottleneck)
    : Network(NetworkTask::ImageClassification)
{
    throw_if(input_shape.get_rank() != 3, "ResNet: input shape must be rank 3 (H, W, C).");
    throw_if(Index(blocks_per_stage.size()) != Index(initial_filters.get_rank()),
             "ResNet: blocks_per_stage and initial_filters must have the same size.");
    throw_if(blocks_per_stage.empty(), "ResNet: at least one stage is required.");

    constexpr Index bottleneck_expansion = 4;

    auto add_conv = [&](Index input_index,
                        const Shape& kernel_shape, const char* activation,
                        const Shape& stride, const string& name) -> Index {
        return add_layer(make_unique<Convolutional>(
                             get_layer(input_index)->get_output_shape(),
                             kernel_shape, activation, stride, "Same",
                              BatchNormalization::Yes, name),
                         {input_index});
    };

    auto add_skip = [&](Index input_index, Index in_channels, Index out_channels,
                        Index stride, const string& prefix) -> Index {
        if (stride == 1 && in_channels == out_channels)
            return input_index;
        return add_conv(input_index,
                        Shape{1, 1, in_channels, out_channels}, "Identity",
                        Shape{stride, stride}, prefix + "_skip");
    };

    auto add_residual_conv = [&](Index input_index, Index skip_index,
                                 const Shape& kernel_shape, const string& name) -> Index {
        auto conv = make_unique<Convolutional>(
            get_layer(input_index)->get_output_shape(),
            kernel_shape, "ReLU", Shape{1, 1}, "Same",
             BatchNormalization::Yes, name);
        conv->set_residual(true);
        return add_layer(std::move(conv), {input_index, skip_index});
    };

    auto add_block = [&](Index input_index, size_t stage, Index block, Index filters) -> Index {
        const Shape input_shape  = get_layer(input_index)->get_output_shape();
        const Index input_channels   = input_shape[2];
        const Index output_channels  = use_bottleneck ? filters * bottleneck_expansion : filters;
        const Index stride    = (stage > 0 && block == 0) ? 2 : 1;
        const string prefix   = format("s{}b{}", stage, block);
        const Index outer_kernel = use_bottleneck ? 1 : 3;

        Index main_index = add_conv(input_index,
            Shape{outer_kernel, outer_kernel, input_channels, filters}, "ReLU",
            use_bottleneck ? Shape{1, 1} : Shape{stride, stride}, prefix + "_conv1");
        if (use_bottleneck)
            main_index = add_conv(main_index,
                Shape{3, 3, filters, filters}, "ReLU",
                Shape{stride, stride}, prefix + "_conv2");

        const Index skip_index = add_skip(input_index, input_channels, output_channels,
                                          stride, prefix);

        return add_residual_conv(main_index, skip_index,
            Shape{outer_kernel, outer_kernel, filters, output_channels},
            prefix + (use_bottleneck ? "_conv3" : "_conv2"));
    };

    add_layer(make_unique<Scaling>(input_shape, ScalerMethod::ImageMinMax));

    Index last_index = add_conv(0,
        Shape{7, 7, input_shape[2], initial_filters[0]}, "ReLU",
        Shape{2, 2}, "stem_conv");

    last_index = add_layer(make_unique<Pooling>(get_layer(last_index)->get_output_shape(),
                                                Shape{3, 3}, Shape{2, 2}, Shape{1, 1},
                                                PoolingMethod::MaxPooling, "stem_pool"),
                           {last_index});

    for (size_t i = 0; i < blocks_per_stage.size(); ++i)
    {
        throw_if(blocks_per_stage[i] <= 0, "ResNet: stage must contain a block.");
        for (Index j = 0; j < blocks_per_stage[i]; ++j)
            last_index = add_block(last_index, i, j, initial_filters[i]);
        if (i == 1) features.stride8 = last_index;
        if (i == 2) features.stride16 = last_index;
        if (i == 3) features.stride32 = last_index;
    }

    if (output_shape.empty())
    {
        compile();
        set_parameters_random();
        return;
    }

    const Shape pre_pool = get_layer(last_index)->get_output_shape();
    last_index = add_layer(make_unique<Pooling>(pre_pool,
                                                Shape{pre_pool[0], pre_pool[1]},
                                                Shape{1, 1}, Shape{0, 0},
                                                PoolingMethod::AveragePooling, "global_avg_pool"),
                           {last_index});

    last_index = add_layer(make_unique<Flatten>(get_layer(last_index)->get_output_shape()),
                           {last_index});

    add_layer(make_unique<Dense>(get_layer(last_index)->get_output_shape(),
                                 output_shape,
                                 output_shape[0] == 1 ? "Sigmoid" : "Softmax",
                                 BatchNormalization::No, "classifier"),
              {last_index});

    compile();
    set_parameters_random();
}

static vector<array<float, 2>> sort_anchors_by_area(const vector<array<float, 2>>& anchors)
{
    vector<array<float, 2>> sorted = anchors;
    ranges::sort(sorted, {}, [](const array<float, 2>& a) { return a[0] * a[1]; });
    return sorted;
}

struct VisionBuilder
{
    Network& network;
    const char* act;
    Shape stride{1, 1};

    Index add_layer(unique_ptr<Layer> layer, const vector<Index>& sources) const
    {
        return network.add_layer(std::move(layer), sources);
    }

    const unique_ptr<Layer>& get_layer(Index index) const { return network.get_layer(index); }

    const vector<unique_ptr<Layer>>& get_layers() const { return network.get_layers(); }

    Index get_layers_number() const { return network.get_layers_number(); }

    Index add_conv(Index input_index, const Shape& kernel_shape,
                   const char* activation, const Shape& kernel_stride,
                   BatchNormalization batch_norm, const string& name) const
    {
        const bool needs_own_layer =
            activation_needs_input(activation_function_from_string(activation));

        const Index convolution_index = add_layer(make_unique<Convolutional>(
                                                      get_layer(input_index)->get_output_shape(),
                                                      kernel_shape, needs_own_layer ? "Identity" : activation,
                                                      kernel_stride, "Same",
                                                      batch_norm, name),
                                                  {input_index});

        if (!needs_own_layer) return convolution_index;

        return add_layer(make_unique<Activation>(get_layer(convolution_index)->get_output_shape(),
                                                 activation, name + "_act"),
                         {convolution_index});
    }

    Index add_sppf(Index input_index,
                   Index channels,
                   const string& prefix,
                   const function<Index(Index, const Shape&, const string&)>& add_block) const
    {
        const Index half = channels / 2;

        const Index projected = add_block(input_index, Shape{1, 1, channels, half}, prefix + "_in");
        const Shape shape = get_layer(projected)->get_output_shape();

        vector<Index> pooled = {projected};
        for (Index i = 1; i <= 3; ++i)
            pooled.push_back(add_layer(make_unique<Pooling>(
                shape, Shape{5, 5}, Shape{1, 1}, Shape{2, 2}, PoolingMethod::MaxPooling,
                prefix + format("_p{}", i)), {pooled.back()}));

        const Index concatenated = add_layer(make_unique<Concatenation>(
            shape, vector<Index>{half, half, half, half}, prefix + "_cat"),
            pooled);

        return add_block(concatenated, Shape{1, 1, 4 * half, channels}, prefix + "_out");
    }

    Index scale_csp_v11_channels(Index base, Darknet::ModelSize model_size) const
    {
        const float width = model_size == Darknet::ModelSize::n ? 0.25f
                          : model_size == Darknet::ModelSize::s ? 0.50f
                          : model_size == Darknet::ModelSize::m ? 0.75f
                          : model_size == Darknet::ModelSize::x ? 1.25f
                          :                                              1.00f;

        return max(Index(8), Index(round(float(base) * width / 8.f) * 8));
    }

    Index scale_csp_v11_depth(Index base, Darknet::ModelSize model_size) const
    {
        const float depth = model_size == Darknet::ModelSize::n ? 0.33f
                          : model_size == Darknet::ModelSize::s ? 0.33f
                          : model_size == Darknet::ModelSize::m ? 0.67f
                          :                                              1.00f;

        return max(Index(1), Index(round(float(base) * depth)));
    }

    Index add_csp_v11_block(Index input_index,
                            const Shape& kernel,
                            const Shape& kernel_stride,
                            const string& name) const
    {
        const Index convolution = add_conv(input_index, kernel, "Identity",
                                           kernel_stride, BatchNormalization::Yes, name);

        return add_layer(make_unique<Activation>(get_layer(convolution)->get_output_shape(),
                                                 act, name + "_act"),
                         {convolution});
    }

    Index add_c2f(Index input_index,
                  Index input_channels,
                  Index output_channels,
                  Index blocks_number,
                  bool shortcut,
                  const string& prefix) const
    {
        const Index half = output_channels / 2;
        const Index branch_1 = add_csp_v11_block(input_index,
            Shape{1, 1, input_channels, half}, stride, prefix + "_cv1a");
        const Index branch_2 = add_csp_v11_block(input_index,
            Shape{1, 1, input_channels, half}, stride, prefix + "_cv1b");

        vector<Index> concatenation_inputs = {branch_1, branch_2};
        Index block_input = branch_2;

        for (Index i = 0; i < blocks_number; ++i)
        {
            const string block_prefix = prefix + format("_b{}", i + 1);
            Index block = add_csp_v11_block(block_input,
                Shape{3, 3, half, half}, stride, block_prefix + "_cv1");
            block = add_csp_v11_block(block,
                Shape{3, 3, half, half}, stride, block_prefix + "_cv2");

            if (shortcut)
                block = add_layer(make_unique<Addition>(get_layer(block)->get_output_shape(),
                                                        block_prefix + "_add"),
                                  {block, block_input});

            concatenation_inputs.push_back(block);
            block_input = block;
        }

        const Shape spatial_shape = get_layer(branch_1)->get_output_shape();
        const Index concatenation = add_layer(make_unique<Concatenation>(
            spatial_shape, vector<Index>(2 + blocks_number, half), prefix + "_cat"),
            concatenation_inputs);

        return add_csp_v11_block(concatenation,
            Shape{1, 1, (2 + blocks_number) * half, output_channels},
            stride, prefix + "_cv2");
    }
};

struct BackboneBuilder : VisionBuilder
{
    BackboneFeatures add_vgg_backbone(const Shape& input_shape) const
    {
        const vector<Index> filters = {32, 64, 128, 256, 512};
        const Shape pool{2, 2};
        const Shape pool_stride{2, 2};
        const Shape no_padding{0, 0};
        BackboneFeatures features;
        Index last_index = -1;

        for (Index i = 0; i < ssize(filters); ++i)
        {
            const Shape conv_input_shape = (i == 0)
                ? input_shape
                : get_layer(last_index)->get_output_shape();

            last_index = add_layer(make_unique<Convolutional>(
                conv_input_shape,
                Shape{3, 3, conv_input_shape[2], filters[size_t(i)]},
                act, stride, "Same", BatchNormalization::Yes,
                format("yolo_conv_{}", i + 1)), {});

            last_index = add_layer(make_unique<Pooling>(
                get_layer(last_index)->get_output_shape(), pool, pool_stride,
                no_padding, PoolingMethod::MaxPooling, format("yolo_pool_{}", i + 1)), {});
            if (i == 2) features.stride8 = last_index;
            if (i == 3) features.stride16 = last_index;
        }

        last_index = add_layer(make_unique<Convolutional>(
            get_layer(last_index)->get_output_shape(),
            Shape{3, 3, get_layer(last_index)->get_output_shape()[2], 1024},
            act, stride, "Same", BatchNormalization::Yes, "yolo_conv_6"), {});

        features.stride32 = last_index;
        return features;
    }

    BackboneFeatures add_darknet_tiny_v3_backbone(const Shape& input_shape) const
    {
        struct DarknetStage { Index channels = 0; bool pool = false; bool one_by_one = false; };

        static constexpr array<DarknetStage, 8> stages = {
            DarknetStage{.channels =   16, .pool = true},
            DarknetStage{.channels =   32, .pool = true},
            DarknetStage{.channels =   64, .pool = true},
            DarknetStage{.channels =  128, .pool = true},
            DarknetStage{.channels =  256, .pool = true},
            DarknetStage{.channels =  512},
            DarknetStage{.channels = 1024},
            DarknetStage{.channels =  256, .one_by_one = true},
        };

        const Shape pool{2, 2};
        const Shape pool_stride{2, 2};
        const Shape no_padding{0, 0};
        Index c3_index = -1;
        Index last_index = -1;

        for (size_t i = 0; i < stages.size(); ++i)
        {
            const DarknetStage& stage = stages[i];
            const Shape in_shape = (i == 0)
                ? input_shape
                : get_layer(last_index)->get_output_shape();
            const Index kernel_size = stage.one_by_one ? 1 : 3;

            last_index = add_layer(make_unique<Convolutional>(
                in_shape,
                Shape{kernel_size, kernel_size, in_shape[2], stage.channels},
                act, stride, "Same", BatchNormalization::Yes,
                format("dntv3_conv_{}", i + 1)), {});

            if (stage.pool)
                last_index = add_layer(make_unique<Pooling>(
                    get_layer(last_index)->get_output_shape(),
                    pool, pool_stride, no_padding, PoolingMethod::MaxPooling,
                    format("dntv3_pool_{}", i + 1)), {});

            if (i == 4)
                c3_index = get_layers_number() - 1 - (stage.pool ? 1 : 0);
        }

        return {.stride16 = c3_index, .stride32 = last_index};
    }

    Index add_residual_block(Index input_index, Index channels, Index mid,
                             const string& prefix, const char* c1_suffix,
                             const char* c2_suffix, const char* act_suffix) const
    {
        Index x = add_conv(input_index, Shape{1, 1, channels, mid},      act,        stride, BatchNormalization::Yes, prefix + c1_suffix);
        x       = add_conv(x,           Shape{3, 3, mid,      channels}, "Identity", stride, BatchNormalization::Yes, prefix + c2_suffix);
        const Index add_index = add_layer(make_unique<Addition>(get_layer(x)->get_output_shape(), prefix + "_add"), {x, input_index});
        return add_layer(make_unique<Activation>(get_layer(add_index)->get_output_shape(), act, prefix + act_suffix), {add_index});
    }

    BackboneFeatures add_darknet_tiny_backbone(const Shape& input_shape) const
    {
        static const vector<pair<Index, Index>> stages = {
            { 64, 1},
            {128, 1},
            {256, 1},
            {512, 1},
        };

        const Shape stride_2{2, 2};
        Index last_index = add_layer(make_unique<Convolutional>(
            input_shape, Shape{3, 3, input_shape[2], 32},
            act, stride_2, "Same", BatchNormalization::Yes, "darknet_stem"), {});

        BackboneFeatures features;
        for (size_t i = 0; i < stages.size(); ++i)
        {
            const auto& [channels, blocks_number] = stages[i];
            const Index input_channels = get_layer(last_index)->get_output_shape()[2];

            last_index = add_conv(last_index,
                Shape{3, 3, input_channels, channels}, act,
                stride_2, BatchNormalization::Yes, format("darknet_down_{}", i + 1));

            for (Index j = 0; j < blocks_number; ++j)
                last_index = add_residual_block(last_index, channels,
                    max<Index>(channels / 2, 1),
                    format("darknet_s{}_b{}", i + 1, j),
                    "_conv1", "_conv2", "_relu");

            if (i == 1) features.stride8 = last_index;
            if (i == 2) features.stride16 = last_index;
            if (i == 3) features.stride32 = last_index;
        }

        return features;
    }

    BackboneFeatures add_darknet53_backbone(const Shape& input_shape, bool use_csp) const
    {
        const Shape stride_2{2, 2};

        const auto add_csp_stage = [&](Index input_index, Index in_channels,
                                       Index out_channels, Index blocks_number,
                                       const string& prefix, bool first_stage) -> Index
        {
            const Index half = out_channels / 2;
            const Index branch_channels = first_stage ? out_channels : half;

            const Index down = add_conv(input_index,
                Shape{3, 3, in_channels, out_channels}, act, stride_2, BatchNormalization::Yes,
                prefix + "_down");

            Index branch_2 = add_conv(down,
                Shape{1, 1, out_channels, branch_channels}, act, stride, BatchNormalization::Yes,
                prefix + "_s2");
            for (Index j = 0; j < blocks_number; ++j)
                branch_2 = add_residual_block(branch_2, branch_channels, half,
                    prefix + format("_b{}", j + 1), "_c1", "_c2", "_act");
            const Index transformed = add_conv(branch_2,
                Shape{1, 1, branch_channels, branch_channels}, act, stride, BatchNormalization::Yes,
                prefix + "_trans");

            const Index branch_1 = add_conv(down,
                Shape{1, 1, out_channels, branch_channels}, act, stride, BatchNormalization::Yes,
                prefix + "_s1");

            const Shape spatial = get_layer(branch_1)->get_output_shape();
            const Index concatenated = add_layer(make_unique<Concatenation>(
                spatial, vector<Index>{branch_channels, branch_channels},
                prefix + "_cat"), {transformed, branch_1});
            return add_conv(concatenated,
                Shape{1, 1, 2 * branch_channels, out_channels}, act, stride, BatchNormalization::Yes,
                prefix + "_merge");
        };

        static const vector<pair<Index, Index>> stages = {
            {64, 1}, {128, 2}, {256, 8}, {512, 8}, {1024, 4}
        };

        Index last_index = add_layer(make_unique<Convolutional>(
            input_shape, Shape{3, 3, input_shape[2], 32},
            act, stride, "Same", BatchNormalization::Yes,
            use_csp ? "csp53_stem" : "dn53_stem"), {});

        BackboneFeatures features;
        Index input_channels = 32;
        for (size_t i = 0; i < stages.size(); ++i)
        {
            const auto& [channels, blocks_number] = stages[i];
            if (use_csp)
                last_index = add_csp_stage(last_index, input_channels, channels,
                    blocks_number, format("csp53_s{}", i + 1), i == 0);
            else
            {
                last_index = add_conv(last_index,
                    Shape{3, 3, input_channels, channels}, act, stride_2, BatchNormalization::Yes,
                    format("dn53_down_{}", i + 1));
                for (Index j = 0; j < blocks_number; ++j)
                    last_index = add_residual_block(last_index, channels, channels / 2,
                        format("dn53_s{}_b{}", i + 1, j + 1),
                        "_c1", "_c2", "_act");
            }

            input_channels = channels;
            if (i == 2) features.stride8 = last_index;
            if (i == 3) features.stride16 = last_index;
            if (i == 4) features.stride32 = last_index;
        }

        return features;
    }

    BackboneFeatures add_csp_darknet53_v11_backbone(
        const Shape& input_shape,
        Yolo::ModelSize model_size) const
    {
        constexpr array<Index, 4> stage_channels = {128, 256, 512, 1024};
        constexpr array<Index, 4> stage_depths = {3, 6, 6, 3};
        Index channels = scale_csp_v11_channels(64, model_size);
        const Shape stride_2{2, 2};

        Index last_index = add_layer(make_unique<Convolutional>(
            input_shape, Shape{3, 3, input_shape[2], channels},
            "Identity", stride_2, "Same", BatchNormalization::Yes, "c8_stem"), {});
        last_index = add_layer(make_unique<Activation>(
            get_layer(last_index)->get_output_shape(), act, "c8_stem_act"),
            {last_index});

        BackboneFeatures features;
        for (size_t stage = 0; stage < stage_channels.size(); ++stage)
        {
            const Index output_channels = scale_csp_v11_channels(stage_channels[stage], model_size);
            const Index blocks = scale_csp_v11_depth(stage_depths[stage], model_size);
            const string prefix = format("c8_s{}", stage + 1);
            last_index = add_csp_v11_block(last_index,
                Shape{3, 3, channels, output_channels}, stride_2, prefix + "_down");
            last_index = add_c2f(last_index, output_channels, output_channels, blocks, true, prefix);
            channels = output_channels;
            if (stage == 1) features.stride8 = last_index;
            if (stage == 2) features.stride16 = last_index;
        }

        features.stride32 = add_sppf(last_index, channels, "c8_sppf",
            [&](Index next_input, const Shape& kernel, const string& name)
            {
                return add_csp_v11_block(next_input, kernel, stride, name);
            });

        return features;
    }
};

struct YoloBuilder : VisionBuilder
{
    Index classes_number;
    Yolo::ClassActivation class_activation;
    Index reg_max;

    void apply_yolo_prior_bias(Index n_classes) const
    {
        static constexpr float PRIOR_BIAS = -4.5951f;
        const Index vpb = 5 + n_classes;
        for (const auto& layer : get_layers())
        {
            auto* conv = dynamic_cast<Convolutional*>(layer.get());
            if (!conv) continue;
            if (conv->get_label().rfind("yolo_logits", 0) != 0) continue;
            auto& views = conv->get_parameter_views();
            if (views.empty() || views[0].empty()) continue;
            float* b = views[0].as<float>();
            const Index n = conv->get_kernels_number();
            for (Index k = 0; k * vpb <= n - vpb; ++k)
                std::fill(b + k * vpb + 4, b + (k + 1) * vpb, PRIOR_BIAS);
        }
    }

    void finish_yolo() const
    {
        network.compile();
        network.set_parameters_random();
        apply_yolo_prior_bias(classes_number);
    }

    Index add_det_head(Index feature_index,
                       const vector<array<float, 2>>& head_anchors,
                       const string& name) const
    {
        const Index logits_index = add_conv(feature_index,
            Shape{1, 1, get_layer(feature_index)->get_output_shape()[2],
                  3 * (5 + classes_number)},
            "Identity", stride, BatchNormalization::No, "yolo_logits_" + name);

        const Index detection_index = add_layer(make_unique<Detection>(
                                                    get_layer(logits_index)->get_output_shape(),
                                                    head_anchors, "detection_" + name),
                                                {logits_index});
        static_cast<Detection&>(*get_layers().back())
            .set_class_activation(class_activation);
        return detection_index;
    }

    Index add_yolo_neck(Index idx, Index in_ch,
                        Index ch_small, Index ch_large, const string& pfx,
                        Index pairs = 2) const
    {
        Index x = add_conv(idx, Shape{1, 1, in_ch,     ch_small}, act, stride, BatchNormalization::Yes, pfx+"_c1");
        for (Index i = 0; i < pairs; ++i)
        {
            x = add_conv(x, Shape{3, 3, ch_small, ch_large}, act, stride,
                         BatchNormalization::Yes, pfx + format("_c{}", 2 * i + 2));
            x = add_conv(x, Shape{1, 1, ch_large, ch_small}, act, stride,
                         BatchNormalization::Yes, pfx + format("_c{}", 2 * i + 3));
        }
        return x;
    }

    Index add_top_down(Index lateral_index, Index c_index,
                       const string& upsampling_name, const string& concatenation_name) const
    {
        const Index up_index = add_layer(make_unique<Upsampling>(get_layer(lateral_index)->get_output_shape(),
                                                                 2, upsampling_name),
                                         {lateral_index});

        return add_layer(make_unique<Concatenation>(get_layer(c_index)->get_output_shape(),
                             vector<Index>{get_layer(up_index)->get_output_shape()[2],
                                           get_layer(c_index)->get_output_shape()[2]},
                             concatenation_name),
                         {up_index, c_index});
    }

    void add_v8_detection_head(Index feature_index,
                               const string& name,
                               Index box_head_channels,
                               Index cls_head_channels,
                               Index box_channels,
                               const function<Index(Index, const Shape&, const string&)>& add_block) const
    {
        const Index input_channels = get_layer(feature_index)->get_output_shape()[2];

        Index box = add_block(feature_index, Shape{3, 3, input_channels, box_head_channels}, name + "_box_c1");
        box       = add_block(box, Shape{3, 3, box_head_channels, box_head_channels}, name + "_box_c2");
        box       = add_conv(box, Shape{1, 1, box_head_channels, box_channels},
                             "Identity", stride, BatchNormalization::No, name + "_box_out");

        Index classes = add_block(feature_index, Shape{3, 3, input_channels, cls_head_channels}, name + "_cls_c1");
        classes       = add_block(classes, Shape{3, 3, cls_head_channels, cls_head_channels}, name + "_cls_c2");
        classes       = add_conv(classes, Shape{1, 1, cls_head_channels, classes_number},
                                 "Identity", stride, BatchNormalization::No, name + "_cls_out");

        const Shape spatial = get_layer(box)->get_output_shape();

        const Index concatenated = add_layer(make_unique<Concatenation>(
            spatial, vector<Index>{box_channels, classes_number}, name + "_cat"), {box, classes});

        add_layer(make_unique<DetectionV8>(get_layer(concatenated)->get_output_shape(),
                                           reg_max, name + "_det"), {concatenated});
    }
};

static const char* activation_name(VisionActivation activation)
{
    switch (activation)
    {
        case VisionActivation::LeakyReLU: return "LeakyReLU";
        case VisionActivation::SiLU: return "SiLU";
        case VisionActivation::ReLU: return "ReLU";
    }
    throw invalid_argument("Unknown backbone activation.");
}

static Yolo::Backbone backbone_kind(Darknet::Variant variant)
{
    using enum Darknet::Variant;
    switch (variant)
    {
        case DarknetTiny:      return Yolo::Backbone::DarknetTiny;
        case DarknetTinyV3:    return Yolo::Backbone::DarknetTinyV3;
        case Darknet53:        return Yolo::Backbone::Darknet53;
        case CSPDarknet53:     return Yolo::Backbone::CSPDarknet53;
        case CSPDarknet53v11:  return Yolo::Backbone::CSPDarknet53v11;
    }
    throw invalid_argument("Unknown Darknet variant.");
}

BackboneFeatures Vgg::build(Network& network, const Shape& shape, VisionActivation activation)
{
    throw_if(shape.get_rank() != 3, "Vgg requires height, width and channels.");
    return BackboneBuilder{{network, activation_name(activation)}}.add_vgg_backbone(shape);
}

BackboneFeatures Darknet::build(Network& network, const Shape& shape, Variant kind,
                                VisionActivation activation, ModelSize size)
{
    throw_if(shape.get_rank() != 3, "Darknet requires height, width and channels.");
    throw_if(size != ModelSize::l && kind != Variant::CSPDarknet53v11,
             "Only CSPDarknet53v11 supports model sizes.");
    const BackboneBuilder builder{{network, activation_name(activation)}};
    switch (kind)
    {
        case Variant::DarknetTiny: return builder.add_darknet_tiny_backbone(shape);
        case Variant::DarknetTinyV3: return builder.add_darknet_tiny_v3_backbone(shape);
        case Variant::Darknet53: return builder.add_darknet53_backbone(shape, false);
        case Variant::CSPDarknet53: return builder.add_darknet53_backbone(shape, true);
        case Variant::CSPDarknet53v11: return builder.add_csp_darknet53_v11_backbone(shape, size);
    }
    throw invalid_argument("Unknown Darknet variant.");
}

Vgg::Vgg(const Shape& shape, VisionActivation activation)
    : features(build(*this, shape, activation))
{
    finalize_build();
}

Darknet::Darknet(const Shape& shape, Variant new_variant, VisionActivation activation,
                 ModelSize model_size)
    : variant(new_variant), size(model_size)
{
    features = build(*this, shape, variant, activation, size);
    finalize_build();
}

static bool has_pyramid(Yolo::Backbone backbone)
{
    using enum Yolo::Backbone;
    return is_one_of(backbone, Darknet53, CSPDarknet53, ResNet50, Custom);
}

static void validate_yolo(const Shape& input_shape, Index classes_number,
                          const vector<array<float, 2>>& anchors, Index grid_size, Yolo::Backbone backbone,
                          Yolo::HeadStyle head_style, bool use_sppf, Index reg_max, Yolo::ModelSize model_size)
{
    using Backbone = Yolo::Backbone;
    using HeadStyle = Yolo::HeadStyle;
    using ModelSize = Yolo::ModelSize;
    throw_if(input_shape.get_rank() != 3, "Yolo: input shape must be rank 3 (H, W, C).");
    throw_if(classes_number <= 0 || anchors.empty(),
             "Yolo: classes_number and anchors must be valid.");
    throw_if(grid_size <= 0 || input_shape[0] <= 0 || input_shape[0] % 32 != 0
             || input_shape[0] / 32 != grid_size || input_shape[1] != input_shape[0],
             "Yolo: this minimal builder expects input H/W == grid_size * 32.");
    const bool pyramid = has_pyramid(backbone);
    if (head_style == HeadStyle::FPN)
    {
        throw_if(!pyramid && !is_one_of(backbone, Backbone::DarknetTiny, Backbone::DarknetTinyV3),
                 "Yolo: HeadStyle::FPN is not available for the chosen backbone; "
                 "use DarknetTiny, DarknetTinyV3, Darknet53 or CSPDarknet53.");
        throw_if(ssize(anchors) != 9 && ssize(anchors) != 6,
                 "Yolo: HeadStyle::FPN expects 6 anchors (2-head) or 9 anchors (3-head).");
        throw_if(backbone == Backbone::DarknetTinyV3 && ssize(anchors) != 6,
                 "Yolo: DarknetTinyV3 with HeadStyle::FPN is 2-head and requires exactly 6 anchors.");
    }
    if (head_style == HeadStyle::FPN && is_one_of(backbone, Backbone::DarknetTiny, Backbone::ResNet50,
                                                 Backbone::Darknet53, Backbone::CSPDarknet53))
        throw_if(anchors.size() != 9, "Three-scale FPN requires nine anchors.");
    if (head_style == HeadStyle::PANet)
    {
        throw_if(!pyramid,
                 "Yolo: PANet requires a three-scale backbone.");
        throw_if(ssize(anchors) != 9,
                 "Yolo: HeadStyle::PANet requires exactly 9 anchors.");
    }

    throw_if(head_style == HeadStyle::FPNv8
             && !pyramid && backbone != Backbone::CSPDarknet53v11,
             "Yolo: FPNv8 requires a three-scale backbone.");

    throw_if(backbone == Backbone::CSPDarknet53v11 && head_style != HeadStyle::FPNv8,
             "Yolo: CSPDarknet53v11 backbone only supports FPNv8 head style.");

    throw_if(reg_max < 1, "Yolo: reg_max must be at least 1.");

    throw_if(reg_max > 1 && head_style != HeadStyle::FPNv8,
             "Yolo: reg_max applies to HeadStyle::FPNv8 only; the anchor heads ignore it.");

    throw_if(use_sppf && !((pyramid
                            && (head_style == HeadStyle::FPN || head_style == HeadStyle::PANet))
                           || (backbone == Backbone::CSPDarknet53v11 && head_style == HeadStyle::FPNv8)),
             "Yolo: use_sppf applies to three-scale backbones with FPN/PANet, "
             "or CSPDarknet53v11 with FPNv8.");

    throw_if(model_size != ModelSize::l && backbone != Backbone::CSPDarknet53v11,
             "Yolo: model_size applies to the CSPDarknet53v11 backbone only.");
}

Yolo::Yolo(const Shape& input_shape,
                         Index classes_number,
                         const vector<array<float, 2>>& anchors,
                         Index grid_size,
                         Backbone backbone,
                         ClassActivation class_activation,
                         HeadStyle head_style,
                         BodyActivation body_activation,
                         bool use_sppf,
                         Index reg_max,
                         ModelSize model_size)
    : Network(NetworkTask::ObjectDetection),
      backbone(backbone)
{
    validate_yolo(input_shape, classes_number, anchors, grid_size, backbone, head_style,
                  use_sppf, reg_max, model_size);
    if (backbone == Backbone::ResNet50)
    {
        auto body = make_unique<ResNet>(ResNet::Depth::D50, input_shape, Shape{});
        const auto maps = body->get_feature_maps();
        extend_from(*body, maps.stride32, [&] {
            build_head(maps, classes_number, anchors, class_activation,
                       head_style, body_activation, use_sppf, reg_max, model_size);
        });
        return;
    }
    BackboneFeatures maps;
    if (backbone == Backbone::Vgg)
        maps = Vgg::build(*this, input_shape, body_activation);
    else
    {
        static constexpr std::array variants{
            Darknet::Variant::DarknetTiny, Darknet::Variant::DarknetTinyV3, Darknet::Variant::Darknet53,
            Darknet::Variant::CSPDarknet53, Darknet::Variant::CSPDarknet53v11};
        const auto selected = ranges::find(variants, backbone, backbone_kind);
        throw_if(selected == variants.end(), "YOLO requires a network for a custom backbone.");
        maps = Darknet::build(*this, input_shape, *selected, body_activation, model_size);
    }
    build_head(maps, classes_number, anchors, class_activation,
               head_style, body_activation, use_sppf, reg_max, model_size);
}

Yolo::Yolo(unique_ptr<Network> body, BackboneFeatures maps, Index classes_number,
           const vector<array<float, 2>>& anchors, HeadStyle head_style,
           ClassActivation class_activation, BodyActivation body_activation, bool use_sppf, Index reg_max)
    : Network(NetworkTask::ObjectDetection), backbone(Backbone::Custom)
{
    throw_if(!body, "YOLO requires a backbone.");
    ModelSize size = ModelSize::l;
    if (const auto* darknet = dynamic_cast<const Darknet*>(body.get()))
    {
        backbone = backbone_kind(darknet->get_variant());
        size = darknet->get_model_size();
    }
    const Shape shape = body->get_input_shape();
    throw_if(shape.get_rank() != 3, "YOLO requires a spatial backbone.");
    validate_yolo(shape, classes_number, anchors, shape[0] / 32, backbone, head_style, use_sppf, reg_max, size);
    const Index last_feature = head_style == HeadStyle::Single
        ? maps.stride32 : max({maps.stride8, maps.stride16, maps.stride32});
    extend_from(*body, last_feature, [&] {
        build_head(maps, classes_number, anchors, class_activation,
                   head_style, body_activation, use_sppf, reg_max, size);
    });
}

void Yolo::build_head(BackboneFeatures features, Index classes_number,
                      const vector<array<float, 2>>& anchors,
                      ClassActivation class_activation, HeadStyle head_style, BodyActivation body_activation,
                      bool use_sppf, Index reg_max, ModelSize model_size)
{
    const bool pyramid = has_pyramid(backbone);
    const bool two_scales = backbone == Backbone::DarknetTinyV3
        || (backbone == Backbone::Custom && head_style == HeadStyle::FPN && anchors.size() == 6);
    const Shape input_shape = get_input_shape();
    auto require_map = [&](Index index, Index factor) {
        throw_if(index < 0 || index >= get_layers_number(), "YOLO requires a stride-{} feature map.", factor);
        const Shape shape = get_layer(index)->get_output_shape();
        throw_if(shape.get_rank() != 3 || shape[0] != input_shape[0] / factor
                 || shape[1] != input_shape[1] / factor, "Invalid stride-{} feature shape.", factor);
    };
    require_map(features.stride32, 32);
    if (head_style != HeadStyle::Single)
    {
        require_map(features.stride16, 16);
        if (!two_scales) require_map(features.stride8, 8);
    }
    const char* act = activation_name(body_activation);
    const Shape stride{1, 1};

    const YoloBuilder builder{{*this, act, stride}, classes_number, class_activation, reg_max};
    const Shape stride_2{2, 2};

    if (two_scales)
    {
        const Index c3_index = features.stride16;
        const Index last_index = features.stride32;

        if (head_style == HeadStyle::FPN)
        {
            const vector<array<float, 2>> anchors_sorted = sort_anchors_by_area(anchors);

            const vector<array<float, 2>> anchors_small(anchors_sorted.begin(),     anchors_sorted.begin() + 3);
            const vector<array<float, 2>> anchors_large(next(anchors_sorted.begin(), 3), anchors_sorted.end());

            const Index c5_channels = get_layer(last_index)->get_output_shape()[2];
            const Index p5_conv = builder.add_conv(last_index, Shape{3, 3, c5_channels, 512}, act, stride,
                                                   BatchNormalization::Yes, "fpn_p5_conv");
            builder.add_det_head(p5_conv, anchors_large, "large");

            const Index p5_lateral = builder.add_conv(last_index, Shape{1, 1, c5_channels, 128}, act, stride,
                                                      BatchNormalization::Yes, "fpn_p5_lateral");

            const Index p4_concat = builder.add_top_down(
                p5_lateral, c3_index, "fpn_p5_upsampling", "fpn_p4_concatenation");

            const Index p4_channels = get_layer(p4_concat)->get_output_shape()[2];
            const Index p4_conv = builder.add_conv(p4_concat, Shape{3, 3, p4_channels, 256}, act, stride,
                                                   BatchNormalization::Yes, "fpn_p4_conv");
            builder.add_det_head(p4_conv, anchors_small, "small");

            builder.finish_yolo();
            return;
        }
    }
    else if (backbone == Backbone::CSPDarknet53v11)
    {
        const Index p3_idx = features.stride8;
        const Index p4_idx = features.stride16;
        const Index p5_idx = features.stride32;

        const Index c3 = builder.scale_csp_v11_channels(256, model_size);
        const Index c4 = builder.scale_csp_v11_channels(512, model_size);
        const Index c5 = builder.scale_csp_v11_channels(1024, model_size);

        if (head_style == HeadStyle::FPNv8)
        {
            const Index n12_ch = builder.scale_csp_v11_channels(512, model_size);
            const Index n15_ch = builder.scale_csp_v11_channels(256, model_size);
            const Index n18_ch = builder.scale_csp_v11_channels(512, model_size);
            const Index n21_ch = builder.scale_csp_v11_channels(1024, model_size);
            const Index nd_n = builder.scale_csp_v11_depth(3, model_size);

            const Index p4_concat = builder.add_top_down(
                p5_idx, p4_idx, "c8_fpn_p5_upsampling", "c8_fpn_p4_cat");
            const Index c8_n12 = builder.add_c2f(p4_concat, c5+c4, n12_ch, nd_n, false, "c8_n12");

            const Index p3_concat = builder.add_top_down(
                c8_n12, p3_idx, "c8_fpn_p4_upsampling", "c8_fpn_p3_cat");
            const Index c8_n15 = builder.add_c2f(p3_concat, n12_ch+c3, n15_ch, nd_n, false, "c8_n15");

            const Index n15_down = builder.add_csp_v11_block(c8_n15, Shape{3,3,n15_ch,n15_ch}, stride_2, "c8_pan_n4_down");
            add_layer(make_unique<Concatenation>(get_layer(c8_n12)->get_output_shape(),
                                                 vector<Index>{n15_ch,n12_ch}, "c8_pan_n4_cat"),
                      {n15_down, c8_n12});
            const Index c8_n18 = builder.add_c2f(get_layers_number()-1, n15_ch+n12_ch, n18_ch, nd_n, false, "c8_n18");

            const Index n18_down = builder.add_csp_v11_block(c8_n18, Shape{3,3,n18_ch,n18_ch}, stride_2, "c8_pan_n5_down");
            add_layer(make_unique<Concatenation>(get_layer(p5_idx)->get_output_shape(),
                                                 vector<Index>{n18_ch,c5}, "c8_pan_n5_cat"),
                      {n18_down, p5_idx});
            const Index c8_n21 = builder.add_c2f(get_layers_number()-1, n18_ch+c5, n21_ch, nd_n, false, "c8_n21");

            constexpr Index box_head_ch = 64;
            constexpr Index cls_head_ch = 128;  // matches official YOLOv8s cls branch width
            const Index box_ch = 4 * reg_max;

            const auto cba_block = [&](Index in, const Shape& kernel, const string& label)
                                   { return builder.add_csp_v11_block(in, kernel, stride, label); };

            builder.add_v8_detection_head(c8_n15, "c8_small",  box_head_ch, cls_head_ch, box_ch, cba_block);
            builder.add_v8_detection_head(c8_n18, "c8_medium", box_head_ch, cls_head_ch, box_ch, cba_block);
            builder.add_v8_detection_head(c8_n21, "c8_large",  box_head_ch, cls_head_ch, box_ch, cba_block);

            compile();
            set_parameters_random();
            bias_v8_class_logits(*this);
            return;
        }

    }
    else if (pyramid)
    {
        const Index c3_index = features.stride8;
        const Index c4_index = features.stride16;
        const Index c5_index = features.stride32;

        auto build_fpn_trunk = [&](Index entry, const string& pfx) -> array<Index, 3> {
            const Index p5n = builder.add_yolo_neck(entry, get_layer(entry)->get_output_shape()[2], 512, 1024, pfx + "neck_p5");

            const Index p5l = builder.add_conv(p5n, Shape{1, 1, 512, 256}, act, stride, BatchNormalization::Yes, pfx + "neck_p5_lat");
            const Index p4c = builder.add_top_down(
                p5l, c4_index, pfx + "fpn_p5_upsampling", pfx + "fpn_p4_cat");
            const Index p4n = builder.add_yolo_neck(p4c, get_layer(p4c)->get_output_shape()[2], 256, 512, pfx + "neck_p4");

            const Index p4l = builder.add_conv(p4n, Shape{1, 1, 256, 128}, act, stride, BatchNormalization::Yes, pfx + "neck_p4_lat");
            const Index p3c = builder.add_top_down(
                p4l, c3_index, pfx + "fpn_p4_upsampling", pfx + "fpn_p3_cat");
            return {p5n, p4n, builder.add_yolo_neck(p3c, get_layer(p3c)->get_output_shape()[2], 128, 256, pfx + "neck_p3")};
        };

        if (head_style == HeadStyle::FPN || head_style == HeadStyle::PANet)
        {
            throw_if(ssize(anchors) != 9, "Yolo: three-scale FPN/PANet requires exactly 9 anchors.");

            const vector<array<float,2>> anchors_sorted = sort_anchors_by_area(anchors);
            const vector<array<float,2>> anchors_small (anchors_sorted.begin(),     anchors_sorted.begin()+3);
            const vector<array<float,2>> anchors_medium(anchors_sorted.begin()+3,   anchors_sorted.begin()+6);
            const vector<array<float,2>> anchors_large (anchors_sorted.begin()+6,   anchors_sorted.end());

            Index fpn_entry = c5_index;
            if (use_sppf)
                fpn_entry = builder.add_sppf(c5_index, get_layer(c5_index)->get_output_shape()[2], "sppf",
                                     [&](Index in, const Shape& kernel, const string& name)
                                     { return builder.add_conv(in, kernel, act, stride, BatchNormalization::Yes, name); });

            const auto [p5n, p4n, p3n] = build_fpn_trunk(fpn_entry, "");

            if (head_style == HeadStyle::FPN)
            {

                const Index p5d = builder.add_conv(p5n, Shape{3, 3, 512, 1024}, act, stride, BatchNormalization::Yes, "neck_p5_pre");
                builder.add_det_head(p5d, anchors_large, "large");
                const Index p4d = builder.add_conv(p4n, Shape{3, 3, 256, 512}, act, stride, BatchNormalization::Yes, "neck_p4_pre");
                builder.add_det_head(p4d, anchors_medium, "medium");
                const Index p3d = builder.add_conv(p3n, Shape{3, 3, 128, 256}, act, stride, BatchNormalization::Yes, "neck_p3_pre");
                builder.add_det_head(p3d, anchors_small, "small");
            }
            else
            {

                const Index p3d = builder.add_conv(p3n, Shape{3, 3, 128, 256}, act, stride, BatchNormalization::Yes, "neck_p3_pre");
                builder.add_det_head(p3d, anchors_small, "small");

                const Index n3_down = builder.add_conv(p3n, Shape{3, 3, 128, 256}, act, stride_2, BatchNormalization::Yes, "pan_n3_down");
                auto n4_merge = make_unique<Concatenation>(get_layer(p4n)->get_output_shape(),
                                                           vector<Index>{256, 256}, "pan_n4_cat");
                const Index n4c = add_layer(std::move(n4_merge), {n3_down, p4n});
                const Index n4n = builder.add_yolo_neck(n4c, 512, 256, 512, "pan_n4", 1);
                const Index n4d = builder.add_conv(n4n, Shape{3, 3, 256, 512}, act, stride, BatchNormalization::Yes, "pan_n4_pre");
                builder.add_det_head(n4d, anchors_medium, "medium");

                const Index n4_down = builder.add_conv(n4n, Shape{3, 3, 256, 512}, act, stride_2, BatchNormalization::Yes, "pan_n4_down");
                auto n5_merge = make_unique<Concatenation>(get_layer(p5n)->get_output_shape(),
                                                           vector<Index>{512, 512}, "pan_n5_cat");
                const Index n5c = add_layer(std::move(n5_merge), {n4_down, p5n});
                const Index n5n = builder.add_yolo_neck(n5c, 1024, 512, 1024, "pan_n5", 1);
                const Index n5d = builder.add_conv(n5n, Shape{3, 3, 512, 1024}, act, stride, BatchNormalization::Yes, "pan_n5_pre");
                builder.add_det_head(n5d, anchors_large, "large");
            }

            builder.finish_yolo();
            return;
        }

        if (head_style == HeadStyle::FPNv8)
        {

            constexpr Index head_ch = 64;

            const Index box_ch = 4 * reg_max;

            const auto conv_block = [&](Index in, const Shape& kernel, const string& label)
                                    { return builder.add_conv(in, kernel, act, stride, BatchNormalization::Yes, label); };

            const auto [p5n, p4n, p3n] = build_fpn_trunk(c5_index, "v8_");

            const Index p5d = builder.add_conv(p5n, Shape{3, 3, 512, 1024}, act, stride, BatchNormalization::Yes, "v8_neck_p5_pre");
            builder.add_v8_detection_head(p5d, "v8_large",  head_ch, head_ch, box_ch, conv_block);
            const Index p4d = builder.add_conv(p4n, Shape{3, 3, 256, 512}, act, stride, BatchNormalization::Yes, "v8_neck_p4_pre");
            builder.add_v8_detection_head(p4d, "v8_medium", head_ch, head_ch, box_ch, conv_block);
            const Index p3d = builder.add_conv(p3n, Shape{3, 3, 128, 256}, act, stride, BatchNormalization::Yes, "v8_neck_p3_pre");
            builder.add_v8_detection_head(p3d, "v8_small",  head_ch, head_ch, box_ch, conv_block);

            compile();
            set_parameters_random();
            bias_v8_class_logits(*this);
            return;
        }
    }
    else if (backbone == Backbone::DarknetTiny)
    {
        const Index c3_index = features.stride8;
        const Index c4_index = features.stride16;
        const Index c5_index = features.stride32;

        if (head_style == HeadStyle::FPN)
        {
            throw_if(ssize(anchors) != 9,
                     "Yolo: DarknetTiny FPN (3-head) requires exactly 9 anchors.");
            const vector<array<float, 2>> anchors_sorted = sort_anchors_by_area(anchors);

            const vector<array<float, 2>> anchors_small (anchors_sorted.begin(),     anchors_sorted.begin() + 3);
            const vector<array<float, 2>> anchors_medium(anchors_sorted.begin() + 3, anchors_sorted.begin() + 6);
            const vector<array<float, 2>> anchors_large (anchors_sorted.begin() + 6, anchors_sorted.end());

            const Index p5_lateral = builder.add_conv(c5_index,
                Shape{1, 1, get_layer(c5_index)->get_output_shape()[2], 256},
                act, stride, BatchNormalization::Yes, "fpn_p5_lateral");
            builder.add_det_head(p5_lateral, anchors_large, "large");

            const Index p4_concatenation = builder.add_top_down(
                p5_lateral, c4_index, "fpn_p5_upsampling", "fpn_p4_concatenation");

            const Index p4_lateral = builder.add_conv(p4_concatenation,
                Shape{1, 1, get_layer(p4_concatenation)->get_output_shape()[2], 256},
                act, stride, BatchNormalization::Yes, "fpn_p4_lateral");
            builder.add_det_head(p4_lateral, anchors_medium, "medium");

            const Index p3_concatenation = builder.add_top_down(
                p4_lateral, c3_index, "fpn_p4_upsampling", "fpn_p3_concatenation");

            const Index p3_lateral = builder.add_conv(p3_concatenation,
                Shape{1, 1, get_layer(p3_concatenation)->get_output_shape()[2], 128},
                act, stride, BatchNormalization::Yes, "fpn_p3_lateral");
            builder.add_det_head(p3_lateral, anchors_small, "small");

            builder.finish_yolo();
            return;
        }
    }

    const Index detection_channels = ssize(anchors) * (5 + classes_number);

    const Shape feature_shape = get_layer(features.stride32)->get_output_shape();
    add_layer(make_unique<Convolutional>(feature_shape,
                                         Shape{1, 1, feature_shape[2], detection_channels},
                                         "Identity", stride, "Same", BatchNormalization::No,
                                         "yolo_logits"), {features.stride32});

    add_layer(make_unique<Detection>(get_output_shape(), anchors, "detection_layer"));
    static_cast<Detection&>(*get_layers().back())
        .set_class_activation(class_activation);

    add_layer(make_unique<NonMaxSuppression>(get_output_shape(),
                                             ssize(anchors),
                                             0.5f,
                                             0.4f,
                                             "non_max_suppression_layer"));

    builder.finish_yolo();
}

Index Yolo::load_pretrained_backbone(
    const filesystem::path& data_directory)
{
    const auto download_weights = [&](const string_view filename,
                                      const string_view url)
    {
        const filesystem::path path = data_directory / filename;
        download_if_missing(path, string(url));
        return path;
    };

    constexpr string_view YOLO_V4_URL =
        "https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v3_optimal/yolov4.conv.137";

    switch (backbone)
    {
        case Backbone::DarknetTinyV3:
            return load_darknet_backbone(
                *this,
                download_weights("yolov3-tiny.weights",
                                 "https://pjreddie.com/media/files/yolov3-tiny.weights"),
                8);

        case Backbone::Darknet53:
            return load_darknet_backbone(
                *this,
                download_weights("darknet53.conv.74",
                                 "https://pjreddie.com/media/files/darknet53.conv.74"),
                52);

        case Backbone::CSPDarknet53:
            return load_darknet_backbone(
                *this,
                download_weights("yolov4.conv.137", YOLO_V4_URL),
                72);

        case Backbone::CSPDarknet53v11:
            return load_darknet_backbone_v11(
                *this,
                download_weights("yolov4.conv.137", YOLO_V4_URL));

        case Backbone::ResNet50:
        case Backbone::Custom:
        case Backbone::Vgg:
        case Backbone::DarknetTiny:
            throw runtime_error(
                "Yolo::load_pretrained_backbone: the selected backbone has no pretrained weights.");
    }

    throw runtime_error(
        "Yolo::load_pretrained_backbone: unsupported backbone.");
}

#endif

#ifndef OPENNN_NO_VISION

namespace
{

using DarknetFile = unique_ptr<FILE, int (*)(FILE*)>;

DarknetFile open_darknet_weights(const filesystem::path& weights_path, const char* who)
{
    DarknetFile file(fopen(weights_path.string().c_str(), "rb"), &fclose);
    throw_if(!file, "{}: cannot open file: {}", who, weights_path.string());

    int32_t header[3];
    int64_t seen;
    throw_if(fread(header, sizeof(int32_t), 3, file.get()) != 3,
             "{}: failed to read header.", who);
    throw_if(fread(&seen, sizeof(int64_t), 1, file.get()) != 1,
             "{}: failed to read header seen.", who);

    logging::info() << "Darknet weights header: major=" << header[0]
         << " minor=" << header[1]
         << " revision=" << header[2]
         << " seen=" << seen << "\n";

    return file;
}

}

Index load_darknet_backbone(Network& network,
                            const filesystem::path& weights_path,
                            Index n_backbone_convs)
{
    const DarknetFile file = open_darknet_weights(weights_path, "load_darknet_backbone");
    FILE* const f = file.get();

    if (n_backbone_convs <= 0) return 0;

    Index loaded = 0;

    for (const unique_ptr<Layer>& layer : network.get_layers())
    {
        auto* const convolutional = dynamic_cast<Convolutional*>(layer.get());

        if (!convolutional) continue;

        convolutional->load_darknet_weights(f);
        ++loaded;

        logging::info() << format("Loaded Darknet convolution {} of {} from {}\n",
                                  loaded, n_backbone_convs, weights_path.string());

        if (loaded == n_backbone_convs) break;
    }

    return loaded;
}

Index load_darknet_backbone_v11(Network& network,
                                const filesystem::path& weights_path)
{
    const DarknetFile file = open_darknet_weights(weights_path, "load_darknet_backbone_v11");
    FILE* const f = file.get();

    static const pair<const char*, size_t> targets[] = {
        {"c8_stem",    0},
        {"c8_s1_down", 0},
        {"c8_s2_down", 42368},
        {"c8_s3_down", 79872},
        {"c8_s4_down", 811520},
    };

    map<string, Convolutional*> label_to_conv;
    for (const auto& layer : network.get_layers())
    {
        auto* conv = dynamic_cast<Convolutional*>(layer.get());
        if (conv) label_to_conv[conv->get_label()] = conv;
    }

    Index loaded = 0;
    for (const auto& [label, skip_floats] : targets)
    {
        if (skip_floats > 0)
            fseek(f, long(skip_floats) * long(sizeof(float)), SEEK_CUR);

        auto it = label_to_conv.find(label);
        throw_if(it == label_to_conv.end(),
                 "load_darknet_backbone_v11: layer {} is not in the network; "
                 "the backbone does not match this loader.", label);

        it->second->load_darknet_weights(f);
        ++loaded;
        logging::info() << "Loaded pretrained downsampling conv \"" << label << "\" from yolov4.conv.137\n";
    }

    return loaded;
}

#endif

}
