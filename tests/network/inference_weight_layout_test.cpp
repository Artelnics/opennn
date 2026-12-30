// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"

#include "tests/network/llm_test_helpers.h"

#include "opennn/core/configuration.h"
#include "opennn/core/device_backend.h"
#include "opennn/core/tensor_operations.h"
#include "opennn/models/models.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/network/layers/linear_projection.h"
#include "opennn/network/network.h"

using namespace opennn;
using namespace opennn_test;

#ifdef OPENNN_HAS_CUDA

// Which projections inference holds transposed, [outputs, inputs], depends on
// the device: each architecture's run checks the layout it deploys. Where fp32
// is not held transposed (fp32_inference_weights_transposed: from compute
// capability 9.0, with TF32), fp32 is not deployed at all, so there the fp32
// cases check only that nothing is transposed; Hopper exercises the fp32 rules.

// Each projection of a deployed network as its layer's label, followed by '*'
// when inference holds it transposed.
static vector<string> weight_layout(Network& network)
{
    vector<string> layout;
    for (const auto& layer : network.get_layers())
        for (const LinearProjection* projection : layer->get_projections())
            layout.push_back(layer->get_label() + (projection->transposed_inference_active ? "*" : ""));
    return layout;
}

// Qwen3 holds each down projection transposed, as it asks, and in INT8 both
// projections of each gated layer too; the lm_head reads the embedding.
TEST(InferenceWeightLayout, Qwen3Gpu)
{
    if (!device::has_cuda_device() || device::cuda_compute_capability() < 80)
        GTEST_SKIP() << "An Ampere or newer CUDA device is required.";
    const ScopeExit reset_configuration([] { Configuration::instance().set(Device::CPU, Type::FP32); });

    for (const Type type : {Type::BF16, Type::INT8})
    {
        SCOPED_TRACE(type == Type::INT8 ? "int8" : "bf16");
        Configuration::instance().set(Device::CUDA, type);
        const unique_ptr<Qwen3> network = make_filled_qwen(TINY);
        network->upload_parameters_for_inference();

        vector<string> expected;
        for (Index i = 0; i < TINY.layers; ++i)
        {
            const string gate_up = format("gate_up_{}", i) + (type == Type::INT8 ? "*" : "");
            expected.insert(expected.end(), {gate_up, gate_up, format("down_{}*", i)});
        }
        expected.push_back("lm_head");
        EXPECT_EQ(weight_layout(*network), expected);

        const auto check_tied_weight = [&]
        {
            const auto& head = *network->get_layer("lm_head");
            const auto tie = head.get_tied_weight();
            ASSERT_EQ(tie.source, network->get_layer("embed_tokens").get());
            const auto& weight = head.get_parameter_views().at(tie.spec_index);
            EXPECT_EQ(weight.get_type(), type);
            ASSERT_NE(weight.get_data(), nullptr);
            EXPECT_EQ(weight.get_data(), tie.source->get_parameter_views().at(tie.source_spec_index).get_data());
            if (type != Type::INT8) return;

            const auto& scale = head.get_parameter_scales().at(tie.spec_index);
            EXPECT_EQ(scale.get_type(), Type::FP32);
            EXPECT_EQ(scale.size(), TINY.vocab + 1);
            ASSERT_NE(scale.get_data(), nullptr);
            EXPECT_EQ(scale.get_data(), tie.source->get_parameter_scales().at(tie.source_spec_index).get_data());
        };
        check_tied_weight();
        network->link_parameters();
        check_tied_weight();

        network->compile(Device::CPU);
        for (const auto& projection : weight_layout(*network))
            EXPECT_FALSE(projection.ends_with('*')) << projection;
    }
}

// A transformer holds its dense layers transposed in fp32 where the device
// prefers that layout, and its attention projections never.
TEST(InferenceWeightLayout, TransformerGpu)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    const ScopeExit reset_configuration([] { Configuration::instance().set(Device::CPU, Type::FP32); });

    for (const Type type : {Type::FP32, Type::BF16})
    {
        if (type == Type::BF16 && device::cuda_compute_capability() < 80) continue;
        SCOPED_TRACE(type == Type::BF16 ? "bf16" : "fp32");
        Configuration::instance().set(Device::CUDA, type);
        Transformer transformer(8, 8, 20, 20, 16, 2, 32, 1);
        transformer.upload_parameters_for_inference();

        const string held = type == Type::FP32 && fp32_inference_weights_transposed() ? "*" : "";
        vector<string> expected;
        for (const auto& layer : transformer.get_layers())
        {
            const bool dense = dynamic_cast<const opennn::Dense*>(layer.get()) != nullptr;
            for (size_t i = 0; i < layer->get_projections().size(); ++i)
                expected.push_back(layer->get_label() + (dense ? held : ""));
        }
        // Three attention layers of four projections and five dense layers.
        EXPECT_EQ(ssize(expected), 17);
        EXPECT_EQ(weight_layout(transformer), expected);
    }
}

// A hidden fp32 layer is held transposed where the device prefers that layout,
// unless a one-output layer computing through it reads only the stored layout;
// one output is the same bytes either way.
TEST(InferenceWeightLayout, DenseReluHeadGpu)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    const ScopeExit reset_configuration([] { Configuration::instance().set(Device::CPU, Type::FP32); });

    for (const Type type : {Type::FP32, Type::BF16})
    {
        if (type == Type::BF16 && device::cuda_compute_capability() < 80) continue;
        SCOPED_TRACE(type == Type::BF16 ? "bf16" : "fp32");
        Configuration::instance().set(Device::CUDA, type);
        Network network;
        network.add_layer(make_unique<opennn::Dense>(Shape{32}, Shape{128}, "ReLU", BatchNormalization::No, "first"));
        network.add_layer(make_unique<opennn::Dense>(Shape{128}, Shape{128}, "ReLU", BatchNormalization::No, "second"));
        network.add_layer(make_unique<opennn::Dense>(Shape{128}, Shape{1}, "Sigmoid", BatchNormalization::No, "head"));
        network.compile();
        ASSERT_TRUE(static_cast<const opennn::Dense&>(*network.get_layer(2)).single_output_relu_fusion_wired());
        network.upload_parameters_for_inference();

        const bool fp32_held = type == Type::FP32 && fp32_inference_weights_transposed();
        const bool second_held = fp32_held && relu_head_reads_transposed_weights(Type::FP32);
        EXPECT_EQ(weight_layout(network),
                  (vector<string>{fp32_held ? "first*" : "first", second_held ? "second*" : "second", "head"}));
    }
}

#endif
