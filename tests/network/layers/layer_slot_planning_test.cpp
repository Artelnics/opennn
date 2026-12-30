// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"

#include "opennn/network/layers/activation_layer.h"
#include "opennn/network/layers/c2psa_layer.h"
#include "opennn/network/layers/dense_layer.h"

using namespace opennn;

TEST(LayerSlotPlanningTest, StandaloneActivationOnlyNeedsItsOutput)
{
    const Activation activation(Shape{8}, "ReLU");
    const auto specs = activation.get_forward_specs(3);
    ASSERT_EQ(specs.size(), 1u);
    EXPECT_EQ(specs.front().shape, (Shape{3, 8}));
}

TEST(LayerSlotPlanningTest, DropoutMaskIsTrainingOnlyAndFollowsTheRate)
{
    opennn::Dense dense(Shape{4}, Shape{8}, "ReLU");
    const auto masks = [&]
    {
        const auto specs = dense.get_forward_specs(3);
        size_t count = 0;
        for (size_t i = 0; i < specs.size(); ++i)
        {
            if (specs[i].dtype != Type::INT8 || specs[i].shape.empty()) continue;
            EXPECT_EQ(specs[i].shape, (Shape{3, 8}));
            EXPECT_EQ(specs[i].kind, ForwardSlotKind::TrainingOnly);
            ++count;
        }
        return count;
    };

    EXPECT_EQ(masks(), 0u);
    dense.set_dropout_rate(0.5f);
    EXPECT_EQ(masks(), 1u);
    dense.set_dropout_rate(0.0f);
    EXPECT_EQ(masks(), 0u);
}

TEST(LayerSlotPlanningTest, C2PSAReservesTheSameScratchOnEveryDevice)
{
    C2PSA layer(Shape{2, 3, 8});
    const auto cpu_forward = layer.get_forward_specs(1);
    const auto cpu_backward = layer.get_backward_specs(1);
    layer.set_compute_device(Device::CUDA);
    const auto gpu_forward = layer.get_forward_specs(1);
    const auto gpu_backward = layer.get_backward_specs(1);

    EXPECT_EQ(cpu_forward, gpu_forward);
    EXPECT_EQ(cpu_backward, gpu_backward);
    ASSERT_GE(cpu_forward.size(), 2u);
    ASSERT_GE(cpu_backward.size(), 2u);
    const size_t scratch = cpu_forward.size() - 2;
    EXPECT_EQ(cpu_forward[scratch].kind, ForwardSlotKind::Transient);
    EXPECT_EQ(cpu_forward[scratch].shape, (Shape{1, 6, 4}));
    EXPECT_EQ(cpu_backward.back().shape, (Shape{1, 6, 34}));
}
