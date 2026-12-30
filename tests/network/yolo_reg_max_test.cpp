// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"

#include "opennn/models/models.h"

using namespace opennn;

template<typename Build>
static string rejection(const Build& build)
{
    try
    {
        build();
    }
    catch (const runtime_error& error)
    {
        return error.what();
    }
    return "built";
}

// reg_max counts the distribution bins of a box side, so it is at least 1. Both builders
// reject a smaller one with their other arguments, before they add a layer: the message is
// Yolo's, not that of the DetectionV8 head the build would reach last.
TEST(YoloFPN, RejectsRegMaxBelowOneBeforeAddingLayers)
{
    const vector<std::array<float, 2>> anchors(9, {0.1f, 0.1f});

    for (const Yolo::Backbone backbone : {Yolo::Backbone::Darknet53, Yolo::Backbone::CSPDarknet53v11})
        for (const Index reg_max : {Index(0), Index(-1)})
        {
            const string message = rejection([&]
            {
                Yolo network(Shape{320, 320, 3}, 4, anchors, 10, backbone, Yolo::ClassActivation::Sigmoid,
                             Yolo::HeadStyle::FPNv8, Yolo::BodyActivation::LeakyReLU, false, reg_max);
            });
            EXPECT_TRUE(message.starts_with("Yolo: reg_max must be at least 1")) << message;
        }

    auto body = make_unique<ResNet>(ResNet::Depth::D18, Shape{32, 32, 3}, Shape{3});
    const BackboneFeatures maps = body->get_feature_maps();
    const string message = rejection([&]
    {
        Yolo network(std::move(body), maps, 2, anchors, Yolo::HeadStyle::FPNv8, Yolo::ClassActivation::Sigmoid,
                     Yolo::BodyActivation::LeakyReLU, false, 0);
    });
    EXPECT_TRUE(message.starts_with("Yolo: reg_max must be at least 1")) << message;
}
