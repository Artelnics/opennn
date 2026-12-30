// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"

#include <limits>

#include "opennn/dataset/yolo_dataset.h"

using namespace opennn;

static constexpr float nan_score = std::numeric_limits<float>::quiet_NaN();

// A NaN score fails the confidence threshold, so it neither takes part in the score order
// nor suppresses the boxes it overlaps: the boxes kept are the best-scoring finite ones.
// One cell holds three boxes of class 0 at the same place, scored NaN, 0.3 and 0.9, and
// another cell, far from it, a box scored NaN.
TEST(YoloInference, DecodeFpnDropsNanScores)
{
    const Index grid = 4;
    const Index boxes_per_cell = 3;
    const Index classes = 2;
    const Index values_per_box = 5 + classes;
    vector<float> head(size_t(grid * grid * boxes_per_cell * values_per_box), 0.0f);

    const auto plant = [&](Index row, Index column, Index slot, float objectness)
    {
        float* box = head.data() + ((row * grid + column) * boxes_per_cell + slot) * values_per_box;
        box[0] = 0.5f;
        box[1] = 0.5f;
        box[2] = 0.2f;
        box[3] = 0.2f;
        box[4] = objectness;
        box[5] = 1.0f;
    };
    plant(0, 0, 0, nan_score);
    plant(0, 0, 1, 0.3f);
    plant(0, 0, 2, 0.9f);
    plant(3, 3, 0, nan_score);

    const vector<YoloDetection> detections = decode_yolo_fpn_detections(
        {YoloFpnHead{head, grid, boxes_per_cell, classes}}, 100, 100, 100, 100);

    ASSERT_EQ(detections.size(), 1u);
    EXPECT_FLOAT_EQ(detections[0].score, 0.9f);
    EXPECT_EQ(detections[0].class_id, 0);
}

// The same for an anchor-free head, whose cells without bins hold their box's centre
// offsets, width and height, then the class scores: three cells of a row hold overlapping
// class-0 boxes scored NaN, 0.3 and 0.9, in that order.
TEST(YoloInference, DecodeV8DropsNanScores)
{
    const Index grid = 4;
    const Index classes = 2;
    const Index channels = 4 + classes;
    vector<float> head(size_t(grid * grid * channels), 0.0f);

    const auto plant = [&](Index column, float score)
    {
        float* cell = head.data() + column * channels;
        cell[0] = 0.5f;
        cell[1] = 0.5f;
        cell[2] = 2.0f;
        cell[3] = 2.0f;
        cell[4] = score;
    };
    plant(0, nan_score);
    plant(1, 0.3f);
    plant(2, 0.9f);

    const vector<YoloDetection> detections = decode_yolo_v8_fpn_detections(
        {YoloFpnHead{head, grid, 1, classes}}, 100, 100, 100, 100);

    ASSERT_EQ(detections.size(), 1u);
    EXPECT_FLOAT_EQ(detections[0].score, 0.9f);
    EXPECT_EQ(detections[0].class_id, 0);
    EXPECT_NEAR(detections[0].center_x, 62.5f, 1e-3f);
}
