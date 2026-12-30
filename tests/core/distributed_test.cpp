// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"

#include "opennn/core/distributed.h"

using namespace opennn;

TEST(DistributedTest, ProcessRunsAloneWithoutLaunch)
{
    if (getenv("OPENNN_WORLD_SIZE") != nullptr) GTEST_SKIP() << "Started by a data-parallel launch.";

    EXPECT_EQ(distributed::world_size(), 1);
    EXPECT_EQ(distributed::rank(), 0);
    EXPECT_FALSE(distributed::is_enabled());
}

TEST(DistributedTest, CollectivesRefuseSingleProcess)
{
    if (getenv("OPENNN_WORLD_SIZE") != nullptr) GTEST_SKIP() << "Started by a data-parallel launch.";

    // Without NCCL they throw for the build; with it, because no other process exists.
    float value = 1.0f;
    EXPECT_THROW(distributed::average(&value, 1), runtime_error);

    std::array<double, 1> values{1.0};
    EXPECT_THROW(distributed::sum(values), runtime_error);
}

TEST(DistributedTest, ShardsAreContiguousAndEqual)
{
    vector<vector<Index>> batches{{0, 1, 2, 3, 4, 5, 6, 7}, {8, 9, 10, 11}};

    vector<vector<Index>> first = batches;
    distributed::keep_shard(first, 0, 2);
    EXPECT_EQ(first, (vector<vector<Index>>{{0, 1, 2, 3}, {8, 9}}));

    vector<vector<Index>> second = batches;
    distributed::keep_shard(second, 1, 2);
    EXPECT_EQ(second, (vector<vector<Index>>{{4, 5, 6, 7}, {10, 11}}));
}

TEST(DistributedTest, ShardsDropRemainderAndTinyBatches)
{
    // 7 samples over 3 processes: 2 each, the 7th is left out; 2 samples are too few for 3.
    vector<vector<Index>> batches{{0, 1, 2, 3, 4, 5, 6}, {7, 8}};

    distributed::keep_shard(batches, 2, 3);
    EXPECT_EQ(batches, (vector<vector<Index>>{{4, 5}}));
}

TEST(DistributedTest, SingleProcessKeepsEveryBatch)
{
    const vector<vector<Index>> batches{{0, 1, 2}, {3}};

    vector<vector<Index>> kept = batches;
    distributed::keep_shard(kept, 0, 1);
    EXPECT_EQ(kept, batches);
}

TEST(DistributedTest, ShardRejectsRankOutsideWorld)
{
    vector<vector<Index>> batches{{0, 1}};

    EXPECT_THROW(distributed::keep_shard(batches, 2, 2), runtime_error);
    EXPECT_THROW(distributed::keep_shard(batches, -1, 2), runtime_error);
    EXPECT_THROW(distributed::keep_shard(batches, 0, 0), runtime_error);
}

TEST(DistributedTest, BucketsCloseOnceTheyHoldTheirSize)
{
    vector<float> storage(4096);
    const auto range = [&](size_t first, size_t count) { return span<float>(storage.data() + first, count); };

    // 4 + 4096 bytes reach a 4096-byte bucket; the last bucket takes what is left.
    const vector<span<float>> ranges{range(0, 1), range(1, 1024), range(1025, 10), range(1035, 2048)};

    EXPECT_EQ(distributed::GradientBuckets::plan(ranges, 4096), (vector<size_t>{2, 4}));
    EXPECT_EQ(distributed::GradientBuckets::plan(ranges, 1), (vector<size_t>{1, 2, 3, 4}));
    EXPECT_EQ(distributed::GradientBuckets::plan(ranges, Index(1) << 30), (vector<size_t>{4}));
    EXPECT_TRUE(distributed::GradientBuckets::plan({}, 4096).empty());
    EXPECT_THROW(distributed::GradientBuckets::plan(ranges, 0), runtime_error);
}
