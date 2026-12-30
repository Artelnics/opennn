// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"

#include "opennn/core/shared_instance.h"

using namespace opennn;

// The blocks of allocate_shared'd Tracked instances still allocated: a weak
// reference keeps its block until the registry erases it.
static int live_tracked_blocks = 0;

namespace
{

struct Probe
{
    int value = 0;
};

// A value type of its own, so its registry holds only one test's entries.
struct Tracked
{
    int value = 0;
};

template<typename T>
struct CountingAllocator
{
    using value_type = T;

    CountingAllocator() = default;

    template<typename U>
    CountingAllocator(const CountingAllocator<U>&) noexcept {}

    T* allocate(const size_t count)
    {
        ++live_tracked_blocks;
        return allocator<T>().allocate(count);
    }

    void deallocate(T* pointer, const size_t count) noexcept
    {
        --live_tracked_blocks;
        allocator<T>().deallocate(pointer, count);
    }

    friend bool operator==(const CountingAllocator&, const CountingAllocator&) { return true; }
};

}

TEST(SharedInstanceTest, EqualKeysShareTheInstanceWhileItLives)
{
    int builds = 0;
    const auto build = [&] { ++builds; return make_shared<const Probe>(Probe{builds}); };

    const shared_ptr<const Probe> first = shared_instance<int, Probe>(1, build);
    const shared_ptr<const Probe> again = shared_instance<int, Probe>(1, build);
    const shared_ptr<const Probe> other = shared_instance<int, Probe>(2, build);

    EXPECT_EQ(first, again);
    EXPECT_NE(first, other);
    EXPECT_EQ(builds, 2);
    EXPECT_EQ(first->value, 1);
    EXPECT_EQ(other->value, 2);
}

TEST(SharedInstanceTest, ABuildThatThrowsRegistersNothing)
{
    const auto failing = []() -> shared_ptr<const Probe> { throw runtime_error("no plan"); };
    EXPECT_THROW((shared_instance<int, Probe>(3, failing)), runtime_error);

    const shared_ptr<const Probe> built =
        shared_instance<int, Probe>(3, [] { return make_shared<const Probe>(Probe{7}); });
    EXPECT_EQ(built->value, 7);
}

TEST(SharedInstanceTest, ExpiredEntriesGoAndTheirKeysBuildAgain)
{
    int builds = 0;
    const auto build = [&]
    {
        ++builds;
        return allocate_shared<Tracked>(CountingAllocator<Tracked>(), Tracked{builds});
    };

    shared_ptr<const Tracked> first = shared_instance<int, Tracked>(1, build);
    ASSERT_EQ(live_tracked_blocks, 1);

    first.reset();
    EXPECT_EQ(live_tracked_blocks, 1);

    const shared_ptr<const Tracked> second = shared_instance<int, Tracked>(2, build);
    EXPECT_EQ(live_tracked_blocks, 1);

    const shared_ptr<const Tracked> rebuilt = shared_instance<int, Tracked>(1, build);
    EXPECT_EQ(builds, 3);
    EXPECT_EQ(rebuilt->value, 3);
    EXPECT_EQ(live_tracked_blocks, 2);
}
