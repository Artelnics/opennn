// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/core/memory_pool.h"

namespace opennn
{

// Occupied intervals are ordered by start address, and may overlap.
static Index lowest_free_offset(auto&& occupied, Index bytes)
{
    Index offset = 0;
    for (const auto& [begin, end] : occupied)
    {
        if (begin >= offset && begin - offset >= bytes) return offset;
        offset = std::max(offset, end);
    }

    throw_if(offset > numeric_limits<Index>::max() - bytes,
             "memory pool: address space exhausted.");
    return offset;
}

static Index memory_pool_live_bytes_lower_bound(const vector<MemoryPoolEntry>& entries)
{
    if (entries.empty()) return 0;
    Index last_step = 0;
    for(const MemoryPoolEntry& entry : entries)
    {
        throw_if(entry.bytes < 0, "plan_memory_pool: entry size cannot be negative.");
        throw_if(entry.first_step < 0 || entry.last_step < entry.first_step,
                 "plan_memory_pool: invalid lifetime [{}, {}].",
                 entry.first_step, entry.last_step);
        last_step = max(last_step, entry.last_step);
    }

    vector<Index> delta(size_t(last_step + 2), 0);
    for(const MemoryPoolEntry& entry : entries)
    {
        delta[size_t(entry.first_step)] += entry.bytes;
        delta[size_t(entry.last_step + 1)] -= entry.bytes;
    }

    Index live = 0;
    Index lower_bound = 0;
    for(Index step = 0; step <= last_step; ++step)
    {
        live += delta[size_t(step)];
        lower_bound = max(lower_bound, live);
    }
    return lower_bound;
}

static std::array<Index, 4> memory_pool_priority(const MemoryPoolEntry& entry,
                                        MemoryPoolStrategy strategy)
{
    // Compare priorities from left to right; negate descending fields.
    // Sizes and lifetime endpoints have already been validated as nonnegative.
    const auto [bytes, first, last] = entry;
    switch(strategy)
    {
        case MemoryPoolStrategy::Chronological:
            return {first, 0, 0, 0};
        case MemoryPoolStrategy::Compact:
            return {-bytes, first, -last, 0};
        case MemoryPoolStrategy::ChronologicalLargestFirst:
            return {first, -bytes, -last, 0};
        case MemoryPoolStrategy::EarliestEndFirst:
            return {last, bytes, first, 0};
        case MemoryPoolStrategy::LatestEndFirst:
            return {-last, -bytes, first, 0};
        case MemoryPoolStrategy::LongestLifetimeFirst:
            return {-(last - first), -bytes, first, -last};
        case MemoryPoolStrategy::ShortestLifetimeFirst:
        default:
            return {last - first, -bytes, first, -last};
    }
}

static MemoryPoolPlan place_entries(const vector<MemoryPoolEntry>& entries,
                                    MemoryPoolStrategy strategy, Index lower_bound)
{
    MemoryPoolPlan plan;
    plan.lower_bound_live_bytes = lower_bound;
    plan.byte_offsets.assign(entries.size(), -1);

    vector<size_t> allocation_order(entries.size());
    iota(allocation_order.begin(), allocation_order.end(), size_t{0});
    ranges::sort(allocation_order, {}, [&](size_t i) {
        return pair{memory_pool_priority(entries[i], strategy), i};
    });

    // Keep the address order across placements. Only the lifetime filter
    // changes for each request, so there is no need to sort its conflicts.
    vector<size_t> placed;
    placed.reserve(entries.size());
    const auto address = [&](size_t i) { return plan.byte_offsets[i]; };
    const auto interval = [&](size_t i) { return pair{address(i), address(i) + entries[i].bytes}; };

    for (const size_t index : allocation_order)
    {
        const MemoryPoolEntry& entry = entries[index];
        if (entry.bytes == 0) continue;

        const auto overlaps = [&](size_t i)
        {
            return entries[i].first_step <= entry.last_step && entry.first_step <= entries[i].last_step;
        };
        const Index offset = lowest_free_offset(placed | views::filter(overlaps) | views::transform(interval),
                                                entry.bytes);
        plan.byte_offsets[index] = offset;
        plan.peak_bytes = max(plan.peak_bytes, offset + entry.bytes);
        placed.insert(ranges::upper_bound(placed, offset, {}, address), index);
    }

    return plan;
}

MemoryPoolPlan plan_memory_pool(const vector<MemoryPoolEntry>& entries, MemoryPoolStrategy strategy)
{
    return place_entries(entries, strategy, memory_pool_live_bytes_lower_bound(entries));
}

MemoryPoolPlan plan_memory_pool_best(const vector<MemoryPoolEntry>& entries)
{
    constexpr std::array strategies{
        MemoryPoolStrategy::Chronological,
        MemoryPoolStrategy::Compact,
        MemoryPoolStrategy::ChronologicalLargestFirst,
        MemoryPoolStrategy::EarliestEndFirst,
        MemoryPoolStrategy::LatestEndFirst,
        MemoryPoolStrategy::LongestLifetimeFirst,
        MemoryPoolStrategy::ShortestLifetimeFirst
    };

    MemoryPoolPlan best = plan_memory_pool(entries, strategies.front());

    for (const MemoryPoolStrategy strategy : strategies | views::drop(1))
    {
        if (best.fragmentation_bytes() == 0) break;
        MemoryPoolPlan candidate = place_entries(entries, strategy, best.lower_bound_live_bytes);
        if (candidate.peak_bytes < best.peak_bytes)
            best = std::move(candidate);
    }

    return best;
}

Index find_memory_pool_overlay(const vector<MemoryPoolEntry>& entries,
                               const MemoryPoolPlan& plan,
                               const Index bytes,
                               const Index first_step,
                               const Index second_step)
{
    throw_if(entries.size() != plan.byte_offsets.size(),
             "find_memory_pool_overlay: entries and offsets must have equal size.");
    if (bytes <= 0 || bytes > plan.peak_bytes) return Index(-1);

    const auto live_at = [](const MemoryPoolEntry& entry, Index step)
    {
        return entry.first_step <= step && step <= entry.last_step;
    };

    vector<pair<Index, Index>> occupied;
    occupied.reserve(entries.size());
    for (size_t i = 0; i < entries.size(); ++i)
    {
        const MemoryPoolEntry& entry = entries[i];
        if (entry.bytes == 0) continue;
        if (!live_at(entry, first_step) && !live_at(entry, second_step)) continue;
        occupied.push_back({plan.byte_offsets[i], plan.byte_offsets[i] + entry.bytes});
    }
    ranges::sort(occupied);

    const Index offset = lowest_free_offset(occupied, bytes);
    return offset + bytes <= plan.peak_bytes ? offset : Index(-1);
}

}
