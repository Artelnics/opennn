// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/core/memory_debug.h"
#include "opennn/core/memory_pool.h"
#include "opennn/core/string_utilities.h"

namespace opennn::memory_debug
{

namespace
{

// Recorded bytes and number of records, by category, name and note.
struct State
{
    atomic_bool active{env_flag_enabled("OPENNN_MEMORY_DEBUG")};
    map<tuple<string, string, string>, pair<Index, Index>> entries;
    mutex entries_mutex;
};

}

static State& state()
{
    static State instance;
    return instance;
}

static void add(const string& category, const string& name, Index bytes, const string& note)
{
    State& debug = state();
    const lock_guard lock(debug.entries_mutex);
    auto& [total, count] = debug.entries[{category, name, note}];
    total += bytes;
    ++count;
}

bool enabled()
{
    return state().active.load(memory_order_relaxed);
}

void set_enabled(bool enabled)
{
    state().active.store(enabled, memory_order_relaxed);
}

void reset()
{
    State& debug = state();
    const lock_guard lock(debug.entries_mutex);
    debug.entries.clear();
}

void record(const string& category,
            const string& name,
            Index bytes,
            const string& note)
{
    if (enabled() && bytes > 0) add(category, name, bytes, note);
}

void record_pool_lifetimes(const string& category_prefix,
                           const vector<MemoryPoolEntry>& lifetime_entries,
                           const string& timeline_note)
{
    if (!enabled()) return;

    add(category_prefix + ".lifetime_meta", "timeline", 0, timeline_note);
    for (size_t i = 0; i < lifetime_entries.size(); ++i)
        add(category_prefix + ".lifetime_entry", format("{}", i),
            lifetime_entries[i].bytes,
            format("first={},last={}",
                   lifetime_entries[i].first_step,
                   lifetime_entries[i].last_step));
}

void print(ostream& os)
{
    if (!enabled()) return;

    State& debug = state();

    using Row = pair<tuple<string, string, string>, pair<Index, Index>>;
    vector<Row> rows;
    {
        const lock_guard lock(debug.entries_mutex);
        rows.assign(debug.entries.begin(), debug.entries.end());
    }

    ranges::sort(rows, greater<>{}, [](const Row& row) { return row.second.first; });

    const Index total = transform_reduce(rows.begin(), rows.end(), Index(0), plus<>{},
                                         [](const Row& row) { return row.second.first; });

    os << "[MEMORY_DEBUG] rows=" << rows.size()
       << " total_recorded_mib=" << fixed << setprecision(2)
       << double(total) / (1024.0 * 1024.0) << "\n"
       << "[MEMORY_DEBUG] category,name,count,MiB,note\n";

    for (const auto& [key, value] : rows)
    {
        const auto& [category, name, note] = key;
        os << "[MEMORY_DEBUG] "
           << category << ","
           << name << ","
           << value.second << ","
           << fixed << setprecision(2) << double(value.first) / (1024.0 * 1024.0) << ","
           << note << "\n";
    }
}

}
