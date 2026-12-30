// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include <mutex>

#include "opennn/core/opennn_types.h"

namespace opennn
{

// The instance built for key while some holder keeps it, else the one build
// returns, kept for the next caller. Each pair of key and value types has one
// process-wide registry of weak references, so an instance lives as long as its
// last holder and none is left to static destruction. Expired entries go when
// an instance is built, and a build that throws registers nothing. The build
// runs under the registry lock, so callers with equal keys build once.
template<typename Key, typename Value>
shared_ptr<const Value> shared_instance(const Key& key, const function<shared_ptr<const Value>()>& build)
{
    static map<Key, weak_ptr<const Value>> instances;
    static mutex instances_mutex;

    const lock_guard lock(instances_mutex);

    if (const auto found = instances.find(key); found != instances.end())
        if (shared_ptr<const Value> alive = found->second.lock()) return alive;

    erase_if(instances, [](const auto& entry) { return entry.second.expired(); });

    shared_ptr<const Value> built = build();
    instances[key] = built;
    return built;
}

}
