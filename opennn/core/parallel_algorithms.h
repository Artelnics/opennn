// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once
#ifndef OPENNN_PARALLEL_ALGORITHMS_H_
#define OPENNN_PARALLEL_ALGORITHMS_H_

#include "opennn/core/opennn_types.h"

#if defined(OPENNN_HAS_PARALLEL_ALGORITHMS)
#include <execution>
#endif

#if defined(_OPENMP)
#include <omp.h>
#endif

#include <mutex>

namespace opennn
{

// Runs Eigen's matrix products on the calling thread while alive: a recurrence
// makes one small product per step, and a team per product costs more than it
// gives. Eigen keeps one process-wide product thread count, with no per-thread
// or per-call one, so scopes alive on several threads at once share it: the
// first in saves it and sets one thread, the last out restores it. Products
// anywhere in the process run on one thread while any scope is alive.
class EigenSingleThreadScope
{
public:
    EigenSingleThreadScope()
    {
        const lock_guard lock(shared().access);
        if (shared().depth++ == 0)
        {
            shared().saved_threads = Eigen::nbThreads();
            Eigen::setNbThreads(1);
        }
    }

    ~EigenSingleThreadScope()
    {
        const lock_guard lock(shared().access);
        if (--shared().depth == 0)
            Eigen::setNbThreads(shared().saved_threads);
    }

    EigenSingleThreadScope(const EigenSingleThreadScope&) = delete;
    EigenSingleThreadScope& operator=(const EigenSingleThreadScope&) = delete;

private:
    struct Shared
    {
        mutex access;
        int depth = 0;
        int saved_threads = 1;
    };

    static Shared& shared()
    {
        static Shared instance;
        return instance;
    }
};

inline constexpr ptrdiff_t parallel_algorithm_min_size = 65536;

inline bool use_parallel_algorithm(ptrdiff_t size) noexcept
{
    if (size < parallel_algorithm_min_size) return false;
#if defined(_OPENMP)
    if (omp_in_parallel()) return false;
#endif
    return true;
}

template<typename Iterator, typename Compare = less<>>
void sort_parallel_if_large(Iterator first, Iterator last, Compare compare = {})
{
#if defined(OPENNN_HAS_PARALLEL_ALGORITHMS) && defined(__cpp_lib_parallel_algorithm)
    if (use_parallel_algorithm(last - first))
        sort(execution::par, first, last, compare);
    else
#endif
        sort(first, last, compare);
}

template<typename Iterator, typename Compare = less<>>
void nth_element_parallel_if_large(Iterator first, Iterator nth, Iterator last,
                                   Compare compare = {})
{
#if defined(OPENNN_HAS_PARALLEL_ALGORITHMS) && defined(__cpp_lib_parallel_algorithm)
    if (use_parallel_algorithm(last - first))
        nth_element(execution::par, first, nth, last, compare);
    else
#endif
        nth_element(first, nth, last, compare);
}

}

#endif
