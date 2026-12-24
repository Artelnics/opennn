// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once
#include <fstream>
#include <iostream>
#include <string>

#ifdef __linux__
#include <unistd.h>
#endif

// HOST_BASELINE_FIELD of tools/common.py: this process's anonymous resident
// memory in MiB, the reading run.py polls for a CPU launch and subtracts this
// baseline from. Every driver, in every engine, reports it at the same point
// -- the engine configured, no data loaded and no model built -- so the
// workload figure is what the data, model and run add. Nothing is printed
// where procfs lacks the reading: run.py then keeps the whole-process peak
// with its note rather than subtracting a made-up zero.
inline void report_anonymous_baseline()
{
#ifdef __linux__
    std::ifstream status("/proc/self/status");
    std::string line;
    while (std::getline(status, line))
        if (line.rfind("RssAnon:", 0) == 0)
        {
            std::cout << "baseline_anonymous_rss_mib=" << std::stod(line.substr(8)) / 1024.0 << "\n";
            return;
        }
#endif
}

inline void report_process_baseline()
{
    double resident_mib = 0.0;
#ifdef __linux__
    std::ifstream statm("/proc/self/statm");
    long total = 0, resident = 0;
    if (statm >> total >> resident)
        resident_mib = double(resident) * double(sysconf(_SC_PAGESIZE)) / (1024.0 * 1024.0);
#endif
    std::cout << "baseline_rss_mib=" << resident_mib << "\n";
    report_anonymous_baseline();
}
