// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/core/configuration.h"
#include "opennn/training/training.h"
#include "process_memory.h"

#include <chrono>
#include <iomanip>
#include <sstream>

namespace opennn_bench
{

inline std::vector<opennn::Index> parse_batches(const std::string& text)
{
    std::vector<opennn::Index> batches;
    std::istringstream stream(text);
    for (std::string item; std::getline(stream, item, ',');)
        if (!item.empty()) batches.push_back(std::stoll(item));
    return batches;
}

// The energy sampler uses wall-clock marks; epoch durations use a monotonic clock.
inline bool time_training_epochs(opennn::Training& training, opennn::Optimizer& optimizer, bool graph,
                                 opennn::Index warmup, opennn::Index epochs, std::vector<double>& seconds)
{
    optimizer.set_cuda_graph(graph);
    optimizer.set_maximum_epochs(warmup + epochs);

    auto previous_callback = std::move(optimizer.post_epoch_callback);
    const opennn::ScopeExit restore([&] { optimizer.post_epoch_callback = std::move(previous_callback); });
    const auto mark = [](const char* label)
    {
        const auto now = std::chrono::system_clock::now().time_since_epoch();
        std::cout << label << std::fixed << std::setprecision(3)
                  << std::chrono::duration<double>(now).count() << "\n" << std::defaultfloat;
    };

    auto previous = std::chrono::steady_clock::now();
    optimizer.post_epoch_callback = [&](opennn::Index epoch, float, float, opennn::Network*)
    {
        const auto now = std::chrono::steady_clock::now();
        const double elapsed = std::chrono::duration<double>(now - previous).count();
        previous = now;
        if (epoch == warmup - 1) mark("TIMED_START_UNIX=");
        else if (epoch >= warmup) seconds.push_back(elapsed);
        if (epoch == warmup + epochs - 1) mark("TIMED_END_UNIX=");
    };

    training.train();
    if (std::ssize(seconds) == epochs) return true;
    std::cerr << "epoch timing marks missing\n";
    return false;
}

// One attempt per process: after a GPU allocation failure, the runner starts a fresh process.
template<class Attempt>
int run_capacity(opennn::Device device, opennn::Type precision, opennn::Index batch, Attempt attempt)
{
    opennn::Configuration::instance().set(device, precision);
    report_process_baseline();
    std::cout << "engine=opennn\nmode=capacity\ndevice=" << (device == opennn::Device::CPU ? "cpu" : "cuda")
              << "\nbatch=" << batch << "\n";
    try
    {
        attempt();
    }
    catch (const std::exception& error)
    {
        std::cout << "fits=0\nreason=" << error.what() << "\nRESULT=ERROR\n" << std::flush;
        return 1;
    }
    std::cout << "fits=1\nRESULT=OK\n" << std::flush;
    return 0;
}

}
