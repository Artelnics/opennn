// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/core/opennn_types.h"

#include <span>

// Data-parallel runs: one process per GPU, each with a copy of the network.
// OPENNN_WORLD_SIZE gives the number of processes and OPENNN_RANK this one's
// (0 to OPENNN_WORLD_SIZE - 1). Each process uses the first CUDA device it
// sees, so the launcher gives each one its own GPU with CUDA_VISIBLE_DEVICES,
// and NCCL_COMM_ID names the host:port where rank 0 starts the communicator.
// Training averages gradients in buckets of OPENNN_DP_BUCKET_KB (default 4096)
// while the backward pass runs; 0 averages the whole gradient after it.
// Without OPENNN_WORLD_SIZE, or with 1, the process runs alone and nothing here
// communicates. tools/launch_data_parallel.sh sets all four variables.

namespace opennn::distributed
{
    int world_size();
    int rank();
    inline bool is_enabled() { return world_size() > 1; }

    // False in a build without NCCL (OpenNN_ENABLE_NCCL=OFF), where the
    // collectives below throw.
    bool is_available() noexcept;

    // Device collectives, enqueued on the compute stream and so ordered with
    // the work around them; they may be captured in a CUDA graph.
    void average(float* device_values, Index count);
    void broadcast(float* device_values, Index count, int root = 0);

    // Collectives over a few host values. They wait for the compute stream.
    void sum(span<double> host_values);
    void minimum(span<double> host_values);
    void broadcast(span<double> host_values, int root = 0);

    // Averages device ranges in groups, or buckets, on a communication stream
    // while the compute stream keeps working. The ranges are listed in the order
    // they become ready; mark_ready(n) says the first n are, which sends every
    // bucket they complete, and finish() sends the rest and makes the compute
    // stream wait for all of them. A bucket closes once it holds bucket_bytes.
    class GradientBuckets
    {
    public:
        GradientBuckets(vector<span<float>> ranges, Index bucket_bytes);
        ~GradientBuckets();

        GradientBuckets(const GradientBuckets&) = delete;
        GradientBuckets& operator=(const GradientBuckets&) = delete;

        void mark_ready(size_t ready_ranges);
        void finish();

        size_t get_buckets_number() const noexcept { return bucket_ends.size(); }

        // The end of each bucket: one past its last range.
        static vector<size_t> plan(const vector<span<float>>& ranges, Index bucket_bytes);

    private:
        struct Events;

        void send(size_t bucket);

        vector<span<float>> ranges;
        vector<size_t> bucket_ends;
        size_t ready = 0;
        size_t sent = 0;
        bool pending = false;
        unique_ptr<Events> events;
    };

    // Keeps this process's share of every batch: the rank-th of world_size
    // equal contiguous parts. A batch's last size % world_size samples are
    // left out, and a batch with fewer samples than processes disappears.
    void keep_shard(vector<vector<Index>>& batches, int rank, int world_size);
}
