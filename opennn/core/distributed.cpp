// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/core/distributed.h"
#include "opennn/core/device_backend.h"
#include "opennn/core/string_utilities.h"

#include <cstdlib>
#include <functional>
#include <mutex>

#ifdef OPENNN_HAS_NCCL
#include <cuda_runtime.h>
#include <nccl.h>
#endif

namespace opennn::distributed
{

namespace
{

struct Launch
{
    int world_size = 1;
    int rank = 0;
};

#ifdef OPENNN_HAS_NCCL

// The communicator and a small device buffer for the host collectives. Every
// process creates it at its first collective, which waits until all have.
struct Communicator
{
    ncclComm_t comm = nullptr;
    double* host_values_device = nullptr;
    static constexpr Index host_values_capacity = 64;

    // Gradient buckets travel here, beside the compute stream.
    cudaStream_t stream = nullptr;
};

#endif

}

static const Launch& launch_settings()
{
    static const Launch value = []
    {
        Launch read;
        read.world_size = int(env_int_or("OPENNN_WORLD_SIZE", 1));
        read.rank = int(env_int_or("OPENNN_RANK", 0));

        throw_if(read.world_size < 1, "OPENNN_WORLD_SIZE must be at least 1, not {}.", read.world_size);
        throw_if(read.world_size > 1 && getenv("OPENNN_RANK") == nullptr,
                 "OPENNN_WORLD_SIZE is {} but OPENNN_RANK is not set.", read.world_size);
        throw_if(read.rank < 0 || read.rank >= read.world_size,
                 "OPENNN_RANK {} is outside 0 to {}.", read.rank, read.world_size - 1);
        return read;
    }();

    return value;
}

#ifdef OPENNN_HAS_NCCL

static void check_nccl(ncclResult_t result, const char* call)
{
    if (result == ncclSuccess) return;

    // ncclGetLastError holds the detail of the last failure, such as the address it could not reach.
    throw runtime_error(format("{} failed: {} ({})", call, ncclGetErrorString(result), ncclGetLastError(nullptr)));
}

static void check_cuda(cudaError_t error, const char* call)
{
    throw_if(error != cudaSuccess, "{} failed: {}", call, cudaGetErrorString(error));
}

static Communicator& communicator()
{
    static Communicator instance;
    static once_flag created;

    call_once(created, []
    {
        const Launch& process = launch_settings();
        throw_if(process.world_size < 2, "distributed: a collective needs OPENNN_WORLD_SIZE above 1.");
        throw_if(getenv("NCCL_COMM_ID") == nullptr,
                 "distributed: set NCCL_COMM_ID to the host:port where rank 0 starts the "
                 "communicator (tools/launch_data_parallel.sh does it).");

        // The communicator belongs to the current device, the one OpenNN uses.
        (void)device::get_compute_stream();

        // With NCCL_COMM_ID set, every process obtains the same identifier.
        ncclUniqueId id;
        check_nccl(ncclGetUniqueId(&id), "ncclGetUniqueId");
        check_nccl(ncclCommInitRank(&instance.comm, process.world_size, id, process.rank), "ncclCommInitRank");

        check_cuda(cudaMalloc(&instance.host_values_device,
                              size_t(Communicator::host_values_capacity) * sizeof(double)),
                   "cudaMalloc");

        // The highest priority lets a bucket's average start as soon as it is sent.
        int least_priority = 0;
        int greatest_priority = 0;
        check_cuda(cudaDeviceGetStreamPriorityRange(&least_priority, &greatest_priority),
                   "cudaDeviceGetStreamPriorityRange");
        check_cuda(cudaStreamCreateWithPriority(&instance.stream, cudaStreamNonBlocking, greatest_priority),
                   "cudaStreamCreateWithPriority");

        atexit([]
        {
            // Errors no longer matter at exit; the process is ending.
            if (instance.comm)
            {
                ncclCommDestroy(instance.comm);
                instance.comm = nullptr;
            }
        });
    });

    return instance;
}

static cudaStream_t compute_stream()
{
    return device::get_compute_stream();
}

static void host_collective(span<double> host_values, const function<ncclResult_t(double*, Communicator&)>& operation,
                     const char* call)
{
    Communicator& shared = communicator();
    throw_if(Index(host_values.size()) > Communicator::host_values_capacity,
             "distributed: at most {} host values per collective, not {}.",
             Communicator::host_values_capacity, host_values.size());

    if (host_values.empty()) return;

    const size_t bytes = host_values.size() * sizeof(double);
    const cudaStream_t stream = compute_stream();
    check_cuda(cudaMemcpyAsync(shared.host_values_device, host_values.data(), bytes,
                               cudaMemcpyHostToDevice, stream), "cudaMemcpyAsync");
    check_nccl(operation(shared.host_values_device, shared), call);
    check_cuda(cudaMemcpyAsync(host_values.data(), shared.host_values_device, bytes,
                               cudaMemcpyDeviceToHost, stream), "cudaMemcpyAsync");
    check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
}

#else

[[noreturn]] static void throw_without_nccl()
{
    throw runtime_error("distributed: this OpenNN build has no NCCL; configure it with "
                        "OpenNN_ENABLE_NCCL=ON in a CUDA build to train with several GPUs.");
}

#endif

int world_size()
{
    return launch_settings().world_size;
}

int rank()
{
    return launch_settings().rank;
}

bool is_available() noexcept
{
#ifdef OPENNN_HAS_NCCL
    return true;
#else
    return false;
#endif
}

#ifdef OPENNN_HAS_NCCL

void average(float* device_values, Index count)
{
    if (count <= 0) return;
    check_nccl(ncclAllReduce(device_values, device_values, size_t(count), ncclFloat32, ncclAvg,
                             communicator().comm, compute_stream()),
               "ncclAllReduce");
}

void broadcast(float* device_values, Index count, int root)
{
    if (count <= 0) return;
    check_nccl(ncclBroadcast(device_values, device_values, size_t(count), ncclFloat32, root,
                             communicator().comm, compute_stream()),
               "ncclBroadcast");
}

void sum(span<double> host_values)
{
    host_collective(host_values, [&](double* values, Communicator& shared)
    {
        return ncclAllReduce(values, values, host_values.size(), ncclFloat64, ncclSum,
                             shared.comm, compute_stream());
    }, "ncclAllReduce");
}

void minimum(span<double> host_values)
{
    host_collective(host_values, [&](double* values, Communicator& shared)
    {
        return ncclAllReduce(values, values, host_values.size(), ncclFloat64, ncclMin,
                             shared.comm, compute_stream());
    }, "ncclAllReduce");
}

void broadcast(span<double> host_values, int root)
{
    host_collective(host_values, [&](double* values, Communicator& shared)
    {
        return ncclBroadcast(values, values, host_values.size(), ncclFloat64, root,
                             shared.comm, compute_stream());
    }, "ncclBroadcast");
}

#else

void average(float*, Index) { throw_without_nccl(); }
void broadcast(float*, Index, int) { throw_without_nccl(); }
void sum(span<double>) { throw_without_nccl(); }
void minimum(span<double>) { throw_without_nccl(); }
void broadcast(span<double>, int) { throw_without_nccl(); }

#endif

#ifdef OPENNN_HAS_NCCL

struct GradientBuckets::Events
{
    cudaEvent_t ready = nullptr;
    cudaEvent_t done = nullptr;
};

#else

struct GradientBuckets::Events {};

#endif

vector<size_t> GradientBuckets::plan(const vector<span<float>>& ranges, const Index bucket_bytes)
{
    throw_if(bucket_bytes <= 0, "GradientBuckets: the bucket size must be positive, not {}.", bucket_bytes);

    vector<size_t> ends;
    Index bytes = 0;
    for (size_t range = 0; range < ranges.size(); ++range)
    {
        bytes += Index(ranges[range].size_bytes());
        if (bytes < bucket_bytes && range + 1 < ranges.size()) continue;
        ends.push_back(range + 1);
        bytes = 0;
    }
    return ends;
}

GradientBuckets::GradientBuckets(vector<span<float>> new_ranges, const Index bucket_bytes)
    : ranges(move(new_ranges)),
      bucket_ends(plan(ranges, bucket_bytes))
{

#ifdef OPENNN_HAS_NCCL
    (void)communicator();
    events = make_unique<Events>();
    check_cuda(cudaEventCreateWithFlags(&events->ready, cudaEventDisableTiming), "cudaEventCreateWithFlags");
    check_cuda(cudaEventCreateWithFlags(&events->done, cudaEventDisableTiming), "cudaEventCreateWithFlags");
#else
    throw_without_nccl();
#endif
}

GradientBuckets::~GradientBuckets()
{
#ifdef OPENNN_HAS_NCCL
    if (!events) return;
    cudaEventDestroy(events->ready);
    cudaEventDestroy(events->done);
#endif
}

void GradientBuckets::mark_ready(const size_t ready_ranges)
{
    // Fewer ranges than before means a step began again, as after a failed graph capture.
    if (ready_ranges < ready) sent = 0;
    ready = min(ready_ranges, ranges.size());

    while (sent < bucket_ends.size() && bucket_ends[sent] <= ready)
        send(sent++);
}

void GradientBuckets::finish()
{
    mark_ready(ranges.size());

#ifdef OPENNN_HAS_NCCL
    if (pending)
    {
        Communicator& shared = communicator();
        check_cuda(cudaEventRecord(events->done, shared.stream), "cudaEventRecord");
        check_cuda(cudaStreamWaitEvent(compute_stream(), events->done, 0), "cudaStreamWaitEvent");
        pending = false;
    }
#endif

    ready = 0;
    sent = 0;
}

void GradientBuckets::send(const size_t bucket)
{
#ifdef OPENNN_HAS_NCCL
    Communicator& shared = communicator();

    // The bucket's gradients are written once the compute stream gets here.
    check_cuda(cudaEventRecord(events->ready, compute_stream()), "cudaEventRecord");
    check_cuda(cudaStreamWaitEvent(shared.stream, events->ready, 0), "cudaStreamWaitEvent");

    const size_t first = bucket == 0 ? 0 : bucket_ends[bucket - 1];

    // One group joins the bucket's ranges into a single operation.
    check_nccl(ncclGroupStart(), "ncclGroupStart");
    for (size_t range = first; range < bucket_ends[bucket]; ++range)
        if (!ranges[range].empty())
            check_nccl(ncclAllReduce(ranges[range].data(), ranges[range].data(), ranges[range].size(),
                                     ncclFloat32, ncclAvg, shared.comm, shared.stream),
                       "ncclAllReduce");
    check_nccl(ncclGroupEnd(), "ncclGroupEnd");

    pending = true;
#else
    (void)bucket;
#endif
}

void keep_shard(vector<vector<Index>>& batches, int rank, int world_size)
{
    throw_if(world_size < 1 || rank < 0 || rank >= world_size,
             "keep_shard: rank {} outside 0 to {}.", rank, world_size - 1);

    if (world_size == 1) return;

    vector<vector<Index>> shards;
    shards.reserve(batches.size());

    for (const vector<Index>& batch : batches)
    {
        const size_t share = batch.size() / size_t(world_size);
        if (share == 0) continue;

        const auto first = batch.begin() + ptrdiff_t(share * size_t(rank));
        shards.emplace_back(first, first + ptrdiff_t(share));
    }

    batches = move(shards);
}

}
