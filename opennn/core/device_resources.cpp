// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/core/device_backend.h"
#include "opennn/core/log.h"
#include "opennn/core/string_utilities.h"

#include <cstdlib>
#include <memory>
#include <utility>

namespace opennn::device
{

void GraphExecDeleter::operator()(DeviceGraphExec exec) const noexcept
{
#ifdef OPENNN_HAS_CUDA
    if(exec) cudaGraphExecDestroy(exec);
#else
    (void)exec;
#endif
}

PinnedBuffer::PinnedBuffer(Index byte_count) : allocated_bytes(byte_count)
{
    throw_if(byte_count < 0, "pinned buffer size cannot be negative.");
    if (byte_count == 0) return;

#ifdef OPENNN_HAS_CUDA
    CHECK_CUDA(cudaMallocHost(&pointer, static_cast<size_t>(byte_count)));
#else
    pointer = malloc(static_cast<size_t>(byte_count));
    if (!pointer) throw bad_alloc();
#endif
}

PinnedBuffer::PinnedBuffer(PinnedBuffer&& other) noexcept
{
    swap(other);
}

PinnedBuffer& PinnedBuffer::operator=(PinnedBuffer&& other) noexcept
{
    if (this != &other)
    {
        reset();
        swap(other);
    }
    return *this;
}

PinnedBuffer::~PinnedBuffer() noexcept
{
    reset();
}

void PinnedBuffer::resize_bytes(const Index byte_count)
{
    if (byte_count == allocated_bytes) return;

    PinnedBuffer replacement(byte_count);
    swap(replacement);
}

void PinnedBuffer::grow_to(const Index minimum_bytes)
{
    throw_if(minimum_bytes < 0, "pinned buffer size cannot be negative.");
    if (minimum_bytes > allocated_bytes) resize_bytes(minimum_bytes);
}

void PinnedBuffer::reset() noexcept
{
#ifdef OPENNN_HAS_CUDA
    if (pointer) cudaFreeHost(pointer);
#else
    free(pointer);
#endif
    pointer = nullptr;
    allocated_bytes = 0;
}

void PinnedBuffer::swap(PinnedBuffer& other) noexcept
{
    std::swap(pointer, other.pointer);
    std::swap(allocated_bytes, other.allocated_bytes);
}

static DeviceEvent create_event_handle(unsigned flags)
{
#ifdef OPENNN_HAS_CUDA
    DeviceEvent event = nullptr;
    CHECK_CUDA(cudaEventCreateWithFlags(&event, flags));
    return event;
#else
    (void)flags;
    return nullptr;
#endif
}

CudaEvent::CudaEvent(const unsigned flags) : handle(create_event_handle(flags)) {}

CudaEvent CudaEvent::try_create_timing() noexcept
{
    CudaEvent event;
#ifdef OPENNN_HAS_CUDA
    DeviceEvent handle = nullptr;
    if (cudaEventCreateWithFlags(&handle, cudaEventDefault) == cudaSuccess)
        event.handle = handle;
    else
        cudaGetLastError();
#endif
    return event;
}

CudaEvent::CudaEvent(CudaEvent&& other) noexcept
    : handle(std::exchange(other.handle, nullptr))
{
}

CudaEvent& CudaEvent::operator=(CudaEvent&& other) noexcept
{
    if (this == &other) return *this;

    reset();
    handle = std::exchange(other.handle, nullptr);
    return *this;
}

CudaEvent::~CudaEvent() noexcept
{
    reset();
}

void CudaEvent::create()
{
    reset();
#ifdef OPENNN_HAS_CUDA
    handle = create_event_handle(cudaEventDisableTiming);
#endif
}

void CudaEvent::create_blocking()
{
    reset();
#ifdef OPENNN_HAS_CUDA
    handle = create_event_handle(cudaEventDisableTiming | cudaEventBlockingSync);
#endif
}

void CudaEvent::reset() noexcept
{
#ifdef OPENNN_HAS_CUDA
    if (handle) cudaEventDestroy(handle);
#endif
    handle = nullptr;
}

void record_event(cudaEvent_t event, DeviceStream stream)
{
#ifdef OPENNN_HAS_CUDA
    throw_if(!event, "cannot record a null CUDA event.");
    CHECK_CUDA(cudaEventRecord(event, stream));
#else
    (void)event;
    (void)stream;
#endif
}

void synchronize_event(cudaEvent_t event)
{
    if (!event) return;

#ifdef OPENNN_HAS_CUDA
    CHECK_CUDA(cudaEventSynchronize(event));
#endif
}

void stream_wait_event(DeviceStream stream, cudaEvent_t event)
{
    if (!event) return;

#ifdef OPENNN_HAS_CUDA
    CHECK_CUDA(cudaStreamWaitEvent(stream, event, 0));
#else
    (void)stream;
#endif
}

#ifdef OPENNN_HAS_CUDA

namespace
{

struct GraphDeleter { void operator()(cudaGraph_t graph) const noexcept { cudaGraphDestroy(graph); } };

using GraphHandle = unique_ptr<remove_pointer_t<cudaGraph_t>, GraphDeleter>;

void instantiate_or_update(GraphExecHandle& exec, cudaGraph_t graph)
{
    if (exec)
    {
        cudaGraphExecUpdateResultInfo update_info{};
        if (cudaGraphExecUpdate(exec.get(), graph, &update_info) == cudaSuccess)
            return;

        cudaGetLastError();
        exec.reset();
    }

    cudaGraphExec_t raw = nullptr;
    CHECK_CUDA(cudaGraphInstantiate(&raw, graph, nullptr, nullptr, 0));
    exec.reset(raw);
}

}

StreamCapture::StreamCapture(DeviceStream new_stream)
    : stream(new_stream)
{
    CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
}

void StreamCapture::end(GraphExecHandle& exec)
{
    cudaGraph_t raw_graph = nullptr;
    CHECK_CUDA(cudaStreamEndCapture(stream, &raw_graph));
    finished = true;

    const GraphHandle graph(raw_graph);

    if (env_flag_enabled("OPENNN_PROFILE") || env_flag_enabled("OPENNN_GRAPH_NODES"))
    {
        size_t nodes = 0;
        if (cudaGraphGetNodes(graph.get(), nullptr, &nodes) == cudaSuccess)
            logging::warning() << "CUDA graph captured: " << nodes << " nodes" << endl;
        cudaGetLastError();
    }

    instantiate_or_update(exec, graph.get());
}

StreamCapture::~StreamCapture() noexcept
{
    if (finished) return;

    cudaGraph_t orphan = nullptr;
    cudaStreamEndCapture(stream, &orphan);
    if (orphan) cudaGraphDestroy(orphan);
    cudaGetLastError();
}

void launch_graph(const GraphExecHandle& exec, DeviceStream stream)
{
    CHECK_CUDA(cudaGraphLaunch(exec.get(), stream));
}

#else

StreamCapture::StreamCapture(DeviceStream) { throw_cuda_required("device::StreamCapture"); }
StreamCapture::~StreamCapture() noexcept {}
void StreamCapture::end(GraphExecHandle&) { throw_cuda_required("device::StreamCapture::end"); }
void launch_graph(const GraphExecHandle&, DeviceStream) { throw_cuda_required("device::launch_graph"); }

#endif


}
