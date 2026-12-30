// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/core/configuration.h"
#include "opennn/core/tensor_types.h"
#include "opennn/core/thread_safe_queue.h"
#include "opennn/core/image_transform.h"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <span>
#include <thread>
#include <utility>

namespace opennn
{

class Dataset;

// Training and validation use the loss target units. Only training augments samples.
// Inference supplies external model inputs and targets in the reported output units.
enum class FillMode { Training, Validation, Inference };

// Constant for a whole run, where the samples a batch draws change every call.
struct FeatureSelection
{
    vector<Index> inputs;
    vector<Index> decoder;
    vector<Index> targets;
};

struct BatchSlot
{
    bool has_data() const noexcept { return !shape.empty() && buffer.data(); }

    Buffer buffer;
    Shape  shape;
    Type   type = Type::FP32;
    
    ColumnContiguity column_contiguity = ColumnContiguity::Unknown;

    device::PinnedBuffer host;
};

struct DeviceGather
{
    // Each sample takes `steps` rows from its own row plus row_offset, step-major
    // unless feature_major; rows past the end of the data are zero.
    struct Window
    {
        Index row_offset = 0;
        Index steps = 1;
        bool feature_major = false;
    };

    vector<int> row_indices;
    Index input_col_offset = 0;
    Index target_col_offset = 0;

    Window input_window;
    Window target_window;
};

struct PackedImageInput
{
    int channels = 0;
    array<float, 4> scale{};
    array<float, 4> offset{};
    optional<array<ImageChannelScale, 4>> transforms;
};

// Where a CUDA batch keeps its samples. Prefetch batches are filled on the host
// without device storage; eager training slots only receive uploads, so they
// need no pinned host staging. CPU batches ignore the setting.
enum class BatchStorage { HostAndDevice, HostOnly, DeviceOnly };

struct Batch
{
    Batch(Index,
          const Dataset*,
          const EffectiveConfig&,
          BatchStorage);

    Batch(Index new_batch_size,
          const Dataset* new_dataset,
          const EffectiveConfig& new_config,
          bool prefetch_only = false)
        : Batch(new_batch_size, new_dataset, new_config,
                prefetch_only ? BatchStorage::HostOnly : BatchStorage::HostAndDevice) {}

    ~Batch();

    Batch(const Batch&)            = delete;
    Batch& operator=(const Batch&) = delete;
    Batch(Batch&&)                 = delete;
    Batch& operator=(Batch&&)      = delete;

    void set(Index,
             const Dataset*,
             const EffectiveConfig&,
             BatchStorage);

    void set(Index new_batch_size,
             const Dataset* new_dataset,
             const EffectiveConfig& new_config,
             bool prefetch_only = false)
    {
        set(new_batch_size, new_dataset, new_config,
            prefetch_only ? BatchStorage::HostOnly : BatchStorage::HostAndDevice);
    }

    // The type set() stores the inputs in: BF16 for a CUDA configuration with
    // BF16 activations and a dataset that supports BF16 inputs, else FP32. A
    // network that reads its inputs exactly passes Network::get_batch_config.
    static Type get_input_type(const Dataset&, const EffectiveConfig&);

    void fill(const vector<Index>& sample_indices,
              const FeatureSelection&,
              FillMode mode = FillMode::Training);

    const vector<TensorView>& get_inputs() const
    {
        return uses_cuda() ? input_views_cache : input_views_host_cache;
    }

    const TensorView& get_targets() const
    {
        return uses_cuda() ? target_view_cache : target_view_host_cache;
    }

    bool uses_cuda() const
    {
        return input.buffer.get_device() == Device::CUDA && device::is_cuda_build();
    }

    Index get_batch_size() const { return batch_size; }

    bool is_empty() const { return input.buffer.empty() && decoder.buffer.empty() && target.buffer.empty(); }

    Index batch_size = 0;
    const Dataset* dataset = nullptr;

    BatchSlot input;
    BatchSlot decoder;
    BatchSlot target;

    void upload_to_device_batch_async(Batch&, DeviceStream);

    void record_h2d_done(DeviceStream);

    device::PinnedBuffer input_host_bf16;

    device::CudaEvent h2d_done_event;
    bool h2d_done_recorded = false;

    void wait_h2d_complete();
    void wait_h2d_on_compute_stream();

    vector<TensorView> input_views_host_cache;
    TensorView target_view_host_cache;

    vector<TensorView> input_views_cache;
    TensorView target_view_cache;

    optional<DeviceGather> device_gather;
    // Only CUDA training pools opt in; ordinary batches retain their FP32
    // host representation.
    bool pack_image_input = false;
    optional<PackedImageInput> packed_image_input;
    Buffer packed_input_staging{Device::CUDA};
    optional<ImageTransformBatch> image_transform;
    device::PinnedBuffer image_parameters_host;
    Buffer image_parameters_device{Device::CUDA};
    Buffer image_scratch{Device::CUDA};

    span<ImageTransformParameters> prepare_image_transform(const ImageTransformBatch&);
    span<ImageChannelScale> image_channel_scales();
    span<ImageRegion> image_cutouts();
    void upload_image_transform(Batch&, DeviceStream);

    device::PinnedBuffer gather_indices_host;
    Buffer gather_indices_device{Device::CUDA};
};

// Host batches and device transfer slots for one batch size.
struct BatchPools
{
    vector<unique_ptr<Batch>> host;
    vector<unique_ptr<Batch>> transfers;
};

class BatchPrefetchSession
{
public:
    using TimingCallback = std::function<void(std::chrono::steady_clock::duration queue_wait,
                                              std::chrono::steady_clock::duration fill)>;

    // Storage, indices and feature selection must outlive the session.
    BatchPrefetchSession(const BatchPools&, span<const vector<Index>>, const FeatureSelection&,
                         FillMode, int workers, TimingCallback = {});
    ~BatchPrefetchSession();

    Batch* wait(Index iteration);
    void release(Batch* batch) { if (available) available->push(batch); }

private:
    Batch* direct = nullptr;
    optional<ThreadSafeQueue<Batch*>> available;
    vector<Batch*> ready;
    mutex ready_mutex;
    condition_variable published;
    exception_ptr failure;
    atomic<Index> next_iteration{0};
    vector<jthread> threads;
};

}
