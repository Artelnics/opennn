// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/dataset/batch.h"
#include "opennn/core/string_utilities.h"
#include "opennn/dataset/dataset.h"
#include "opennn/core/device_backend.h"
#include "opennn/core/memory_debug.h"
#include "opennn/core/cuda/kernel_cast.cuh"
#include "opennn/core/cuda/kernel_image.cuh"
#include "opennn/dataset/kernel_gather.cuh"

namespace opennn
{

bool bf16_host_input_cast_enabled() noexcept
{
    static const bool enabled = env_flag_enabled("OPENNN_BF16_HOST_INPUT_CAST", true);

    return enabled;
}

Batch::Batch(const Index new_batch_size,
             const Dataset* new_dataset,
             const EffectiveConfig& new_config,
             const BatchStorage storage)
{
    set(new_batch_size, new_dataset, new_config, storage);
}

void Batch::set(const Index new_batch_size,
                const Dataset* new_dataset,
                const EffectiveConfig& new_config,
                const BatchStorage storage)
{
    throw_if(!new_dataset, "dataset is not set.");

    wait_h2d_complete();

    batch_size = new_batch_size;
    dataset = new_dataset;

    input.shape.clear();
    decoder.shape.clear();
    target.shape.clear();

    input.column_contiguity = ColumnContiguity::Unknown;
    decoder.column_contiguity = ColumnContiguity::Unknown;
    target.column_contiguity = ColumnContiguity::Unknown;

    device_gather.reset();
    packed_image_input.reset();
    image_transform.reset();
    image_parameters_device.resize_bytes(0, Device::CUDA);
    image_scratch.resize_bytes(0, Device::CUDA);
    pack_image_input = false;
    packed_input_staging.resize_bytes(0, Device::CUDA);

    input_views_host_cache.clear();
    target_view_host_cache = {};

    input_views_cache.clear();
    target_view_cache = {};

    const bool on_gpu = new_config.device == Device::CUDA
                     && device::is_cuda_build();

    const Device batch_device = on_gpu ? Device::CUDA : Device::CPU;

    const Type input_type =
        on_gpu
        && make_precision_plan(new_config.training_type).activations == Type::BF16
        && dataset->supports_bf16_inputs()
            ? Type::BF16
            : Type::FP32;

    const auto setup_buffer = [&](const string& role, BatchSlot& slot, Type type)
    {
        slot.type = type;

        const Shape& dataset_shape = dataset->get_shape(role);

        if (dataset_shape.empty())
        {
            slot.buffer.resize_bytes(0, batch_device);
            return;
        }

        slot.shape = Shape({batch_size}).append(dataset_shape);

        const Index element_bytes = on_gpu
            ? type_bytes(type)
            : Index(sizeof(float));

        const Index device_bytes = slot.shape.size() * element_bytes;

        const Index allocated_device_bytes =
            on_gpu && storage == BatchStorage::HostOnly ? Index(0) : device_bytes;

        slot.buffer.resize_bytes(allocated_device_bytes, batch_device);

        memory_debug::record(
            "batch.device",
            format("Batch::{}.buffer", role),
            allocated_device_bytes,
            format("samples={}", batch_size));

        if (!on_gpu) return;

        if (storage == BatchStorage::DeviceOnly)
        {
            slot.host.resize_bytes(0);
            return;
        }

        const Index host_bytes = slot.shape.size() * Index(sizeof(float));

        if (host_bytes > slot.host.byte_size())
        {
            slot.host.grow_to(host_bytes);

            memory_debug::record(
                "batch.pinned_host",
                format("Batch::{}.host", role),
                host_bytes,
                format("samples={}", batch_size));
        }
    };

    setup_buffer("Input",   input,   input_type);
    setup_buffer("Target",  target,  Type::FP32);
    setup_buffer("Decoder", decoder, Type::FP32);

    if (decoder.has_data())
        input_views_host_cache.emplace_back(
            decoder.buffer.as<float>(),
            decoder.shape,
            Type::FP32,
            Device::CPU);

    if (input.has_data())
        input_views_host_cache.emplace_back(
            input.buffer.as<float>(),
            input.shape,
            Type::FP32,
            Device::CPU);

    if (target.has_data())
        target_view_host_cache = TensorView(
            target.buffer.as<float>(),
            target.shape,
            Type::FP32,
            Device::CPU);

    if (!on_gpu)
    {
        input_host_bf16.resize_bytes(0);

        fp32_staging.resize_bytes(0, Device::CUDA);
        gather_indices_device.resize_bytes(0, Device::CUDA);

        return;
    }

    const bool host_bf16_input_cast =
        input.type == Type::BF16
        && bf16_host_input_cast_enabled();

    if (storage != BatchStorage::HostOnly)
        if (const auto transform = dataset->get_gpu_image_transform(batch_size))
        {
            packed_input_staging.resize_bytes(transform->source_bytes(), Device::CUDA);
            image_parameters_device.resize_bytes(transform->parameters_bytes(), Device::CUDA);
            image_scratch.resize_bytes(transform->scratch_bytes(), Device::CUDA);
        }

    // The uploading batch converts on the host, never its device destination.
    const bool host_bf16_staging =
        host_bf16_input_cast
        && storage != BatchStorage::DeviceOnly;

    const Index input_host_values = input.shape.size();
    const Index input_host_bf16_bytes =
        input_host_values * Index(sizeof(uint16_t));

    if (host_bf16_staging
        && input_host_bf16_bytes > input_host_bf16.byte_size())
    {
        input_host_bf16.grow_to(input_host_bf16_bytes);

        memory_debug::record(
            "batch.pinned_host",
            "Batch::input_host_bf16",
            input_host_bf16_bytes,
            format("samples={}", batch_size));
    }
    else if (!host_bf16_staging && input_host_bf16)
        input_host_bf16.resize_bytes(0);

    const bool needs_fp32_staging =
        input.type == Type::BF16
        && !host_bf16_input_cast
        && storage != BatchStorage::HostOnly
        && !dataset->is_device_resident();

    const Index fp32_staging_bytes = needs_fp32_staging
        ? input.shape.size() * Index(sizeof(float))
        : Index(0);

    fp32_staging.resize_bytes(fp32_staging_bytes, Device::CUDA);

    memory_debug::record(
        "batch.device",
        "Batch::fp32_staging",
        fp32_staging_bytes,
        format("samples={}", batch_size));

    const bool may_use_device_gather =
        dataset->is_device_resident();

    const Index gather_indices_bytes = may_use_device_gather
        ? batch_size * Index(sizeof(int))
        : Index(0);

    gather_indices_host.grow_to(gather_indices_bytes);

    gather_indices_device.resize_bytes(
        gather_indices_bytes,
        Device::CUDA);

    if (may_use_device_gather)
    {
        memory_debug::record(
            "batch.device",
            "Batch::gather_indices_device",
            gather_indices_bytes,
            format("samples={}", batch_size));
    }

    if (input.has_data())
    {
        if (decoder.has_data())
        {
            input_views_cache.emplace_back(
                decoder.buffer.data(),
                decoder.shape,
                decoder.type,
                Device::CUDA);
        }

        input_views_cache.emplace_back(
            input.buffer.data(),
            input.shape,
            input.type,
            Device::CUDA);
    }

    if (target.has_data())
    {
        target_view_cache = TensorView(
            target.buffer.data(),
            target.shape,
            target.type,
            Device::CUDA);
    }

    if (!h2d_done_event)
        h2d_done_event.create_blocking();
}

void Batch::fill(const vector<Index>& sample_indices,
                 const FeatureSelection& features,
                 FillMode mode)
{
    if (!uses_cuda())
        return dataset->fill_batch(*this, sample_indices, features, mode);

    throw_if(input.has_data() && !input.host,
             "Batch::fill: device-only batches receive uploads and cannot be filled.");

    // Prefetch workers already run concurrently. Avoid giving each one a
    // full OpenMP team that keeps spinning while its batch is on the GPU.
    const int previous_threads = omp_get_max_threads();
    const int batch_threads = int(clamp(env_int_or("OPENNN_BATCH_THREADS", 1),
                                        1LL, static_cast<long long>(previous_threads)));
    omp_set_num_threads(batch_threads);
    ScopeExit restore_threads([previous_threads] { omp_set_num_threads(previous_threads); });
    dataset->fill_batch(*this, sample_indices, features, mode);
}

Batch::~Batch()
{
#ifdef OPENNN_HAS_CUDA
    if (h2d_done_recorded && h2d_done_event)
    {
        (void)cudaEventSynchronize(h2d_done_event.get());
        cudaGetLastError();
    }
#endif
    h2d_done_recorded = false;
}

span<ImageTransformParameters> Batch::prepare_image_transform(const ImageTransformBatch& transform)
{
    image_transform = transform;
    packed_image_input.reset();
    device_gather.reset();
    input.host.grow_to(transform.source_bytes());
    image_parameters_host.grow_to(transform.parameters_bytes());
    span<ImageTransformParameters> parameters(image_parameters_host.as<ImageTransformParameters>(),
                                               size_t(transform.samples));
    ranges::fill(parameters, ImageTransformParameters{});
    ranges::fill(image_channel_scales(), ImageChannelScale{});
    return parameters;
}

span<ImageChannelScale> Batch::image_channel_scales()
{
    return {reinterpret_cast<ImageChannelScale*>(image_parameters_host.as<uint8_t>()
                + image_transform->scales_offset()), size_t(image_transform->channels)};
}

span<ImageRegion> Batch::image_cutouts()
{
    return {reinterpret_cast<ImageRegion*>(image_parameters_host.as<uint8_t>()
                + image_transform->cutouts_offset()), size_t(image_transform->samples * image_transform->cutouts)};
}

#ifdef OPENNN_HAS_CUDA

void Batch::upload_image_transform(Batch& destination, DeviceStream stream)
{
    const auto& transform = *image_transform;
    const auto upload = [&](Buffer& buffer, const void* source, Index bytes)
    {
        if (buffer.byte_size() < bytes) buffer.resize_bytes(bytes, Device::CUDA);
        device::copy_async(buffer.data(), source, bytes, device::CopyKind::HostToDevice, stream);
    };
    upload(destination.packed_input_staging, input.host.data(), transform.source_bytes());
    upload(destination.image_parameters_device, image_parameters_host.data(), transform.parameters_bytes());
    upload(destination.target.buffer, target.host.data(), target.shape.size() * sizeof(float));
    if (destination.image_scratch.byte_size() < transform.scratch_bytes())
        destination.image_scratch.resize_bytes(transform.scratch_bytes(), Device::CUDA);
    record_h2d_done(stream);
    wait_h2d_on_compute_stream();
    transform_images_cuda(destination.packed_input_staging.data(), destination.input.buffer.data(),
                           destination.input.type == Type::BF16, destination.image_parameters_device.data(),
                           destination.image_scratch.as<uint8_t>(), transform, device::get_compute_stream());
}

void Batch::upload_to_device_batch_async(Batch& destination, DeviceStream stream)
{
    const Index current_batch_size = batch_size;

    throw_if(!uses_cuda() || !destination.uses_cuda(),
             "Batch::upload_to_device_batch_async requires CUDA batches.");
    throw_if(current_batch_size > destination.batch_size,
             "Batch::upload_to_device_batch_async destination batch is too small.");

    if (image_transform) return upload_image_transform(destination, stream);

    const Index input_values_count = input.shape.size();
    const Index target_values_count = target.shape.size();
    const Index input_values_per_sample = current_batch_size > 0
        ? input_values_count / current_batch_size
        : 0;
    const Index target_values_per_sample = current_batch_size > 0
        ? target_values_count / current_batch_size
        : 0;

    if (device_gather && dataset && dataset->is_device_resident())
    {
        const DeviceGather& gather = *device_gather;
        const float* matrix = dataset->get_device_data();
        const Index matrix_cols = dataset->get_device_data_columns();

        const Index index_bytes = current_batch_size * Index(sizeof(int));
        memcpy(gather_indices_host.data(),
               gather.row_indices.data(),
               size_t(index_bytes));
        device::copy_async(gather_indices_device.data(),
                           gather_indices_host.data(),
                           index_bytes,
                           device::CopyKind::HostToDevice, stream);

        const int* idx = gather_indices_device.as<int>();

        if (gather.window_past > 0)
        {
            const WindowLayout window{current_batch_size, gather.window_past,
                                      matrix_cols, gather.window_matrix_rows};

            gather_window_inputs_cuda(matrix, idx, destination.input.buffer.as<float>(), window,
                                      gather.window_features, gather.input_col_offset, stream);
            gather_window_targets_cuda(matrix, idx, destination.target.buffer.as<float>(), window,
                                       gather.window_future, gather.window_target_cols,
                                       gather.window_multi_target, gather.target_col_offset, stream);
            return record_h2d_done(stream);
        }

        gather_rows_cuda(matrix, idx, destination.input.buffer.data(),
                         destination.input.type == Type::BF16,
                         current_batch_size, input_values_per_sample,
                         matrix_cols, gather.input_col_offset, stream);

        gather_rows_cuda(matrix, idx, destination.target.buffer.data(), false,
                         current_batch_size, target_values_per_sample,
                         matrix_cols, gather.target_col_offset, stream);

        return record_h2d_done(stream);
    }

    if (packed_image_input)
    {
        if (destination.packed_input_staging.byte_size() < input_values_count)
            destination.packed_input_staging.resize_bytes(input_values_count, Device::CUDA);
        device::copy_async(destination.packed_input_staging.data(), input.host.data(),
                           input_values_count, device::CopyKind::HostToDevice, stream);
    }
    else if (destination.input.type == Type::BF16)
    {
        if (input_host_bf16)
        {
            float_2_bfloat16_host(input_values_count,
                                  input.host.as<float>(),
                                  input_host_bf16.as<uint16_t>());

            device::copy_async(destination.input.buffer.as<bfloat16>(),
                               input_host_bf16.data(),
                               input_values_count * Index(sizeof(uint16_t)),
                               device::CopyKind::HostToDevice, stream);
        }
        else
        {
            const Index staging_bytes = input_values_count * Index(sizeof(float));
            if (destination.fp32_staging.byte_size() < staging_bytes)
            {
                const Index before = destination.fp32_staging.byte_size();
                destination.fp32_staging.resize_bytes(staging_bytes, Device::CUDA);
                memory_debug::record("batch.device", "Batch::fp32_staging",
                                     destination.fp32_staging.byte_size() - before,
                                     format("samples={}", current_batch_size));
            }
            
            device::copy_async(destination.fp32_staging.as<float>(),
                               input.host.data(),
                               input_values_count * Index(sizeof(float)),
                               device::CopyKind::HostToDevice, stream);

            cast_fp32_to_bf16(input_values_count,
                              destination.fp32_staging.as<float>(),
                              destination.input.buffer.as<bfloat16>(),
                              stream);
        }
    }
    else
    {
        device::copy_async(destination.input.buffer.as<float>(),
                           input.host.data(),
                           input_values_count * Index(sizeof(float)),
                           device::CopyKind::HostToDevice, stream);
    }

    if (!decoder.shape.empty())
    {
        const Index decoder_values_count = decoder.shape.size();
        device::copy_async(destination.decoder.buffer.as<float>(),
                           decoder.host.data(),
                           decoder_values_count * Index(sizeof(float)),
                           device::CopyKind::HostToDevice, stream);
    }

    device::copy_async(destination.target.buffer.as<float>(),
                       target.host.data(),
                       target_values_count * Index(sizeof(float)),
                       device::CopyKind::HostToDevice, stream);

    record_h2d_done(stream);

    if (!packed_image_input) return;

    // Convert on the compute stream, ahead of the step that reads the pixels.
    // A kernel between copies on the transfer stream switches engines and
    // delays the completion event, which costs short steps more than the copy.
    const PackedImageInput& image = *packed_image_input;
    wait_h2d_on_compute_stream();
    const auto* pixels = destination.packed_input_staging.as<uint8_t>();
    void* output = destination.input.buffer.data();
    const bool bf16 = destination.input.type == Type::BF16;
    const auto compute_stream = device::get_compute_stream();
    if (image.transforms)
        unpack_image_pixels_cuda(pixels, output, bf16, input_values_count, image.channels, image.transforms->data(), compute_stream);
    else
        unpack_image_pixels_cuda(pixels, output, bf16, input_values_count, image.channels,
                                 image.scale.data(), image.offset.data(), compute_stream);
}

#else

void Batch::upload_to_device_batch_async(Batch&, DeviceStream) OPENNN_CUDA_STUB_BODY(Batch::upload_to_device_batch_async)
void Batch::upload_image_transform(Batch&, DeviceStream) OPENNN_CUDA_STUB_BODY(Batch::upload_image_transform)

#endif

void Batch::record_h2d_done(DeviceStream stream)
{
    if (!h2d_done_event)
        h2d_done_event.create_blocking();

    device::record_event(h2d_done_event.get(), stream);
    h2d_done_recorded = true;
}

void Batch::wait_h2d_complete()
{
    if (!h2d_done_recorded) return;

    device::synchronize_event(h2d_done_event.get());
    h2d_done_recorded = false;
}

void Batch::wait_h2d_on_compute_stream()
{
    if (h2d_done_recorded)
        device::stream_wait_event(device::get_compute_stream(), h2d_done_event.get());
}

ThreadSafeQueue<Batch*>& BatchPools::validation_queue()
{

    return validation_pool.empty() ? training_empty_queue : validation_empty_queue;
}

BatchPrefetchSession::BatchPrefetchSession(ThreadSafeQueue<Batch*>& queue, const Index batches_number)
    : empty_queue(queue),
      ready_batches(size_t(batches_number), nullptr),
      slot_states(size_t(batches_number))
{
    for (atomic<SlotState>& state : slot_states)
        state.store(SlotState::Pending, memory_order_relaxed);
}

BatchPrefetchSession::BatchPrefetchSession(ThreadSafeQueue<Batch*>& queue,
                                           const vector<vector<Index>>& batches,
                                           const FeatureSelection& features, FillMode mode,
                                           int workers_number, TimingCallback record)
    : BatchPrefetchSession(queue, Index(batches.size()))
{
    throw_if(workers_number <= 0, "BatchPrefetchSession requires at least one worker.");

    const auto worker = [this, &batches, &features, mode, record = std::move(record)](stop_token stop)
    {
        Batch* batch = nullptr;
        ScopeExit recycle([&] { if (batch) release(batch); });

        try
        {
            for (;;)
            {
                const auto pop_begin = chrono::steady_clock::now();
                if (!acquire(batch) || !batch || stop.stop_requested()) return;

                const auto fill_begin = chrono::steady_clock::now();
                const Index iteration = claim_iteration();
                if (iteration >= Index(batches.size())) return;

                batch->wait_h2d_complete();
                batch->fill(batches[size_t(iteration)], features, mode);
                const auto fill_end = chrono::steady_clock::now();

                if (!publish(iteration, batch)) return;
                batch = nullptr; // The consumer returns the published batch to the queue.
                if (record) record(fill_begin - pop_begin, fill_end - fill_begin);
            }
        }
        catch (...)
        {
            capture_current_exception();
        }
    };

    for (int i = 0; i < workers_number; ++i)
        add_worker(worker);
}

BatchPrefetchSession::~BatchPrefetchSession()
{
    for (jthread& thread : threads)
        thread.request_stop();

    empty_queue.close();

    threads.clear();

    empty_queue.reopen();
}

Batch* BatchPrefetchSession::wait(const Index iteration)
{
    atomic<SlotState>& state = slot_states[size_t(iteration)];

    while (true)
    {
        const SlotState value = state.load(memory_order_acquire);
        rethrow_if_error();

        if (value == SlotState::Ready)
            return ready_batches[size_t(iteration)];
        if (value == SlotState::Aborted)
            throw runtime_error("BatchPrefetchSession: prefetch worker aborted without an exception.");

        state.wait(SlotState::Pending, memory_order_acquire);
    }
}

bool BatchPrefetchSession::publish(const Index iteration, Batch* batch)
{
    ready_batches[size_t(iteration)] = batch;
    atomic<SlotState>& state = slot_states[size_t(iteration)];
    SlotState pending = SlotState::Pending;
    if (!state.compare_exchange_strong(pending, SlotState::Ready,
                                       memory_order_release, memory_order_relaxed))
    {
        ready_batches[size_t(iteration)] = nullptr;
        return false;
    }

    state.notify_one();
    return true;
}

void BatchPrefetchSession::capture_current_exception()
{
    {
        lock_guard<mutex> elock(error_mutex);
        if (!worker_error)
            worker_error = current_exception();
        error_pending.store(true, memory_order_release);
    }

    for (atomic<SlotState>& state : slot_states)
    {
        SlotState pending = SlotState::Pending;
        state.compare_exchange_strong(pending, SlotState::Aborted,
                                      memory_order_release, memory_order_relaxed);
        state.notify_all();
    }
}

void BatchPrefetchSession::rethrow_if_error()
{
    if (!error_pending.load(memory_order_acquire)) return;

    exception_ptr e;
    {
        lock_guard<mutex> elock(error_mutex);
        swap(e, worker_error);
        error_pending.store(false, memory_order_release);
    }
    if (e) rethrow_exception(e);
}

}
