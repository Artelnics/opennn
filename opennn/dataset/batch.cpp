// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/dataset/batch.h"
#include "opennn/core/string_utilities.h"
#include "opennn/dataset/dataset.h"
#include "opennn/core/device_backend.h"
#include "opennn/core/memory_debug.h"
#include "opennn/core/cuda/kernel_image.cuh"
#include "opennn/dataset/kernel_gather.cuh"

namespace opennn
{

Batch::Batch(const Index new_batch_size,
             const Dataset* new_dataset,
             const EffectiveConfig& new_config,
             const BatchStorage storage)
{
    set(new_batch_size, new_dataset, new_config, storage);
}

static void prepare_slot(BatchSlot& slot, VariableRole role, Type type,
                         Index samples, const Dataset& dataset, Device device, BatchStorage storage)
{
    const Shape shape = dataset.get_shape(role);
    slot.shape = shape.empty() ? Shape{} : Shape{samples}.append(shape);
    slot.column_contiguity = ColumnContiguity::Unknown;
    slot.type = type;

    const Index count = slot.shape.size();
    const bool cuda = device == Device::CUDA;
    const Index bytes = cuda && storage == BatchStorage::HostOnly ? 0 : count * type_bytes(type);
    slot.buffer.resize_bytes(bytes, device);

    if (count && memory_debug::enabled())
        memory_debug::record("batch.device", format("Batch::{}.buffer", variable_role_to_string(role)),
                             bytes, format("samples={}", samples));

    // CPU writes into the slot itself. Only a CUDA upload needs a pinned FP32 source.
    if (!cuda || storage == BatchStorage::DeviceOnly || count == 0)
        return slot.host.resize_bytes(0);

    const Index host_bytes = count * Index(sizeof(float));
    if (host_bytes <= slot.host.byte_size()) return;
    slot.host.grow_to(host_bytes);
    if (memory_debug::enabled())
        memory_debug::record("batch.pinned_host", format("Batch::{}.host", variable_role_to_string(role)),
                             host_bytes, format("samples={}", samples));
}

Type Batch::get_input_type(const Dataset& dataset, const EffectiveConfig& config)
{
    const bool cuda = config.device == Device::CUDA && device::is_cuda_build();
    return cuda && make_precision_plan(config.training_type).activations == Type::BF16
               && dataset.supports_bf16_inputs()
        ? Type::BF16 : Type::FP32;
}

void Batch::set(Index new_batch_size, const Dataset* new_dataset,
                const EffectiveConfig& config, BatchStorage storage)
{
    throw_if(!new_dataset, "dataset is not set.");
    wait_h2d_complete();
    batch_size = new_batch_size;
    dataset = new_dataset;
    device_gather.reset();
    packed_image_input.reset();
    image_transform.reset();
    pack_image_input = false;
    input_views_host_cache.clear();
    input_views_cache.clear();
    target_view_host_cache = {};
    target_view_cache = {};

    const bool cuda = config.device == Device::CUDA && device::is_cuda_build();
    const Device device = cuda ? Device::CUDA : Device::CPU;
    const bool upload = cuda && storage != BatchStorage::DeviceOnly;
    const bool receive = cuda && storage != BatchStorage::HostOnly;
    const bool bf16 = get_input_type(*dataset, config) == Type::BF16;

    prepare_slot(input, VariableRole::Input, bf16 ? Type::BF16 : Type::FP32, batch_size, *dataset, device, storage);
    prepare_slot(decoder, VariableRole::Decoder, Type::FP32, batch_size, *dataset, device, storage);
    prepare_slot(target, VariableRole::Target, Type::FP32, batch_size, *dataset, device, storage);

    auto& inputs = cuda ? input_views_cache : input_views_host_cache;
    auto& targets = cuda ? target_view_cache : target_view_host_cache;
    for (BatchSlot* slot : {&decoder, &input})
        if (slot->has_data())
            inputs.emplace_back(slot->buffer.data(), slot->shape, slot->type, device);
    if (target.has_data())
        targets = TensorView(target.buffer.data(), target.shape, target.type, device);

    const auto transform = receive ? dataset->get_gpu_image_transform(batch_size) : nullopt;
    packed_input_staging.resize_bytes(transform ? transform->source_bytes() : 0, Device::CUDA);
    image_parameters_device.resize_bytes(transform ? transform->parameters_bytes() : 0, Device::CUDA);
    image_scratch.resize_bytes(transform ? transform->scratch_bytes() : 0, Device::CUDA);
    if (!upload) image_parameters_host.resize_bytes(0);

    const Index bf16_bytes = upload && bf16 ? input.shape.size() * Index(sizeof(uint16_t)) : 0;
    if (!bf16_bytes) input_host_bf16.resize_bytes(0);
    else if (bf16_bytes > input_host_bf16.byte_size())
    {
        input_host_bf16.grow_to(bf16_bytes);
        memory_debug::record("batch.pinned_host", "Batch::input_host_bf16", bf16_bytes,
                             format("samples={}", batch_size));
    }

    const Index index_bytes = upload && dataset->is_device_resident() ? batch_size * Index(sizeof(int)) : 0;
    if (index_bytes) gather_indices_host.grow_to(index_bytes);
    else gather_indices_host.resize_bytes(0);
    gather_indices_device.resize_bytes(index_bytes, Device::CUDA);
    if (index_bytes)
        memory_debug::record("batch.device", "Batch::gather_indices_device", index_bytes,
                             format("samples={}", batch_size));

    if (cuda && !h2d_done_event) h2d_done_event.create_blocking();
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
        buffer.grow_to(bytes);
        device::copy_async(buffer.data(), source, bytes, device::CopyKind::HostToDevice, stream);
    };
    upload(destination.packed_input_staging, input.host.data(), transform.source_bytes());
    upload(destination.image_parameters_device, image_parameters_host.data(), transform.parameters_bytes());
    upload(destination.target.buffer, target.host.data(), target.shape.size() * sizeof(float));
    destination.image_scratch.grow_to(transform.scratch_bytes());
    record_h2d_done(stream);
    wait_h2d_on_compute_stream();
    transform_images_cuda(destination.packed_input_staging.data(), destination.input.buffer.data(),
                           destination.input.type == Type::BF16, destination.image_parameters_device.data(),
                           destination.image_scratch.as<uint8_t>(), transform, device::get_compute_stream());
}

void Batch::upload_to_device_batch_async(Batch& destination, DeviceStream stream)
{
    throw_if(!uses_cuda() || !destination.uses_cuda(),
             "Batch::upload_to_device_batch_async requires CUDA batches.");
    throw_if(batch_size > destination.batch_size,
             "Batch::upload_to_device_batch_async destination batch is too small.");

    if (image_transform) return upload_image_transform(destination, stream);

    const Index input_values_count = input.shape.size();
    if (device_gather && dataset && dataset->is_device_resident())
    {
        const DeviceGather& gather = *device_gather;
        const float* matrix = dataset->get_device_data();
        const Index matrix_cols = dataset->get_device_data_columns();

        const Index index_bytes = batch_size * Index(sizeof(int));
        memcpy(gather_indices_host.data(),
               gather.row_indices.data(),
               size_t(index_bytes));
        device::copy_async(gather_indices_device.data(),
                           gather_indices_host.data(),
                           index_bytes,
                           device::CopyKind::HostToDevice, stream);

        const int* idx = gather_indices_device.as<int>();
        const Index matrix_rows = dataset->get_samples_number();

        const auto gather_section = [&](const DeviceGather::Window& window, Index col_offset,
                                        const BatchSlot& source, BatchSlot& section)
        {
            const Index values = batch_size > 0 ? source.shape.size() / batch_size : 0;
            gather_window_cuda(matrix, matrix_rows, matrix_cols, idx, batch_size,
                               values / window.steps, col_offset, window.row_offset,
                               window.steps, window.feature_major, section.buffer.data(),
                               section.type == Type::BF16, stream);
        };

        gather_section(gather.input_window, gather.input_col_offset, input, destination.input);
        gather_section(gather.target_window, gather.target_col_offset, target, destination.target);

        return record_h2d_done(stream);
    }

    const auto upload_fp32 = [stream](const BatchSlot& source, BatchSlot& dest)
    {
        device::copy_async(dest.buffer.data(), source.host.data(), source.shape.size() * Index(sizeof(float)),
                           device::CopyKind::HostToDevice, stream);
    };

    if (packed_image_input)
    {
        destination.packed_input_staging.grow_to(input_values_count);
        device::copy_async(destination.packed_input_staging.data(), input.host.data(),
                           input_values_count, device::CopyKind::HostToDevice, stream);
    }
    else if (destination.input.type == Type::BF16)
    {
        throw_if(!input_host_bf16,
                 "Batch::upload_to_device_batch_async: a BF16 destination needs a BF16 source batch.");

        float_2_bfloat16_host(input_values_count,
                              input.host.as<float>(),
                              input_host_bf16.as<uint16_t>());

        device::copy_async(destination.input.buffer.as<bfloat16>(),
                           input_host_bf16.data(),
                           input_values_count * Index(sizeof(uint16_t)),
                           device::CopyKind::HostToDevice, stream);
    }
    else upload_fp32(input, destination.input);

    if (!decoder.shape.empty()) upload_fp32(decoder, destination.decoder);
    upload_fp32(target, destination.target);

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

BatchPrefetchSession::BatchPrefetchSession(const BatchPools& pools, span<const vector<Index>> batches,
                                           const FeatureSelection& features, FillMode mode,
                                           int workers, TimingCallback record)
{
    throw_if(batches.empty() || pools.host.empty(), "Batch prefetch requires batches and host storage.");
    if (batches.size() == 1)
    {
        // There is no next fill to overlap. The previous upload may still own the pinned memory.
        direct = pools.host.front().get();
        direct->wait_h2d_complete();
        direct->fill(batches.front(), features, mode);
        return;
    }

    throw_if(workers <= 0, "Batch prefetch requires at least one worker.");
    available.emplace();
    for (const auto& batch : pools.host) available->push(batch.get());
    ready.resize(batches.size());

    // The selection is constant while workers share it, but a batch outlives the session.
    const auto fill = [&features, mode,
                       inputs = classify_column_contiguity(features.inputs),
                       decoder = classify_column_contiguity(features.decoder),
                       targets = classify_column_contiguity(features.targets)](Batch& batch, const vector<Index>& rows)
    {
        batch.input.column_contiguity = inputs;
        batch.decoder.column_contiguity = decoder;
        batch.target.column_contiguity = targets;
        ScopeExit reset([&] {
            batch.input.column_contiguity = batch.decoder.column_contiguity =
                batch.target.column_contiguity = ColumnContiguity::Unknown;
        });
        batch.fill(rows, features, mode);
    };

    const auto worker = [this, batches, fill, record = std::move(record)](stop_token stop)
    {
        try
        {
            using Clock = chrono::steady_clock;
            Batch* batch;
            while (!stop.stop_requested())
            {
                const auto begin = record ? Clock::now() : Clock::time_point{};
                if (!available->wait_pop(batch) || stop.stop_requested()) return;
                const Index iteration = next_iteration.fetch_add(1);
                if (iteration >= ssize(batches)) return;

                const auto acquired = record ? Clock::now() : Clock::time_point{};
                batch->wait_h2d_complete();
                fill(*batch, batches[size_t(iteration)]);
                if (record) record(acquired - begin, Clock::now() - acquired);

                {
                    lock_guard lock(ready_mutex);
                    ready[size_t(iteration)] = batch;
                }
                published.notify_one();
            }
        }
        catch (...)
        {
            {
                lock_guard lock(ready_mutex);
                if (!failure) failure = current_exception();
            }
            published.notify_all();
        }
    };

    // If thread creation fails, wake any workers waiting for storage before joining.
    ScopeExit cancel([&] { available->close(); });
    for (int i = 0; i < workers; ++i) threads.emplace_back(worker);
    cancel.release();
}

BatchPrefetchSession::~BatchPrefetchSession()
{
    for (jthread& thread : threads) thread.request_stop();
    if (available) available->close();
    threads.clear();
}

Batch* BatchPrefetchSession::wait(Index iteration)
{
    if (direct) return direct;
    unique_lock lock(ready_mutex);
    published.wait(lock, [&] { return failure || ready[size_t(iteration)]; });
    if (failure) rethrow_exception(failure);
    return ready[size_t(iteration)];
}

}
