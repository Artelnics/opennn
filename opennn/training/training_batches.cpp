// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/training/training.h"

#include <atomic>
#include <chrono>
#include <future>
#include <utility>

#include "opennn/core/distributed.h"
#include "opennn/core/io_utilities.h"
#include "opennn/core/profiler.h"
#include "opennn/core/random_utilities.h"
#include "opennn/core/string_utilities.h"
#include "opennn/dataset/dataset.h"
#include "opennn/network/network.h"

namespace opennn
{

namespace
{

struct WorkerProfileCounters
{
    atomic<int64_t> pop_us{0};
    atomic<int64_t> fill_us{0};

    void record(chrono::steady_clock::duration queue_wait, chrono::steady_clock::duration fill)
    {
        using chrono::duration_cast;
        using chrono::microseconds;
        pop_us.fetch_add(duration_cast<microseconds>(queue_wait).count(), memory_order_relaxed);
        fill_us.fetch_add(duration_cast<microseconds>(fill).count(), memory_order_relaxed);
    }

    void print_epoch(chrono::steady_clock::time_point epoch_t0, const char* banner,
                     int worker_count, Index batches) const
    {
        const long calls = worker_count ? long(batches) : 0;
        profiler::stats().set("worker:fill", double(fill_us.load()) / 1000.0, calls);
        profiler::stats().set("worker:queue_wait", double(pop_us.load()) / 1000.0, calls);

        const double epoch_ms =
            chrono::duration<double, milli>(chrono::steady_clock::now() - epoch_t0).count();
        profiler::stats().log(banner, epoch_ms);
        logging::info() << "  Wall-clock epoch time: " << fixed << setprecision(2) << epoch_ms << " ms"
             << " | workers_number=" << worker_count << "\n\n";
        profiler::stats().clear();
    }
};

struct EpochBatches
{
    EpochBatches(const vector<vector<Index>>& batches, Index batch_size)
        : complete(batches)
    {
        if (!batches.empty() && ssize(batches.back()) != batch_size)
        {
            tail = &batches.back();
            complete = complete.first(complete.size() - 1);
        }
    }

    // Workers finish before the epoch's index vectors are swapped or refilled.
    span<const vector<Index>> complete;
    const vector<Index>* tail = nullptr;

    Index number() const { return ssize(complete); }
    int workers(int limit) const { return number() > 1 ? int(min<Index>(number(), limit)) : 0; }
};

// Start with all scheduled batches: replaying a CUDA graph never re-enters add().
struct EpochSums
{
    const Loss& loss;
    Index counted, tail_size;
    const bool by_token = loss.get_error() == Loss::Error::CrossEntropy3d;
    Loss::EvaluationResult tokens;
    float errors[2]{}; // Sum of full-batch means and the partial batch's mean.
    float* device_errors = nullptr;
    double* device_tokens = nullptr;

    EpochSums(const Loss& new_loss, const EpochBatches& batches, Buffer& storage)
        : loss(new_loss), counted(batches.number()), tail_size(batches.tail ? ssize(*batches.tail) : 0)
    {
        if (!loss.supports_device_epoch_metrics()) return;
        // Graphs replay into the same allocation. Token sums span all batches.
        if (by_token) device_tokens = storage.ensure<double>(3);
        else device_errors = storage.ensure<float>(2);
        device::set_zero_async(storage.data(), storage.byte_size(), device::get_compute_stream());
    }

    bool on_device() const { return device_errors || device_tokens; }

    bool add(const Batch& batch, ForwardPropagation& forward, BackPropagation* backward, bool data_parallel)
    {
        const bool tail = batch.get_batch_size() == tail_size;
        if (on_device())
        {
            float* error = device_errors ? &device_errors[tail] : nullptr;
            throw_if(!loss.accumulate_device_metrics(batch, forward, backward, error, nullptr, device_tokens),
                     "Device epoch metrics unexpectedly unsupported for this loss.");
            return true;
        }

        const auto result = backward ? loss.back_propagate(batch, forward, *backward) : loss.evaluate(batch, forward);
        bool rejected = backward && std::isnan(result.error);
        if (backward && data_parallel)
        {
            // All ranks must either skip this update or enter its collectives.
            array<double, 1> rejected_ranks{rejected ? 1.0 : 0.0};
            distributed::sum(rejected_ranks);
            rejected = rejected_ranks[0] != 0.0;
        }
        if (rejected)
        {
            if (tail) tail_size = 0;
            else --counted;
            return false;
        }
        if (by_token)
        {
            tokens.error += result.error * float(result.active_tokens_count);
            tokens.accuracy += result.accuracy * float(result.active_tokens_count);
            tokens.active_tokens_count += result.active_tokens_count;
        }
        else errors[tail] += result.error;
        return true;
    }

    Loss::EvaluationResult average(Index batch_size, bool data_parallel, bool training)
    {
        const auto download = [](auto& values, const auto* source)
        {
            const auto stream = device::get_compute_stream();
            device::copy_async(values, source, Index(sizeof(values)), device::CopyKind::DeviceToHost, stream);
            device::synchronize(stream);
        };
        if (device_tokens)
        {
            double values[3];
            download(values, device_tokens);
            tokens = {float(values[0]), float(values[2]), Index(values[1])};
        }
        else if (device_errors) download(errors, device_errors);

        // Skipping every batch must not trigger LossGoal. All-padding batches are valid.
        if (!counted && !tail_size) return {QUIET_NAN};
        if (data_parallel)
        {
            // Each process trains on an equal number of samples but may have
            // a different number of valid tokens. Validation repeats all samples.
            if (by_token)
            {
                array<double, 3> totals{tokens.error, tokens.accuracy, double(tokens.active_tokens_count)};
                distributed::sum(totals);
                if (!totals[2]) return {};
                return {float(totals[0] / totals[2]), float(totals[1] / totals[2]),
                        training ? Index(totals[2]) : tokens.active_tokens_count};
            }
            array<double, 2> totals{errors[0], errors[1]};
            distributed::sum(totals);
            const double processes = distributed::world_size();
            errors[0] = float(totals[0] / processes);
            errors[1] = float(totals[1] / processes);
        }
        if (by_token)
        {
            const Index n = tokens.active_tokens_count;
            if (!n) return {};
            return {tokens.error / float(n), tokens.accuracy / float(n), n};
        }
        const auto [sum, tail] = errors;
        if (!counted) return {tail};
        const float full = sum / float(counted);
        if (!tail_size) return {full};
        const float samples = float(counted * batch_size);
        return {(full * samples + tail * float(tail_size)) / (samples + float(tail_size))};
    }
};

}

static void prepare_transfers(vector<unique_ptr<Batch>>& transfers, Dataset& dataset,
                              const EffectiveConfig& config, Index batch_size, Index count)
{
    // Transfer slots have no pinned host storage. Their staging survives all epochs.
    const bool packed = count && dataset.supports_byte_inputs() && !dataset.get_gpu_image_transform(batch_size);
    for (Index i = 0; i < count; ++i)
    {
        auto slot = make_unique<Batch>(batch_size, &dataset, config, BatchStorage::DeviceOnly);
        if (packed)
            slot->packed_input_staging.resize_bytes(batch_size * dataset.get_input_shape().size(), Device::CUDA);
        transfers.push_back(std::move(slot));
    }
}

static void stage_slot(BatchPrefetchSession& session, Index index, Batch& slot, DeviceStream transfer,
                       bool staged_h2d, const char* upload_label)
{
    Batch* source;
    {
        PROFILE_SCOPE_HOST("step:wait_fill");
        source = session.wait(index);
    }
    ScopeExit recycle([&] { session.release(source); });
    if (staged_h2d)
    {
        PROFILE_SCOPE_HOST("step:stage_copy");
        slot.wait_h2d_complete();
        const auto copy = [](const BatchSlot& from, BatchSlot& to)
        {
            if (from.host && to.host && from.shape.size())
                memcpy(to.host.data(), from.host.data(), size_t(from.shape.size()) * sizeof(float));
        };
        copy(source->input, slot.input);
        copy(source->decoder, slot.decoder);
        copy(source->target, slot.target);
        return;
    }

    // Only the destination's previous compute gates this transfer. The worker
    // waits for the source upload to finish before filling it again.
    PROFILE_SCOPE_HOST(upload_label);
    if (slot.h2d_done_recorded) device::stream_wait_event(transfer, slot.h2d_done_event.get());
    source->upload_to_device_batch_async(slot, transfer);
    source->wait_h2d_on_compute_stream();
}

struct Optimizer::BatchGraph
{
    struct Pipeline
    {
        array<unique_ptr<Batch>, 2> slots;
        device::GraphExecHandle exec;
        device::CudaEvent fork_event;
        array<device::CudaEvent, 2> copy_done_events;
    };

    Optimizer& optimizer;
    BackPropagation& backward;
    const Index group_size;
    array<Pipeline, graph_pipelines> pipelines;
    size_t active_pipelines = 0;
    DeviceStream compute = nullptr;
    DeviceStream transfer = nullptr;
    bool staged_h2d = false;
    bool grouped = false;
    bool capture_allowed = false;
    device::GraphExecHandle tail_exec;
    bool tail_capture_failed = false;
    // The invalidations of frozen layers' caches counted when the last step
    // ran (ForwardPropagation::get_cache_invalidations).
    uint64_t cache_invalidations = 0;

    Batch* fixed_batch() const { return pipelines[0].slots[0].get(); }
    bool can_capture() const { return pipelines[0].slots[1] || active_pipelines > 1; }

    // A replay always runs the number of steps recorded during warmup.
    // Use individual eager steps while a new callback needs intermediate weights.
    bool enabled() const { return capture_allowed && !(grouped && optimizer.post_batch_callback); }

    void allocate_slots(Dataset& data, const EffectiveConfig& config, const FeatureSelection& features,
                        Index size, Index complete_batches)
    {
        const auto make_slot = [&] { return make_unique<Batch>(size, &data, config); };
        pipelines[0].slots[0] = make_slot();
        const bool resident_gather = data.can_device_gather(*fixed_batch(), features);
        staged_h2d = !resident_gather && !data.gpu_input_staging_bytes() && !data.is_device_resident()
                  && fixed_batch()->input.type != Type::BF16;

        // A grouped launch needs a complete group for each active pipeline.
        grouped = !optimizer.post_batch_callback && complete_batches >= group_size && (resident_gather || staged_h2d);
        active_pipelines = grouped ? min(pipelines.size(), size_t(complete_batches / group_size))
                                   : (complete_batches ? pipelines.size() : 1);
        for (size_t p = 0; p < active_pipelines; ++p)
            for (Index i = p == 0 ? 1 : 0; i < (grouped ? group_size : 1); ++i)
                pipelines[p].slots[i] = make_slot();
    }

    static void issue_slot_h2d(Batch& slot, DeviceStream stream)
    {
        const auto copy_section = [&](BatchSlot& section)
        {
            const Index values_count = section.shape.size();
            if (!section.host || !section.buffer.data() || values_count <= 0) return;
            device::copy_async(section.buffer.data(), section.host.data(),
                               values_count * Index(sizeof(float)),
                               device::CopyKind::HostToDevice, stream);
        };
        copy_section(slot.input);
        copy_section(slot.decoder);
        copy_section(slot.target);
    }

    // A partial batch owns its graph independently of the full-batch pipelines.
    // The step after a write that invalidated a frozen layer's cache, such as
    // set_states() in a callback, runs eagerly: a replay runs no host code,
    // and the caches of the layers frozen ahead of the first trainable one
    // serve all the steps until host code makes them again.
    void capture_or_run(device::GraphExecHandle& exec, DeviceStream stream,
                        const auto& operation, const auto& on_failure)
    {
        const uint64_t invalidations = ForwardPropagation::get_cache_invalidations();
        const bool caches_hold = exchange(cache_invalidations, invalidations) == invalidations;
        if (exec && caches_hold)
        {
            // Replay skips the host-side gradient binding that checks for frozen layers.
            backward.check_trainability();
            PROFILE_SCOPE_HOST("step:graph_launch");
            return device::launch_graph(exec, stream);
        }
        if (exec || !capture_allowed) return operation();

        device::synchronize(stream);
        try
        {
            const auto restore_profiler = profiler::pause();
            device::capture_graph(exec, stream, operation);
        }
        catch (const exception& error)
        {
            optimizer.cuda_graph_capture_failed = true;
            on_failure(error);
            return operation();
        }
        // Only a failed recording can retry the operation. Never retry a failed launch.
        device::launch_graph(exec, stream);
    }

    void run_tail(const auto& step)
    {
        if (optimizer.post_batch_callback || (!tail_exec && (!capture_allowed || tail_capture_failed)))
            return step(UpdateMode::Standard);
        capture_or_run(tail_exec, device::get_compute_stream(), [&] { step(UpdateMode::Capturable); },
            [&](const exception& error)
            {
                tail_exec.reset();
                tail_capture_failed = true;
                logging::warning() << "Tail CUDA graph capture failed (" << error.what()
                                   << "); continuing eagerly.\n";
            });
    }

    void launch(Pipeline& pipeline, Index width, const auto& step)
    {
        // Only grouped host copies fork the transfer stream inside the graph.
        const bool fork = grouped && staged_h2d;
        if (fork && !pipeline.fork_event)
        {
            pipeline.fork_event.create();
            for (Index i = 0; i < width; ++i) pipeline.copy_done_events[i].create();
        }
        capture_or_run(pipeline.exec, compute, [&]
        {
            if (fork)
            {
                device::record_event(pipeline.fork_event.get(), compute);
                device::stream_wait_event(transfer, pipeline.fork_event.get());
                for (Index i = 0; i < width; ++i)
                {
                    issue_slot_h2d(*pipeline.slots[i], transfer);
                    device::record_event(pipeline.copy_done_events[i].get(), transfer);
                }
            }
            for (Index i = 0; i < width; ++i)
            {
                Batch& slot = *pipeline.slots[i];
                if (fork) device::stream_wait_event(compute, pipeline.copy_done_events[i].get());
                else if (staged_h2d) issue_slot_h2d(slot, compute);
                step(slot);
            }
        }, [&](const exception& error)
        {
            capture_allowed = false;
            for (auto& other : pipelines) other.exec.reset();
            logging::warning() << "CUDA graph capture failed (" << error.what()
                               << "); continuing without graphs.\n";
        });
    }

    void run(BatchPrefetchSession& session, Index batches_number, const auto& step)
    {
        compute = device::get_compute_stream();
        transfer = device::get_transfer_stream();

        const Index width = grouped ? group_size : 1;
        const Index launches = batches_number / width;
        for (Index group = 0; group < launches; ++group)
        {
            auto& pipeline = pipelines[size_t(group) % active_pipelines];
            for (Index i = 0; i < width; ++i)
                stage_slot(session, group * width + i, *pipeline.slots[i], transfer, staged_h2d, "step:h2d_issue");

            launch(pipeline, width, step);
            // The first slot gates reuse of the whole pipeline: all its
            // uploads are ordered on the same transfer stream.
            pipeline.slots[0]->record_h2d_done(compute);
            if (!grouped && optimizer.post_batch_callback)
            {
                device::synchronize(compute);
                Network* network = optimizer.loss->get_network();
                // A replay writes the weights and statistics without running host code.
                network->mark_parameters_changed();
                network->mark_states_changed();
                optimizer.post_batch_callback(network);
            }
        }

        // A full batch left over from a pair must execute exactly one update.
        for (Index i = launches * width; i < batches_number; ++i)
        {
            Batch& slot = *fixed_batch();
            stage_slot(session, i, slot, transfer, staged_h2d, "step:h2d_issue");
            if (staged_h2d) issue_slot_h2d(slot, compute);
            step(slot);
            slot.record_h2d_done(compute);
        }
    }
};

struct Optimizer::TrainingEpochContext
{
    Optimizer& optimizer;
    TrainingContext& main_context;
    const FeatureSelection& features;
    OptimizerData& optimizer_data;
    const Index processes;
    BatchPools training_pool{}, validation_pool{};
    Buffer device_metrics{Device::CUDA};

    Network* const network = optimizer.loss->get_network();
    Dataset* const data = optimizer.loss->get_dataset();
    // The configuration of every batch of this call: an input that a layer
    // takes as exact values, as an Embedding takes token ids, stays FP32.
    const EffectiveConfig batch_config = network->get_batch_config(data->get_input_source_index());
    const bool on_gpu = network->is_gpu();
    const bool fuse_padding = on_gpu && main_context.backward.has_joint_gradient_arena()
                           && optimizer.supports_gradient_padding;
    array<device::CudaEvent, 4> throttle_events{};
    size_t throttle_cursor = 0;

    // The sample count and batch size are fixed for this call to train().
    optional<Batch> tail_batch{};
    unique_ptr<TrainingContext> tail_context{};
    optional<Batch> validation_tail{};
    optional<ForwardPropagation> validation_tail_forward{};
    optional<BatchGraph> graph{};

    void prepare_batches(Index training_count, Index validation_count, Index validation_size)
    {
        const Index size = main_context.forward.batch_size;
        const Index complete = size ? training_count / (size * processes) : 0;
        const Index validation_complete = validation_size ? validation_count / validation_size : 0;
        const Index pool_size = optimizer.get_batch_pool_size(*network);
        const auto prepare = [&](BatchPools& pool, Index batch_size, Index count)
        {
            for (Index i = 0; i < min(pool_size, count); ++i)
            {
                auto& batch = pool.host.emplace_back(make_unique<Batch>(batch_size, data, batch_config, on_gpu));
                batch->pack_image_input = on_gpu;
            }
        };

        // Either pass can be the larger user of the same host buffers.
        prepare(training_pool, size, size == validation_size ? max(complete, validation_complete) : complete);
        if (validation_size > size && validation_count > validation_size)
        {
            prepare(validation_pool, validation_size, validation_complete);
            if (on_gpu)
                prepare_transfers(validation_pool.transfers, *data, batch_config, validation_size,
                                  min<Index>(ssize(validation_pool.host), optimizer.device_batch_pool_size));
        }
        if (!on_gpu) return;

        if (optimizer.can_use_cuda_graph())
        {
            graph.emplace(optimizer, main_context.backward, graph_group_size(size));
            graph->allocate_slots(*data, batch_config, features, size, complete);
        }
        else
            prepare_transfers(training_pool.transfers, *data, batch_config, size,
                              min<Index>(complete, optimizer.device_batch_pool_size));
    }

    void run_step(Batch& batch, ForwardPropagation& forward, BackPropagation* backward,
                  EpochSums& sums, UpdateMode mode = UpdateMode::Standard)
    {
        if (backward && fuse_padding)
            backward->set_fuse_gradient_padding(optimizer.gradient_clip_norm <= 0.0f
                                                && !optimizer.loss->has_regularization()
                                                && (!optimizer.data_parallel_run || backward->gradient_ready));
        {
            PROFILE_SCOPE(backward ? "step:fwd_total" : "");
            network->forward_propagate(batch.get_inputs(), forward, backward
                ? ForwardPropagationMode::Training : ForwardPropagationMode::Inference);
        }
        bool accepted;
        {
            PROFILE_SCOPE(backward ? "step:bwd_total" : "");
            accepted = sums.add(batch, forward, backward, optimizer.data_parallel_run);
        }
        if (!backward) return;
        if (accepted)
        {
            PROFILE_SCOPE("step:optim_total");
            if (optimizer.data_parallel_run && !backward->gradient_ready)
                average_gradient(*backward);
            optimizer.update_parameters(*backward, optimizer_data, mode);
        }
        // A captured step notifies the callback on replay, outside the graph.
        if (mode == UpdateMode::Standard && optimizer.post_batch_callback)
        {
            if (on_gpu) device::synchronize(device::get_compute_stream());
            optimizer.post_batch_callback(network);
        }
    }

    // CPU batches and CUDA tails are filled directly, without prefetch workers.
    void run_direct(Batch& batch, const vector<Index>& rows, FillMode mode,
                    ForwardPropagation& forward, BackPropagation* backward, EpochSums& sums)
    {
        {
            PROFILE_SCOPE_HOST("step:fill");
            batch.fill(rows, features, mode);
        }
        if (!on_gpu) return run_step(batch, forward, backward, sums);

        batch.upload_to_device_batch_async(batch, device::get_transfer_stream());
        batch.wait_h2d_on_compute_stream();
        if (backward && graph && sums.on_device())
            graph->run_tail([&](UpdateMode update) { run_step(batch, forward, backward, sums, update); });
        else
            run_step(batch, forward, backward, sums);
        if (!sums.on_device() && !(backward && optimizer.post_batch_callback))
            device::synchronize(device::get_compute_stream());
    }

    // Partial batches use fixed-size storage shared across epochs.
    void run_tail(const vector<Index>& rows, ForwardPropagation& forward, FillMode mode, EpochSums& sums)
    {
        const bool training = mode == FillMode::Training;
        auto& slot = training ? tail_batch : validation_tail;
        if (!slot)
        {
            const Index size = ssize(rows);
            const bool pre_scaled = forward.get_execution_start_layer() != 0;
            slot.emplace(size, data, batch_config);
            if (training)
            {
                tail_context = make_unique<TrainingContext>(size, *optimizer.loss, pre_scaled, &main_context);
                optimizer.attach_gradient_buckets(tail_context->backward);
            }
            else if (size == forward.batch_size)
                slot->pack_image_input = on_gpu;
            else
                validation_tail_forward.emplace().set(size, network, &forward.arena, ForwardPropagationMode::Inference,
                    loss_inference_policy(*optimizer.loss), pre_scaled, forward.get_execution_end_layer());
        }

        if (training)
            run_direct(*slot, rows, mode, tail_context->forward, &tail_context->backward, sums);
        else
            run_direct(*slot, rows, mode, validation_tail_forward ? *validation_tail_forward : forward, nullptr, sums);
    }

    void throttle_recurrent_batches()
    {
        device::CudaEvent& slot = throttle_events[throttle_cursor];
        throttle_cursor = (throttle_cursor + 1) % throttle_events.size();

        if (slot)
            device::synchronize_event(slot.get());
        else
            slot.create_blocking();

        device::record_event(slot.get(), device::get_compute_stream());
    }

    void run_eager_batches(BatchPrefetchSession& session, Index count,
                           const vector<unique_ptr<Batch>>& slots, const auto& step)
    {
        const bool recurrent = network->has_recurrent_layers();
        const auto compute = device::get_compute_stream();
        const auto transfer = device::get_transfer_stream();
        for (Index i = 0; i < count; ++i)
        {
            Batch& slot = slots.empty() ? *graph->fixed_batch() : *slots[size_t(i) % slots.size()];
            stage_slot(session, i, slot, transfer, false, "step:fixed_h2d_issue");
            step(slot);
            slot.record_h2d_done(compute);
            if (recurrent)
            {
                PROFILE_SCOPE("step:sync_device");
                throttle_recurrent_batches();
            }
        }
    }

    Loss::EvaluationResult run_batches(const EpochBatches& batches, ForwardPropagation& forward,
                                       FillMode mode, WorkerProfileCounters* profile = nullptr)
    {
        const bool training = mode == FillMode::Training;
        const auto& pool = !training && !validation_pool.host.empty() ? validation_pool : training_pool;
        EpochSums sums(*optimizer.loss, batches, device_metrics);
        BackPropagation* backward = training ? &main_context.backward : nullptr;
        optional<BatchPrefetchSession> session;
        if (!on_gpu)
        {
            for (const auto& rows : batches.complete)
                run_direct(*pool.host.front(), rows, mode, forward, backward, sums);
        }
        else if (batches.number())
        {
            BatchPrefetchSession::TimingCallback record;
            if (profile) record = [profile](auto wait, auto fill) { profile->record(wait, fill); };
            session.emplace(pool, batches.complete, features, mode,
                            batches.workers(optimizer.workers_number), std::move(record));
            const bool capture = training && graph && graph->enabled();
            const auto step = [&](Batch& batch)
            {
                run_step(batch, forward, backward, sums, capture ? UpdateMode::Capturable : UpdateMode::Standard);
            };
            if (capture) graph->run(*session, batches.number(), step);
            else run_eager_batches(*session, batches.number(), pool.transfers, step);
        }

        // Queue the partial batch before joining the prefetch workers.
        if (batches.tail) run_tail(*batches.tail, forward, mode, sums);
        session.reset();
        return sums.average(forward.batch_size, optimizer.data_parallel_run, training);
    }

    void train_epoch(const EpochBatches& batches, EpochReport& report)
    {
        if (batches.complete.empty() && !batches.tail) return;
        static const bool profile = env_flag_enabled("OPENNN_PROFILE");
        if (profile)
        {
            profiler::set_enabled(true);
            profiler::stats().clear();
        }
        const bool use_graph = graph && graph->enabled();
        const auto start = chrono::steady_clock::now();
        WorkerProfileCounters counters;
        report.training = run_batches(batches, main_context.forward, FillMode::Training,
                                      profile ? &counters : nullptr);
        report.loss = optimizer.loss->regularized_loss(report.training.error);
        if (profile)
            counters.print_epoch(start, use_graph ? "Epoch breakdown (graph training)" : "Epoch breakdown (training)",
                                 on_gpu ? batches.workers(optimizer.workers_number) : 0, batches.number());
    }

    void warm_up(EpochBatches training, const auto& validate)
    {
        const DeviceStream stream = device::get_compute_stream();

        // Both passes start from the same weights and running statistics.
        Buffer parameters, states;
        copy_model_to_host_async(*network, parameters.ensure<float>(network->get_parameters_buffer_size()),
                                 states.ensure<float>(network->get_states_buffer_size()), stream);

        const auto restore = [&]
        {
            device::copy_async(network->get_parameters_data(), parameters.data(), parameters.byte_size(),
                               device::CopyKind::HostToDevice, stream);
            network->cast_parameters_to_bf16();
            device::copy_async(network->get_states_data(), states.data(), states.byte_size(),
                               device::CopyKind::HostToDevice, stream);
            device::synchronize(stream);
            optimizer.setup_optimizer_data(optimizer_data, network->get_parameters_buffer_size(), network->get_device());
        };

        // A view of the first groups and the final partial batch is enough to
        // exercise all allocations, even when the dataset has millions of rows.
        const Index count = graph_pipelines * graph_group_size(main_context.forward.batch_size);
        training.complete = training.complete.first(size_t(min(count, training.number())));

        auto callback = std::move(optimizer.post_batch_callback);
        ScopeExit restore_callback([&] { optimizer.post_batch_callback = std::move(callback); });
        if (callback) optimizer.post_batch_callback = [](Network*) {};

        const auto pass = [&]
        {
            ScopeExit rollback(restore);
            validate(true);
            EpochReport warmup;
            train_epoch(training, warmup);
            rollback.release();
            restore();
        };

        pass();
        if (graph && graph->can_capture())
        {
            graph->capture_allowed = true;
            pass();
        }
    }

    void run(TrainingResult& results, EpochReport& epoch_report, const vector<Index>& training_indices,
             const vector<Index>& validation_indices, optional<ForwardPropagation>& validation)
    {
        const Index size = main_context.forward.batch_size;
        const bool shuffle = optimizer.shuffle_samples;
        vector<vector<Index>> training, validation_batches, next;
        // All ranks shuffle the same global batches before taking their share.
        // The global batch size is divisible by the number of ranks. A partial
        // batch contributes only its complete groups of that many samples.
        const auto make_batches = [&](auto& batches, Shuffle order, optional<unsigned> seed = {})
        {
            data->get_batches(training_indices, size * processes, order, batches, seed);
            if (optimizer.data_parallel_run)
                distributed::keep_shard(batches, distributed::rank(), distributed::world_size());
        };
        if (on_gpu || !shuffle) make_batches(training, Shuffle::No);
        if (validation)
            data->get_batches(validation_indices, validation->batch_size, Shuffle::No, validation_batches);

        const auto validate = [&](bool warmup = false) -> Loss::EvaluationResult
        {
            if (!validation) return {};
            // A single validation batch of a different size uses the partial-batch storage.
            EpochBatches rows(validation_batches, validation_pool.host.empty() ? size : validation->batch_size);
            if (warmup && !rows.complete.empty()) rows.complete = rows.complete.first(1);
            return run_batches(rows, *validation, FillMode::Validation);
        };

        const bool warmup = on_gpu && !training.empty();
        if (warmup) warm_up({training, size}, validate);

        epoch_report.start = chrono::steady_clock::now();
        device::CudaAllocationGrowthGuard steady_state_guard(warmup);
        const auto seed_for = [&](Index epoch)
        {
            return optimizer.data_parallel_run
                ? unsigned(derive_random_seed(optimizer.data_parallel_seed, uint64_t(epoch)))
                : unsigned(random_integer(0, numeric_limits<int>::max()));
        };
        optional<unsigned> seed;
        if (optimizer.data_parallel_run) seed = seed_for(0);
        future<void> ready;
        const auto train = [&](Index epoch, EpochReport& report)
        {
            data->set_augmentation_epoch(epoch);
            if (ready.valid())
            {
                ready.get();
                training.swap(next);
            }
            else if (shuffle)
                make_batches(training, Shuffle::Yes, seed);

            if (on_gpu && epoch + 1 < results.training_error_history.size())
            {
                // Preserve the seeded CUDA sequence even with fixed-order batches.
                seed = seed_for(epoch + 1);
                if (shuffle && training.size() > 1)
                    ready = async(launch::async, [&, seed]
                    {
                        omp_set_num_threads(1);
                        make_batches(next, Shuffle::Yes, seed);
                    });
            }

            optimizer.on_epoch_begin(epoch, optimizer_data);
            train_epoch({training, size}, report);
            return report.training.error;
        };

        optimizer.run_epochs(results, epoch_report, validation.has_value(), train, validate);
        if (on_gpu) device::synchronize(device::get_compute_stream());
        const auto elapsed = chrono::steady_clock::now() - epoch_report.start;
        results.training_seconds = max(0.0, chrono::duration<double>(elapsed).count() - epoch_report.validation_seconds);
    }
};

TrainingResult Optimizer::train()
{
    TrainingResult results(get_epoch_budget());
    cuda_graph_capture_failed = false;
    if (!loss || !loss->get_network() || !loss->get_dataset()) return results;

    Network* network = loss->get_network();
    network->warn_if_stale_configuration();

    const bool on_gpu = network->is_gpu();

    ScopeExit restore_display([this, requested = display]
    {
        display = requested;
        data_parallel_run = false;
    });
    const Index processes = begin_data_parallel_run(on_gpu);

    if (display)
        logging::info() << "Starting " << get_display_name() << " training"
                        << (on_gpu ? " on CUDA" : "") << "\n";

    Dataset* data = loss->get_dataset();

    ScopeExit dataset_cleanup([data, on_gpu]
    {
        data->clear_training_scaling();
        if (on_gpu && data->is_device_resident()) data->disable_device_residency();
    });
    const bool inputs_pre_scaled = prepare_training_data(*network, *data, refit_scaling);

    // Upload the fitted training representation before admitting batch memory.
    // Preparing scaling after upload would invalidate the resident matrix.
    if (on_gpu && data->requests_device_residency())
        data->enable_device_residency();

    const FeatureSelection features = data->get_feature_selection();
    const vector<Index> training_sample_indices = data->get_augmented_sample_indices();
    const vector<Index> validation_sample_indices = data->get_sample_indices(SampleRole::Validation);
    const bool has_validation = !validation_sample_indices.empty();

    // A configured batch is global. An automatic one is limited by the GPU
    // that can fit the fewest samples, then expanded across all processes.
    Index limit = batch_size;
    if (limit <= 0 && data_parallel_run)
    {
        // Agree on the budget before a single rank can reject it and leave its peers waiting.
        array<double, 1> available{double(device::available_memory())};
        distributed::minimum(available);
        limit = fit_batch_size(Index(available[0]), processes) * processes;
    }
    else if (limit <= 0) limit = get_maximum_batch_size();
    const Index samples = ssize(training_sample_indices);
    Index global_batch_size = limit > 0 ? min(limit, samples) : samples;
    if (batch_size <= 0) global_batch_size -= global_batch_size % processes;
    throw_if(data_parallel_run && (!global_batch_size || global_batch_size % processes != 0),
             "Data-parallel training: the batch of {} samples must be a multiple of the {} processes.",
             global_batch_size, processes);
    const Index training_batch_size = global_batch_size / processes;
    const Index validation_samples = ssize(validation_sample_indices);
    const Index validation_batch_size = limit > 0 ? min(limit / processes, validation_samples) : validation_samples;

    TrainingContext training_context(training_batch_size, *loss, inputs_pre_scaled,
                                     nullptr, uses_joint_gradient_arena());
    loss->set_normalization_coefficient();

    optional<ForwardPropagation> validation;
    if (has_validation)
        validation.emplace().set(validation_batch_size, network, &training_context.forward.arena,
                                 ForwardPropagationMode::Inference, loss_inference_policy(*loss),
                                 inputs_pre_scaled, loss->get_last_read_layer_index());

    OptimizerData optimizer_data;
    TrainingEpochContext batches{*this, training_context, features, optimizer_data, processes};
    batches.prepare_batches(ssize(training_sample_indices), ssize(validation_sample_indices), validation_batch_size);

    setup_device_training();
    ScopeExit device_cleanup([&]
    {
        // An exception can leave the next upload in flight.
        if (on_gpu) device::synchronize(device::get_transfer_stream());
        teardown_device_training();
    });

    prepare_data_parallel_run(*network, training_context.backward);
    setup_optimizer_data(optimizer_data, network->get_parameters_buffer_size(), network->get_device());
    EpochReport report;
    batches.run(results, report, training_sample_indices, validation_sample_indices, validation);

    teardown_device_training();
    device_cleanup.release();
    finish_training(results, report.best);
    return results;
}

}
