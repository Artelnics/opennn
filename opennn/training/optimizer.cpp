// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/training/optimizer.h"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <future>
#include <stop_token>
#include <thread>
#include <utility>

#include "opennn/core/device_backend.h"
#include "opennn/core/distributed.h"
#include "opennn/core/io_utilities.h"
#include "opennn/core/profiler.h"
#include "opennn/core/random_utilities.h"
#include "opennn/network/layers/scaling_layer.h"
#include "opennn/core/string_utilities.h"
#include "opennn/core/variable.h"
#include "opennn/dataset/batch.h"
#include "opennn/dataset/dataset.h"
#include "opennn/network/back_propagation.h"
#include "opennn/network/forward_propagation.h"
#include "opennn/network/network.h"
#include "opennn/network/layers/tokenizer_layer.h"
#include "opennn/network/operators/dropout_operator.h"
#include "opennn/network/operators/tokenizer_operator.h"
#include "opennn/training/adam.h"
#include "opennn/training/kernel_optimizers.cuh"
#include "opennn/training/levenberg_marquardt.h"
#include "opennn/training/loss.h"
#include "opennn/training/quasi_newton.h"
#include "opennn/training/sgd.h"

namespace opennn
{

// Batches one CUDA graph launch trains: one for small batches, two otherwise.
static Index recurrent_graph_group_size(Index batch_size)
{
    return batch_size <= 64 ? Index(1) : Index(2);
}

#ifdef OPENNN_HAS_CUDA

// A single slice, the contiguous gradient without a joint arena, writes its dot
// product straight into the norm: one dot and one scale, as a whole-buffer clip.
static void clip_gradient_slices_device(
    const span<const BackPropagation::GradientSlice> slices,
    Buffer& workspace,
    const float max_norm)
{
    const bool single_slice = slices.size() == 1;
    float* const partials = workspace.ensure<float>(single_slice ? Index(1) : Index(slices.size() + 1));
    float* const squared_norm = single_slice ? partials : partials + slices.size();

    BlasHandle handle = device::get_cublas_handle();
    {
        device::CublasPointerModeGuard pointer_mode(handle, CUBLAS_POINTER_MODE_DEVICE);
        for(size_t i = 0; i < slices.size(); ++i)
        {
            const TensorView& values = slices[i].values;
            CHECK_CUBLAS(cublasSdot(handle, to_int(values.size()),
                                    values.as<float>(), 1,
                                    values.as<float>(), 1, partials + i));
        }
    }

    if (!single_slice)
        sum_squared_norms_cuda(Index(slices.size()), partials, squared_norm);
    for(const auto& slice : slices)
        clip_gradient_norm_cuda(slice.values.size(), slice.values.as<float>(),
                                squared_norm, max_norm, GRADIENT_NORM_EPS);
}

#else

static void clip_gradient_slices_device(
    span<const BackPropagation::GradientSlice>, Buffer&, float)
    OPENNN_CUDA_STUB_BODY(clip_gradient_slices_device)

#endif

namespace
{

bool configure_training_inputs(Dataset& dataset, Network& network)
{
    const Index source = dataset.get_input_source_index();
    // A branch reading the original external input needs it in the model's input units.
    const bool can_skip = find_scaling_endpoint(network, VariableRole::Input, source)
        && network.get_layer(0)->skip_for_pre_scaled_input()
        && ranges::none_of(network.get_source_layers() | views::drop(1), [source](const auto& inputs)
           { return ranges::find(inputs, source) != inputs.end(); });
    return dataset.configure_training_inputs(can_skip);
}

InferenceShapePolicy loss_inference_policy(const Loss& loss)
{
    InferenceShapePolicy policy;
    policy.retained_output_layers = loss.get_output_delta_layer_indices();
    policy.capture_binary_logits = loss.get_error() == Loss::Error::CrossEntropy;
    return policy;
}

Loss::EvaluationResult average_epoch_metrics(Loss::EvaluationResult sums,
                                             Index batches_number,
                                             bool include_accuracy)
{
    if (batches_number <= 0) return sums;

    sums.error /= float(batches_number);
    if (include_accuracy) sums.accuracy /= float(batches_number);
    return sums;
}

struct DeviceEpochMetricSums
{
    explicit DeviceEpochMetricSums(Buffer& new_values) : values(new_values) {}

    void reset()
    {
        if (!device::is_cuda_build()) return;

        values.grow_to(2 * Index(sizeof(float)));
        device::set_zero_async(values.data(), 2 * Index(sizeof(float)),
                               device::get_compute_stream());
    }

    float* error_sum() { return values.as<float>(); }
    float* accuracy_sum() { return values.as<float>() + 1; }

    Loss::EvaluationResult read()
    {
        Loss::EvaluationResult sums;
        if (!device::is_cuda_build()) return sums;

        float host[2] = {0.0f, 0.0f};
        const DeviceStream stream = device::get_compute_stream();
        device::copy_async(host, values.data(), Index(sizeof(host)),
                           device::CopyKind::DeviceToHost,
                           stream);
        device::synchronize(stream);

        sums.error = host[0];
        sums.accuracy = host[1];
        return sums;
    }

    Buffer& values;
};

}

struct Optimizer::WorkerProfileCounters
{
    atomic<int64_t> pop_us{0};
    atomic<int64_t> fill_us{0};
    atomic<long> fills{0};

    void record(chrono::steady_clock::duration queue_wait, chrono::steady_clock::duration fill)
    {
        pop_us.fetch_add(
            chrono::duration_cast<chrono::microseconds>(queue_wait).count(),
            memory_order_relaxed);
        fill_us.fetch_add(
            chrono::duration_cast<chrono::microseconds>(fill).count(),
            memory_order_relaxed);
        fills.fetch_add(1, memory_order_relaxed);
    }

    void print_epoch(const chrono::steady_clock::time_point& epoch_t0,
                     const char* banner,
                     int workers_number) const
    {
        const long calls = fills.load();
        if (calls > 0)
        {
            profiler::stats().set("worker:fill", double(fill_us.load()) / 1000.0, calls);
            profiler::stats().set("worker:queue_wait", double(pop_us.load()) / 1000.0, calls);
        }

        const double epoch_ms =
            chrono::duration<double, milli>(chrono::steady_clock::now() - epoch_t0).count();
        profiler::stats().log(banner, epoch_ms);
        logging::info() << "  Wall-clock epoch time: " << fixed << setprecision(2) << epoch_ms << " ms"
             << " | workers_number=" << workers_number << "\n\n";
        profiler::stats().clear();
    }
};

Optimizer::Optimizer(Loss* new_loss)
{
    set(new_loss);
}

Optimizer::~Optimizer() = default;

void Optimizer::configure_for_task(NetworkTask task)
{
    static constexpr Index classification_epochs = 100;

    if(task == NetworkTask::LanguageModeling)
        joint_gradient_arena = true;

    if (is_one_of(task,
                  NetworkTask::ImageClassification,
                  NetworkTask::ObjectDetection,
                  NetworkTask::TextClassification))
        maximum_epochs = classification_epochs;
}

bool Optimizer::uses_joint_gradient_arena() const noexcept
{
    const Network* const network =
        loss ? loss->get_network() : nullptr;

    return joint_gradient_arena
        && network
        && network->is_gpu();
}

void Optimizer::to_JSON(Json& json) const
{
    Json& optimizer_json = json.append_object("Optimizer");

    optimizer_json.set("Display", display);
}

void Optimizer::from_JSON(const Json& document)
{
    const Json* root_element = get_json_root(document, "Optimizer");

    set_display(read_json_bool(root_element, "Display"));
}

void Optimizer::save(const filesystem::path& file_name) const
{
    save_json_file(file_name, *this);
}

void Optimizer::load(const filesystem::path& file_name)
{
    from_JSON(Json::load(file_name));
}

void Optimizer::TrainingSession::prepare_eager_batches(Index batch_size, Dataset& dataset,
                                                       const EffectiveConfig& config, int capacity)
{
    // Eager slots only receive uploads, so they keep no pinned host staging.
    pipelines[0].slots[0] = make_unique<Batch>(batch_size, &dataset, config, BatchStorage::DeviceOnly);
    if (batch_size <= 0) return;
    const Index slots = min(Index(capacity), dataset.get_augmented_samples_number() / batch_size);
    for (Index slot = 1; slot < slots; ++slot)
        transfer_batches.push_back(make_unique<Batch>(batch_size, &dataset, config, BatchStorage::DeviceOnly));
    if (dataset.supports_byte_inputs() && !dataset.get_gpu_image_transform(batch_size))
        for (Index slot = 0; slot < slots; ++slot)
            eager_batch(slot)->packed_input_staging.resize_bytes(
                batch_size * dataset.get_input_shape().size(), Device::CUDA);
}

void Optimizer::setup_batch_pools(BatchPools& pools,
                                  Dataset& dataset,
                                  Network& network,
                                  const FeatureSelection& features,
                                  Index training_batch_size,
                                  Index validation_batch_size,
                                  bool has_validation,
                                  TrainingSession& training_session)
{
    const int pool_size = get_batch_pool_size(network);
    const auto& config = network.get_config();

    auto fill_pool = [&](ThreadSafeQueue<Batch*>& queue,
                         vector<unique_ptr<Batch>>& pool,
                         Index batch_size,
                         bool prefetch_only)
    {
        for (int i = 0; i < pool_size; ++i)
        {
            pool.push_back(make_unique<Batch>(batch_size, &dataset, config, prefetch_only));
            pool.back()->pack_image_input = network.is_gpu();
            queue.push(pool.back().get());
        }
    };

    const bool validation_reuses_training_pool =
        has_validation && validation_batch_size == training_batch_size;

    // CUDA training, and validation at the training batch size, upload into the
    // device slots, so the pool batches stay on the host.
    fill_pool(pools.training_empty_queue,
              pools.training_pool,
              training_batch_size,
              network.is_gpu() && device::is_cuda_build());

    if (network.is_gpu() && device::is_cuda_build())
    {
        if (!can_use_cuda_graph())
            training_session.prepare_eager_batches(training_batch_size, dataset, config, device_batch_pool_size);
        else
        {
            // Graph slots stage host copies before their captured uploads.
            training_session.pipelines[0].slots[0] = make_unique<Batch>(training_batch_size, &dataset, config);

            const Index training_batches = training_batch_size > 0
                ? dataset.get_augmented_samples_number() / training_batch_size
                : 0;
            const Index graph_group_size = recurrent_graph_group_size(training_batch_size);

            // Byte images upload straight from their worker's pinned batch.
            training_session.resident_gather =
                dataset.can_device_gather(*training_session.fixed_batch(), features);
            training_session.staged_h2d =
                dataset.gpu_input_staging_bytes() == 0
                && !dataset.is_device_resident()
                && training_session.fixed_batch()->input.type != Type::BF16;

            // Only an epoch that can run grouped fills the group slots.
            const bool grouped_batches =
                training_batches >= graph_group_size
                && (training_session.resident_gather || training_session.staged_h2d);

            if (training_batches > 0 && !grouped_batches)
                training_session.pipelines[1].slots[0] = make_unique<Batch>(training_batch_size, &dataset, config);

            if (grouped_batches)
                for (Index i = 1; i < graph_group_size; ++i)
                    training_session.pipelines[0].slots[size_t(i)] = make_unique<Batch>(training_batch_size, &dataset, config);

            // Every pipeline past the first is allocated only when there are
            // enough batches to keep it fed. This used to fill pipelines[1] and
            // stop, so raising pipelines_count selected a pipeline whose slots
            // were null.
            if (grouped_batches)
                for (size_t p = 1; p < training_session.pipelines.size(); ++p)
                {
                    if (training_batches < Index(p + 1) * graph_group_size) break;

                    for (Index i = 0; i < graph_group_size; ++i)
                        training_session.pipelines[p].slots[size_t(i)] =
                            make_unique<Batch>(training_batch_size, &dataset, config);
                }
        }
    }

    if (has_validation && !validation_reuses_training_pool)
        fill_pool(pools.validation_empty_queue,
                  pools.validation_pool,
                  validation_batch_size,
                   false);
}

unique_ptr<BatchPrefetchSession> Optimizer::start_batch_prefetch(
    ThreadSafeQueue<Batch*>& empty_queue,
    const vector<vector<Index>>& batches,
    const FeatureSelection& features,
    FillMode mode,
    WorkerProfileCounters* profile_counters)
{
    BatchPrefetchSession::TimingCallback record;
    if (profile_counters)
        record = [profile_counters](auto wait, auto fill) { profile_counters->record(wait, fill); };

    return make_unique<BatchPrefetchSession>(empty_queue, batches, features, mode, workers_number,
                                             std::move(record));
}

const int Optimizer::workers_number =
    int(max(1LL, env_int_or("OPENNN_BATCH_WORKERS", 2)));

int Optimizer::get_batch_pool_size(const Network& network) const
{
    // On CUDA, one pinned batch per worker plus one in transfer, and at least
    // three: validation on its own pool holds a batch while it waits for the next.
    return network.is_gpu() ? max(workers_number + 1, 3) : 1;
}

Index Optimizer::get_maximum_batch_size() const
{
    throw_if(!loss,
             "Optimizer::get_maximum_batch_size: loss is not set.");

    const Dataset* dataset = loss->get_dataset();
    const Network* network = loss->get_network();

    throw_if(!dataset,
             "Optimizer::get_maximum_batch_size: dataset is not set.");
    throw_if(!network,
             "Optimizer::get_maximum_batch_size: neural network is not set.");

    if(dataset->get_augmented_samples_number() <= 0) return 0;

    return fit_batch_size(network->is_gpu()
        ? Index(device::available_memory())
        : Index(available_host_memory()));
}

Index Optimizer::fit_batch_size(const Index available_bytes) const
{
    const Dataset* dataset = loss->get_dataset();
    const Network* network = loss->get_network();

    const Index training_samples_number = dataset->get_augmented_samples_number();

    if(training_samples_number <= 0) return 0;

    const Index validation_samples_number =
        dataset->get_samples_number(SampleRole::Validation);

    const bool on_gpu = network->is_gpu();

    const double memory_fraction =
        network->has_recurrent_layers() ? 0.6 : 0.8;

    const Index budget = Index(double(available_bytes) * memory_fraction);

    const Index parameters_number = network->get_parameters_number();
    const Index parameters_size =
        get_aligned_size(network->get_parameter_specs());
    const Index slot_size = get_aligned_size(parameters_number);

    const bool bf16_train =
        network->get_training_type() == Type::BF16;

    const bool bf16_input =
        bf16_train && dataset->supports_bf16_inputs();

    Index fixed_bytes =
        (network->get_states_size()
         + 2 * parameters_size
         + 2 * slot_size) * Index(sizeof(float));

    if(bf16_train)
        fixed_bytes += parameters_size * Index(sizeof(bfloat16));

    throw_if(fixed_bytes >= budget,
             "Fixed memory ({} MiB) exceeds memory budget ({} MiB).",
             fixed_bytes / (1ull << 20),
             budget / (1ull << 20));

    const Index dynamic_budget = budget - fixed_bytes;

    const Shape input_shape = dataset->get_shape(VariableRole::Input);
    const Shape target_shape = dataset->get_shape(VariableRole::Target);
    const Shape decoder_shape = dataset->get_shape(VariableRole::Decoder);
    const Shape output_shape = network->get_output_shape();

    const Type compute_dtype = bf16_train ? Type::BF16 : Type::FP32;
    const Index pool_size = get_batch_pool_size(*network);

    const auto batch_data_bytes = [&](const Index stored_samples)
    {
        Index bytes = 0;

        if(!input_shape.empty())
            bytes += stored_samples * input_shape.size()
                   * (bf16_input ? Index(sizeof(bfloat16))
                                 : Index(sizeof(float)));

        if(!target_shape.empty())
            bytes += stored_samples * target_shape.size() * Index(sizeof(float));

        if(!decoder_shape.empty())
            bytes += stored_samples * decoder_shape.size() * Index(sizeof(float));

        if (on_gpu)
            bytes += stored_samples * dataset->gpu_input_staging_bytes();

        return bytes;
    };

    // Samples the training ring holds. The capacity search needs sizes that
    // grow with the batch, so these are bounds without the downward jumps of
    // floor(samples / batch). A CUDA graph run fills up to group_size slots
    // in each pipeline, no more than the epoch's batches, except that the
    // second pipeline takes a slot even when the epoch has a single batch.
    const auto training_ring_samples = [&](const Index batch)
    {
        if(!on_gpu) return batch * pool_size;

        if(!can_use_cuda_graph())
            return min(batch * device_batch_pool_size, training_samples_number);

        const Index pipelines = Index(TrainingSession::pipelines_count);
        return min(pipelines * recurrent_graph_group_size(batch) * batch,
                   max(training_samples_number, pipelines * batch));
    };

    // Validation batches come from their own pool when they are smaller than
    // the training ones. Otherwise they share the training pool and, on CUDA,
    // its device slots.
    const auto validation_pool_bytes = [&](const Index batch)
    {
        if(validation_samples_number <= 0 || batch <= validation_samples_number) return Index(0);

        return batch_data_bytes(pool_size * validation_samples_number);
    };

    const auto propagation_bytes = [&](const Index batch)
    {
        if(batch <= 0) return Index(0);

        Index bytes =
            get_aligned_bytes(network->get_forward_specs(batch))
            + get_aligned_bytes(network->get_backward_specs(batch));

        if(!output_shape.empty())
            bytes += get_aligned_bytes(batch * output_shape.size(),
                                       compute_dtype);

        return bytes;
    };

    const auto batch_bytes = [&](const Index batch)
    {
        Index bytes = propagation_bytes(batch)
                    + batch_data_bytes(training_ring_samples(batch))
                    + validation_pool_bytes(batch);

        if(validation_samples_number > 0 && batch > validation_samples_number)
            bytes += propagation_bytes(validation_samples_number);

        return bytes;
    };

    const Index minimum_bytes = batch_bytes(1);

    throw_if(minimum_bytes > dynamic_budget,
             "Not enough memory for batch_size=1: need {} MiB, have {} MiB.",
             minimum_bytes / (1ull << 20),
             dynamic_budget / (1ull << 20));

    const auto batches =
        views::iota(Index(1), training_samples_number + 1);

    const auto first_too_large =
        ranges::partition_point(batches, [&](const Index batch)
        {
            return batch_bytes(batch) <= dynamic_budget;
        });

    return *ranges::prev(first_too_large);
}

void Optimizer::set_names()
{
    const Dataset* dataset = loss->get_dataset();

    // One name per network input and output: a forecasting window expands each
    // variable by lag and, with several steps ahead, by step.
    Network* network = loss->get_network();

    network->set_input_variables(dataset->get_model_input_variables());
    network->set_output_variables(dataset->get_model_target_variables());
}

void Optimizer::prepare_training_artifacts()
{
    Dataset* const dataset = loss->get_dataset();
    Network* const network = loss->get_network();
    dataset->set_augmentation_epoch(0);

    const auto prepare_endpoint = [&](VariableRole role)
    {
        FeatureScalingEndpoint* const endpoint =
            find_scaling_endpoint(*network, role, dataset->get_input_source_index());
        if (!endpoint) return;

        FeatureScaling requested = endpoint->get_feature_scaling();
        requested.keep_descriptives = !refit_scaling;
        endpoint->set_feature_scaling(dataset->prepare_training_scaling(
            role, requested, requested.size()));
    };

    prepare_endpoint(VariableRole::Input);
    prepare_endpoint(VariableRole::Target);

    for (const unique_ptr<Layer>& layer : network->get_layers())
    {
        auto* const tokenizer_layer = dynamic_cast<Tokenizer*>(layer.get());
        if (!tokenizer_layer) continue;

        const TokenizerOperator* const fitted_tokenizer =
            dataset->get_training_tokenizer(tokenizer_layer->get_variable_role());
        if (fitted_tokenizer)
            tokenizer_layer->set_tokenizer(fitted_tokenizer->clone());
    }
}

void Optimizer::warmup_device_training(
    TrainingContext& training_context,
    ThreadSafeQueue<Batch*>& training_empty_queue,
    const vector<vector<Index>>& training_batches,
    const FeatureSelection& features,
    TrainingSession& training_session,
    OptimizerData& optimizer_data,
    ForwardPropagation* validation_forward_propagation,
    ThreadSafeQueue<Batch*>* validation_empty_queue,
    const vector<vector<Index>>* validation_batches)
{
    Network* network = loss ? loss->get_network() : nullptr;

    if(!device::is_cuda_build()
       || !network
       || !network->is_gpu()
       || training_batches.empty())
        return;

    const DeviceStream stream = device::get_compute_stream();

    const Index parameters_bytes =
        network->get_parameters_buffer_size() * Index(sizeof(float));

    const Index states_bytes =
        network->get_states_buffer_size() * Index(sizeof(float));

    Buffer parameters_snapshot{Device::CPU};
    Buffer states_snapshot{Device::CPU};

    if(parameters_bytes > 0)
    {
        parameters_snapshot.resize_bytes(parameters_bytes, Device::CPU);

        device::copy_async(parameters_snapshot.data(),
                           network->get_parameters_data(),
                           parameters_bytes,
                           device::CopyKind::DeviceToHost,
                           stream);
    }

    if(states_bytes > 0)
    {
        states_snapshot.resize_bytes(states_bytes, Device::CPU);

        device::copy_async(states_snapshot.data(),
                           network->get_states_data(),
                           states_bytes,
                           device::CopyKind::DeviceToHost,
                           stream);
    }

    const auto restore_pre_warmup_state = [&]()
    {
        if(parameters_bytes > 0)
        {
            device::copy_async(network->get_parameters_data(),
                               parameters_snapshot.data(),
                               parameters_bytes,
                               device::CopyKind::HostToDevice,
                               stream);

            network->cast_parameters_to_bf16();
        }

        if(states_bytes > 0)
        {
            device::copy_async(network->get_states_data(),
                               states_snapshot.data(),
                               states_bytes,
                               device::CopyKind::HostToDevice,
                               stream);
        }

        device::synchronize(stream);

        setup_optimizer_data(optimizer_data,
                             network->get_parameters_buffer_size(),
                             network->get_device());
    };

    const Index warmup_group_size = recurrent_graph_group_size(training_context.forward.batch_size);
    const Index full_batches = training_batches.back().size() == training_batches.front().size()
        ? Index(training_batches.size())
        : Index(training_batches.size() - 1);
    const Index warmup_batches = min(full_batches,
        warmup_group_size * Index(TrainingSession::pipelines_count));
    vector<vector<Index>> training_warmup_batch(
        training_batches.begin(), training_batches.begin() + warmup_batches);
    if (training_batches.size() > 1
        && training_batches.back().size() != training_batches.front().size())
        training_warmup_batch.push_back(training_batches.back());
    const function<void(Network*)> saved_post_batch_callback = post_batch_callback;
    if (post_batch_callback) post_batch_callback = [](Network*) {};

    ScopeExit warmup_cleanup([&]
    {
        restore_pre_warmup_state();
        post_batch_callback = saved_post_batch_callback;
    });

    {
        if(validation_forward_propagation
           && validation_empty_queue
           && validation_batches
           && !validation_batches->empty())
        {
            // The tail too, so its batch and propagation exist before the
            // steady-state allocation guard.
            vector<vector<Index>> validation_warmup_batch{validation_batches->front()};
            if (validation_batches->size() > 1
                && validation_batches->back().size() != validation_batches->front().size())
                validation_warmup_batch.push_back(validation_batches->back());

            evaluate_epoch(*validation_forward_propagation,
                           *validation_empty_queue,
                           validation_warmup_batch,
                           features,
                           training_session);
        }

        train_epoch(training_context,
                    training_empty_queue,
                    training_warmup_batch,
                    features,
                    training_session,
                    optimizer_data);

    }
}

void Optimizer::display_epoch_results(const Index epoch,
                                      const float training_error,
                                      const float training_accuracy,
                                      const float validation_error,
                                      const float validation_accuracy,
                                      const bool has_validation,
                                      const bool validation_fresh,
                                      const bool is_token_cross_entropy,
                                      const float elapsed_time) const
{
    if (!should_display(epoch)) return;

    logging::info() << "Training error: " << training_error << "\n";
    if (is_token_cross_entropy) {
        logging::info() << "Training perplexity: " << exp(training_error) << "\n";
        logging::info() << "Training accuracy: " << training_accuracy << "\n";
    }
    if (has_validation) {
        if (validation_fresh)
        {
            logging::info() << "Validation error: " << validation_error << "\n";
            if (is_token_cross_entropy) {
                logging::info() << "Validation perplexity: " << exp(validation_error) << "\n";
                logging::info() << "Validation accuracy: " << validation_accuracy << "\n";
            }
        }
        else
            logging::info() << "Validation error: ---\n";
    }
    logging::info() << "Training time: " << get_time(elapsed_time) << "\n";
}

bool Optimizer::network_has_active_dropout() const
{
    const Network* network = loss ? loss->get_network() : nullptr;
    if (!network) return false;

    for (const auto& layer : network->get_layers())
        for (const Operator* op : layer->get_operators())
        {
            const auto* dropout = dynamic_cast<const DropoutOperator*>(op);
            if (dropout && dropout->active()) return true;
        }

    return false;
}

TrainingResult Optimizer::train()
{
    const Index epoch_budget = get_epoch_budget();
    TrainingResult results(epoch_budget);
    cuda_graph_capture_failed = false;

    if (!loss || !loss->get_network() || !loss->get_dataset())
        return results;

    Network* network = loss->get_network();
    network->warn_if_stale_configuration();

    const bool on_gpu = network->is_gpu();

    // A data-parallel run may silence display; both come back on return.
    ScopeExit data_parallel_cleanup([this, requested_display = display]
    {
        data_parallel_run = false;
        display = requested_display;
    });
    const Index processes = begin_data_parallel_run(on_gpu);

    if (display) logging::info() << "Starting " << get_display_name() << " training"
                                 << (on_gpu ? " on CUDA" : "") << "\n";

    Dataset* dataset = loss->get_dataset();

    ScopeExit dataset_device_cleanup([dataset, on_gpu]
    {
        if (on_gpu && dataset->is_device_resident())
            dataset->disable_device_residency();
    });

    set_names();
    ScopeExit scaling_cleanup([dataset] { dataset->clear_training_scaling(); });
    prepare_training_artifacts();
    const bool inputs_pre_scaled = configure_training_inputs(*dataset, *network);

    // Upload the fitted training representation before admitting batch memory.
    // Preparing scaling after upload would invalidate the resident matrix.
    if (on_gpu && dataset->requests_device_residency())
        dataset->enable_device_residency();

    const bool has_validation = dataset->has_validation();

    const FeatureSelection features = dataset->get_feature_selection();

    // Each epoch shuffles the Training samples together with their augmented copies.
    const vector<Index> training_sample_indices = dataset->get_augmented_sample_indices();
    const vector<Index> validation_sample_indices = dataset->get_sample_indices(SampleRole::Validation);

    const Index training_samples_number = ssize(training_sample_indices);
    const Index validation_samples_number = dataset->get_samples_number(SampleRole::Validation);

    const BatchSizes batch_sizes = plan_batch_sizes(processes, training_samples_number, validation_samples_number);
    const Index training_batch_size = batch_sizes.training;
    const Index local_batch_size = batch_sizes.local;
    const Index validation_batch_size = batch_sizes.validation;
    const Index training_batches_number = (training_batch_size > 0)
        ? (training_samples_number + training_batch_size - 1) / training_batch_size
        : 0;

    vector<vector<Index>> training_batches(training_batches_number);
    vector<vector<Index>> validation_batches;

    BatchPools batch_pools;
    OptimizerData optimizer_data;
    TrainingSession training_session;

    setup_batch_pools(batch_pools,
                      *dataset,
                      *network,
                      features,
                      local_batch_size,
                      validation_batch_size,
                      has_validation,
                      training_session);

    TrainingContext training_context(local_batch_size, *loss,
                                     inputs_pre_scaled,
                                     nullptr,
                                     uses_joint_gradient_arena());

    ForwardPropagation& training_forward_propagation = training_context.forward;
    BackPropagation& training_back_propagation = training_context.backward;

    loss->set_normalization_coefficient();

    unique_ptr<ForwardPropagation> validation_forward_propagation;
    if (has_validation)
    {
        validation_forward_propagation = make_unique<ForwardPropagation>();
        validation_forward_propagation->set(validation_batch_size, network,
                                            &training_forward_propagation.arena,
                                            ForwardPropagationMode::Inference,
                                            loss_inference_policy(*loss),
                                            inputs_pre_scaled);
    }

    ForwardPropagation* validation_fp = validation_forward_propagation.get();

    setup_device_training();
    ScopeExit device_cleanup([this] { teardown_device_training(); });

    prepare_data_parallel_run(*network, training_back_propagation);
    attach_gradient_buckets(training_back_propagation);

    const Index parameters_buffer_size = network->get_parameters_buffer_size();
    const Device device = network->get_device();

    float training_error = 0.0f;
    float training_accuracy = 0.0f;
    float validation_error = 0.0f;
    float validation_accuracy = 0.0f;
    EpochReport report;
    BestModelSnapshot best_model;

    const bool is_token_cross_entropy = (loss->get_error() == Loss::Error::CrossEntropy3d);
    const Shuffle training_shuffle = shuffle_samples ? Shuffle::Yes : Shuffle::No;

    setup_optimizer_data(optimizer_data, parameters_buffer_size, device);

    const bool needs_cuda_warmup = on_gpu && device::is_cuda_build() && training_batches_number > 0;

    if (needs_cuda_warmup)
    {
        dataset->get_batches(training_sample_indices, training_batch_size, Shuffle::No, training_batches);
        keep_training_shard(training_batches);
        if (has_validation)
            dataset->get_batches(validation_sample_indices, validation_batch_size, Shuffle::No, validation_batches);

        const auto warm_up = [&]
        {
            warmup_device_training(training_context,
                                   batch_pools.training_empty_queue,
                                   training_batches,
                                   features,
                                   training_session,
                                   optimizer_data,
                                   validation_fp,
                                   has_validation ? &batch_pools.validation_queue() : nullptr,
                                   has_validation ? &validation_batches : nullptr);
        };

        warm_up();

        // A second pass, now that capture is allowed, so the graph is recorded
        // against already-warm allocations.
        if (training_session.has_graph_batches())
        {
            training_session.cuda_graph_capture_allowed = true;
            warm_up();
        }
    }

    const auto measured_training_start = chrono::steady_clock::now();
    double measured_validation_seconds = 0.0;

    {
        device::CudaAllocationGrowthGuard steady_state_guard(needs_cuda_warmup);

        vector<vector<Index>> next_training_batches;
        future<void> next_training_batches_ready;

        for (Index epoch = 0; epoch < epoch_budget; ++epoch)
        {
            dataset->set_augmentation_epoch(epoch);
            if (should_display(epoch)) logging::info() << "Epoch: " << epoch << "\n";

            if (next_training_batches_ready.valid())
            {
                next_training_batches_ready.get();
                training_batches.swap(next_training_batches);
            }
            else
            {
                dataset->get_batches(training_sample_indices, training_batch_size,
                                     training_shuffle, training_batches, training_shuffle_seed(epoch));
                keep_training_shard(training_batches);
            }

            if (on_gpu && epoch + 1 < epoch_budget)
            {
                const unsigned shuffle_seed = next_shuffle_seed(epoch + 1);

                next_training_batches_ready = async(launch::async, [&, shuffle_seed]
                {
                    // This background task has a whole GPU epoch to prepare
                    // indices. Avoid a new OpenMP team for simple row copies.
                    omp_set_num_threads(1);
                    dataset->get_batches(training_sample_indices, training_batch_size,
                                         training_shuffle, next_training_batches, shuffle_seed);
                    keep_training_shard(next_training_batches);
                });
            }

            on_epoch_begin(epoch, optimizer_data);

            Loss::EvaluationResult training_evaluation_result = train_epoch(training_context,
                                                                           batch_pools.training_empty_queue,
                                                                           training_batches,
                                                                           features,
                                                                           training_session,
                                                                           optimizer_data);
            average_training_evaluation(training_evaluation_result, training_back_propagation);

            training_error = training_evaluation_result.error;
            training_accuracy = training_evaluation_result.accuracy;
            results.training_error_history(epoch) = training_error;

            const bool val_fresh = has_validation && (epoch % validation_period == 0);

            if (val_fresh)
            {
                if (on_gpu) device::synchronize(device::get_compute_stream());
                const auto measured_validation_start = chrono::steady_clock::now();

                dataset->get_batches(validation_sample_indices, validation_batch_size,
                                     Shuffle::No, validation_batches);

                Loss::EvaluationResult validation_evaluation_result = evaluate_epoch(*validation_fp,
                                                                                    batch_pools.validation_queue(),
                                                                                    validation_batches,
                                                                                    features,
                                                                                    training_session);

                // Every process validates all samples; averaging makes the
                // figures identical, so all of them keep the same best model.
                average_evaluation(validation_evaluation_result, false);

                validation_error = validation_evaluation_result.error;
                validation_accuracy = validation_evaluation_result.accuracy;
                results.validation_error_history(epoch) = validation_error;

                update_best_parameters(network, validation_error, epoch,
                                       report.validation_failures, best_model);

                if (on_gpu) device::synchronize(device::get_compute_stream());
                measured_validation_seconds += chrono::duration<double>(
                    chrono::steady_clock::now() - measured_validation_start).count();
            }

            report.completed_epochs = epoch + 1;
            report.seconds = get_elapsed_time(measured_training_start);
            report.training_error = training_error;
            report.loss = training_back_propagation.metrics.loss_value;

            display_epoch_results(epoch, training_error, training_accuracy,
                                  validation_error, validation_accuracy,
                                  has_validation, val_fresh, is_token_cross_entropy, report.seconds);

            if (post_epoch_callback)
                post_epoch_callback(epoch, training_error, validation_error, network);

            results.stopping_condition = agree_on_stopping(find_stopping_condition(report));
            if (results.stopping_condition) break;
        }
    }

    close_training_result(results, report, has_validation);

    if (on_gpu) device::synchronize(device::get_compute_stream());
    results.training_seconds = max(0.0, chrono::duration<double>(
        chrono::steady_clock::now() - measured_training_start).count()
        - measured_validation_seconds);

    teardown_device_training();
    device_cleanup.release();

    restore_best_parameters(network, results, best_model);

    if (display) results.print();

    return results;
}

void Optimizer::prepare_full_batch_training(FullBatchContext& context, const char* banner)
{
    throw_if(data_parallel && distributed::is_enabled(),
             "{} does not train data parallel; call set_data_parallel(false) to train each "
             "process on its own.", get_display_name());

    if (display) logging::info() << banner << "\n";

    Dataset* dataset = loss->get_dataset();
    Network* network = loss->get_network();

    // The full batch is filled once, so its augmented copies stay fixed and the
    // objective that second-order methods minimise does not change between epochs.
    const vector<Index> training_sample_indices = dataset->get_augmented_sample_indices();
    const vector<Index> validation_sample_indices = dataset->get_sample_indices(SampleRole::Validation);

    context.network = network;
    context.training_samples_number = ssize(training_sample_indices);
    context.validation_samples_number = dataset->get_samples_number(SampleRole::Validation);

    const FeatureSelection features = dataset->get_feature_selection();

    set_names();
    ScopeExit scaling_cleanup([dataset] { dataset->clear_training_scaling(); });
    prepare_training_artifacts();
    const bool inputs_pre_scaled = configure_training_inputs(*dataset, *network);

    context.training_batch = make_unique<Batch>(context.training_samples_number,
                                                dataset,
                                                network->get_config());
    context.training_batch->fill(training_sample_indices, features, FillMode::Training);

    context.validation_batch = make_unique<Batch>(context.validation_samples_number,
                                                  dataset,
                                                  network->get_config());
    context.validation_batch->fill(validation_sample_indices, features, FillMode::Validation);

    context.training_forward_propagation =
        make_unique<ForwardPropagation>(
            context.training_samples_number,
            network,
            ForwardPropagationMode::Training,
            InferenceShapePolicy{},
            inputs_pre_scaled);

    if (context.validation_samples_number > 0)
        context.validation_forward_propagation =
            make_unique<ForwardPropagation>(context.validation_samples_number, network,
                                            ForwardPropagationMode::Inference,
                                            loss_inference_policy(*loss),
                                            inputs_pre_scaled);

    loss->set_normalization_coefficient();
}

TrainingResult Optimizer::train_full_batch(FullBatchContext& context, const FullBatchHooks& hooks)
{
    const Index epoch_budget = get_epoch_budget();
    TrainingResult results(epoch_budget);

    Network* network = context.network;
    const bool has_validation = context.validation_forward_propagation != nullptr;

    BestModelSnapshot best_model;
    EpochReport report;
    optional<float> previous_loss;

    const auto start = chrono::steady_clock::now();

    if (hooks.setup_state) hooks.setup_state();

    for (Index epoch = 0; epoch < epoch_budget; ++epoch)
    {
        if (should_display(epoch)) logging::info() << "Epoch: " << epoch << "\n";

        network->forward_propagate(context.training_batch->get_inputs(),
                                          *context.training_forward_propagation,
                                          ForwardPropagationMode::Training);

        const FullBatchStep step = hooks.train_step();

        results.training_error_history(epoch) = step.training_error;

        float validation_error = 0.0f;

        if (has_validation)
        {
            network->forward_propagate(context.validation_batch->get_inputs(),
                                              *context.validation_forward_propagation,
                                              ForwardPropagationMode::Inference);

            validation_error = hooks.validation_error();

            results.validation_error_history(epoch) = validation_error;

            update_best_parameters(network, validation_error, epoch,
                                   report.validation_failures, best_model);
        }

        report.completed_epochs = epoch + 1;
        report.seconds = get_elapsed_time(start);
        report.training_error = step.training_error;
        report.loss = step.loss;
        report.loss_decrease = previous_loss ? optional<float>(*previous_loss - step.loss) : nullopt;
        previous_loss = step.loss;

        if (should_display(epoch))
        {
            logging::info() << "Training error: " << step.displayed_error << "\n";
            if (has_validation) logging::info() << "Validation error: " << validation_error << "\n";
            if (hooks.display_extra) hooks.display_extra();
            logging::info() << "Training time: " << get_time(report.seconds) << "\n";
        }

        results.stopping_condition = find_stopping_condition(report, hooks.minimum_loss_decrease);
        if (results.stopping_condition) break;

        if (hooks.post_step) hooks.post_step();
    }

    close_training_result(results, report, has_validation);
    restore_best_parameters(network, results, best_model);

    if (display) results.print();

    return results;
}

optional<StoppingCondition> Optimizer::find_stopping_condition(const EpochReport& report,
                                                               const float minimum_loss_decrease) const
{
    const pair<bool, StoppingCondition> conditions[] =
    {
        {report.training_error < training_loss_goal, StoppingCondition::LossGoal},
        {report.loss_decrease.has_value() && *report.loss_decrease < minimum_loss_decrease,
         StoppingCondition::MinimumLossDecrease},
        // A limit of 0 means no limit, as Neural Designer reads it; without
        // validation samples the failure count never leaves 0.
        {maximum_validation_failures > 0 && report.validation_failures >= maximum_validation_failures,
         StoppingCondition::MaximumValidationErrorIncreases},
        {report.seconds >= maximum_time, StoppingCondition::MaximumTime},
        {report.completed_epochs >= get_epoch_budget(), StoppingCondition::MaximumEpochsNumber}
    };

    for (const auto& [reached, condition] : conditions)
        if (reached) return condition;

    return nullopt;
}

void Optimizer::close_training_result(TrainingResult& results,
                                      const EpochReport& report,
                                      const bool has_validation) const
{
    // Histories were sized for the whole budget; keep the epochs that ran.
    results.resize_training_error_history(report.completed_epochs);
    results.resize_validation_error_history(has_validation ? report.completed_epochs : 0);
    results.loss = report.loss;
    results.elapsed_time = get_time(report.seconds);
}

void Optimizer::update_best_parameters(Network* network,
                                       float validation_error,
                                       Index epoch,
                                       Index& validation_failures,
                                       BestModelSnapshot& best_model)
{
    constexpr float MIN_DELTA = 1e-7f;

    if (std::isnan(validation_error))
        return;

    if (validation_error >= best_model.validation_error - MIN_DELTA)
    {
        ++validation_failures;
        return;
    }

    best_model.validation_error = validation_error;
    best_model.epoch = epoch;
    validation_failures = 0;

    if (post_best_callback)
        post_best_callback(epoch, validation_error);

    const tuple<vector<float>&, const float*, Index> snapshots[] = {
        {best_model.parameters, network->get_parameters_data(), network->get_parameters_buffer_size()},
        {best_model.states,     network->get_states_data(),     network->get_states_buffer_size()}
    };

    for (const auto& [destination, source, size] : snapshots)
    {
        if (size == 0) continue;

        if (Index(destination.size()) != size)
            destination.resize(size);

        const size_t bytes = size_t(size) * sizeof(float);
        if (network->is_gpu() && device::is_cuda_build())
        {
            const DeviceStream stream = device::get_compute_stream();
            device::copy_async(destination.data(), source, Index(bytes),
                               device::CopyKind::DeviceToHost, stream);
            device::synchronize(stream);
        }
        else
            memcpy(destination.data(), source, bytes);
    }
}

void Optimizer::restore_best_parameters(Network* network,
                                        TrainingResult& results,
                                        const BestModelSnapshot& best_model)
{
    if (!restore_best
        || best_model.parameters.empty()
        || Index(best_model.parameters.size()) != network->get_parameters_buffer_size())
        return;

    if (display)
        logging::info() << "Restoring best parameters and states from epoch " << best_model.epoch
             << " (validation error " << best_model.validation_error << ")\n";

    network->set_parameters(Map<const VectorR>(best_model.parameters.data(),
                                                       Index(best_model.parameters.size())));

    if (!best_model.states.empty())
        network->set_states(Map<const VectorR>(best_model.states.data(),
                                                      Index(best_model.states.size())));

    results.restored_epoch = best_model.epoch;
}

void Optimizer::write_common_json(Json& json) const
{
    json.set({
        {"LossGoal", training_loss_goal},
        {"MaximumValidationFailures", maximum_validation_failures},
        {"MaximumEpochsNumber", maximum_epochs},
        {"MaximumTime", maximum_time},
        {"GradientClipNorm", gradient_clip_norm},
        {"JointGradientArena", joint_gradient_arena},
        {"DisplayPeriod", display_period},
        {"ValidationPeriod", validation_period},
        {"RestoreBest", restore_best},
        {"RefitScaling", refit_scaling},
        {"Shuffle", shuffle_samples}
    });
}

void Optimizer::read_common_json(const Json* root_element)
{
    set_loss_goal(read_json_float(root_element, "LossGoal", training_loss_goal));
    set_maximum_validation_failures(read_json_index(root_element,
        root_element->has("MaximumValidationFailures") ? "MaximumValidationFailures" : "MaximumSelectionFailures",
        maximum_validation_failures));
    set_maximum_epochs(read_json_index(root_element, "MaximumEpochsNumber", maximum_epochs));
    set_maximum_time(read_json_float(root_element, "MaximumTime", maximum_time));

    set_gradient_clip_norm(read_json_float(root_element, "GradientClipNorm", gradient_clip_norm));
    set_joint_gradient_arena(read_json_bool(root_element, "JointGradientArena",
                                            joint_gradient_arena));

    set_display_period(Index(read_json_index(root_element, "DisplayPeriod", display_period)));

    // Files written before these settings were saved keep the current values.
    set_validation_period(Index(read_json_index(root_element, "ValidationPeriod", validation_period)));
    set_restore_best(read_json_bool(root_element, "RestoreBest", restore_best));
    set_refit_scaling(read_json_bool(root_element, "RefitScaling", refit_scaling));
    set_shuffle(read_json_bool(root_element, "Shuffle", shuffle_samples));
}

void Optimizer::setup_device_training()
{
    Network* network = loss->get_network();
    if (!network->is_gpu()) return;

    network->copy_parameters_device();
    network->copy_states_device();
}

void Optimizer::teardown_device_training()
{
    Network* network = loss->get_network();
    if (!network->is_gpu()) return;

    device::synchronize(device::get_compute_stream());

    network->copy_parameters_host();
    network->copy_states_host();
}

void Optimizer::prefetch_batch(Batch& batch)
{
    if (!batch.uses_cuda()) return;

    batch.upload_to_device_batch_async(batch, device::get_transfer_stream());
}

void Optimizer::sync_device(const bool on_gpu,
                            const bool has_recurrent_layers,
                            TrainingSession& training_session)
{
    if (!on_gpu) return;

    if (!has_recurrent_layers) return;

    device::CudaEvent& slot = training_session.throttle_events[training_session.throttle_cursor];
    training_session.throttle_cursor =
        (training_session.throttle_cursor + 1) % training_session.throttle_events.size();

    if (slot)
        device::synchronize_event(slot.get());
    else
        slot.create_blocking();

    device::record_event(slot.get(), device::get_compute_stream());
}

void Optimizer::clip_gradient_norm(BackPropagation& back_propagation,
                                   float max_norm)
{
    if(max_norm <= 0.0f) return;

    const auto& slices = back_propagation.get_gradient_slices();
    if(slices.empty()) return;

    if(slices.front().values.get_device() == Device::CUDA)
        clip_gradient_slices_device(slices, back_propagation.execution_workspace, max_norm);
    else
    {
        float squared_norm = 0.0f;
        for(const auto& slice : slices)
            squared_norm += slice.values.as_vector().squaredNorm();
        const float gradient_norm = sqrt(squared_norm);
        if (gradient_norm > max_norm)
        {
            const float scale = max_norm / (gradient_norm + GRADIENT_NORM_EPS);
            for(const auto& slice : slices) slice.values.as_vector() *= scale;
        }
    }
}

Optimizer::BatchSizes Optimizer::plan_batch_sizes(const Index processes,
                                                  const Index training_samples,
                                                  const Index validation_samples) const
{
    // batch_size is the global batch, shared by all processes in a data-parallel
    // run; the automatic size is what fits on one GPU, so the global is that times the GPUs.
    const Index effective = batch_size <= 0
        ? smallest_across_processes(get_maximum_batch_size()) * processes
        : batch_size;

    BatchSizes sizes;
    sizes.training = (effective <= 0 || effective > training_samples) ? training_samples : effective;

    // An automatic batch is split evenly; a chosen one must already be.
    if (batch_size <= 0) sizes.training -= sizes.training % processes;

    // Memory is sized for this process's share. Each process validates every
    // sample, in batches of that share, since validation sits in the training arena.
    sizes.local = sizes.training / processes;
    throw_if(data_parallel_run && (sizes.local == 0 || sizes.training % processes != 0),
             "Data-parallel training: the batch of {} samples must be a multiple of the {} processes.",
             sizes.training, processes);

    const Index local_effective = effective / processes;
    sizes.validation = (local_effective <= 0 || local_effective > validation_samples)
        ? validation_samples
        : local_effective;

    return sizes;
}

Index Optimizer::begin_data_parallel_run(const bool on_gpu)
{
    if (!data_parallel || !distributed::is_enabled()) return 1;

    throw_if(!on_gpu,
             "Data-parallel training needs the network on a GPU; call set_data_parallel(false) "
             "to train each process on its own.");

    data_parallel_run = true;

    // Connect the processes first: NCCL takes GPU memory the batch size must leave free.
    all_processes_agree(true);

    // Only rank 0 reports, since every process sees the same averaged figures.
    if (distributed::rank() != 0) display = false;

    const Index processes = distributed::world_size();
    if (display) logging::info() << "Data-parallel training on " << processes << " GPUs\n";

    // Each process trains on its share of every batch.
    return processes;
}

void Optimizer::prepare_data_parallel_run(Network& network, BackPropagation& back_propagation)
{
    if (!data_parallel_run) return;

    // Every process starts from rank 0's parameters and states...
    distributed::broadcast(network.get_parameters_data(), network.get_parameters_buffer_size());
    distributed::broadcast(network.get_states_data(), network.get_states_buffer_size());
    network.cast_parameters_to_bf16();

    // ...and shuffles with rank 0's seed, so all of them split the same batches.
    array<double, 1> seed{double(random_integer(0, numeric_limits<int>::max()))};
    distributed::broadcast(seed);
    data_parallel_seed = unsigned(seed[0]);

    // The first average connects the processes, before any graph is captured.
    average_gradient(back_propagation);
    device::synchronize(device::get_compute_stream());
}

unsigned Optimizer::next_shuffle_seed(const Index epoch) const
{
    return data_parallel_run
        ? *training_shuffle_seed(epoch)
        : unsigned(random_integer(0, numeric_limits<int>::max()));
}

void Optimizer::average_training_evaluation(Loss::EvaluationResult& result,
                                            BackPropagation& back_propagation) const
{
    if (!data_parallel_run) return;

    average_evaluation(result, true);

    BackPropagation::Metrics& metrics = back_propagation.metrics;
    metrics.error = result.error;
    metrics.accuracy = result.accuracy;
    metrics.loss_value = metrics.error + metrics.regularization;
}

void Optimizer::keep_training_shard(vector<vector<Index>>& batches) const
{
    if (data_parallel_run)
        distributed::keep_shard(batches, distributed::rank(), distributed::world_size());
}

optional<unsigned> Optimizer::training_shuffle_seed(const Index epoch) const
{
    if (!data_parallel_run) return nullopt;
    return unsigned(derive_random_seed(data_parallel_seed, uint64_t(epoch)));
}

void Optimizer::average_gradient(BackPropagation& back_propagation) const
{
    if (!data_parallel_run) return;

    // Already averaged, bucket by bucket, while the backward pass ran.
    if (back_propagation.gradient_ready) return;

    Buffer& gradient = back_propagation.gradient;
    if (gradient.size_in_floats() > 0)
        return distributed::average(gradient.as<float>(), gradient.size_in_floats());

    // A joint arena keeps each layer's gradient apart.
    for (const BackPropagation::GradientSlice& slice : back_propagation.get_gradient_slices())
        distributed::average(static_cast<float*>(slice.values.get_data()), slice.values.size());
}

void Optimizer::attach_gradient_buckets(BackPropagation& back_propagation) const
{
    back_propagation.layer_gradient_ready = nullptr;
    back_propagation.gradient_ready = nullptr;

    if (!data_parallel_run) return;

    // OPENNN_DP_BUCKET_KB sets the bucket size; 0 averages the whole gradient
    // after the backward pass instead.
    const Index bucket_bytes = Index(env_int_or("OPENNN_DP_BUCKET_KB", 4096)) * 1024;
    if (bucket_bytes <= 0) return;

    const Network& network = *back_propagation.get_network();
    const vector<unique_ptr<Layer>>& layers = network.get_layers();
    const Index first_trainable = network.get_first_trainable_layer_index();
    const Index last_trainable = network.get_last_trainable_layer_index();

    // The backward pass runs from the last layer to the first, so a layer's
    // gradient is final after its own backward, or after that of a layer run
    // later that ties its weight to it. A layer outside the trainable range is
    // never ready (-1) and travels in the last bucket.
    vector<Index> ready_after(layers.size(), -1);
    for (Index layer = first_trainable; layer <= last_trainable; ++layer)
        ready_after[size_t(layer)] = layer;

    for (Index layer = first_trainable; layer <= last_trainable; ++layer)
    {
        const Layer* source = layers[size_t(layer)]->get_tied_weight().source;
        if (!source) continue;

        for (size_t candidate = 0; candidate < layers.size(); ++candidate)
            if (layers[candidate].get() == source && ready_after[candidate] >= 0)
                ready_after[candidate] = min(ready_after[candidate], layer);
    }

    vector<size_t> order;
    for (size_t layer = 0; layer < layers.size(); ++layer)
        if (!back_propagation.get_layer_gradient(layer).empty())
            order.push_back(layer);

    ranges::stable_sort(order, [&](size_t a, size_t b)
    {
        return ready_after[a] != ready_after[b] ? ready_after[a] > ready_after[b] : a > b;
    });

    vector<span<float>> gradient_ranges;
    vector<Index> ready_steps;
    for (const size_t layer : order)
    {
        const TensorView& gradient = back_propagation.get_layer_gradient(layer);
        gradient_ranges.emplace_back(static_cast<float*>(gradient.get_data()), size_t(gradient.size()));
        ready_steps.push_back(ready_after[layer]);
    }

    auto buckets = make_shared<distributed::GradientBuckets>(move(gradient_ranges), bucket_bytes);

    back_propagation.layer_gradient_ready = [this, buckets, ready_steps](size_t layer)
    {
        if (!data_parallel_run) return;

        // Every range whose last writer has now run, which leads the list.
        const auto ready = ranges::partition_point(ready_steps, [layer](Index step)
        {
            return step >= Index(layer);
        });
        buckets->mark_ready(size_t(ready - ready_steps.begin()));
    };

    back_propagation.gradient_ready = [this, buckets]
    {
        if (data_parallel_run) buckets->finish();
    };
}

Index Optimizer::smallest_across_processes(const Index value) const
{
    if (!data_parallel_run) return value;

    // The GPU that drives a display has less free memory, so it fits a smaller batch.
    array<double, 1> smallest{double(value)};
    distributed::minimum(smallest);
    return Index(smallest[0]);
}

bool Optimizer::all_processes_agree(const bool value) const
{
    if (!data_parallel_run) return value;

    array<double, 1> dissent{value ? 0.0 : 1.0};
    distributed::sum(dissent);
    return dissent[0] == 0.0;
}

void Optimizer::average_evaluation(Loss::EvaluationResult& result, const bool samples_split) const
{
    if (!data_parallel_run) return;

    // Every process counted the same number of samples, so the plain mean is the global one.
    array<double, 3> values{double(result.error), double(result.accuracy), double(result.active_tokens_count)};
    distributed::sum(values);

    const double processes = double(distributed::world_size());
    result.error = float(values[0] / processes);
    result.accuracy = float(values[1] / processes);

    // Split samples add their tokens up; when each process saw them all, its count stands.
    if (samples_split) result.active_tokens_count = Index(values[2]);
}

optional<StoppingCondition> Optimizer::agree_on_stopping(const optional<StoppingCondition> condition) const
{
    if (!data_parallel_run) return condition;

    // Rank 0 decides for all: each process measures the time limit apart.
    array<double, 1> code{condition ? double(int(*condition)) : -1.0};
    distributed::broadcast(code);
    if (code[0] < 0.0) return nullopt;
    return static_cast<StoppingCondition>(int(code[0]));
}

struct Optimizer::GraphEpochContext
{
    GraphEpochContext(Optimizer& new_optimizer,
                      TrainingSession& new_training_session,
                      OptimizerData& new_optimizer_data,
                      ForwardPropagation& new_forward_propagation,
                      BackPropagation& new_back_propagation,
                      ThreadSafeQueue<Batch*>& new_empty_queue,
                      const vector<vector<Index>>& new_batches,
                      const FeatureSelection& new_features)
        : optimizer(new_optimizer), training_session(new_training_session),
          optimizer_data(new_optimizer_data), forward_propagation(new_forward_propagation),
          back_propagation(new_back_propagation), empty_queue(new_empty_queue),
          batches(new_batches), features(new_features),
          network(optimizer.loss->get_network()), batches_number(Index(batches.size())),
          tracks_accuracy(optimizer.loss->get_error() == Loss::Error::CrossEntropy3d),
          device_metrics(training_session.device_metrics),
          compute(device::get_compute_stream()), transfer(device::get_transfer_stream()),
          profile_this(env_flag_enabled("OPENNN_PROFILE")),
          staged_h2d(training_session.staged_h2d),
          resident_gather(training_session.resident_gather),
          group_size(recurrent_graph_group_size(forward_propagation.batch_size))
    {
        device_metrics.reset();
        if (profile_this)
        {
            profiler::set_enabled(true);
            profiler::stats().clear();
        }
        epoch_t0 = chrono::steady_clock::now();
        session = optimizer.start_batch_prefetch(empty_queue, batches, features,
                                                 FillMode::Training,
                                                 profile_this ? &worker_profile : nullptr);
    }

    static void stage_into_slot(const Batch& source, Batch& slot)
    {
        const auto copy_section = [&](const BatchSlot& from, BatchSlot& to)
        {
            const Index values_count = from.shape.size();
            if (!from.host || !to.host || values_count <= 0) return;
            memcpy(to.host.data(), from.host.data(), size_t(values_count) * sizeof(float));
        };
        copy_section(source.input, slot.input);
        copy_section(source.decoder, slot.decoder);
        copy_section(source.target, slot.target);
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

    void release_host_batch()
    {
        if (!host_batch) return;
        empty_queue.push(host_batch);
        host_batch = nullptr;
    }

    void run_compute_step(Batch& slot)
    {
        network->forward_propagate(slot.get_inputs(), forward_propagation,
                                  ForwardPropagationMode::Training);
        if (!optimizer.loss->back_propagate_device_metrics(
                slot, forward_propagation, back_propagation,
                device_metrics.error_sum(), tracks_accuracy ? device_metrics.accuracy_sum() : nullptr))
            throw runtime_error("Device epoch metrics unexpectedly unsupported for this loss.");
        optimizer.average_gradient(back_propagation);
        optimizer.update_parameters(back_propagation, optimizer_data, UpdateMode::Capturable);
    }

    template <typename Operation>
    void capture_or_run(device::GraphExecHandle& exec, const Operation& operation)
    {
        if (exec)
        {
            PROFILE_SCOPE_HOST("step:graph_launch");
            return device::launch_graph(exec, compute);
        }
        if (!training_session.cuda_graph_capture_allowed)
            return operation();

        const bool profiler_enabled = profiler::is_enabled();
        profiler::set_enabled(false);
        try
        {
            device::synchronize(compute);
            device::StreamCapture capture(compute);
            operation();
            capture.end(exec);
            device::launch_graph(exec, compute);
        }
        catch (const exception& capture_error)
        {
            training_session.disable_cuda_graph_capture();
            optimizer.cuda_graph_capture_failed = true;
            logging::warning() << "CUDA graph capture failed (" << capture_error.what()
                 << "); continuing without graphs.\n";
            profiler::set_enabled(profiler_enabled);
            return operation();
        }
        profiler::set_enabled(profiler_enabled);
    }

    void stage_resident_slot(Batch& slot)
    {
        // fill_batch may still fill a resident batch on the host.
        if (!host_batch->device_gather)
        {
            host_batch->upload_to_device_batch_async(slot, transfer);
            host_batch->wait_h2d_on_compute_stream();
            return release_host_batch();
        }
        slot.device_gather = host_batch->device_gather;
        release_host_batch();
        slot.upload_to_device_batch_async(slot, transfer);
        slot.wait_h2d_on_compute_stream();
    }

    void stage_group_slot(Batch& slot)
    {
        if (resident_gather)
        {
            PROFILE_SCOPE_HOST("step:gather_issue");
            stage_resident_slot(slot);
        }
        else
        {
            PROFILE_SCOPE_HOST("step:stage_copy");
            stage_into_slot(*host_batch, slot);
            release_host_batch();
        }
    }

    void launch_group(TrainingSession::GraphPipeline& pipeline)
    {
        if (resident_gather)
        {
            return capture_or_run(pipeline.exec, [&]
            {
                for (Index slot = 0; slot < group_size; ++slot)
                    run_compute_step(*pipeline.slots[size_t(slot)]);
            });
        }

        if (!pipeline.fork_event) pipeline.fork_event.create();
        for (Index slot = 0; slot < group_size; ++slot)
            if (!pipeline.copy_done_events[size_t(slot)])
                pipeline.copy_done_events[size_t(slot)].create();

        capture_or_run(pipeline.exec, [&]
        {
            device::record_event(pipeline.fork_event.get(), compute);
            device::stream_wait_event(transfer, pipeline.fork_event.get());
            for (Index slot = 0; slot < group_size; ++slot)
            {
                issue_slot_h2d(*pipeline.slots[size_t(slot)], transfer);
                device::record_event(pipeline.copy_done_events[size_t(slot)].get(), transfer);
            }
            for (Index slot = 0; slot < group_size; ++slot)
            {
                device::stream_wait_event(compute, pipeline.copy_done_events[size_t(slot)].get());
                run_compute_step(*pipeline.slots[size_t(slot)]);
            }
        });
    }

    void run_grouped_epoch()
    {
        auto& pipelines = training_session.pipelines;
        const Index groups = batches_number / group_size;

        // Only populated pipelines may be selected; small epochs allocate fewer.
        size_t usable_pipelines = 1;
        while (usable_pipelines < pipelines.size()
               && pipelines[usable_pipelines].slots[size_t(group_size) - 1])
            ++usable_pipelines;

        for (Index group = 0; group < groups; ++group)
        {
            auto& pipeline = pipelines[size_t(group) % usable_pipelines];
            Batch& event_slot = *pipeline.slots[size_t(group_size) - 1];
            {
                PROFILE_SCOPE_HOST("step:group_sync");
                if (event_slot.h2d_done_recorded)
                    device::synchronize_event(event_slot.h2d_done_event.get());
            }
            for (Index slot = 0; slot < group_size; ++slot)
            {
                {
                    PROFILE_SCOPE_HOST("step:wait_fill");
                    host_batch = session->wait(group * group_size + slot);
                }
                stage_group_slot(*pipeline.slots[size_t(slot)]);
            }
            launch_group(pipeline);
            event_slot.record_h2d_done(compute);
        }

        for (Index iteration = groups * group_size; iteration < batches_number; ++iteration)
        {
            host_batch = session->wait(iteration);
            Batch& slot = *training_session.fixed_batch();
            device::synchronize(compute);
            if (resident_gather)
                stage_resident_slot(slot);
            else
            {
                stage_into_slot(*host_batch, slot);
                release_host_batch();
                issue_slot_h2d(slot, compute);
            }
            run_compute_step(slot);
        }
    }

    void run_single_epoch()
    {
        auto& pipelines = training_session.pipelines;
        const size_t usable_pipelines =
            pipelines.size() > 1 && pipelines[1].slots[0] ? pipelines.size() : 1;

        for (Index iteration = 0; iteration < batches_number; ++iteration)
        {
            auto& pipeline = pipelines[size_t(iteration) % usable_pipelines];
            Batch& slot = *pipeline.slots[0];
            {
                PROFILE_SCOPE_HOST("step:wait_fill");
                host_batch = session->wait(iteration);
            }

            if (staged_h2d)
            {
                {
                    PROFILE_SCOPE_HOST("step:stage_copy");
                    if (slot.h2d_done_recorded)
                        device::synchronize_event(slot.h2d_done_event.get());
                    stage_into_slot(*host_batch, slot);
                    release_host_batch();
                }
                capture_or_run(pipeline.exec, [&]
                {
                    issue_slot_h2d(slot, compute);
                    run_compute_step(slot);
                });
            }
            else
            {
                {
                    PROFILE_SCOPE_HOST("step:h2d_issue");
                    if (slot.h2d_done_recorded)
                        device::stream_wait_event(transfer, slot.h2d_done_event.get());
                    host_batch->upload_to_device_batch_async(slot, transfer);
                    host_batch->wait_h2d_on_compute_stream();
                }
                capture_or_run(pipeline.exec, [&] { run_compute_step(slot); });
            }
            slot.record_h2d_done(compute);

            if (optimizer.post_batch_callback)
            {
                device::synchronize(compute);
                optimizer.post_batch_callback(network);
            }
            release_host_batch();
        }
    }

    Loss::EvaluationResult run()
    {
        // Residency alone is insufficient: gather also needs contiguous input
        // and target columns and no decoder. Otherwise the slot needs host data.
        const bool grouped_slots_ready =
            training_session.pipelines[0].slots[size_t(group_size) - 1] != nullptr;
        const bool can_group_batches = !optimizer.post_batch_callback
                                    && batches_number >= group_size && grouped_slots_ready;
        try
        {
            if ((resident_gather || staged_h2d) && can_group_batches)
                run_grouped_epoch();
            else
                run_single_epoch();
            device::synchronize(compute);
        }
        catch (...)
        {
            release_host_batch();
            throw;
        }
        session->rethrow_if_error();

        const Loss::EvaluationResult result =
            average_epoch_metrics(device_metrics.read(), batches_number, tracks_accuracy);
        back_propagation.metrics.error = result.error;
        back_propagation.metrics.accuracy = result.accuracy;
        if (profile_this)
            worker_profile.print_epoch(epoch_t0, "Epoch breakdown (graph training)",
                                       optimizer.workers_number);
        return result;
    }

    Optimizer& optimizer;
    TrainingSession& training_session;
    OptimizerData& optimizer_data;
    ForwardPropagation& forward_propagation;
    BackPropagation& back_propagation;
    ThreadSafeQueue<Batch*>& empty_queue;
    const vector<vector<Index>>& batches;
    const FeatureSelection& features;
    Network* network;
    const Index batches_number;
    const bool tracks_accuracy;
    DeviceEpochMetricSums device_metrics;
    const DeviceStream compute;
    const DeviceStream transfer;
    const bool profile_this;
    const bool staged_h2d;
    const bool resident_gather;
    const Index group_size;
    WorkerProfileCounters worker_profile;
    chrono::steady_clock::time_point epoch_t0;
    unique_ptr<BatchPrefetchSession> session;
    Batch* host_batch = nullptr;
};

Loss::EvaluationResult Optimizer::run_graph_epoch(
    TrainingSession& training_session,
    OptimizerData& optimizer_data,
    ForwardPropagation& forward_propagation,
    BackPropagation& back_propagation,
    ThreadSafeQueue<Batch*>& empty_queue,
    const vector<vector<Index>>& batches,
    const FeatureSelection& features)
{
    GraphEpochContext context(*this, training_session, optimizer_data,
                              forward_propagation, back_propagation,
                              empty_queue, batches, features);
    return context.run();
}

struct Optimizer::EpochLoopContext
{
    ThreadSafeQueue<Batch*>* empty_queue = nullptr;
    const vector<vector<Index>>* batches = nullptr;
    const FeatureSelection* features = nullptr;

    FillMode fill_mode = FillMode::Training;
    bool on_gpu = false;
    bool has_recurrent_layers = false;
    TrainingSession* training_session = nullptr;
    Batch* fixed_device_batch = nullptr;

    WorkerProfileCounters* worker_profile = nullptr;

    function<void(Batch& compute_batch, Loss::EvaluationResult& host_result)> step;
};

Loss::EvaluationResult Optimizer::run_epoch_loop(EpochLoopContext& context)
{
    Loss::EvaluationResult epoch_result;

    const Index batches_number = Index(context.batches->size());
    const bool on_gpu = context.on_gpu;

    auto session = start_batch_prefetch(*context.empty_queue,
                                        *context.batches,
                                        *context.features,
                                        context.fill_mode,
                                        context.worker_profile);

    Batch* const fixed_device_batch = context.fixed_device_batch;
    const bool use_fixed_device_batch = fixed_device_batch && fixed_device_batch->uses_cuda();
    const auto device_batch_for = [&](Index iteration)
    {
        return context.training_session->eager_batch(iteration);
    };

    Batch* next_batch = nullptr;
    auto fetch_and_issue = [&](Index iteration)
    {
        PROFILE_SCOPE_HOST("step:wait_fill");
        next_batch = session->wait(iteration);

        if (use_fixed_device_batch)
        {
            PROFILE_SCOPE_HOST("step:fixed_h2d_issue");
            Batch* destination = device_batch_for(iteration);
            // Only this slot's previous computation gates its next upload.
            // Copies into other slots can overlap the current training step.
            if (destination->h2d_done_recorded)
                device::stream_wait_event(device::get_transfer_stream(), destination->h2d_done_event.get());

            return next_batch->upload_to_device_batch_async(*destination, device::get_transfer_stream());
        }

        PROFILE_SCOPE_HOST("step:prefetch_h2d_issue");
        prefetch_batch(*next_batch);
    };

    fetch_and_issue(0);

    for (Index iteration = 0; iteration < batches_number; ++iteration)
    {
        Batch* current_batch = next_batch;
        next_batch = nullptr;

        if (!use_fixed_device_batch && iteration + 1 < batches_number)
            fetch_and_issue(iteration + 1);

        if (on_gpu) current_batch->wait_h2d_on_compute_stream();
        Batch& compute_batch = use_fixed_device_batch ? *device_batch_for(iteration) : *current_batch;

        context.step(compute_batch, epoch_result);

        if (use_fixed_device_batch)
            compute_batch.record_h2d_done(device::get_compute_stream());

        {
            PROFILE_SCOPE("step:sync_device");
            sync_device(on_gpu, context.has_recurrent_layers, *context.training_session);

            // A batch that uploads into itself must not be refilled while the
            // step still reads it; fixed device slots are ordered by events.
            if (on_gpu && context.fill_mode != FillMode::Training && !use_fixed_device_batch)
                device::synchronize(device::get_compute_stream());
        }

        context.empty_queue->push(current_batch);

        if (use_fixed_device_batch && iteration + 1 < batches_number)
            fetch_and_issue(iteration + 1);
    }

    session->rethrow_if_error();
    return epoch_result;
}

struct EpochBatches
{
    EpochBatches(const vector<vector<Index>>& batches, Index batch_size)
        : all(batches), complete(&batches)
    {
        if (Index(batches.back().size()) == batch_size) return;

        trimmed.assign(batches.begin(), batches.end() - 1);
        complete = &trimmed;
    }

    bool has_tail() const { return complete != &all; }
    vector<vector<Index>> trimmed;
    const vector<vector<Index>>& all;
    const vector<vector<Index>>* complete;

    const vector<vector<Index>>& batches() const { return *complete; }
    const vector<Index>& tail() const { return all.back(); }
    Index number() const { return Index(complete->size()); }

    // Weights the complete batches' mean and the tail by the samples each one
    // counted. A part that counted none adds nothing; with none at all the
    // mean is NaN.
    static void merge_tail(Loss::EvaluationResult& result,
                           const Loss::EvaluationResult& tail_result,
                           Index complete_count,
                           Index tail_count,
                           bool tracks_accuracy)
    {
        const float complete_samples = float(complete_count);
        const float tail_samples = float(tail_count);

        const auto mean = [&](float complete, float tail)
        {
            if (tail_samples == 0.0f) return complete_samples == 0.0f ? QUIET_NAN : complete;
            if (complete_samples == 0.0f) return tail;
            return (complete * complete_samples + tail * tail_samples)
                 / (complete_samples + tail_samples);
        };

        result.error = mean(result.error, tail_result.error);

        if (tracks_accuracy)
            result.accuracy = mean(result.accuracy, tail_result.accuracy);

        result.active_tokens_count += tail_result.active_tokens_count;
    }
};

struct Optimizer::TrainingEpochContext
{
    TrainingEpochContext(Optimizer& new_optimizer,
                         TrainingContext& new_main_context,
                         ThreadSafeQueue<Batch*>& new_empty_queue,
                         const vector<vector<Index>>& batches,
                         const FeatureSelection& new_features,
                         TrainingSession& new_training_session,
                         OptimizerData& new_optimizer_data,
                         bool new_profile_this)
        : optimizer(new_optimizer), main_context(new_main_context),
          forward_propagation(main_context.forward), back_propagation(main_context.backward),
          empty_queue(new_empty_queue), features(new_features),
          training_session(new_training_session), optimizer_data(new_optimizer_data),
          network(optimizer.loss->get_network()), epoch_batches(batches, forward_propagation.batch_size),
          tracks_accuracy(optimizer.loss->get_error() == Loss::Error::CrossEntropy3d),
          on_gpu(network->is_gpu()),
          use_graph_batches(training_session.cuda_graph_capture_allowed
                            && training_session.has_graph_batches()),
          profile_this(new_profile_this)
    {
        if (profile_this)
        {
            profiler::set_enabled(true);
            profiler::stats().clear();
        }
        epoch_t0 = chrono::steady_clock::now();
    }

    TrainingSession::TailContext& prepare_tail()
    {
        const vector<Index>& sample_indices = epoch_batches.tail();
        const Index tail_size = Index(sample_indices.size());
        auto& tail = training_session.tail;
        if (!tail.context || tail.size != tail_size)
        {
            tail.batch = make_unique<Batch>(tail_size, optimizer.loss->get_dataset(),
                                            network->get_config());
            tail.context = make_unique<TrainingContext>(
                tail_size, *optimizer.loss, main_context.forward.get_execution_start_layer() != 0, &main_context,
                main_context.backward.has_joint_gradient_arena());
            optimizer.attach_gradient_buckets(tail.context->backward);
            tail.size = tail_size;
            tail.capture_failed = false;
        }
        tail.batch->fill(sample_indices, features, FillMode::Training);
        if (on_gpu)
        {
            optimizer.prefetch_batch(*tail.batch);
            tail.batch->wait_h2d_on_compute_stream();
        }
        return tail;
    }

    Loss::EvaluationResult run_device_tail(TrainingSession::TailContext& tail)
    {
        DeviceEpochMetricSums tail_metrics(training_session.device_metrics);
        tail_metrics.reset();
        const bool graph_tail = use_graph_batches && !tail.capture_failed;
        const auto run_tail_step = [&](UpdateMode update_mode)
        {
            network->forward_propagate(tail.batch->get_inputs(), tail.context->forward,
                                      ForwardPropagationMode::Training);
            if (!optimizer.loss->back_propagate_device_metrics(
                    *tail.batch, tail.context->forward, tail.context->backward,
                    tail_metrics.error_sum(), tracks_accuracy ? tail_metrics.accuracy_sum() : nullptr))
                throw runtime_error("Tail CUDA graph requires device epoch metrics.");
            optimizer.average_gradient(tail.context->backward);
            optimizer.update_parameters(tail.context->backward, optimizer_data, update_mode);
        };

        const DeviceStream compute = device::get_compute_stream();
        if (tail.exec)
            device::launch_graph(tail.exec, compute);
        else if (graph_tail && training_session.cuda_graph_capture_allowed)
        {
            const bool profiler_enabled = profiler::is_enabled();
            profiler::set_enabled(false);
            try
            {
                device::synchronize(compute);
                device::StreamCapture capture(compute);
                run_tail_step(UpdateMode::Capturable);
                capture.end(tail.exec);
                device::launch_graph(tail.exec, compute);
            }
            catch (const exception& capture_error)
            {
                tail.exec.reset();
                tail.capture_failed = true;
                optimizer.cuda_graph_capture_failed = true;
                logging::warning() << "Tail CUDA graph capture failed (" << capture_error.what()
                     << "); continuing eagerly.\n";
                profiler::set_enabled(profiler_enabled);
                run_tail_step(UpdateMode::Capturable);
            }
            profiler::set_enabled(profiler_enabled);
        }
        else
            run_tail_step(graph_tail ? UpdateMode::Capturable : UpdateMode::Standard);

        return tail_metrics.read();
    }

    // Empty when the host path skipped the tail because its error was NaN.
    optional<Loss::EvaluationResult> train_tail()
    {
        optional<Loss::EvaluationResult> result;
        auto& tail = prepare_tail();
        auto& tail_backward = tail.context->backward;
        if (on_gpu && !optimizer.post_batch_callback && optimizer.loss->supports_device_epoch_metrics())
            result = run_device_tail(tail);
        else
        {
            network->forward_propagate(tail.batch->get_inputs(), tail.context->forward,
                                      ForwardPropagationMode::Training);
            optimizer.loss->back_propagate(*tail.batch, tail.context->forward, tail_backward);
            // A NaN tail is skipped by all processes, so they keep the same parameters.
            if (optimizer.all_processes_agree(!std::isnan(tail_backward.metrics.error)))
            {
                result.emplace();
                result->error = tail_backward.metrics.error;
                result->accuracy = tail_backward.metrics.accuracy;
                result->active_tokens_count = tail_backward.metrics.active_tokens_count;
                optimizer.average_gradient(tail_backward);
                optimizer.update_parameters(tail_backward, optimizer_data);
            }
        }
        if (optimizer.post_batch_callback) optimizer.post_batch_callback(network);
        if (on_gpu) device::synchronize(device::get_compute_stream());
        return result;
    }

    void run_batch(Batch& batch, Loss::EvaluationResult& result,
                    DeviceEpochMetricSums* device_metrics = nullptr)
    {
        {
            PROFILE_SCOPE("step:fwd_total");
            network->forward_propagate(batch.get_inputs(), forward_propagation,
                                      ForwardPropagationMode::Training);
        }
        {
            PROFILE_SCOPE("step:bwd_total");
            if (device_metrics)
            {
                if (!optimizer.loss->back_propagate_device_metrics(
                        batch, forward_propagation, back_propagation,
                        device_metrics->error_sum(),
                        tracks_accuracy ? device_metrics->accuracy_sum() : nullptr))
                    throw runtime_error("Device epoch metrics unexpectedly unsupported for this loss.");
            }
            else
                optimizer.loss->back_propagate(batch, forward_propagation, back_propagation);
        }
        // A NaN batch is skipped by all processes, so they keep the same parameters.
        const bool batch_ok = device_metrics
            || optimizer.all_processes_agree(!std::isnan(back_propagation.metrics.error));
        if (!device_metrics && batch_ok)
        {
            result.error += back_propagation.metrics.error;
            if (tracks_accuracy) result.accuracy += back_propagation.metrics.accuracy;
        }
        if (batch_ok)
        {
            ++counted_batches;
            PROFILE_SCOPE("step:optim_total");
            optimizer.average_gradient(back_propagation);
            optimizer.update_parameters(back_propagation, optimizer_data);
        }
        if (optimizer.post_batch_callback) optimizer.post_batch_callback(network);
    }

    // The host path skips a batch whose error is NaN, so the mean is over the
    // batches it counted. An epoch that counted none of its batches is NaN: a
    // diverged run must not read as error 0 and stop with LossGoal.
    Loss::EvaluationResult average_counted_metrics(Loss::EvaluationResult sums) const
    {
        if (counted_batches == 0 && epoch_batches.number() > 0)
        {
            sums.error = QUIET_NAN;
            if (tracks_accuracy) sums.accuracy = QUIET_NAN;
            return sums;
        }
        return average_epoch_metrics(sums, counted_batches, tracks_accuracy);
    }

    Loss::EvaluationResult run_cpu_batches()
    {
        Loss::EvaluationResult result;
        Batch* batch = nullptr;
        throw_if(!empty_queue.wait_pop(batch) || !batch,
                 "Optimizer::train_epoch: batch queue did not provide a batch.");

        for (Index iteration = 0; iteration < epoch_batches.number(); ++iteration)
        {
            {
                PROFILE_SCOPE_HOST("step:fill");
                batch->fill(epoch_batches.batches()[size_t(iteration)], features, FillMode::Training);
            }
            run_batch(*batch, result);
        }
        empty_queue.push(batch);
        return average_counted_metrics(result);
    }

    Loss::EvaluationResult run_device_batches()
    {
        const bool use_device_metrics = optimizer.loss->supports_device_epoch_metrics();
        DeviceEpochMetricSums device_metrics(training_session.device_metrics);
        if (use_device_metrics) device_metrics.reset();

        EpochLoopContext context{
            &empty_queue, &epoch_batches.batches(), &features, FillMode::Training,
            true, network->has_recurrent_layers(), &training_session,
            training_session.fixed_batch(), profile_this ? &worker_profile : nullptr, {}
        };
        context.step = [&](Batch& batch, Loss::EvaluationResult& result)
        {
            run_batch(batch, result, use_device_metrics ? &device_metrics : nullptr);
        };

        Loss::EvaluationResult result;
        if (epoch_batches.number() > 0) result = optimizer.run_epoch_loop(context);
        if (use_device_metrics) result = device_metrics.read();
        result = average_counted_metrics(result);
        if (use_device_metrics)
        {
            back_propagation.metrics.error = result.error;
            back_propagation.metrics.accuracy = result.accuracy;
        }
        return result;
    }

    void finalize_metrics(Loss::EvaluationResult& result)
    {
        if (epoch_batches.has_tail())
        {
            const optional<Loss::EvaluationResult> tail_result = train_tail();
            EpochBatches::merge_tail(result, tail_result.value_or(Loss::EvaluationResult{}),
                                     counted_batches * forward_propagation.batch_size,
                                     tail_result ? Index(epoch_batches.tail().size()) : 0,
                                     tracks_accuracy);
            back_propagation.metrics.error = result.error;
            back_propagation.metrics.accuracy = result.accuracy;
            back_propagation.metrics.active_tokens_count = result.active_tokens_count;
        }
        const TensorView parameters(network->get_parameters_data(),
                                    {network->get_parameters_buffer_size()}, Type::FP32,
                                    network->get_device());
        back_propagation.metrics.regularization = optimizer.loss->calculate_regularization(parameters);
        back_propagation.metrics.loss_value = result.error + back_propagation.metrics.regularization;
    }

    Loss::EvaluationResult run()
    {
        Loss::EvaluationResult result;
        if (!on_gpu)
            result = run_cpu_batches();
        else if (use_graph_batches)
        {
            result = optimizer.run_graph_epoch(training_session, optimizer_data,
                                                forward_propagation, back_propagation,
                                                empty_queue, epoch_batches.batches(), features);
            counted_batches = epoch_batches.number();
        }
        else
            result = run_device_batches();

        finalize_metrics(result);
        if (profile_this && !(on_gpu && use_graph_batches))
            worker_profile.print_epoch(epoch_t0, "Epoch breakdown (training)",
                                       on_gpu ? optimizer.workers_number : 0);
        return result;
    }

    Optimizer& optimizer;
    TrainingContext& main_context;
    ForwardPropagation& forward_propagation;
    BackPropagation& back_propagation;
    ThreadSafeQueue<Batch*>& empty_queue;
    const FeatureSelection& features;
    TrainingSession& training_session;
    OptimizerData& optimizer_data;
    Network* network;
    EpochBatches epoch_batches;
    Index counted_batches = 0;
    const bool tracks_accuracy;
    const bool on_gpu;
    const bool use_graph_batches;
    const bool profile_this;
    chrono::steady_clock::time_point epoch_t0;
    WorkerProfileCounters worker_profile;
};

Loss::EvaluationResult Optimizer::train_epoch(
    TrainingContext& main_context,
    ThreadSafeQueue<Batch*>& empty_queue,
    const vector<vector<Index>>& batches,
    const FeatureSelection& features,
    TrainingSession& training_session,
    OptimizerData& optimizer_data)
{
    if (batches.empty()) return {};
    static const bool profile_this = env_flag_enabled("OPENNN_PROFILE");
    TrainingEpochContext context(*this, main_context, empty_queue, batches, features,
                                 training_session, optimizer_data, profile_this);
    return context.run();
}

Loss::EvaluationResult Optimizer::evaluate_epoch(
    ForwardPropagation& forward_propagation,
    ThreadSafeQueue<Batch*>& empty_queue,
    const vector<vector<Index>>& batches,
    const FeatureSelection& features,
    TrainingSession& training_session)
{
    Loss::EvaluationResult epoch_result;

    Network* network = loss->get_network();
    if(batches.empty()) return epoch_result;

    const EpochBatches epoch_batches(batches, forward_propagation.batch_size);
    const Index batches_number = epoch_batches.number();

    const bool tracks_accuracy = loss->get_error() == Loss::Error::CrossEntropy3d;
    const bool on_gpu = network->is_gpu();

    const auto evaluate_tail = [&]
    {
        Loss::EvaluationResult result;
        if(!epoch_batches.has_tail()) return result;

        const vector<Index>& sample_indices = epoch_batches.tail();
        const Index tail_size = Index(sample_indices.size());

        auto& tail = training_session.validation_tail;
        if(!tail.forward || tail.size != tail_size || tail.validation_forward != &forward_propagation)
        {
            tail.batch = make_unique<Batch>(tail_size, loss->get_dataset(), network->get_config());
            tail.forward = make_unique<ForwardPropagation>();
            tail.forward->set(tail_size,
                              network,
                              &forward_propagation.arena,
                              ForwardPropagationMode::Inference,
                              loss_inference_policy(*loss),
                              forward_propagation.get_execution_start_layer() != 0);
            tail.validation_forward = &forward_propagation;
            tail.size = tail_size;
        }

        Batch& batch = *tail.batch;
        batch.fill(sample_indices, features, FillMode::Validation);

        if(on_gpu)
        {
            prefetch_batch(batch);
            batch.wait_h2d_on_compute_stream();
        }

        network->forward_propagate(batch.get_inputs(),
                                          *tail.forward,
                                          ForwardPropagationMode::Inference);
        result = loss->calculate_error(batch, *tail.forward);

        if(on_gpu)
            device::synchronize(device::get_compute_stream());

        return result;
    };

    const auto finalize_metrics = [&](Loss::EvaluationResult result)
    {
        result = average_epoch_metrics(result, batches_number, tracks_accuracy);
        if (epoch_batches.has_tail())
            EpochBatches::merge_tail(result, evaluate_tail(),
                                     batches_number * forward_propagation.batch_size,
                                     Index(epoch_batches.tail().size()), tracks_accuracy);
        return result;
    };

    if(!on_gpu)
    {
        Batch* batch = nullptr;
        throw_if(!empty_queue.wait_pop(batch) || !batch,
                 "Optimizer::evaluate_epoch: batch queue did not provide a batch.");

        for(Index iteration = 0; iteration < batches_number; ++iteration)
        {
            batch->fill(epoch_batches.batches()[size_t(iteration)], features, FillMode::Validation);

            network->forward_propagate(batch->get_inputs(),
                                              forward_propagation,
                                              ForwardPropagationMode::Inference);

            const Loss::EvaluationResult result =
                loss->calculate_error(*batch, forward_propagation);

            epoch_result.error += result.error;

            if(tracks_accuracy)
                epoch_result.accuracy += result.accuracy;
        }

        empty_queue.push(batch);

        return finalize_metrics(epoch_result);
    }

    const bool use_device_metrics = loss->supports_device_epoch_metrics();

    DeviceEpochMetricSums device_metrics(training_session.device_metrics);

    if(use_device_metrics)
        device_metrics.reset();

    // At the training batch size, validation uploads into the training device
    // slots; smaller batches come from their own pool and upload into themselves.
    Batch* const fixed_batch = training_session.fixed_batch();

    EpochLoopContext context{
        &empty_queue,
        &epoch_batches.batches(),
        &features,
        FillMode::Validation,
        true,
        network->has_recurrent_layers(),
        &training_session,
        fixed_batch && fixed_batch->batch_size == forward_propagation.batch_size ? fixed_batch : nullptr,
        nullptr,
        {}
    };

    context.step = [&](Batch& batch, Loss::EvaluationResult& result)
    {
        network->forward_propagate(batch.get_inputs(),
                                          forward_propagation,
                                          ForwardPropagationMode::Inference);

        if(use_device_metrics)
        {
            throw_if(!loss->calculate_error_device_metrics(
                        batch,
                        forward_propagation,
                        device_metrics.error_sum(),
                        tracks_accuracy ? device_metrics.accuracy_sum() : nullptr),
                    "Device epoch metrics unexpectedly unsupported for this loss.");

            return;        
        }

        const Loss::EvaluationResult evaluation =
            loss->calculate_error(batch, forward_propagation);

        result.error += evaluation.error;

        if(tracks_accuracy)
            result.accuracy += evaluation.accuracy;
    };

    if(batches_number > 0)
        epoch_result = run_epoch_loop(context);

    if(use_device_metrics)
        epoch_result = device_metrics.read();

    return finalize_metrics(epoch_result);
}

unique_ptr<Optimizer> create_optimizer(const string& name)
{
    if (name == "Adam") return make_unique<Adam>();
    if (name == "LevenbergMarquardt") return make_unique<LevenbergMarquardt>();
    if (name == "QuasiNewton") return make_unique<QuasiNewton>();
    if (name == "SGD") return make_unique<SGD>();

    throw runtime_error(format("Component not found: {}", name));
}

}
