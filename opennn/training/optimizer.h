// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include <array>
#include <chrono>
#include <functional>
#include "opennn/dataset/batch.h"
#include "opennn/core/device_backend.h"
#include "opennn/network/forward_propagation.h"
#include "opennn/core/json.h"
#include "opennn/core/log.h"
#include "opennn/training/loss.h"
#include "opennn/training/training_context.h"
#include "opennn/core/tensor_types.h"
#include "opennn/training/training_result.h"

namespace opennn
{

inline constexpr float GRADIENT_NORM_EPS = 1e-6f;

class Network;
class Buffer;
struct BackPropagation;

struct OptimizerData
{
    void set(const vector<Shape>&, Device device = Device::CPU);
    void set(const vector<Shape>&, const vector<Type>& slot_types, Device device = Device::CPU);

    // Graph state belongs to this training run, including steps outside replay.
    float* device_scalars(size_t slot, Index count) const
    {
        if (slot >= views.size()) return nullptr;
        const auto& view = views[slot];
        return view.is_cuda() && view.size() >= count ? view.as<float>() : nullptr;
    }

    Buffer data;
    vector<TensorView> views;
};

class Optimizer
{
public:

    explicit Optimizer(Loss* = nullptr);
    virtual ~Optimizer();

    using StoppingCondition = opennn::StoppingCondition;

    const Loss* get_loss() const noexcept { return loss; }

    bool get_display() const noexcept { return display; }

    void set(Loss* new_loss) { loss = new_loss; }

    virtual void set_display(bool new_display) { display = new_display; }

    void set_display_period(const Index new_display_period)
    {
        throw_if(new_display_period <= 0, "Optimizer::set_display_period: period must be positive.");
        display_period = new_display_period;
    }

    void set_cuda_graph(bool enabled) { use_cuda_graph = enabled; }

    bool get_cuda_graph_capture_failed() const noexcept { return cuda_graph_capture_failed; }

    void set_shuffle(bool enabled) { shuffle_samples = enabled; }

    // When launched with several processes, split each batch across their GPUs.
    // Disable this to train an independent model in each process.
    void set_data_parallel(bool enabled) noexcept { data_parallel = enabled; }
    bool get_data_parallel() const noexcept { return data_parallel; }

    // Eager CUDA slots, including the batch in use; graph slots are independent.
    void set_device_batch_pool_size(int size) { device_batch_pool_size = max(1, size); }

    void set_maximum_epochs(const Index new_maximum_epochs) { maximum_epochs = new_maximum_epochs; }
    Index get_maximum_epochs() const noexcept { return maximum_epochs; }
    void set_maximum_time(const float new_maximum_time) { maximum_time = new_maximum_time; }

    void set_loss_goal(const float new_loss_goal) { training_loss_goal = new_loss_goal; }
    // 0 disables early stopping.
    void set_maximum_validation_failures(const Index new_maximum_validation_failures) { maximum_validation_failures = new_maximum_validation_failures; }
    void set_validation_period(const Index n)
    {
        throw_if(n <= 0, "Optimizer::set_validation_period: period must be positive.");
        validation_period = n;
    }

    void set_restore_best(bool enabled) { restore_best = enabled; }

    // Off: keep the network's scaling descriptives instead of refitting them to the training samples.
    void set_refit_scaling(bool enabled) noexcept { refit_scaling = enabled; }

    void set_gradient_clip_norm(const float new_clip) { gradient_clip_norm = new_clip; }

    void set_joint_gradient_arena(bool enabled) noexcept
    {
        joint_gradient_arena = enabled;
    }

    Index get_batch_size() const noexcept { return batch_size; }
    void set_batch_size(const Index new_batch_size) { batch_size = new_batch_size; }

    virtual void configure_for_task(NetworkTask);

    virtual TrainingResult train();

    Index get_maximum_batch_size() const;

    const string& get_name() const noexcept { return name; }

    virtual void from_JSON(const Json&);

    virtual void to_JSON(Json&) const;

    void save(const filesystem::path&) const;
    void load(const filesystem::path&);

    // A callback's set_parameters() or set_states() reaches the next step, also
    // in CUDA-graph training. A write through the network's handles alone, or
    // through a layer's own views followed by the network's
    // mark_parameters_changed() or mark_states_changed(), reaches the
    // convolutions frozen ahead of the first trainable layer only at the next
    // pass of a propagation no TrainingContext set, such as the next
    // validation, or at the next run, such as the next train()
    // (ForwardPropagation::cache_holds).
    function<void(Index, float, float, Network*)> post_epoch_callback;
    function<void(Network*)> post_batch_callback;
    function<void(Index, float)> post_best_callback;

protected:

    enum class UpdateMode { Standard, Capturable };

    void set_names();
    void prepare_training_artifacts();
    static InferenceShapePolicy loss_inference_policy(const Loss&);

    // Training always runs at least one epoch, even when the limit is zero.
    Index get_epoch_budget() const noexcept { return max<Index>(maximum_epochs, 1); }

    struct BestModelSnapshot
    {
        float validation_error = MAX;
        Index epoch = -1;
        Index failures = 0;
        VectorR parameters, states;
    };

    struct EpochReport
    {
        chrono::steady_clock::time_point start = chrono::steady_clock::now();
        float seconds = 0.0f;
        Loss::EvaluationResult training, validation;
        float loss = 0.0f;
        BestModelSnapshot best;
        double validation_seconds = 0.0;
        bool full_batch = false;
        float minimum_loss_decrease = -MAX;
        string_view progress_label;
        float progress_value = 0.0f;
    };

    void record_validation(TrainingResult&, Index, EpochReport&);
    void finish_training(TrainingResult&, const BestModelSnapshot&) const;

    void write_common_json(Json&) const;
    void read_common_json(const Json*);

    static void copy_model_to_host_async(const Network&, float* parameters, float* states, DeviceStream);
    void setup_device_training();
    void teardown_device_training();

    static void clip_gradient_norm(BackPropagation&, float);

    float* prepare_update(BackPropagation&, const OptimizerData&, UpdateMode, size_t slot, Index count) const;

    // Gradients may live in a joint arena. Only parameters and optimizer state
    // use parameter_offset. Each kernel receives an already offset parameter span.
    template<Device device>
    void update_slices(BackPropagation& backward, const auto& update) const
    {
        Network* network = loss->get_network();
        float* parameters = network->get_parameters_data();
        const auto& slices = backward.get_gradient_slices();
        bfloat16* mirror = device == Device::CUDA ? network->get_parameters_bf16_mirror_data() : nullptr;

        for (size_t i = 0; i < slices.size(); ++i)
        {
            const auto& [values, offset] = slices[i];
            if constexpr (device == Device::CUDA)
                update(values.size(), offset, parameters + offset, values.as<float>(),
                       mirror ? mirror + offset : nullptr, backward.get_update_padding(i));
            else
                update(values.size(), offset, parameters + offset, values.as<float>());
        }
    }

    bool should_display(Index epoch) const noexcept { return display && epoch % display_period == 0; }

    void display_epoch_results(Index, const EpochReport&, bool has_validation, bool fresh) const;

    // The largest batch whose training memory fits in available_bytes, as
    // get_maximum_batch_size counts it. Needs the loss, dataset and network.
    Index fit_batch_size(Index available_bytes, Index processes = 1) const;

    static constexpr int graph_pipelines = 2;
    static constexpr Index graph_group_size(Index batch) { return batch <= 64 ? 1 : 2; }

    int get_batch_pool_size(const Network&) const;

    struct FullBatchContext
    {
        unique_ptr<Batch> training_batch;
        unique_ptr<Batch> validation_batch;
        ForwardPropagation forward;
        optional<ForwardPropagation> validation;
    };

    void prepare_full_batch_training(FullBatchContext&, const char* banner);

    TrainingResult train_full_batch(FullBatchContext& context, EpochReport& report,
                                    const auto& train, const auto& validation_error)
    {
        TrainingResult results(get_epoch_budget());
        Network* network = loss->get_network();
        const auto validate = [&]
        {
            network->forward_propagate(context.validation_batch->get_inputs(), *context.validation,
                                       ForwardPropagationMode::Inference);
            return Loss::EvaluationResult{validation_error(*context.validation_batch, *context.validation)};
        };
        report.full_batch = true;
        run_epochs(results, report, context.validation.has_value(), train, validate);
        finish_training(results, report.best);
        return results;
    }

    // train returns the error for the history and stopping criteria. QuasiNewton
    // records the pre-step error and reports the point accepted by its line search.
    void run_epochs(TrainingResult& results, EpochReport& report,
                    bool has_validation, const auto& train, const auto& validate)
    {
        Network* network = loss->get_network();
        // Downloading epoch metrics already waits for the last update. Host metrics may precede it.
        const bool wait_for_updates = network->is_gpu() && !loss->supports_device_epoch_metrics();
        const Index epochs = results.get_epochs_number();
        for (Index epoch = 0; epoch < epochs; ++epoch)
        {
            if (should_display(epoch)) logging::info() << "Epoch: " << epoch << "\n";

            results.training_error_history(epoch) = train(epoch, report);
            // Graph replay writes weights and statistics without running host code.
            network->mark_parameters_changed();
            network->mark_states_changed();

            const bool fresh = has_validation && (report.full_batch || epoch % validation_period == 0);
            if (fresh)
            {
                if (wait_for_updates) device::synchronize(device::get_compute_stream());
                const auto before = chrono::steady_clock::now();
                report.validation = validate();
                record_validation(results, epoch, report);
                report.validation_seconds += chrono::duration<double>(chrono::steady_clock::now() - before).count();
            }

            if (finish_epoch(results, epoch, report, has_validation, fresh)) break;
        }
    }

    virtual string get_display_name() const { return name; }
    virtual void setup_optimizer_data(OptimizerData&, Index, Device) {}
    virtual void update_parameters(BackPropagation&, OptimizerData&,
                                   UpdateMode = UpdateMode::Standard)
    { 
        throw runtime_error("train() requires a mini-batch optimizer (SGD or Adam)."); 
    }

    virtual bool supports_cuda_graph() const noexcept { return false; }

    bool network_has_active_dropout() const;

    bool can_use_cuda_graph() const
    {
        return use_cuda_graph
            && supports_cuda_graph()
            && device::is_cuda_build()
            && loss
            && loss->supports_device_epoch_metrics()
            && !network_has_active_dropout();
    }
    virtual void on_epoch_begin(Index, OptimizerData&) {}

    bool uses_joint_gradient_arena() const noexcept;

    Loss* loss = nullptr;

    float training_loss_goal = 0.0f;

    Index maximum_validation_failures = numeric_limits<Index>::max();
    Index validation_period = 1;

    float gradient_clip_norm = 0.0f;

    bool joint_gradient_arena = false;

    // Opt in only if the CUDA update masks the gaps in each gradient slice.
    bool supports_gradient_padding = false;

    bool restore_best = true;

    bool refit_scaling = true;

    Index maximum_epochs = 10000;

    Index batch_size = 0;

    float maximum_time = 360000.0f;

    Index display_period = 10;

    bool display = true;

    bool shuffle_samples = true;

    bool data_parallel = true;
    bool data_parallel_run = false;
    unsigned data_parallel_seed = 0;

    int device_batch_pool_size = 3;

    // Workers prepare batches concurrently: two, unless OPENNN_BATCH_WORKERS
    // says otherwise. The automatic host pool leaves room for transfer as well
    // as preparation; its capacity is not a worker count.
    static const int workers_number;

    bool use_cuda_graph = false;
    bool cuda_graph_capture_failed = false;

    string name;

private:

    struct BatchGraph;
    struct TrainingEpochContext;

    Index begin_data_parallel_run(bool on_gpu);
    void prepare_data_parallel_run(Network&, BackPropagation&);
    void attach_gradient_buckets(BackPropagation&) const;
    static void average_gradient(BackPropagation&);

    bool finish_epoch(TrainingResult&, Index, EpochReport&, bool has_validation, bool fresh);
};

unique_ptr<Optimizer> create_optimizer(const string& name);

}
