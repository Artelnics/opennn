// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include <array>
#include <functional>
#include "opennn/dataset/batch.h"
#include "opennn/core/device_backend.h"
#include "opennn/network/forward_propagation.h"
#include "opennn/core/json.h"
#include "opennn/training/loss.h"
#include "opennn/training/training_context.h"
#include "opennn/core/tensor_types.h"
#include "opennn/core/thread_safe_queue.h"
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

    // In a data-parallel launch (opennn/core/distributed.h) train() gives each
    // process an equal share of every batch and averages their gradients, so
    // all of them keep the same parameters. Off, each process trains on its own.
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

    function<void(Index, float, float, Network*)> post_epoch_callback;
    function<void(Network*)> post_batch_callback;
    function<void(Index, float)> post_best_callback;

protected:

    enum class UpdateMode { Standard, Capturable };

    struct TrainingSession
    {
        static constexpr int group_size = 8;
        static constexpr int slots_count = 2 * group_size;
        static constexpr int pipelines_count = 2;
        static constexpr int prefetch_slots_count = 3;

        struct GraphPipeline
        {
            array<unique_ptr<Batch>, group_size> slots;
            device::GraphExecHandle exec;
            device::CudaEvent fork_event;
            array<device::CudaEvent, group_size> copy_done_events;
        };

        Batch* fixed_batch() const { return pipelines[0].slots[0].get(); }

        Batch* eager_batch(Index iteration) const
        {
            const size_t slot = size_t(iteration) % (transfer_batches.size() + 1);
            return slot == 0 ? fixed_batch() : transfer_batches[slot - 1].get();
        }

        void prepare_eager_batches(Index, Dataset&, const EffectiveConfig&, int);

        bool has_graph_batches() const
        {
            return pipelines[0].slots[1] || pipelines[1].slots[0];
        }

        void disable_cuda_graph_capture()
        {
            for (GraphPipeline& pipeline : pipelines)
                pipeline.exec.reset();
            cuda_graph_capture_allowed = false;
        }

        struct TailContext
        {
            unique_ptr<Batch> batch;
            unique_ptr<TrainingContext> context;
            device::GraphExecHandle exec;
            Index size = 0;
            bool capture_failed = false;
        };

        // The validation tail keeps its batch and an inference propagation that
        // aliases the validation arena, so later epochs allocate nothing.
        struct ValidationTail
        {
            unique_ptr<Batch> batch;
            unique_ptr<ForwardPropagation> forward;
            const ForwardPropagation* validation_forward = nullptr;
            Index size = 0;
        };

        array<GraphPipeline, pipelines_count> pipelines;
        vector<unique_ptr<Batch>> transfer_batches;
        TailContext tail;
        ValidationTail validation_tail;
        Buffer device_metrics{Device::CUDA};
        array<device::CudaEvent, 4> throttle_events;
        size_t throttle_cursor = 0;
        bool cuda_graph_capture_allowed = false;
        // How graph slots get their data, decided once when they are allocated:
        // gathered on the device from a resident dataset, or staged from host.
        bool resident_gather = false;
        bool staged_h2d = false;
    };

    void set_names();
    void prepare_training_artifacts();

    // Training always runs at least one epoch, even when the limit is zero.
    Index get_epoch_budget() const noexcept { return max<Index>(maximum_epochs, 1); }

    struct EpochReport
    {
        Index completed_epochs = 0;
        float seconds = 0.0f;
        float training_error = 0.0f;
        float loss = 0.0f;
        optional<float> loss_decrease;
        Index validation_failures = 0;
    };

    optional<StoppingCondition> find_stopping_condition(const EpochReport&,
                                                        float minimum_loss_decrease = -MAX) const;

    void close_training_result(TrainingResult&, const EpochReport&, bool has_validation) const;

    struct BestModelSnapshot
    {
        float validation_error = MAX;
        Index epoch = -1;
        vector<float> parameters;
        vector<float> states;
    };

    void update_best_parameters(Network*,
                                float,
                                Index,
                                Index&,
                                BestModelSnapshot&);

    void restore_best_parameters(Network*,
                                 TrainingResult&,
                                 const BestModelSnapshot&);

    void write_common_json(Json&) const;
    void read_common_json(const Json*);

    void setup_device_training();
    void teardown_device_training();

    void warmup_device_training(TrainingContext&,
                                ThreadSafeQueue<Batch*>&,
                                const vector<vector<Index>>&,
                                const FeatureSelection&,
                                TrainingSession&,
                                OptimizerData&,
                                ForwardPropagation* validation_forward_propagation = nullptr,
                                ThreadSafeQueue<Batch*>* validation_empty_queue = nullptr,
                                const vector<vector<Index>>* validation_batches = nullptr);

    void prefetch_batch(Batch&);

    void sync_device(bool on_gpu, bool has_recurrent_layers, TrainingSession&);

    static void clip_gradient_norm(BackPropagation&, float);

    // The batches of one train() call: the global training batch, this
    // process's share of it, and the validation batch.
    struct BatchSizes
    {
        Index training = 0;
        Index local = 0;
        Index validation = 0;
    };

    BatchSizes plan_batch_sizes(Index processes, Index training_samples, Index validation_samples) const;

    // Data-parallel steps; each does nothing unless train() runs data parallel.
    Index begin_data_parallel_run(bool on_gpu);
    void prepare_data_parallel_run(Network&, BackPropagation&);
    unsigned next_shuffle_seed(Index epoch) const;
    void average_training_evaluation(Loss::EvaluationResult&, BackPropagation&) const;
    void keep_training_shard(vector<vector<Index>>&) const;
    optional<unsigned> training_shuffle_seed(Index epoch) const;
    void average_gradient(BackPropagation&) const;
    void attach_gradient_buckets(BackPropagation&) const;
    Index smallest_across_processes(Index) const;
    bool all_processes_agree(bool) const;
    void average_evaluation(Loss::EvaluationResult&, bool samples_split) const;
    optional<StoppingCondition> agree_on_stopping(optional<StoppingCondition>) const;

    bool should_display(Index epoch) const noexcept { return display && epoch % display_period == 0; }

    void display_epoch_results(Index epoch, float training_error, float training_accuracy,
                               float validation_error, float validation_accuracy,
                               bool has_validation, bool validation_fresh, bool is_token_cross_entropy,
                               float elapsed_time) const;

    void setup_batch_pools(BatchPools& pools,
                           Dataset& dataset,
                           Network& network,
                           const FeatureSelection& features,
                           Index training_batch_size,
                           Index validation_batch_size,
                           bool has_validation,
                           TrainingSession& training_session);

    // The largest batch whose training memory fits in available_bytes, as
    // get_maximum_batch_size counts it. Needs the loss, dataset and network.
    Index fit_batch_size(Index available_bytes) const;

    struct WorkerProfileCounters;
    struct GraphEpochContext;
    struct TrainingEpochContext;

    unique_ptr<BatchPrefetchSession> start_batch_prefetch(
        ThreadSafeQueue<Batch*>&,
        const vector<vector<Index>>&,
        const FeatureSelection&,
        FillMode,
        WorkerProfileCounters* profile_counters = nullptr);

    int get_batch_pool_size(const Network&) const;

    struct EpochLoopContext;
    Loss::EvaluationResult run_epoch_loop(EpochLoopContext&);

    struct FullBatchContext
    {
        Network* network = nullptr;
        Index training_samples_number = 0;
        Index validation_samples_number = 0;
        unique_ptr<Batch> training_batch;
        unique_ptr<Batch> validation_batch;
        unique_ptr<ForwardPropagation> training_forward_propagation;
        unique_ptr<ForwardPropagation> validation_forward_propagation;
    };

    struct FullBatchStep
    {
        float training_error = 0.0f;
        float displayed_error = 0.0f;
        float loss = 0.0f;
    };

    struct FullBatchHooks
    {
        function<void()> setup_state;
        function<FullBatchStep()> train_step;
        function<float()> validation_error;
        function<void()> display_extra;
        function<void()> post_step;
        float minimum_loss_decrease = -MAX;
    };

    void prepare_full_batch_training(FullBatchContext&, const char* banner);
    TrainingResult train_full_batch(FullBatchContext&, const FullBatchHooks&);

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

    Loss::EvaluationResult run_graph_epoch(TrainingSession&,
                                           OptimizerData&,
                                           ForwardPropagation&,
                                           BackPropagation&,
                                           ThreadSafeQueue<Batch*>&,
                                           const vector<vector<Index>>&,
                                           const FeatureSelection&);

    Loss::EvaluationResult train_epoch(TrainingContext&,
                                       ThreadSafeQueue<Batch*>&,
                                       const vector<vector<Index>>&,
                                       const FeatureSelection&,
                                       TrainingSession&,
                                       OptimizerData&);

    Loss::EvaluationResult evaluate_epoch(ForwardPropagation&,
                                          ThreadSafeQueue<Batch*>&,
                                          const vector<vector<Index>>&,
                                          const FeatureSelection&,
                                          TrainingSession&);

    Loss* loss = nullptr;

    float training_loss_goal = 0.0f;

    Index maximum_validation_failures = numeric_limits<Index>::max();
    Index validation_period = 1;

    float gradient_clip_norm = 0.0f;

    bool joint_gradient_arena = false;

    bool restore_best = true;

    bool refit_scaling = true;

    Index maximum_epochs = 10000;

    Index batch_size = 0;

    float maximum_time = 360000.0f;

    Index display_period = 10;

    bool display = true;

    bool shuffle_samples = true;

    bool data_parallel = true;

    // Set while train() runs data parallel, with the shuffle seed every process shares.
    bool data_parallel_run = false;
    unsigned data_parallel_seed = 0;

    int device_batch_pool_size = TrainingSession::prefetch_slots_count;

    // Workers prepare batches concurrently: two, unless OPENNN_BATCH_WORKERS
    // says otherwise. The automatic host pool leaves room for transfer as well
    // as preparation; its capacity is not a worker count.
    static const int workers_number;

    bool use_cuda_graph = false;
    bool cuda_graph_capture_failed = false;

    string name;
};

unique_ptr<Optimizer> create_optimizer(const string& name);

}
