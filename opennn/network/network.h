// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <unordered_map>

#include "opennn/core/configuration.h"
#include "opennn/core/tensor_types.h"
#include "opennn/core/variable.h"
#include "opennn/network/layers/layer.h"

namespace opennn
{

class Network;
class TextTokenizer;

namespace detail
{
class ParameterStore
{
public:
    enum class State { Host, DeviceMaster, DeviceMasterWithMirror, DeviceCompact };

    State state() const noexcept
    {
        if(master.get_device() != Device::CUDA) return State::Host;
        if(!master.owns_memory()) return State::DeviceCompact;
        return bf16.empty() && int8.empty()
            ? State::DeviceMaster : State::DeviceMasterWithMirror;
    }

    bool low_precision_ready(Type type) const noexcept
    {
        if(type == Type::BF16) return !bf16.empty();
        if(type == Type::INT8) return !int8.empty();
        return true;
    }

    void clear_derived()
    {
        bf16.resize_bytes(0, Device::CUDA);
        fp32_inference.resize_bytes(0, Device::CUDA);
        int8.resize_bytes(0, Device::CUDA);
        bf16_compact = false;
    }

    void validate(Type type) const
    {
        throw_if(type == Type::BF16 && bf16_compact && bf16.empty(),
                 "ParameterStore: compact BF16 layout has no BF16 storage.");
        throw_if(state() == State::DeviceCompact
                 && bf16.empty() && fp32_inference.empty() && int8.empty(),
                 "ParameterStore: compact master view has no owning storage.");
        throw_if(type == Type::BF16 && !int8.empty(),
                 "ParameterStore: BF16 precision cannot own INT8 storage.");
    }

private:
    Buffer master;
    Buffer bf16{Device::CUDA};
    Buffer fp32_inference{Device::CUDA};
    Buffer int8{Device::CUDA};
    bool bf16_compact = false;

    friend class ::opennn::Network;
};
}

enum class NetworkTask
{
    Generic,
    Approximation,
    Classification,
    Forecasting,
    AnomalyDetection,
    ImageClassification,
    ObjectDetection,
    TextClassification,
    LanguageModeling
};

class Network
{
    friend class Layer;
    static constexpr Index UNKNOWN_LAYER = -2; // -1 means no trainable layer.
    mutable std::atomic<Index> first_trainable{UNKNOWN_LAYER};
    mutable std::atomic<Index> last_trainable{-1};
    mutable std::atomic_bool parameter_layout_dirty{true};
    uint64_t trainability_version = 0;

    void invalidate_trainability() noexcept;
    void invalidate_parameter_layout() noexcept;

public:

    struct HostAccess
    {
        explicit HostAccess(Network& n)
            : HostAccess(n, n.get_parameters_device() == Device::CUDA,
                         &Network::copy_parameters_host, &Network::copy_parameters_device) {}

        static HostAccess for_states(Network& n)
        {
            return HostAccess(n, n.states.get_device() == Device::CUDA,
                              &Network::copy_states_host, &Network::copy_states_device);
        }

        ~HostAccess()
        {
            if (!was_on_device) return;
            try { (network.*restore)(); } catch (...) {}
        }

        HostAccess(const HostAccess&) = delete;
        HostAccess& operator=(const HostAccess&) = delete;

        Network& network;
        const bool was_on_device;

    private:
        using Transfer = void (Network::*)();
        HostAccess(Network& n, bool on_device, Transfer acquire, Transfer release)
            : network(n), was_on_device(on_device), restore(release)
        {
            if (was_on_device) (network.*acquire)();
        }

        Transfer restore;
    };

    using HostParametersGuard = HostAccess;

    Network();

    virtual ~Network() = default;

    Network(const filesystem::path&);

    NetworkTask get_task() const noexcept { return task; }
    void set_task(NetworkTask new_task) noexcept { task = new_task; }

    Index add_layer(unique_ptr<Layer>,
                    const vector<Index>& = {});

    const EffectiveConfig& get_config() const noexcept { return config; }
    Device get_device() const noexcept { return config.device; }
    bool is_gpu() const noexcept { return config.device == Device::CUDA; }
    Type get_training_type()  const noexcept { return config.training_type; }
    const PrecisionPlan& get_precision() const noexcept { return precision; }
    Type get_activation_type() const noexcept { return precision.activations; }

    // Whether external input `source` (-1 the first, as in get_source_layers)
    // may reach the layers in BF16: the network computes in BF16 on CUDA and
    // no layer that reads that input takes exact values, as an Embedding takes
    // token ids, also through layers that pass it on as a view, as a Flatten
    // does, or through a Scaling, which None scalers make one. compile()
    // decides it once for every input, whatever scalers are set after it.
    bool accepts_bf16_input(Index source) const;

    // The configuration for the batches whose primary input is external input
    // `input_source`, as Dataset::get_input_source_index numbers it: the
    // network's, but FP32 unless accepts_bf16_input(input_source). Batch::set
    // then stores BF16 inputs only if the dataset supports them as well.
    EffectiveConfig get_batch_config(Index input_source) const;

    void set_training_activation_recomputation(bool enabled) noexcept
    {
        training_activation_recomputation = enabled;
    }
    bool get_training_activation_recomputation() const noexcept
    {
        return training_activation_recomputation;
    }

    void warn_if_stale_configuration() const;

    vector<vector<TensorSpec>> get_parameter_specs() const
    {
        return collect_layer_specs([](const Layer& layer) { return layer.get_parameter_specs(); });
    }

    // Floats in the parameter buffer.
    struct ParameterRange
    {
        Index offset = 0;
        Index size = 0;
    };

    // Merged ranges in the aligned FP32 parameter buffer.
    vector<ParameterRange> get_parameter_ranges(const function<bool(Index)>& selected) const;

    vector<vector<TensorSpec>> get_state_specs() const
    {
        return collect_layer_specs([](const Layer& layer) { return layer.get_state_specs(); });
    }

    vector<vector<TensorSpec>> get_forward_specs(Index batch_size) const
    {
        auto specs = collect_layer_specs([batch_size](const Layer& layer) { return layer.get_forward_specs(batch_size); });
        if (!is_gpu()) force_specs_to_fp32(specs);
        return specs;
    }

    // Empty for every layer outside the trainable range.
    vector<vector<TensorSpec>> get_backward_specs(Index batch_size) const;

    Index get_states_size() const     { return get_aligned_size(get_state_specs()); }

    void compile();
    void compile(Device device);

    void set_attention_sdpa_auto(bool);
    void set_attention_sdpa_min_sequence_length(Index);
    bool has(const string&) const;
    bool has(LayerType) const;
    bool has_recurrent_layers() const;

    bool is_empty() const noexcept { return layers.empty(); }

    // Anything derived from the parameters -- a packed cuDNN weight space, a
    // batch-norm fold, a quantized copy -- has to know when they change. There
    // is no way to observe that passively, because callers write straight
    // through the mutable handles below, so handing one out counts as a change.
    // That over-counts the few readers that take a mutable handle and only read,
    // which costs those callers a recompute and cannot make a cache stale. The
    // reverse policy, trusting writers to announce themselves, is one missed
    // call site away from silently wrong weights.
    // A handle retained across an execution has already consumed that one
    // invalidation; call mark_parameters_changed() before executing after any
    // later writes through the retained handle.
    //
    // Cache holders should store the version they were built at and compare, not
    // assume any particular increment.
    //
    // A training run (Optimizer::train, or a TrainingContext) is the exception.
    // Its steps move the versions without writing the convolutions frozen ahead
    // of its first trainable layer, so those serve all its steps with a fold of
    // their batch normalization made since the run began. set_parameters(),
    // set_states() and the loaders invalidate that fold, so the next step folds
    // what they wrote, in CUDA-graph training too. A write during the run
    // through these handles alone, or through a layer's own views followed by
    // mark_parameters_changed() or mark_states_changed(), is folded only by the
    // next pass of a propagation no TrainingContext set, such as the epoch's
    // validation, or by the next run (ForwardPropagation::cache_holds).
    uint64_t get_parameters_version() const noexcept { return parameters_version; }

    void mark_parameters_changed() noexcept { ++parameters_version; }

    // The states, such as the batch normalization statistics, have a version of
    // their own on the same terms, which relinks and training passes also move,
    // so that writing them leaves the caches of the parameters as they are.
    // Writes through a layer's own views of its weights or statistics are not
    // seen either: mark the version they changed before the next pass.
    uint64_t get_states_version() const noexcept { return states_version; }

    void mark_states_changed() noexcept { ++states_version; }

    float* get_parameters_data() { mark_parameters_changed(); return parameter_store.master.as<float>(); }
    const float* get_parameters_data() const { return parameter_store.master.as<float>(); }
    VectorMap get_parameters_map() &
    {
        mark_parameters_changed();
        return parameter_store.master.as_vector();
    }
    ConstVectorMap get_parameters_map() const &
    {
        return parameter_store.master.as_vector();
    }
    Index get_parameters_buffer_size() const noexcept { return parameter_store.master.size_in_floats(); }
    Device get_parameters_device() const noexcept { return parameter_store.master.get_device(); }
    float* get_states_data() { mark_states_changed(); return states.as<float>(); }
    const float* get_states_data() const { return states.as<float>(); }
    Index get_states_buffer_size() const noexcept { return states.size_in_floats(); }

    const vector<Variable>& get_input_variables() const noexcept { return input_variables; }
    vector<string> get_input_feature_names() const { return get_variable_feature_names(input_variables); }

    const vector<Variable>& get_output_variables() const noexcept { return output_variables; }
    vector<string> get_output_feature_names() const { return get_variable_feature_names(output_variables); }

    const vector<unique_ptr<Layer>>& get_layers() const noexcept { return layers; }
    const unique_ptr<Layer>& get_layer(const Index layer_index) const { return layers[layer_index]; }
    const unique_ptr<Layer>& get_layer(const string&) const;

    Index get_layer_index(const string&) const;

    const vector<vector<Index>>& get_source_layers() const noexcept { return source_layers; }
    // For each layer, the (consumer, input) pairs that read its output directly,
    // by consumer and input.
    const vector<vector<pair<size_t, size_t>>>& get_consumer_edges() const noexcept { return consumer_edges; }

    Layer* get_first(const string&);
    Layer* get_first(LayerType);
    const Layer* get_first(const string&) const;
    const Layer* get_first(LayerType) const;

    void set_input_variables(const vector<Variable>& new_input_variables) { input_variables = new_input_variables; }
    void set_output_variables(const vector<Variable>& new_output_variables) { output_variables = new_output_variables; }

    void set_input_names(const vector<string>&);
    void set_output_names(const vector<string>&);

    void set_input_shape(const Shape&);

    // Drops the layers, the variables and the parameter and state storage.
    void clear();
    // Takes src's layers, variables, parameter and state storage and compiled
    // configuration, so it runs without another compile(); src is left empty.
    void steal_from(Network& src);

    Index get_layers_number() const noexcept { return ssize(layers); }
    Index get_layers_number(const string&) const;
    Index get_layers_number(LayerType) const;

    pair<Index, Index> get_trainable_range() const;
    Index get_first_trainable_layer_index() const { return get_trainable_range().first; }
    Index get_last_trainable_layer_index() const { return get_trainable_range().second; }

    Index get_inputs_number() const { return get_input_shape().size(); }
    Index get_outputs_number() const { return get_output_shape().size(); }

    Shape get_input_shape() const;
    Shape get_output_shape() const;

    ActivationFunction get_output_activation() const;
    Index get_parameters_number() const;

    void set_parameters(const VectorR&);
    void set_states(const VectorR&);
    void set_parameters_random() { initialize_parameters(&Layer::set_parameters_random); }
    void set_parameters_glorot() { initialize_parameters(&Layer::set_parameters_glorot); }
    void set_parameters_pytorch() { initialize_parameters(&Layer::set_parameters_pytorch); }
    void link_parameters();

    using ParameterStorage = detail::ParameterStore::State;
    ParameterStorage get_parameter_storage() const noexcept { return parameter_store.state(); }

    bool fp32_master_released() const noexcept
    {
        return get_parameter_storage() == ParameterStorage::DeviceCompact;
    }

    // Whether the derived storage this precision needs has been built yet. A
    // separate question from where the master lives: FP32 needs nothing derived,
    // so it is always ready.
    bool low_precision_storage_ready() const noexcept
    {
        return parameter_store.low_precision_ready(config.training_type);
    }

    void link_states();
    void link_states(Device);

    // Both forms use the same path. A supplied output must not alias the inputs.
    template<class Inputs = vector<TensorView>>
    MatrixR calculate_outputs(const Inputs& inputs)
    {
        MatrixR outputs;
        calculate_outputs(inputs, outputs);
        return outputs;
    }

    void calculate_outputs(const MatrixR&, MatrixR& outputs);

    template<int Rank> requires (Rank == 3 || Rank == 4)
    void calculate_outputs(const TensorR<Rank>& inputs, MatrixR& outputs)
    {
        calculate_outputs(vector<TensorView>{tensor_input(inputs)}, outputs);
    }

    void calculate_outputs(const vector<TensorView>&, MatrixR& outputs);
    Tensor3 calculate_outputs(const Tensor3&, const Tensor3&);
    void calculate_outputs(const Tensor3&, const Tensor3&, Tensor3& outputs);

    // Reuse the caller's arena for a fixed batch size.
    void calculate_outputs(const vector<TensorView>&, ForwardPropagation&, MatrixR& outputs);
    TensorView calculate_outputs_resident(const vector<TensorView>&,
                                          ForwardPropagation&,
                                          bool upload_parameters = true);

    // Text input for a single-input network with a layer named "tokenizer".
    MatrixR calculate_text_outputs(const Tensor<string, 1>&);

    void set_tokenizer(unique_ptr<TextTokenizer>, const string& label = "tokenizer");
    const TextTokenizer* get_tokenizer(const string& label = "tokenizer") const;
    void set_vocabulary(const vector<string>&, const string& label = "tokenizer");
    const vector<string>& get_vocabulary(const string& label = "tokenizer") const;

    void from_JSON(const Json&);

    void to_JSON(Json&) const;

    void save(const filesystem::path&) const;
    void save_parameters_binary(const filesystem::path&) const;
    void save_states_binary(const filesystem::path&) const;

    void load(const filesystem::path&);
    void load_parameters_binary(const filesystem::path&);

    void load_parameters_bf16_inference_binary(const filesystem::path&);
    void load_states_binary(const filesystem::path&);

    void forward_propagate(const vector<TensorView>&,
                          ForwardPropagation&,
                          ForwardPropagationMode = ForwardPropagationMode::Inference) const;

    void forward_propagate(const vector<TensorView>&,
                          ForwardPropagation&,
                          ForwardPropagationMode,
                          Index,
                          Index) const;

    void forward_propagate(const vector<TensorView>&,
                          const VectorR&,
                          ForwardPropagation&);

    void cast_parameters_to_bf16();

    void release_bf16_fp32_parameter_master_for_inference();

    // Deploy weights according to the precision selected by compile().
    void upload_parameters_for_inference();

    bfloat16* get_parameters_bf16_mirror_data()
    {
        return config.training_type == Type::BF16 && parameter_store.master.owns_memory()
            ? parameter_store.bf16.as<bfloat16>()
            : nullptr;
    }

    void copy_parameters_device();
    void copy_parameters_host();

    void copy_states_device();
    void copy_states_host();

    vector<string> get_layer_labels() const;

protected:

    explicit Network(NetworkTask);
    Network(const filesystem::path&, NetworkTask);

    // Compile a newly built model and initialize its parameters with Glorot.
    void finalize_build();
    // Take a compiled graph and retain its learned parameters and states when adding a head.
    void extend_from(Network& backbone, Index last_layer, const function<void()>& build_head);
    // Update execution settings without changing parameter/state layouts.
    // Preserve learned values and the compiled device/precision configuration.
    void configure_layers(const function<void(Layer&)>&);
    void set_attention_and_dense_dropout(float, initializer_list<string_view> dense_prefixes);

    // For a model factory that builds the layers and loads a BF16 inference
    // binary in one step: compiles without the fp32 master the loader would
    // discard. The network has no parameter storage of any kind until the
    // load completes, so nothing may observe it in between; a factory keeps
    // it private until then and drops it if the load throws.
    void compile_and_load_parameters_bf16_inference_binary(const filesystem::path&);

    NetworkTask task = NetworkTask::Generic;

    vector<Variable> input_variables;
    vector<Variable> output_variables;

    vector<unique_ptr<Layer>> layers;

    vector<vector<Index>> source_layers;

    // Bumped whenever a mutable handle to the parameters is handed out, so a
    // derived cache can tell that what it was built from has moved on.
    uint64_t parameters_version = 1;

    // Moved by the const forward_propagate of a training pass too.
    mutable uint64_t states_version = 1;

    detail::ParameterStore parameter_store;

    Buffer states;

    EffectiveConfig config;
    PrecisionPlan precision;

    bool training_activation_recomputation = false;

    mutable bool stale_configuration_warned = false;

    friend struct BackPropagation;
    // The contiguous gradient buffer or the per-context array of arena views.
    mutable const void* linked_gradients = nullptr;

    // Where link_states last pointed the layers' state views, so that
    // copy_states_device relinks them only after the states moved.
    const void* linked_states = nullptr;
    Device linked_states_device = Device::CPU;

private:

    template<int Rank>
    static TensorView tensor_input(const TensorR<Rank>& input)
    {
        const auto& dims = input.dimensions();
        return {const_cast<float*>(input.data()), Shape(dims.begin(), dims.end())};
    }

    // The source table read the other way round, built by compile() and kept
    // in step by add_layer, extend_from, clear and steal_from.
    vector<vector<pair<size_t, size_t>>> consumer_edges;

    // External source indices can be sparse. Per input, the direct readers
    // that take it rounded to BF16, or -1 when a reader takes it exactly, also
    // one that reads it through a view of it or a Scaling (add_consumer_edges).
    unordered_map<size_t, Index> bf16_input_readers;
    bool vetoes_bf16_input(size_t input) const
    {
        const auto found = bf16_input_readers.find(input);
        return found != bf16_input_readers.end() && found->second < 0;
    }
    void add_consumer_edges(size_t);
    void rebuild_consumer_edges();
    void take_layers(Network&);
#ifdef OPENNN_HAS_CUDA
    Index stage_host_inputs(const vector<TensorView>&, ForwardPropagation&, DeviceStream) const;
#endif

    void check_parameter_layout() const;
    void bind_parameters();

    void compile(EffectiveConfig, bool allocate_parameter_master = true);

    void initialize_parameters(void (Layer::*)());

    uint64_t parameter_layout_fingerprint() const;
    uint64_t state_layout_fingerprint() const;

    void clear_low_precision_parameter_storage();
    void activate_transposed_inference_weights();

    // Tied weights occupy their logical FP32 position but share physical storage.
    struct ParameterOffsets
    {
        Index master = 0, fp32 = 0, bf16 = 0, int8 = 0;

        template<class Visit>
        void walk(const Layer&, span<const ParameterSlot>, Visit&&);
    };

    ParameterOffsets for_each_parameter_slot(
        const function<void(const ParameterSlot&, const ParameterOffsets&, bool tied)>& = {}) const;

    void read_parameters_bf16_inference_binary(const filesystem::path&);
    void upload_compact_parameters();
    void allocate_compact_parameter_storage(const ParameterOffsets&);
    void use_compact_parameter_storage(Index master_elements);

    static void force_specs_to_fp32(vector<vector<TensorSpec>>& specs)
    {
        for (auto& layer_specs : specs)
            for (auto& spec : layer_specs)
                if (spec.dtype == Type::BF16)
                    spec.dtype = Type::FP32;
    }

    template<typename Fn>
    vector<vector<TensorSpec>> collect_layer_specs(Fn fn) const
    {
        vector<vector<TensorSpec>> out(layers.size());
        ranges::transform(layers, out.begin(),
                          [&](const unique_ptr<Layer>& layer) { return fn(*layer); });
        return out;
    }
};

}
