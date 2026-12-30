// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/core/tensor_types.h"
#include "opennn/core/device_backend.h"
#include "opennn/core/memory_pool.h"

#include <tuple>

namespace opennn
{

struct SequenceLengths
{
    const vector<Index>* host = nullptr;
    const int* device = nullptr;

    explicit operator bool() const noexcept { return host || device; }
};

template<size_t... Kind>
array<Buffer, sizeof...(Kind)> cuda_workspace_buffers(index_sequence<Kind...>)
{
    return {(static_cast<void>(Kind), Buffer{Device::CUDA})...};
}

class Network;

enum class ForwardPropagationMode
{
    Training,
    Inference
};

inline bool is_training(ForwardPropagationMode pass) noexcept
{
    return pass == ForwardPropagationMode::Training;
}

// Where the backward of a layer whose ReLU is fused into its product finds the
// derivative: still to apply, applied by the one-output layer after it (with
// or without reducing the bias gradient), or in the layer's own ReLU bitmask.
enum class ReluBackward : uint8_t { Pending, AppliedByConsumer, AppliedWithBiasByConsumer, OwnMask };

struct InferenceShapePolicy
{
    Index sequence_capacity = 0;
    Index final_output_capacity = 0;
    vector<Index> retained_output_layers;
    bool capture_binary_logits = false;
};

struct ForwardPropagation
{
    ForwardPropagation() = default;

    // last_layer is the last layer the caller reads, a loss: the layers after it
    // get no slots and do not run. -1 runs every layer.
    ForwardPropagation(Index, Network*,
                       ForwardPropagationMode = ForwardPropagationMode::Training,
                       InferenceShapePolicy = {},
                       bool inputs_pre_scaled = false,
                       Index last_layer = -1);

    ~ForwardPropagation();

    ForwardPropagation(const ForwardPropagation&) = delete;
    ForwardPropagation& operator=(const ForwardPropagation&) = delete;

    void set(Index, Network*, Buffer* external_storage = nullptr,
             ForwardPropagationMode = ForwardPropagationMode::Training,
             InferenceShapePolicy = {},
             bool inputs_pre_scaled = false,
             Index last_layer = -1);

    void stage_position(DeviceStream stream);

    void set_active_sequence_length(Index length);

    void share_session_state_from(const ForwardPropagation& source);

    // Grows explicitly enabled Qwen BF16 caches; other models are unchanged.
    // Shared propagations must invalidate their graph when this returns true.
    bool reserve_kv_cache(Index required, Index preserved_tokens);

    void set_output_sequence_window(Index start, Index count);
    void gather_output_window();

    Index get_sequence_capacity() const noexcept { return sequence_capacity; }
    Index get_final_output_capacity() const noexcept { return final_output_capacity; }
    Index get_final_output_layer() const noexcept { return final_output_layer; }
    Index get_execution_start_layer() const noexcept { return execution_start_layer; }
    Index get_execution_end_layer() const noexcept { return execution_end_layer; }
    Index get_first_trainable_layer() const noexcept { return first_trainable_layer; }
    bool needs_position_staging() const noexcept { return position_staging_required; }

    // The workspace cap of the cuDNN convolution and batch-normalization plans
    // the layers build while this propagation runs, unless one is set for
    // every plan (device::conv_workspace_limit_bytes): its largest layer's
    // bytes, at most 256 MiB. Each propagation has its own, and a convolution
    // keeps a plan for each cap, so that a validation pass, whose cap is
    // smaller even for as many samples, does not shrink the cap the training
    // pass's plans are chosen under.
    int64_t get_conv_workspace_cap() const noexcept { return conv_workspace_cap; }

    TensorView get_last_trainable_layer_outputs() const;

    TensorView get_outputs() const;

    // Loss-aware contexts can retain an eligible sigmoid head's affine output.
    // Ordinary probability inference does not allocate this training scratch.
    void enable_binary_logits(Buffer* shared_storage = nullptr);

    bool needs_recomputation(size_t layer) const noexcept
    {
        return layer < recomputable_slots.size() && recomputable_slots[layer] != SIZE_MAX;
    }

    void set_cuda_graph(bool enabled);
    void reset_cuda_graph() noexcept;
    const char* get_cuda_graph_status() const noexcept;
    auto get_cuda_graph() const noexcept { return graph_exec.get(); }
    auto get_cuda_graph_versions() const noexcept { return captured_versions; }
    Index get_cuda_graph_workspace_bytes() const noexcept;
    bool cuda_graph_workspaces_need_growth() const noexcept;

    Index batch_size = 0;
    ForwardPropagationMode mode = ForwardPropagationMode::Training;

    Index past_length = 0;

    Buffer arena;
    vector<Buffer> layer_state_storage;
    shared_ptr<vector<Buffer>> layer_session_state_storage;
    vector<device::PinnedBuffer> layer_pinned_storage;
    vector<Buffer> staged_input_storage;
    vector<TensorView> staged_inputs;

    mutable Buffer loss_workspace{Device::CUDA};
    mutable Buffer loss_target_workspace{Device::CUDA};

    Buffer binary_logits_storage;
    TensorView binary_logits;
    Index binary_logits_layer = -1;

    vector<vector<uint16_t>> host_bf16_input_scratch;
    vector<uint16_t> host_bf16_output_scratch;

    Buffer position_device{Device::CUDA};
    device::PinnedBuffer position_pinned;

    vector<vector<TensorView>> inputs;
    vector<vector<TensorView>> slots;
    vector<ReluBackward> relu_backward_by_layer;
    // (layer, input slot, external input) for direct and passthrough connections.
    vector<tuple<size_t, size_t, size_t>> external_inputs;

    // Whether, in inference, the layer's output may go unwritten because the
    // next layer can compute through it: that layer is its only reader, and
    // neither the caller nor a compact output window asks for it.
    bool output_may_stay_unwritten(Index layer) const noexcept
    {
        return layer >= 0 && size_t(layer) < unwritten_outputs.size() && unwritten_outputs[size_t(layer)];
    }

    // Whether that output was planned with only the room the next layer needs
    // from it: the smallest when that layer writes the output's values itself,
    // its scratch when an earlier timing found computing through it faster.
    bool output_holds_only_scratch(Index layer) const noexcept
    {
        return output_may_stay_unwritten(layer) && unwritten_outputs[size_t(layer)] == only_scratch;
    }

    // Gives such an output its full room, for a pass that has to write it
    // after all, when the next layer cannot compute through it.
    void restore_full_output(size_t layer);

    // Each embedding owns its lengths, on the host or in its CUDA layer state.
    vector<vector<Index>> valid_lengths;
    SequenceLengths input_sequence_lengths(size_t layer, size_t input_ordinal) const;

    // The network's parameter version, for operators holding a cache derived
    // from the weights. Defined out of line so callers do not need the full
    // Network definition. Returns 0 when there is no network, which every
    // cache must read as "cannot vouch for this, do not reuse".
    uint64_t get_parameters_version() const;
    // The same for the states, such as the batch normalization statistics.
    uint64_t get_states_version() const;

    // Whether a cache a layer derived from its weights and statistics at the
    // network's versions `built` (zero for none) serves this pass of the
    // layer: at the network's current versions and, for a layer frozen ahead
    // of the first trainable layer of a training run's propagation (one a
    // TrainingContext set), at any versions since the run began. The steps of
    // a run move the versions without writing such a layer: it runs in
    // inference mode and the optimizer writes only trainable layers. A write
    // to it through the network's handles during the run is therefore not
    // seen before the next run, or before a pass of a propagation no
    // TrainingContext set, such as the validation, makes the cache again. A
    // write that invalidates the cache, as set_states(), set_parameters() and
    // the loaders do, is seen by the next pass.
    bool cache_holds(size_t layer, const array<uint64_t, 2>& built) const noexcept;

    // The invalidations of frozen layers' caches that cache_holds checks, in
    // every network. A captured CUDA graph runs no host code, so CUDA-graph
    // training runs the step after one eagerly, and that step makes the caches
    // again.
    static uint64_t get_cache_invalidations() noexcept;
    static void count_cache_invalidation() noexcept;

private:

    friend class Network;
#ifdef OPENNN_HAS_CUDA
    void run_resident(const vector<TensorView>&);
    void warm_up_and_capture(const vector<TensorView>&);
    device::GraphWorkspaceViews prepare_cuda_graph_workspaces();
#endif

    bool use_cuda_graph = false;
    bool cuda_graph_failed = false;
    bool graph_warmed_up = false;
    vector<TensorView> captured_inputs;
    array<uint64_t, 2> captured_versions{};
    device::GraphWorkspaceRequirements graph_requirements{};
    array<Buffer, size_t(device::GraphWorkspaceKind::Count)> graph_workspaces
        = cuda_workspace_buffers(make_index_sequence<size_t(device::GraphWorkspaceKind::Count)>{});
    device::GraphExecHandle graph_exec;

    friend struct TrainingContext;

    // The returned offsets follow the forward entries, then the supplied backward entries.
    vector<Index> set(Index, Network*, Buffer* external_storage,
                      ForwardPropagationMode, InferenceShapePolicy,
                      bool inputs_pre_scaled, Index last_layer,
                      span<const MemoryPoolEntry> backward_entries, bool joint_gradients);

    void update_conv_workspace_cap(Index largest_layer_bytes);

    // Sets first_trainable_layer. The propagation is of no training run until
    // start_training_run().
    void plan_frozen_prefix();

    // Makes this the propagation of a training run that begins at the
    // network's versions now (cache_holds).
    void start_training_run();

    friend class ChatSession;
    void release_inference_storage();

    struct OutputWindow
    {
        Buffer input;
        Index start = 0;
        Index count = 0;
    };

    Index bind_slots(const vector<vector<TensorSpec>>& forward_specs,
                     const vector<Index>& producers,
                     const vector<vector<Index>>& slot_offsets,
                     const vector<vector<Index>>& transient_slot_offsets);

    TensorView get_layer_outputs(Index layer) const;

    Network* network = nullptr;
    vector<vector<TensorView>> capacity_inputs;
    vector<vector<TensorView>> capacity_slots;
    vector<size_t> recomputable_slots;
    vector<Index> length_sources;
    Index sequence_capacity = 0;
    Index active_sequence_length = 0;
    // Per layer, where the sequence axis, dimension 1 of the batched shapes,
    // reaches: 0 nowhere, 1 the internal slots of a layer whose input carries
    // it, 2 its output as well.
    vector<uint8_t> sequence_axis;
    Index execution_start_layer = 0;
    Index execution_end_layer = -1;
    // The first trainable layer when set() planned: the ones before it were
    // planned to run in inference mode.
    Index first_trainable_layer = 0;
    // The network's parameters and states versions when the training run of
    // this propagation began, zero for a propagation of none (cache_holds).
    array<uint64_t, 2> training_run_versions{};
    bool position_staging_required = false;
    Index final_output_capacity = 0;
    Index final_output_layer = -1;
    optional<OutputWindow> output_window;
    static constexpr uint8_t only_scratch = 2;
    vector<uint8_t> unwritten_outputs;
    vector<Buffer> restored_outputs;
    int64_t conv_workspace_cap = 0;
};

}
