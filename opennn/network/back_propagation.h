// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/core/tensor_types.h"
#include "opennn/core/memory_pool.h"
#include "opennn/network/gradient_padding.h"

#include <utility>

namespace opennn
{

class Loss;
class Network;

struct BackPropagation
{
    struct GradientSlice
    {
        TensorView values;
        Index parameter_offset = 0;
    };

    BackPropagation(Index, Loss&);

    virtual ~BackPropagation() = default;

    void set(Index, Loss&);

    Loss* get_loss() const noexcept { return loss; }
    Network* get_network() const;

    // The delta lifetimes a training arena plans next to the forward slots,
    // in the forward pass's step numbering.
    static vector<MemoryPoolEntry> make_co_planned_lifetimes(Loss&, Index batch_size);

    bool has_joint_gradient_arena() const noexcept
    {
        return joint_gradient_arena;
    }

    Index gradient_logical_bytes() const noexcept
    {
        return gradient_bytes;
    }

    const vector<GradientSlice>& get_gradient_slices() const noexcept
    {
        return gradient_slices;
    }

    // FP32 gradient storage, including alignment gaps. Empty when this
    // layer has no parameters or the joint arena needs no gradient for it.
    const TensorView& get_layer_gradient(size_t layer) const
    {
        return layer_gradient_views[layer];
    }

    // Data-parallel training can start averaging as each layer finishes.
    // The final notification precedes the regularization gradient.
    function<void(size_t layer)> layer_gradient_ready;
    function<void()> gradient_ready;

    const Network& check_trainability();
    void link_parameter_gradients();

    // Zeroes what the optimizer reads and no backward writes: the alignment
    // gaps of the joint arena, where the arena's other buffers live outside the
    // gradient's lifetime. A frozen layer's backward leaves its range zero.
    void clear_inactive_gradients();

    // Defer clearing only when the update is the first reader of the gradient.
    void set_fuse_gradient_padding(bool enabled) noexcept
    {
        fuse_gradient_padding = enabled && !gradient_padding.empty();
    }

    GradientPadding get_update_padding(size_t slice) const noexcept
    {
        return fuse_gradient_padding ? gradient_padding[slice] : GradientPadding{};
    }

    void accumulate_output_deltas(size_t);

    const TensorView& input_delta_addend(size_t layer, size_t input) const noexcept;

    TensorView& get_output_delta();
    const TensorView& get_output_delta() const;

    Buffer gradient;

    Buffer arena;
    vector<Buffer> layer_scratch_storage;
    Buffer execution_workspace{Device::CUDA};
    vector<TensorView> output_deltas;
    vector<vector<TensorView>> slots;

    Index batch_size = 0;

    // Set by the loss for each layer it back-propagates: true when it wrote that
    // layer's output delta with respect to the layer's logits, the derivative of
    // its output activation included, so the layer passes the delta back without
    // that derivative. Through a saturated sigmoid such a delta keeps p - y, which
    // the gradient with respect to the probability times p(1 - p) would lose.
    bool logit_output_delta = false;

private:

    struct DeltaEntry
    {
        Index layer;
        size_t slot;
        TensorSpec spec;
        bool shared_inputs;
    };

    struct DeltaLayout
    {
        vector<DeltaEntry> entries;
        vector<MemoryPoolEntry> lifetimes;
        vector<size_t> slot_counts;
        // A passthrough layer points to its resolved source. Other layers use -1.
        vector<Index> passthrough_sources;
        vector<pair<size_t, size_t>> reusable_consumer_deltas;

        Index resolve(Index layer) const;
        Index shared_input_source(const Network&, size_t layer, const vector<TensorSpec>&, Index first) const;
    };

    BackPropagation() = default;

    friend struct TrainingContext;

    DeltaLayout prepare(Index, Loss&, bool joint);
    static DeltaLayout build_delta_layout(const Loss&, Index batch_size, bool joint);
    void append_gradient_lifetimes(vector<MemoryPoolEntry>&) const;

    const Network& require_network() const;

    void setup_gradient(Buffer* external_gradient,
                        Buffer* external_arena,
                        span<const Index> gradient_arena_offsets);

    void bind_joint_gradient(const Buffer&, span<const Index> offsets);

    void bind_deltas(const DeltaLayout&, span<const Index> byte_offsets, Buffer& storage);

    // For a layer with several consumers, the delta each passes back, shaped as its own.
    vector<vector<TensorView>> consumer_deltas;

    vector<vector<TensorView>> input_delta_addends;

    vector<GradientSlice> gradient_slices;
    vector<TensorView> layer_gradient_views;
    vector<TensorView> inactive_gradient_segments;
    vector<GradientPadding> gradient_padding;
    bool joint_gradient_arena = false;
    bool fuse_gradient_padding = false;
    // Each layer's get_is_trainable() when this BackPropagation was set.
    const Network* validated_network = nullptr;
    uint64_t validated_trainability_version = 0;
    vector<uint8_t> planned_trainability;
    Index gradient_bytes = 0;

    void bind_consumer_deltas(const Network&, const DeltaLayout&, size_t layer);

    Index output_delta_layer_index = 0;

    Loss* loss = nullptr;
};

}
