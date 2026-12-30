// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/network/forward_propagation.h"
#include "opennn/network/layers/layer_registry.h"
#include "opennn/network/network.h"
#include "opennn/network/network_internal.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/core/log.h"
#include "opennn/core/memory_debug.h"
#include "opennn/core/device_backend.h"
#include "opennn/core/memory_pool.h"
#include "opennn/core/profiler.h"
#include "opennn/core/string_utilities.h"

#ifndef OPENNN_NO_VISION
#include "opennn/network/layers/grouped_query_attention_layer.h"
#endif

namespace opennn
{

bool ForwardPropagation::reserve_kv_cache(const Index required, const Index preserved_tokens)
{
#ifdef OPENNN_NO_VISION
    (void)required;
    (void)preserved_tokens;
    return false;
#else
    if (!network || mode != ForwardPropagationMode::Inference
        || batch_size != 1 || !network->is_gpu()
        || network->get_training_type() != Type::BF16) return false;

    const Index limit = network->get_input_shape()[0];
    throw_if(required < 1 || required > limit || preserved_tokens < 0
             || preserved_tokens > required,
             "ForwardPropagation::reserve_kv_cache: invalid capacity/prefix {}/{} (limit {}).",
             required, preserved_tokens, limit);

    // The cache being grown is owned out here, and the list grows before it
    // takes the cache, so a failure is synchronized before it or any
    // replacement is released, and none is committed.
    struct Replacement { size_t layer; Buffer storage{Device::CUDA}; };
    vector<Replacement> replacements;
    Buffer grown{Device::CUDA};
    const auto& layers = network->get_layers();
    const DeviceStream stream = device::get_compute_stream();
    try
    {
        for (size_t i = 0; i < layers.size(); ++i)
        {
            const auto* attention = dynamic_cast<const GroupedQueryAttention*>(layers[i].get());
            if (!attention || !attention->grows_kv_cache(attention->get_compute_dtype())
                || !attention->grow_kv_cache((*layer_session_state_storage)[i], grown,
                                             required, preserved_tokens, stream))
                continue;

            Replacement& replacement = replacements.emplace_back();
            replacement.layer = i;
            replacement.storage = std::move(grown);
        }
        if (replacements.empty()) return false;
        device::synchronize(stream);
    }
    catch (const exception& error)
    {
        device::synchronize(stream);
        const device::CudaBlockCacheBypass release_failed_growth;
        replacements.clear();
        grown = Buffer{Device::CUDA};
        throw runtime_error(format("Qwen KV growth for {} tokens failed; previous cache retained: {}",
                                   required, error.what()));
    }
    reset_cuda_graph();
    for (auto& replacement : replacements)
        (*layer_session_state_storage)[replacement.layer].swap(replacement.storage);
    // Superseded buckets cannot be reused while this session keeps growing.
    // Return them instead of retaining another KV cache in the block pool.
    const device::CudaBlockCacheBypass release_old_buckets;
    replacements.clear();
    return true;
#endif
}

void ForwardPropagation::release_inference_storage()
{
    throw_if(mode != ForwardPropagationMode::Inference,
             "ForwardPropagation: cannot trim training storage.");
    reset_cuda_graph();
    inputs.clear();
    slots.clear();
    capacity_inputs.clear();
    capacity_slots.clear();
    staged_inputs.clear();
    staged_input_storage.clear();
    layer_state_storage.clear();
    layer_session_state_storage.reset();
    layer_pinned_storage.clear();
    length_sources.clear();
    valid_lengths.clear();
    output_window.reset();
    for (Buffer& buffer : graph_workspaces)
        buffer.resize_bytes(0, Device::CUDA);
    position_device.resize_bytes(0, Device::CUDA);
    position_pinned = {};
    loss_workspace.resize_bytes(0, Device::CUDA);
    loss_target_workspace.resize_bytes(0, Device::CUDA);
    arena.resize_bytes(0, arena.get_device());
    vector<vector<uint16_t>>{}.swap(host_bf16_input_scratch);
    vector<uint16_t>{}.swap(host_bf16_output_scratch);
    past_length = 0;
}

// For each layer, the layer that holds its output in this pass: itself or, for
// a layer planned without slots, whose output is a view of its first input, what
// holds that input; -k - 1 for external input k. The backward's passthrough
// layers (find_passthrough_layers) are those without storage in either pass.
static vector<Index> resolve_producers(const vector<vector<TensorSpec>>& forward_specs,
                                       const vector<vector<Index>>& source_layers)
{
    vector<Index> producers(forward_specs.size());

    for (size_t i = 0; i < forward_specs.size(); ++i)
    {
        const Index source = source_layers[i].empty() ? Index(-1) : source_layers[i].front();
        producers[i] = !forward_specs[i].empty() ? Index(i)
                     : source < 0 ? source
                     : producers[size_t(source)];
    }

    return producers;
}

static Index resolve_producer(const vector<Index>& producers, Index layer)
{
    return layer < 0 ? layer : producers[size_t(layer)];
}

// The step after which a training pass no longer reads each layer's output, or
// -1 to keep it until the layer's backward. The readers of an output are the
// consumers of every layer resolving to it. A layer ahead of the first trainable
// one runs in inference mode and is never back-propagated, so its output goes
// once its last reader is done with it: a frozen reader at its forward step, a
// trainable one whose backward reads that input at its backward step. A
// trainable layer's output is kept when its own backward or a reader's reads
// it, and goes after its last reader otherwise. An output nothing reads is kept.
static vector<Index> find_early_output_release_steps(
    const vector<unique_ptr<Layer>>& layers,
    const vector<vector<pair<size_t, size_t>>>& consumer_edges,
    const vector<Index>& producers,
    const vector<vector<TensorSpec>>& forward_specs,
    Index first_trainable,
    Index& released_bytes)
{
    throw_if(consumer_edges.size() != layers.size(),
             "ForwardPropagation::set: the network has consumer edges for {} of its {} layers; load or compile it again.",
             consumer_edges.size(), layers.size());

    vector<Index> release_steps(layers.size(), Index(-1));
    vector<bool> read_in_backward(layers.size(), false);

    for (size_t layer = 0; layer < layers.size(); ++layer)
    {
        const Index producer = producers[layer];
        if (producer < 0) continue;

        for (const auto& [consumer, input] : consumer_edges[layer])
        {
            const bool backward_read = Index(consumer) >= first_trainable
                                    && layers[consumer]->backward_uses_input(input);
            if (backward_read) read_in_backward[size_t(producer)] = true;
            release_steps[size_t(producer)] = max(release_steps[size_t(producer)], backward_read
                ? backward_step(Index(layers.size()), Index(consumer)) : Index(consumer));
        }
    }

    released_bytes = 0;
    for (size_t i = 0; i < layers.size(); ++i)
    {
        if (Index(i) >= first_trainable
            && (read_in_backward[i] || layers[i]->backward_uses_forward_output()))
            release_steps[i] = -1;

        if (release_steps[i] >= 0 && !forward_specs[i].empty())
            released_bytes += get_aligned_bytes(forward_specs[i].back());
    }

    return release_steps;
}

struct ForwardCapacities
{
    Index sequence = 0;
    Index output = 0;
    Index output_layer = -1;
};

// Each output follows the sequence of its first input. Cross-attention can
// still read the encoder lengths through its second input.
static vector<Index> find_length_sources(const Network& network)
{
    if (!network.has(LayerType::Embedding)) return {};

    const auto& layers = network.get_layers();
    const auto& sources = network.get_source_layers();
    vector<Index> origins(layers.size(), -1);
    for (size_t i = 0; i < layers.size(); ++i)
    {
        if (layers[i]->get_type() == LayerType::Embedding)
        {
            origins[i] = Index(i);
            continue;
        }
        if (sources[i].empty()) continue;
        const Index source = sources[i].front();
        if (source < 0 || origins[source] < 0) continue;

        const Shape input = layers[source]->get_output_shape();
        const Shape output = layers[i]->get_output_shape();
        if (input.get_rank() >= 2 && output.get_rank() >= 2 && input[0] == output[0])
            origins[i] = origins[source];
    }
    return origins;
}

// The values of ForwardPropagation::sequence_axis besides 0.
static constexpr uint8_t READS_SEQUENCE = 1;
static constexpr uint8_t KEEPS_SEQUENCE = 2;

// The sequence axis is dimension 1 of a batched shape. A network input carries
// it, and a layer with an input that carries it keeps it on its output unless
// that output has fewer dimensions than the input, as a pooling or a flatten
// gives, or does not start with the sequence length. Only a layer with such an
// input has internal slots that run along the sequence, whatever its output.
static vector<uint8_t> find_sequence_axis(const Network& network)
{
    const auto& layers = network.get_layers();
    const auto& source_layers = network.get_source_layers();
    const Shape input_shape = network.get_input_shape();
    const Index model_sequence = input_shape.empty() ? 0 : input_shape[0];

    vector<uint8_t> axis(layers.size(), uint8_t{0});

    for(size_t i = 0; i < layers.size(); ++i)
    {
        if(ranges::none_of(source_layers[i], [&](const Index source)
           { return source < 0 || axis[size_t(source)] == KEEPS_SEQUENCE; }))
            continue;

        const size_t input_rank = layers[i]->get_input_shape().get_rank();
        const Shape output = layers[i]->get_output_shape();
        axis[i] = output.get_rank() >= max(input_rank, size_t(1)) && output[0] == model_sequence
            ? KEEPS_SEQUENCE : READS_SEQUENCE;
    }

    return axis;
}

// Whether a layer's slot follows the sequence axis: an internal slot when the
// layer reads the axis, its output, the last slot, when it keeps it.
static bool follows_sequence(const uint8_t axis, const size_t slot, const size_t slots)
{
    return axis >= (slot + 1 == slots ? KEEPS_SEQUENCE : READS_SEQUENCE);
}

static ForwardCapacities apply_inference_shape_policy(
    vector<vector<TensorSpec>>& specs,
    const vector<uint8_t>& sequence_axis,
    const Shape& input_shape,
    const InferenceShapePolicy& policy)
{
    const Index model_sequence = input_shape.empty() ? 0 : input_shape[0];
    ForwardCapacities result;
    result.sequence = policy.sequence_capacity > 0 ? policy.sequence_capacity : model_sequence;

    throw_if(policy.sequence_capacity > model_sequence,
             "ForwardPropagation::set: sequence capacity {} exceeds the network capacity {}.",
             policy.sequence_capacity, model_sequence);

    if(policy.sequence_capacity > 0)
        for(size_t i = 0; i < specs.size(); ++i)
            for(size_t j = 0; j < specs[i].size(); ++j)
            {
                Shape& shape = specs[i][j].shape;
                if(follows_sequence(sequence_axis[i], j, specs[i].size())
                   && shape.get_rank() >= 2 && shape[1] == model_sequence)
                    shape.set_dimension(1, result.sequence);
            }

    for(const size_t i : views::iota(size_t(0), specs.size()) | views::reverse)
        if(!specs[i].empty())
        {
            result.output_layer = Index(i);
            break;
        }

    result.output = policy.final_output_capacity > 0
                  ? policy.final_output_capacity
                  : result.sequence;

    throw_if(policy.final_output_capacity > 0 && policy.sequence_capacity <= 0,
             "ForwardPropagation::set: final_output_capacity requires an explicit sequence_capacity.");
    throw_if(result.output > result.sequence,
             "ForwardPropagation::set: final output capacity {} exceeds sequence capacity {}.",
             result.output, result.sequence);

    if(policy.final_output_capacity > 0 && result.output_layer >= 0)
    {
        TensorSpec& output = specs[size_t(result.output_layer)].back();
        throw_if(sequence_axis[size_t(result.output_layer)] != KEEPS_SEQUENCE
                 || output.shape.get_rank() < 2 || output.shape[1] != result.sequence,
                 "ForwardPropagation::set: final output does not expose a sequence dimension compatible with compact inference.");
        output.shape.set_dimension(1, result.output);
    }

    return result;
}

// Frozen layers before the trainable range only use their inference slots.
// Identify each trainable layer's recomputable slot before dropping unused specs.
static size_t prepare_forward_slots(vector<vector<TensorSpec>>& specs, ForwardPropagationMode mode,
                                    Index first_trainable, bool recompute, vector<size_t>& recomputable_slots)
{
    size_t recomputed_layers = 0;
    recomputable_slots.assign(specs.size(), SIZE_MAX);
    for (size_t i = 0; i < specs.size(); ++i)
    {
        const bool training = is_training(mode) && Index(i) >= first_trainable;
        if (training && recompute)
        {
            const auto slot = ranges::find_if(specs[i], &TensorSpec::recomputable);
            if (slot != specs[i].end())
            {
                recomputable_slots[i] = size_t(slot - specs[i].begin());
                ++recomputed_layers;
            }
        }

        const ForwardSlotKind unused = training ? ForwardSlotKind::InferenceOnly : ForwardSlotKind::TrainingOnly;
        for (TensorSpec& spec : specs[i])
            if (spec.kind == unused || (!training && spec.inference_elidable))
                spec = {};
    }
    return recomputed_layers;
}

// The step after which each layer's output is no longer read, the last for an
// output the caller can see. passed_on marks the outputs that only the next
// layer reads, once, when that layer can compute through them without storing
// them: it then reads their layer's input at its own step, so that input stays
// until then, and the two ways can be timed against each other on it.
static vector<Index> find_inference_output_release_steps(
    const vector<unique_ptr<Layer>>& layers,
    const vector<Index>& producers,
    const vector<vector<Index>>& sources,
    span<const Index> retained_outputs,
    Index last_trainable_layer,
    vector<uint8_t>& passed_on)
{
    const size_t layers_number = producers.size();
    const Index final_step = layers_number == 0 ? 0 : Index(layers_number - 1);
    vector<Index> last_consumers(layers_number);
    vector<Index> reads(layers_number, 0);
    iota(last_consumers.begin(), last_consumers.end(), Index(0));

    for(size_t consumer = 0; consumer < layers_number; ++consumer)
        for(const Index source : sources[consumer])
        {
            const Index producer = resolve_producer(producers, source);
            if(producer < 0) continue;
            ++reads[size_t(producer)];
            last_consumers[size_t(producer)] = max(last_consumers[size_t(producer)], Index(consumer));
        }

    vector<bool> observable(layers_number, false);
    for(size_t i = 0; i < layers_number; ++i)
        observable[i] = reads[i] == 0;

    const auto retain = [&](Index layer)
    {
        if(layer < 0 || size_t(layer) >= layers_number) return;
        const Index producer = resolve_producer(producers, layer);
        if(producer >= 0) observable[size_t(producer)] = true;
    };

    retain(Index(layers_number) - 1);
    retain(last_trainable_layer);
    for(const Index retained : retained_outputs)
    {
        throw_if(retained < 0 || size_t(retained) >= layers_number,
                 "ForwardPropagation::set: retained output layer {} is out of range (network has {} layers).",
                 retained, layers_number);
        retain(retained);
    }

    for(size_t i = 0; i + 1 < layers_number; ++i)
    {
        // The joined step skips the next layer's own, which binds its network inputs.
        if(!network_detail::computes_through(*layers[i], *layers[i + 1])
           || observable[i] || reads[i] != 1 || last_consumers[i] != Index(i + 1)
           || ranges::min(sources[i + 1]) < 0)
            continue;

        passed_on[i] = 1;
        for(const Index source : sources[i])
        {
            const Index producer = resolve_producer(producers, source);
            if(producer >= 0)
                last_consumers[size_t(producer)] = max(last_consumers[size_t(producer)], Index(i + 1));
        }
    }

    for(size_t i = 0; i < layers_number; ++i)
        last_consumers[i] = observable[i] ? final_step : last_consumers[i];

    return last_consumers;
}

struct ForwardPoolLayout
{
    vector<vector<Index>> slot_offsets;
    vector<vector<Index>> transient_slot_offsets;
    Index activation_bytes = 0;
    Index transient_bytes = 0;
    Index logical_bytes = 0;
    Index logical_persistent_bytes = 0;
    Index lower_bound_bytes = 0;
    Index fragmentation_bytes = 0;
    Index overlaid_scratch_bytes = 0;
    size_t overlaid_recompute_slots = 0;
};

struct PooledForwardSlots
{
    vector<pair<size_t, size_t>> persistent;
    vector<pair<size_t, size_t>> transient;
    vector<MemoryPoolEntry> lifetimes;
    Index transient_bytes = 0;
};

// Build the offset tables, lifetimes and scratch list in the same slot order.
static PooledForwardSlots collect_forward_slots(
    ForwardPoolLayout& layout,
    const ForwardPropagation& forward,
    const vector<vector<TensorSpec>>& specs,
    const vector<Index>& output_release_steps,
    span<const size_t> recomputable_slots,
    span<const Index> output_bytes = {})
{
    PooledForwardSlots pooled;
    const bool training = is_training(forward.mode);
    const Index first_trainable = forward.get_first_trainable_layer();
    const Index backward_base = backward_step(Index(specs.size()), 0);
    layout.slot_offsets.resize(specs.size());
    if (training) layout.transient_slot_offsets.resize(specs.size());

    for (size_t i = 0; i < specs.size(); ++i)
    {
        layout.slot_offsets[i].assign(specs[i].size(), Index(-1));
        if (training) layout.transient_slot_offsets[i].assign(specs[i].size(), Index(-1));

        for (size_t j = 0; j < specs[i].size(); ++j)
        {
            const TensorSpec& spec = specs[i][j];
            if (spec.shape.empty()) continue;

            const bool output = j + 1 == specs[i].size();
            const Index bytes = get_aligned_bytes(spec);
            layout.logical_bytes += bytes;
            if (training && (spec.kind == ForwardSlotKind::Transient || recomputable_slots[i] == j))
            {
                throw_if(output, "ForwardPropagation::set: a layer output cannot be a transient slot.");
                // Recomputed slots are placed after ordinary scratch.
                if (recomputable_slots[i] != j)
                {
                    pooled.transient.emplace_back(i, j);
                    pooled.transient_bytes += bytes;
                }
                continue;
            }

            layout.logical_persistent_bytes += bytes;
            Index last_step = output ? output_release_steps[i] : Index(i);
            if (training && (output ? last_step < 0 : Index(i) >= first_trainable))
                last_step = backward_base - Index(i);
            const Index storage = output && i < output_bytes.size() && output_bytes[i] > 0
                ? get_aligned_bytes(output_bytes[i]) : bytes;
            pooled.persistent.emplace_back(i, j);
            pooled.lifetimes.push_back({storage, Index(i), last_step});
        }
    }
    return pooled;
}

static void apply_forward_pool_plan(
    ForwardPoolLayout& layout,
    const PooledForwardSlots& pooled,
    const MemoryPoolPlan& plan)
{
    for(size_t i = 0; i < pooled.persistent.size(); ++i)
        layout.slot_offsets[pooled.persistent[i].first][pooled.persistent[i].second]
            = plan.byte_offsets[i];

    layout.activation_bytes = plan.peak_bytes;
    layout.lower_bound_bytes = plan.lower_bound_live_bytes;
    layout.fragmentation_bytes = plan.fragmentation_bytes();
}

// Scratch that did not fit in the activation arena shares one suffix across layers.
static Index place_unplanned_transient_slots(ForwardPoolLayout& layout,
                                             const vector<vector<TensorSpec>>& specs,
                                             span<const size_t> recomputable_slots)
{
    Index block_bytes = 0;
    for (size_t i = 0; i < specs.size(); ++i)
    {
        Index layer_bytes = 0;
        for (size_t j = 0; j < specs[i].size(); ++j)
        {
            const TensorSpec& spec = specs[i][j];
            if (spec.shape.empty() || layout.transient_slot_offsets[i][j] >= 0
                || (spec.kind != ForwardSlotKind::Transient && recomputable_slots[i] != j))
                continue;
            layout.transient_slot_offsets[i][j] = layout.activation_bytes + layer_bytes;
            layer_bytes += get_aligned_bytes(spec);
        }
        block_bytes = max(block_bytes, layer_bytes);
    }
    return block_bytes;
}

static vector<Index> plan_training_forward_pool(
    ForwardPoolLayout& layout,
    const Network& network,
    const ForwardPropagation& forward,
    const vector<vector<TensorSpec>>& specs,
    const vector<Index>& producers,
    const vector<size_t>& recomputable_slots,
    span<const MemoryPoolEntry> co_planned_lifetimes,
    bool exhaustive_training_plan)
{
    const Index batch_size = forward.batch_size;
    Index early_release_logical_bytes = 0;
    const auto release_steps = find_early_output_release_steps(
        network.get_layers(), network.get_consumer_edges(), producers, specs,
        forward.get_first_trainable_layer(), early_release_logical_bytes);
    const size_t early_release_outputs = ranges::count_if(release_steps, [](Index step) { return step >= 0; });
    auto pooled = collect_forward_slots(layout, forward, specs, release_steps, recomputable_slots);

    memory_debug::record_pool_lifetimes(
        "forward", pooled.lifetimes,
        format("layers={},batch={}", specs.size(), batch_size));
    pooled.lifetimes.insert(pooled.lifetimes.end(),
                            co_planned_lifetimes.begin(), co_planned_lifetimes.end());

    MemoryPoolPlan plan = [&]
    {
        PROFILE_SCOPE_HOST("fp:set:plan");
        return exhaustive_training_plan
            ? plan_memory_pool_best(pooled.lifetimes)
            : plan_memory_pool(pooled.lifetimes,
                early_release_outputs > 0
                    ? MemoryPoolStrategy::Compact
                    : MemoryPoolStrategy::Chronological);
    }();
    apply_forward_pool_plan(layout, pooled, plan);

    if(!co_planned_lifetimes.empty())
    {
        const Index bytes = accumulate(co_planned_lifetimes.begin(), co_planned_lifetimes.end(),
                                       Index(0), [](const Index total, const MemoryPoolEntry& entry)
                                       { return total + entry.bytes; });
        memory_debug::record("forward.joint_plan", "co_planned_entries_in_arena", bytes,
                             format("batch={},entries={}", batch_size,
                                    co_planned_lifetimes.size()));
    }

    if(pooled.transient_bytes > 0)
        memory_debug::record("forward.transient_pool", "lifetime_planned_scratch",
                             pooled.transient_bytes,
                             format("batch={},entries={}", batch_size, pooled.transient.size()));

    // Transient slots are also scratch for backward operators. A forward-only
    // lifetime can alias a still-live branch delta when the slot is reused in
    // backward (for example the encoder-memory delta in cross-attention).
    // Reuse a hole only when it is free at both calls; otherwise the existing
    // shared scratch suffix supplies storage outside the activation arena.
    const size_t planned_entries = plan.byte_offsets.size();
    for(size_t i = 0; i < specs.size(); ++i)
        if(recomputable_slots[i] != SIZE_MAX)
            pooled.transient.emplace_back(i, recomputable_slots[i]);

    const Index backward_base = backward_step(Index(specs.size()), 0);
    for(const auto& [i, slot] : pooled.transient)
    {
        if(specs[i][slot].shape.empty()) continue;
        const Index bytes = get_aligned_bytes(specs[i][slot]);
        const Index second_step = backward_base - Index(i);
        const Index offset = find_memory_pool_overlay(
            pooled.lifetimes, plan, bytes, Index(i), second_step);
        if(offset >= 0)
        {
            layout.transient_slot_offsets[i][slot] = offset;
            // Multiple scratch slots of the same layer can be live together.
            // Reserve both calls so a later slot cannot reuse this hole.
            pooled.lifetimes.push_back({bytes, Index(i), Index(i)});
            plan.byte_offsets.push_back(offset);
            pooled.lifetimes.push_back({bytes, second_step, second_step});
            plan.byte_offsets.push_back(offset);
            if(recomputable_slots[i] == slot)
            {
                ++layout.overlaid_recompute_slots;
                layout.overlaid_scratch_bytes += bytes;
            }
        }
        if(recomputable_slots[i] == slot)
            memory_debug::record("forward.recompute_entry", format("{}:{}", i, slot), bytes,
                                 format("first={},second={},overlaid={}", i, second_step,
                                        offset >= 0 ? 1 : 0));
    }

    if(early_release_outputs > 0)
    {
        memory_debug::record("forward.training_lifetime_reuse",
                             "early_release_output_bytes", early_release_logical_bytes,
                             format("batch={},layers={}", batch_size, early_release_outputs));
        memory_debug::record("forward.training_lifetime_reuse",
                             "allocated_persistent_bytes", layout.activation_bytes,
                             format("batch={},lower_bound_mib={:.2f}", batch_size,
                                    double(layout.lower_bound_bytes) / (1024.0 * 1024.0)));
    }

    layout.transient_bytes = place_unplanned_transient_slots(layout, specs, recomputable_slots);

    // Only the original entries belong to the caller. Scratch reservations are local.
    if (co_planned_lifetimes.empty()) return {};
    plan.byte_offsets.resize(planned_entries);
    return std::move(plan.byte_offsets);
}

static void plan_inference_forward_pool(
    ForwardPoolLayout& layout,
    const Network& network,
    const ForwardPropagation& forward,
    const vector<vector<TensorSpec>>& specs,
    const vector<Index>& producers,
    const InferenceShapePolicy& policy,
    vector<uint8_t>& unwritten_outputs,
    uint8_t only_scratch)
{
    const auto& layers = network.get_layers();
    const auto& sources = network.get_source_layers();
    unwritten_outputs.assign(layers.size(), 0);
    const auto release_steps = find_inference_output_release_steps(
        layers, producers, sources, policy.retained_output_layers,
        network.get_last_trainable_layer_index(), unwritten_outputs);

    // Gathering a compact output window requires the last layer's inputs.
    const Index last = forward.get_final_output_layer();
    if (policy.final_output_capacity > 0 && last >= 0)
        for (Index source : sources[size_t(last)])
            if (source >= 0) unwritten_outputs[size_t(source)] = 0;

    // Leave the common forward loop free of checks for individual fusions.
    if (ranges::none_of(unwritten_outputs, [](uint8_t flag) { return flag != 0; }))
        unwritten_outputs.clear();

    // If the next layer computes through this output, reserve only its scratch.
    vector<Index> output_bytes;
    if (!policy.capture_binary_logits)
        for (size_t i = 0; i + 1 < unwritten_outputs.size(); ++i)
        {
            if (!unwritten_outputs[i] || specs[i].empty()) continue;
            const TensorSpec& output = specs[i].back();
            const Index bytes = network_detail::computed_through_output_bytes(*layers[i], *layers[i + 1], i, output);
            if (bytes <= 0 || get_aligned_bytes(bytes) >= get_aligned_bytes(output)) continue;
            if (output_bytes.empty()) output_bytes.resize(layers.size());
            output_bytes[i] = bytes;
            unwritten_outputs[i] = only_scratch;
        }

    const auto pooled = collect_forward_slots(layout, forward, specs, release_steps, {}, output_bytes);
    const auto plan = [&]
    {
        PROFILE_SCOPE_HOST("fp:set:plan");
        return plan_memory_pool(pooled.lifetimes, MemoryPoolStrategy::Compact);
    }();
    apply_forward_pool_plan(layout, pooled, plan);
}

static void allocate_forward_arena(ForwardPropagation& forward, Device device,
                                   const ForwardPoolLayout& layout, Buffer* external_storage)
{
    Buffer& arena = forward.arena;
    const Index bytes = layout.activation_bytes + layout.transient_bytes;
    if (external_storage && external_storage->get_device() == device && external_storage->byte_size() >= bytes)
        arena.set_view(external_storage->data(), bytes, device);
    else
    {
        PROFILE_SCOPE_HOST("fp:set:alloc");
        arena.resize_bytes(bytes, device);
    }
    {
        PROFILE_SCOPE_HOST("fp:set:zero");
        arena.setZero();
    }

    memory_debug::record(arena.owns_memory() ? "forward" : "forward.aliased",
                         "ForwardPropagation::arena", arena.owns_memory() ? bytes : 0,
                         format("batch={},mode={}", forward.batch_size,
                                is_training(forward.mode) ? "training" : "inference"));
}

static void record_forward_pool_metrics(
    const ForwardPoolLayout& layout,
    const ForwardPropagationMode mode,
    const Index batch_size,
    const size_t recomputed_layers)
{
    if(layout.transient_bytes > 0)
        memory_debug::record("forward.transient_pool", "shared_block", layout.transient_bytes,
                             format("batch={}", batch_size));
    if(layout.overlaid_recompute_slots > 0)
        memory_debug::record("forward.training_recomputation", "overlaid_scratch_bytes",
                             layout.overlaid_scratch_bytes,
                             format("batch={},layers={}", batch_size,
                                    layout.overlaid_recompute_slots));

    if(!is_training(mode))
    {
        memory_debug::record("forward.inference_pool_analysis", "logical_persistent_bytes",
                             layout.logical_persistent_bytes, format("batch={}", batch_size));
        memory_debug::record("forward.inference_pool_analysis", "live_bytes_lower_bound",
                             layout.lower_bound_bytes, format("batch={}", batch_size));
        memory_debug::record("forward.inference_pool_analysis", "allocator_fragmentation_overhead",
                             layout.fragmentation_bytes, format("batch={}", batch_size));
        memory_debug::record("forward.inference_pool_analysis", "saved_bytes",
                             layout.logical_bytes - layout.activation_bytes,
                             format("batch={}", batch_size));
    }
    else if(recomputed_layers > 0)
    {
        const Index allocated_bytes = layout.activation_bytes + layout.transient_bytes;
        memory_debug::record("forward.training_recomputation", "logical_forward_bytes",
                             layout.logical_bytes, format("batch={}", batch_size));
        memory_debug::record("forward.training_recomputation", "allocated_forward_bytes",
                             allocated_bytes,
                             format("batch={},layers={}", batch_size, recomputed_layers));
        memory_debug::record("forward.training_recomputation", "saved_bytes",
                             layout.logical_bytes - allocated_bytes,
                             format("batch={}", batch_size));
    }
}

ForwardPropagation::ForwardPropagation(const Index new_batch_size,
                                       Network* new_network,
                                       const ForwardPropagationMode new_mode,
                                       InferenceShapePolicy new_shape_policy,
                                       const bool new_inputs_pre_scaled,
                                       const Index new_last_layer)
{
    set(new_batch_size, new_network, nullptr, new_mode,
        std::move(new_shape_policy), new_inputs_pre_scaled, new_last_layer);
}

ForwardPropagation::~ForwardPropagation()
{
    PROFILE_SCOPE_HOST("fp:dtor");
}

// A graph is planned at the first pass that runs it, so the cap it is planned
// under is that pass's propagation's, whichever propagations are alive.
void ForwardPropagation::update_conv_workspace_cap(const Index largest_layer_bytes)
{
    conv_workspace_cap = device::conv_workspace_auto_limit_bytes(largest_layer_bytes);
}

void ForwardPropagation::set(const Index new_batch_size,
                             Network* new_network,
                             Buffer* external_storage,
                             const ForwardPropagationMode new_mode,
                             InferenceShapePolicy new_shape_policy,
                             const bool new_inputs_pre_scaled,
                             const Index new_last_layer)
{
    set(new_batch_size, new_network, external_storage, new_mode,
        std::move(new_shape_policy), new_inputs_pre_scaled, new_last_layer, {}, false);
}

void ForwardPropagation::stage_position(DeviceStream stream)
{
#ifdef OPENNN_HAS_CUDA
    if (!position_pinned)
    {
        position_pinned.resize_bytes(Index(sizeof(int)));
        position_device.resize_bytes(Index(sizeof(int)), Device::CUDA);
    }

    *position_pinned.as<int>() = int(past_length);
    device::copy_async(position_device.data(),
                       position_pinned.data(),
                       Index(sizeof(int)),
                       device::CopyKind::HostToDevice, stream);
#else
    (void)stream;
#endif
}

void ForwardPropagation::enable_binary_logits(Buffer* shared_storage)
{
    reset_cuda_graph();
    binary_logits = {};
    binary_logits_layer = -1;
    if (!network || network->get_layers_number() == 0) return;
    const Index index = network->get_last_trainable_layer_index();
    if (index < 0) return;
    const auto* dense = dynamic_cast<const Dense*>(network->get_layers()[size_t(index)].get());
    if (!dense || !dense->exposes_binary_logits()) return;

    const Shape shape = Shape{batch_size}.append(dense->get_output_shape());
    const Type type = network->is_gpu() ? dense->get_compute_dtype() : Type::FP32;
    const Index bytes = get_aligned_bytes(shape.size(), type);
    if (shared_storage && shared_storage->get_device() == network->get_device()
        && shared_storage->byte_size() >= bytes)
        binary_logits_storage.set_view(shared_storage->data(), bytes, network->get_device());
    else
        binary_logits_storage.resize_bytes(bytes, network->get_device());
    binary_logits = TensorView(binary_logits_storage.data(), shape, type, network->get_device());
    binary_logits_layer = index;
}

vector<Index> ForwardPropagation::set(
    const Index new_batch_size,
    Network* new_network,
    Buffer* external_storage,
    const ForwardPropagationMode new_mode,
    const InferenceShapePolicy new_shape_policy,
    const bool new_inputs_pre_scaled,
    const Index new_last_layer,
    span<const MemoryPoolEntry> backward_entries,
    const bool joint_gradients)
{
    throw_if(!new_network, "neural network is not set.");
    if (is_training(new_mode))
    {
        throw_if(new_shape_policy.sequence_capacity > 0 || new_shape_policy.final_output_capacity > 0,
                 "ForwardPropagation::set: compact capacities are inference-only.");
        throw_if(!new_shape_policy.retained_output_layers.empty(),
                 "ForwardPropagation::set: retained outputs are inference-only; "
                 "training keeps every activation alive for the backward pass.");
    }

    // Set OpenMP and MKL team sizes before Eigen can initialize them implicitly.
    (void)get_threads_number();

    PROFILE_SCOPE_HOST("fp:set");

    reset_cuda_graph();

    batch_size = new_batch_size;
    network = new_network;
    mode = new_mode;
    past_length = 0;
    binary_logits = {};
    binary_logits_layer = -1;
    const Device device = network->get_device();
    binary_logits_storage.resize_bytes(0, device);

    staged_input_storage.clear();
    staged_inputs.clear();
    host_bf16_input_scratch.clear();
    external_inputs.clear();
    output_window.reset();
    restored_outputs.clear();

    const auto& layers = network->get_layers();
    const size_t layers_number = layers.size();
    inputs.assign(layers_number, {});
    slots.assign(layers_number, {});
    relu_backward_by_layer.assign(layers_number, ReluBackward::Pending);
    unwritten_outputs.clear();
    layer_pinned_storage.clear();
    layer_pinned_storage.resize(layers_number);

    position_staging_required = false;
    layer_state_storage.clear();
    layer_state_storage.reserve(layers_number);
    layer_session_state_storage = make_shared<vector<Buffer>>();
    layer_session_state_storage->reserve(layers_number);
    for (const auto& layer : layers)
    {
        if (!position_staging_required && layer && layer->uses_sequence_position())
            position_staging_required = true;
        layer_state_storage.emplace_back(device);
        layer_session_state_storage->emplace_back(device);
    }

    auto forward_specs = [&]
    {
        PROFILE_SCOPE_HOST("fp:set:specs");
        return network->get_forward_specs(batch_size);
    }();

    const auto& source_layers = network->get_source_layers();

    throw_if(source_layers.size() != layers_number,
             "ForwardPropagation::set: source layers size ({}) does not match layers number ({}).",
             source_layers.size(),
             layers_number);

    execution_start_layer = new_inputs_pre_scaled && !layers.empty() && layers.front()->skip_for_pre_scaled_input()
                          ? 1 : 0;

    throw_if(new_last_layer >= Index(layers_number),
             "ForwardPropagation::set: last layer {} is out of range (network has {} layers).",
             new_last_layer, layers_number);
    // A pass for a loss stops at the last layer the loss reads.
    execution_end_layer = new_last_layer >= 0 ? new_last_layer : Index(layers_number) - 1;

    if (execution_start_layer) forward_specs.front().clear();
    for (size_t i = size_t(execution_end_layer + 1); i < layers_number; ++i)
        forward_specs[i].clear();

    length_sources = find_length_sources(*network);
    valid_lengths.assign(device == Device::CPU ? length_sources.size() : 0, {});
    sequence_axis = find_sequence_axis(*network);
    const ForwardCapacities capacities = apply_inference_shape_policy(
        forward_specs, sequence_axis, network->get_input_shape(), new_shape_policy);
    sequence_capacity = capacities.sequence;
    final_output_capacity = capacities.output;
    final_output_layer = capacities.output_layer;

    plan_frozen_prefix();
    const size_t recomputed_layers = prepare_forward_slots(
        forward_specs, mode, first_trainable_layer, network->get_training_activation_recomputation(), recomputable_slots);
    const auto producers = resolve_producers(forward_specs, source_layers);

    ForwardPoolLayout pool;
    vector<Index> offsets;
    if (is_training(mode))
        offsets = plan_training_forward_pool(pool, *network, *this, forward_specs, producers,
                                             recomputable_slots, backward_entries, joint_gradients);
    else
        plan_inference_forward_pool(pool, *network, *this, forward_specs, producers,
                                    new_shape_policy, unwritten_outputs, only_scratch);

    allocate_forward_arena(*this, device, pool, external_storage);
    record_forward_pool_metrics(pool, mode, batch_size, recomputed_layers);

    update_conv_workspace_cap(bind_slots(
        forward_specs, producers, pool.slot_offsets, pool.transient_slot_offsets));

    capacity_inputs = inputs;
    capacity_slots = slots;
    active_sequence_length = sequence_capacity;

    if(new_shape_policy.final_output_capacity > 0)
        output_window.emplace(OutputWindow{Buffer{}, 0, 0});

    if(new_shape_policy.sequence_capacity > 0)
        set_active_sequence_length(sequence_capacity);
    if (new_shape_policy.capture_binary_logits)
        enable_binary_logits();

    return offsets;
}

void ForwardPropagation::restore_full_output(size_t layer)
{
    const TensorView& output = slots[layer].back();
    const void* const planned = output.get_data();
    Buffer& storage = restored_outputs.emplace_back(output.get_device());
    storage.resize_bytes(output.size() * type_bytes(output.get_type()), output.get_device());

    // The output and its one reader's views of it, as planned and at capacity.
    const auto rebind = [&](vector<vector<TensorView>>& views, size_t at)
    {
        if (at >= views.size()) return;
        for (TensorView& view : views[at])
            if (view.get_data() == planned)
                view = TensorView(storage.data(), view.get_shape(), view.get_type(), view.get_device());
    };
    rebind(slots, layer);
    rebind(capacity_slots, layer);
    rebind(inputs, layer + 1);
    rebind(capacity_inputs, layer + 1);

    unwritten_outputs[layer] = 1;
}

Index ForwardPropagation::bind_slots(
    const vector<vector<TensorSpec>>& forward_specs,
    const vector<Index>& producers,
    const vector<vector<Index>>& slot_offsets,
    const vector<vector<Index>>& transient_slot_offsets)
{
    const auto& layers = network->get_layers();
    const auto& source_layers = network->get_source_layers();
    uint8_t* const arena_base = arena.as<uint8_t>();

    Index max_layer_bytes = 0;

    for (size_t i = 0; i < size_t(execution_end_layer + 1); ++i)
    {
        const auto& specs = forward_specs[i];
        max_layer_bytes = max(max_layer_bytes, get_aligned_bytes(specs));

        slots[i].assign(specs.size() + 1, TensorView{});

        Index layer_logical_bytes = 0;
        for (size_t j = 0; j < specs.size(); ++j)
        {
            const auto& [shape, dtype] = specs[j];
            if (shape.empty()) continue;

            const bool transient = is_training(mode) && transient_slot_offsets[i][j] >= 0;
            const Index offset = transient ? transient_slot_offsets[i][j]
                                           : slot_offsets[i][j];
            throw_if(offset < 0,
                     "ForwardPropagation::set: no planned offset for layer {} slot {}.",
                     i, j);

            slots[i][j + 1] =
                TensorView(arena_base + offset, shape, dtype, arena.get_device());

            if (!transient) layer_logical_bytes += get_aligned_bytes(specs[j]);
        }

        if (layer_logical_bytes > 0)
            memory_debug::record("forward.layer",
                                 format("{}:{}", i, layers[i]->get_label()),
                                 layer_logical_bytes,
                                 format("batch={}", batch_size));

        const vector<Index>& sources = source_layers[i];
        inputs[i].assign(sources.size(), TensorView{});

        for (size_t j = 0; j < sources.size(); ++j)
        {
            const Index source = sources[j];
            const bool passthrough = source >= 0 && forward_specs[source].empty();
            const Index producer = passthrough ? producers[size_t(source)] : source;
            if (producer < 0)
            {
                external_inputs.emplace_back(i, j, size_t(-(producer + 1)));
                continue;
            }

            TensorView view = slots[producer].back();
            if (passthrough && !view.empty())
                view = view.reshape(Shape{view.get_shape()[0]}.append(layers[source]->get_output_shape()));
            inputs[i][j] = view;
        }
    }

    return max_layer_bytes;
}

uint64_t ForwardPropagation::get_parameters_version() const
{
    return network ? network->get_parameters_version() : 0;
}

uint64_t ForwardPropagation::get_states_version() const
{
    return network ? network->get_states_version() : 0;
}

void ForwardPropagation::plan_frozen_prefix()
{
    first_trainable_layer = is_training(mode) ? network->get_first_trainable_layer_index() : 0;
    training_run_versions = {};
}

void ForwardPropagation::start_training_run()
{
    training_run_versions = {get_parameters_version(), get_states_version()};
}

bool ForwardPropagation::cache_holds(size_t layer, const array<uint64_t, 2>& built) const noexcept
{
    if (!network || built[0] == 0) return false;

    // A layer unfrozen since the run began fails a training pass
    // (Network::forward_propagate) but not an inference one, which holds it
    // to the current versions.
    if (training_run_versions[0] != 0 && Index(layer) < first_trainable_layer
        && !network->get_layers()[layer]->get_is_trainable())
        return built[0] >= training_run_versions[0] && built[1] >= training_run_versions[1];

    return built == array<uint64_t, 2>{network->get_parameters_version(), network->get_states_version()};
}

static atomic<uint64_t> cache_invalidations{0};

uint64_t ForwardPropagation::get_cache_invalidations() noexcept
{
    return cache_invalidations.load(memory_order_relaxed);
}

void ForwardPropagation::count_cache_invalidation() noexcept
{
    cache_invalidations.fetch_add(1, memory_order_relaxed);
}

void ForwardPropagation::set_active_sequence_length(Index length)
{
    throw_if(length < 1 || length > sequence_capacity,
             "ForwardPropagation::set_active_sequence_length: length {} is "
             "outside [1, {}].",
             length, sequence_capacity);

    reset_cuda_graph();

    inputs = capacity_inputs;
    slots = capacity_slots;
    active_sequence_length = length;

    const auto shrink_sequence = [this, length](TensorView& view)
    {
        if (view.empty() || view.get_rank() < 2
            || view.get_shape()[1] != sequence_capacity)
            return;

        Shape active_shape = view.get_shape();
        active_shape.set_dimension(1, length);
        view = view.reshape_prefix(active_shape);
    };

    // Only the slots that follow the sequence axis shrink, and the inputs whose
    // source keeps it: another dimension 1 may equal the capacity by chance.
    const auto& source_layers = network->get_source_layers();
    for (size_t i = 0; i < slots.size(); ++i)
    {
        for (size_t j = 0; j < slots[i].size(); ++j)
            if (follows_sequence(sequence_axis[i], j, slots[i].size()))
                shrink_sequence(slots[i][j]);

        for (size_t j = 0; j < inputs[i].size(); ++j)
            if (source_layers[i][j] < 0 || sequence_axis[size_t(source_layers[i][j])] == KEEPS_SEQUENCE)
                shrink_sequence(inputs[i][j]);
    }

    if (output_window)
    {
        const Index count = min(final_output_capacity, length);
        set_output_sequence_window(length - count, count);
    }
}

void ForwardPropagation::share_session_state_from(
    const ForwardPropagation& source)
{
    throw_if(!network || network != source.network,
             "ForwardPropagation::share_session_state_from requires both "
             "propagations to execute the same network.");
    throw_if(mode != ForwardPropagationMode::Inference
             || source.mode != ForwardPropagationMode::Inference,
             "ForwardPropagation::share_session_state_from is inference-only.");
    throw_if(!layer_session_state_storage
             || !source.layer_session_state_storage
             || layer_session_state_storage->size()
                    != source.layer_session_state_storage->size(),
             "ForwardPropagation::share_session_state_from: layer counts do "
             "not match.");

    reset_cuda_graph();
    layer_session_state_storage = source.layer_session_state_storage;
}

void ForwardPropagation::set_output_sequence_window(Index start, Index count)
{
    throw_if(!output_window,
             "ForwardPropagation::set_output_sequence_window requires a "
             "compact final output capacity.");
    throw_if(start < 0 || count < 1
             || start + count > active_sequence_length,
             "ForwardPropagation::set_output_sequence_window: window [{}, {}) "
             "is outside the active sequence length {}.",
             start, start + count, active_sequence_length);
    throw_if(count > final_output_capacity,
             "ForwardPropagation::set_output_sequence_window: {} rows exceed "
             "the final output capacity {}.",
             count, final_output_capacity);
    throw_if(final_output_layer < 0
             || size_t(final_output_layer) >= inputs.size()
             || inputs[size_t(final_output_layer)].empty(),
             "ForwardPropagation::set_output_sequence_window: final layer has "
             "no input view.");

    reset_cuda_graph();

    TensorView& input = inputs[size_t(final_output_layer)].front();
    const TensorView& capacity_input =
        capacity_inputs[size_t(final_output_layer)].front();
    throw_if(capacity_input.empty() || capacity_input.get_rank() < 2,
             "ForwardPropagation::set_output_sequence_window: final layer "
             "input is not sequence-shaped.");

    const Shape& capacity_shape = capacity_input.get_shape();
    const Index row_bytes =
        capacity_shape.size() / capacity_shape[0] / capacity_shape[1]
        * type_bytes(capacity_input.get_type());

    OutputWindow& window = *output_window;
    window.start = start;
    window.count = count;

    Shape window_shape = capacity_shape;
    window_shape.set_dimension(1, count);

    if (batch_size == 1)
    {
        window.input.resize_bytes(0, capacity_input.get_device());
        input = TensorView(static_cast<char*>(capacity_input.get_data()) + start * row_bytes,
                           window_shape,
                           capacity_input.get_type(),
                           capacity_input.get_device());
    }
    else
    {
        window.input.resize_bytes(batch_size * count * row_bytes,
                                  capacity_input.get_device());
        input = TensorView(window.input.data(),
                           window_shape,
                           capacity_input.get_type(),
                           capacity_input.get_device());
    }

    TensorView& output = slots[size_t(final_output_layer)].back();
    const TensorView& capacity_output = capacity_slots[size_t(final_output_layer)].back();
    Shape output_shape = capacity_output.get_shape();
    output_shape.set_dimension(1, count);
    output = capacity_output.reshape_prefix(output_shape);
}

void ForwardPropagation::gather_output_window()
{
    if (!output_window || output_window->input.empty()) return;

    const OutputWindow& window = *output_window;

    const TensorView& capacity_input =
        capacity_inputs[size_t(final_output_layer)].front();

    const Shape& capacity_shape = capacity_input.get_shape();
    const Index sequence = capacity_shape[1];
    const Index row_bytes = capacity_shape.size() / capacity_shape[0]
                          / sequence * type_bytes(capacity_input.get_type());
    const Index window_bytes = window.count * row_bytes;

    for (Index sample = 0; sample < batch_size; ++sample)
        device::copy_async(
            static_cast<char*>(window.input.data()) + sample * window_bytes,
            static_cast<const char*>(capacity_input.get_data())
                + (sample * sequence + window.start) * row_bytes,
            window_bytes,
            device::copy_kind(capacity_input.get_device(), capacity_input.get_device()),
            device::get_compute_stream());
}

TensorView ForwardPropagation::get_layer_outputs(const Index layer) const
{
    if (!network || layer < 0 || layer > execution_end_layer || size_t(layer) >= slots.size())
        return {};

    const auto& layer_slots = slots[size_t(layer)];
    if (!layer_slots.empty() && !layer_slots.back().empty())
        return layer_slots.back();

    if (size_t(layer) >= inputs.size() || inputs[size_t(layer)].empty())
        return {};

    TensorView input = inputs[size_t(layer)].front();
    if (!input.empty())
        input = input.reshape(Shape{input.get_shape()[0]}.append(
            network->get_layers()[size_t(layer)]->get_output_shape()));
    return input;
}

TensorView ForwardPropagation::get_last_trainable_layer_outputs() const
{
    return network
        ? get_layer_outputs(network->get_last_trainable_layer_index())
        : TensorView{};
}

SequenceLengths ForwardPropagation::input_sequence_lengths(size_t layer, size_t input_ordinal) const
{
    if (length_sources.empty() || layer >= network->get_source_layers().size()) return {};
    const auto& sources = network->get_source_layers()[layer];
    if (input_ordinal >= sources.size()) return {};

    const Index source = sources[input_ordinal];
    if (source < 0 || size_t(source) >= length_sources.size()) return {};
    const Index embedding = length_sources[source];
    if (embedding < 0) return {};
    const Buffer& state = layer_state_storage[embedding];
    if (state.get_device() == Device::CUDA) return {nullptr, state.as<int>()};
    const auto& lengths = valid_lengths[embedding];
    return {lengths.empty() ? nullptr : &lengths, nullptr};
}

TensorView ForwardPropagation::get_outputs() const
{
    if (!network) return {};

    const Index last = Index(network->get_layers_number()) - 1;
    TensorView output = get_layer_outputs(last);
    return output.empty() ? get_last_trainable_layer_outputs() : output;
}

void ForwardPropagation::set_cuda_graph(bool enabled)
{
    use_cuda_graph = enabled;
    cuda_graph_failed = false;
    if (!enabled) reset_cuda_graph();
}

void ForwardPropagation::reset_cuda_graph() noexcept
{
    graph_exec.reset();
    captured_inputs.clear();
    captured_versions = {};
    graph_warmed_up = false;
    graph_requirements = {};
}

const char* ForwardPropagation::get_cuda_graph_status() const noexcept
{
    if (!use_cuda_graph) return "off";
    if (cuda_graph_failed) return "failed";
    return graph_exec ? "captured" : "warming";
}

Index ForwardPropagation::get_cuda_graph_workspace_bytes() const noexcept
{
    Index bytes = 0;
    for (const Buffer& buffer : graph_workspaces) bytes += buffer.byte_size();
    return bytes;
}

bool ForwardPropagation::cuda_graph_workspaces_need_growth() const noexcept
{
    for (size_t i = 0; i < graph_workspaces.size(); ++i)
        if (graph_requirements[i] > graph_workspaces[i].byte_size()) return true;
    return false;
}

#ifdef OPENNN_HAS_CUDA

void ForwardPropagation::run_resident(const vector<TensorView>& gpu_inputs)
{
    // Folded normalization and packed recurrent weights depend on these versions.
    if (graph_exec && captured_versions != array<uint64_t, 2>{get_parameters_version(), get_states_version()})
        graph_exec.reset();

    // Host staging synchronizes the stream and must run outside capture.
    if (!graph_exec && use_cuda_graph && !cuda_graph_failed && ranges::all_of(gpu_inputs, &TensorView::is_cuda))
        return warm_up_and_capture(gpu_inputs);

    const auto same_view = [](const TensorView& a, const TensorView& b)
    {
        return a.get_data() == b.get_data() && a.get_type() == b.get_type()
            && a.get_device() == b.get_device() && a.get_shape() == b.get_shape();
    };

    // A one-off input can run eagerly without discarding the usual graph.
    if (!graph_exec || !ranges::equal(gpu_inputs, captured_inputs, same_view))
        return network->forward_propagate(gpu_inputs, *this, ForwardPropagationMode::Inference);

    PROFILE_SCOPE_HOST("inference:graph_launch");
    // The copy from this pinned slot is already part of the graph.
    if (position_pinned) *position_pinned.as<int>() = int(past_length);
    device::launch_graph(graph_exec, device::get_compute_stream());
}

void ForwardPropagation::warm_up_and_capture(const vector<TensorView>& gpu_inputs)
{
    const auto run = [&] { network->forward_propagate(gpu_inputs, *this, ForwardPropagationMode::Inference); };
    {
        device::CudaGraphWorkspaceScope measure(graph_requirements);
        run();
    }
    if (!exchange(graph_warmed_up, true)) return;

    const auto restore_profiler = profiler::pause();
    // Release the warmup buffers before allocating stable ones to avoid doubling peak memory.
    release_thread_workspaces();
    const auto views = prepare_cuda_graph_workspaces();
    const DeviceStream stream = device::get_compute_stream();
    try
    {
        device::synchronize(stream);
        device::CudaAllocationGrowthGuard guard(true);
        device::CudaGraphWorkspaceScope stable(graph_requirements, &views);

        // Let vendor libraries initialize on these exact addresses outside capture.
        run();
        device::synchronize(stream);
        device::capture_graph(graph_exec, stream, run);
        captured_inputs = gpu_inputs;
        captured_versions = {get_parameters_version(), get_states_version()};
    }
    catch (const exception& error)
    {
        // Keep the larger requirements and retry on the next call.
        graph_exec.reset();
        if (cuda_graph_workspaces_need_growth()) return;

        reset_cuda_graph();
        cuda_graph_failed = true;
        logging::warning() << "Network::calculate_outputs_resident: cuda graph capture "
                           "unavailable (" << error.what() << "); continuing eager.\n";
        return;
    }
    release_thread_workspaces();
}

device::GraphWorkspaceViews ForwardPropagation::prepare_cuda_graph_workspaces()
{
    device::GraphWorkspaceViews views{};
    for (size_t i = 0; i < views.size(); ++i)
    {
        Buffer& buffer = graph_workspaces[i];
        const Index growth = graph_requirements[i] - buffer.byte_size();
        if (growth > 0)
        {
            buffer.grow_to(graph_requirements[i]);
            memory_debug::record("forward.graph_workspace", device::graph_workspace_labels[i],
                                 growth, format("batch={}", batch_size));
        }
        views[i] = {buffer.data(), buffer.byte_size()};
    }
    return views;
}

#endif

}
