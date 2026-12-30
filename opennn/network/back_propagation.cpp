// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/network/back_propagation.h"
#include "opennn/network/layers/layer_registry.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/core/memory_pool.h"
#include "opennn/training/loss.h"
#include "opennn/network/network.h"
#include "opennn/core/tensor_operations.h"
#include "opennn/core/memory_debug.h"

namespace opennn
{

Index BackPropagation::DeltaLayout::resolve(Index layer) const
{
    return layer >= 0 && passthrough_sources[layer] >= 0 ? passthrough_sources[layer] : layer;
}

// A shared delta lives until the earlier source reads it. The later one
// must leave it intact and have no other contribution to accumulate.
Index BackPropagation::DeltaLayout::shared_input_source(const Network& network, size_t layer,
                                                       const vector<TensorSpec>& specs, Index first) const
{
    const auto& sources = network.get_source_layers()[layer];
    if (specs.size() != 2 || sources.size() != 2 || sources[0] == sources[1]
        || specs[0].shape.empty() || specs[1] != specs[0]
        || !network.get_layers()[layer]->allows_input_delta_alias())
        return -1;

    const Index earlier = min(resolve(sources[0]), resolve(sources[1]));
    if (earlier < first) return -1;

    const size_t later = size_t(max(sources[0], sources[1]));
    return network.get_consumer_edges()[later].size() == 1
        && network.get_layers()[later]->preserves_output_delta_during_backward() ? earlier : -1;
}

BackPropagation::BackPropagation(const Index new_batch_size, Loss& new_loss)
{
    set(new_batch_size, new_loss);
}

Network* BackPropagation::get_network() const
{
    return loss ? loss->get_network() : nullptr;
}

const Network& BackPropagation::require_network() const
{
    throw_if(!loss, "BackPropagation: loss is not set.");

    const Network* const network = loss->get_network();
    throw_if(!network, "BackPropagation: the loss has no neural network.");

    return *network;
}

BackPropagation::DeltaLayout BackPropagation::prepare(Index batch, Loss& objective, bool joint)
{
    batch_size = batch;
    loss = &objective;
    const Network& network = require_network();
    throw_if(network.get_training_type() == Type::INT8,
             "INT8 is inference-only; training requires FP32 or BF16.");

    const auto& layers = network.get_layers();
    layer_scratch_storage.clear();
    layer_scratch_storage.reserve(layers.size());
    planned_trainability.resize(layers.size());
    for (size_t i = 0; i < layers.size(); ++i)
    {
        layer_scratch_storage.emplace_back(network.get_device());
        planned_trainability[i] = layers[i]->get_is_trainable();
    }
    validated_network = &network;
    validated_trainability_version = network.trainability_version;
    output_delta_layer_index = network.get_last_trainable_layer_index();
    return build_delta_layout(objective, batch, joint);
}

void BackPropagation::set(const Index new_batch_size, Loss& new_loss)
{
    const auto layout = prepare(new_batch_size, new_loss, false);
    setup_gradient(nullptr, nullptr, {});
    const Network& network = require_network();
    memory_debug::record_pool_lifetimes(
        "backward", layout.lifetimes,
        format("first_trainable={},last_trainable={},layers={}",
               network.get_first_trainable_layer_index(),
               output_delta_layer_index,
               network.get_layers_number()));

    const MemoryPoolPlan pool_plan = plan_memory_pool_best(layout.lifetimes);

    arena.resize_bytes(pool_plan.peak_bytes, network.get_device());
    arena.setZero();
    memory_debug::record("backward", "BackPropagation::arena", pool_plan.peak_bytes,
                         format("batch={},planner=best", batch_size));
    memory_debug::record("backward.arena_analysis", "live_bytes_lower_bound",
                         pool_plan.lower_bound_live_bytes,
                         format("batch={},entries={}", batch_size, layout.entries.size()));
    memory_debug::record("backward.arena_analysis", "allocator_fragmentation_overhead",
                         pool_plan.fragmentation_bytes(),
                         format("batch={},entries={}", batch_size, layout.entries.size()));

    bind_deltas(layout, pool_plan.byte_offsets, arena);
}

// Consumers are already bound in reverse layer order, including passthrough chains.
void BackPropagation::bind_consumer_deltas(const Network& network, const DeltaLayout& layout, size_t layer)
{
    const auto& edges = network.get_consumer_edges()[layer];
    if (edges.empty()) return;

    const auto input_delta = [&](size_t consumer, size_t input) -> TensorView
    {
        if (layout.passthrough_sources[consumer] >= 0) return output_deltas[consumer];
        return input + 1 < slots[consumer].size() ? slots[consumer][input + 1] : TensorView{};
    };

    TensorView& destination = output_deltas[layer];
    if (edges.size() == 1)
    {
        const auto [consumer, input] = edges.front();
        const TensorView delta = input_delta(consumer, input);
        if (delta.empty()) return;
        const Shape shape = Shape{batch_size}.append(network.get_layers()[layer]->get_output_shape());
        destination = TensorView(delta.get_data(), shape, delta.get_type(), delta.get_device());
        return;
    }

    const auto [consumer, input] = layout.reusable_consumer_deltas[layer];
    if (consumer != SIZE_MAX) destination = slots[consumer][input + 1];
    if (!destination.get_data()) return;

    auto& deltas = consumer_deltas[layer];
    deltas.reserve(edges.size());
    for (const auto& [reader, slot] : edges)
    {
        const TensorView delta = input_delta(reader, slot);
        deltas.push_back(delta.get_data() && delta.size() == destination.size()
            ? TensorView(delta.get_data(), destination.get_shape(), delta.get_type(), delta.get_device())
            : TensorView{});
    }

    // Edges are in layer order. Only the first consumer can add the other's
    // delta as it writes the destination, since it runs last in backward.
    const auto [writer, slot] = edges.front();
    if (edges.size() != 2 || writer >= edges[1].first
        || deltas[0].get_data() != destination.get_data()
        || !deltas[1].get_data() || deltas[1].get_data() == destination.get_data()
        || slot >= input_delta_addends[writer].size() || !network.get_layers()[writer]->folds_input_delta_addend(slot))
        return;

    input_delta_addends[writer][slot] = deltas[1];
    deltas.clear();
}

const TensorView& BackPropagation::input_delta_addend(size_t layer, size_t input) const noexcept
{
    static const TensorView empty;
    if (layer >= input_delta_addends.size() || input >= input_delta_addends[layer].size())
        return empty;
    return input_delta_addends[layer][input];
}

static Index gradient_storage_bytes(const Network& network)
{
    // A standalone backward can be set before the network owns its weights.
    const Index count = network.get_parameters_buffer_size();
    return count ? count * Index(sizeof(float)) : get_aligned_bytes(network.get_parameter_specs(), Type::FP32);
}

void BackPropagation::setup_gradient(
    Buffer* external_gradient,
    Buffer* external_arena,
    span<const Index> gradient_arena_offsets)
{
    const Network& network = require_network();
    const Device device = network.get_device();
    gradient_bytes = gradient_storage_bytes(network);

    // set() can reuse the same addresses for a different arrangement of views.
    network.linked_gradients = nullptr;
    joint_gradient_arena = !gradient_arena_offsets.empty();
    layer_gradient_views.assign(planned_trainability.size(), TensorView{});
    gradient_slices.clear();
    inactive_gradient_segments.clear();
    gradient_padding.clear();
    fuse_gradient_padding = false;

    if (joint_gradient_arena)
    {
        throw_if(!external_arena, "BackPropagation: joint gradient offsets require an arena.");
        return bind_joint_gradient(*external_arena, gradient_arena_offsets);
    }

    if (external_gradient)
    {
        throw_if(external_gradient->get_device() != device || external_gradient->byte_size() < gradient_bytes,
                 "BackPropagation: offered {} gradient bytes on device {}, expected {} on device {}.",
                 external_gradient->byte_size(), int(external_gradient->get_device()), gradient_bytes, int(device));
        gradient.set_view(external_gradient->data(), gradient_bytes, device);
    }
    else
        gradient.resize_bytes(gradient_bytes, device);

    gradient.setZero();

    // Frozen layers keep their zeros for optimizers that read the full gradient.
    float* const values = gradient.as<float>();
    const auto trained = network.get_parameter_ranges(
        [&](Index layer) { return planned_trainability[size_t(layer)]; });

    for (const Network::ParameterRange& range : trained)
        gradient_slices.push_back({TensorView(values + range.offset, Shape{range.size}, Type::FP32, device),
                                   range.offset});

    memory_debug::record(external_gradient ? "backward.aliased" : "backward",
                         "BackPropagation::gradient", external_gradient ? 0 : gradient_bytes,
                         format("batch={}", batch_size));

    link_parameter_gradients();
}

// The joint arena holds the gradient of every layer inside the trainable
// range; only the trained layers get slices.
void BackPropagation::bind_joint_gradient(const Buffer& external_arena, span<const Index> gradient_arena_offsets)
{
    const Network& network = require_network();
    const Device device = network.get_device();
    const auto& layers = network.get_layers();
    const Index first = network.get_first_trainable_layer_index();

    throw_if(external_arena.get_device() != device,
             "BackPropagation::setup_gradient: joint gradient arena is on "
             "device {}, expected {}.",
             int(external_arena.get_device()), int(device));

    gradient.resize_bytes(0, device);
    auto* const base = static_cast<uint8_t*>(external_arena.data());
    Index parameter_offset = 0;
    size_t entry = 0;
    bool can_fuse = device == Device::CUDA;

    for (size_t layer = 0; layer < layers.size(); ++layer)
    {
        const Index count = layers[layer]->get_linked_parameters_size();
        const Index offset = parameter_offset;
        parameter_offset += count;
        if (!count || Index(layer) < first || Index(layer) > output_delta_layer_index) continue;

        const Index bytes = count * Index(sizeof(float));
        throw_if(entry >= gradient_arena_offsets.size(),
                 "BackPropagation: missing joint gradient offset for layer {}.", layer);
        const Index arena_offset = gradient_arena_offsets[entry++];
        throw_if(arena_offset < 0 || arena_offset > external_arena.byte_size() - bytes,
                 "BackPropagation: layer {} gradient ({} bytes at {}) is outside the {}-byte arena.",
                 layer, bytes, arena_offset, external_arena.byte_size());

        TensorView& values = layer_gradient_views[layer];
        values = TensorView(base + arena_offset, Shape{count}, Type::FP32, device);
        if (!planned_trainability[layer]) continue;

        gradient_slices.push_back({values, offset});
        auto& padding = gradient_padding.emplace_back();

        // Keep the explicit zeroes for consumers such as clipping that read
        // the whole slice. Adam and SGD can mask the same gaps when loading.
        Index next = 0;
        for (const TensorView& parameter : as_const(*layers[layer]).get_parameter_views())
        {
            const Index size = parameter.size();
            const Index begin = next + size;
            next += get_aligned_size(size);
            if (next == begin) continue;

            inactive_gradient_segments.emplace_back(values.as<float>() + begin, Shape{next - begin}, Type::FP32, device);
            if (!can_fuse) continue;

            if (padding.second_end || next > numeric_limits<int>::max())
                can_fuse = false;
            else if (!padding.end)
                padding = {int(begin), int(next)};
            else
                padding = {padding.begin, padding.end, int(begin), int(next)};
        }
    }

    throw_if(entry != gradient_arena_offsets.size(),
             "BackPropagation: got {} joint gradient offsets, expected {}.", gradient_arena_offsets.size(), entry);
    if (!can_fuse || inactive_gradient_segments.empty()) gradient_padding.clear();

    throw_if(parameter_offset != network.get_parameters_buffer_size(),
             "BackPropagation::setup_gradient: planned {} parameter-gradient "
             "elements, expected {}.",
             parameter_offset,
             network.get_parameters_buffer_size());

    memory_debug::record("backward.aliased",
                         "BackPropagation::gradient", 0,
                         format("batch={},logical_mib={:.2f},slices={}",
                                batch_size,
                                double(gradient_bytes) / (1024.0 * 1024.0),
                                gradient_slices.size()));

    link_parameter_gradients();
}

void BackPropagation::clear_inactive_gradients()
{
    if (fuse_gradient_padding) return;
    for (const TensorView& segment : inactive_gradient_segments)
        segment.setZero();
}

static void bind_gradient_views(const Network& network, Buffer& gradient,
                                span<TensorView> views, Index gradient_bytes, bool joint)
{
    const auto& layers = network.get_layers();
    throw_if(gradient_bytes != gradient_storage_bytes(network) || (!joint && gradient.byte_size() != gradient_bytes),
             "BackPropagation: the gradient size changed; set it again.");
    const Device device = joint ? network.get_device() : gradient.get_device();
    float* next = gradient.as<float>();
    for (size_t i = 0; i < layers.size(); ++i)
    {
        float* const begin = joint ? static_cast<float*>(views[i].get_data()) : next;
        next = layers[i]->link_gradients(begin, device);
        // The contiguous layout is defined by the slots just linked.
        if (!joint)
            views[i] = next == begin ? TensorView{} : TensorView(begin, Shape{Index(next - begin)}, Type::FP32, device);
        else if (begin)
            throw_if(next != begin + views[i].size(),
                     "BackPropagation: unexpected gradient extent for layer {}.", i);
    }
    if (!joint && !gradient.empty())
        throw_if(next != gradient.as<float>() + gradient.size_in_floats(),
                 "BackPropagation: gradient size does not match the network.");
}

const Network& BackPropagation::check_trainability()
{
    const Network& network = require_network();
    if (validated_network == &network && validated_trainability_version == network.trainability_version)
        return network;

    // Each context has its own mask. Restoring it makes that context usable again.
    const auto& layers = network.get_layers();

    throw_if(planned_trainability.size() != layers.size(),
             "BackPropagation: the network has {} layers and this BackPropagation was set "
             "for {}; set it again.",
             layers.size(), planned_trainability.size());

    for (size_t i = 0; i < layers.size(); ++i)
        throw_if(planned_trainability[i] != uint8_t(layers[i]->get_is_trainable()),
                 "BackPropagation: layer {} was frozen or unfrozen after this BackPropagation "
                 "was set; trainability changes apply when it is set again, as at the next train().",
                 layers[i]->get_label());

    validated_network = &network;
    validated_trainability_version = network.trainability_version;
    return network;
}

void BackPropagation::link_parameter_gradients()
{
    const Network& network = check_trainability();
    // Two batches can share the arena but place their gradients at different offsets.
    const void* layout = has_joint_gradient_arena() ? layer_gradient_views.data() : gradient.data();
    if (layout == network.linked_gradients && layout) return;

    network.linked_gradients = nullptr;
    bind_gradient_views(network, gradient, layer_gradient_views, gradient_bytes, joint_gradient_arena);
    network.linked_gradients = layout;
}

// Resolve passthrough chains in layer order. A layer reading an external
// input ends its own chain, including tokenizers inside the trainable range.
static vector<Index> find_passthrough_sources(const Network& network, Index batch,
                                              const vector<vector<TensorSpec>>& specs,
                                              Index first, Index last)
{
    const auto& layers = network.get_layers();
    vector<Index> passthrough(layers.size(), -1);
    for (size_t i = 0; i < layers.size(); ++i)
    {
        const auto& sources = network.get_source_layers()[i];
        if (specs[i].empty() && layers[i]->get_forward_specs(batch).empty())
        {
            const Index source = sources.empty() ? -1 : sources.front();
            passthrough[i] = source < 0 ? Index(i) : passthrough[source] >= 0 ? passthrough[source] : source;
        }

        if (Index(i) < first || Index(i) > last) continue;
        const bool external = passthrough[i] >= 0 && sources.size() == 1 && sources.front() < 0;
        throw_if(!external && !layers[i]->can_train(),
                 "BackPropagation: layer {} has no backward pass and lies inside the trainable range; "
                 "freeze the layers after it, or every layer before it.",
                 layers[i]->get_label());
        throw_if(layers[i]->get_tied_weight().source,
                 "BackPropagation: layer {} is a tied projection, which is inference-only; "
                 "freeze it and every layer before it.",
                 layers[i]->get_label());
        if (passthrough[i] >= 0) continue;

        for (size_t input = 0; input < sources.size(); ++input)
        {
            Index source = sources[input];
            if (source < first) continue;
            if (passthrough[source] >= 0) source = passthrough[source];
            throw_if(source >= first && passthrough[source] < 0
                     && (input >= specs[i].size() || specs[i][input].shape.empty()),
                     "BackPropagation: layer {} passes no delta back to {}; unfreeze it, "
                     "or freeze every layer before it.",
                     layers[i]->get_label(), layers[source]->get_label());
        }
    }
    return passthrough;
}

BackPropagation::DeltaLayout BackPropagation::build_delta_layout(
    const Loss& objective, const Index batch, const bool joint)
{
    throw_if(!objective.get_network(), "BackPropagation: the loss has no neural network.");
    const Network& network = *objective.get_network();
    const auto& layers = network.get_layers();
    const auto [first, last] = network.get_trainable_range();
    throw_if(last < 0, "BackPropagation: no layer is trainable; unfreeze a layer before training.");

    const auto specs = network.get_backward_specs(batch);
    DeltaLayout layout;
    layout.passthrough_sources = find_passthrough_sources(network, batch, specs, first, last);
    layout.reusable_consumer_deltas.resize(layers.size(), {SIZE_MAX, SIZE_MAX});
    layout.slot_counts.reserve(layers.size());
    for (const auto& row : specs) layout.slot_counts.push_back(row.size() + 1);

    const Type dtype = network.get_activation_type();
    const auto loss_layers = objective.get_output_delta_layer_indices();
    for (Index layer : loss_layers)
        throw_if(layer < first || layer > last,
                 "Loss output-delta layer {} is outside the trainable range [{}, {}]; unfreeze it.",
                 layer, first, last);

    // In a shared arena the backward follows the forward steps.
    const Index start = joint ? backward_step(network.get_layers_number(), last) : 0;
    const auto add_delta = [&](Index layer, size_t slot, const TensorSpec& spec,
                               Index begin, Index end, bool shared_inputs = false)
    {
        layout.entries.push_back({layer, slot, spec, shared_inputs});
        layout.lifetimes.push_back({get_aligned_bytes(spec), start + begin, start + end});
    };

    const Shape output = Shape{batch}.append(layers[last]->get_output_shape());
    if (output.size() > 0 && !objective.output_delta_overwrites_outputs())
        add_delta(last, 0, {output, dtype}, 0, last - layout.resolve(last));

    for (Index i = first; i <= last; ++i)
    {
        const auto& sources = network.get_source_layers()[i];
        const Index step = last - i;
        const Index earlier = layout.shared_input_source(network, size_t(i), specs[i], first);
        if (earlier >= 0)
        {
            add_delta(i, 1, specs[i][0], step, last - earlier, true);
            continue;
        }

        for (size_t slot = 0; slot < specs[i].size(); ++slot)
        {
            const auto& spec = specs[i][slot];
            const Index source = slot < sources.size() ? layout.resolve(sources[slot]) : i;
            if (!spec.shape.empty() && source >= first)
                add_delta(i, slot + 1, spec, step, last - source);
        }
    }

    // Only branches and detached loss outputs can need their own output delta.
    for (Index i = first; i < last; ++i)
    {
        const auto& edges = network.get_consumer_edges()[i];
        if (edges.size() == 1 || (edges.empty() && ranges::find(loss_layers, i) == loss_layers.end())) continue;

        const Shape output_shape = layers[i]->get_output_shape();
        const Shape shape = Shape{batch}.append(output_shape);
        const auto reusable = ranges::find_if(edges, [&](const auto& edge)
        {
            const auto [consumer, input] = edge;
            return input < specs[consumer].size() && specs[consumer][input].shape == shape;
        });
        if (reusable != edges.end())
            layout.reusable_consumer_deltas[i] = *reusable;
        else if (!output_shape.empty())
            add_delta(i, 0, {shape, dtype}, edges.empty() ? 0 : last - i, last - layout.resolve(i));
    }
    return layout;
}

vector<MemoryPoolEntry> BackPropagation::make_co_planned_lifetimes(Loss& objective, Index batch)
{
    return build_delta_layout(objective, batch, true).lifetimes;
}

void BackPropagation::append_gradient_lifetimes(vector<MemoryPoolEntry>& entries) const
{
    const Network& network = require_network();
    const auto& layers = network.get_layers();
    const Index layers_number = network.get_layers_number();
    const Index first_layer = network.get_first_trainable_layer_index();
    const Index last_layer = output_delta_layer_index;
    const Index optimizer_step = 2 * layers_number;

    // A layer writes its gradient in its own backward step, and a consumer wired
    // to apply its ReLU writes its bias gradient in the consumer's earlier step.
    vector<Index> first_write(layers.size());
    for (size_t layer = 0; layer < layers.size(); ++layer)
        first_write[layer] = backward_step(layers_number, Index(layer));

    for (Index consumer = max(first_layer, Index(0)); consumer <= last_layer; ++consumer)
        if (const auto* dense = dynamic_cast<const Dense*>(layers[size_t(consumer)].get());
            dense && dense->single_output_relu_fusion_wired())
        {
            Index& write = first_write[size_t(dense->get_relu_source_layer())];
            write = min(write, backward_step(layers_number, consumer));
        }

    entries.reserve(entries.size() + layers.size());

    for (Index i = max(first_layer, Index(0)); i <= last_layer; ++i)
    {
        const Layer& layer = *layers[size_t(i)];
        const Index bytes = layer.get_linked_parameters_size() * Index(sizeof(float));
        if (!bytes) continue;

        // A frozen layer's backward writes no gradient but zeros over the gamma
        // and beta its normalization pass wrote, and no later step reads them.
        entries.push_back({
            bytes,
            first_write[size_t(i)],
            layer.get_is_trainable() ? optimizer_step : backward_step(layers_number, i)
        });
    }
}

void BackPropagation::bind_deltas(const DeltaLayout& layout, span<const Index> byte_offsets, Buffer& storage)
{
    const Network& network = require_network();
    throw_if(byte_offsets.size() != layout.entries.size(),
             "BackPropagation::bind_deltas: got {} byte offsets for {} delta "
             "entries; the forward co-plan and this layout disagree.",
             byte_offsets.size(), layout.entries.size());

    const size_t count = layout.slot_counts.size();
    output_deltas.assign(count, {});
    slots.assign(count, {});
    input_delta_addends.assign(count, {});
    consumer_deltas.assign(count, {});
    for (size_t i = 0; i < count; ++i)
    {
        slots[i].resize(layout.slot_counts[i]);
        input_delta_addends[i].resize(layout.slot_counts[i] - 1);
    }

    auto* const base = storage.as<uint8_t>();
    Index shared_bytes = 0;
    for (size_t i = 0; i < layout.entries.size(); ++i)
    {
        const auto& [layer, slot, spec, shared_inputs] = layout.entries[i];
        TensorView& delta = slot ? slots[layer][slot] : output_deltas[layer];
        delta = TensorView(base + byte_offsets[i], spec.shape, spec.dtype, storage.get_device());
        if (shared_inputs)
        {
            slots[layer][2] = delta;
            shared_bytes += layout.lifetimes[i].bytes;
        }
    }

    if (shared_bytes > 0)
        memory_debug::record("backward.delta_alias", "residual_input_delta_bytes", shared_bytes,
                             format("batch={}", batch_size));

    // The last trainable layer already has its delta from the loss.
    const Index first = network.get_first_trainable_layer_index();
    for (Index i = output_delta_layer_index - 1; i >= first; --i)
        bind_consumer_deltas(network, layout, size_t(i));
}

void BackPropagation::accumulate_output_deltas(size_t layer_index)
{
    const auto& deltas = consumer_deltas[layer_index];
    if (deltas.empty()) return;

    TensorView& destination = output_deltas[layer_index];
    if (!destination.get_data()) return;

    auto first = std::ranges::find_if(deltas, [&](const TensorView& delta)
    {
        return delta.get_data() == destination.get_data();
    });

    if (first == deltas.end())
        first = std::ranges::find_if(deltas, [](const TensorView& delta) { return delta.get_data() != nullptr; });

    if (first == deltas.end())
        return destination.setZero();

    if (first->get_data() != destination.get_data())
        copy(*first, destination);

    for (const TensorView& delta : deltas)
    {
        if (&delta == &*first || !delta.get_data() || delta.get_data() == destination.get_data())
            continue;

        if (destination.is_cuda())
            add(destination, delta, destination);
        else
            destination.as_vector() += delta.as_vector();
    }
}

TensorView& BackPropagation::get_output_delta()
{
    throw_if(output_deltas.empty(),
             "BackPropagation::get_output_delta: deltas are not bound.");
    return output_deltas[output_delta_layer_index];
}

const TensorView& BackPropagation::get_output_delta() const
{
    throw_if(output_deltas.empty(),
             "BackPropagation::get_output_delta: deltas are not bound.");
    return output_deltas[output_delta_layer_index];
}

}
