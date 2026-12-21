// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/core/device_backend.h"
#include "opennn/core/string_utilities.h"
#include "opennn/core/tensor_operations.h"
#include "opennn/network/forward_propagation.h"
#include "opennn/network/layers/multihead_attention_layer.h"
#include "opennn/network/layers/layer_registry.h"

namespace opennn
{

MultiHeadAttention::MultiHeadAttention(const Shape& new_input_shape,
                                       Index new_heads_number,
                                       const string& new_name)
    : MultiHeadAttention(new_input_shape, new_input_shape, new_heads_number, new_name)
{
    cross_attention = false;
}

MultiHeadAttention::MultiHeadAttention(const Shape& new_query_dimensions,
                                       const Shape& new_source_dimensions,
                                       Index new_heads_number,
                                       const string& new_name)
    : Layer(LayerType::MultiHeadAttention)
{
    cross_attention = true;

    operators = {&value_projection, &key_projection, &query_projection,
                 &attention, &output_projection};

    throw_if(new_query_dimensions[1] != new_source_dimensions[1],
             "embedding dimension must be the same for query and source.");

    set(new_query_dimensions[0],
        new_source_dimensions[0],
        new_query_dimensions[1],
        new_heads_number,
        CausalMask::No,
        new_name);
}

Shape MultiHeadAttention::get_input_shape() const noexcept
{
    return { query_sequence_length, embedding_dimension };
}

Index MultiHeadAttention::packed_projections_number() const noexcept
{
    if (heads_number <= 0 || compute_device != Device::CUDA) return 0;
    if (cross_attention) return 2;
    return query_sequence_length == source_sequence_length ? 3 : 0;
}

vector<TensorSpec> MultiHeadAttention::get_forward_specs(Index batch_size) const
{
    const Index head_dimension = get_head_dimension();
    const Index max_seq = max(query_sequence_length, source_sequence_length);

    const auto attention_scratch = attention.forward_scratch_specs(batch_size);
    const auto sdpa_state = attention.sdpa_state_specs(batch_size);

    const TensorSpec query_heads{{batch_size, heads_number, query_sequence_length, head_dimension},
                                 compute_dtype};
    const TensorSpec source_heads{{batch_size, heads_number, source_sequence_length, head_dimension},
                                  compute_dtype};

    // Packed projections are viewed into ProjectionPack, so their own slots
    // stay unplanned.
    const Index packed = packed_projections_number();

    return {
        packed == 3 ? TensorSpec{} : query_heads,
        packed > 0 ? TensorSpec{} : source_heads,
        attention_scratch[0],
        attention_scratch[1],
        {{batch_size, query_sequence_length, embedding_dimension},           compute_dtype},
        packed > 0 ? TensorSpec{} : source_heads,
        {{batch_size, max_seq, embedding_dimension},                         compute_dtype},
        attention.sdpa_qkv_pack_spec(batch_size),
        sdpa_state[0],
        sdpa_state[1],
        sdpa_state[2],
        sdpa_state[3],
        {attention.dropout.active() && !attention.use_sdpa
            ? Shape{batch_size, heads_number, query_sequence_length, source_sequence_length}
            : Shape{}, Type::INT8},
        packed > 0
            ? TensorSpec{{packed * batch_size, heads_number, source_sequence_length, head_dimension},
                         compute_dtype}
            : TensorSpec{},
        {{batch_size, query_sequence_length, embedding_dimension},           compute_dtype},
    };
}

void MultiHeadAttention::bind_projection_pack(ForwardPropagation& forward_propagation,
                                              size_t layer) const
{
    auto& slots = forward_propagation.slots[layer];
    const TensorView& pack = slots[ProjectionPack];
    const Index packed = packed_projections_number();
    if (pack.empty() || packed == 0) return;

    const Shape& shape = pack.get_shape();
    const Shape heads_shape{shape[0] / packed, shape[1], shape[2], shape[3]};
    const Index slice_bytes = heads_shape.size() * Index(type_bytes(pack.get_type()));
    uint8_t* const base = static_cast<uint8_t*>(pack.get_data());

    const auto slice = [&](Index index) {
        return TensorView(base + index * slice_bytes, heads_shape, pack.get_type(), pack.get_device());
    };

    // The order the projections' parameters are laid out in, so that one
    // stride walks the weights, the biases and the outputs alike.
    slots[Value] = slice(0);
    slots[Key] = slice(1);
    if (packed == 3) slots[Query] = slice(2);
}

bool MultiHeadAttention::project_packed(ForwardPropagation& forward_propagation, size_t layer) const
{
    auto& slots = forward_propagation.slots[layer];
    const TensorView& pack = slots[ProjectionPack];
    const Index packed = packed_projections_number();
    if (pack.empty() || packed == 0 || !pack.is_cuda()) return false;

    const std::array<const MultiHeadProjectionOperator*, 3> projections{
        &value_projection, &key_projection, &query_projection};

    for (Index index = 0; index < packed; ++index)
    {
        const MultiHeadProjectionOperator& projection = *projections[size_t(index)];
        if (!projection.use_bias || !projection.weight_scale.empty() || projection.tied_transposed
            || projection.transposed_inference_active
            || projection.fused_activation != ActivationFunction::Identity)
            return false;
    }

    const auto& input_views = forward_propagation.inputs[layer];
    const TensorView& source = input_views[min(size_t(1), input_views.size() - 1)];
    if (source.get_rank() != 3 || source.get_shape()[1] != source_sequence_length
        || source.get_shape()[2] != embedding_dimension)
        return false;

    const Index batch_size = source.get_shape()[0];
    if (batch_size * packed != pack.get_shape()[0]) return false;

    // The heads, interleaved, are the products themselves.
    const Index rows = batch_size * source_sequence_length;
    const std::array<size_t, 3> head_slots{Value, Key, Query};
    std::array<TensorView, 3> weights, biases, outputs;
    for (size_t index = 0; index < size_t(packed); ++index)
    {
        weights[index] = projections[index]->weights;
        biases[index] = projections[index]->bias;
        outputs[index] = slots[head_slots[index]].reshape({rows, embedding_dimension});
    }

    const size_t count = size_t(packed);
    return linear_forward_batched(source.reshape({rows, embedding_dimension}),
                                  span<const TensorView>(weights.data(), count),
                                  span<const TensorView>(biases.data(), count),
                                  span<const TensorView>(outputs.data(), count));
}

// Neither way wins everywhere: on an RTX 3060 Laptop the packed launch ran a
// 512-wide transformer 4-10% faster in bf16 at 1 and 8 sequences, and slower
// on some fp32 shapes. Each pack shape is therefore timed once both ways,
// outside capture, and the faster kept; until then it runs packed.
bool MultiHeadAttention::packing_pays(ForwardPropagation& forward_propagation, size_t layer,
                                      const function<void()>& project_separately) const
{
#ifdef OPENNN_HAS_CUDA
    const TensorView& pack = forward_propagation.slots[layer][ProjectionPack];
    if (pack.empty() || packed_projections_number() == 0 || !pack.is_cuda()) return false;

    using PackShape = pair<Shape, Type>;
    static thread_local vector<pair<PackShape, int>> choices;
    return device::kept_choice(choices, PackShape{pack.get_shape(), pack.get_type()}, 1, [&]
    {
        return device::fastest_variant(project_separately,
                                       [&](int) { return project_packed(forward_propagation, layer); }, 1) == 0
            ? 1 : 0;
    }) != 0;
#else
    (void)forward_propagation; (void)layer; (void)project_separately;
    return false;
#endif
}

void MultiHeadAttention::forward_propagate(ForwardPropagation& forward_propagation, size_t layer,
                                           ForwardPropagationMode pass)
{
    bind_projection_pack(forward_propagation, layer);

    const auto project = [&](bool with_query)
    {
        value_projection.forward_propagate(forward_propagation, layer, pass);
        key_projection.forward_propagate(forward_propagation, layer, pass);
        if (with_query) query_projection.forward_propagate(forward_propagation, layer, pass);
    };

    const auto& inputs = forward_propagation.inputs[layer];
    const bool interleaved = heads_interleaved(value_projection.interleaved_heads,
                                               inputs[min(size_t(1), inputs.size() - 1)], pass);
    const bool packed = interleaved
        && packing_pays(forward_propagation, layer, [&] { project(packed_projections_number() == 3); })
        && project_packed(forward_propagation, layer);
    if (!packed)
        project(true);
    else if (cross_attention)
        query_projection.forward_propagate(forward_propagation, layer, pass);

    attention.forward_propagate(forward_propagation, layer, pass);
    output_projection.forward_propagate(forward_propagation, layer, pass);
}

vector<TensorSpec> MultiHeadAttention::get_backward_specs(Index batch_size) const
{
    const Index head_dimension = get_head_dimension();

    vector<TensorSpec> specs = {
        {{batch_size, query_sequence_length, embedding_dimension},                  compute_dtype},
        {{batch_size, source_sequence_length, embedding_dimension},                 compute_dtype},
        attention.backward_scratch_spec(batch_size),
        {{batch_size, heads_number, source_sequence_length, head_dimension},        compute_dtype},
        {{batch_size, query_sequence_length, embedding_dimension},                  compute_dtype},
        {{batch_size, heads_number, query_sequence_length, head_dimension},         compute_dtype},
        {{batch_size, heads_number, source_sequence_length, head_dimension},        compute_dtype},
    };

    const auto sdpa_scratch = attention.sdpa_gradient_scratch_specs(batch_size);
    specs.insert(specs.end(), sdpa_scratch.begin(), sdpa_scratch.end());

    return specs;
}

void MultiHeadAttention::set(Index new_query_sequence_length,
                             Index new_source_sequence_length,
                             Index new_embedding_dimension,
                             Index new_heads_number,
                             CausalMask new_use_causal_mask,
                             const string& new_label)
{
    query_sequence_length  = new_query_sequence_length;
    source_sequence_length = new_source_sequence_length;
    embedding_dimension    = new_embedding_dimension;
    heads_number           = new_heads_number;

    set_label(new_label);

    if (new_heads_number == 0 && new_embedding_dimension == 0)
        return;

    throw_if(new_heads_number <= 0, "Heads number must be greater than 0.");

    throw_if(new_embedding_dimension % new_heads_number != 0,
             "The embedding dimension must be divisible by the number of heads.");

    const Index head_dimension = get_head_dimension();

    query_projection.set(embedding_dimension, heads_number, head_dimension, compute_dtype);
    key_projection  .set(embedding_dimension, heads_number, head_dimension, compute_dtype);
    value_projection.set(embedding_dimension, heads_number, head_dimension, compute_dtype);
    output_projection.set(embedding_dimension, embedding_dimension, compute_dtype);

    attention.set(heads_number, head_dimension,
                  query_sequence_length, source_sequence_length,
                  new_use_causal_mask, compute_dtype);

    apply_sdpa_choice();

    const auto configure_projection = [&](MultiHeadProjectionOperator& projection,
                                           size_t output_slot, size_t delta_slot,
                                           size_t input_view, bool accumulate_source)
    {
        projection.input_slots = {Input};
        projection.output_slots = {output_slot};
        projection.output_delta_slots = {delta_slot};
        projection.scratch_slot = TransposeScratch;
        projection.input_view_index = input_view;
        projection.input_delta_slot_self = InputQueryDelta;
        projection.input_delta_slot_cross = input_view == 0 ? InputQueryDelta : InputSourceDelta;
        projection.accumulate_input_delta_self = input_view != 0;
        projection.accumulate_input_delta_cross = accumulate_source;
    };
    // Query starts the shared self-attention delta; key starts the cross-attention source delta.
    configure_projection(query_projection, Query, QueryHeadDelta, 0, false);
    configure_projection(key_projection, Key, KeyHeadDelta, 1, false);
    configure_projection(value_projection, Value, ValueHeadDelta, 1, true);

    attention.input_slots  = {Query, Key, Value, Input};
    attention.output_slots = {AttentionWeights, AttentionWeightsDropped};
    attention.scratch_slot = TransposeScratch;
    attention.attention_output_slot = ConcatenatedAttentionOutputs;
    attention.output_delta_slots = {AttentionWeightDelta, QueryHeadDelta, KeyHeadDelta, ValueHeadDelta};
    attention.sdpa_gradient_slot = SdpaOutputGradBF16;
    attention.sdpa_qkv_pack_slot = SdpaQkvPack;
    attention.sdpa_state_slot = SdpaStats;
    attention.dropout_mask_slot = DropoutMask;
    attention.concatenated_output_delta_slot = ConcatenatedOutputDelta;

    output_projection.input_slots  = {ConcatenatedAttentionOutputs};
    output_projection.output_slots = {Output};
    output_projection.output_delta_slots = {OutputDelta};
    output_projection.input_delta_slots  = {ConcatenatedOutputDelta};

}

const Index MultiHeadAttention::default_sdpa_min_sequence_length =
    Index(env_int_or("OPENNN_SDPA_MIN_SEQUENCE", 192));

bool MultiHeadAttention::should_use_sdpa() const
{
    if (!sdpa_auto) return false;
    if (!AttentionOperator::sdpa_supported(compute_dtype, compute_device)) return false;
    if (attention.head_dimension % 8 != 0) return false;

    if (attention.zero_padded_queries) return false;

    const Index shorter = min(query_sequence_length, source_sequence_length);
    return shorter >= sdpa_min_sequence_length;
}

void MultiHeadAttention::apply_sdpa_choice()
{
    attention.use_sdpa = should_use_sdpa();
    attention.interleaved_heads = attention.use_sdpa;
    for (auto* proj : {&query_projection, &key_projection, &value_projection})
        proj->interleaved_heads = attention.use_sdpa;
}

void MultiHeadAttention::set_zero_padded_queries(bool new_zero_padded_queries)
{
    attention.zero_padded_queries = new_zero_padded_queries;
    apply_sdpa_choice();
}

void MultiHeadAttention::set_sdpa_auto(bool new_sdpa_auto)
{
    sdpa_auto = new_sdpa_auto;
    apply_sdpa_choice();
}

void MultiHeadAttention::set_sdpa_min_sequence_length(Index new_threshold)
{
    sdpa_min_sequence_length = new_threshold;
    apply_sdpa_choice();
}

void MultiHeadAttention::apply_input_shape(const Shape& new_input_shape)
{
    throw_if(new_input_shape.get_rank() != 2,
             "MultiHeadAttention input shape must have rank 2.");

    if (heads_number <= 0)
    {
        query_sequence_length  = new_input_shape[0];
        source_sequence_length = new_input_shape[0];
        embedding_dimension    = new_input_shape[1];
        return;
    }

    const Index new_source_sequence_length =
        source_sequence_length > 0 ? source_sequence_length : new_input_shape[0];

    set(new_input_shape[0],
        new_source_sequence_length,
        new_input_shape[1],
        heads_number,
        attention.use_causal_mask ? CausalMask::Yes : CausalMask::No,
        label);
}

void MultiHeadAttention::on_compute_dtype_changed()
{
    if (heads_number <= 0) return;

    set(query_sequence_length,
        source_sequence_length,
        embedding_dimension,
        heads_number,
        attention.use_causal_mask ? CausalMask::Yes : CausalMask::No,
        label);
}

void MultiHeadAttention::read_JSON_body(const Json* root_element)
{
    const Index new_source_sequence_length = read_json_index(root_element, "SourceSequenceLength");
    const Index new_heads_number = read_json_index(root_element, "HeadsNumber");
    const CausalMask new_use_causal_mask = read_json_bool(root_element, "CausalMask")
        ? CausalMask::Yes
        : CausalMask::No;

    cross_attention = read_json_bool(root_element, "CrossAttention",
                                     new_source_sequence_length != query_sequence_length);

    set(query_sequence_length,
        new_source_sequence_length,
        embedding_dimension,
        new_heads_number, new_use_causal_mask, get_label());

    set_zero_padded_queries(read_json_bool(root_element, "ZeroPaddedQueries", attention.zero_padded_queries));
    set_dropout_rate(read_json_float(root_element, "DropoutRate", attention.dropout.rate));
    set_sdpa_auto(read_json_bool(root_element, "SdpaAuto", sdpa_auto));
    set_sdpa_min_sequence_length(Index(read_json_index(root_element, "SdpaMinSequenceLength", sdpa_min_sequence_length)));
}

void MultiHeadAttention::write_JSON_body(JsonWriter& printer) const
{
    write_json(printer, {
        {"SourceSequenceLength", source_sequence_length},
        {"CrossAttention", cross_attention},
        {"HeadsNumber", heads_number},
        {"CausalMask", attention.use_causal_mask},
        {"ZeroPaddedQueries", attention.zero_padded_queries},
        {"DropoutRate", attention.dropout.rate},
        {"SdpaAuto", sdpa_auto},
        {"SdpaMinSequenceLength", sdpa_min_sequence_length}
    });
}

}
