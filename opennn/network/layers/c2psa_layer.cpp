// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/network/layers/c2psa_layer.h"
#include "opennn/network/layers/layer_registry.h"
#include "opennn/core/device_backend.h"
#include "opennn/core/random_utilities.h"

namespace opennn
{

// Copies `columns` columns of every row of source, from source_column on, into
// destination from destination_column on. A row is the views' last dimension,
// so the two differ in width but hold the same number of rows.
static void copy_columns(const TensorView& source, Index source_column,
                         const TensorView& destination, Index destination_column, Index columns)
{
    const size_t element = size_t(type_bytes(source.get_type()));
    const size_t source_pitch = size_t(source.flat_columns()) * element;
    const size_t destination_pitch = size_t(destination.flat_columns()) * element;
    const size_t width = size_t(columns) * element;
    const Index rows = source.flat_rows();
    const auto* from = static_cast<const char*>(source.get_data()) + size_t(source_column) * element;
    auto* to = static_cast<char*>(destination.get_data()) + size_t(destination_column) * element;

#ifdef OPENNN_HAS_CUDA
    if (source.is_cuda())
        return CHECK_CUDA(cudaMemcpy2DAsync(to, destination_pitch, from, source_pitch, width, size_t(rows),
                                            cudaMemcpyDeviceToDevice, device::get_compute_stream()));
#endif

    #pragma omp parallel for schedule(static) if(rows * columns >= 65536)
    for (Index row = 0; row < rows; ++row)
        memcpy(to + size_t(row) * destination_pitch, from + size_t(row) * source_pitch, width);
}

C2PSA::C2PSA(const Shape& new_input_shape, const string& new_label)
    : Layer(LayerType::C2PSA, Trainability::Trainable)
{
    set(new_input_shape, new_label);
}

void C2PSA::set(const Shape& new_input_shape, const string& new_label)
{
    mark_parameter_layout_changed();
    check_input_rank(new_input_shape);
    // Attention runs over the first half of the channels while the second
    // half passes through beside it, so the two halves must match.
    throw_if(new_input_shape.dim_or_zero(2) % 2 != 0,
             "C2PSA layer needs an even channel count (got {}).", new_input_shape[2]);
    input_shape = new_input_shape;
    set_label(new_label);
}

vector<TensorSpec> C2PSA::get_forward_specs(Index batch_size) const
{
    if (input_shape.empty()) return {};
    const Index tokens = input_shape[0] * input_shape[1];
    const Index C      = input_shape[2];
    const TensorSpec projection{{batch_size, tokens, C / 2}, compute_dtype};
    return {
        projection, projection, projection,
        {{batch_size, tokens, tokens}, compute_dtype},
        projection,
        {{batch_size, tokens, C}, compute_dtype},
        {projection.shape, compute_dtype, ForwardSlotKind::Transient},
        {Shape{batch_size}.append(input_shape), compute_dtype},
    };
}

vector<TensorSpec> C2PSA::get_backward_specs(Index batch_size) const
{
    if (input_shape.empty()) return {};
    const Index tokens = input_shape[0] * input_shape[1];
    const Index channels = input_shape[2];
    const Index half_channels = channels / 2;
    // The scratch holds the attention delta and the deltas of the attended
    // values, the concatenation, the three heads and the split input, one
    // after another: per token, the sum of their widths.
    return {
        {Shape{batch_size}.append(input_shape), compute_dtype},
        {Shape{batch_size, tokens, tokens + channels + 5 * half_channels}, compute_dtype},
    };
}

vector<ParameterSlot> C2PSA::parameter_slots()
{
    const Index channels = input_shape.dim_or_zero(2);
    if (channels < 2) return {};

    const Index half_c = channels / 2;
    const TensorSpec projection{{half_c, half_c}, compute_dtype};

    return {
        {&Wq,   &dWq,   projection},
        {&Wk,   &dWk,   projection},
        {&Wv,   &dWv,   projection},
        {&Wout, &dWout, {{channels, channels}, compute_dtype}},
    };
}

void C2PSA::set_parameters_glorot()
{
    if (Wq.empty()) return;
    const Index channels = input_shape[2];
    const Index half_c = channels / 2;
    const float lqkv   = glorot_limit(half_c, half_c);
    const float lout   = glorot_limit(channels, channels);
    set_random_uniform(Wq  .as_vector(), -lqkv, lqkv);
    set_random_uniform(Wk  .as_vector(), -lqkv, lqkv);
    set_random_uniform(Wv  .as_vector(), -lqkv, lqkv);
    set_random_uniform(Wout.as_vector(), -lout, lout);
}

void C2PSA::forward_propagate(ForwardPropagation& fp, size_t layer, ForwardPropagationMode)
{
    vector<TensorView>& slots = fp.slots[layer];
    const TensorView& x = fp.inputs[layer][Input];

    const Index rows   = x.get_shape()[0] * input_shape[0] * input_shape[1];
    const Index C      = input_shape[2];
    const Index half_c = C / 2;
    const float scale  = 1.0f / sqrtf(float(half_c));

    copy_columns(x, 0, slots[Split], 0, half_c);
    copy_columns(x, half_c, slots[Concatenated], half_c, half_c);

    // One half-width square weight applied to every token. The three
    // projections differ only in the weight and the destination.
    const TensorView split = slots[Split].reshape({rows, half_c});
    const auto project = [&](const TensorView& weight, size_t head)
    {
        TensorView projection = slots[head].reshape({rows, half_c});
        multiply(split, Transpose::No, weight, Transpose::No, projection);
    };

    project(Wq, Query);
    project(Wk, Key);
    project(Wv, Value);

    multiply(slots[Query], Transpose::No, slots[Key], Transpose::Yes, slots[AttentionWeights], scale);
    softmax(slots[AttentionWeights]);
    multiply(slots[AttentionWeights], Transpose::No, slots[Value], Transpose::No, slots[ForwardScratch]);

    copy_columns(slots[ForwardScratch], 0, slots[Concatenated], 0, half_c);

    TensorView output = slots[Output].reshape({rows, C});
    multiply(slots[Concatenated].reshape({rows, C}), Transpose::No, Wout, Transpose::No, output);
}

void C2PSA::back_propagate(ForwardPropagation& fp, BackPropagation& bp, size_t layer) const
{
    // A frozen layer computes the input delta alone, and none when its input
    // comes from outside the trainable range.
    const bool trains = get_is_trainable();
    if (!trains && (bp.slots[layer].size() <= InputDelta || !bp.slots[layer][InputDelta].get_data())) return;

    const vector<TensorView>& slots = fp.slots[layer];
    const TensorView& delta_out = bp.output_deltas[layer];
    const TensorView& delta_in  = bp.slots[layer][InputDelta];
    const TensorView& scratch   = bp.slots[layer][BackwardScratch];

    const Index B      = delta_out.get_shape()[0];
    const Index tokens = input_shape[0] * input_shape[1];
    const Index rows   = B * tokens;
    const Index C      = input_shape[2];
    const Index half_c = C / 2;
    const float scale  = 1.0f / sqrtf(float(half_c));

    auto* cursor = static_cast<char*>(scratch.get_data());
    const auto carve = [&](const Shape& shape)
    {
        TensorView view(cursor, shape, scratch.get_type(), scratch.get_device());
        cursor += view.byte_size();
        return view;
    };

    const Shape head{B, tokens, half_c};
    TensorView d_A   = carve({B, tokens, tokens});
    TensorView d_ao  = carve(head);
    TensorView d_cat = carve({rows, C});
    TensorView dQ    = carve(head);
    TensorView dK    = carve(head);
    TensorView dV    = carve(head);
    TensorView d_xa  = carve({rows, half_c});

    const TensorView d_out = delta_out.reshape({rows, C});

    multiply(d_out, Transpose::No, Wout, Transpose::Yes, d_cat);

    if (trains)
    {
        TensorView output_weight_gradient = dWout;
        multiply(slots[Concatenated].reshape({rows, C}), Transpose::Yes, d_out, Transpose::No,
                 output_weight_gradient);
    }

    copy_columns(d_cat, 0, d_ao, 0, half_c);

    multiply(slots[AttentionWeights], Transpose::Yes, d_ao, Transpose::No, dV);
    multiply(d_ao, Transpose::No, slots[Value], Transpose::Yes, d_A);
    softmax_backward(slots[AttentionWeights], d_A, scale);
    multiply(d_A, Transpose::No, slots[Key], Transpose::No, dQ);
    multiply(d_A, Transpose::Yes, slots[Query], Transpose::No, dK);

    // Each weight gradient is its head delta against the shared split input;
    // the three calls differ only in those two views.
    const TensorView split = slots[Split].reshape({rows, half_c});
    const auto weight_gradient = [&](const TensorView& head_delta, TensorView gradient)
    {
        multiply(split, Transpose::Yes, head_delta.reshape({rows, half_c}), Transpose::No, gradient);
    };

    if (trains)
    {
        weight_gradient(dQ, dWq);
        weight_gradient(dK, dWk);
        weight_gradient(dV, dWv);
    }

    if (!delta_in.get_data()) return;

    // The three head deltas fold back through their weights into one sum,
    // so only the first product overwrites it.
    const auto fold = [&](const TensorView& head_delta, const TensorView& weight, float beta)
    {
        multiply(head_delta.reshape({rows, half_c}), Transpose::No, weight, Transpose::Yes, d_xa, 1.0f, beta);
    };

    fold(dQ, Wq, 0.0f);
    fold(dK, Wk, 1.0f);
    fold(dV, Wv, 1.0f);

    copy_columns(d_xa, 0, delta_in, 0, half_c);
    copy_columns(d_cat, half_c, delta_in, half_c, half_c);
}

} // namespace opennn
