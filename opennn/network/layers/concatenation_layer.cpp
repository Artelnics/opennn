// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/network/layers/concatenation_layer.h"
#include "opennn/network/layers/upsampling_layer.h"
#include "opennn/network/layers/layer_registry.h"
#include "opennn/core/json.h"
#include "opennn/core/string_utilities.h"
#ifdef OPENNN_HAS_CUDA
#include "opennn/network/layers/kernel_concat.cuh"
#endif

namespace opennn
{

// Forward joins the slices along the last axis. Backward copies the same
// ranges in reverse, skipping inputs that do not need a gradient. The slice
// `skipped`, whose channels another layer writes, is left as it is.
template<bool Join>
static void copy_channels(const TensorView& combined, span<const TensorView> slices, span<const Index> channels,
                          size_t skipped = SIZE_MAX)
{
    const Index pixels = combined.flat_rows();
    const Index width = combined.flat_columns();
    float* const data = combined.as<float>();
#ifdef OPENNN_HAS_CUDA
    if (combined.is_cuda())
    {
        // One launch for up to ConcatSlices::capacity slices.
        ConcatSlices group;
        Index offset = 0;
        for (size_t i = 0; i < slices.size(); ++i)
        {
            const Index first = offset;
            offset += channels[i];
            if (i == skipped || (!Join && slices[i].empty())) continue;

            group.data[group.count] = slices[i].as<float>();
            group.channels[group.count] = to_int(channels[i]);
            group.offset[group.count] = to_int(first);
            if (++group.count < ConcatSlices::capacity) continue;

            concat_slices_cuda<Join>(pixels, to_int(width), group, data);
            group.count = 0;
        }
        if (group.count > 0) concat_slices_cuda<Join>(pixels, to_int(width), group, data);
        return;
    }
#endif

    #pragma omp parallel for
    for (Index pixel = 0; pixel < pixels; ++pixel)
    {
        float* row = data + pixel * width;
        for (size_t i = 0; i < slices.size(); ++i)
        {
            const Index count = channels[i];
            if (Join && i != skipped)
                memcpy(row, slices[i].as<float>() + pixel * count, count * sizeof(float));
            else if (!Join && !slices[i].empty())
                memcpy(slices[i].as<float>() + pixel * count, row, count * sizeof(float));
            row += count;
        }
    }
}

// Checks every input against the output, then copies all but `computed`.
static void join_inputs(span<const TensorView> inputs, const TensorView& output, span<const Index> input_channels,
                        size_t computed = SIZE_MAX)
{
    throw_if(inputs.size() != input_channels.size(), "Concatenation: input count mismatch.");

    const Index pixels = output.flat_rows();
    for (size_t i = 0; i < inputs.size(); ++i)
        throw_if(inputs[i].size() != pixels * input_channels[i],
                 "Concatenation: input {} holds {} values, not {} pixels of {} channels.",
                 i, inputs[i].size(), pixels, input_channels[i]);

    copy_channels<true>(output, inputs, input_channels, computed);
}

void Concatenation::forward_propagate(ForwardPropagation& fp, size_t layer, ForwardPropagationMode)
{
    join_inputs(fp.inputs[layer], fp.slots[layer][Output], input_channels);
}

bool Concatenation::forward_propagate_with_upsampling(ForwardPropagation& fp, size_t layer,
                                                      const Upsampling& upsampling, size_t upsampling_layer) const
{
    const auto& inputs = fp.inputs[layer];
    const size_t slice = size_t(ranges::find(inputs, fp.slots[upsampling_layer][Output].get_data(),
                                             &TensorView::get_data) - inputs.begin());
    if (slice >= input_channels.size() || upsampling.get_output_shape().back() != input_channels[slice])
        return false;

    const TensorView& output = fp.slots[layer][Output];
    join_inputs(inputs, output, input_channels, slice);
    const Index first = accumulate(input_channels.begin(), input_channels.begin() + ptrdiff_t(slice), Index(0));
    upsampling.upsample(fp.inputs[upsampling_layer][Input], output.as<float>() + first, output.flat_columns());
    return true;
}

void Concatenation::back_propagate(ForwardPropagation&, BackPropagation& bp, size_t layer) const
{
    const auto deltas = span(bp.slots[layer]).subspan(InputDelta);
    if (ranges::all_of(deltas, &TensorView::empty)) return;
    copy_channels<false>(bp.output_deltas[layer], deltas, input_channels);
}

Concatenation::Concatenation(const Shape& new_input_shape,
                             const vector<Index>& per_input_channels,
                             const string& new_label)
    : Layer(LayerType::Concatenation)
{
    set(new_input_shape, per_input_channels, new_label);
}

Shape Concatenation::get_output_shape() const
{
    if (input_shape.empty()) return {};
    const Index total_channels = accumulate(input_channels.begin(), input_channels.end(), Index(0));
    return { input_shape[0], input_shape[1], total_channels };
}

vector<TensorSpec> Concatenation::get_backward_specs(Index batch_size) const
{
    vector<TensorSpec> specs(input_channels.size());
    ranges::transform(input_channels, specs.begin(),
                      [&](const Index channels) -> TensorSpec
                      { return { Shape{batch_size, input_shape[0], input_shape[1], channels}, compute_dtype }; });
    return specs;
}

void Concatenation::set(const Shape& new_input_shape,
                        const vector<Index>& per_input_channels,
                        const string& new_label)
{
    check_input_rank(new_input_shape);
    throw_if(ranges::any_of(per_input_channels, [](Index channels) { return channels <= 0; }),
             "Concatenation layer needs a positive channel count for every input.");

    input_shape = new_input_shape;
    input_channels = per_input_channels;
    set_label(new_label);
}

void Concatenation::read_JSON_body(const Json* root)
{
    set(input_shape,
        parse_number_list<Index>(read_json_string(root, "InputChannels"), "InputChannels"),
        label);
}

void Concatenation::write_JSON_body(Json& json) const
{
    json.set("InputChannels", vector_to_string(input_channels, " "));
}

}
