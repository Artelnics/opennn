// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/network/layers/upsampling_layer.h"
#include "opennn/network/layers/layer_registry.h"
#include "opennn/core/json.h"
#ifdef OPENNN_HAS_CUDA
#include "opennn/network/layers/kernel_upsampling.cuh"
#endif

namespace opennn
{

void Upsampling::forward_propagate(ForwardPropagation& fp, size_t layer, ForwardPropagationMode)
{
    upsample(fp.inputs[layer][Input], fp.slots[layer][Output].as<float>(), input_shape[2]);
}

void Upsampling::upsample(const TensorView& input, float* output, Index output_channels) const
{
    const Index batch_size = input.get_shape()[0];
    const Index input_height = input_shape[0];
    const Index input_width = input_shape[1];
    const Index channels = input_shape[2];

#ifdef OPENNN_HAS_CUDA
    if (input.is_cuda())
        return upsampling_forward_cuda(to_int(batch_size), to_int(input_height), to_int(input_width),
                                       to_int(channels), to_int(scale_factor),
                                       input.as<float>(), output, to_int(output_channels));
#endif

    const Index out_w = input_width * scale_factor;
    const float* src = input.as<float>();

    const size_t ch_bytes = size_t(channels) * sizeof(float);

    const Index rows_count = batch_size * input_height * scale_factor;

    #pragma omp parallel for
    for (Index row = 0; row < rows_count; ++row)
    {
        const float* in_row = src + (row / scale_factor) * input_width * channels;
        float* out_row = output + row * out_w * output_channels;
        for (Index ow = 0; ow < out_w; ++ow)
            memcpy(out_row + ow * output_channels, in_row + (ow / scale_factor) * channels, ch_bytes);
    }
}

void Upsampling::back_propagate(ForwardPropagation&, BackPropagation& bp, size_t layer) const
{
    const TensorView& output_delta = bp.output_deltas[layer];
    TensorView& input_delta = bp.slots[layer][InputDelta];
    if (input_delta.empty()) return;

    const Index batch_size = input_delta.get_shape()[0];
    const Index input_height = input_shape[0];
    const Index input_width = input_shape[1];
    const Index channels = input_shape[2];

#ifdef OPENNN_HAS_CUDA
    if (output_delta.is_cuda())
        return upsampling_backward_cuda(to_int(batch_size), to_int(input_height), to_int(input_width),
                                        to_int(channels), to_int(scale_factor),
                                        output_delta.as<float>(), input_delta.as<float>());
#endif

    const Index out_w = input_width * scale_factor;
    const float* delta = output_delta.as<float>();
    float* in_delta = input_delta.as<float>();

    const Index rows_count = batch_size * input_height;

    #pragma omp parallel for
    for (Index row = 0; row < rows_count; ++row)
    {
        for (Index iw = 0; iw < input_width; ++iw)
        {
            float* in_ptr = in_delta + (row * input_width + iw) * channels;
            fill_n(in_ptr, channels, 0.0f);

            for (Index dh = 0; dh < scale_factor; ++dh)
                for (Index dw = 0; dw < scale_factor; ++dw)
                {
                    const float* out_ptr =
                        delta + ((row * scale_factor + dh) * out_w + iw * scale_factor + dw) * channels;
                    for (Index c = 0; c < channels; ++c)
                        in_ptr[c] += out_ptr[c];
                }
        }
    }
}

Upsampling::Upsampling(const Shape& new_input_shape, Index new_scale_factor, const string& new_label)
    : Layer(LayerType::Upsampling)
{
    set(new_input_shape, new_scale_factor, new_label);
}

Shape Upsampling::get_output_shape() const
{
    if (input_shape.empty()) return {};
    return { input_shape[0] * scale_factor, input_shape[1] * scale_factor, input_shape[2] };
}

void Upsampling::set(const Shape& new_input_shape,
                     Index new_scale_factor,
                     const string& new_label)
{
    check_input_rank(new_input_shape);

    input_shape = new_input_shape;
    set_scale_factor(new_scale_factor);
    set_label(new_label);
}

void Upsampling::set_scale_factor(Index new_scale_factor)
{
    throw_if(new_scale_factor < 1, "Upsampling: scale_factor must be >= 1.");
    scale_factor = new_scale_factor;
}

void Upsampling::read_JSON_body(const Json* root)
{
    set_scale_factor(read_json_index(root, "ScaleFactor"));
}

void Upsampling::write_JSON_body(Json& json) const
{
    json.set("ScaleFactor", scale_factor);
}

}
