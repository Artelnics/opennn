// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/network/layers/pooling_layer.h"
#include "opennn/network/layers/kernel_pooling.cuh"
#include "opennn/network/layers/layer_registry.h"
#include "opennn/core/enum_map.h"
#include "opennn/core/device_backend.h"

namespace opennn
{

namespace {

// One pass over a batch of NHWC images.
struct PoolGeometry
{
    Index batch, height, width, channels;
    Index out_height, out_width;
    Index pool_height, pool_width;
    Index row_stride, column_stride;
    Index padding_height, padding_width;
};

// The window of one output pixel: it starts at input row top and column left,
// and its rows [row_begin, row_end) and columns [column_begin, column_end)
// fall inside the image; the rest of it is padding.
struct PoolWindow
{
    Index top, row_begin, row_end;
    Index left, column_begin, column_end;
};

// Visits the windows of one output row from left to right.
template<typename Visit>
void for_each_pool_window(const PoolGeometry& g, Index out_row, Visit&& visit)
{
    const Index top = out_row * g.row_stride - g.padding_height;
    const Index row_begin = max(Index(0), -top);
    const Index row_end = min(g.pool_height, g.height - top);

    for (Index out_column = 0; out_column < g.out_width; ++out_column)
    {
        const Index left = out_column * g.column_stride - g.padding_width;
        visit(out_column, PoolWindow{top, row_begin, row_end,
                                     left, max(Index(0), -left), min(g.pool_width, g.width - left)});
    }
}

}

static PoolGeometry pool_geometry(const Pooling& layer, const TensorView& images)
{
    const Shape image_shape = layer.get_input_shape();
    return {images.size() / image_shape.size(), image_shape[0], image_shape[1], image_shape[2],
            layer.get_output_height(), layer.get_output_width(),
            layer.get_pool_height(), layer.get_pool_width(),
            layer.get_row_stride(), layer.get_column_stride(),
            layer.get_padding_height(), layer.get_padding_width()};
}

// Parallel over the output rows of every image, with the channels, contiguous
// in NHWC, as the vectorized inner loop. Each channel visits its window in row
// order, so a tie keeps the first maximum and a sum adds in the same order.
// NaN never compares greater, so a max skips it.
static void pooling_2d_forward(const PoolGeometry& g, const float* input, float* output,
                               float* maximal_indices, bool max_pooling)
{
    const Index channels = g.channels;
    const float inverse_pool_size = 1.0f / float(g.pool_height * g.pool_width);

    #pragma omp parallel for schedule(static)
    for (Index row = 0; row < g.batch * g.out_height; ++row)
    {
        const float* image = input + (row / g.out_height) * g.height * g.width * channels;

        for_each_pool_window(g, row % g.out_height, [&](Index out_column, const PoolWindow& w)
        {
            const Index offset = (row * g.out_width + out_column) * channels;
            float* pooled = output + offset;
            float* argmax = max_pooling && maximal_indices ? maximal_indices + offset : nullptr;

            fill_n(pooled, channels, max_pooling ? NEG_INFINITY : 0.0f);
            if (argmax) fill_n(argmax, channels, 0.0f);

            for (Index i = w.row_begin; i < w.row_end; ++i)
                for (Index j = w.column_begin; j < w.column_end; ++j)
                {
                    const float* pixel = image + ((w.top + i) * g.width + w.left + j) * channels;

                    if (!max_pooling)
                    {
                        for (Index c = 0; c < channels; ++c) pooled[c] += pixel[c];
                        continue;
                    }

                    const float position = float(i * g.pool_width + j);
                    if (argmax)
                        for (Index c = 0; c < channels; ++c)
                            argmax[c] = pixel[c] > pooled[c] ? position : argmax[c];
                    for (Index c = 0; c < channels; ++c)
                        pooled[c] = pixel[c] > pooled[c] ? pixel[c] : pooled[c];
                }

            if (!max_pooling)
                for (Index c = 0; c < channels; ++c) pooled[c] *= inverse_pool_size;
        });
    }
}

// Parallel over the images: windows overlap within an image and never across
// images, so each thread clears its own image's delta and accumulates into it
// in the window order of the forward pass.
static void pooling_2d_backward(const PoolGeometry& g, const float* output_delta,
                                const float* maximal_indices, float* input_delta, bool max_pooling)
{
    const Index channels = g.channels;
    const Index image_size = g.height * g.width * channels;
    const float inverse_pool_size = 1.0f / float(g.pool_height * g.pool_width);

    #pragma omp parallel
    {
        // An average window adds the same scaled delta to each of its pixels:
        // scaled once per window, every pixel adds that rounded product rather
        // than a fused multiply-add of its own.
        vector<float> scaled_delta_storage(max_pooling ? 0 : size_t(channels));
        float* const scaled_delta = scaled_delta_storage.data();

        #pragma omp for schedule(static)
        for (Index b = 0; b < g.batch; ++b)
        {
            float* image_delta = input_delta + b * image_size;
            fill_n(image_delta, image_size, 0.0f);

            for (Index out_row = 0; out_row < g.out_height; ++out_row)
                for_each_pool_window(g, out_row, [&](Index out_column, const PoolWindow& w)
                {
                    const Index offset = ((b * g.out_height + out_row) * g.out_width + out_column) * channels;
                    const float* delta = output_delta + offset;

                    if (max_pooling)
                    {
                        const float* argmax = maximal_indices + offset;
                        for (Index c = 0; c < channels; ++c)
                        {
                            const Index position = Index(argmax[c]);
                            const Index in_row = w.top + position / g.pool_width;
                            const Index in_column = w.left + position % g.pool_width;
                            if (in_row < 0 || in_row >= g.height || in_column < 0 || in_column >= g.width) continue;
                            image_delta[(in_row * g.width + in_column) * channels + c] += delta[c];
                        }
                        return;
                    }

                    for (Index c = 0; c < channels; ++c) scaled_delta[c] = delta[c] * inverse_pool_size;

                    for (Index i = w.row_begin; i < w.row_end; ++i)
                        for (Index j = w.column_begin; j < w.column_end; ++j)
                        {
                            float* pixel_delta = image_delta + ((w.top + i) * g.width + w.left + j) * channels;
                            for (Index c = 0; c < channels; ++c) pixel_delta[c] += scaled_delta[c];
                        }
                });
        }
    }
}

static PoolingMethod spatial_pooling_method(PoolingMethod method)
{
    // Spatial pooling treats FirstToken as average in existing models.
    return method == PoolingMethod::MaxPooling ? PoolingMethod::MaxPooling : PoolingMethod::AveragePooling;
}

void Pooling::refresh_descriptor()
{
#ifdef OPENNN_HAS_CUDA
    // NaN is dropped, as the CPU path and the own kernel drop it, so the max
    // of a window does not depend on which of them runs.
    CudnnDescriptor<cudnnPoolingDescriptor_t> descriptor;
    CHECK_CUDNN(descriptor.create());
    CHECK_CUDNN(cudnnSetPooling2dDescriptor(
        descriptor,
        method == PoolingMethod::MaxPooling ? CUDNN_POOLING_MAX : CUDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING,
        CUDNN_NOT_PROPAGATE_NAN,
        to_int(pool_height), to_int(pool_width),
        to_int(padding_height), to_int(padding_width),
        to_int(row_stride), to_int(column_stride)));
    pooling_descriptor = std::move(descriptor);
#endif
}

Index Pooling::get_output_height() const noexcept
{
    return (input_shape[0] - pool_height + 2 * padding_height) / row_stride + 1;
}

Index Pooling::get_output_width() const noexcept
{
    return (input_shape[1] - pool_width + 2 * padding_width) / column_stride + 1;
}

#ifdef OPENNN_HAS_CUDA

static MaxPoolGeometry max_pool_geometry(const PoolGeometry& g)
{
    return {g.batch, to_int(g.height), to_int(g.width), to_int(g.channels),
            to_int(g.out_height), to_int(g.out_width),
            to_int(g.pool_height), to_int(g.pool_width),
            to_int(g.row_stride), to_int(g.column_stride),
            to_int(g.padding_height), to_int(g.padding_width)};
}

static bool own_max_pooling(const Pooling& layer, const TensorView& input, const TensorView& mask)
{
    if (layer.get_pooling_method() != PoolingMethod::MaxPooling
        || layer.get_pool_height() * layer.get_pool_width() > MAX_POOLING_MASK_WINDOW) return false;
    if (!input.is_fp32() && !input.is_bf16()) return false;
    switch (device::rung<device::MaxPoolingRung>())
    {
    case device::MaxPoolingRung::Cudnn:     return false;
    case device::MaxPoolingRung::OwnKernel: return true;
    case device::MaxPoolingRung::Auto:      break;
    }
    return !mask.empty();
}

#endif

void Pooling::forward_propagate(ForwardPropagation& fp, size_t layer, ForwardPropagationMode)
{
    if (is_passthrough()) return;

    const TensorView& input = fp.inputs[layer][Input];
    TensorView& output = fp.slots[layer][Output];
    TensorView& indices = fp.slots[layer][MaximalIndices];

#ifdef OPENNN_HAS_CUDA
    if (input.is_cuda())
    {
        if (own_max_pooling(*this, input, indices))
        {
            input.dispatch([&]<typename T>()
            {
                max_pooling_forward_cuda<T>(input.as<T>(), output.as<T>(),
                                            indices.empty() ? nullptr : indices.as<uint8_t>(),
                                            max_pool_geometry(pool_geometry(*this, input)));
            });
            return;
        }

        CHECK_CUDNN(cudnnPoolingForward(device::get_cudnn_handle(),
            pooling_descriptor,
            &one,  input.get_descriptor(),  input.get_data(),
            &zero, output.get_descriptor(), output.get_data()));
        return;
    }
#endif

    pooling_2d_forward(pool_geometry(*this, input), input.as<float>(), output.as<float>(),
                       indices.empty() ? nullptr : indices.as<float>(),
                       method == PoolingMethod::MaxPooling);
}

void Pooling::back_propagate(ForwardPropagation& fp, BackPropagation& bp, size_t layer) const
{
    if (is_passthrough()) return;

    TensorView& input_delta = bp.slots[layer][InputDelta];
    if (input_delta.empty()) return;

    const TensorView& output_delta = bp.output_deltas[layer];
    const TensorView& indices = fp.slots[layer][MaximalIndices];

#ifdef OPENNN_HAS_CUDA
    if (output_delta.is_cuda())
    {
        const TensorView& input  = fp.inputs[layer][Input];
        const TensorView& output = fp.slots[layer][Output];

        if (own_max_pooling(*this, input, indices))
        {
            output_delta.dispatch([&]<typename T>()
            {
                max_pooling_backward_cuda<T>(output_delta.as<T>(), indices.as<uint8_t>(), input_delta.as<T>(),
                                             max_pool_geometry(pool_geometry(*this, input)));
            });
            return;
        }

        CHECK_CUDNN(cudnnPoolingBackward(device::get_cudnn_handle(),
            pooling_descriptor,
            &one,  output.get_descriptor(),       output.get_data(),
                   output_delta.get_descriptor(), output_delta.get_data(),
                   input.get_descriptor(),        input.get_data(),
            &zero, input_delta.get_descriptor(),  input_delta.get_data()));
        return;
    }
#endif

    const bool max_pooling = method == PoolingMethod::MaxPooling;
    pooling_2d_backward(pool_geometry(*this, input_delta), output_delta.as<float>(),
                        max_pooling ? indices.as<float>() : nullptr, input_delta.as<float>(),
                        max_pooling);
}

static const EnumMap<PoolingMethod>& pooling_method_map()
{
    static const EnumMap<PoolingMethod> map{
        {PoolingMethod::MaxPooling,     "MaxPooling"},
        {PoolingMethod::AveragePooling, "AveragePooling"},
        {PoolingMethod::FirstToken,     "FirstToken"}
    };
    return map;
}

static void validate_pooling_configuration(const Shape& input_shape,
                                           const Shape& pool_shape,
                                           const Shape& stride_shape,
                                           const Shape& padding_shape,
                                           const string& label)
{
    throw_if(input_shape.get_rank() != 3,
             "Pooling layer '{}': input shape must have 3 dimensions, read {}.",
             label, input_shape.get_rank());
    throw_if(pool_shape.get_rank() != 2,
             "Pooling layer '{}': pool shape must have 2 dimensions, read {}.",
             label, pool_shape.get_rank());
    throw_if(stride_shape.get_rank() != 2,
             "Pooling layer '{}': stride must have 2 dimensions, read {}.",
             label, stride_shape.get_rank());
    throw_if(padding_shape.get_rank() != 2,
             "Pooling layer '{}': padding must have 2 dimensions, read {}.",
             label, padding_shape.get_rank());

    throw_if(pool_shape[0] <= 0 || pool_shape[1] <= 0,
             "Pooling layer '{}': pool size must be positive, read {}.",
             label, shape_to_string(pool_shape));
    throw_if(stride_shape[0] <= 0 || stride_shape[1] <= 0,
             "Pooling layer '{}': stride must be positive, read {}.",
             label, shape_to_string(stride_shape));
    throw_if(padding_shape[0] < 0 || padding_shape[1] < 0,
             "Pooling layer '{}': padding cannot be negative, read {}.",
             label, shape_to_string(padding_shape));
    throw_if(padding_shape[0] >= pool_shape[0] || padding_shape[1] >= pool_shape[1],
             "Pooling layer '{}': padding {} must be smaller than the pool size {}.",
             label, shape_to_string(padding_shape), shape_to_string(pool_shape));

    const Index padded_height = input_shape[0] + 2 * padding_shape[0];
    const Index padded_width  = input_shape[1] + 2 * padding_shape[1];
    const Shape padded_input_shape{padded_height, padded_width, input_shape[2]};
    throw_if(pool_shape[0] > padded_height || pool_shape[1] > padded_width,
             "Pooling layer '{}': pool shape {} cannot be bigger than padded input shape {}.",
             label, shape_to_string(pool_shape), shape_to_string(padded_input_shape));
    throw_if(stride_shape[0] > padded_height || stride_shape[1] > padded_width,
             "Pooling layer '{}': stride {} cannot be bigger than padded input shape {}.",
             label, shape_to_string(stride_shape), shape_to_string(padded_input_shape));
}

const string& pooling_method_to_string(PoolingMethod method)
{
    return pooling_method_map().to_string(method);
}

PoolingMethod string_to_pooling_method(const string& name)
{
    return pooling_method_map().from_string(name);
}

Pooling::Pooling(const Shape& new_input_shape,
                 const Shape& new_pool_dimensions,
                 const Shape& new_stride_shape,
                 const Shape& new_padding_dimensions,
                 PoolingMethod new_pooling_method,
                 const string& new_name)
    : Layer(LayerType::Pooling)
{
    set(new_input_shape,
        new_pool_dimensions,
        new_stride_shape,
        new_padding_dimensions,
        new_pooling_method,
        new_name);
}

Shape Pooling::get_output_shape() const
{
    throw_if(input_shape[0] + 2 * padding_height < pool_height
             || input_shape[1] + 2 * padding_width < pool_width,
             "Pooling layer '{}': pool size {}x{} does not fit an input of {}x{}.",
             get_label(), pool_height, pool_width, input_shape[0], input_shape[1]);

    return { get_output_height(), get_output_width(), input_shape[2] };
}

bool Pooling::is_passthrough() const noexcept
{
    return pool_height == 1
        && pool_width == 1
        && row_stride == 1
        && column_stride == 1
        && padding_height == 0
        && padding_width == 0;
}

vector<TensorSpec> Pooling::get_forward_specs(Index batch_size) const
{
    if (is_passthrough())
        return {};

    const Shape output_shape = Shape{batch_size}.append(get_output_shape());

    const bool max_pooling = method == PoolingMethod::MaxPooling;
    const bool cuda = compute_device == Device::CUDA;
    const bool argmax_saved = max_pooling && (!cuda || pool_height * pool_width <= MAX_POOLING_MASK_WINDOW);

    return {
        {argmax_saved ? output_shape : Shape{}, cuda ? Type::INT8 : Type::FP32, ForwardSlotKind::TrainingOnly},
        {output_shape, compute_dtype},
    };
}

vector<TensorSpec> Pooling::get_backward_specs(Index batch_size) const
{
    if (is_passthrough())
        return {};

    return Layer::get_backward_specs(batch_size);
}

void Pooling::set(const Shape& new_input_shape,
                  const Shape& new_pool_dimensions,
                  const Shape& new_stride_shape,
                  const Shape& new_padding_dimensions,
                  PoolingMethod new_pooling_method,
                  const string& new_label)
{
    validate_pooling_configuration(new_input_shape,
                                   new_pool_dimensions,
                                   new_stride_shape,
                                   new_padding_dimensions,
                                   new_label);

    input_shape = new_input_shape;

    pool_height     = new_pool_dimensions[0];
    pool_width      = new_pool_dimensions[1];

    row_stride      = new_stride_shape[0];
    column_stride   = new_stride_shape[1];

    padding_height  = new_padding_dimensions[0];
    padding_width   = new_padding_dimensions[1];

    method = spatial_pooling_method(new_pooling_method);

    set_label(new_label);
    refresh_descriptor();
}

void Pooling::apply_input_shape(const Shape& new_input_shape)
{
    throw_if(new_input_shape.get_rank() != 3, "Input shape must be 3");

    // The input shape may arrive before the pool size: Layer::from_JSON applies
    // the shape first and reads the body after it, so a global average pool
    // over a 1x1 map met the default 2x2 pool here and the model could not be
    // read back. set() and read_JSON_body validate the whole configuration,
    // and a pool left larger than its input is caught at get_output_shape.
    input_shape = new_input_shape;
}

void Pooling::set_pooling_method(PoolingMethod new_pooling_method)
{
    method = spatial_pooling_method(new_pooling_method);
    refresh_descriptor();
}

void Pooling::set_pooling_method(const string& new_pooling_method)
{
    set_pooling_method(string_to_pooling_method(new_pooling_method));
}

void Pooling::read_JSON_body(const Json* pooling_layer_element)
{
    const Shape pool_shape{
        read_json_index(pooling_layer_element, "PoolHeight"),
        read_json_index(pooling_layer_element, "PoolWidth")
    };
    const Shape stride_shape{
        read_json_index(pooling_layer_element, "RowStride"),
        read_json_index(pooling_layer_element, "ColumnStride")
    };
    const Shape padding_shape{
        read_json_index(pooling_layer_element, "PaddingHeight"),
        read_json_index(pooling_layer_element, "PaddingWidth")
    };

    set(get_input_shape(), pool_shape, stride_shape, padding_shape,
        string_to_pooling_method(read_json_string(pooling_layer_element, "PoolingMethod")), label);
}

string Pooling::write_expression(const vector<string>& inputs, const vector<string>& outputs) const
{
    const Shape input = get_input_shape();
    const Shape output = get_output_shape();
    throw_if(ssize(inputs) != input.size() || ssize(outputs) != output.size(),
             "Pooling::write_expression: names must match the tensor dimensions.");
    const bool maximum = get_pooling_method() == PoolingMethod::MaxPooling;
    ostringstream code;
    for (Index y = 0; y < output[0]; ++y)
        for (Index x = 0; x < output[1]; ++x)
            for (Index c = 0; c < output[2]; ++c)
            {
                const Index top = y * get_row_stride() - get_padding_height();
                const Index left = x * get_column_stride() - get_padding_width();
                const string& target = outputs[(y * output[1] + x) * output[2] + c];
                bool first = true;
                for (Index iy = max(Index(0), top); iy < min(input[0], top + get_pool_height()); ++iy)
                    for (Index ix = max(Index(0), left); ix < min(input[1], left + get_pool_width()); ++ix)
                    {
                        const string& value = inputs[(iy * input[1] + ix) * input[2] + c];
                        if (first) code << target << " = " << value << ";\n";
                        else if (maximum) code << target << " = max(" << target << ", " << value << ");\n";
                        else code << target << " = " << target << " + " << value << ";\n";
                        first = false;
                    }
                throw_if(first, "Pooling::write_expression: a pooling window contains no input pixels.");
                if (!maximum) code << target << " = " << target << " / " << get_pool_height() * get_pool_width() << ".0;\n";
            }
    return code.str();
}

void Pooling::write_JSON_body(Json& json) const
{
    json.set({
        {"PoolHeight", get_pool_height()},
        {"PoolWidth", get_pool_width()},
        {"PoolingMethod", pooling_method_to_string(get_pooling_method())},
        {"ColumnStride", get_column_stride()},
        {"RowStride", get_row_stride()},
        {"PaddingHeight", get_padding_height()},
        {"PaddingWidth", get_padding_width()}
    });
}

}
