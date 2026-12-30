// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/network/layers/clamping_layer.h"

#include "opennn/core/device_backend.h"
#include "opennn/core/json.h"
#include "opennn/core/string_utilities.h"
#include "opennn/network/layers/layer_registry.h"
#ifdef OPENNN_HAS_CUDA
#include "opennn/core/cuda/kernel_cast.cuh"
#include "opennn/network/layers/kernel_clamping.cuh"
#endif

namespace opennn
{

static void apply_clamping(const TensorView& input, const TensorView& lower_bounds,
                           const TensorView& upper_bounds, TensorView& output)
{
    if (input.is_cuda())
    {
#ifdef OPENNN_HAS_CUDA
        return visit_type_pair<Type::FP32, Type::BF16>(input.get_type(), output.get_type(), [&]<typename TIn, typename TOut>() {
            clamping_cuda<TIn, TOut>(output.size(), to_int(lower_bounds.size()), input.as<TIn>(),
                                     lower_bounds.as<float>(), upper_bounds.as<float>(), output.as<TOut>());
        });
#else
        throw_cuda_required("apply_clamping");
#endif
    }

    // A row holds one value of every feature; a NaN stays NaN. One feature
    // makes the batch a single column, clamped whole with scalar bounds.
    const MatrixMap values = input.as_flat_matrix();
    const auto lower = lower_bounds.as_vector().transpose();
    const auto upper = upper_bounds.as_vector().transpose();
    MatrixMap result = output.as_flat_matrix();
    const Index features = values.cols();

    if (features == 1)
    {
        result = values.cwiseMax(lower(0)).cwiseMin(upper(0));
        return;
    }

    // Bounds held for one row, as those of more than 16 features are, clamp
    // the batch one row at a time. On the CPU, those of 2 to 16 features are
    // held repeated for a block of rows (bound_rows): the batch, whatever its
    // rows, is clamped one block at a time, the last one partial.
    const Index block_size = lower.size();

    if (block_size == features)
    {
        for (Index row = 0; row < result.rows(); ++row)
            result.row(row) = values.row(row).cwiseMax(lower).cwiseMin(upper);
        return;
    }

    for (Index start = 0; start < values.size(); start += block_size)
    {
        const Index length = min(block_size, values.size() - start);
        Map<VectorR>(result.data() + start, length)
            = ConstUnalignedVectorMap(values.data() + start, length)
                  .cwiseMax(ConstUnalignedVectorMap(lower_bounds.as<float>(), length))
                  .cwiseMin(ConstUnalignedVectorMap(upper_bounds.as<float>(), length));
    }
}

// The input in the output's dtype: a frozen layer widens a BF16 input to its FP32
// output, and a trainable one narrows the FP32 output of an Unscaling to the compute dtype.
static void copy_converting(const TensorView& input, TensorView& output)
{
#ifdef OPENNN_HAS_CUDA
    if (input.is_cuda() && input.is_bf16() && output.is_fp32())
        return cast_bf16_to_fp32(output.size(), input.as<bfloat16>(), output.as<float>());
    if (input.is_cuda() && input.is_fp32() && output.is_bf16())
        return cast_fp32_to_bf16(output.size(), input.as<float>(), output.as<bfloat16>());
#endif
    copy(input, output);
}

vector<TensorSpec> Clamping::get_forward_specs(Index batch_size) const
{
    if (is_passthrough())
        return {};
    return {{Shape{batch_size}.append(get_output_shape()), get_is_trainable() ? compute_dtype : Type::FP32}};
}

void Clamping::forward_propagate(ForwardPropagation& fp, size_t layer, ForwardPropagationMode)
{
    // Planned without an output slot, the output is the input. A layer that clamps or
    // trains now needs an output this plan does not hold.
    if (fp.slots[layer].size() <= Output)
    {
        throw_if(!is_passthrough(),
                 "Clamping::forward_propagate: the layer passed its input through when this "
                 "ForwardPropagation was set and has no output slot; set it again.");
        return;
    }

    const TensorView& input = fp.inputs[layer][Input];
    TensorView& output = fp.slots[layer][Output];

    if (method == ClampingMethod::NoClamping || lower.empty())
        return copy_converting(input, output);

    apply_clamping(input, lower, upper, output);
}

void Clamping::back_propagate(ForwardPropagation&, BackPropagation& bp, size_t layer) const
{
    TensorView& input_delta = bp.slots[layer][InputDelta];
    if (!input_delta.empty()) copy(bp.output_deltas[layer], input_delta);
}

Clamping::Clamping(const Shape& new_input_shape,
                   ClampingMethod new_clamping_method,
                   const string& new_name)
    : Layer(LayerType::Clamping, Trainability::Frozen)
{
    set(new_input_shape, new_clamping_method, new_name);
}

const EnumMap<Clamping::ClampingMethod>& Clamping::clamping_method_map()
{
    static const EnumMap<ClampingMethod> map{
        {ClampingMethod::NoClamping, "NoClamping"},
        {ClampingMethod::NoClamping, "No clamping"},
        {ClampingMethod::Clamping,   "Clamping"},
        {ClampingMethod::Clamping,   "Positive outputs"},
        {ClampingMethod::Clamping,   "Data range"},
        {ClampingMethod::NoClamping, "NoBounding"},
        {ClampingMethod::NoClamping, "No bounding"},
        {ClampingMethod::Clamping,   "Bounding"}
    };
    return map;
}

void Clamping::set(const Shape& new_input_shape,
                   ClampingMethod new_clamping_method,
                   const string& new_label)
{
    check_input_rank(new_input_shape);

    input_shape = new_input_shape;

    set_label(new_label);

    const Index features = input_shape.empty() ? 0 : input_shape.back();
    method = new_clamping_method;

    lower_bounds.assign(size_t(features), -MAX);
    upper_bounds.assign(size_t(features),  MAX);
    lower = upper = TensorView();
    bounds_dirty = true;
}

void Clamping::apply_input_shape(const Shape& new_input_shape)
{
    const Index features = new_input_shape.empty() ? 0 : new_input_shape.back();
    if (features == ssize(lower_bounds))
        input_shape = new_input_shape;
    else
        set(new_input_shape, method, get_label());
}

void Clamping::set_clamping_method(const ClampingMethod& new_method)
{
    method = new_method;
}

void Clamping::set_clamping_method(const string& new_method_string)
{
    method = clamping_method_map().from_string(new_method_string);
}

void Clamping::set_lower_bound(Index index, float new_lower_bound)
{
    throw_if(index < 0 || size_t(index) >= lower_bounds.size(),
             "Clamping::set_lower_bound: index {} out of range [0, {}).",
                    index, lower_bounds.size());
    lower_bounds[size_t(index)] = new_lower_bound;
    bounds_dirty = true;
    refresh_bounds(bounds_storage.get_device());
}

void Clamping::set_upper_bound(Index index, float new_upper_bound)
{
    throw_if(index < 0 || size_t(index) >= upper_bounds.size(),
             "Clamping::set_upper_bound: index {} out of range [0, {}).",
                    index, upper_bounds.size());
    upper_bounds[size_t(index)] = new_upper_bound;
    bounds_dirty = true;
    refresh_bounds(bounds_storage.get_device());
}

float* Clamping::link_states(float* pointer, Device device)
{
    refresh_bounds(device);
    return pointer;
}

// The rows of bounds the layer holds. On the CPU, 2 to 16 features hold them
// repeated for a block of rows: the most rows, a multiple of ALIGN_ELEMENTS,
// within 256 values, so a block spans a multiple of ALIGN_BYTES.
static Index bound_rows(Index features, Device device)
{
    constexpr Index block_capacity = 256;

    if (device != Device::CPU || features < 2 || features > block_capacity / ALIGN_ELEMENTS)
        return 1;
    return block_capacity / features / ALIGN_ELEMENTS * ALIGN_ELEMENTS;
}

void Clamping::refresh_bounds(Device device)
{
    const Index features = ssize(lower_bounds);
    const Index rows = bound_rows(features, device);

    // The lower bounds of every row, then the upper ones.
    if (!refresh_feature_storage(bounds_storage, bounds_dirty, device, features, 2 * rows,
            [&](float* staging)
            {
                for (Index row = 0; row < 2 * rows; ++row)
                    memcpy(staging + row * features, (row < rows ? lower_bounds : upper_bounds).data(),
                           size_t(features) * sizeof(float));
            }))
        return;

    if (features == 0)
    {
        lower = upper = TensorView();
        return;
    }

    float* const base = bounds_storage.as<float>();
    const Shape shape{rows * features};
    lower = TensorView(base, shape, Type::FP32, device);
    upper = TensorView(base + rows * features, shape, Type::FP32, device);
}

void Clamping::read_JSON_body(const Json* root_element)
{
    if (!root_element) return;

    set_clamping_method(read_json_string_fallback(
        root_element, {"ClampingMethod", "BoundingMethod"}));

    const auto parse_bounds = [&](const string& field, vector<float>& dest)
    {
        if (!root_element->has(field)) return;
        VectorR values;
        string_to_vector(read_json_string(root_element, field), values);
        throw_if(values.size() != ssize(dest),
                 "Clamping::read_JSON_body: field \"{}\" has size {}, expected {}.",
                        field, values.size(), dest.size());
        for (Index i = 0; i < values.size(); ++i)
            dest[size_t(i)] = values(i);
    };

    parse_bounds("LowerBounds", lower_bounds);
    parse_bounds("UpperBounds", upper_bounds);

    bounds_dirty = true;
    refresh_bounds(bounds_storage.get_device());
}

void Clamping::write_JSON_body(Json& json) const
{
    if (method == ClampingMethod::Clamping && !lower_bounds.empty())
    {
        json.set("LowerBounds", vector_to_string(get_lower_bounds()));
        json.set("UpperBounds", vector_to_string(get_upper_bounds()));
    }

    json.set("ClampingMethod", clamping_method_map().to_string(method));
}

string Clamping::write_expression(const vector<string>& input_names,
                                  const vector<string>& output_names) const
{
    const size_t features = lower_bounds.size();
    if (get_clamping_method() == ClampingMethod::NoClamping || features == 0)
        return {};

    ostringstream buffer;
    buffer.precision(10);

    // The names run through the features within each position.
    for (size_t i = 0; i < output_names.size(); ++i)
        buffer << output_names[i] << " = max(" << lower_bounds[i % features] << ", " << input_names[i] << ")\n"
               << output_names[i] << " = min(" << upper_bounds[i % features] << ", " << output_names[i] << ")\n";

    return buffer.str();
}

}
