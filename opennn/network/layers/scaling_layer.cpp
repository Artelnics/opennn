// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/network/layers/scaling_layer.h"

#include "opennn/core/device_backend.h"
#include "opennn/core/image_transform.h"
#include "opennn/core/scaling.h"
#include "opennn/core/tensor_operations.h"
#include "opennn/network/back_propagation.h"
#include "opennn/network/forward_propagation.h"
#include "opennn/network/model_expression.h"
#include "opennn/network/network.h"
#include "opennn/network/layers/layer_registry.h"
#ifdef OPENNN_HAS_CUDA
#include "opennn/network/layers/kernel_scaling.cuh"
#endif

namespace opennn
{

const Scaling* find_scaling_endpoint(const Network& network, VariableRole role, optional<Index> input_source)
{
    span<const unique_ptr<Layer>> layers = network.get_layers();
    if (role == VariableRole::Input)
    {
        if (layers.empty()) return nullptr;
        const auto& sources = network.get_source_layers().front();
        if (sources.size() != 1 || sources.front() >= 0 || (input_source && sources.front() != *input_source))
            return nullptr;
        layers = layers.first(1);
    }
    else if (role == VariableRole::Target)
        layers = layers.subspan(size_t(network.get_last_trainable_layer_index() + 1));
    else
        return nullptr;

    for (const auto& layer : layers)
        if (auto* endpoint = dynamic_cast<const Scaling*>(layer.get());
            endpoint && endpoint->get_scaling_role() == role)
            return endpoint;
    return nullptr;
}

Scaling* find_scaling_endpoint(Network& network, VariableRole role, optional<Index> input_source)
{
    return const_cast<Scaling*>(find_scaling_endpoint(as_const(network), role, input_source));
}

#ifdef OPENNN_HAS_CUDA

// The kernels' view of the columns refresh_features lays out.
static FeatureScalers device_scalers(const Buffer& storage, const FeatureScaling& config, bool inverse)
{
    const float* const base = storage.as<float>();
    const Index features = config.size();
    return {base, base + features, base + 2 * features, base + 3 * features, base + 4 * features,
            config.min_range, config.max_range, inverse};
}

#endif

// Descriptives a scaler can use: finite, with the minimum at most the maximum. A minimum of
// +inf with a maximum of -inf, what running extremes hold before any value, describes a
// column without values and reads as the zeros OpenNN describes such a column with.
static void check_descriptives(vector<Descriptives>& descriptives, const string& layer)
{
    for (Descriptives& d : descriptives)
    {
        if (d.minimum == POS_INFINITY && d.maximum == NEG_INFINITY)
            d = Descriptives(0.0f, 0.0f, 0.0f, 0.0f);

        throw_if(!isfinite(d.minimum) || !isfinite(d.maximum) || !isfinite(d.mean)
                 || !isfinite(d.standard_deviation) || d.minimum > d.maximum,
                 "{}: descriptives must be finite with minimum <= maximum (got {} {} {} {}).",
                 layer, d.minimum, d.maximum, d.mean, d.standard_deviation);
    }
}

bool Scaling::is_inverse() const noexcept
{
    return get_type() == LayerType::Unscaling;
}

Scaling::Scaling(const Shape& new_input_shape)
    : Scaling(Direction::Direct, new_input_shape)
{
}

Scaling::Scaling(const Shape& new_input_shape, const ScalerMethod method)
    : Scaling(new_input_shape)
{
    set_scalers(method);
}

Scaling::Scaling(Direction direction, const Shape& shape, const string& label)
    : Layer(direction == Direction::Inverse ? LayerType::Unscaling : LayerType::Scaling, Trainability::Untrainable)
{
    set_input_shape(shape);
    set_label(!label.empty() ? label : is_inverse() ? "unscaling_layer" : "scaling_layer");
}

void Scaling::apply_input_shape(const Shape& shape)
{
    const Index features = shape.empty() ? 0 : shape.back();
    if (features != config.size())
    {
        const auto method = is_inverse() ? ScalerMethod::MinimumMaximum : ScalerMethod::MeanStandardDeviation;
        config = {vector<Descriptives>(size_t(features), Descriptives(-1.0f, 1.0f, 0.0f, 1.0f)),
                  vector<ScalerMethod>(size_t(features), method)};
        feature_storage_dirty = true;
        refresh_features(feature_storage.get_device());
    }
    input_shape = shape;
}

void Scaling::set_descriptives(const vector<Descriptives>& new_descriptives)
{
    throw_if(ssize(new_descriptives) != config.size(),
             "{}::set_descriptives: size mismatch (expected {}, got {}).",
                    get_name(), config.size(), new_descriptives.size());
    FeatureScaling next = config;
    next.descriptives = new_descriptives;
    set_feature_scaling(std::move(next));
}

void Scaling::set_scalers(const vector<string>& scalers_str)
{
    throw_if(ssize(scalers_str) != ssize(config.scalers),
             "{}::set_scalers: size mismatch (expected {}, got {}).",
                    get_name(), config.scalers.size(), scalers_str.size());
    FeatureScaling next = config;
    ranges::transform(scalers_str, next.scalers.begin(), string_to_scaler_method);
    set_feature_scaling(std::move(next));
}

void Scaling::set_scalers(const ScalerMethod method)
{
    FeatureScaling next = config;
    ranges::fill(next.scalers, method);
    set_feature_scaling(std::move(next));
}

void Scaling::set_scalers(const string& scaler)
{
    set_scalers(string_to_scaler_method(scaler));
}

// Every configuration change ends here: validated whole before any of it applies.
void Scaling::set_feature_scaling(FeatureScaling scaling)
{
    throw_if(scaling.descriptives.size() != config.descriptives.size()
             || scaling.scalers.size() != config.scalers.size(),
             "{}::set_feature_scaling: size mismatch (expected {}, got {} descriptives and {} scalers).",
             get_name(), config.descriptives.size(), scaling.descriptives.size(),
             scaling.scalers.size());
    validate_scaling_range(scaling.min_range, scaling.max_range);
    check_descriptives(scaling.descriptives, get_name());
    // Checked here so that no scaler can throw later, where scale_to_bf16 runs it in parallel.
    throw_if(ranges::any_of(scaling.scalers, [](ScalerMethod method)
                            { return method < ScalerMethod::None || method > ScalerMethod::ImageMinMax; }),
             "{}::set_feature_scaling: invalid scaler method.", get_name());

    scaling.keep_descriptives = false;
    config = std::move(scaling);
    feature_storage_dirty = true;
    refresh_features(feature_storage.get_device());
}

bool Scaling::is_passthrough() const
{
    return ranges::all_of(config.scalers, [](ScalerMethod m) { return m == ScalerMethod::None; });
}

// The inverse writes the physical outputs, in FP32 whatever the compute dtype:
// BF16 keeps 8 significant bits, so a value between 1024 and 2048 would land on a multiple of 8.
vector<TensorSpec> Scaling::get_forward_specs(Index batch_size) const
{
    if (is_passthrough())
        return {};
    return {{Shape{batch_size}.append(get_output_shape()), is_inverse() ? Type::FP32 : compute_dtype}};
}

static ColumnScaler column_scaler(const FeatureScaling& config, bool inverse, Index feature)
{
    const size_t f = size_t(feature);
    return ColumnScaler(inverse, config.scalers[f], config.descriptives[f], config.min_range, config.max_range);
}

void Scaling::apply(const TensorView& input, TensorView& output) const
{
    const Index features = config.size();

    if (features > 0 && input.is_cuda())
    {
#ifdef OPENNN_HAS_CUDA
        throw_if(feature_storage.get_device() != Device::CUDA,
                 "{}::apply: the layer is not linked to the CUDA device.", get_name());
        const FeatureScalers scalers = device_scalers(feature_storage, config, is_inverse());
        visit_type_pair<Type::FP32, Type::BF16>(input.get_type(), output.get_type(), [&]<typename TIn, typename TOut>() {
            scale_cuda<TIn, TOut>(output.size(), to_int(features), input.as<TIn>(), scalers, output.as<TOut>());
        });
        return;
#else
        throw_cuda_required("Scaling::apply");
#endif
    }

    if (input.get_data() != output.get_data()) copy(input.reshape(output.get_shape()), output);
    if (features == 0) return;

    const bool inverse = is_inverse();
    scale_rows(output.as<float>(), output.size() / features, features, inverse,
               [&](Index feature) { return column_scaler(config, inverse, feature); });
}

void Scaling::forward_propagate(ForwardPropagation& fp, size_t layer, ForwardPropagationMode)
{
    // Planned without an output slot, the consumers read the producer directly.
    if (fp.slots[layer].size() > Output)
        apply(fp.inputs[layer][Input], fp.slots[layer][Output]);
}

bool Scaling::scale_widened(ForwardPropagation& forward_propagation, size_t layer, TensorView& widened,
                            const SpaceToDepth* space_to_depth) const
{
#ifdef OPENNN_HAS_CUDA
    const TensorView& input = forward_propagation.inputs[layer][Input];
    const Index channels = config.size();
    const Shape& shape = input.get_shape();
    const Shape& widened_shape = widened.get_shape();

    if (is_passthrough() || feature_storage.get_device() != Device::CUDA || !input.is_cuda() || !widened.is_cuda()
        || !(input.is_fp32() || input.is_bf16()) || !(widened.is_fp32() || widened.is_bf16())
        || channels == 0 || shape.back() != channels
        || widened_shape.back() <= channels)
        return false;

    if (space_to_depth
            ? shape.get_rank() != 4 || widened_shape.get_rank() != 4 || widened_shape[0] != shape[0]
              || widened_shape.back() % 4 != 0 || widened_shape.back() < 4 * channels
            : input.size() / channels != widened.size() / widened_shape.back())
        return false;

    const FeatureScalers scalers = device_scalers(feature_storage, config, is_inverse());

    visit_type_pair<Type::FP32, Type::BF16>(input.get_type(), widened.get_type(),
        [&]<typename TIn, typename TOut>() {
            if (space_to_depth)
                scale_space_to_depth_cuda<TIn, TOut>(shape[0], shape[1], shape[2], to_int(channels),
                                                     space_to_depth->pad_top, space_to_depth->pad_left,
                                                     widened_shape[1], widened_shape[2], to_int(widened_shape[3]),
                                                     input.as<TIn>(), scalers, widened.as<TOut>());
            else
                scale_widened_cuda<TIn, TOut>(input.size() / channels, to_int(channels), to_int(widened_shape.back()),
                                              input.as<TIn>(), scalers, widened.as<TOut>());
        });
    return true;
#else
    (void)forward_propagation; (void)layer; (void)widened; (void)space_to_depth;
    return false;
#endif
}

// Tiles of at most 64 features, the chunk scale_rows works in, and 4096 values keep the FP32
// results on the stack.
void Scaling::scale_to_bf16(const float* input, Index count, uint16_t* output) const
{
    const Index features = config.size();
    throw_if(features == 0 || count % features != 0,
             "{}::scale_to_bf16: {} values are not rows of {} features.", get_name(), count, features);

    constexpr Index tile_size = 4096;
    constexpr Index tile_width = 64;
    const bool inverse = is_inverse();
    const Index rows = count / features;
    const Index tile_rows = tile_size / min(features, tile_width);
    const Index column_tiles = ceil_div(features, tile_width);
    const Index tiles = ceil_div(rows, tile_rows) * column_tiles;

#pragma omp parallel for if(count > tile_size)
    for (Index tile = 0; tile < tiles; ++tile)
    {
        const Index first_row = tile / column_tiles * tile_rows;
        const Index first_feature = tile % column_tiles * tile_width;
        const Index height = min(tile_rows, rows - first_row);
        const Index width = min(tile_width, features - first_feature);

        array<float, tile_size> values;
        for (Index i = 0; i < height; ++i)
            copy_n(input + (first_row + i) * features + first_feature, width, values.data() + i * width);

        scale_rows(values.data(), height, width, inverse,
                   [&](Index j) { return column_scaler(config, inverse, first_feature + j); });

        for (Index i = 0; i < height; ++i)
            for (Index j = 0; j < width; ++j)
                output[(first_row + i) * features + first_feature + j] =
                    float_to_bfloat16_host(values[size_t(i * width + j)]);
    }
}

float* Scaling::link_states(float* pointer, Device device)
{
    refresh_features(device);
    return pointer;
}

void Scaling::refresh_features(Device device)
{
    const Index features = config.size();

    refresh_feature_storage(feature_storage, feature_storage_dirty, device, features, 5,
        [&](float* staging)
        {
            for (Index i = 0; i < features; ++i)
            {
                const Descriptives& d = config.descriptives[size_t(i)];
                staging[i]                = d.minimum;
                staging[features + i]     = d.maximum;
                staging[2 * features + i] = d.mean;
                staging[3 * features + i] = d.standard_deviation;
                staging[4 * features + i] = float(int(config.scalers[size_t(i)]));
            }
        });
}

// A float of the C exports without its suffix, for expressions in every language.
static string expression_literal(float value)
{
    string text = ModelExpression::c_float_literal(value);
    text.pop_back();
    return text;
}

static string affine_expression(const string& input, const scaling_detail::Factors& f)
{
    if (f.multiplier == 0.0f) return expression_literal(f.offset);

    string expression = input;
    if (f.center != 0.0f)
        expression = "(" + input + (f.center > 0.0f ? "-" : "+") + expression_literal(abs(f.center)) + ")";
    if (f.divisor != 1.0f) expression += "/" + expression_literal(f.divisor);
    if (f.multiplier != 1.0f) expression += "*" + expression_literal(f.multiplier);
    if (f.offset > 0.0f) expression += "+";
    if (f.offset != 0.0f) expression += expression_literal(f.offset);
    return expression;
}

string Scaling::write_expression(const vector<string>& input_names,
                                 const vector<string>& output_names) const
{
    const bool inverse = is_inverse();
    const Index outputs_number = get_outputs_number();
    throw_if(outputs_number == 0 || ssize(config.scalers) == 0
             || outputs_number % ssize(config.scalers) != 0,
             "{}::write_expression: layer not configured.", get_name());

    throw_if(ssize(input_names) != outputs_number
             || (ssize(output_names) != outputs_number && (inverse || !output_names.empty())),
             "{}::write_expression: names must match the layer width.", get_name());

    ostringstream buffer;

    for (Index i = 0; i < outputs_number; ++i)
    {
        const size_t feature = size_t(i % ssize(config.scalers));
        const string& input = input_names[i];

        // Empty forward output names retain the standalone legacy shorthand.
        const string output = output_names.empty() ? "scaled_" + input : output_names[i];
        buffer << output << (inverse ? "=" : " = ");

        if (config.scalers[feature] == ScalerMethod::Logarithm)
        {
            if (inverse) buffer << "exp(" << input << ")";
            else         buffer << "log(max(" << input << ", " << expression_literal(EPSILON) << "))";
        }
        else
        {
            const auto f = scaling_factors(inverse, config.scalers[feature], config.descriptives[feature],
                                           config.min_range, config.max_range);
            buffer << affine_expression(input, f);
        }
        buffer << ";\n";
    }

    return buffer.str();
}

}
