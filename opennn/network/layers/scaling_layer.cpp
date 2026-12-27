// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/network/layers/scaling_layer.h"

#include "opennn/core/device_backend.h"
#include "opennn/core/scaling.h"
#include "opennn/core/tensor_operations.h"
#include "opennn/network/back_propagation.h"
#include "opennn/network/forward_propagation.h"
#include "opennn/network/network.h"
#include "opennn/network/layers/layer_registry.h"
#ifdef OPENNN_HAS_CUDA
#include "opennn/network/layers/kernel_scaling.cuh"
#endif

namespace opennn
{

const FeatureScalingEndpoint* find_scaling_endpoint(const Network& network, VariableRole role, optional<Index> input_source)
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
        if (auto* endpoint = dynamic_cast<const FeatureScalingEndpoint*>(layer.get());
            endpoint && endpoint->get_scaling_role() == role)
            return endpoint;
    return nullptr;
}

FeatureScalingEndpoint* find_scaling_endpoint(Network& network, VariableRole role, optional<Index> input_source)
{
    return const_cast<FeatureScalingEndpoint*>(find_scaling_endpoint(as_const(network), role, input_source));
}

#ifdef OPENNN_HAS_CUDA

static void scale_gpu(const TensorView& input,
               const TensorView& minimums, const TensorView& maximums,
               const TensorView& means, const TensorView& standard_deviations,
               const TensorView& scalers,
               float min_range, float max_range,
               TensorView& output, bool inverse)
{
    const Index features = scalers.size();
    const FeatureScalers feature_scalers{minimums.as<float>(), maximums.as<float>(), means.as<float>(),
                                         standard_deviations.as<float>(), scalers.as<float>(),
                                         min_range, max_range, inverse};

    visit_type_pair<Type::FP32, Type::BF16>(input.get_type(), output.get_type(), [&]<typename TIn, typename TOut>() {
        scale_cuda<TIn, TOut>(output.size(), to_int(features), input.as<TIn>(), feature_scalers, output.as<TOut>());
    });
}

#else

OPENNN_CUDA_TEMPLATE_STUB(scale_gpu)

#endif

static void scale_cpu(const TensorView& input,
               const TensorView& minimums, const TensorView& maximums,
               const TensorView& means, const TensorView& standard_deviations,
               const TensorView& scalers,
               float min_range, float max_range,
               TensorView& output, bool inverse)
{
    const Index features = scalers.size();
    if (features == 0) { output.as_matrix().noalias() = input.as_matrix(); return; }

    const MatrixMap input_matrix = input.as_flat_matrix();
    const VectorMap minimums_vector = minimums.as_vector();
    const VectorMap maximums_vector = maximums.as_vector();
    const VectorMap means_vector  = means.as_vector();
    const VectorMap standard_deviations_vector  = standard_deviations.as_vector();
    const VectorMap scalers_vector   = scalers.as_vector();

    MatrixMap output_matrix = output.as_flat_matrix();

    output_matrix.noalias() = input_matrix;

    const Index cols = output_matrix.cols();
    for (Index col = 0; col < cols; ++col)
    {
        const Index feature_index = col % features;
        const auto method = static_cast<ScalerMethod>(static_cast<int>(scalers_vector(feature_index)));
        auto column = output_matrix.col(col).array();

        const Descriptives descriptives(minimums_vector(feature_index),
                                        maximums_vector(feature_index),
                                        means_vector(feature_index),
                                        standard_deviations_vector(feature_index));

        transform_scaling_column(column, method, descriptives, min_range, max_range, inverse);
    }
}

static void apply_scaling(const TensorView& input,
                          const TensorView& minimums, const TensorView& maximums,
                          const TensorView& means, const TensorView& standard_deviations,
                          const TensorView& scalers,
                          float min_range, float max_range,
                          TensorView& output, bool inverse)
{
    validate_scaling_range(min_range, max_range);
    if (input.is_cuda())
        return scale_gpu(input, minimums, maximums, means, standard_deviations, scalers,
                         min_range, max_range, output, inverse);

    scale_cpu(input, minimums, maximums, means, standard_deviations, scalers,
              min_range, max_range, output, inverse);
}

void scale(const TensorView& input,
           const TensorView& minimums, const TensorView& maximums,
           const TensorView& means, const TensorView& standard_deviations,
           const TensorView& scalers,
           float min_range, float max_range,
           TensorView& output)
{
    apply_scaling(input, minimums, maximums, means, standard_deviations, scalers,
                  min_range, max_range, output, false);
}

void unscale(const TensorView& input,
             const TensorView& minimums, const TensorView& maximums,
             const TensorView& means, const TensorView& standard_deviations,
             const TensorView& scalers,
             float min_range, float max_range,
             TensorView& output)
{
    apply_scaling(input, minimums, maximums, means, standard_deviations, scalers,
                  min_range, max_range, output, true);
}

void ScaleOperator::forward_propagate(ForwardPropagation& forward_propagation, size_t layer, ForwardPropagationMode)
{
    const TensorView& input = get_input(forward_propagation, layer);
    TensorView& output      = get_output(forward_propagation, layer);

    if (!minimums.get_data())
        return copy(input, output);

    apply_scaling(input, minimums, maximums, means, standard_deviations, scalers,
                  min_range, max_range, output, invert);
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
    : Layer(direction == Direction::Inverse ? LayerType::Unscaling : LayerType::Scaling, Trainability::Frozen)
{
    scale_op.invert = direction == Direction::Inverse;
    operators = {&scale_op};
    set(shape);
    if (!label.empty()) set_label(label);
}

VectorR Scaling::get_standard_deviations() const { return descriptives_field(config.descriptives, &Descriptives::standard_deviation); }

void Scaling::set(const Shape& new_input_shape)
{
    configure_shape(new_input_shape, true);
    set_label(is_inverse() ? "unscaling_layer" : "scaling_layer");
}

void Scaling::apply_input_shape(const Shape& new_input_shape)
{
    configure_shape(new_input_shape, false);
}

void Scaling::configure_shape(const Shape& shape, bool reset_scaling)
{
    check_rank(shape, {1, 2, 3}, is_inverse() ? "Unscaling" : "Scaling", "input");
    const Index features = shape.empty() ? 0 : shape.back();
    if (reset_scaling || features != config.size())
    {
        const auto method = is_inverse() ? ScalerMethod::MinimumMaximum : ScalerMethod::MeanStandardDeviation;
        config = {vector<Descriptives>(size_t(features), Descriptives(-1.0f, 1.0f, 0.0f, 1.0f)),
                  vector<ScalerMethod>(size_t(features), method)};
        op_storage_dirty = true;
    }
    input_shape = is_inverse() ? Shape{features} : shape;
}

void Scaling::set_descriptives(const vector<Descriptives>& new_descriptives)
{
    throw_if(ssize(new_descriptives) != ssize(config.descriptives),
             "{}::set_descriptives: size mismatch (expected {}, got {}).",
                    get_name(), config.descriptives.size(), new_descriptives.size());
    config.descriptives = new_descriptives;
    op_storage_dirty = true;
    refresh_op_storage(op_storage.get_device());
}

void Scaling::set_scalers(const vector<string>& scalers_str)
{
    throw_if(ssize(scalers_str) != ssize(config.scalers),
             "{}::set_scalers: size mismatch (expected {}, got {}).",
                    get_name(), config.scalers.size(), scalers_str.size());
    ranges::transform(scalers_str, config.scalers.begin(), string_to_scaler_method);
    op_storage_dirty = true;
    refresh_op_storage(op_storage.get_device());
}

void Scaling::set_scalers(const ScalerMethod method)
{
    ranges::fill(config.scalers, method);
    op_storage_dirty = true;
    refresh_op_storage(op_storage.get_device());
}

void Scaling::set_scalers(const string& scaler)
{
    set_scalers(string_to_scaler_method(scaler));
}

void Scaling::set_feature_scaling(const FeatureScaling& scaling)
{
    apply_feature_scaling(scaling);
}

void Scaling::apply_feature_scaling(FeatureScaling scaling)
{
    throw_if(scaling.descriptives.size() != config.descriptives.size()
             || scaling.scalers.size() != config.scalers.size(),
             "{}::set_feature_scaling: size mismatch (expected {}, got {} descriptives and {} scalers).",
             get_name(), config.descriptives.size(), scaling.descriptives.size(),
             scaling.scalers.size());
    validate_scaling_range(scaling.min_range, scaling.max_range);

    scaling.keep_descriptives = false;
    config = std::move(scaling);
    op_storage_dirty = true;
    refresh_op_storage(op_storage.get_device());
}

bool Scaling::is_passthrough() const
{
    return ranges::all_of(config.scalers, [](ScalerMethod m) { return m == ScalerMethod::None; });
}

vector<TensorSpec> Scaling::get_forward_specs(Index batch_size) const
{
    if (is_passthrough())
        return {};
    return Layer::get_forward_specs(batch_size);
}

void Scaling::forward_propagate(ForwardPropagation& forward_propagation, size_t layer, ForwardPropagationMode pass)
{
    if (is_passthrough())
        return;
    Layer::forward_propagate(forward_propagation, layer, pass);
}

bool Scaling::scale_widened(ForwardPropagation& forward_propagation, size_t layer, TensorView& widened,
                            const SpaceToDepth* space_to_depth) const
{
#ifdef OPENNN_HAS_CUDA
    const TensorView& input = scale_op.get_input(forward_propagation, layer);
    const Index channels = ssize(config.descriptives);
    const Shape& input_shape = input.get_shape();
    const Shape& widened_shape = widened.get_shape();

    if (is_passthrough() || !scale_op.minimums.get_data() || !input.is_cuda() || !widened.is_cuda()
        || !(input.is_fp32() || input.is_bf16()) || !(widened.is_fp32() || widened.is_bf16())
        || channels == 0 || input_shape.back() != channels
        || widened_shape.back() <= channels)
        return false;

    if (space_to_depth
            ? input_shape.get_rank() != 4 || widened_shape.get_rank() != 4 || widened_shape[0] != input_shape[0]
              || widened_shape.back() % 4 != 0 || widened_shape.back() < 4 * channels
            : input.size() / channels != widened.size() / widened_shape.back())
        return false;

    const FeatureScalers scalers{scale_op.minimums.as<float>(), scale_op.maximums.as<float>(),
                                 scale_op.means.as<float>(), scale_op.standard_deviations.as<float>(),
                                 scale_op.scalers.as<float>(), scale_op.min_range, scale_op.max_range,
                                 scale_op.invert};

    visit_type_pair<Type::FP32, Type::BF16>(input.get_type(), widened.get_type(),
        [&]<typename TIn, typename TOut>() {
            if (space_to_depth)
                scale_space_to_depth_cuda<TIn, TOut>(input_shape[0], input_shape[1], input_shape[2], to_int(channels),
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

float* Scaling::link_states(float* pointer, Device device)
{
    refresh_op_storage(device);
    return pointer;
}

void Scaling::refresh_op_storage(Device device)
{
    const Index features = ssize(config.descriptives);

    if (!refresh_feature_storage(op_storage, op_storage_dirty, device, features, 5,
            [&](float* staging)
            {
                for (Index i = 0; i < features; ++i)
                {
                    staging[size_t(0 * features + i)] = config.descriptives[size_t(i)].minimum;
                    staging[size_t(1 * features + i)] = config.descriptives[size_t(i)].maximum;
                    staging[size_t(2 * features + i)] = config.descriptives[size_t(i)].mean;
                    staging[size_t(3 * features + i)] = config.descriptives[size_t(i)].standard_deviation;
                    staging[size_t(4 * features + i)] = float(int(config.scalers[size_t(i)]));
                }
            }))
        return;

    scale_op.min_range = config.min_range;
    scale_op.max_range = config.max_range;

    if (features == 0)
    {
        scale_op.minimums = scale_op.maximums = scale_op.means =
            scale_op.standard_deviations = scale_op.scalers = TensorView();
        return;
    }

    float* const base = op_storage.as<float>();
    const Shape shape{features};
    scale_op.minimums            = TensorView(base, shape, Type::FP32, device);
    scale_op.maximums            = TensorView(base + 1 * features, shape, Type::FP32, device);
    scale_op.means               = TensorView(base + 2 * features, shape, Type::FP32, device);
    scale_op.standard_deviations = TensorView(base + 3 * features, shape, Type::FP32, device);
    scale_op.scalers             = TensorView(base + 4 * features, shape, Type::FP32, device);
}

namespace
{

string expression_literal(float value)
{
    ostringstream stream;
    stream.precision(10);
    stream << value;

    string text = stream.str();

    if (text.find_first_of(".eE") == string::npos)
        text += ".0";

    return text;
}

string affine_expression(const string& input, const scaling_detail::Factors& f)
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

}

string Scaling::write_expression(const vector<string>& input_names,
                                 const vector<string>& output_names) const
{
    const bool inverse = is_inverse();
    const Index outputs_number = get_outputs_number();
    throw_if(outputs_number == 0 || ssize(config.scalers) == 0
             || outputs_number % ssize(config.scalers) != 0,
             "{}::write_expression: layer not configured.", inverse ? "Unscaling" : "Scaling");

    throw_if(ssize(input_names) != outputs_number
             || (ssize(output_names) != outputs_number && (inverse || !output_names.empty())),
             "{}::write_expression: names must match the layer width.", inverse ? "Unscaling" : "Scaling");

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
