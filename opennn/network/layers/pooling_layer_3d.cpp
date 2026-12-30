// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/network/layers/pooling_layer_3d.h"
#include "opennn/network/layers/layer_registry.h"
#ifdef OPENNN_HAS_CUDA
#include "opennn/core/device_backend.h"
#include "opennn/network/layers/kernel_pool3d.cuh"
#endif

namespace opennn
{

static Index valid_length_of(const vector<Index>* valid_lengths, Index batch_index, Index sequence_length)
{
    if (!valid_lengths) return sequence_length;
    return clamp((*valid_lengths)[size_t(batch_index)], Index(0), sequence_length);
}

// Without lengths, 1 for each step that is not padding and 0 for each that
// is: a step is padding when no feature is farther from zero than
// PADDING_EPSILON, as the CUDA kernels decide.
static VectorR non_padding_steps(const Map<const MatrixR>& sequence)
{
    return (sequence.array().abs() > PADDING_EPSILON).rowwise().any().cast<float>().matrix();
}

// Each feature keeps its first maximum over the valid steps, starting from step
// 0, so a feature that is -inf or NaN at every step still names a step. An
// empty sequence pools to zero and names step -1, which matches no step in the
// backward pass.
static void max_pooling_3d_forward(const TensorView& input, TensorView& output, TensorView& maximal_indices,
                                   const vector<Index>* valid_lengths)
{
    const Shape& shape = input.get_shape();
    const Index batch_size = shape[0];
    const Index sequence_length = shape[1];
    const Index features = shape[2];

    const float* inputs = input.as<float>();
    float* outputs = output.as<float>();
    float* indices = maximal_indices.empty() ? nullptr : maximal_indices.as<float>();

    #pragma omp parallel for schedule(static)
    for (Index batch_index = 0; batch_index < batch_size; ++batch_index)
    {
        const Index steps = valid_length_of(valid_lengths, batch_index, sequence_length);
        const float* sequence = inputs + batch_index * sequence_length * features;
        float* maximum = outputs + batch_index * features;
        float* argmax = indices ? indices + batch_index * features : nullptr;

        fill_n(maximum, features, steps == 0 ? 0.0f : NEG_INFINITY);
        if (argmax) fill_n(argmax, features, steps == 0 ? -1.0f : 0.0f);

        for (Index step = 0; step < steps; ++step)
        {
            const float* token = sequence + step * features;
            if (argmax)
                for (Index feature = 0; feature < features; ++feature)
                    argmax[feature] = token[feature] > maximum[feature] ? float(step) : argmax[feature];
            for (Index feature = 0; feature < features; ++feature)
                maximum[feature] = token[feature] > maximum[feature] ? token[feature] : maximum[feature];
        }
    }
}

static void average_pooling_3d_forward(const TensorView& input, TensorView& output,
                                       const vector<Index>* valid_lengths)
{
    const TensorMap3 inputs = input.as_tensor<3>();
    MatrixMap outputs = output.as_matrix();

    const Index batch_size = inputs.dimension(0);
    const Index sequence_length = inputs.dimension(1);
    const Index features = inputs.dimension(2);

    #pragma omp parallel for schedule(static)
    for (Index batch_index = 0; batch_index < batch_size; ++batch_index)
    {
        const Map<const MatrixR> seq_matrix(&inputs(batch_index, 0, 0), sequence_length, features);
        auto output_row = outputs.row(batch_index);

        if (valid_lengths)
        {
            const Index steps = valid_length_of(valid_lengths, batch_index, sequence_length);
            if (steps == 0) output_row.setZero();
            else output_row = seq_matrix.topRows(steps).colwise().sum() / to_type(steps);
            continue;
        }

        const VectorR weights = non_padding_steps(seq_matrix);
        const float count = weights.sum();
        if (count == 0.0f) output_row.setZero();
        else output_row.noalias() = weights.transpose() * seq_matrix / count;
    }
}

// Writes every step of the input delta: each feature's delta at its argmax and
// zero elsewhere, so an empty sequence, argmax -1, passes nothing back.
static void max_pooling_3d_backward(const TensorView& maximal_indices, const TensorView& output_delta, TensorView& input_delta)
{
    const Shape& shape = input_delta.get_shape();
    const Index batch_size = shape[0];
    const Index sequence_length = shape[1];
    const Index features = shape[2];

    const float* indices = maximal_indices.as<float>();
    const float* deltas = output_delta.as<float>();
    float* gradient = input_delta.as<float>();

    #pragma omp parallel for schedule(static)
    for (Index batch_index = 0; batch_index < batch_size; ++batch_index)
    {
        const float* argmax = indices + batch_index * features;
        const float* delta = deltas + batch_index * features;

        for (Index step = 0; step < sequence_length; ++step)
        {
            float* token = gradient + (batch_index * sequence_length + step) * features;
            for (Index feature = 0; feature < features; ++feature)
                token[feature] = argmax[feature] == float(step) ? delta[feature] : 0.0f;
        }
    }
}

void average_pooling_3d_backward(const TensorView& input,
                                 const TensorView& output_delta,
                                 TensorView& input_delta,
                                 const SequenceLengths valid_lengths)
{
#ifdef OPENNN_HAS_CUDA
    if (output_delta.is_cuda())
    {
        const Shape& shape = input_delta.get_shape();
        input_delta.dispatch([&]<typename T>() {
            average_pooling_3d_backward_cuda<T>(output_delta.size(),
                                                input.as<T>(), output_delta.as<T>(),
                                                input_delta.as<T>(),
                                                to_int(shape[1]),
                                                to_int(shape[2]),
                                                valid_lengths.device);
        });
        return;
    }
#endif

    const Shape& shape = input_delta.get_shape();
    const Index batch_size = shape[0];
    const Index sequence_length = shape[1];
    const Index features = shape[2];

    const MatrixMap output_delta_matrix = output_delta.as_matrix();

    #pragma omp parallel for schedule(static)
    for (Index batch_index = 0; batch_index < batch_size; ++batch_index)
    {
        Map<MatrixR> gradient_matrix(input_delta.as<float>() + batch_index * sequence_length * features,
                                     sequence_length, features);
        const auto output_row = output_delta_matrix.row(batch_index);

        if (valid_lengths.host)
        {
            const Index valid_count = valid_length_of(valid_lengths.host, batch_index, sequence_length);

            gradient_matrix.topRows(valid_count) = output_row.replicate(valid_count, 1) / to_type(valid_count);
            gradient_matrix.bottomRows(sequence_length - valid_count).setZero();

            continue;
        }

        const Map<const MatrixR> seq_matrix(input.as<float>() + batch_index * sequence_length * features,
                                            sequence_length, features);
        const VectorR weights = non_padding_steps(seq_matrix);
        const float count = weights.sum();
        const float inverse_valid_count = count == 0.0f ? 0.0f : 1.0f / count;

        gradient_matrix.noalias() = weights * (output_row * inverse_valid_count);
    }
}

static void first_token_3d_forward(const TensorView& input, TensorView& output)
{
    const Shape& shape = input.get_shape();
    output.as_matrix() = Map<const MatrixR, 0, OuterStride<>>(input.as<float>(), shape[0], shape[2],
                                                              OuterStride<>(shape[1] * shape[2]));
}

static void first_token_3d_backward(const TensorView& output_delta, TensorView& input_delta)
{
    const Shape& shape = input_delta.get_shape();
    const Index token_size = shape[2];
    Map<MatrixR> sequences(input_delta.as<float>(), shape[0], shape[1] * token_size);

    sequences.leftCols(token_size) = output_delta.as_matrix();
    sequences.rightCols((shape[1] - 1) * token_size).setZero();
}

Pooling3d::Pooling3d(const Shape& new_input_shape,
                     const PoolingMethod& new_pooling_method,
                     const string& new_name)
    : Layer(LayerType::Pooling3d)
{
    set(new_input_shape, new_pooling_method, new_name);
}

vector<TensorSpec> Pooling3d::get_forward_specs(Index batch_size) const
{
    const Shape output_shape{batch_size, get_input_features()};
    return {
        {method == PoolingMethod::MaxPooling ? output_shape : Shape{}, Type::FP32, ForwardSlotKind::TrainingOnly},
        {output_shape, compute_dtype},
    };
}

void Pooling3d::set(const Shape& new_input_shape,
                    const PoolingMethod& new_pooling_method,
                    const string& new_label)
{
    throw_if(new_input_shape.get_rank() != 2,
             "Pooling3d layer '{}': input shape must have 2 dimensions, read {}.",
             new_label, new_input_shape.get_rank());

    input_shape = new_input_shape;
    set_label(new_label);
    set_pooling_method(new_pooling_method);
}

void Pooling3d::set_pooling_method(PoolingMethod new_pooling_method)
{
    method = new_pooling_method;
}

void Pooling3d::set_pooling_method(const string& new_pooling_method)
{
    set_pooling_method(string_to_pooling_method(new_pooling_method));
}

void Pooling3d::read_JSON_body(const Json* element)
{
    set_pooling_method(read_json_string(element, "PoolingMethod"));
}

void Pooling3d::write_JSON_body(Json& json) const
{
    json.set("PoolingMethod", pooling_method_to_string(method));
}

void Pooling3d::forward_propagate(ForwardPropagation& fp, size_t layer, ForwardPropagationMode)
{
    const TensorView& input = fp.inputs[layer][Input];
    TensorView& output      = fp.slots[layer][Output];
    TensorView& indices     = fp.slots[layer][MaximalIndices];
    const SequenceLengths valid_lengths = fp.input_sequence_lengths(layer, 0);

#ifdef OPENNN_HAS_CUDA
    if (input.is_cuda())
    {
        const Shape& shape = input.get_shape();
        const int sequence_length = to_int(shape[1]);
        const int features = to_int(shape[2]);

        input.dispatch([&]<typename T>() {
            switch (method)
            {
            case PoolingMethod::MaxPooling:
                max_pooling_3d_forward_cuda<T>(output.size(), input.as<T>(), output.as<T>(),
                                               indices.empty() ? nullptr : indices.as<float>(),
                                               sequence_length, features, valid_lengths.device);
                return;
            case PoolingMethod::AveragePooling:
                average_pooling_3d_forward_cuda<T>(output.size(), input.as<T>(), output.as<T>(),
                                                   sequence_length, features, valid_lengths.device);
                return;
            case PoolingMethod::FirstToken:
            {
                // Row b of the output is the first token of sequence b.
                const size_t token_bytes = size_t(features) * sizeof(T);
                CHECK_CUDA(cudaMemcpy2DAsync(output.get_data(), token_bytes,
                                             input.get_data(), size_t(sequence_length) * token_bytes,
                                             token_bytes, size_t(shape[0]),
                                             cudaMemcpyDeviceToDevice, device::get_compute_stream()));
                return;
            }
            }
        });
        return;
    }
#endif

    switch (method)
    {
    case PoolingMethod::MaxPooling:     return max_pooling_3d_forward(input, output, indices, valid_lengths.host);
    case PoolingMethod::AveragePooling: return average_pooling_3d_forward(input, output, valid_lengths.host);
    case PoolingMethod::FirstToken:     return first_token_3d_forward(input, output);
    }
}

void Pooling3d::back_propagate(ForwardPropagation& fp, BackPropagation& bp, size_t layer) const
{
    TensorView& input_delta        = bp.slots[layer][InputDelta];
    if (input_delta.empty()) return;

    const TensorView& output_delta = bp.output_deltas[layer];

    if (method == PoolingMethod::AveragePooling)
        return average_pooling_3d_backward(fp.inputs[layer][Input], output_delta, input_delta,
                                           fp.input_sequence_lengths(layer, 0));

    const TensorView& indices = fp.slots[layer][MaximalIndices];

#ifdef OPENNN_HAS_CUDA
    if (output_delta.is_cuda())
    {
        const Shape& shape = input_delta.get_shape();
        input_delta.dispatch([&]<typename T>() {
            selected_step_3d_backward_cuda<T>(output_delta.size(), output_delta.as<T>(), input_delta.as<T>(),
                                              method == PoolingMethod::MaxPooling ? indices.as<float>() : nullptr,
                                              to_int(shape[1]), to_int(shape[2]));
        });
        return;
    }
#endif

    if (method == PoolingMethod::MaxPooling)
        max_pooling_3d_backward(indices, output_delta, input_delta);
    else
        first_token_3d_backward(output_delta, input_delta);
}

}
