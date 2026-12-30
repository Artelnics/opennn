// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/network/layers/embedding_layer.h"
#include "opennn/network/layers/layer_registry.h"
#include "opennn/core/json.h"
#include "opennn/core/random_utilities.h"
#include "opennn/core/tensor_operations.h"
#include "opennn/network/forward_propagation.h"
#include "opennn/network/back_propagation.h"
#include "opennn/core/device_backend.h"
#ifdef OPENNN_HAS_CUDA
#include "opennn/network/layers/kernel_embedding.cuh"
#endif

namespace opennn
{

// Id 0 is padding; ids outside the table are treated as padding too.
static bool is_token(Index token_id, Index vocabulary_size)
{
    return token_id > 0 && token_id < vocabulary_size;
}

#ifdef OPENNN_HAS_CUDA

static void embedding_lookup_forward_gpu(const TensorView& indices, const TensorView& weights,
                                         const TensorView& positional_encoding, TensorView& output,
                                         float scale, const TensorView& weight_scale)
{
    throw_if(weights.is_int8() && weight_scale.empty(),
             "embedding_lookup_forward: INT8 weights require a per-row scale vector.");
    const float* scales = weights.is_int8() ? weight_scale.as<float>() : nullptr;
    const float* positional = positional_encoding.empty() ? nullptr : positional_encoding.as<float>();
    const int sequence_length = to_int(indices.flat_columns());
    const int vocabulary_size = to_int(weights.get_shape()[0]);
    const int embedding_dimension = to_int(weights.get_shape()[1]);

    output.dispatch([&]<typename T>() {
        visit_type<Type::FP32, Type::BF16, Type::INT8>(weights.get_type(), [&]<typename TW>() {
            embedding_forward_cuda<TW, T>(
                output.size(), indices.as<float>(), weights.as<TW>(), scales, positional, output.as<T>(),
                sequence_length, embedding_dimension, vocabulary_size, scale);
        });
    });
}

static void embedding_lookup_backward_gpu(const TensorView& indices, const TensorView& output_delta,
                                          const TensorView& weight_gradient, const TensorView& positional_gradient,
                                          float scale)
{
    weight_gradient.set_zero_async();

    const Index sequence_length = indices.flat_columns();
    const bool accumulate_positional = !positional_gradient.empty() && positional_gradient.get_data() != nullptr;
    // The kernel writes the rows of the positions present; a longer table keeps
    // the others, which receive no gradient.
    if (accumulate_positional && positional_gradient.get_shape()[0] > sequence_length)
        positional_gradient.set_zero_async();

    output_delta.dispatch([&]<typename T>() {
        embedding_backward_cuda<T>(
            output_delta.size(),
            indices.as<float>(),
            output_delta.as<T>(),
            weight_gradient.as<float>(),
            accumulate_positional ? positional_gradient.as<float>() : nullptr,
            to_int(sequence_length), to_int(weight_gradient.get_shape()[1]),
            to_int(weight_gradient.get_shape()[0]), scale);
    });
}

#else

OPENNN_CUDA_TEMPLATE_STUB(embedding_lookup_forward_gpu)
OPENNN_CUDA_TEMPLATE_STUB(embedding_lookup_backward_gpu)

#endif

void embedding_lookup_forward(const TensorView& indices, const TensorView& weights,
                              const TensorView& positional_encoding, TensorView& output,
                              float scale, const TensorView& weight_scale)
{
    const Index sequence_length = indices.flat_columns();
    const bool add_positional = !positional_encoding.empty();
    throw_if(add_positional && positional_encoding.get_shape()[0] < sequence_length,
             "embedding_lookup_forward: the positional table has {} rows for sequences of {} tokens.",
             positional_encoding.get_shape()[0], sequence_length);

    if (output.is_cuda())
        return embedding_lookup_forward_gpu(indices, weights, positional_encoding, output, scale, weight_scale);
    throw_if(weights.is_int8(), "embedding_lookup_forward: INT8 weights are CUDA-only.");

    const Index total_tokens = indices.size();
    const Index vocabulary_size = weights.get_shape()[0];

    MatrixMap output_mat           = output.as_flat_matrix();
    const MatrixMap weights_mat    = weights.as_matrix();
    const MatrixMap positional_mat = add_positional ? positional_encoding.as_matrix() : MatrixMap(nullptr, 0, 0);
    const float* input_indices     = indices.as<float>();

    static atomic<bool> out_of_range_warned{false};

    #pragma omp parallel for schedule(static)
    for (Index i = 0; i < total_tokens; ++i)
    {
        const Index token_id = static_cast<Index>(input_indices[i]);

        if (!is_token(token_id, vocabulary_size))
        {
            if (token_id != 0 && !out_of_range_warned.exchange(true))
                logging::warning() << format("EmbeddingLookup warning: token id {} out of range [0, {}); zeroing row. Further warnings suppressed.\n", token_id, vocabulary_size);
            output_mat.row(i).setZero();
            continue;
        }

        output_mat.row(i).noalias() = scale * weights_mat.row(token_id);

        if (add_positional)
            output_mat.row(i) += positional_mat.row(i % sequence_length);
    }
}

void compute_token_valid_lengths(const TensorView& indices, Index vocabulary_size, vector<Index>& valid_lengths)
{
    const Index batch_size = indices.flat_rows();
    const Index sequence_length = indices.flat_columns();

    valid_lengths.assign(size_t(batch_size), 0);
    if (batch_size == 0) return;

    throw_if(indices.is_cuda(),
             "compute_token_valid_lengths: CUDA token ids are counted on the device (token_valid_lengths_cuda).");

    const float* ids = indices.as<float>();

    for (Index b = 0; b < batch_size; ++b)
    {
        const float* row = ids + b * sequence_length;
        Index length = sequence_length;
        while (length > 0 && !is_token(static_cast<Index>(row[length - 1]), vocabulary_size))
            --length;
        valid_lengths[size_t(b)] = length;
    }
}

Embedding::Embedding(const Shape& new_input_shape,
                     Index new_embedding_dimension,
                     const string& new_label)
    : Layer(LayerType::Embedding)
{
    set(new_input_shape[0], new_input_shape[1], new_embedding_dimension, new_label);
}

Shape Embedding::get_output_shape() const
{
    return {sequence_length, embedding_dimension};
}

vector<TensorSpec> Embedding::get_forward_specs(Index batch_size) const
{
    const Shape output_shape = Shape{batch_size}.append(get_output_shape());
    return {
        {dropout.active() ? output_shape : Shape{}, Type::INT8, ForwardSlotKind::TrainingOnly},
        {output_shape, compute_dtype},
    };
}

void Embedding::set(Index new_vocabulary_size,
                    Index new_sequence_length,
                    Index new_embedding_dimension,
                    const string& new_label)
{
    mark_parameter_layout_changed();
    // A zero leaves that dimension unconfigured, as loading sets them one by one.
    throw_if(new_vocabulary_size < 0 || new_sequence_length < 0 || new_embedding_dimension < 0,
             "Embedding: vocabulary size {}, sequence length {} and embedding dimension {} cannot be negative.",
             new_vocabulary_size, new_sequence_length, new_embedding_dimension);

    vocabulary_size     = new_vocabulary_size;
    sequence_length     = new_sequence_length;
    embedding_dimension = new_embedding_dimension;

    set_label(new_label);
}

// Attention masks padded keys only by the lengths an Embedding exports. A file
// without this key comes from a version whose attention masked the keys of zero
// rows itself, so its Embedding exports lengths whatever ExportValidLengths says.
static constexpr char VALID_LENGTHS_MASK_ATTENTION[] = "ValidLengthsMaskAttention";

void Embedding::read_JSON_body(const Json* embedding_layer_element)
{
    set(read_json_index(embedding_layer_element, "VocabularySize"), sequence_length, embedding_dimension, label);

    set_scale_embedding(read_json_bool(embedding_layer_element, "ScaleEmbedding"));
    // A learned table implies the encoding, so AddPositionalEncoding only
    // matters without one.
    const bool learned_positional = read_json_bool(embedding_layer_element, "LearnedPositional", get_learned_positional());
    set_learned_positional(learned_positional);
    if (!learned_positional)
        set_add_positional_encoding(read_json_bool(embedding_layer_element, "AddPositionalEncoding"));
    set_export_valid_lengths(!read_json_bool(embedding_layer_element, VALID_LENGTHS_MASK_ATTENTION)
                             || read_json_bool(embedding_layer_element, "ExportValidLengths", get_export_valid_lengths()));
    set_weights_follow_compute_dtype(read_json_bool(embedding_layer_element, "WeightsFollowComputeDtype", weights_follow_compute_dtype));
    dropout.from_JSON(embedding_layer_element);
}

void Embedding::write_JSON_body(Json& json) const
{
    json.set({
        {"VocabularySize", get_vocabulary_size()},
        {"ScaleEmbedding", scale_embedding},
        {"AddPositionalEncoding", add_positional_encoding},
        {"LearnedPositional", positional_trainable},
        {"ExportValidLengths", export_valid_lengths},
        {VALID_LENGTHS_MASK_ATTENTION, true},
        {"WeightsFollowComputeDtype", weights_follow_compute_dtype}
    });
    dropout.to_JSON(json);
}

vector<TensorSpec> Embedding::get_state_specs() const
{
    if (!add_positional_encoding || positional_trainable)
        return {};

    return {{{sequence_length, embedding_dimension}, Type::FP32}};
}

vector<ParameterSlot> Embedding::parameter_slots()
{
    const ParameterSlot table{
        .parameter = &weights, .gradient = &weight_gradient,
        .spec = {{vocabulary_size, embedding_dimension}, weights_follow_compute_dtype ? weights_dtype : Type::FP32},
        .quantization = {vocabulary_size, 0}, .scale = &weight_scale
    };
    // A fixed positional encoding is bound as state instead.
    if (!positional_trainable) return {table};
    return {table, {&positional_encoding, &positional_gradient,
                    {{sequence_length, embedding_dimension}, Type::FP32}}};
}

void Embedding::link_states(span<const TensorView> views)
{
    if (positional_trainable) return;
    positional_encoding = views.empty() ? TensorView{} : views.front();
    positional_gradient = {};
}

void Embedding::set_parameters_random()
{
    if (weights.empty()) return;
    MatrixMap weights_matrix = weights.as_matrix();
    set_random_normal(weights_matrix, 0.0f, 1.0f);
    weights_matrix.row(0).setZero();
    init_trainable_positional();
}

void Embedding::set_parameters_glorot()
{
    if (weights.empty()) return;
    const float limit = glorot_limit(vocabulary_size, embedding_dimension);
    set_random_uniform(weights.as_vector(), -limit, limit);
    weights.as_matrix().row(0).setZero();
    init_trainable_positional();
}

void Embedding::init_trainable_positional()
{
    if (!positional_trainable || positional_encoding.empty() || !positional_encoding.get_data()) return;
    MatrixMap positional_matrix = positional_encoding.as_matrix();
    set_random_normal(positional_matrix, 0.0f, 0.02f);
}

void Embedding::initialize_states()
{
    if (!add_positional_encoding || positional_trainable || !positional_encoding.get_data()) return;

    float* table = positional_encoding.as<float>();
    const Index half   = embedding_dimension / 2;
    const float half_f = float(embedding_dimension) / 2.0f;

    VectorR divisors(embedding_dimension);
    for (Index j = 0; j < embedding_dimension; ++j)
        divisors(j) = pow(10000.0f, (j < half ? j : j - half) / half_f);

    const Index values_count = sequence_length * embedding_dimension;

    #pragma omp parallel for
    for (Index value = 0; value < values_count; ++value)
    {
        const Index i = value / embedding_dimension;
        const Index j = value % embedding_dimension;
        table[value] = (j < half) ? sin(i / divisors(j)) : cos(i / divisors(j));
    }
}

// A token sequence may arrive as [batch, length] or [batch, length, 1], and in
// FP32 only.
static TensorView token_matrix(const TensorView& ids, const string& label)
{
    throw_if(!ids.is_fp32(),
             "Embedding '{}': the token ids must be FP32; BF16 holds integers exactly only up to 256.", label);
    if (ids.get_rank() != 3) return ids;
    return ids.reshape({ids.get_shape()[0], ids.get_shape()[1]});
}

void Embedding::forward_propagate(ForwardPropagation& fp, size_t layer, ForwardPropagationMode pass)
{
    const TensorView indices = token_matrix(fp.inputs[layer][Input], label);
    TensorView& output = fp.slots[layer][Output];

    // Positions count from the first token of the ids given, so a chunk that
    // continues a cached prefix would be encoded as the start of a sequence.
    throw_if(add_positional_encoding && fp.past_length > 0,
             "Embedding: positional encoding cannot continue a cached prefix of {} tokens.", fp.past_length);

    if (export_valid_lengths)
    {
#ifdef OPENNN_HAS_CUDA
        if (indices.is_cuda())
            token_valid_lengths_cuda(indices.flat_rows(), indices.flat_columns(), vocabulary_size,
                                     indices.as<float>(),
                                     fp.layer_state_storage[layer].ensure<int>(indices.flat_rows()),
                                     device::get_compute_stream());
        else
#endif
        compute_token_valid_lengths(indices, vocabulary_size, fp.valid_lengths[layer]);
    }

    embedding_lookup_forward(indices, weights,
                             add_positional_encoding ? positional_encoding : TensorView{}, output,
                             get_scale(), weight_scale);

    if (is_training(pass) && dropout.active())
        dropout_forward(output, fp.slots[layer][DropoutMask], dropout.rate);
}

void Embedding::back_propagate(ForwardPropagation& fp, BackPropagation& bp, size_t layer) const
{
    // Token ids take no delta, so a frozen embedding has nothing to compute.
    if (!get_is_trainable()) return;

    const TensorView indices = token_matrix(fp.inputs[layer][Input], label);
    TensorView& output_delta = bp.output_deltas[layer];
    if (dropout.active())
        dropout_backward(output_delta, fp.slots[layer][DropoutMask], dropout.rate);

    if (output_delta.is_cuda())
        return embedding_lookup_backward_gpu(indices, output_delta, weight_gradient, positional_gradient,
                                             get_scale());

    const float* ids = indices.as<float>();
    const MatrixMap deltas = output_delta.as_flat_matrix();
    const float scale = get_scale();
    const Index sequence = indices.flat_columns();
    MatrixMap weight_gradients = weight_gradient.as_matrix().setZero();
    const bool accumulate_positional = !positional_gradient.empty() && positional_gradient.get_data();
    MatrixMap positional_gradients = accumulate_positional
        ? positional_gradient.as_matrix() : MatrixMap(nullptr, 0, 0);
    if (accumulate_positional) positional_gradients.setZero();

    const Index total_tokens = indices.size();
    for (Index i = 0; i < total_tokens; ++i)
    {
        const Index token_id = static_cast<Index>(ids[i]);
        if (!is_token(token_id, vocabulary_size)) continue;

        weight_gradients.row(token_id).noalias() += scale * deltas.row(i);
        if (accumulate_positional)
            positional_gradients.row(i % sequence).noalias() += deltas.row(i);
    }
}

}
