// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/network/layers/multihead_attention_layer.h"
#include "opennn/network/layers/layer_registry.h"
#include "opennn/core/json.h"
#include "opennn/core/string_utilities.h"
#include "opennn/core/profiler.h"
#include "opennn/core/device_backend.h"
#include "opennn/core/tensor_operations.h"
#include "opennn/network/back_propagation.h"
#include "opennn/network/forward_propagation.h"

#ifdef OPENNN_HAS_CUDA
#include "opennn/core/cuda/cudnn_frontend_utilities.h"
#include "opennn/core/cuda/flash_attention.cuh"
#include "opennn/core/cuda/kernel_attention.cuh"
#include "opennn/core/cuda/kernel_cast.cuh"
#include "opennn/core/shared_instance.h"
#include "opennn/network/layers/kernel_multihead_attention.cuh"
#endif

namespace opennn
{

#ifdef OPENNN_HAS_CUDA

static void split_heads_gpu(const TensorView& source, TensorView& destination)
{
    const Shape& shape = source.get_shape();
    const Index sequence_length = shape[1];
    const Index heads_number = shape[2];
    const Index head_dimension = shape[3];

    destination.dispatch([&]<typename T>() {
        split_heads_cuda<T>(source.size(), source.as<T>(), destination.as<T>(),
                            to_int(sequence_length),
                            to_int(heads_number),
                            to_int(head_dimension));
    });
}

#else

OPENNN_CUDA_TEMPLATE_STUB(split_heads_gpu)

#endif

static void transpose_middle_axes(const float* src, float* dst,
                                  Index batch_size, Index src_m1, Index src_m2, Index D)
{
    const Index blocks_count = batch_size * src_m2 * src_m1;

    #pragma omp parallel for schedule(static)
    for (Index block = 0; block < blocks_count; ++block)
    {
        const Index j = block % src_m1;
        const Index batch_i = block / src_m1;
        const Index i = batch_i % src_m2;
        const Index batch_index = batch_i / src_m2;

        memcpy(dst + block * D,
               src + ((batch_index * src_m1 + j) * src_m2 + i) * D,
               D * sizeof(float));
    }
}

void split_heads(const TensorView& source, TensorView& destination)
{
    if (source.is_cuda()) { split_heads_gpu(source, destination); return; }

    const Shape& shape = source.get_shape();
    transpose_middle_axes(source.as<float>(), destination.as<float>(),
                          shape[0], shape[1], shape[2], shape[3]);
}

void concatenate_heads(const TensorView& source, TensorView& destination)
{
    // Both directions swap the source tensor's two middle axes.
    split_heads(source, destination);
}

static void project_heads(const LinearProjection& projection, const TensorView& input, TensorView& output,
                          TensorView& scratch, bool interleaved)
{
    PROFILE_SCOPE_NAMED(projection_timer, "op:projection_fwd");

    throw_if(projection.tied_transposed || projection.transposed_inference_active
             || projection.fused_activation != ActivationFunction::Identity,
             "MultiHeadAttention: tied, transposed and fused-activation projections are not supported.");

    // Q, K and V all preserve the embedding width.
    const Shape& shape = input.get_shape();
    TensorView projected = interleaved ? output.reshape(shape) : scratch.reshape_prefix(shape);
    projection.forward(input, projected);
    if (!interleaved)
    {
        const Shape& heads = output.get_shape();
        split_heads(projected.reshape({shape[0], shape[1], heads[1], heads[3]}), output);
    }

    if (profiler::is_enabled())
    {
        // Splitting the heads adds a read and a write of the projected tensor.
        const double elements = double(input.size()) + double(projection.weights.size())
                              + double(projected.size()) * (interleaved ? 1.0 : 3.0);
        projection_timer.set_bytes(elements * double(type_bytes(input.get_type())));
    }
}

// Without parameter_gradients, for a frozen layer, the input delta alone.
static void backpropagate_heads(const LinearProjection& projection, const TensorView& input,
                                const TensorView& head_delta, TensorView& input_delta, TensorView& scratch,
                                bool interleaved, bool accumulate, const TensorView& addend,
                                bool parameter_gradients)
{
    PROFILE_SCOPE("op:projection_bwd");

    const Shape& shape = input.get_shape();
    TensorView delta = interleaved ? head_delta.reshape(shape) : scratch.reshape_prefix(shape);
    if (!interleaved) concatenate_heads(head_delta, delta);

    projection.backward(delta, input, input_delta, projection.bias_gradient,
                        parameter_gradients, accumulate, {.addend = addend.empty() ? nullptr : &addend});
}

static float attention_scale(Index head_dimension)
{
    return 1.0f / sqrt(float(head_dimension));
}

// The prefix fast paths need every sample to keep at least one source position
// and none past the end. Other lengths take the masked path, which treats them
// as CUDA does: an empty sample attends to nothing, so its attention, its output
// and the gradients through it are zero, and a length past the end masks nothing.
static bool has_padded_prefixes(const vector<Index>& lengths, Index source_length)
{
    bool padded = false;
    for (Index length : lengths)
    {
        if (length <= 0 || length > source_length) return false;
        if (length < source_length) padded = true;
    }
    return padded;
}

static void softmax_rows_prefix(float* matrix, Index rows, Index cols, Index length)
{
    for (Index row = 0; row < rows; ++row)
    {
        Eigen::Map<Eigen::VectorXf> v(matrix + row * cols, length);
        v = (v.array() - v.maxCoeff()).exp();
        v /= v.sum();
    }
}

bool MultiHeadAttention::sdpa_supported(Type dtype, Device device)
{
#ifdef OPENNN_HAS_CUDA
    return device == Device::CUDA && is_one_of(dtype, Type::BF16, Type::FP32);
#else
    (void)dtype; (void)device;
    return false;
#endif
}

#ifdef OPENNN_HAS_CUDA

struct MultiHeadAttention::SDPACache
{
    mutex access_mutex;

    struct CacheKey
    {
        Index batch_size = 0;
        Index q_seq      = 0;
        Index src_seq    = 0;
        Index heads      = 0;
        Index head_dim   = 0;
        float dropout_rate   = 0.0f;
        bool  causal         = false;
        bool  is_training    = false;

        auto operator<=>(const CacheKey&) const = default;
    };

    // Layers share a plan for the same shape, mask and dropout. Its first
    // execution settles the choice of kernel for every holder.
    struct ForwardPlan
    {
        mutable cudnn_frontend::GraphSlot slot;
        cudnn_frontend::SdpaForwardTensors tensors;
        mutable mutex execute_mutex;
    };

    struct BackwardPlan
    {
        mutable cudnn_frontend::GraphSlot slot;
        shared_ptr<cudnn_frontend::graph::Tensor_attributes> bwd_Q, bwd_K, bwd_V, bwd_O, bwd_dO, bwd_Stats;
        shared_ptr<cudnn_frontend::graph::Tensor_attributes> bwd_dQ, bwd_dK, bwd_dV;
        shared_ptr<cudnn_frontend::graph::Tensor_attributes> bwd_SeqLenQ, bwd_SeqLenKV;
        shared_ptr<cudnn_frontend::graph::Tensor_attributes> bwd_Seed, bwd_Offset;
        mutable mutex execute_mutex;
    };

    using Entry = pair<shared_ptr<const ForwardPlan>, shared_ptr<const BackwardPlan>>;
    map<CacheKey, Entry> entries;

    template<typename Plan>
    const Plan& plan(const CacheKey& key, shared_ptr<const Plan> (*build)(const CacheKey&))
    {
        auto& entry = detail::bounded_cache_entry(entries, key, cudnn_frontend::graph_cache_capacity);
        auto& cached = std::get<shared_ptr<const Plan>>(entry);
        if (!cached) cached = shared_instance<CacheKey, Plan>(key, [&] { return build(key); });
        return *cached;
    }
};

static optional<flash_attention::Problem>
flash_attention_problem(const MultiHeadAttention::SDPACache::CacheKey& k,
                        const int32_t* source_lengths, const TensorView& statistics)
{
    // Without saved statistics FlashAttention needs an extra workspace.
    // Use it in that case only when explicitly selected.
    const auto rung = device::rung<device::AttentionRung>();
    if (rung == device::AttentionRung::CudnnGraph || k.dropout_rate > 0.0f
        || (statistics.empty() && rung != device::AttentionRung::FlashAttention))
        return nullopt;

    const Index row = k.heads * k.head_dim;

    const flash_attention::Problem problem{
        .batch = k.batch_size,
        .heads = k.heads,
        .query_sequence_length = k.q_seq,
        .source_sequence_length = k.src_seq,
        .head_dimension = k.head_dim,
        .query_row_stride = row,
        .query_head_stride = k.head_dim,
        .query_batch_stride = k.q_seq * row,
        .source_row_stride = row,
        .source_head_stride = k.head_dim,
        .source_batch_stride = k.src_seq * row,
        .causal = k.causal,
        .scale = attention_scale(k.head_dim),
        .source_lengths = source_lengths
    };

    if (!flash_attention::applies(problem)) return nullopt;

    return problem;
}

static MultiHeadAttention::SDPACache::CacheKey
sdpa_cache_key(const TensorView& query, const TensorView& key,
               bool causal, const Dropout& dropout, bool training)
{
    const Shape& q = query.get_shape();
    return {q[0], q[2], key.get_shape()[2], q[1], q[3],
            training && dropout.active() ? dropout.rate : 0.0f, causal, training};
}

// The bound an SDPA autotune selects candidates within, so a plan cannot be
// chosen on time alone and drag its workspace into the shared scratch and the
// tuning buffer with it. Forward and backward share the extents, so they share
// the bound: the backward is the graph with the fp32 accumulators the bound is
// sized from, and holding the forward to the same number costs nothing, its own
// workspace being the softmax statistics and a few counters.
static int64_t sdpa_workspace_cap(const MultiHeadAttention::SDPACache::CacheKey& k)
{
    return cudnn_frontend::sdpa_workspace_cap_bytes(k.batch_size, k.heads,
                                                    k.q_seq, k.src_seq, k.head_dim);
}

static shared_ptr<const MultiHeadAttention::SDPACache::ForwardPlan>
build_sdpa_forward_graph(const MultiHeadAttention::SDPACache::CacheKey& k)
{
    auto plan = make_shared<MultiHeadAttention::SDPACache::ForwardPlan>();

    plan->tensors = cudnn_frontend::build_sdpa_forward(plan->slot, {
        .batch = k.batch_size, .query_heads = k.heads, .kv_heads = k.heads,
        .query_sequence = k.q_seq, .kv_sequence = k.src_seq, .head_dim = k.head_dim,
        .scale = attention_scale(k.head_dim),
        .causal = k.causal ? cudnn_frontend::SdpaCausal::TopLeft : cudnn_frontend::SdpaCausal::None,
        .statistics = k.is_training, .dropout = k.dropout_rate,
        .name = "flash_attn_fwd", .query_lengths_name = "SeqLenQ", .kv_lengths_name = "SeqLenKV"},
        "sdpa fwd", true, sdpa_workspace_cap(k));
    return plan;
}

static shared_ptr<const MultiHeadAttention::SDPACache::BackwardPlan>
build_sdpa_backward_graph(const MultiHeadAttention::SDPACache::CacheKey& k)
{
    auto plan = make_shared<MultiHeadAttention::SDPACache::BackwardPlan>();
    const auto graph = cudnn_frontend::new_graph(Type::BF16);

    plan->bwd_Q  = cudnn_frontend::bhsd_tensor(*graph, "Q_bwd",  k.batch_size, k.heads, k.q_seq,   k.head_dim);
    plan->bwd_K  = cudnn_frontend::bhsd_tensor(*graph, "K_bwd",  k.batch_size, k.heads, k.src_seq, k.head_dim);
    plan->bwd_V  = cudnn_frontend::bhsd_tensor(*graph, "V_bwd",  k.batch_size, k.heads, k.src_seq, k.head_dim);
    plan->bwd_dO = cudnn_frontend::bhsd_tensor(*graph, "dO_bwd", k.batch_size, k.heads, k.q_seq,   k.head_dim);
    plan->bwd_SeqLenQ  = cudnn_frontend::seq_len_scalar(*graph, "SeqLenQ_bwd",  k.batch_size);
    plan->bwd_SeqLenKV = cudnn_frontend::seq_len_scalar(*graph, "SeqLenKV_bwd", k.batch_size);

    plan->bwd_O = cudnn_frontend::bhsd_tensor(*graph, "O_bwd", k.batch_size, k.heads, k.q_seq, k.head_dim);

    plan->bwd_Stats = graph->tensor(cudnn_frontend::graph::Tensor_attributes()
                                    .set_name("Stats_bwd")
                                    .set_data_type(cudnn_frontend::DataType_t::FLOAT)
                                    .set_dim   ({k.batch_size, k.heads, k.q_seq, 1})
                                    .set_stride({k.heads * k.q_seq, k.q_seq, 1, 1}));

    auto sdpa_bwd_options = cudnn_frontend::graph::SDPA_backward_attributes()
                            .set_name("flash_attn_bwd")
                            .set_padding_mask(true)
                            .set_seq_len_q(plan->bwd_SeqLenQ)
                            .set_seq_len_kv(plan->bwd_SeqLenKV)
                            .set_causal_mask(k.causal)
                            .set_attn_scale(attention_scale(k.head_dim))
                            .set_deterministic_algorithm(device::deterministic_algorithms());

    if (k.dropout_rate > 0.0f)
    {
        plan->bwd_Seed   = cudnn_frontend::scalar_tensor(*graph, "Seed_bwd", cudnn_frontend::DataType_t::INT64);
        plan->bwd_Offset = cudnn_frontend::scalar_tensor(*graph, "Offset_bwd", cudnn_frontend::DataType_t::INT64);
        sdpa_bwd_options.set_dropout(k.dropout_rate, plan->bwd_Seed, plan->bwd_Offset);
    }

    auto [dQ, dK, dV] = graph->sdpa_backward(plan->bwd_Q, plan->bwd_K, plan->bwd_V,
                                              plan->bwd_O, plan->bwd_dO, plan->bwd_Stats,
                                              sdpa_bwd_options);

    cudnn_frontend::set_bhsd_output(dQ, k.batch_size, k.heads, k.q_seq,   k.head_dim);
    cudnn_frontend::set_bhsd_output(dK, k.batch_size, k.heads, k.src_seq, k.head_dim);
    cudnn_frontend::set_bhsd_output(dV, k.batch_size, k.heads, k.src_seq, k.head_dim);

    plan->bwd_dQ = dQ;
    plan->bwd_dK = dK;
    plan->bwd_dV = dV;

    // cuDNN refuses a deterministic backward on compute capability 10.x, below
    // cuDNN 9.18 or with dropout, so a deterministic run names what to change.
    try
    {
        plan->slot.build_attention(graph, "sdpa bwd", true, sdpa_workspace_cap(k));
    }
    catch (const exception& e)
    {
        if (!device::deterministic_algorithms()) throw;
        throw runtime_error(format("MultiHeadAttention: the deterministic SDPA backward{} could not be built "
                                   "({}); set_sdpa_auto(false) trains it on the unfused path.",
                                   k.dropout_rate > 0.0f ? " with dropout" : "", e.what()));
    }
    return plan;
}

#endif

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
#ifdef OPENNN_HAS_CUDA
    , sdpa_cache(make_unique<SDPACache>())
#endif
{
    cross_attention = true;

    throw_if(new_query_dimensions[1] != new_source_dimensions[1],
             "embedding dimension must be the same for query and source.");

    set(new_query_dimensions[0],
        new_source_dimensions[0],
        new_query_dimensions[1],
        new_heads_number,
        CausalMask::No,
        new_name);
}

MultiHeadAttention::~MultiHeadAttention() = default;

vector<LinearProjection*> MultiHeadAttention::get_projections()
{
    // This order is shared by serialized weights and the packed projection.
    return {&value_projection, &key_projection, &query_projection, &output_projection};
}

vector<ParameterSlot> MultiHeadAttention::parameter_slots()
{
    vector<ParameterSlot> result;
    result.reserve(8);
    for (auto* projection : get_projections())
    {
        auto slots = projection->parameter_slots();
        result.insert(result.end(), slots.begin(), slots.end());
    }
    return result;
}

void MultiHeadAttention::set_parameters_random()
{
    for (auto* projection : get_projections())
        projection->set_parameters_random();
}

void MultiHeadAttention::set_parameters_glorot()
{
    for (auto* projection : get_projections())
        projection->set_parameters_glorot();
}

void MultiHeadAttention::set_parameters_pytorch()
{
    for (auto* projection : get_projections())
        projection->set_parameters_pytorch();
}

Shape MultiHeadAttention::get_input_shape() const noexcept
{
    return { query_sequence_length, embedding_dimension };
}

Shape MultiHeadAttention::attention_scores_shape(Index batch_size, bool sdpa) const
{
    return sdpa ? Shape{} : Shape{batch_size, heads_number, query_sequence_length, source_sequence_length};
}

vector<TensorSpec> MultiHeadAttention::get_forward_specs(Index batch_size) const
{
    const bool sdpa = should_use_sdpa();
    const Shape scores = attention_scores_shape(batch_size, sdpa);
    const Shape dropped = dropout.active() ? scores : Shape{};
    const Shape query{batch_size, heads_number, query_sequence_length, head_dimension};
    const Shape source{batch_size, heads_number, source_sequence_length, head_dimension};
    const TensorSpec output{{batch_size, query_sequence_length, embedding_dimension}, compute_dtype};

    // On CUDA the source projections share storage even when run separately.
    const bool packed = compute_device == Device::CUDA && heads_number > 0;
    const TensorSpec source_slot = packed ? TensorSpec{} : TensorSpec{source, compute_dtype};
    const TensorSpec lengths = sdpa ? TensorSpec{{batch_size * Index(sizeof(int32_t))}, Type::INT8}
                                    : TensorSpec{};
    Shape bf16_pack;
    if (sdpa && compute_dtype == Type::FP32)
        bf16_pack = {SdpaBf16Pack{query.size(), source.size()}.total_elements()};

    const Index max_seq = max(query_sequence_length, source_sequence_length);
    return {
        packed && !cross_attention ? TensorSpec{} : TensorSpec{query, compute_dtype},
        source_slot,
        {scores, compute_dtype},
        {dropped, compute_dtype, ForwardSlotKind::TrainingOnly},
        output,
        source_slot,
        {.shape = sdpa ? Shape{} : Shape{batch_size, max_seq, embedding_dimension}, .dtype = compute_dtype,
         .kind = ForwardSlotKind::Transient,
         .inference_elidable = compute_device == Device::CUDA && batch_size == 1},
        {bf16_pack, Type::BF16, ForwardSlotKind::Transient},
        {sdpa ? Shape{batch_size, heads_number, query_sequence_length, 1} : Shape{},
         Type::FP32, ForwardSlotKind::TrainingOnly},
        lengths,
        lengths,
        {sdpa ? Shape{2 * Index(sizeof(int64_t))} : Shape{}, Type::INT8, ForwardSlotKind::TrainingOnly},
        {dropped, Type::INT8, ForwardSlotKind::TrainingOnly},
        packed ? TensorSpec{{source_projections_number() * batch_size, heads_number,
                             source_sequence_length, head_dimension}, compute_dtype}
               : TensorSpec{},
        output,
    };
}

void MultiHeadAttention::bind_projection_pack(vector<TensorView>& slots) const
{
    const TensorView& pack = slots[ProjectionPack];
    const Index count = source_projections_number();
    const Shape& shape = pack.get_shape();
    const Shape heads{shape[0] / count, shape[1], shape[2], shape[3]};
    const Index stride = heads.size() * Index(type_bytes(pack.get_type()));
    const auto slice = [&](Index index) {
        return TensorView(pack.as<uint8_t>() + index * stride, heads, pack.get_type(), pack.get_device());
    };

    // Match the stride order of the serialized weights and biases.
    slots[Value] = slice(0);
    slots[Key] = slice(1);
    if (!cross_attention) slots[Query] = slice(2);
}

#ifdef OPENNN_HAS_CUDA
static bool prefer_packed_projections(const TensorView& pack, Index count, const TensorView& source,
                                      const auto& separate, const auto& packed)
{
    // Two self-attention samples and three cross-attention samples can have
    // the same pack shape. Cache the number of products too.
    using PackShape = tuple<Shape, Type, Index>;
    static thread_local vector<pair<PackShape, int>> choices;
    const PackShape key{pack.get_shape(), pack.get_type(), count};
    return device::kept_choice(choices, key, 1, [&]
    {
        vector<float> milliseconds;
        const bool faster = device::fastest_variant(separate, [&](int) { return packed(); },
                                                     1, 1.0f, &milliseconds) == 0;
        device::log_kernel_choice("MultiHeadAttention projections",
                                  format("rows={} inputs={} outputs={} projections={} {}", source.flat_rows(),
                                         source.flat_columns(), source.flat_columns(), count,
                                         pack.is_bf16() ? "bf16" : "fp32"),
                                  faster ? "packed projections" : "separate projections", milliseconds);
        return faster ? 1 : 0;
    }) != 0;
}
#endif

void MultiHeadAttention::project_source(const TensorView& source, vector<TensorView>& slots, bool interleaved) const
{
    const auto separate = [&]
    {
        auto& scratch = slots[TransposeScratch];
        project_heads(value_projection, source, slots[Value], scratch, interleaved);
        project_heads(key_projection, source, slots[Key], scratch, interleaved);
        if (!cross_attention) project_heads(query_projection, source, slots[Query], scratch, interleaved);
    };

#ifdef OPENNN_HAS_CUDA
    const TensorView& pack = slots[ProjectionPack];
    if (pack.empty()) return separate();
    bind_projection_pack(slots);

    // Check eligibility before timing. A quantized layer needs its weight
    // scales and must not cache a decision for an unquantized layer.
    const Index count = source_projections_number();
    if (interleaved && pack.is_cuda()
        && source.get_shape() == Shape{pack.get_shape()[0] / count, source_sequence_length, embedding_dimension}
        && value_projection.weight_scale.empty() && key_projection.weight_scale.empty()
        && (cross_attention || query_projection.weight_scale.empty()))
    {
        const auto packed = [&]
        {
            const std::array weights{value_projection.weights, key_projection.weights, query_projection.weights};
            const std::array biases{value_projection.bias, key_projection.bias, query_projection.bias};
            const std::array outputs{slots[Value], slots[Key], slots[Query]};
            return linear_forward_batched(source, span{weights}.first(count), span{biases}.first(count),
                                          span{outputs}.first(count));
        };
        if (prefer_packed_projections(pack, count, source, separate, packed) && packed()) return;
    }
#endif
    separate();
}

void MultiHeadAttention::forward_propagate(ForwardPropagation& fp, size_t layer, ForwardPropagationMode pass)
{
    const auto& inputs = fp.inputs[layer];
    auto& slots = fp.slots[layer];
    const auto& source = inputs.back();
    const bool training = is_training(pass);
    const bool sdpa = planned_sdpa(slots);
    throw_if(sdpa && zero_padded_queries,
             "MultiHeadAttention: zeroing padded queries requires a new forward propagation without SDPA.");

    // Single-sample CUDA inference can also read heads in projection order.
    const bool interleaved = sdpa || (!training && source.is_cuda() && fp.batch_size == 1);

    project_source(source, slots, interleaved);
    if (cross_attention)
        project_heads(query_projection, inputs[Input], slots[Query], slots[TransposeScratch], interleaved);

    auto& output = slots[ConcatenatedAttentionOutputs];
    throw_if(output.size() != slots[Query].size() || slots[Query].get_shape()[1] != heads_number
             || slots[Key].get_shape()[1] != heads_number,
             "MultiHeadAttention: the planned buffers do not match the attention heads.");
    {
        PROFILE_SCOPE_NAMED(attention_timer, "op:attention_fwd");
        const auto lengths = fp.input_sequence_lengths(layer, inputs.size() - 1);
#ifdef OPENNN_HAS_CUDA
        string_view route = "materialized attention";
        if (sdpa)
            route = apply_sdpa_forward(slots, training, lengths.device)
                  ? "FlashAttention-2" : "cuDNN SDPA graph";
        else
#endif
        {
            TensorView heads = interleaved ? output
                                           : slots[TransposeScratch].reshape_prefix(slots[Query].get_shape());
            apply_unfused(slots, source, heads, training, interleaved, lengths);
            if (!interleaved) concatenate_heads(heads, output);
        }

#ifdef OPENNN_HAS_CUDA
        if (source.is_cuda() && logging::enabled(logging::Level::Debug))
            trace_attention(slots[Query], training, route);
#endif

        if (profiler::is_enabled())
        {
            // Materialized scores are written and read twice. A transpose adds
            // one read and one write of the attention output.
            const double bytes = double(slots[Query].byte_size()) + double(slots[Key].byte_size())
                               + double(slots[Value].byte_size()) + 4.0 * double(slots[AttentionWeights].byte_size())
                               + (interleaved ? 1.0 : 3.0) * double(output.byte_size());
            attention_timer.set_bytes(bytes);
        }
    }

    PROFILE_SCOPE("op:combination_fwd");
    output_projection.forward(output, slots[Output]);
}

void MultiHeadAttention::back_propagate(ForwardPropagation& fp, BackPropagation& bp, size_t layer) const
{
    auto& slots = fp.slots[layer];
    auto& deltas = bp.slots[layer];
    // A frozen layer whose inputs all come from outside the trainable range
    // has no backward slots: no layer reads its input deltas.
    if (deltas.size() <= InputQueryDelta) return;

    const bool trains = get_is_trainable();
    {
        PROFILE_SCOPE("op:combination_bwd");
        output_projection.backward(bp.output_deltas[layer], slots[ConcatenatedAttentionOutputs],
                                   deltas[ConcatenatedOutputDelta], output_projection.bias_gradient, trains);
    }

    // Only SDPA keeps the projections interleaved during training.
    const bool interleaved = planned_sdpa(slots);
    attention_backward(fp, bp, layer, interleaved);

    // In self-attention Q, K and V share one input delta. In cross-attention
    // K starts the source delta and V adds to it. Fold each addend just once.
    const auto& inputs = fp.inputs[layer];
    TensorView& scratch = slots[TransposeScratch];
    TensorView& source_delta = deltas[cross_attention ? InputSourceDelta : InputQueryDelta];

    backpropagate_heads(query_projection, inputs[Input], deltas[QueryHeadDelta], deltas[InputQueryDelta],
                        scratch, interleaved, false, bp.input_delta_addend(layer, 0), trains);
    backpropagate_heads(key_projection, inputs.back(), deltas[KeyHeadDelta], source_delta,
                        scratch, interleaved, !cross_attention,
                        cross_attention ? bp.input_delta_addend(layer, 1) : TensorView{}, trains);
    backpropagate_heads(value_projection, inputs.back(), deltas[ValueHeadDelta], source_delta,
                        scratch, interleaved, true, {}, trains);
}

vector<TensorSpec> MultiHeadAttention::get_backward_specs(Index batch_size) const
{
    const TensorSpec query{{batch_size, heads_number, query_sequence_length, head_dimension}, compute_dtype};
    const TensorSpec source{{batch_size, heads_number, source_sequence_length, head_dimension}, compute_dtype};
    const TensorSpec output{{batch_size, query_sequence_length, embedding_dimension}, compute_dtype};

    return {
        output,
        cross_attention ? TensorSpec{{batch_size, source_sequence_length, embedding_dimension}, compute_dtype}
                        : TensorSpec{},
        {attention_scores_shape(batch_size, should_use_sdpa()), compute_dtype},
        source,
        output,
        query,
        source,
    };
}

void MultiHeadAttention::set(Index new_query_sequence_length,
                             Index new_source_sequence_length,
                             Index new_embedding_dimension,
                             Index new_heads_number,
                             CausalMask new_use_causal_mask,
                             const string& new_label)
{
    mark_parameter_layout_changed();
    // Self-attention reads its one input as both query and source.
    query_sequence_length  = new_query_sequence_length;
    source_sequence_length = cross_attention ? new_source_sequence_length : new_query_sequence_length;
    embedding_dimension    = new_embedding_dimension;
    heads_number           = new_heads_number;
    head_dimension         = heads_number > 0 ? embedding_dimension / heads_number : 0;

    set_label(new_label);

    if (new_heads_number == 0 && new_embedding_dimension == 0)
        return;

    throw_if(new_heads_number <= 0, "Heads number must be greater than 0.");

    throw_if(new_embedding_dimension % new_heads_number != 0,
             "The embedding dimension must be divisible by the number of heads.");

    for (auto* projection : get_projections())
        projection->set(embedding_dimension, embedding_dimension, compute_dtype, weights_dtype);

    use_causal_mask = new_use_causal_mask == CausalMask::Yes;
}

bool MultiHeadAttention::should_use_sdpa() const
{
    if (!sdpa_auto) return false;
    if (!sdpa_supported(compute_dtype, compute_device)) return false;
    if (head_dimension % 8 != 0) return false;

    if (zero_padded_queries) return false;

    const Index shorter = min(query_sequence_length, source_sequence_length);
    return shorter >= sdpa_min_sequence_length;
}

void MultiHeadAttention::set_zero_padded_queries(bool new_zero_padded_queries)
{
    zero_padded_queries = new_zero_padded_queries;
}

void MultiHeadAttention::set_sdpa_auto(bool new_sdpa_auto)
{
    sdpa_auto = new_sdpa_auto;
}

void MultiHeadAttention::set_sdpa_min_sequence_length(Index new_threshold)
{
    sdpa_min_sequence_length = new_threshold;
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

    // A cross-attention source comes from another input and keeps its length.
    reconfigure(new_input_shape[0],
                cross_attention ? source_sequence_length : new_input_shape[0],
                new_input_shape[1]);
}

void MultiHeadAttention::on_compute_dtype_changed()
{
    if (heads_number > 0)
        reconfigure(query_sequence_length, source_sequence_length, embedding_dimension);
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

    set_zero_padded_queries(read_json_bool(root_element, "ZeroPaddedQueries", zero_padded_queries));
    set_dropout_rate(read_json_float(root_element, "DropoutRate", dropout.rate));
    set_sdpa_auto(read_json_bool(root_element, "SdpaAuto", sdpa_auto));
    set_sdpa_min_sequence_length(Index(read_json_index(root_element, "SdpaMinSequenceLength", sdpa_min_sequence_length)));
}

void MultiHeadAttention::write_JSON_body(Json& json) const
{
    json.set({
        {"SourceSequenceLength", source_sequence_length},
        {"CrossAttention", cross_attention},
        {"HeadsNumber", heads_number},
        {"CausalMask", use_causal_mask},
        {"ZeroPaddedQueries", zero_padded_queries},
        {"DropoutRate", dropout.rate},
        {"SdpaAuto", sdpa_auto},
        {"SdpaMinSequenceLength", sdpa_min_sequence_length}
    });
}

#ifdef OPENNN_HAS_CUDA
void MultiHeadAttention::trace_attention(const TensorView& query, bool training, string_view route) const
{
    const Index batch = query.get_shape()[0];
    const bool dropped = training && dropout.active();
    static thread_local std::set<tuple<Index, Index, Index, Index, Index, Type, bool, bool, bool, string_view>> traced;
    if (traced.size() < 64 && traced.insert(tuple{batch, heads_number, head_dimension, query_sequence_length,
                                                  source_sequence_length, query.get_type(), use_causal_mask,
                                                  training, dropped, route}).second)
        device::log_kernel_choice("MultiHeadAttention attention",
                                  format("batch={} heads={} query={} source={} head_dim={} {}{}{}{}",
                                         batch, heads_number, query_sequence_length, source_sequence_length,
                                         head_dimension, query.is_bf16() ? "bf16" : "fp32",
                                         use_causal_mask ? " causal" : "", training ? " training" : "",
                                         dropped ? " dropout" : ""), route);
}
#endif

void MultiHeadAttention::attention_backward(ForwardPropagation& fp, BackPropagation& bp, size_t layer,
                                            [[maybe_unused]] bool sdpa) const
{
    PROFILE_SCOPE("op:attention_bwd");
    auto& slots = fp.slots[layer];
    auto& deltas = bp.slots[layer];
    const TensorView& query = slots[Query];
    const TensorView& output_delta = deltas[ConcatenatedOutputDelta];
    const SequenceLengths lengths = fp.input_sequence_lengths(layer, fp.inputs[layer].size() - 1);

#ifdef OPENNN_HAS_CUDA
    if (sdpa) return apply_sdpa_backward(slots, deltas, lengths.device);
#endif

    TensorView heads_delta = slots[TransposeScratch].reshape_prefix(query.get_shape());
    split_heads(output_delta.reshape_prefix({fp.batch_size, query_sequence_length, heads_number, head_dimension}),
                heads_delta);
    apply_delta_without_sdpa(slots, deltas, heads_delta, lengths.host);
}

#ifdef OPENNN_HAS_CUDA

namespace
{

// The two products of materialized attention for one sample whose Q, K, V and
// output stay in [sequence, heads, head dimension] order, as the projections
// write them: each one strided batch over the heads, in place of the
// permutations of Q, K, V and the output. Weights are [heads, query, source].
struct InterleavedHeads
{
    Index heads_number;
    Index query_length;
    Index source_length;
    Index head_dimension;

    int row() const { return to_int(heads_number * head_dimension); }
    long long matrix() const { return query_length * source_length; }

    void multiply_scores(const TensorView& query, const TensorView& key,
                         const TensorView& attention_weights, float scale) const
    {
        gemm_strided_batched_cuda(CUBLAS_OP_T, CUBLAS_OP_N,
                                  to_int(source_length), to_int(query_length), to_int(head_dimension),
                                  key.get_data(), key.cuda_dtype(), row(), head_dimension,
                                  query.get_data(), query.cuda_dtype(), row(), head_dimension,
                                  attention_weights.get_data(), attention_weights.cuda_dtype(),
                                  to_int(source_length), matrix(), to_int(heads_number), scale, 0.0f);
    }

    void multiply_values(const TensorView& attention_weights, const TensorView& value,
                         const TensorView& output) const
    {
        gemm_strided_batched_cuda(CUBLAS_OP_N, CUBLAS_OP_N,
                                  to_int(head_dimension), to_int(query_length), to_int(source_length),
                                  value.get_data(), value.cuda_dtype(), row(), head_dimension,
                                  attention_weights.get_data(), attention_weights.cuda_dtype(),
                                  to_int(source_length), matrix(),
                                  output.get_data(), output.cuda_dtype(), row(), head_dimension,
                                  to_int(heads_number));
    }
};

}

#endif

void MultiHeadAttention::apply_unfused(vector<TensorView>& slots,
                                       const TensorView& source_input,
                                       TensorView& output,
                                       bool is_training,
                                       [[maybe_unused]] bool interleaved,
                                       const SequenceLengths explicit_lengths) const
{
    const TensorView& query = slots[Query];
    const TensorView& key = slots[Key];
    const TensorView& value = slots[Value];
    TensorView& attention_weights = slots[AttentionWeights];

    const Index batch_size = source_input.get_shape()[0];
    const Index source_length = source_input.get_shape()[1];
    const Index query_length = attention_weights.get_shape()[2];
    const bool use_exported_lengths = !query.is_cuda() && explicit_lengths.host
        && Index(explicit_lengths.host->size()) == batch_size;

    const bool use_cpu_fast_path =
        use_exported_lengths
        && !use_causal_mask
        && !(is_training && dropout.active())
        && query.is_fp32()
        && key.is_fp32()
        && value.is_fp32()
        && attention_weights.is_fp32()
        && output.is_fp32()
        && source_input.get_shape().get_rank() == 3
        && attention_weights.get_shape().get_rank() == 4
        && has_padded_prefixes(*explicit_lengths.host, source_length);

    if (use_cpu_fast_path)
    {
        const vector<Index>& valid_lengths = *explicit_lengths.host;
        const Index batch_heads = batch_size * heads_number;
        const float scale = attention_scale(head_dimension);

        #pragma omp parallel for
        for (Index batch_head = 0; batch_head < batch_heads; ++batch_head)
        {
            const Index batch_index = batch_head / heads_number;
            const Index valid_length = valid_lengths[batch_index];

            const MatrixMap query_matrix = query.as_matrix(batch_head);
            const MatrixMap key_matrix = key.as_matrix(batch_head);
            const MatrixMap value_matrix = value.as_matrix(batch_head);
            MatrixMap attention_matrix = attention_weights.as_matrix(batch_head);
            MatrixMap output_matrix = output.as_matrix(batch_head);

            const Index query_rows = zero_padded_queries
                ? min(valid_length, query_length)
                : query_length;

            auto attention_computed = attention_matrix.topRows(query_rows);
            attention_computed.leftCols(valid_length).noalias() =
                scale * (query_matrix.topRows(query_rows) * key_matrix.topRows(valid_length).transpose());
            if (valid_length < source_length)
                attention_computed.rightCols(source_length - valid_length).setZero();
            softmax_rows_prefix(attention_matrix.data(), query_rows, source_length, valid_length);
            output_matrix.topRows(query_rows).noalias() =
                attention_computed.leftCols(valid_length) * value_matrix.topRows(valid_length);

            if (query_rows < query_length)
            {
                attention_matrix.bottomRows(query_length - query_rows).setZero();
                output_matrix.bottomRows(query_length - query_rows).setZero();
            }
        }

        return;
    }

    const float scale = attention_scale(head_dimension);

#ifdef OPENNN_HAS_CUDA
    const InterleavedHeads heads{heads_number, query_length, source_length, head_dimension};
    if (interleaved)
        heads.multiply_scores(query, key, attention_weights, scale);
    else
#endif
    multiply(query, Transpose::No, key, Transpose::Yes, attention_weights, scale, 0.0f);

#ifdef OPENNN_HAS_CUDA
    if (attention_weights.is_cuda())
        attention_weights.dispatch([&]<typename T>() {
            attention_masked_softmax_cuda<T>(to_int(batch_size),
                                             to_int(heads_number),
                                             to_int(query_length),
                                             to_int(source_length),
                                             explicit_lengths.device,
                                             attention_weights.as<T>(),
                                             use_causal_mask,
                                             zero_padded_queries);
        });
    else
#endif
    {
        const Index att_rows_per_batch = heads_number * query_length;
        const Index sample_weights = att_rows_per_batch * source_length;

        // Keys at or past the length of their sample are padding; without
        // lengths no key is, as on CUDA.
        const auto length_of = [&](Index batch_index)
        {
            return use_exported_lengths
                ? clamp((*explicit_lengths.host)[size_t(batch_index)], Index(0), source_length)
                : source_length;
        };

        #pragma omp parallel for
        for (Index batch_index = 0; batch_index < batch_size; ++batch_index)
        {
            const Index length = length_of(batch_index);
            if (length == source_length) continue;

            float* attention_batch = attention_weights.as<float>() + batch_index * sample_weights;
            for (Index row_index = 0; row_index < att_rows_per_batch; ++row_index)
                fill_n(attention_batch + row_index * source_length + length, source_length - length,
                       SOFTMAX_MASK_VALUE);
        }

        if (use_causal_mask)
        {
            // Query i sees the sources up to i; the rows run query-fastest.
            MatrixMap scores = attention_weights.as_flat_matrix();
            #pragma omp parallel for
            for (Index row = 0; row < scores.rows(); ++row)
            {
                const Index visible = row % query_length + 1;
                if (visible < source_length)
                    scores.row(row).tail(source_length - visible).setConstant(NEG_INFINITY);
            }
        }

        softmax(attention_weights);

        // A sample with every source position masked attends to nothing.
        for (Index batch_index = 0; batch_index < batch_size; ++batch_index)
            if (length_of(batch_index) == 0)
                fill_n(attention_weights.as<float>() + batch_index * sample_weights, sample_weights, 0.0f);

        if (zero_padded_queries)
        {
            #pragma omp parallel for
            for (Index batch_index = 0; batch_index < batch_size; ++batch_index)
            {
                float* attention_batch = attention_weights.as<float>() + batch_index * sample_weights;

                for (Index query_index = length_of(batch_index);
                     query_index < min(query_length, source_length); ++query_index)
                    for (Index head_index = 0; head_index < heads_number; ++head_index)
                        fill_n(attention_batch + (head_index * query_length + query_index) * source_length,
                               source_length, 0.0f);
            }
        }
    }

    if (is_training && dropout.active())
    {
        // The backward pass reads the weights both before and after dropout.
        TensorView& attention_weights_dropped = slots[AttentionWeightsDropped];
        dropout_forward(attention_weights, attention_weights_dropped, slots[DropoutMask], dropout.rate);
        return multiply(attention_weights_dropped, Transpose::No, value, Transpose::No, output);
    }

#ifdef OPENNN_HAS_CUDA
    if (interleaved) return heads.multiply_values(attention_weights, value, output);
#endif
    multiply(attention_weights, Transpose::No, value, Transpose::No, output);
}

#ifdef OPENNN_HAS_CUDA

pair<MultiHeadAttention::SdpaBf16Pack::Pointers, MultiHeadAttention::SdpaBf16Pack::Pointers>
MultiHeadAttention::prepare_sdpa(const vector<TensorView>& slots, span<const TensorView> deltas)
{
    const auto& query = slots[Query];
    const auto& key = slots[Key];
    const auto& value = slots[Value];
    const auto& output = slots[ConcatenatedAttentionOutputs];

    SdpaBf16Pack::Pointers gradients{};
    if (!deltas.empty())
    {
        const auto& dq = deltas[QueryHeadDelta];
        const auto& dk = deltas[KeyHeadDelta];
        const auto& dv = deltas[ValueHeadDelta];
        const auto& dout = deltas[ConcatenatedOutputDelta];
        throw_if(dq.empty() || dk.empty() || dv.empty() || dout.empty(),
                 "SDPA backward: gradient views were not planned.");
        gradients = {dq.as<bfloat16>(), dk.as<bfloat16>(), dv.as<bfloat16>(), dout.as<bfloat16>()};
    }
    if (query.is_bf16())
        return {{query.as<bfloat16>(), key.as<bfloat16>(), value.as<bfloat16>(), output.as<bfloat16>()},
                gradients};

    const auto& storage = slots[SdpaQkvPack];
    const SdpaBf16Pack pack{query.size(), key.size()};
    throw_if(storage.empty() || storage.size() < pack.total_elements(),
             "SDPA needs a transient BF16 pack of {} elements.", pack.total_elements());

    const auto stream = device::get_compute_stream();
    auto operands = pack.over(storage.as<bfloat16>());
    if (!deltas.empty())
    {
        // Backward uses the pack for gradients and the FP32 delta buffers for
        // Q/K/V/O. Save dO into the pack before reusing its storage for O.
        swap(operands, gradients);
        const auto& dout = deltas[ConcatenatedOutputDelta];
        cast_fp32_to_bf16(dout.size(), dout.as<float>(), gradients.output, stream);
        cast_fp32_to_bf16(output.size(), output.as<float>(), operands.output, stream);
    }
    cast_fp32_to_bf16(query.size(), query.as<float>(), operands.query, stream);
    cast_fp32_to_bf16(key.size(), key.as<float>(), operands.key, stream);
    cast_fp32_to_bf16(value.size(), value.as<float>(), operands.value, stream);
    return {operands, gradients};
}

bool MultiHeadAttention::apply_sdpa_forward(const vector<TensorView>& slots, bool is_training,
                                            const int* explicit_lengths)
{
    const TensorView& query = slots[Query];
    const TensorView& key = slots[Key];
    const TensorView& output = slots[ConcatenatedAttentionOutputs];
    const TensorView& statistics = slots[SdpaStats];
    const TensorView& query_lengths = slots[SdpaQueryLengths];
    const TensorView& source_lengths = slots[SdpaSourceLengths];
    const TensorView& dropout_state = slots[SdpaDropoutState];

    const lock_guard cache_lock(sdpa_cache->access_mutex);

    const auto cache_key = sdpa_cache_key(query, key, use_causal_mask, dropout, is_training);
    const bool dropout_in_graph = cache_key.dropout_rate > 0.0f;

    throw_if(query_lengths.empty() || source_lengths.empty(),
             "SDPA forward: sequence-length state was not planned.");
    throw_if(is_training && statistics.empty(),
             "SDPA forward: training statistics state was not planned.");
    throw_if(dropout_in_graph && dropout_state.empty(),
             "SDPA forward: dropout state was not planned.");

    int32_t* const query_length_data = query_lengths.as<int32_t>();
    int32_t* const source_length_data = source_lengths.as<int32_t>();

    attention_sdpa_lengths_cuda(to_int(cache_key.batch_size), to_int(cache_key.q_seq),
                                to_int(cache_key.src_seq), explicit_lengths,
                                query_length_data, source_length_data);

    if (dropout_in_graph)
    {
        const array<int64_t, 2> values{
            static_cast<int64_t>(sdpa_dropout_seed),
            static_cast<int64_t>(sdpa_dropout_offset++)};
        device::copy_async(dropout_state.get_data(), values.data(),
                           Index(sizeof(values)),
                           device::CopyKind::HostToDevice,
                           device::get_compute_stream());
    }

    const auto operands = prepare_sdpa(slots).first;
    const auto problem = flash_attention_problem(cache_key, source_length_data, statistics);
    if (problem)
    {
        float* const softmax_lse = statistics.empty()
            ? ensure_flash_attention_workspace(flash_attention::softmax_lse_elements(*problem))
            : statistics.as<float>();

        flash_attention::forward(*problem, operands.query, operands.key, operands.value, operands.output,
                                 softmax_lse, device::get_compute_stream());
    }
    else
    {
        const auto& plan = sdpa_cache->plan(cache_key, build_sdpa_forward_graph);
        const cudnn_frontend::SdpaForwardTensors& tensors = plan.tensors;
        cudnn_frontend::VariantPack tensor_map;
        tensor_map[tensors.Q] = operands.query;
        tensor_map[tensors.K] = operands.key;
        tensor_map[tensors.V] = operands.value;
        tensor_map[tensors.O] = operands.output;
        tensor_map[tensors.SeqQ]  = query_length_data;
        tensor_map[tensors.SeqKV] = source_length_data;
        if (is_training && tensors.Stats)
            tensor_map[tensors.Stats] = statistics.get_data();
        if (dropout_in_graph)
        {
            tensor_map[tensors.Seed]   = dropout_state.as<int64_t>();
            tensor_map[tensors.Offset] = dropout_state.as<int64_t>() + 1;
        }

        const lock_guard plan_lock(plan.execute_mutex);
        cudnn_frontend::run_slot(plan.slot, tensor_map, "SDPA forward execute", false);
    }

    // SDPA clamps empty sources to one position. Use the original lengths here.
    if (explicit_lengths)
        attention_zero_padding_cuda(to_int(cache_key.batch_size), 1, cache_key.q_seq * embedding_dimension,
                                    operands.output, explicit_lengths);
    if (query.is_fp32()) cast_bf16_to_fp32(output.size(), operands.output, output.as<float>());
    return problem.has_value();
}

#endif

// The backward pass without the cuDNN SDPA graph: the CPU fast path for padded fp32 batches
// without causal mask or dropout, else the unfused kernels, which CUDA tensors always get.
// `output_delta` is the delta of the attention output, split into heads.
void MultiHeadAttention::apply_delta_without_sdpa(const vector<TensorView>& slots,
                                                  vector<TensorView>& deltas,
                                                  const TensorView& output_delta,
                                                  const vector<Index>* forward_valid_lengths) const
{
    const TensorView& query = slots[Query];
    const TensorView& key = slots[Key];
    const TensorView& value = slots[Value];
    const TensorView& attention_weights = slots[AttentionWeights];
    TensorView& attention_weight_delta = deltas[AttentionWeightDelta];
    TensorView& query_delta = deltas[QueryHeadDelta];
    TensorView& key_delta = deltas[KeyHeadDelta];
    TensorView& value_delta = deltas[ValueHeadDelta];
    const float scale = attention_scale(head_dimension);

    const bool use_cpu_fast_path =
        !query.is_cuda()
        && !use_causal_mask
        && !dropout.active()
        && compute_dtype == Type::FP32
        && attention_weights.get_shape().get_rank() == 4
        && attention_weight_delta.get_shape().get_rank() == 4;

    if (use_cpu_fast_path)
    {
        const Index batch_size = query.get_shape()[0];
        const Index source_length = key.get_shape()[2];
        if (forward_valid_lengths && Index(forward_valid_lengths->size()) == batch_size
            && has_padded_prefixes(*forward_valid_lengths, source_length))
        {
            const auto& valid_lengths = *forward_valid_lengths;
            const Index batch_heads = batch_size * heads_number;

            #pragma omp parallel for
            for (Index batch_head = 0; batch_head < batch_heads; ++batch_head)
            {
                const Index batch_index = batch_head / heads_number;
                const Index valid_length = valid_lengths[batch_index];

                const MatrixMap query_matrix = query.as_matrix(batch_head);
                const MatrixMap key_matrix = key.as_matrix(batch_head);
                const MatrixMap value_matrix = value.as_matrix(batch_head);
                const MatrixMap attention_matrix = attention_weights.as_matrix(batch_head);
                const MatrixMap output_delta_matrix = output_delta.as_matrix(batch_head);

                MatrixMap attention_delta_matrix = attention_weight_delta.as_matrix(batch_head);
                MatrixMap query_delta_matrix = query_delta.as_matrix(batch_head);
                MatrixMap key_delta_matrix = key_delta.as_matrix(batch_head);
                MatrixMap value_delta_matrix = value_delta.as_matrix(batch_head);

                const auto attention_valid = attention_matrix.leftCols(valid_length);
                auto attention_delta_valid = attention_delta_matrix.leftCols(valid_length);

                value_delta_matrix.topRows(valid_length).noalias() =
                    attention_valid.transpose() * output_delta_matrix;

                attention_delta_valid.noalias() =
                    output_delta_matrix * value_matrix.topRows(valid_length).transpose();

                const VectorR dot = (attention_valid.array() * attention_delta_valid.array()).rowwise().sum();
                attention_delta_valid.array() =
                    attention_valid.array() * (attention_delta_valid.colwise() - dot).array();

                query_delta_matrix.noalias() =
                    scale * (attention_delta_valid * key_matrix.topRows(valid_length));
                key_delta_matrix.topRows(valid_length).noalias() =
                    scale * (attention_delta_valid.transpose() * query_matrix);

                if (valid_length < source_length)
                {
                    attention_delta_matrix.rightCols(source_length - valid_length).setZero();
                    key_delta_matrix.bottomRows(source_length - valid_length).setZero();
                    value_delta_matrix.bottomRows(source_length - valid_length).setZero();
                }
            }

            return;
        }
    }

    const TensorView& attention_used = dropout.active()
        ? slots[AttentionWeightsDropped]
        : attention_weights;

    multiply(attention_used, Transpose::Yes, output_delta, Transpose::No, value_delta);
    multiply(output_delta, Transpose::No, value, Transpose::Yes, attention_weight_delta);

    if (dropout.active())
        dropout_backward(attention_weight_delta, slots[DropoutMask], dropout.rate);

    softmax_backward(attention_weights, attention_weight_delta);

    multiply(attention_weight_delta, Transpose::No,  key,   Transpose::No, query_delta, scale, 0.0f);
    multiply(attention_weight_delta, Transpose::Yes, query, Transpose::No, key_delta,   scale, 0.0f);
}

#ifdef OPENNN_HAS_CUDA

void MultiHeadAttention::apply_sdpa_backward(const vector<TensorView>& slots, vector<TensorView>& deltas,
                                             const int* explicit_lengths) const
{
    const TensorView& query = slots[Query];
    const TensorView& key = slots[Key];
    const TensorView& statistics = slots[SdpaStats];
    const TensorView& query_lengths = slots[SdpaQueryLengths];
    const TensorView& source_lengths = slots[SdpaSourceLengths];
    const TensorView& dropout_state = slots[SdpaDropoutState];

    const lock_guard cache_lock(sdpa_cache->access_mutex);

    const auto cache_key = sdpa_cache_key(query, key, use_causal_mask, dropout, true);
    const bool dropout_in_graph = cache_key.dropout_rate > 0.0f;

    throw_if(statistics.empty() || query_lengths.empty() || source_lengths.empty(),
             "SDPA backward: forward state was not preserved.");
    throw_if(dropout_in_graph && dropout_state.empty(),
             "SDPA backward: dropout state was not preserved.");

    const auto [operands, gradients] = prepare_sdpa(slots, deltas);
    if (const auto problem = flash_attention_problem(cache_key, source_lengths.as<int32_t>(), statistics))
    {
        const Index accumulator_elements = flash_attention::query_delta_accumulator_elements(*problem);
        const Index sum_elements = flash_attention::softmax_delta_sum_elements(*problem);
        float* const workspace = ensure_flash_attention_workspace(accumulator_elements + sum_elements);

        flash_attention::backward(*problem, operands.query, operands.key, operands.value, operands.output,
                                  gradients.output, statistics.as<float>(),
                                  gradients.query, gradients.key, gradients.value,
                                  workspace, workspace + accumulator_elements,
                                  device::get_compute_stream());
    }
    else
    {
        const auto& plan = sdpa_cache->plan(cache_key, build_sdpa_backward_graph);
        cudnn_frontend::VariantPack tensor_map;
        tensor_map[plan.bwd_Q]     = operands.query;
        tensor_map[plan.bwd_K]     = operands.key;
        tensor_map[plan.bwd_V]     = operands.value;
        tensor_map[plan.bwd_O]     = operands.output;
        tensor_map[plan.bwd_dO]    = gradients.output;
        tensor_map[plan.bwd_Stats] = statistics.get_data();
        tensor_map[plan.bwd_dQ]    = gradients.query;
        tensor_map[plan.bwd_dK]    = gradients.key;
        tensor_map[plan.bwd_dV]    = gradients.value;
        tensor_map[plan.bwd_SeqLenQ]  = query_lengths.get_data();
        tensor_map[plan.bwd_SeqLenKV] = source_lengths.get_data();
        if (dropout_in_graph)
        {
            tensor_map[plan.bwd_Seed]   = dropout_state.as<int64_t>();
            tensor_map[plan.bwd_Offset] = dropout_state.as<int64_t>() + 1;
        }

        const lock_guard plan_lock(plan.execute_mutex);
        cudnn_frontend::run_slot(plan.slot, tensor_map, "SDPA backward execute", false);
    }

    // FlashAttention leaves padded K/V rows unwritten. Clear them before
    // conversion or projection. Only an empty source cancels all queries.
    if (explicit_lengths)
    {
        const int batch = to_int(cache_key.batch_size);
        attention_zero_padding_cuda(batch, 1, cache_key.q_seq * embedding_dimension, gradients.query, explicit_lengths);
        attention_zero_padding_cuda(batch, cache_key.src_seq, embedding_dimension, gradients.key, explicit_lengths);
        attention_zero_padding_cuda(batch, cache_key.src_seq, embedding_dimension, gradients.value, explicit_lengths);
    }

    if (query.is_fp32())
    {
        cast_bf16_to_fp32(query.size(), gradients.query, deltas[QueryHeadDelta].as<float>());
        cast_bf16_to_fp32(key.size(), gradients.key, deltas[KeyHeadDelta].as<float>());
        cast_bf16_to_fp32(slots[Value].size(), gradients.value, deltas[ValueHeadDelta].as<float>());
    }
}

#endif

}
