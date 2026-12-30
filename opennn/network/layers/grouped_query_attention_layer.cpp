// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/network/layers/grouped_query_attention_layer.h"

#include <bit>
#include <cmath>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>
#include <utility>
#include <vector>

#include "opennn/core/json.h"
#include "opennn/core/normalization.h"
#include "opennn/core/profiler.h"
#include "opennn/core/shared_instance.h"
#include "opennn/core/tensor_operations.h"
#include "opennn/core/tensor_types.h"
#include "opennn/network/forward_propagation.h"
#include "opennn/network/layers/layer_registry.h"

#ifdef OPENNN_HAS_CUDA
#include "opennn/core/device_backend.h"
#include "opennn/core/cuda/cudnn_frontend_utilities.h"
#include "opennn/core/cuda/kernel_attention.cuh"
#include "opennn/network/layers/kernel_grouped_query_attention.cuh"
#endif

namespace opennn
{

static void grouped_attention_gpu(const TensorView&, const TensorView&, const TensorView&, TensorView&, Index, Index, Index, bool causal, float, Index, float*, const int*);

// Which backend an attention launch took is otherwise invisible from outside:
// a benchmark could publish a number from the materialized fallback without
// knowing. The counters cost nothing unless the profiler is on, and they count
// launches, so a replayed CUDA graph adds nothing after its capture.
#ifdef OPENNN_HAS_CUDA
static void note_attention_backend(const char* key)
{
    if (profiler::is_enabled()) profiler::stats().add(key, 0.0);
}
#endif
static void rope_forward_gpu(const TensorView&, const TensorView&, const TensorView&, TensorView&, Index, Index, Index);

void rotary_build_tables(TensorView& cos_table, TensorView& sin_table,
                         Index sequence_length, Index rotary_dim, float base)
{
    float* cos_data = cos_table.as<float>();
    float* sin_data = sin_table.as<float>();
    const Index half = rotary_dim / 2;

    #pragma omp parallel for schedule(static)
    for (Index pos = 0; pos < sequence_length; ++pos)
        for (Index i = 0; i < half; ++i)
        {
            const float inv_freq = 1.0f / powf(base, (2.0f * float(i)) / float(rotary_dim));
            const float angle    = float(pos) * inv_freq;
            const float c = cosf(angle);
            const float s = sinf(angle);
            cos_data[pos * rotary_dim + i]        = c;
            cos_data[pos * rotary_dim + i + half] = c;
            sin_data[pos * rotary_dim + i]        = s;
            sin_data[pos * rotary_dim + i + half] = s;
        }
}

static void rotary_forward_cpu(const TensorView& input, const TensorView& cos_table, const TensorView& sin_table,
                        TensorView& output, Index head_dim, Index rotary_dim, Index position_offset)
{
    const Index seq       = input.get_shape()[1];
    const Index model_dim = input.get_shape().back();
    const Index num_heads = model_dim / head_dim;
    const Index rows      = input.size() / model_dim;
    const Index half      = rotary_dim / 2;

    const auto rotate = [&](Index row)
    {
        const Index pos = row % seq + position_offset;
        const float* cr = cos_table.as<float>() + pos * rotary_dim;
        const float* sr = sin_table.as<float>() + pos * rotary_dim;

        for (Index h = 0; h < num_heads; ++h)
        {
            const Index base = row * model_dim + h * head_dim;
            const float* x = input.as<float>() + base;
            float* y = output.as<float>() + base;

            for (Index j = 0; j < half; ++j)
                y[j] = x[j] * cr[j] - x[j + half] * sr[j];
            for (Index j = half; j < rotary_dim; ++j)
                y[j] = x[j] * cr[j] + x[j - half] * sr[j];
            for (Index j = rotary_dim; j < head_dim; ++j)
                y[j] = x[j];
        }
    };

    if (rows == 1) return rotate(0);

    const bool parallel = input.size() >= 65536;
    #pragma omp parallel for schedule(static) if(parallel)
    for (Index row = 0; row < rows; ++row) rotate(row);
}

void rotary_forward(const TensorView& input, const TensorView& cos_table, const TensorView& sin_table,
                    TensorView& output, Index head_dim, Index rotary_dim, Index position_offset)
{
    if (input.is_cuda()) return rope_forward_gpu(input, cos_table, sin_table, output, head_dim, rotary_dim, position_offset);
    rotary_forward_cpu(input, cos_table, sin_table, output, head_dim, rotary_dim, position_offset);
}

void grouped_attention_forward(const TensorView& query, const TensorView& key, const TensorView& value,
                               TensorView& output, Index n_query_heads, Index n_kv_heads, Index head_dim,
                               bool causal, float scale, Index query_position_offset,
                               float* decode_partials, const int* position_device)
{
    if (query.is_cuda())
        return grouped_attention_gpu(query, key, value, output, n_query_heads, n_kv_heads, head_dim,
                                     causal, scale, query_position_offset, decode_partials,
                                     position_device);

    const Index batch     = query.get_shape()[0];
    const Index query_seq = query.get_shape()[1];
    const Index key_seq   = key.get_shape()[1];
    const Index group     = n_query_heads / n_kv_heads;

    const float* Q = query.as<float>();
    const float* K = key.as<float>();
    const float* V = value.as<float>();
    float* O       = output.as<float>();

    const auto q_off = [&](Index b, Index t, Index h) {
        return ((b * query_seq + t) * n_query_heads + h) * head_dim;
    };
    const auto kv_off = [&](Index b, Index t, Index h) {
        return ((b * key_seq + t) * n_kv_heads + h) * head_dim;
    };

    const auto calculate_weights = [&](Index b, Index i, Index hq, Index hkv,
                                       Index valid, float* scores) {
        const Map<const VectorR> q_map(Q + q_off(b, i, hq), head_dim);

        float max_score = NEG_INFINITY;
        for (Index j = 0; j < valid; ++j)
        {
            const float dot =
                q_map.dot(Map<const VectorR>(K + kv_off(b, j, hkv), head_dim)) * scale;
            scores[j] = dot;
            max_score = max(max_score, dot);
        }

        Map<Array<float, Dynamic, 1>> score_map(scores, valid);
        score_map = (score_map - max_score).exp();
        return 1.0f / score_map.sum();
    };

    const auto write_output = [&](Index b, Index i, Index hq, Index hkv,
                                  Index valid, const float* scores, float inv_sum) {
        Map<VectorR> o_map(O + q_off(b, i, hq), head_dim);
        o_map.setZero();
        for (Index j = 0; j < valid; ++j)
            o_map += (scores[j] * inv_sum)
                   * Map<const VectorR>(V + kv_off(b, j, hkv), head_dim);
    };

    const auto attend_head = [&](Index b, Index hq, float* scores) {
        const Index hkv = hq / group;

        for (Index i = 0; i < query_seq; ++i)
        {
            const Index valid = causal ? min(query_position_offset + i + 1, key_seq) : key_seq;
            const float inv_sum = calculate_weights(b, i, hq, hkv, valid, scores);
            write_output(b, i, hq, hkv, valid, scores, inv_sum);
        }
    };

    // Scratch for the whole team rather than `min(threads, heads)`: a smaller
    // team would make libgomp shrink its pool and rebuild it at the next full
    // region (see Backend::set_threads_number). Threads past the last head
    // draw no iterations.
    const Index heads_count = batch * n_query_heads;
    const int workers = max(1, omp_get_max_threads());
    vector<float> score_storage(size_t(workers) * size_t(key_seq));

    #pragma omp parallel
    {
        float* const scores = score_storage.data()
            + size_t(omp_get_thread_num()) * size_t(key_seq);

        #pragma omp for schedule(static)
        for (Index head = 0; head < heads_count; ++head)
            attend_head(head / n_query_heads, head % n_query_heads, scores);
    }
}

// Every head of every token is a row of its own for the RMS normalization.
void qk_norm_forward(const TensorView& input, const TensorView& weight, TensorView& output,
                     Index head_dim, float epsilon)
{
    const Shape heads{input.size() / head_dim, head_dim};
    TensorView head_rows = output.reshape(heads);
    TensorView no_statistics;
    rms_normalization_forward(input.reshape(heads), weight, no_statistics, head_rows, epsilon);
}

#ifdef OPENNN_HAS_CUDA

static void rope_forward_gpu(const TensorView& input, const TensorView& cos_table, const TensorView& sin_table,
                             TensorView& output, Index head_dim, Index rotary_dim, Index position_offset)
{
    const int seq       = to_int(input.get_shape()[1]);
    const int model_dim = to_int(input.flat_columns());
    const int rows      = to_int(input.flat_rows());

    output.dispatch([&]<typename T>() {
        rope_forward_cuda<T>(rows, seq, model_dim, to_int(head_dim), to_int(rotary_dim), to_int(position_offset),
                             input.as<T>(), output.as<T>(),
                             cos_table.as<float>(), sin_table.as<float>());
    });
}

static void grouped_attention_gemm(cublasHandle_t handle,
                                   cublasOperation_t transa, cublasOperation_t transb,
                                   int m, int n, int k, float alpha,
                                   const void* A, cudaDataType_t a_type, int lda, long long stride_a,
                                   const void* B, cudaDataType_t b_type, int ldb, long long stride_b,
                                   void* C, cudaDataType_t c_type, int ldc, long long stride_c,
                                   int batch_count)
{
    const float beta = 0.0f;
    CHECK_CUBLAS(cublasGemmStridedBatchedEx(handle,
                                            transa, transb, m, n, k,
                                            &alpha,
                                            A, a_type, lda, stride_a,
                                            B, b_type, ldb, stride_b,
                                            &beta,
                                            C, c_type, ldc, stride_c,
                                            batch_count,
                                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

template<typename T>
static void zero_grouped_attention_value_tail(T* values, int batch_heads,
                                              int key_seq, int valid_key_seq, int head_dim)
{
    if (valid_key_seq >= key_seq)
        return;

    const size_t tail_bytes = size_t(key_seq - valid_key_seq) * head_dim * sizeof(T);
    for (int i = 0; i < batch_heads; ++i)
        CHECK_CUDA(cudaMemsetAsync(values + (Index(i) * key_seq + valid_key_seq) * head_dim,
                                   0, tail_bytes, device::get_compute_stream()));
}

template<typename T>
static bool grouped_attention_gemm_gpu(const int batch, const int query_seq, const int key_seq,
                                       const int n_query_heads, const int n_kv_heads, const int head_dim,
                                       const float scale, const int query_position_offset, const bool causal,
                                       const T* Q, const T* K, const T* V, T* O)
{
    const int group = n_kv_heads > 0 ? n_query_heads / n_kv_heads : 0;
    if (group < 1 || group * n_kv_heads != n_query_heads || key_seq <= 0 || head_dim <= 0)
        return false;

    constexpr bool is_fp32 = is_same_v<T, float>;
    const cudaDataType_t dtype = is_fp32 ? CUDA_R_32F : CUDA_R_16BF;

    const Index q_elems  = Index(query_seq) * n_query_heads * head_dim;
    const Index kv_elems = Index(key_seq) * n_kv_heads * head_dim;
    const Index s_elems  = Index(n_query_heads) * query_seq * key_seq;

    const Index per_batch_bytes = s_elems * Index(sizeof(float))
                                + (is_fp32 ? 0 : s_elems * Index(sizeof(T)))
                                + 2 * (q_elems + kv_elems) * Index(sizeof(T));

    constexpr Index budget_bytes = Index(256) << 20;
    const int chunk = to_int(max(Index(1), min(Index(batch), budget_bytes / per_batch_bytes)));

    auto aligned = [](Index bytes) { return (bytes + 15) & ~Index(15); };
    const Index scores_bytes = aligned(Index(chunk) * s_elems * Index(sizeof(float)));
    const Index probs_bytes  = is_fp32 ? 0 : aligned(Index(chunk) * s_elems * Index(sizeof(T)));
    const Index q_bytes      = aligned(Index(chunk) * q_elems * Index(sizeof(T)));
    const Index kv_bytes     = aligned(Index(chunk) * kv_elems * Index(sizeof(T)));

    try
    {
        char* const base = static_cast<char*>(ensure_shared_scratch(
            size_t(scores_bytes + probs_bytes + 2 * q_bytes + 2 * kv_bytes)));
        const cublasHandle_t handle = device::get_cublas_handle();
        const device::CublasPointerModeGuard pointer_mode(
            handle, CUBLAS_POINTER_MODE_HOST);
        const device::CublasMathModeGuard math_mode(handle, CUBLAS_DEFAULT_MATH);

        float* scores = reinterpret_cast<float*>(base);
        T* probs      = is_fp32 ? reinterpret_cast<T*>(scores)
                                : reinterpret_cast<T*>(base + scores_bytes);
        T* Qt         = reinterpret_cast<T*>(base + scores_bytes + probs_bytes);
        T* Ot         = reinterpret_cast<T*>(base + scores_bytes + probs_bytes + q_bytes);
        T* Kt         = reinterpret_cast<T*>(base + scores_bytes + probs_bytes + 2 * q_bytes);
        T* Vt         = reinterpret_cast<T*>(base + scores_bytes + probs_bytes + 2 * q_bytes + kv_bytes);

        const int mq = group * query_seq;
        const int valid_key_seq = causal ? min(query_position_offset + query_seq, key_seq) : key_seq;

        for (int b0 = 0; b0 < batch; b0 += chunk)
        {
            const int bc = min(chunk, batch - b0);
            const int batch_count = bc * n_kv_heads;

            split_heads_cuda<T>(Index(bc) * q_elems, Q + Index(b0) * q_elems, Qt,
                                query_seq, n_query_heads, head_dim);
            split_heads_cuda<T>(Index(bc) * kv_elems, K + Index(b0) * kv_elems, Kt,
                                key_seq, n_kv_heads, head_dim);
            split_heads_cuda<T>(Index(bc) * kv_elems, V + Index(b0) * kv_elems, Vt,
                                key_seq, n_kv_heads, head_dim);

            zero_grouped_attention_value_tail(Vt, bc * n_kv_heads,
                                              key_seq, valid_key_seq, head_dim);

            grouped_attention_gemm(handle,
                                   CUBLAS_OP_T, CUBLAS_OP_N, key_seq, mq, head_dim, scale,
                                   Kt, dtype, head_dim, Index(key_seq) * head_dim,
                                   Qt, dtype, head_dim, Index(mq) * head_dim,
                                   scores, CUDA_R_32F, key_seq, Index(mq) * key_seq,
                                   batch_count);

            grouped_attention_softmax_cuda<T>(bc * n_query_heads * query_seq, query_seq, key_seq,
                                              query_position_offset, causal, scores, probs);

            grouped_attention_gemm(handle,
                                   CUBLAS_OP_N, CUBLAS_OP_N, head_dim, mq, key_seq, 1.0f,
                                   Vt, dtype, head_dim, Index(key_seq) * head_dim,
                                   probs, dtype, key_seq, Index(mq) * key_seq,
                                   Ot, dtype, head_dim, Index(mq) * head_dim,
                                   batch_count);

            concatenate_heads_cuda<T>(Index(bc) * q_elems, Ot, O + Index(b0) * q_elems,
                                query_seq, n_query_heads, head_dim);
        }
    }
    catch (...)
    {
        // Under the growth guard a scratch that has to grow throws. Falling back
        // would put the generic kernel into the CUDA graph being captured, so the
        // error goes on to the capture, which grows the workspace and retries,
        // as run_frontend does for the cuDNN graphs.
        if (device::cuda_allocation_growth_forbidden()) throw;

        device::reset_last_error();
        return false;
    }

    return true;
}

// The cuDNN flash-attention plans a layer runs: one per prefill capacity, for a
// single sequence, always bottom-right causal with padded lengths. The key is
// the query capacity, the key/value capacity, the head counts and the head size.
struct GroupedQueryAttention::GraphCache
{
    using Key = tuple<Index, Index, Index, Index, Index>;

    // A built plan is shared by every layer with its key (see
    // build_prefill_plan). run_slot takes the slot by non-const reference;
    // built without autotune it never changes it. The mutex serializes
    // launches of the same plan from different threads.
    struct PrefillPlan
    {
        mutable cudnn_frontend::GraphSlot slot;
        cudnn_frontend::SdpaForwardTensors tensors;
        mutable mutex execute_mutex;

        cudnn_frontend::VariantPack bind(const TensorView& query, const TensorView& keys,
                                         const TensorView& values, const TensorView& output,
                                         Index total, const TensorView& lengths, device::PinnedBuffer& pinned) const;
        void execute(cudnn_frontend::VariantPack& pack) const
        {
            const lock_guard lock(execute_mutex);
            cudnn_frontend::run_slot(slot, pack, "gqa sdpa execute", false);
            note_attention_backend("gqa:prefill_sdpa");
        }
    };

    shared_ptr<const PrefillPlan> prefill(const Key&);
    mutex access_mutex;
    // A null entry remembers that this shape failed to build.
    map<Key, shared_ptr<const PrefillPlan>> prefill_entries;
};

static void grouped_attention_gpu(const TensorView& query, const TensorView& key, const TensorView& value,
                                  TensorView& output, Index n_query_heads, Index n_kv_heads, Index head_dim,
                                  bool causal, float scale, Index query_position_offset,
                                  float* decode_partials, const int* kv_length_device)
{
    const int batch      = to_int(query.get_shape()[0]);
    const int query_seq  = to_int(query.get_shape()[1]);
    const int key_seq    = to_int(key.get_shape()[1]);
    const int q_heads    = to_int(n_query_heads);
    const int kv_heads   = to_int(n_kv_heads);
    const int dim        = to_int(head_dim);
    const int pos_offset = to_int(query_position_offset);

    if (batch == 0 || query_seq == 0 || q_heads == 0) return;

    const bool decode = batch == 1 && query_seq == 1 && causal && decode_partials
                     && grouped_attention_decode_supported(dim, q_heads, kv_heads);

    output.dispatch([&]<typename T>() {

        if (!decode
            && grouped_attention_gemm_gpu<T>(batch, query_seq, key_seq,
                                             q_heads, kv_heads, dim,
                                             scale, pos_offset, causal,
                                             query.as<T>(), key.as<T>(), value.as<T>(), output.as<T>()))
        {
            note_attention_backend("gqa:gemm");
            return;
        }

        note_attention_backend(decode ? "gqa:decode_split" : "gqa:kernel");
        grouped_attention_cuda<T>(batch, query_seq, key_seq, q_heads, kv_heads,
                                  dim, scale, pos_offset, causal,
                                  kv_length_device, decode ? decode_partials : nullptr,
                                  query.as<T>(), key.as<T>(), value.as<T>(), output.as<T>());
    });
}

static void qk_rope_cache_append(const TensorView& qkv_row, const TensorView& q_norm_weight,
                                 const TensorView& k_norm_weight, const TensorView& cos_table,
                                 const TensorView& sin_table, TensorView& q_out,
                                 TensorView& key_cache, TensorView& value_cache,
                                 Index n_query_heads, Index n_kv_heads, Index head_dim,
                                 float epsilon, const int* position_device)
{
    throw_if(!qkv_row.is_cuda() || !position_device, "qk_rope_cache_append: GPU tensors and a device position are required.");

    q_out.dispatch([&]<typename T>() {
        qk_rope_cache_append_cuda<T>(to_int(n_query_heads), to_int(n_kv_heads), to_int(head_dim),
                                     epsilon, position_device, qkv_row.as<T>(),
                                     q_norm_weight.as<float>(), k_norm_weight.as<float>(),
                                     cos_table.as<float>(), sin_table.as<float>(),
                                     q_out.as<T>(), key_cache.as<T>(), value_cache.as<T>());
    });
}

#else

struct GroupedQueryAttention::GraphCache {};

OPENNN_CUDA_STUB(void, grouped_attention_gpu, (const TensorView&, const TensorView&, const TensorView&, TensorView&, Index, Index, Index, bool, float, Index, float*, const int*))
OPENNN_CUDA_STUB(void, rope_forward_gpu, (const TensorView&, const TensorView&, const TensorView&, TensorView&, Index, Index, Index))

#endif

GroupedQueryAttention::~GroupedQueryAttention() = default;

bool GroupedQueryAttention::decode_reads_device_length() const noexcept
{
#ifdef OPENNN_HAS_CUDA
    // The fused path appends the token at the device position, and only the
    // split decode kernel reads that position: every other attention kernel
    // takes the past length as a launch argument.
    return qkv_fused && use_qk_norm
        && grouped_attention_decode_supported(int(head_dim), int(q_heads), int(kv_heads));
#else
    return false;
#endif
}

bool GroupedQueryAttention::grow_kv_cache(const Buffer& cache, Buffer& grown, const Index tokens,
                                          const Index preserved, const DeviceStream stream) const
{
    const Index context = get_sequence_length();
    Index rows = min(Index(256), context);
    while (rows < min(tokens, context)) rows = min(2 * rows, context);

    const Index row_bytes = kv_dim() * Index(type_bytes(compute_dtype));
    const Index half = cache.byte_size() / 2;
    throw_if(cache.byte_size() % (2 * row_bytes) != 0 || preserved * row_bytes > half,
             "GroupedQueryAttention '{}': a KV cache of {} bytes cannot keep a prefix of {} tokens.",
             get_label(), cache.byte_size(), preserved);
    if (half >= rows * row_bytes) return false;

    grown.resize_bytes(2 * rows * row_bytes, Device::CUDA);
    device::set_zero_async(grown.data(), grown.byte_size(), stream);
    if (preserved == 0) return true;

    // The keys fill the first half and the values the second.
    device::copy_async(grown.data(), cache.data(), preserved * row_bytes,
                       device::CopyKind::DeviceToDevice, stream);
    device::copy_async(grown.as<char>() + rows * row_bytes, cache.as<char>() + half,
                       preserved * row_bytes, device::CopyKind::DeviceToDevice, stream);
    return true;
}

vector<ParameterSlot> GroupedQueryAttention::parameter_slots()
{
    // Inference only, so no slot has a gradient. A projection is quantized per output row.
    const auto projection = [this](TensorView& weights, TensorView& scale, Index rows, Index columns)
    {
        return ParameterSlot{.parameter = &weights, .spec = {{rows, columns}, weights_dtype},
                             .quantization = {rows, 0}, .scale = &scale};
    };

    const Index hidden = get_hidden();
    const TensorSpec norm{Shape{head_dim}, Type::FP32};

    return {
        projection(q_proj, q_scale, q_dim(),  hidden),
        projection(k_proj, k_scale, kv_dim(), hidden),
        projection(v_proj, v_scale, kv_dim(), hidden),
        projection(o_proj, o_scale, hidden,   q_dim()),
        {.parameter = &q_norm, .spec = norm, .present = use_qk_norm},
        {.parameter = &k_norm, .spec = norm, .present = use_qk_norm},
    };
}

vector<TensorSpec> GroupedQueryAttention::get_forward_specs(Index batch_size) const
{
    const Index sequence_length = get_sequence_length();
    TensorSpec fused_qkv, decode_partials, lengths;
#ifdef OPENNN_HAS_CUDA
    if (batch_size == 1)
    {
        fused_qkv = {{1, 1, q_dim() + 2 * kv_dim()}, compute_dtype};
        if (grouped_attention_decode_supported(to_int(head_dim), to_int(q_heads), to_int(kv_heads)))
            decode_partials = {{q_heads * GROUPED_ATTENTION_DECODE_SPLITS * (head_dim + 2)}, Type::FP32};
    }
    if (compute_dtype == Type::BF16)
        lengths = {{2 * Index(sizeof(int32_t))}, Type::INT8};
#endif

    // A single sequence writes its values and rotated keys straight into the
    // KV cache; only a batch stages them in the Value and RotatedKey slots.
    const TensorSpec staged_kv = batch_size == 1
        ? TensorSpec{}
        : TensorSpec{{1, sequence_length, kv_dim()}, compute_dtype};

    vector<TensorSpec> specs = {
        {{1, sequence_length, q_dim()},  compute_dtype},
        {{1, sequence_length, kv_dim()}, compute_dtype},
        staged_kv,
        {{1, sequence_length, q_dim()},  compute_dtype},
        staged_kv,
        {{1, sequence_length, q_dim()},  compute_dtype},
        fused_qkv,
        decode_partials,
        lengths,
        {{batch_size, sequence_length, get_hidden()}, compute_dtype},
    };

    // Every slot but the output is scratch of the layer's own steps.
    for(size_t slot = Query; slot < Output; ++slot)
        specs[slot - 1].kind = ForwardSlotKind::Transient;

    return specs;
}

// Every attention layer of a model builds the same table -- it depends only on
// the context capacity, the head size and theta -- so the layers share one: at
// a 32k context that is 32 MiB of fp32 once instead of once per layer.
void GroupedQueryAttention::prepare_rope_tables(const Device target_device)
{
    const Index sequence_length = get_sequence_length();
    const Index table_bytes = sequence_length * head_dim * Index(sizeof(float));
    if (rope_tables && rope_tables->byte_size() == 2 * table_bytes
        && rope_tables->get_device() == target_device)
        return;

    using Key = tuple<Index, Index, uint32_t, Device>;
    const Key key{sequence_length, head_dim, bit_cast<uint32_t>(rope_theta), target_device};
    rope_tables = shared_instance<Key, Buffer>(key, [&]
    {
        auto built = make_shared<Buffer>(Device::CPU);
        built->resize_bytes(2 * table_bytes, Device::CPU);

        TensorView cos_view(built->data(), {sequence_length, head_dim});
        TensorView sin_view(built->as<char>() + table_bytes,
                            {sequence_length, head_dim});
        rotary_build_tables(cos_view, sin_view, sequence_length, head_dim, rope_theta);

#ifdef OPENNN_HAS_CUDA
        if (target_device == Device::CUDA)
            built->migrate_to(Device::CUDA, device::get_compute_stream());
#endif
        return built;
    });
}

// The fused projection is one GEMM over the Q, K and V weights, so they, and
// with INT8 weights their scales, must lie back to back.
void GroupedQueryAttention::on_parameters_linked()
{
    const auto adjacent = [](const TensorView& a, const TensorView& b)
    {
        return a.get_data() && a.get_type() == b.get_type()
            && a.as<const char>() + a.byte_size() == b.get_data();
    };

    const bool scales_fused = adjacent(q_scale, k_scale) && adjacent(k_scale, v_scale);
    qkv_scale = scales_fused
        ? TensorView(q_scale.get_data(), {q_dim() + 2 * kv_dim()}, Type::FP32, q_scale.get_device())
        : TensorView{};

    qkv_fused = adjacent(q_proj, k_proj) && adjacent(k_proj, v_proj) && (!q_proj.is_int8() || scales_fused);
}

void GroupedQueryAttention::set_parameters_random()
{
    if (q_norm.get_data()) q_norm.as_vector().setOnes();
    if (k_norm.get_data()) k_norm.as_vector().setOnes();
}

void GroupedQueryAttention::back_propagate(ForwardPropagation&, BackPropagation&, size_t) const
{
    throw runtime_error("GroupedQueryAttention is inference-only: back-propagation is not implemented.");
}

// The batch shares the rotary tables and reuses the same scratch for each
// sequence. Only a single sequence can append to a persistent KV cache.
struct GroupedQueryAttention::Pass
{
    vector<TensorView>& slots;
    TensorView cos, sin;
    TensorView keys, values;
    Index past;
    bool fuse_qkv;
    const int* position_device;
};

GroupedQueryAttention::Pass GroupedQueryAttention::prepare_pass(ForwardPropagation& fp, size_t layer)
{
    auto& slots = fp.slots[layer];
    const TensorView& input = fp.inputs[layer][Input];
    const Index seq = input.get_shape()[1];
    const Index past = fp.past_length;
    const Index context = get_sequence_length();
    const bool single = fp.batch_size == 1;
    throw_if(seq < 1 || seq > fp.get_sequence_capacity(),
             "GroupedQueryAttention: query length {} exceeds its temporary capacity {}.",
             seq, fp.get_sequence_capacity());
    throw_if(past < 0 || past > context - seq,
             "GroupedQueryAttention: query of length {} at {} exceeds the {}-token KV cache.", seq, past, context);
    throw_if(!single && past != 0,
             "GroupedQueryAttention: KV-cache decoding requires batch size 1.");

    const Device device = input.get_device();
    const Type act = input.get_type();
    prepare_rope_tables(device);
    const Shape table{context, head_dim};
    const bool fused = single && seq == 1 && qkv_fused && input.is_cuda();
    Pass pass{slots,
              {rope_tables->data(), table, Type::FP32, device},
              {static_cast<float*>(rope_tables->data()) + table.size(), table, Type::FP32, device},
              slots[RotatedKey], slots[Value], past, fused,
              fused && use_qk_norm ? static_cast<const int*>(fp.position_device.data()) : nullptr};

    if (!single) return pass;

    Buffer& cache = (*fp.layer_session_state_storage)[layer];
    const Index row_bytes = kv_dim() * Index(type_bytes(act));
    const Index capacity = grows_kv_cache(act) && !cache.empty()
        ? cache.byte_size() / (2 * row_bytes) : context;
    throw_if(past + seq > capacity,
             "GroupedQueryAttention: reserve KV before extending past {} tokens.", capacity);

    const Index half = capacity * row_bytes;
    // Resizing an externally supplied view would discard its cached prefix.
    if (cache.byte_size() != 2 * half || cache.get_device() != device)
        cache.resize_bytes(2 * half, device);
    pass.keys = {cache.data(), {1, capacity, kv_dim()}, act, device};
    pass.values = {cache.as<char>() + half, pass.keys.get_shape(), act, device};
    return pass;
}

void GroupedQueryAttention::prepare_qkv(Pass& pass, const TensorView& input, TensorView& rotated_query) const
{
    const Index seq = input.get_shape()[1];
    const Index kd = kv_dim();
    const Index qd = q_dim();
    const Type act = input.get_type();
    const Device device = input.get_device();
    const Index elem = Index(type_bytes(act));
    const auto append_rows = [&](const TensorView& store)
    {
        return TensorView(store.as<char>() + pass.past * kd * elem, {1, seq, kd}, act, device);
    };

    TensorView q = pass.slots[Query].reshape_prefix({1, seq, qd});
    TensorView k = pass.slots[Key].reshape_prefix({1, seq, kd});
    TensorView values = append_rows(pass.values);
#ifdef OPENNN_HAS_CUDA
    if (pass.fuse_qkv)
    {
        TensorView& row = pass.slots[FusedQkv];
        const TensorView weights(q_proj.get_data(), {qd + 2 * kd, get_hidden()}, q_proj.get_type(), device);
        linear_forward_transposed(input, weights, row, qkv_scale);

        if (pass.position_device)
            return qk_rope_cache_append(row, q_norm, k_norm, pass.cos, pass.sin, rotated_query,
                                        pass.keys, pass.values, q_heads, kv_heads, head_dim,
                                        rms_epsilon, pass.position_device);

        char* const data = row.as<char>();
        q = {data, {1, 1, qd}, act, device};
        k = {data + qd * elem, {1, 1, kd}, act, device};
        device::copy_async(values.get_data(), data + (qd + kd) * elem, kd * elem,
                           device::CopyKind::DeviceToDevice, device::get_compute_stream());
    }
    else
#endif
    {
        linear_forward_transposed(input, q_proj, q, q_scale);
        linear_forward_transposed(input, k_proj, k, k_scale);
        linear_forward_transposed(input, v_proj, values, v_scale);
    }

    if (use_qk_norm)
    {
        qk_norm_forward(q, q_norm, q, head_dim, rms_epsilon);
        qk_norm_forward(k, k_norm, k, head_dim, rms_epsilon);
    }

    TensorView keys = append_rows(pass.keys);
    rotary_forward(q, pass.cos, pass.sin, rotated_query, head_dim, head_dim, pass.past);
    rotary_forward(k, pass.cos, pass.sin, keys, head_dim, head_dim, pass.past);
}

void GroupedQueryAttention::forward_propagate(ForwardPropagation& fp, size_t layer, ForwardPropagationMode)
{
    Pass pass = prepare_pass(fp, layer);
    const TensorView& input = fp.inputs[layer][Input];
    const Index seq = input.get_shape()[1];
    const Index total = pass.past + seq;
    const Shape shape{1, seq, get_hidden()};
    const Index bytes = shape.size() * Index(type_bytes(input.get_type()));
    const auto sequence = [&](const TensorView& view, Index b)
    {
        return TensorView(view.as<char>() + b * bytes, shape, input.get_type(), input.get_device());
    };

    TensorView query = pass.slots[RotatedQuery].reshape_prefix({1, seq, q_dim()});
    TensorView attention = pass.slots[AttentionOutput].reshape_prefix(query.get_shape());
    const auto run_batch = [&](const auto& attend)
    {
        for (Index b = 0; b < fp.batch_size; ++b)
        {
            prepare_qkv(pass, sequence(input, b), query);
            attend();
            TensorView output = sequence(pass.slots[Output], b);
            linear_forward_transposed(attention, o_proj, output, o_scale);
        }
    };

#ifdef OPENNN_HAS_CUDA
    const bool prefill = seq > 1 && input.is_cuda() && input.is_bf16();
    if (prefill)
    {
        const GraphCache::Key key{fp.get_sequence_capacity(), pass.keys.get_shape()[1], q_heads, kv_heads, head_dim};
        if (const auto plan = graph_cache->prefill(key))
        {
            auto pack = plan->bind(query, pass.keys, pass.values, attention, total,
                                   pass.slots[SdpaLengths], fp.layer_pinned_storage[layer]);
            return run_batch([&] { plan->execute(pack); });
        }
    }
#endif

    // A replayed decode graph reads its position on device. Its views must
    // span the whole cache even when the graph was captured at an early token.
    const Index rows = pass.position_device ? pass.keys.get_shape()[1] : total;
    const TensorView keys = pass.keys.reshape_prefix({1, rows, kv_dim()});
    const TensorView values = pass.values.reshape_prefix(keys.get_shape());
    const float scale = 1.0f / sqrt(float(head_dim));
    auto* partials = static_cast<float*>(pass.slots[DecodePartials].get_data());
    run_batch([&] {
#ifdef OPENNN_HAS_CUDA
        if (prefill) note_attention_backend("gqa:prefill_fallback");
#endif
        grouped_attention_forward(query, keys, values, attention, q_heads, kv_heads, head_dim,
                                  true, scale, pass.past, partials, pass.position_device);
    });
}

#ifdef OPENNN_HAS_CUDA

// The prefill plan has nothing per layer in it -- its key is capacities,
// heads and head size -- so the attention layers of a model share one rather
// than each building its own: for Qwen3-4B that is one build instead of 36 of
// about 280 ms each on an RTX 4080, most of a session's warm-up. Only a plan
// that built is shared; the failure record and bounded cache stay per layer,
// and a plan lives as long as some layer's entry holds it.
static shared_ptr<const GroupedQueryAttention::GraphCache::PrefillPlan>
build_prefill_plan(const GroupedQueryAttention::GraphCache::Key& key)
{
    PROFILE_SCOPE_HOST("gqa:sdpa_build");

    const auto [max_q, max_kv, q_heads, kv_heads, head_dim] = key;

    auto plan = make_shared<GroupedQueryAttention::GraphCache::PrefillPlan>();
    plan->tensors = cudnn_frontend::build_sdpa_forward(plan->slot, {
        .query_heads = q_heads, .kv_heads = kv_heads,
        .query_sequence = max_q, .kv_sequence = max_kv, .head_dim = head_dim,
        .scale = 1.0f / sqrt(float(head_dim)),
        .causal = cudnn_frontend::SdpaCausal::BottomRight,
        .name = "gqa_prefill", .query_lengths_name = "SeqQ", .kv_lengths_name = "SeqKV"},
        "gqa sdpa", false);
    return plan;
}

shared_ptr<const GroupedQueryAttention::GraphCache::PrefillPlan>
GroupedQueryAttention::GraphCache::prefill(const Key& key)
{
    const lock_guard lock(access_mutex);
    if (const auto found = prefill_entries.find(key); found != prefill_entries.end())
        return found->second;

    detail::make_bounded_cache_room(prefill_entries, cudnn_frontend::graph_cache_capacity);
    shared_ptr<const PrefillPlan> plan;
    try
    {
        plan = shared_instance<Key, PrefillPlan>(key, [&] { return build_prefill_plan(key); });
    }
    catch (const exception& e)
    {
        logging::warning() << "GroupedQueryAttention: cuDNN flash-attention prefill unavailable ("
                           << e.what() << "); using the generic kernel.\n";
    }
    prefill_entries.emplace(key, plan);
    return plan;
}

// All sequences in this batch reuse the same addresses and lengths.
cudnn_frontend::VariantPack GroupedQueryAttention::GraphCache::PrefillPlan::bind(
    const TensorView& query, const TensorView& keys, const TensorView& values, const TensorView& output,
    Index total, const TensorView& lengths, device::PinnedBuffer& pinned) const
{
    constexpr Index bytes = 2 * sizeof(int32_t);
    pinned.resize_bytes(bytes);
    int32_t* const host = pinned.as<int32_t>();
    host[0] = int32_t(query.get_shape()[1]);
    host[1] = int32_t(total);
    device::copy_async(lengths.get_data(), host, bytes,
                       device::CopyKind::HostToDevice, device::get_compute_stream());

    return {{tensors.Q, query.get_data()}, {tensors.K, keys.get_data()}, {tensors.V, values.get_data()},
            {tensors.O, output.get_data()}, {tensors.SeqQ, lengths.as<int32_t>()},
            {tensors.SeqKV, lengths.as<int32_t>() + 1}};
}

#endif

GroupedQueryAttention::GroupedQueryAttention(const Shape& new_input_shape,
                                             Index new_q_heads, Index new_kv_heads, Index new_head_dim,
                                             float new_rope_theta, float new_rms_epsilon,
                                             bool new_use_qk_norm,
                                             const string& new_name)
    : Layer(LayerType::GroupedQueryAttention, Trainability::Untrainable), graph_cache(make_unique<GraphCache>())
{
    set(new_input_shape, new_q_heads, new_kv_heads, new_head_dim,
        new_rope_theta, new_rms_epsilon, new_use_qk_norm, new_name);
}

void GroupedQueryAttention::set(const Shape& new_input_shape,
                                Index new_q_heads, Index new_kv_heads, Index new_head_dim,
                                float new_rope_theta, float new_rms_epsilon,
                                bool new_use_qk_norm,
                                const string& new_label)
{
    mark_parameter_layout_changed();
    // The query heads split into equal groups, each reading one key/value head.
    // The default-constructed layer, with no heads at all, is still accepted.
    throw_if(new_q_heads > 0 && (new_kv_heads <= 0 || new_q_heads % new_kv_heads != 0),
             "GroupedQueryAttention: {} query heads cannot be grouped over {} key/value heads.",
             new_q_heads, new_kv_heads);

    set_label(new_label);

    input_shape = {new_input_shape.dim_or_zero(0), new_input_shape.dim_or_zero(1)};
    q_heads = new_q_heads;
    kv_heads = new_kv_heads;
    head_dim = new_head_dim;
    rope_theta = new_rope_theta;
    rms_epsilon = new_rms_epsilon;
    use_qk_norm = new_use_qk_norm;
    rope_tables.reset();
}

void GroupedQueryAttention::apply_input_shape(const Shape& new_input_shape)
{
    mark_parameter_layout_changed();
    if (new_input_shape.get_rank() < 2) return;
    input_shape = {new_input_shape[0], new_input_shape[1]};
    rope_tables.reset();
}

void GroupedQueryAttention::read_JSON_body(const Json* element)
{
    set(get_input_shape(), read_json_index(element, "QueryHeads"),
        read_json_index(element, "KeyValueHeads"), read_json_index(element, "HeadDim"),
        read_json_float(element, "RopeTheta"), read_json_float(element, "RmsEpsilon"),
        read_json_bool(element, "QKNorm", true), get_label());
}

void GroupedQueryAttention::write_JSON_body(Json& json) const
{
    json.set({
        {"QueryHeads",    q_heads},
        {"KeyValueHeads", kv_heads},
        {"HeadDim",       head_dim},
        {"RopeTheta",     rope_theta},
        {"RmsEpsilon",    rms_epsilon},
        {"QKNorm",        use_qk_norm}
    });
}

}
