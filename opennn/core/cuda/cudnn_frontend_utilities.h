// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#ifdef OPENNN_HAS_CUDA

#include <cudnn_frontend.h>
#include <filesystem>
#include "opennn/core/log.h"

#include "opennn/core/device_backend.h"
#include "opennn/core/string_utilities.h"
#include "opennn/core/tensor_types.h"

namespace opennn::cudnn_frontend
{
using namespace ::cudnn_frontend;

inline constexpr size_t graph_cache_capacity = 8;

// Encoded as 100 * major + 10 * minor (8.6 -> 860, 12.0 -> 1200). Cached, since
// frontend_enabled() sits on hot paths; a failed query disables the frontend.
inline int device_sm_version()
{
    static const int version = device::cuda_compute_capability() * 10;
    return version;
}

inline bool frontend_enabled()
{
    return device_sm_version() >= 700;
}

inline bool bn_frontend_enabled()
{
    return device_sm_version() >= 800;
}

template<typename GraphCache, typename Body>
bool run_frontend(GraphCache& cache, const char* label, Body&& body)
{
    const lock_guard lock(cache.access_mutex);
    if (cache.disabled) return false;

    try
    {
        body(cache);
        return true;
    }
    catch (const exception& e)
    {
        // Under the growth guard a workspace that has to grow throws, and the caller
        // retries once the guard is lifted: that is no reason to give up on the plan.
        if (device::cuda_allocation_growth_forbidden()) throw;

        cache.disabled = true;

        // throw_frontend_unavailable points at this message, so it is not left to the
        // debug level; one line per call site, not one per layer.
        static atomic_bool reported{false};
        if (!reported.exchange(true) || logging::enabled(logging::Level::Debug))
            logging::warning() << label << ": cudnn-frontend path unavailable ("
                               << e.what() << ").\n";
        return false;
    }
}

[[noreturn]] inline void throw_frontend_unavailable(const string& what)
{
    if (!frontend_enabled())
        throw runtime_error(what + " requires a GPU of compute capability 7.0 or higher.");

    throw runtime_error(
        what + ": no usable cuDNN plan for this shape. The cudnn-frontend message above "
        "names the cause; under memory pressure it is normally a failed workspace or "
        "autotune allocation. Reduce the batch size, or cap the convolution workspace "
        "with device::set_conv_workspace_cap().");
}

inline DataType_t to_dtype(Type t)
{
    switch (t)
    {
        case Type::Auto:
        case Type::FP32: return DataType_t::FLOAT;
        case Type::BF16: return DataType_t::BFLOAT16;
        case Type::INT8: return DataType_t::INT8;
    }

    throw invalid_argument("Unsupported data type for a cuDNN graph.");
}

inline vector<int64_t> nhwc_strides(int64_t c, int64_t h, int64_t w)
{
    return {h * w * c, 1, w * c, c};
}

inline shared_ptr<graph::Graph> new_graph(Type dtype)
{
    auto g = make_shared<graph::Graph>();
    g->set_io_data_type(to_dtype(dtype))
      .set_intermediate_data_type(DataType_t::FLOAT)
      .set_compute_data_type(DataType_t::FLOAT);
    return g;
}

inline shared_ptr<graph::Tensor_attributes>
nhwc_tensor(graph::Graph& graph, const char* name,
            int64_t n, int64_t c, int64_t h, int64_t w)
{
    return graph.tensor(graph::Tensor_attributes()
                        .set_name(name)
                        .set_dim({n, c, h, w})
                        .set_stride(nhwc_strides(c, h, w)));
}

inline void set_nhwc_output(shared_ptr<graph::Tensor_attributes>& tensor,
                     int64_t n, int64_t c, int64_t h, int64_t w)
{
    tensor->set_output(true)
           .set_dim({n, c, h, w})
           .set_stride(nhwc_strides(c, h, w));
}

using VariantPack = unordered_map<shared_ptr<graph::Tensor_attributes>, void*>;

// [batch, heads, sequence, head dimension] with the heads interleaved in
// memory, [batch, sequence, heads, head dimension], as the projections write them.
inline vector<int64_t> bhsd_strides(int64_t h, int64_t s, int64_t d)
{
    return {s * h * d, d, h * d, 1};
}

inline shared_ptr<graph::Tensor_attributes>
bhsd_tensor(graph::Graph& graph, const char* name, int64_t b, int64_t h, int64_t s, int64_t d)
{
    return graph.tensor(graph::Tensor_attributes()
                        .set_name(name)
                        .set_dim   ({b, h, s, d})
                        .set_stride(bhsd_strides(h, s, d)));
}

inline void set_bhsd_output(shared_ptr<graph::Tensor_attributes>& tensor,
                            int64_t b, int64_t h, int64_t s, int64_t d)
{
    tensor->set_output(true)
           .set_dim   ({b, h, s, d})
           .set_stride(bhsd_strides(h, s, d));
}

inline shared_ptr<graph::Tensor_attributes>
per_channel_tensor(graph::Graph& graph, const char* name, int64_t channels)
{
    return graph.tensor(graph::Tensor_attributes()
                        .set_name(name)
                        .set_data_type(DataType_t::FLOAT)
                        .set_dim({1, channels, 1, 1})
                        .set_stride(nhwc_strides(channels, 1, 1)));
}

inline void set_per_channel_output(shared_ptr<graph::Tensor_attributes>& tensor, int64_t channels)
{
    tensor->set_output(true)
           .set_data_type(DataType_t::FLOAT)
           .set_dim({1, channels, 1, 1})
           .set_stride(nhwc_strides(channels, 1, 1));
}

inline shared_ptr<graph::Tensor_attributes>
scalar_tensor(graph::Graph& graph, const char* name, DataType_t dtype,
              bool pass_by_value = false, int64_t batch = 1)
{
    return graph.tensor(graph::Tensor_attributes()
                        .set_name(name)
                        .set_dim   ({batch, 1, 1, 1})
                        .set_stride({1, 1, 1, 1})
                        .set_data_type(dtype)
                        .set_is_pass_by_value(pass_by_value));
}

// A plan may not ask for more scratch than an fp32 copy of the node's own
// Q, K and V. That is the same rule the convolution path applies -- bound the
// workspace by the tensors the layer already pays for -- but it has to be
// re-derived here rather than reused, because
// device::conv_workspace_limit_bytes() is the largest layer of the propagation
// running the convolution (ForwardPropagation::get_conv_workspace_cap) and the
// cnn benchmark pins it flat at 16 MiB.
// Neither number is a statement about an attention node, and 16 MiB would bar
// every plan the transformer cell needs.
//
// The bound is exactly the size of the fp32 dQ/dK/dV accumulators a flash
// engine legitimately keeps, so it excludes no flash plan, while an engine that
// materialises the B*H*Sq*Skv score matrix in fp32 is admitted for at most one
// such buffer and excluded outright once Sq passes 3*head_dim, where that
// matrix overtakes the accumulators and then keeps growing quadratically. At
// the transformer cell's 32 x 8 x 130 x 64 that is a 24.5 MiB cap against a
// 16.5 MiB score matrix and 12.2 MiB of bf16 Q/K/V.
int64_t sdpa_workspace_cap_bytes(int64_t batch, int64_t heads,
                                 int64_t q_seq, int64_t src_seq, int64_t head_dim);

inline shared_ptr<graph::Tensor_attributes>
seq_len_scalar(graph::Graph& graph, const char* name, int64_t batch = 1)
{
    return scalar_tensor(graph, name, DataType_t::INT32, false, batch);
}

// Autotuning ranks plans by device time. Only convolutions also compare energy.
struct PlanPolicy
{
    enum Operation { BatchNorm, Convolution, Attention };
    Operation operation;
    bool autotune;
    size_t workspace_cap;

    auto operator<=>(const PlanPolicy&) const = default;
};

// Convolution and normalization share the same workspace and tuning settings.
// Resolve them once so the cache lookup and the plan use the same limits.
inline PlanPolicy convolution_plan_policy(PlanPolicy::Operation operation, int64_t workspace_cap)
{
    return {operation, device::conv_autotune_enabled(),
            size_t(device::conv_workspace_limit_bytes(workspace_cap))};
}

struct GraphSlot
{
    shared_ptr<graph::Graph> graph;
    int64_t workspace_bytes = 0;
    bool autotune_pending = false;
    bool compare_energy = false;
    std::filesystem::path cache_file;

    string problem;

    explicit operator bool() const noexcept { return graph != nullptr; }

    void build(shared_ptr<graph::Graph> built, const string& tag, bool fp32_graph, PlanPolicy policy);

    // Attention's workspace cap applies only to tuning. If it excludes every
    // candidate, cuDNN can still use its heuristic plan.
    void build_attention(shared_ptr<graph::Graph> built, const string& tag,
                         bool allow_autotune, int64_t workspace_cap = 0);
};

// Autotunes the slot's plan on its first run when its build asked for it, then
// executes the plan in the shared workspace. Where nothing may be timed
// (device::variant_timing_allowed()) the heuristic's plan serves for good.
void run_slot(GraphSlot& slot, VariantPack& tensors, const char* what, bool scratch_aliased);

enum class SdpaCausal { None, TopLeft, BottomRight };

// The forward attention node of MultiHeadAttention and of the GroupedQueryAttention
// prefill: bf16 Q, K and V laid out by bhsd_tensor(), K and V with kv_heads, INT32
// per-sample lengths under the padding mask, and O in Q's layout. statistics keeps
// the fp32 softmax statistics, [batch, heads, query, 1], for the backward graph; a
// dropout rate above zero adds the INT64 Seed and Offset inputs. Names are part of
// the serialised graph that keys the plan cache on disk, so each caller keeps the
// names its plans are stored under.
struct SdpaForwardSpec
{
    int64_t batch = 1, query_heads = 0, kv_heads = 0;
    int64_t query_sequence = 0, kv_sequence = 0, head_dim = 0;
    float scale = 1.0f;
    SdpaCausal causal = SdpaCausal::None;
    bool statistics = false;
    float dropout = 0.0f;
    const char* name = "";
    const char* query_lengths_name = "";
    const char* kv_lengths_name = "";
};

// Stats, Seed and Offset stay null unless the spec asks for them.
struct SdpaForwardTensors
{
    shared_ptr<graph::Tensor_attributes> Q, K, V, O, SeqQ, SeqKV, Stats, Seed, Offset;
};

// Builds the node into the slot through build_attention(), under the caller's
// autotune switch and workspace cap.
SdpaForwardTensors build_sdpa_forward(GraphSlot& slot, const SdpaForwardSpec& spec,
                                      const string& tag, bool allow_autotune,
                                      int64_t workspace_cap = 0);

}

#endif
