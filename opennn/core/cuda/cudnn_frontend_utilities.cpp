// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#ifdef OPENNN_HAS_CUDA

#include "opennn/core/cuda/cudnn_frontend_utilities.h"
#include "opennn/core/cuda/energy_meter.h"
#include "opennn/core/profiler.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <string_view>

namespace opennn::cudnn_frontend
{

static void check_status(auto status, string_view what)
{
    throw_if(status.is_bad(),
             "cudnn-frontend {}: {}", what, status.get_message());
}

// The convolution autotune's second stage. cuDNN's engines for one shape
// differ in power the way cuBLASLt's tiles do -- occupancy, split-K, tile
// shape -- and the frontend's autotune ranks them by time alone. With the
// meter available, every candidate within 10% of the fastest is run for
// 300 ms against the board's energy counter, and the one that costs the least
// energy per run is taken -- the rule the GEMM tile chooser applies with a
// modelled power, here with a measured one, because a convolution engine has
// no tile model to stand on. A candidate must beat the fastest by more than
// 2% of energy to displace it, so that two readings inside the meter's noise
// do not flip the choice between runs. A machine without NVML skips the stage.
static constexpr float conv_energy_tolerance = 0.10f;
static constexpr int64_t conv_energy_window_ms = 300;

static void* shared_workspace(int64_t bytes)
{
    return bytes > 0 ? ensure_shared_scratch(size_t(bytes)) : nullptr;
}

// Not a switch: the enumeration gains a member with every cuDNN release and
// -Wswitch-enum would name each one; every type this library does not use is
// sized as four bytes, which is the largest it allocates for.
static int64_t element_bytes(DataType_t dtype)
{
    if (dtype == DataType_t::BFLOAT16 || dtype == DataType_t::HALF) return 2;
    if (dtype == DataType_t::INT8 || dtype == DataType_t::UINT8
        || dtype == DataType_t::FP8_E4M3 || dtype == DataType_t::FP8_E5M2) return 1;
    return 4;
}

// The plans an autotune builds and times, in heuristic order.
static constexpr int64_t autotune_candidates = 8;

static bool build_top_candidates(graph::Graph& graph)
{
    const int64_t count = graph.get_execution_plan_count();
    int64_t built = 0;

    for (int64_t index = 0; index < count && built < autotune_candidates; ++index)
        if (graph.build_plan_at_index(index).is_good()) ++built;

    return built > 0;
}

// The cuDNN that is loaded, not the headers: a runtime upgraded under the same
// build would otherwise read the old library's plans.
static const std::filesystem::path& plan_cache_directory()
{
    static const std::filesystem::path directory = device::tuning_cache_directory(
        "OPENNN_CUDNN_PLAN_CACHE_DIR", "opennn-cudnn-plans", format("cudnn{}", cudnnGetVersion()));
    return directory;
}

// Bump the version when the ranking or candidate set changes.
static constexpr size_t plan_key_version = 3;

static std::filesystem::path plan_cache_file(graph::Graph& graph, const PlanPolicy& policy,
                                             bool fp32_graph, bool compare_energy)
{
    if (plan_cache_directory().empty()) return {};

    // Capture the key once. Building the operation graph resolves data types,
    // transposes K and adds scalar tensors, changing the serialized structure.
    try
    {
        const size_t key = hash_combine(graph.key(), plan_key_version, policy.operation,
                                        policy.autotune, policy.workspace_cap, compare_energy,
                                        fp32_graph, device::allow_tf32(), device::deterministic_algorithms());
        return plan_cache_directory() / format("{:016x}.plan", key);
    }
    catch (const std::exception&)
    {
        return {};
    }
}

static shared_ptr<graph::Graph> load_cached_plan(const std::filesystem::path& file,
                                                int64_t& workspace_bytes)
{
    if (file.empty()) return {};

    std::ifstream stream(file, std::ios::binary);
    if (!stream) return {};

    // A truncated or incompatible plan must leave the original graph intact.
    try
    {
        const vector<uint8_t> blob((std::istreambuf_iterator<char>(stream)),
                                    std::istreambuf_iterator<char>());
        auto cached = make_shared<graph::Graph>();
        constexpr bool enforce_precompiled = true;
        constexpr bool run_warmup = false;
        if (!blob.empty() && cached->deserialize(device::get_cudnn_handle(), blob,
                                                 enforce_precompiled, run_warmup).is_good()
            && cached->get_workspace_size(workspace_bytes).is_good())
            return cached;
    }
    catch (const std::exception& e)
    {
        logging::debug() << "Ignoring unreadable cuDNN plan: " << e.what() << '\n';
    }
    return {};
}

static void store_cached_plan(graph::Graph& graph, const std::filesystem::path& file)
{
    if (file.empty()) return;

    try
    {
        vector<uint8_t> blob;
        if (graph.serialize(blob, false).is_good() && !blob.empty())
            device::write_tuning_cache_file(file, string_view(reinterpret_cast<const char*>(blob.data()), blob.size()));
    }
    catch (const std::exception& e)
    {
        // Some cuDNN builds cannot export the execution plan.
        logging::debug() << "Cannot cache cuDNN plan: " << e.what() << '\n';
    }
}

static int64_t autotune_workspace_bytes(const graph::Graph& graph)
{
    int64_t maximum = 0;
    const int64_t count = graph.get_execution_plan_count();

    for (int64_t index = 0; index < count; ++index)
    {
        int64_t bytes = 0;
        if (graph.get_workspace_size_plan_at_index(index, bytes).is_good())
            maximum = max(maximum, bytes);
    }

    return maximum;
}

int64_t sdpa_workspace_cap_bytes(int64_t batch, int64_t heads,
                                 int64_t q_seq, int64_t src_seq, int64_t head_dim)
{
    const int64_t operands   = 4 * batch * heads * head_dim * (q_seq + 2 * src_seq);
    const int64_t statistics = 4 * batch * heads * q_seq;

    // The floor keeps a small shape -- a unit test, a short prompt -- from being
    // capped below a plan's fixed scratch (tile counters, semaphores, the
    // frontend's own node workspace), where every candidate is small anyway and
    // there is nothing to exclude.
    return max(operands + statistics, int64_t(4) * 1024 * 1024);
}

// Return true only when the first execution still has to rank candidates.
static bool build_plans(graph::Graph& graph, const string& tag, bool fp32_graph, const PlanPolicy& policy)
{
    const auto handle = device::get_cudnn_handle();
    check_status(graph.build_operation_graph(handle), tag + " build_operation_graph");

    const bool attention = policy.operation == PlanPolicy::Attention;
    if (!attention || policy.autotune)
    {
        static const vector<HeurMode_t> standard{HeurMode_t::A, HeurMode_t::FALLBACK};
        static const vector<HeurMode_t> sdpa{HeurMode_t::A, HeurMode_t::B, HeurMode_t::FALLBACK};
        check_status(graph.create_execution_plans(attention ? sdpa : standard), tag + " create_execution_plans");
        if (policy.workspace_cap > 0)
            graph.deselect_workspace_greater_than(int64_t(policy.workspace_cap));
        if (fp32_graph && !device::allow_tf32())
            graph.deselect_numeric_notes({NumericalNote_t::TENSOR_CORE,
                                          NumericalNote_t::DOWN_CONVERT_INPUTS,
                                          NumericalNote_t::REDUCED_PRECISION_REDUCTION});
        if (device::deterministic_algorithms())
            graph.deselect_numeric_notes({NumericalNote_t::NONDETERMINISTIC});

        if (policy.autotune && build_top_candidates(graph)) return true;
    }

    // Only tuning is capped for attention. Revert to heuristic A if timing
    // is disabled or no candidate fit.
    if (attention)
    {
        if (policy.autotune) graph.deselect_workspace_greater_than(numeric_limits<int64_t>::max());
        check_status(graph.create_execution_plans({HeurMode_t::A}), tag + " create_execution_plans");
    }
    check_status(graph.build_plans(handle, BuildPlanPolicy_t::HEURISTICS_CHOICE), tag + " build_plans");
    return false;
}

static void report_autotune_skipped(const char* tag, const char* reason)
{
    logging::debug() << (tag ? tag : "autotune")
                     << ": autotune skipped, keeping the heuristic plan (" << reason << ").\n";
}

// Building a plan selects it for execution, so after build_top_candidates()
// the last candidate built is the one selected. This selects again the first
// that builds, the heuristic's own choice, reusing the plans already built.
static void select_heuristic_plan(graph::Graph& graph)
{
    const int64_t count = graph.get_execution_plan_count();
    for (int64_t index = 0; index < count; ++index)
        if (graph.build_plan_at_index(index).is_good()) return;
}

struct Reading { int64_t index; float microseconds; };

// Time: the median of five device-timed runs, after one warm-up, on the
// same stream the plan will execute on. Plans that fail are left out.
static vector<Reading> time_plans(int64_t count, const auto& execute, cudaStream_t stream,
                                  const device::CudaEvent& start, const device::CudaEvent& stop)
{
    vector<Reading> timed;
    timed.reserve(size_t(count));
    for (int64_t index = 0; index < count; ++index)
    {
        if (!execute(index)) continue;
        const function<bool()> launch = [&] { return execute(index); };
        float samples[5] = {};  // microseconds
        bool ok = true;
        for (float& sample : samples)
        {
            const auto milliseconds = device::time_on_device(stream, launch, 1, start, stop);
            ok = milliseconds.has_value();
            if (!ok) break;
            sample = *milliseconds * 1000.0f;
        }
        if (!ok) continue;
        std::ranges::sort(samples);
        timed.push_back({index, samples[2]});
    }
    return timed;
}

// Power is sampled roughly every 20 ms. Run without pauses to measure device
// work and keep the original device timing for the speed comparison.
static double energy_per_run(const Reading& reading, const auto& execute, cudaStream_t stream,
                             const device::CudaEvent& start, const device::CudaEvent& stop)
{
    const int64_t runs = std::max<int64_t>(10, int64_t(double(conv_energy_window_ms) * 1000.0
                                                     / double(std::max(reading.microseconds, 1.0f))));
    if (!execute(reading.index) || cudaStreamSynchronize(stream) != cudaSuccess) return 0.0;

    const auto begin = device::energy_meter_begin();
    if (cudaEventRecord(start.get(), stream) != cudaSuccess) return 0.0;
    for (int64_t run = 0; run < runs; ++run)
        if (!execute(reading.index)) return 0.0;

    float milliseconds = 0.0f;
    if (cudaEventRecord(stop.get(), stream) != cudaSuccess
        || cudaEventSynchronize(stop.get()) != cudaSuccess
        || cudaEventElapsedTime(&milliseconds, start.get(), stop.get()) != cudaSuccess) return 0.0;

    int samples = 0;
    const double watts = device::energy_meter_window_watts(begin, samples);
    return samples >= 5 && watts > 0.0 ? watts * double(milliseconds) / double(runs) : 0.0;
}

// Keep cuDNN's original indices through timing, execution and serialization.
// The frontend's autotune reorders the plans but leaves their metadata in place.
static bool select_plan(GraphSlot& slot, VariantPack& tensors, void* workspace, const char* tag)
{
    auto& graph = *slot.graph;
    const cudnnHandle_t handle = device::get_cudnn_handle();
    cudaStream_t stream = nullptr;
    cudnnGetStream(handle, &stream);
    const auto start = device::CudaEvent::try_create_timing();
    const auto stop = device::CudaEvent::try_create_timing();

    const auto execute = [&](int64_t index)
    {
        return !graph.execute_plan_at_index(handle, tensors, workspace, index).is_bad();
    };

    vector<Reading> timed;
    if (start && stop) timed = time_plans(graph.get_execution_plan_count(), execute, stream, start, stop);
    if (timed.empty()) return false;

    std::ranges::stable_sort(timed, {}, &Reading::microseconds);
    const auto& fastest = timed.front();
    const float budget = fastest.microseconds * (1.0f + conv_energy_tolerance);
    int64_t chosen = fastest.index;
    if (slot.compare_energy && timed.size() > 1 && timed[1].microseconds <= budget)
    {
        double best_energy = numeric_limits<double>::infinity();
        for (const Reading& reading : timed)
        {
            if (reading.microseconds > budget) break;
            const double energy = energy_per_run(reading, execute, stream, start, stop);
            if (energy > 0.0 && energy < best_energy * 0.98)
            {
                best_energy = energy;
                chosen = reading.index;
            }
        }
    }

    if (graph.build_plan_at_index(chosen).is_bad()) return false;
    if (timed.size() > 1 && logging::enabled(logging::Level::Debug))
    {
        // Report times in heuristic order, with infinity for unavailable plans.
        vector<float> milliseconds(size_t(graph.get_execution_plan_count()), numeric_limits<float>::infinity());
        for (const auto& reading : timed) milliseconds[size_t(reading.index)] = reading.microseconds / 1000.0f;
        string winner;
        (void)graph.get_plan_name(winner);
        winner.insert(0, "cuDNN plan ");
        if (chosen != fastest.index) winner += " by energy";
        device::log_kernel_choice(tag ? tag : "cuDNN", slot.problem, winner, milliseconds);
    }
    return true;
}

// Timing runs the graph again and again, so a tensor written over memory that
// the graph also reads -- running statistics updated in place, a residual join
// written over its addend -- would be applied once per run. Tensors whose
// memory another tensor of the pack also covers are pointed at throwaway
// scratch; the rest are read, or written with the values the real execution
// writes again right after. Scratch for every tensor held a second set of
// activations: 860 MiB on ResNet-50 inference at batch 128.
static void redirect_aliased_tensors(VariantPack& tensors, vector<Buffer>& scratch)
{
    struct Span { void** pointer; const char* begin; const char* end; };
    vector<Span> spans;

    for (auto& [tensor, pointer] : tensors)
    {
        if (tensor->get_is_pass_by_value() || !pointer) continue;

        const auto& dimensions = tensor->get_dim();
        const auto& strides = tensor->get_stride();  // validated: one per dimension

        int64_t elements = 1;
        for (size_t i = 0; i < dimensions.size(); ++i)
            elements += (dimensions[i] - 1) * strides[i];

        const char* const begin = static_cast<const char*>(pointer);
        spans.push_back({&pointer, begin, begin + elements * element_bytes(tensor->get_data_type())});
    }

    scratch.reserve(spans.size());

    for (const Span& span : spans)
    {
        if (none_of(spans.begin(), spans.end(), [&](const Span& other)
            { return &other != &span && other.begin < span.end && span.begin < other.end; }))
            continue;

        Buffer& buffer = scratch.emplace_back(Device::CUDA);
        buffer.resize_bytes(Index(span.end - span.begin), Device::CUDA);
        *span.pointer = buffer.data();
    }
}

static void autotune_now(GraphSlot& slot, const VariantPack& tensors,
                         const char* tag, const bool scratch_aliased)
{
    slot.autotune_pending = false;
    auto& graph = *slot.graph;

    // Timing synchronizes, which a capture cannot take, and sizes a scratch of
    // its own, which a frozen steady state cannot allocate. Nothing is stored,
    // so a later process still times the graph.
    if (!device::variant_timing_allowed())
    {
        select_heuristic_plan(graph);
        report_autotune_skipped(tag, "under capture or the steady-state freeze");
        slot.workspace_bytes = graph.get_workspace_size();
        return;
    }

    if (device::lanes_available() > 1) device::synchronize();

    // Tuning buffers are used once; kept in the block cache they stayed resident for the
    // whole cold-cache run (ResNet-50 inference: 1,358 MiB against 834 warm).
    const device::CudaBlockCacheBypass release_tuning_buffers;
    VariantPack timed = tensors;
    vector<Buffer> scratch;
    Buffer tune_workspace{Device::CUDA};

    try
    {
        if (scratch_aliased) redirect_aliased_tensors(timed, scratch);

        tune_workspace.grow_to(autotune_workspace_bytes(graph));
        if (select_plan(slot, timed, tune_workspace.data(), tag))
            store_cached_plan(graph, slot.cache_file);
        else
            select_heuristic_plan(graph);
    }
    catch (const exception& e)
    {
        select_heuristic_plan(graph);
        report_autotune_skipped(tag, e.what());
    }
    catch (...)
    {
        select_heuristic_plan(graph);
        report_autotune_skipped(tag, "unknown error");
    }

    device::reset_last_error();

    slot.workspace_bytes = graph.get_workspace_size();
}

void GraphSlot::build(shared_ptr<graph::Graph> built, const string& tag, bool fp32_graph, PlanPolicy policy)
{
    graph.reset();
    autotune_pending = false;
    policy.autotune = policy.autotune && !device::deterministic_algorithms();
    compare_energy = policy.autotune && policy.operation == PlanPolicy::Convolution && device::energy_meter_available();

    check_status(built->validate(), tag + " validate");
    cache_file = plan_cache_file(*built, policy, fp32_graph, compare_energy);
    graph = load_cached_plan(cache_file, workspace_bytes);
    if (graph) return;

    autotune_pending = build_plans(*built, tag, fp32_graph, policy);
    check_status(built->get_workspace_size(workspace_bytes), tag + " workspace");
    if (!autotune_pending) store_cached_plan(*built, cache_file);
    graph = std::move(built);
}

void GraphSlot::build_attention(shared_ptr<graph::Graph> built, const string& tag,
                                bool allow_autotune, int64_t workspace_cap)
{
    PROFILE_SCOPE_HOST("cudnn:build " + tag);
    build(std::move(built), tag, false, {.operation = PlanPolicy::Attention, .autotune = allow_autotune,
                                        .workspace_cap = size_t(max<int64_t>(workspace_cap, 0))});
}

SdpaForwardTensors build_sdpa_forward(GraphSlot& slot, const SdpaForwardSpec& spec,
                                      const string& tag, const bool allow_autotune,
                                      const int64_t workspace_cap)
{
    const auto g = new_graph(Type::BF16);
    SdpaForwardTensors t;

    t.Q = bhsd_tensor(*g, "Q", spec.batch, spec.query_heads, spec.query_sequence, spec.head_dim);
    t.K = bhsd_tensor(*g, "K", spec.batch, spec.kv_heads,    spec.kv_sequence,    spec.head_dim);
    t.V = bhsd_tensor(*g, "V", spec.batch, spec.kv_heads,    spec.kv_sequence,    spec.head_dim);
    t.SeqQ  = seq_len_scalar(*g, spec.query_lengths_name, spec.batch);
    t.SeqKV = seq_len_scalar(*g, spec.kv_lengths_name,    spec.batch);

    // A causal setter given false leaves the mask as it is, so only the one the
    // spec names acts.
    auto options = graph::SDPA_attributes()
                   .set_name(spec.name)
                   .set_generate_stats(spec.statistics)
                   .set_padding_mask(true)
                   .set_seq_len_q(t.SeqQ)
                   .set_seq_len_kv(t.SeqKV)
                   .set_causal_mask(spec.causal == SdpaCausal::TopLeft)
                   .set_causal_mask_bottom_right(spec.causal == SdpaCausal::BottomRight)
                   .set_attn_scale(spec.scale);

    if (spec.dropout > 0.0f)
    {
        t.Seed   = scalar_tensor(*g, "Seed",   DataType_t::INT64);
        t.Offset = scalar_tensor(*g, "Offset", DataType_t::INT64);
        options.set_dropout(spec.dropout, t.Seed, t.Offset);
    }

    auto [O, Stats] = g->sdpa(t.Q, t.K, t.V, options);

    set_bhsd_output(O, spec.batch, spec.query_heads, spec.query_sequence, spec.head_dim);
    t.O = O;

    if (spec.statistics && Stats)
    {
        Stats->set_output(true)
              .set_data_type(DataType_t::FLOAT)
              .set_dim({spec.batch, spec.query_heads, spec.query_sequence, 1})
              .set_stride({spec.query_heads * spec.query_sequence, spec.query_sequence, 1, 1});
        t.Stats = Stats;
    }

    slot.build_attention(g, tag, allow_autotune, workspace_cap);
    return t;
}

void run_slot(GraphSlot& slot, VariantPack& tensors, const char* what, bool scratch_aliased)
{
    if (slot.autotune_pending) autotune_now(slot, tensors, what, scratch_aliased);
    check_status(slot.graph->execute(device::get_cudnn_handle(), tensors,
                                     shared_workspace(slot.workspace_bytes)), what);
}

}

#endif
