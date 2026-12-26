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

static const auto check_status = [](auto status, const string& what) {
    throw_if(status.is_bad(),
             "cudnn-frontend {}: {}", what, status.get_message());
};

// Reproducibility runs must reject cuDNN engines whose reductions can change
// between identical launches. Keep this opt-in because deterministic plans
// can be slower than the normal heuristic choice.
static bool deterministic_algorithms_enabled()
{
    static const bool enabled = env_flag_enabled("OPENNN_DETERMINISTIC", false);
    return enabled;
}

// The convolution autotune's second stage. cuDNN's engines for one shape
// differ in power the way cuBLASLt's tiles do -- occupancy, split-K, tile
// shape -- and the frontend's autotune ranks them by time alone. With the
// meter available, every candidate within OPENNN_CONV_ENERGY_TOLERANCE
// percent of the fastest is run for OPENNN_CONV_ENERGY_WINDOW_MS against the
// board's energy counter, and the one that costs the least energy per run is
// taken -- the rule the GEMM tile chooser applies with a modelled power, here
// with a measured one, because a convolution engine has no tile model to
// stand on. A candidate must beat the fastest by more than 2% of energy to
// displace it, so that two readings inside the meter's noise do not flip the
// choice between runs. 0 percent turns the stage off; so does a machine
// without NVML.
static bool conv_energy_autotune_enabled()
{
    static const bool enabled = env_flag_enabled("OPENNN_CONV_ENERGY_AUTOTUNE", true);
    return enabled;
}

static float conv_energy_tolerance()
{
    static const float tolerance =
        float(std::clamp(env_int_or("OPENNN_CONV_ENERGY_TOLERANCE", 10), 0LL, 100LL)) / 100.0f;
    return tolerance;
}

static int64_t conv_energy_window_ms()
{
    static const int64_t window = std::clamp(env_int_or("OPENNN_CONV_ENERGY_WINDOW_MS", 300), 100LL, 5000LL);
    return window;
}

static bool conv_energy_verbose()
{
    static const bool verbose = env_flag_enabled("OPENNN_CONV_ENERGY_VERBOSE");
    return verbose;
}

static bool conv_energy_stage_active()
{
    return conv_energy_autotune_enabled() && conv_energy_tolerance() > 0.0f
        && device::energy_meter_available();
}

static profiler::Stats& graph_timing_stats()
{
    static profiler::Stats times;
    static const bool registered = [] {
        atexit(+[] {
            profiler::Stats& stats = graph_timing_stats();
            const double total_ms = stats.total_ms();
            stats.log(
                        format("total_gpu_ms={:.1f}", total_ms),
                        total_ms,
                        "GRAPH_TIMING");
        });
        return true;
    }();
    (void)registered;
    return times;
}

static void execute_graph(graph::Graph& graph,
                          VariantPack& tensors,
                          void* workspace, 
                          const string& what, 
                          const string& timing_label)
{
    if (timing_label.empty())
        return check_status(graph.execute(device::get_cudnn_handle(), tensors, workspace), what);

    thread_local device::CudaEvent begin(cudaEventDefault);
    thread_local device::CudaEvent end(cudaEventDefault);
    device::record_event(begin.get(), device::get_compute_stream());

    check_status(graph.execute(device::get_cudnn_handle(), tensors, workspace), what);

    device::record_event(end.get(), device::get_compute_stream());
    device::synchronize_event(end.get());

    float milliseconds = 0;
    CHECK_CUDA(cudaEventElapsedTime(&milliseconds, begin.get(), end.get()));

    graph_timing_stats().add(timing_label, milliseconds);
}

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

static int64_t candidate_limit_from(long long value)
{
    return value <= 0 ? numeric_limits<int64_t>::max() : int64_t(value);
}

static int64_t autotune_candidate_limit()
{
    static const int64_t limit = candidate_limit_from(env_int_or("OPENNN_AUTOTUNE_CANDIDATES", 8));
    return limit;
}

static int64_t autotune_candidate_limit(const string& tag)
{
    static const auto per_kind = []
    {
        map<string, int64_t> limits;
        for (const char* kind : {"forward", "wgrad", "dgrad"})
        {
            string name = "OPENNN_AUTOTUNE_CANDIDATES_" + string(kind);
            for (char& c : name) c = char(toupper(c));
            if (const char* setting = getenv(name.c_str()); setting && *setting)
                limits[kind] = candidate_limit_from(env_int_or(name.c_str(), 0));
        }
        return limits;
    }();

    const auto found = per_kind.find(tag);
    return found == per_kind.end() ? autotune_candidate_limit() : found->second;
}

static vector<HeurMode_t> heuristic_modes()
{
    static const vector<HeurMode_t> modes = []
    {
        const char* setting = getenv("OPENNN_CUDNN_HEURISTICS");
        const string value = setting ? setting : "A";
        if (value == "B")  return vector<HeurMode_t>{HeurMode_t::B, HeurMode_t::FALLBACK};
        if (value == "AB") return vector<HeurMode_t>{HeurMode_t::A, HeurMode_t::B, HeurMode_t::FALLBACK};
        return vector<HeurMode_t>{HeurMode_t::A, HeurMode_t::FALLBACK};
    }();
    return modes;
}

static const vector<NumericalNote_t>& conv_engine_notes()
{
    static const vector<NumericalNote_t> notes = []
    {
        vector<NumericalNote_t> selected;
        const char* setting = getenv("OPENNN_CONV_ENGINE_NOTES");
        const string value = setting ? setting : "";
        if (value.find("WINOGRAD") != string::npos) selected.push_back(NumericalNote_t::WINOGRAD);
        if (value.find("FFT") != string::npos)      selected.push_back(NumericalNote_t::FFT);
        return selected;
    }();
    return notes;
}

static bool build_top_candidates(graph::Graph& graph, int64_t limit)
{
    const int64_t count = graph.get_execution_plan_count();
    int64_t built = 0;

    for (int64_t index = 0; index < count && built < limit; ++index)
        if (graph.build_plan_at_index(index).is_good()) ++built;

    return built > 0;
}

static bool plan_cache_enabled()
{
    static const bool enabled = env_flag_enabled("OPENNN_CUDNN_PLAN_CACHE", true);
    return enabled;
}

static bool sdpa_autotune_enabled();
static int64_t sdpa_workspace_cap_override_bytes();

static const std::filesystem::path& plan_cache_directory()
{
    static const std::filesystem::path directory = []
    {
        const char* override_path = getenv("OPENNN_CUDNN_PLAN_CACHE_DIR");

        std::filesystem::path root;

        if (override_path && *override_path)
            root = std::filesystem::path(override_path);
        else
        {
            std::error_code error;
            const std::filesystem::path temporary = std::filesystem::temp_directory_path(error);
            if (error) return std::filesystem::path{};
            root = temporary / "opennn-cudnn-plans";
        }

        // The cuDNN that is loaded, not the headers: a serialised plan is
        // only promised to mean the same thing to the library that wrote it,
        // and a runtime upgraded under the same build would otherwise read
        // the old library's plans.
        return root / format("sm{}-cudnn{}", device_sm_version(), cudnnGetVersion());
    }();

    return directory;
}

static std::filesystem::path plan_cache_file(const graph::Graph& graph)
{
    // The cache key is the serialised graph, and serialising asks cuDNN for
    // CUDNN_ATTR_EXECUTION_PLAN_JSON_REPRESENTATION -- an attribute the
    // Windows builds of cuDNN 9 do not implement. store_cached_plan() already
    // treats a failed serialise as "do not cache"; this path did not, so the
    // throw escaped through load_cached_plan(), the frontend disabled itself,
    // and every convolution became fatal. A machine that cannot serialise a
    // plan should lose the cache, not the GPU.
    json structure;
    try
    {
        graph.serialize(structure);
    }
    catch (const std::exception&)
    {
        static std::once_flag reported;
        std::call_once(reported, []{
            logging::warning() << "cudnn plan cache: this cuDNN build cannot serialise "
                         "execution plans; continuing without the cache.\n"; });
        return {};
    }
    structure.erase("gid");

    size_t selection = size_t(autotune_candidate_limit());
    for (const char* kind : {"forward", "wgrad", "dgrad"})
        selection = selection * 31 + size_t(autotune_candidate_limit(kind));
    for (const HeurMode_t mode : heuristic_modes()) selection = selection * 31 + size_t(mode) + 1;
    for (const NumericalNote_t note : conv_engine_notes()) selection = selection * 31 + size_t(note) + 7;
    selection = selection * 31 + (deterministic_algorithms_enabled() ? 11u : 0u);

    selection = selection * 31 + (sdpa_autotune_enabled() ? 3u : 0u);

    // The cached entry is the plan that won an autotune, and the SDPA workspace
    // cap changes which plan that is, so a capped build must not load an
    // uncapped winner from the same directory. Only the override belongs here:
    // the shape half of the cap is a function of the extents, which the
    // serialised graph already carries.
    selection = selection * 31 + size_t(sdpa_workspace_cap_override_bytes() + 2);

    // Whether the attention plan was autotuned belongs in the key for the
    // same reason the workspace cap does: a heuristic plan stored by a run
    // with the autotune off must not be handed to a run that asked for the
    // measured one, or the knob measures nothing once the cache is warm.
    const size_t key = std::hash<json>{}(structure)
        ^ (std::hash<int64_t>{}(device::conv_workspace_limit_bytes()) << 1)
        ^ (std::hash<bool>{}(device::conv_autotune_enabled()) << 2)
        ^ (std::hash<size_t>{}(selection) << 3)
        ^ (std::hash<bool>{}(sdpa_autotune_enabled()) << 4)
        ^ (std::hash<bool>{}(device::allow_tf32()) << 6)
        ^ (std::hash<size_t>{}(device::conv_autotune_enabled() && conv_energy_stage_active()
                                   ? size_t(1000 + int(conv_energy_tolerance() * 100.0f + 0.5f))
                                   : size_t(0)) << 5);

    return plan_cache_directory() / format("{:016x}.plan", key);
}

static bool load_cached_plan(graph::Graph& graph, const cudnnHandle_t handle,
                             int64_t& workspace_bytes)
{
    if (!plan_cache_enabled() || plan_cache_directory().empty()) return false;

    std::error_code failed;
    const std::filesystem::path file = plan_cache_file(graph);
    if (file.empty()) return false;
    if (!std::filesystem::exists(file, failed) || failed) return false;

    std::ifstream stream(file, std::ios::binary);
    if (!stream) return false;

    const vector<uint8_t> blob((std::istreambuf_iterator<char>(stream)),
                                std::istreambuf_iterator<char>());
    if (blob.empty()) return false;

    constexpr bool enforce_precompiled = false;
    constexpr bool run_warmup = false;

    if (graph.deserialize(handle, blob, enforce_precompiled, run_warmup).is_bad()) return false;

    return graph.get_workspace_size(workspace_bytes).is_good();
}

static void store_cached_plan(graph::Graph& graph)
{
    if (!plan_cache_enabled() || plan_cache_directory().empty()) return;

    vector<uint8_t> blob;

    // Status-checking this is not enough: cudnn-frontend throws out of
    // serialize() rather than returning when the backend refuses the JSON
    // attribute, which is what Windows cuDNN does. The status check stays for
    // the builds that report it politely.
    try
    {
        if (graph.serialize(blob, false).is_bad() || blob.empty()) return;
    }
    catch (const std::exception&)
    {
        return;
    }

    std::error_code failed;
    std::filesystem::create_directories(plan_cache_directory(), failed);
    if (failed) return;

    static atomic<uint64_t> sequence{0};

    const std::filesystem::path file = plan_cache_file(graph);
    if (file.empty()) return;
    const std::filesystem::path pending = file.string()
        + format(".{:x}-{}.tmp", std::hash<thread::id>{}(this_thread::get_id()), sequence++);

    {
        std::ofstream stream(pending, std::ios::binary | std::ios::trunc);
        if (!stream) return;
        stream.write(reinterpret_cast<const char*>(blob.data()), std::streamsize(blob.size()));
        if (!stream) { std::filesystem::remove(pending, failed); return; }
    }

    std::filesystem::rename(pending, file, failed);
    if (failed) std::filesystem::remove(pending, failed);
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

// On by default since the transformer cells were re-measured with it
// (2026-09-06, RTX 5070 Ti, cuDNN 9.25.1): timing cuDNN's attention engines
// under the workspace cap below instead of taking heuristic A's first pick
// read 5,413 against 5,335 sequences/s on inference and 1,353 against 1,330
// on training, repeatable to the unit on launches that otherwise do not move.
// OPENNN_SDPA_AUTOTUNE=0 restores the heuristic plan.
static bool sdpa_autotune_enabled()
{
    static const bool enabled = env_flag_enabled("OPENNN_SDPA_AUTOTUNE", true);
    return enabled;
}

// Megabytes, mirroring OPENNN_CONV_WORKSPACE_MB: 0 removes the cap and restores
// pick-by-time over every candidate, a positive value pins it, and unset leaves
// the shape-derived bound below. It exists so the cap stays measurable rather
// than baked in -- it is the knob a sweep varies now that the autotune is on
// by default (see sdpa_autotune_enabled()).
static int64_t sdpa_workspace_cap_override_bytes()
{
    static const int64_t bytes = []
    {
        const long long megabytes = env_int_or("OPENNN_SDPA_WORKSPACE_MB", -1);
        return megabytes < 0 ? int64_t(-1) : int64_t(megabytes) * 1024 * 1024;
    }();
    return bytes;
}

int64_t sdpa_workspace_cap_bytes(int64_t batch, int64_t heads,
                                        int64_t q_seq, int64_t src_seq, int64_t head_dim)
{
    if (const int64_t override_bytes = sdpa_workspace_cap_override_bytes(); override_bytes >= 0)
        return override_bytes;

    const int64_t operands   = 4 * batch * heads * head_dim * (q_seq + 2 * src_seq);
    const int64_t statistics = 4 * batch * heads * q_seq;

    // The floor keeps a small shape -- a unit test, a short prompt -- from being
    // capped below a plan's fixed scratch (tile counters, semaphores, the
    // frontend's own node workspace), where every candidate is small anyway and
    // there is nothing to exclude.
    return max(operands + statistics, int64_t(4) * 1024 * 1024);
}

static bool finalize_attention(graph::Graph& graph, const string& tag, int64_t& workspace_bytes,
                               bool allow_autotune, int64_t workspace_cap)
{
    const cudnnHandle_t handle = device::get_cudnn_handle();

    check_status(graph.validate(), tag + " validate");

    if (load_cached_plan(graph, handle, workspace_bytes)) return false;

    check_status(graph.build_operation_graph(handle), tag + " build_operation_graph");

    if (allow_autotune && sdpa_autotune_enabled())
    {
        check_status(graph.create_execution_plans({HeurMode_t::A, HeurMode_t::B, HeurMode_t::FALLBACK}),
                     tag + " create_execution_plans");

        if (workspace_cap > 0)
            graph.deselect_workspace_greater_than(workspace_cap);

        if (build_top_candidates(graph, autotune_candidate_limit()))
        {
            // What the slot carries is the workspace the graph would execute
            // with, which is the candidate plan's; autotune_now() overwrites it
            // with the winner's and sizes its own tuning scratch from
            // autotune_workspace_bytes(). Parking that max-over-candidates here
            // instead left the slot's persistent size at the largest built
            // candidate's, and that is the size shared_workspace() grows to on
            // any path where the tuning run does not happen.
            check_status(graph.get_workspace_size(workspace_bytes), tag + " workspace");
            return true;
        }

        // Nothing survived the cap, so the heuristic plan below has to be chosen
        // without it. The cap narrows an autotune; it must never be the reason
        // attention is left with no plan at all.
        graph.deselect_workspace_greater_than(numeric_limits<int64_t>::max());
    }

    check_status(graph.create_execution_plans({HeurMode_t::A}), tag + " create_execution_plans");
    check_status(graph.build_plans(handle, BuildPlanPolicy_t::HEURISTICS_CHOICE), tag + " build_plans");
    check_status(graph.get_workspace_size(workspace_bytes), tag + " workspace");

    store_cached_plan(graph);
    return false;
}

// fp32_graph: the graph's operands are fp32, so its tensor-core engines would
// run TF32; when TF32 is disallowed those engines are deselected and the plan
// is IEEE fp32 (see device::allow_tf32()).
static bool finalize(graph::Graph& graph, int64_t& workspace_bytes, const string& tag,
                     const bool fp32_graph = false)
{
    const cudnnHandle_t handle = device::get_cudnn_handle();
    const bool request_autotune = device::conv_autotune_enabled();
    const bool ieee_fp32 = fp32_graph && !device::allow_tf32();

    workspace_bytes = 0;

    check_status(graph.validate(), tag + " validate");

    if (load_cached_plan(graph, handle, workspace_bytes)) return false;

    check_status(graph.build_operation_graph(handle), tag + " build_operation_graph");
    const int64_t conv_workspace_cap = device::conv_workspace_limit_bytes();

    const bool convolution_graph = tag == "forward" || tag == "wgrad" || tag == "dgrad";
    const auto prepare_candidates = [&](bool restrict_notes)
    {
        check_status(graph.create_execution_plans(heuristic_modes()), tag + " create_execution_plans");
        if (conv_workspace_cap > 0)
            graph.deselect_workspace_greater_than(conv_workspace_cap);
        // IEEE fp32 means no tensor-core (TF32) engine, no engine that
        // down-converts its inputs, and no engine that reduces in a narrower
        // type -- the three notes cuDNN uses to say "not the arithmetic the
        // operands are declared in".
        if (ieee_fp32)
            graph.deselect_numeric_notes({NumericalNote_t::TENSOR_CORE,
                                          NumericalNote_t::DOWN_CONVERT_INPUTS,
                                          NumericalNote_t::REDUCED_PRECISION_REDUCTION});
        if (deterministic_algorithms_enabled())
            graph.deselect_numeric_notes({NumericalNote_t::NONDETERMINISTIC});
        if (restrict_notes)
            graph.select_numeric_notes(conv_engine_notes());
    };

    const auto build_candidates = [&]() -> bool
    {
        if (request_autotune)
            return build_top_candidates(graph, autotune_candidate_limit(tag));
        return graph.build_plans(handle, BuildPlanPolicy_t::HEURISTICS_CHOICE).is_good();
    };

    bool restricted = convolution_graph && !conv_engine_notes().empty();
    prepare_candidates(restricted);
    bool built = build_candidates();
    if (!built && restricted)
    {
        restricted = false;
        prepare_candidates(false);
        built = build_candidates();
    }
    if (!built)
        check_status(graph.build_plans(handle, BuildPlanPolicy_t::HEURISTICS_CHOICE), tag + " build_plans");

    if (request_autotune && built) return true;

    check_status(graph.get_workspace_size(workspace_bytes), tag + " get_workspace_size");

    store_cached_plan(graph);

    return false;
}

static void report_autotune_skipped(const char* tag, const char* reason)
{
    if(frontend_verbose() || conv_energy_verbose())
        logging::warning() << (tag ? tag : "autotune")
             << ": autotune skipped, keeping the heuristic plan (" << reason << ").\n";
}

// run_slot() labels its calls "ConvolutionOperator fwd", "... wgrad",
// "... dgrad", "... bgrad" and "... fwd folded"; attention's are "sdpa fwd"
// and "sdpa bwd". The stage applies to the convolution family only.
static bool is_convolution_tag(const char* tag)
{
    return tag && std::string_view(tag).find("ConvolutionOperator") != std::string_view::npos;
}

// Runs after graph.autotune() has ranked the built plans by time, winner at
// index 0. Re-times each plan briefly (the frontend keeps its timings
// private), meters the energy of every plan inside the tolerance, and makes
// the cheapest of them the candidate. build_plan_at_index() on an already
// built plan is the frontend's way of selecting it: it skips the build and
// sets the candidate, which is what execute() and serialize() then use.
static void select_plan_by_energy(graph::Graph& graph, VariantPack& tensors, void* workspace, const char* tag)
{
    const int64_t count = graph.get_execution_plan_count();
    if (count < 2) return;

    const cudnnHandle_t handle = device::get_cudnn_handle();
    cudaStream_t stream = nullptr;
    cudnnGetStream(handle, &stream);
    const auto start = device::CudaEvent::try_create_timing();
    if (!start) return;
    const auto stop = device::CudaEvent::try_create_timing();
    if (!stop) return;

    const auto measure = [&](int64_t index, int64_t runs, float& milliseconds)
    {
        if (cudaEventRecord(start.get(), stream) != cudaSuccess) return false;
        for (int64_t run = 0; run < runs; ++run)
            if (graph.execute_plan_at_index(handle, tensors, workspace, index).is_bad()) return false;
        return cudaEventRecord(stop.get(), stream) == cudaSuccess
            && cudaEventSynchronize(stop.get()) == cudaSuccess
            && cudaEventElapsedTime(&milliseconds, start.get(), stop.get()) == cudaSuccess;
    };

    struct Reading { int64_t index; float microseconds; double millijoules; };
    vector<Reading> timed;

    // Time: the median of five back-to-back runs, after one warm-up, on the
    // same stream the plan will execute on.
    for (int64_t index = 0; index < count; ++index)
    {
        if (graph.execute_plan_at_index(handle, tensors, workspace, index).is_bad()) continue;
        float samples[5] = {};  // microseconds
        bool ok = true;
        for (float& sample : samples)
        {
            float milliseconds = 0.0f;
            ok = measure(index, 1, milliseconds);
            if (!ok) break;
            sample = milliseconds * 1000.0f;
        }
        if (!ok) continue;
        std::sort(samples, samples + 5);
        timed.push_back({index, samples[2], 0.0});
    }
    if (timed.size() < 2) { device::reset_last_error(); return; }

    const auto fastest = std::min_element(timed.begin(), timed.end(),
        [](const Reading& a, const Reading& b) { return a.microseconds < b.microseconds; });
    const float budget = fastest->microseconds * (1.0f + conv_energy_tolerance());

    // Energy: each admissible plan runs back to back for the window while
    // the driver's power ring samples the board every ~20 ms; the mean of
    // the samples inside the window times the window is the energy, divided
    // by the runs. A 300 ms window holds about fifteen samples, enough to
    // put the mean well inside the 2% margin below; a window that turns out
    // to hold fewer than five is not trusted and leaves the time-ranked
    // choice alone.
    vector<Reading*> admissible;
    for (Reading& reading : timed)
        if (reading.microseconds <= budget) admissible.push_back(&reading);
    if (admissible.size() < 2) { device::reset_last_error(); return; }

    for (Reading* reading : admissible)
    {
        const int64_t runs = std::max<int64_t>(10, int64_t(double(conv_energy_window_ms()) * 1000.0
                                                           / double(std::max(reading->microseconds, 1.0f))));
        if (graph.execute_plan_at_index(handle, tensors, workspace, reading->index).is_bad()
            || cudaStreamSynchronize(stream) != cudaSuccess) continue;
        const unsigned long long window_begin = device::energy_meter_begin();
        float milliseconds = 0.0f;
        if (!measure(reading->index, runs, milliseconds)) continue;
        int samples = 0;
        const double watts = device::energy_meter_window_watts(window_begin, samples);
        reading->millijoules = samples >= 5 && watts > 0.0
            ? watts * double(milliseconds) / double(runs)      // W * ms = mJ
            : 0.0;
        // The window's own timing is the better time figure -- many runs, not
        // five -- so it replaces the short one for the decision below.
        reading->microseconds = milliseconds * 1000.0f / float(runs);
    }
    device::reset_last_error();

    Reading* baseline = nullptr;
    for (Reading* reading : admissible)
        if (reading->millijoules > 0.0 && (!baseline || reading->microseconds < baseline->microseconds))
            baseline = reading;
    if (!baseline) return;

    Reading* chosen = baseline;
    for (Reading* reading : admissible)
        if (reading->millijoules > 0.0 && reading->millijoules < chosen->millijoules * 0.98
            && reading->microseconds <= baseline->microseconds * (1.0f + conv_energy_tolerance()))
            chosen = reading;

    if (conv_energy_verbose())
    {
        string chosen_name, fastest_name;
        (void)graph.get_plan_name_at_index(chosen->index, chosen_name);
        (void)graph.get_plan_name_at_index(baseline->index, fastest_name);
        auto message = logging::info();
        message << (tag ? tag : "conv") << ": energy autotune over " << admissible.size() << " of "
             << timed.size() << " plans: "
             << (chosen == baseline ? "kept the fastest " : "chose ") << chosen_name
             << " (" << chosen->microseconds << " us, " << chosen->millijoules << " mJ)";
        if (chosen != baseline)
            message << " over " << fastest_name << " (" << baseline->microseconds << " us, "
                 << baseline->millijoules << " mJ)";
        message << "\n";
    }

    if (chosen != baseline)
    {
        const auto selected = graph.build_plan_at_index(handle, chosen->index);
        (void)selected;
    }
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

static void autotune_now(bool& pending, graph::Graph& graph,
                         const VariantPack& tensors, int64_t& workspace_bytes,
                         const char* tag, const bool scratch_aliased)
{
    if (!pending) return;
    pending = false;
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

        const int64_t tune_bytes = autotune_workspace_bytes(graph);
        if (tune_bytes > 0) tune_workspace.resize_bytes(Index(tune_bytes), Device::CUDA);
        check_status(graph.autotune(device::get_cudnn_handle(), timed, tune_workspace.data()), "autotune");

        if (is_convolution_tag(tag) && conv_energy_stage_active())
            select_plan_by_energy(graph, timed, tune_workspace.data(), tag);

        store_cached_plan(graph);
    }
    catch (const exception& e)
    {
        report_autotune_skipped(tag, e.what());
    }
    catch (...)
    {
        report_autotune_skipped(tag, "unknown error");
    }

    device::reset_last_error();

    workspace_bytes = graph.get_workspace_size();
}

void GraphSlot::build(shared_ptr<graph::Graph> built, const string& tag, const bool fp32_graph)
{
    graph.reset();
    autotune_pending = finalize(*built, workspace_bytes, tag, fp32_graph);
    graph = std::move(built);
}

void GraphSlot::build_attention(shared_ptr<graph::Graph> built, const string& tag,
                                bool allow_autotune, int64_t workspace_cap)
{
    PROFILE_SCOPE_HOST("cudnn:build " + tag);

    graph.reset();
    autotune_pending = finalize_attention(*built, tag, workspace_bytes,
                                          allow_autotune, workspace_cap);
    graph = std::move(built);
}

void run_slot(GraphSlot& slot, VariantPack& tensors, const char* what,
              const string& timing_label, bool scratch_aliased)
{
    autotune_now(slot.autotune_pending, *slot.graph, tensors, slot.workspace_bytes, what,
                 scratch_aliased);
    execute_graph(*slot.graph, tensors, shared_workspace(slot.workspace_bytes), what, timing_label);
}

}

#endif
