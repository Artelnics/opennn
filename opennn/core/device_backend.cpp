// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/core/device_backend.h"
#include "opennn/core/string_utilities.h"

#include <atomic>
#include <thread>

namespace opennn::device
{

static atomic_bool cuda_allocation_growth_forbidden_runtime{false};
static atomic_bool cuda_matmul_plan_creation_forbidden_runtime{false};

static constexpr int64_t conv_workspace_auto_ceiling = int64_t(256) * 1024 * 1024;
static atomic<int64_t> conv_workspace_cap_mode{-1};
static atomic_bool conv_autotune_enabled_flag{false};

static atomic_bool& allow_tf32_setting() noexcept
{
    static atomic_bool setting{env_flag_enabled("OPENNN_ALLOW_TF32", true)};
    return setting;
}

template<typename Rung> static atomic<Rung>& rung_setting() noexcept
{
    static atomic<Rung> setting{Rung::Auto};
    return setting;
}

static thread_local GraphWorkspaceRequirements* active_graph_workspace_requirements = nullptr;
static thread_local const GraphWorkspaceViews* active_graph_workspace_views = nullptr;

#ifdef OPENNN_HAS_CUDA
bool cuda_matmul_plan_creation_forbidden() noexcept
{
    return cuda_matmul_plan_creation_forbidden_runtime.load(memory_order_relaxed);
}
#endif

CudaGraphWorkspaceScope::CudaGraphWorkspaceScope(
    GraphWorkspaceRequirements& requirements,
    const GraphWorkspaceViews* views)
    : previous_requirements(active_graph_workspace_requirements),
      previous_views(active_graph_workspace_views)
{
    active_graph_workspace_requirements = &requirements;
    if (views)
    {
        owned_views = *views;
        active_graph_workspace_views = &owned_views;
    }
    else
        active_graph_workspace_views = nullptr;
}

CudaGraphWorkspaceScope::~CudaGraphWorkspaceScope() noexcept
{
    active_graph_workspace_requirements = previous_requirements;
    active_graph_workspace_views = previous_views;
}

#ifdef OPENNN_HAS_CUDA
optional<void*> graph_workspace_override(GraphWorkspaceKind kind,
                                         Index minimum_bytes)
{
    if (active_graph_workspace_requirements)
    {
        Index& high_water =
            (*active_graph_workspace_requirements)[size_t(kind)];
        high_water = max(high_water, minimum_bytes);
    }

    if (!active_graph_workspace_views) return nullopt;

    const auto view = (*active_graph_workspace_views)[size_t(kind)];
    throw_if(minimum_bytes > view.bytes,
             "CUDA graph workspace needs {} bytes, but the stable "
                    "capture buffer has {} bytes.",
                    minimum_bytes, view.bytes);

    return view.data;
}
#endif

bool has_cuda_device() noexcept
{
#ifdef OPENNN_HAS_CUDA

    static const bool available = []() noexcept
    {
        int count = 0;
        const cudaError_t error = cudaGetDeviceCount(&count);
        if (error != cudaSuccess)
        {
            cudaGetLastError();
            return false;
        }

        return count > 0;
    }();

    return available;
#else
    return false;
#endif
}

// Queried once: it sits behind per-call kernel choices, and the device
// properties query is a driver round trip.
int cuda_compute_capability() noexcept
{
#ifdef OPENNN_HAS_CUDA
    static const int capability = []() noexcept
    {
        cudaDeviceProp properties{};
        if (cudaGetDeviceProperties(&properties, 0) != cudaSuccess)
        {
            cudaGetLastError();
            return -1;
        }

        return properties.major * 10 + properties.minor;
    }();

    return capability;
#else
    return -1;
#endif
}

size_t available_memory()
{
#ifdef OPENNN_HAS_CUDA
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    CHECK_CUDA(cudaMemGetInfo(&free_bytes, &total_bytes));
    return free_bytes;
#else
    throw_cuda_required("device::available_memory");
#endif
}

string cuda_unavailable_reason() noexcept
{
#ifdef OPENNN_HAS_CUDA
    int count = 0;
    const cudaError_t error = cudaGetDeviceCount(&count);
    cudaGetLastError();

    if (error == cudaSuccess && count > 0) return {};

    // The driver and the runtime carry separate CUDA versions: a driver that
    // supports CUDA 12 cannot run a build made with CUDA 13 even though the
    // card is there, and saying "no GPU" sends the user looking for the wrong
    // problem.
    int driver = 0;
    int runtime = 0;
    cudaDriverGetVersion(&driver);
    cudaRuntimeGetVersion(&runtime);
    cudaGetLastError();

    const auto version = [](int value) { return format("{}.{}", value / 1000, (value % 1000) / 10); };

    if (driver == 0)
        return "no NVIDIA driver is installed.";

    if (error == cudaErrorInsufficientDriver || driver < runtime)
        return format("the NVIDIA driver installed supports CUDA {}, but this build needs CUDA {} or newer. "
                      "Update the NVIDIA driver to use the GPU.", version(driver), version(runtime));

    if (error == cudaErrorNoDevice || (error == cudaSuccess && count == 0))
        return "no NVIDIA graphics card was found.";

    return format("CUDA could not start: {}.", cudaGetErrorString(error));
#else
    return "this build has no GPU support.";
#endif
}

string gpu_info_string() noexcept
{
#ifdef OPENNN_HAS_CUDA
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, 0) != cudaSuccess) return "GPU info unavailable";
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    int ver = 0;
    cudaRuntimeGetVersion(&ver);
    return format("{:<32s}  {:.0f} MB total / {:.0f} MB free  CC {}.{}  CUDA {:d}.{:d}",
                       p.name,
                       total_b / 1048576.0,
                       free_b  / 1048576.0,
                       p.major, p.minor,
                       ver / 1000, (ver % 1000) / 10);
#else
    return "CPU only";
#endif
}

bool cuda_allocation_growth_forbidden() noexcept
{
    return cuda_allocation_growth_forbidden_runtime.load(memory_order_relaxed);
}

void set_cuda_allocation_growth_forbidden(bool forbidden) noexcept
{
    cuda_allocation_growth_forbidden_runtime.store(forbidden, memory_order_relaxed);
}

int64_t conv_workspace_limit_bytes(const int64_t automatic) noexcept
{
    const int64_t mode = conv_workspace_cap_mode.load(memory_order_relaxed);
    return mode >= 0 ? mode : automatic > 0 ? automatic : conv_workspace_auto_ceiling;
}

void set_conv_workspace_cap(int64_t mode) noexcept
{
    conv_workspace_cap_mode.store(mode, memory_order_relaxed);
}

int64_t conv_workspace_auto_limit_bytes(const int64_t largest_layer_bytes) noexcept
{
    return largest_layer_bytes > 0 ? min(largest_layer_bytes, conv_workspace_auto_ceiling)
                                   : conv_workspace_auto_ceiling;
}

bool conv_autotune_enabled() noexcept
{
    return conv_autotune_enabled_flag.load(memory_order_relaxed);
}

void set_conv_autotune(bool enabled) noexcept
{
    conv_autotune_enabled_flag.store(enabled, memory_order_relaxed);
}

bool allow_tf32() noexcept
{
    return allow_tf32_setting().load();
}

void set_allow_tf32(bool enabled) noexcept
{
    allow_tf32_setting().store(enabled);
    refresh_blas_math_mode();
}

bool deterministic_algorithms() noexcept
{
    static const bool enabled = env_flag_enabled("OPENNN_DETERMINISTIC", false);
    return enabled;
}

filesystem::path tuning_cache_root(const char* variable, const char* leaf)
{
    if (const char* setting = getenv(variable); setting && *setting)
        return filesystem::path(setting);

    error_code error;
    const filesystem::path temporary = filesystem::temp_directory_path(error);
    return error ? filesystem::path{} : temporary / leaf;
}

#ifdef OPENNN_HAS_CUDA
filesystem::path tuning_cache_directory(const char* variable, const char* leaf, string_view libraries)
{
    const filesystem::path root = tuning_cache_root(variable, leaf);
    if (root.empty()) return {};

    cudaDeviceProp properties{};
    if (cudaGetDeviceProperties(&properties, 0) != cudaSuccess)
    {
        cudaGetLastError();
        return {};
    }

    string card(properties.name);
    for (char& character : card)
        if (!isalnum(static_cast<unsigned char>(character))) character = '-';

    return root / format("{}-sm{}{}-{}", card, properties.major, properties.minor, libraries);
}
#endif

void write_tuning_cache_file(const filesystem::path& file, string_view bytes)
{
    error_code failed;
    filesystem::create_directories(file.parent_path(), failed);
    if (failed) return;

    static atomic<uint64_t> sequence{0};

    const filesystem::path pending = file.string()
        + format(".{:x}-{}.tmp", std::hash<thread::id>{}(this_thread::get_id()), sequence++);

    ofstream stream(pending, ios::binary | ios::trunc);
    if (!stream) return;
    stream.write(bytes.data(), streamsize(bytes.size()));
    stream.close();
    if (stream) filesystem::rename(pending, file, failed);
    if (!stream || failed) filesystem::remove(pending, failed);
}

template<typename Rung> Rung rung() noexcept
{
    return rung_setting<Rung>().load(memory_order_relaxed);
}

template<typename Rung> void set_rung(Rung value) noexcept
{
    rung_setting<Rung>().store(value, memory_order_relaxed);
}

#define OPENNN_RUNG(R) \
    template R rung<R>() noexcept; \
    template void set_rung<R>(R) noexcept;
OPENNN_RUNG(BatchNormBackwardRung)
OPENNN_RUNG(BatchNormForwardRung)
OPENNN_RUNG(MaxPoolingRung)
OPENNN_RUNG(AttentionRung)
#undef OPENNN_RUNG

CudaAllocationGrowthGuard::CudaAllocationGrowthGuard(
    bool enabled, bool forbid_matmul_plan_creation)
    : active(enabled && is_cuda_build()),
      guard_matmul_plans(active && forbid_matmul_plan_creation)
{
    if (!active) return;

    previous = cuda_allocation_growth_forbidden_runtime.exchange(true, memory_order_relaxed);

    if (guard_matmul_plans)
        previous_matmul_plan_guard =
            cuda_matmul_plan_creation_forbidden_runtime.exchange(true, memory_order_relaxed);
}

CudaAllocationGrowthGuard::~CudaAllocationGrowthGuard() noexcept
{
    if (!active) return;

    cuda_allocation_growth_forbidden_runtime.store(previous, memory_order_relaxed);

    if (guard_matmul_plans)
        cuda_matmul_plan_creation_forbidden_runtime.store(
            previous_matmul_plan_guard, memory_order_relaxed);
}

void synchronize(DeviceStream stream)
{
#ifdef OPENNN_HAS_CUDA
    CHECK_CUDA(stream ? cudaStreamSynchronize(stream)
                      : cudaDeviceSynchronize());
#else
    (void)stream;
#endif
}

void check_last_error()
{
#ifdef OPENNN_HAS_CUDA
    CHECK_CUDA(cudaPeekAtLastError());
#endif
}

void reset_last_error() noexcept
{
#ifdef OPENNN_HAS_CUDA
    cudaGetLastError();
#endif
}

}
