// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include <array>
#include <utility>

#include "opennn/core/opennn_types.h"
#include "opennn/core/configuration.h"

namespace opennn
{

template<typename Handle>
class CudnnDescriptor
{
public:
    // Retained for source compatibility. New owners initialize both fields with create().
    Handle handle = nullptr;
#ifdef OPENNN_HAS_CUDA
    DnnStatus (*deleter)(Handle) = nullptr;
#else
    void (*deleter)(Handle) = nullptr;
#endif

#ifdef OPENNN_HAS_CUDA
    DnnStatus create() noexcept
    {
        if constexpr (std::is_same_v<Handle, DnnTensorDescriptor>)
            return replace(cudnnCreateTensorDescriptor, cudnnDestroyTensorDescriptor);
        else if constexpr (std::is_same_v<Handle, DnnPoolingDescriptor>)
            return replace(cudnnCreatePoolingDescriptor, cudnnDestroyPoolingDescriptor);
        else if constexpr (std::is_same_v<Handle, DnnDropoutDescriptor>)
            return replace(cudnnCreateDropoutDescriptor, cudnnDestroyDropoutDescriptor);
        else if constexpr (std::is_same_v<Handle, DnnRNNDescriptor>)
            return replace(cudnnCreateRNNDescriptor, cudnnDestroyRNNDescriptor);
        else if constexpr (std::is_same_v<Handle, DnnRNNDataDescriptor>)
            return replace(cudnnCreateRNNDataDescriptor, cudnnDestroyRNNDataDescriptor);
        else
            static_assert(!std::is_same_v<Handle, Handle>, "Unsupported cuDNN descriptor type");
    }
#endif

    CudnnDescriptor() = default;

    CudnnDescriptor(CudnnDescriptor&& other) noexcept
        : handle(std::exchange(other.handle, nullptr)),
          deleter(std::exchange(other.deleter, nullptr)) {}

    CudnnDescriptor& operator=(CudnnDescriptor&& other) noexcept
    {
        if (this != &other)
        {
            reset();
            handle = std::exchange(other.handle, nullptr);
            deleter = std::exchange(other.deleter, nullptr);
        }
        return *this;
    }

    CudnnDescriptor(const CudnnDescriptor&) = delete;
    CudnnDescriptor& operator=(const CudnnDescriptor&) = delete;

    ~CudnnDescriptor() { reset(); }

    void reset()
    {
        if (handle && deleter) deleter(handle);
        handle = nullptr;
        deleter = nullptr;
    }

    Handle get() const noexcept { return handle; }
    operator Handle() const noexcept { return handle; }
    explicit operator bool() const noexcept { return handle != nullptr; }

#ifdef OPENNN_HAS_CUDA
private:
    template<typename Create, typename Destroy>
    DnnStatus replace(Create create_native, Destroy destroy_native) noexcept
    {
        Handle next = nullptr;
        const DnnStatus status = create_native(&next);
        if (status == CUDNN_STATUS_SUCCESS)
        {
            reset();
            handle = next;
            deleter = destroy_native;
        }
        return status;
    }
#endif
};

}

namespace opennn::device
{

enum class CopyKind
{
    HostToHost,
    HostToDevice,
    DeviceToHost,
    DeviceToDevice
};

constexpr bool is_cuda_build() noexcept
{
#ifdef OPENNN_HAS_CUDA
    return true;
#else
    return false;
#endif
}
bool has_cuda_device() noexcept;

// Why has_cuda_device() is false, in words a user can act on: no NVIDIA
// driver, a driver older than the CUDA this build needs (with both versions),
// no card, or the error CUDA gave. Empty when a device is available.
string cuda_unavailable_reason() noexcept;
int cuda_compute_capability() noexcept;
size_t available_memory();
string gpu_info_string() noexcept;

// Where tuned cuBLASLt plans persist for this card and library, or empty when
// the cache has nowhere to go, there is no CUDA device, or the build has no CUDA.
string lt_plan_cache_directory() noexcept;

// The directory a tuning cache lives under: the value of the environment
// variable when it is set, `leaf` below the temporary directory otherwise, and
// empty when there is no temporary directory.
filesystem::path tuning_cache_root(const char* variable, const char* leaf);

#ifdef OPENNN_HAS_CUDA
// The directory one tuning cache keeps its files in, below its root: named for
// the card, its architecture and `libraries`, the versions of the loaded
// libraries its choices depend on, since a cached choice is only promised to
// mean the same thing to the library that made it, on the card that timed it.
// Empty when the root is or the card cannot be queried.
filesystem::path tuning_cache_directory(const char* variable, const char* leaf, string_view libraries);
#endif

// Writes a tuning cache file aside and renames it, so that a reader never sees
// half a file; any failure leaves the file as it was.
void write_tuning_cache_file(const filesystem::path& file, string_view bytes);
bool cuda_allocation_growth_forbidden() noexcept;
void set_cuda_allocation_growth_forbidden(bool forbidden) noexcept;
void begin_cuda_shutdown() noexcept;

enum class GraphWorkspaceKind
{
    SharedScratch,
    Bf16Input,
    Bf16Gradient,
    Bf16ToFp32,
    Int8Dequant,
    PoolingMask,
    NormPartials,
    GradientPartials,
    FlashAttention,
    RnnCarry,
    Count
};

inline constexpr std::array<const char*, static_cast<size_t>(GraphWorkspaceKind::Count)>
graph_workspace_labels = {"shared_scratch", "bf16_input", "bf16_gradient",
                          "bf16_to_fp32", "int8_dequant", "pooling_mask", "norm_partials",
                          "gradient_partials", "flash_attention", "rnn_carry"};

struct GraphWorkspaceView
{
    void* data = nullptr;
    Index bytes = 0;
};

using GraphWorkspaceRequirements = std::array<Index, static_cast<size_t>(GraphWorkspaceKind::Count)>;
using GraphWorkspaceViews = std::array<GraphWorkspaceView, static_cast<size_t>(GraphWorkspaceKind::Count)>;

#ifdef OPENNN_HAS_CUDA
bool cuda_matmul_plan_creation_forbidden() noexcept;
optional<void*> graph_workspace_override(GraphWorkspaceKind, Index minimum_bytes);
#endif

class CudaGraphWorkspaceScope
{
public:
    explicit CudaGraphWorkspaceScope(GraphWorkspaceRequirements&,
                                     const GraphWorkspaceViews* = nullptr);

    CudaGraphWorkspaceScope(const CudaGraphWorkspaceScope&) = delete;
    CudaGraphWorkspaceScope& operator=(const CudaGraphWorkspaceScope&) = delete;

    ~CudaGraphWorkspaceScope() noexcept;

private:
    GraphWorkspaceRequirements* previous_requirements = nullptr;
    const GraphWorkspaceViews* previous_views = nullptr;
    GraphWorkspaceViews owned_views;
};

// The workspace a cuDNN convolution or batch-normalization plan may ask for,
// read when the plan is first built. set_conv_workspace_cap() sets it for
// every plan, 0 for no cap. While its mode is negative, the default, a plan
// takes `automatic`, the cap of the propagation that runs its layer
// (ForwardPropagation::get_conv_workspace_cap), and 256 MiB for a call
// outside one, which passes 0.
int64_t conv_workspace_limit_bytes(int64_t automatic = 0) noexcept;
void    set_conv_workspace_cap(int64_t mode) noexcept;

// The cap of a propagation whose largest layer takes `largest_layer_bytes`:
// those bytes, at most 256 MiB, which bounds a plan's scratch by the tensors
// the pass already holds.
int64_t conv_workspace_auto_limit_bytes(int64_t largest_layer_bytes) noexcept;

bool conv_autotune_enabled() noexcept;
void set_conv_autotune(bool enabled) noexcept;

// TF32 for the fp32 paths on tensor cores: cuBLAS/cuBLASLt fp32 GEMMs and
// cuDNN fp32 convolution engines. On by default (OPENNN_ALLOW_TF32=0 turns it
// off), which is also PyTorch's setting in the benchmark. Off means IEEE fp32
// arithmetic at several times the cost, and it exists for exactly one reason:
// validating a GPU result against a CPU reference to a tolerance TF32's
// 10-bit mantissa cannot meet. Takes effect on cuBLAS handles already created
// and on plans built after the call; cached plans carry the setting in their
// keys.
bool allow_tf32() noexcept;
void set_allow_tf32(bool enabled) noexcept;
void refresh_blas_math_mode();

// Whether every kernel choice must be repeatable (OPENNN_DETERMINISTIC=1, off
// by default). Nothing is timed: a cuDNN graph takes its heuristic's first plan
// among the engines whose reductions cannot change between identical launches,
// cuBLASLt its heuristic's first candidate, every other timed choice its
// untimed default, and no verdict a tuner stored on disk is read. Timed
// candidates overlap in time and round bf16 differently -- on Qwen3-4B's gate
// projection at decode three bit patterns came out of one set of operands, and
// 30% of processes under GPU contention picked another kernel -- so a greedy
// decode could disagree with itself across runs. It costs 26% on that GEMM
// (0.109 ms against 0.086), so it is for tests and CI gates, not for the
// published numbers. The attention backward graph asks cuDNN for its
// deterministic algorithm, whose workspace keeps the attention-score
// gradients: about batch x heads x query x source x 2 bytes, with no cap. The
// FlashAttention-2 backward that training takes where it applies adds its
// query gradients atomically, so those can still differ between runs.
bool deterministic_algorithms() noexcept;

enum class BatchNormBackwardRung { Auto, StagedFp32, PlainNative, OwnKernel };
enum class BatchNormForwardRung { Auto, CudnnGraph, OwnKernel };
enum class MaxPoolingRung { Auto, Cudnn, OwnKernel };
enum class AttentionRung { Auto, CudnnGraph, FlashAttention };

template<typename Rung> Rung rung() noexcept;
template<typename Rung> void set_rung(Rung) noexcept;

class CudaAllocationGrowthGuard
{
public:

    explicit CudaAllocationGrowthGuard(bool enabled,
                                       bool forbid_matmul_plan_creation = true);

    CudaAllocationGrowthGuard(const CudaAllocationGrowthGuard&) = delete;
    CudaAllocationGrowthGuard& operator=(const CudaAllocationGrowthGuard&) = delete;

    ~CudaAllocationGrowthGuard() noexcept;

private:
    bool active = false;
    bool previous = false;
    bool guard_matmul_plans = false;
    bool previous_matmul_plan_guard = false;
};

void* allocate(Device, Index);
void deallocate(Device, void*, Index) noexcept;

// Explicit session trimming returns only the caller's released blocks to CUDA.
class CudaBlockCacheBypass
{
public:
    CudaBlockCacheBypass() noexcept;
    ~CudaBlockCacheBypass() noexcept;
    CudaBlockCacheBypass(const CudaBlockCacheBypass&) = delete;
    CudaBlockCacheBypass& operator=(const CudaBlockCacheBypass&) = delete;
private:
    bool previous;
};

void set_zero(void*, Index, Device);
void set_zero_async(void*, Index, DeviceStream = nullptr);

void copy_async(void*, const void*, Index, CopyKind, DeviceStream = nullptr);
// The kind of a copy from the first device to the second.
CopyKind copy_kind(Device, Device);
void synchronize(DeviceStream = nullptr);
void check_last_error();
void reset_last_error() noexcept;

#ifdef OPENNN_HAS_CUDA
template<typename Mode, auto get_mode, auto set_mode>
class CublasModeGuard
{
public:
    CublasModeGuard(BlasHandle new_handle, Mode mode) : handle(new_handle)
    {
        CHECK_CUBLAS(get_mode(handle, &previous_mode));
        CHECK_CUBLAS(set_mode(handle, mode));
    }

    CublasModeGuard(const CublasModeGuard&) = delete;
    CublasModeGuard& operator=(const CublasModeGuard&) = delete;

    ~CublasModeGuard() noexcept
    {
        if (handle) set_mode(handle, previous_mode);
    }

private:
    BlasHandle handle;
    Mode previous_mode{};
};

using CublasPointerModeGuard = CublasModeGuard<BlasPointerMode, cublasGetPointerMode, cublasSetPointerMode>;
using CublasMathModeGuard = CublasModeGuard<BlasMathMode, cublasGetMathMode, cublasSetMathMode>;
#endif

class PinnedBuffer
{
public:

    PinnedBuffer() = default;
    explicit PinnedBuffer(Index byte_count);

    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;

    PinnedBuffer(PinnedBuffer&&) noexcept;
    PinnedBuffer& operator=(PinnedBuffer&&) noexcept;

    ~PinnedBuffer() noexcept;

    void resize_bytes(Index);
    void grow_to(Index);

    void* data() noexcept { return pointer; }
    const void* data() const noexcept { return pointer; }

    template<typename T>
    T* as() noexcept { return static_cast<T*>(pointer); }

    template<typename T>
    const T* as() const noexcept { return static_cast<const T*>(pointer); }

    Index byte_size() const noexcept { return allocated_bytes; }
    bool empty() const noexcept { return allocated_bytes == 0; }
    explicit operator bool() const noexcept { return pointer != nullptr; }

private:

    void reset() noexcept;
    void swap(PinnedBuffer&) noexcept;

    void* pointer = nullptr;
    Index allocated_bytes = 0;
};

void record_event(DeviceEvent, DeviceStream);
void synchronize_event(DeviceEvent);
void stream_wait_event(DeviceStream, DeviceEvent);

class CudaEvent
{
public:

    CudaEvent() = default;
    explicit CudaEvent(unsigned flags);
    static CudaEvent try_create_timing() noexcept;

    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;

    CudaEvent(CudaEvent&&) noexcept;
    CudaEvent& operator=(CudaEvent&&) noexcept;

    ~CudaEvent() noexcept;

    void create();
    void create_blocking();

    DeviceEvent get() const noexcept { return handle; }
    explicit operator bool() const noexcept { return handle != nullptr; }

private:

    void reset() noexcept;

    DeviceEvent handle = nullptr;
};

#ifdef OPENNN_HAS_CUDA
// Keeps the stream's device busy for `nanoseconds` of wall time.
void hold_stream(DeviceStream, unsigned long long nanoseconds);

// The device time of `runs` calls of `launch` queued on `stream`, between
// `start` and `stop`, or nullopt when a call fails. A call shorter than the
// host's cost of queuing it (a 1024x1024 GEMM takes 13 us on an H100) leaves
// the device idle between calls, and plain events would time the host: one
// tuner took a 17.9 us CUTLASS tile over cuBLASLt's 13.2 us kernel that way.
// A hold keeps the device busy while the calls are queued, and it is
// lengthened until the start event is still pending once they are.
optional<float> time_on_device(DeviceStream stream, const function<bool()>& launch, int runs,
                               const CudaEvent& start, const CudaEvent& stop);

// Whether `stream` is being captured into a CUDA graph. A failed query counts
// as capturing, with its error cleared: the legacy stream answers with an
// error rather than a status while a capture is live in the same thread.
bool stream_capturing(DeviceStream stream);

// Whether a kernel choice may be timed now: not in deterministic mode, not
// under a capture of the compute stream, which cannot take the event
// synchronize, and not while plan creation is frozen.
bool variant_timing_allowed();

// Times `variants` alternative kernels for one call against the library's own
// path for it, every run writing the same output, and returns the index of the
// fastest, or -1 when none serves or none beats the baseline. Each one's first
// run is the warm-up, and the baseline's may tune its plan. The readings within
// reach of the best are taken again in the reverse order and keep the better
// one, so a clock drifting under the power limit cannot decide between them.
// A variant must take at most `margin` of the baseline's time to be chosen.
// `milliseconds`, when given, receives the time of one call of each variant
// and then of the baseline, infinite for one that did not run.
int fastest_variant(const function<void()>& run_baseline,
                    const function<bool(int)>& run_variant, int variants,
                    float margin = 1.0f, vector<float>* milliseconds = nullptr);

// One debug line for a kernel choice, written once when a selector makes it:
//   kernel choice: <site> | <problem> | <winner>
//   kernel choice: <site> | <problem> | <winner> | <ms0> <ms1> ... <msN> ms
// The site names the selector, the problem its shape, types and flags, and
// the winner the kernel that runs. Each time is the time of one call with
// four significant digits, "inf" for a candidate that did not run; the call
// site says in what order they come. A '|' inside a field becomes '/', so
// the fields split on it. Nothing below the debug level.
void log_kernel_choice(string_view site, string_view problem, string_view winner,
                       span<const float> milliseconds = {});

// A timed choice that outlives the process, stored by name beside the cuBLASLt
// plans, whose directory names the card and the library versions. Empty when
// that cache has nowhere to go or the name was never stored; in deterministic
// mode nothing is read or stored, since a stored verdict was timed.
optional<int> remembered_choice(const string& name);
void remember_choice(const string& name, int choice);

// A choice timed once per key and kept. `untimed` serves while the key cannot
// be timed (variant_timing_allowed()), which in deterministic mode is always,
// and once `choices` holds 64 keys, so that a stream of odd batch sizes cannot
// grow it. The caller keeps the list, thread-local or in the object it serves,
// unguarded: there is one GPU thread. `time` is a callable returning the
// choice, taken by type so that the calls that find their key construct no
// std::function, which may allocate for a lambda with many captures.
template<typename Key, typename Time>
int kept_choice(vector<pair<Key, int>>& choices, const Key& key, int untimed, Time&& time)
{
    for (const auto& [known, choice] : choices)
        if (known == key) return choice;

    constexpr size_t most_choices = 64;
    if (choices.size() >= most_choices || !variant_timing_allowed()) return untimed;

    const int choice = time();
    choices.emplace_back(key, choice);
    return choice;
}
#endif

struct GraphExecDeleter { void operator()(DeviceGraphExec) const noexcept; };

using GraphExecHandle = unique_ptr<remove_pointer_t<DeviceGraphExec>, GraphExecDeleter>;

class StreamCapture
{
public:
    explicit StreamCapture(DeviceStream);

    StreamCapture(const StreamCapture&) = delete;
    StreamCapture& operator=(const StreamCapture&) = delete;

    ~StreamCapture() noexcept;

    void end(GraphExecHandle&);

private:
#ifdef OPENNN_HAS_CUDA
    DeviceStream stream = nullptr;
    bool finished = false;
#endif
};

// Recording does not execute the graph. The caller decides when to launch it.
void capture_graph(GraphExecHandle& exec, DeviceStream stream, const auto& operation)
{
    StreamCapture capture(stream);
    operation();
    capture.end(exec);
}

void launch_graph(const GraphExecHandle&, DeviceStream);

constexpr int MAX_LANES = 4;
int lanes_available() noexcept;
int active_lane() noexcept;
void set_active_lane(int lane);
DeviceStream lane_stream(int lane);

DeviceStream get_compute_stream();
DeviceStream get_transfer_stream();

BlasHandle get_cublas_handle();
BlasLtHandle get_cublas_lt_handle();
DnnHandle get_cudnn_handle();

}

namespace opennn
{

// The size of the OpenMP team every parallel region uses; the first call sets the threading up.
int get_threads_number();
void set_threads_number(int);

struct TensorView;

#ifdef OPENNN_HAS_CUDA
void* ensure_workspace_bytes(device::GraphWorkspaceKind, Index bytes);
template<typename T>
T* ensure_workspace(device::GraphWorkspaceKind kind, Index count)
{
    return static_cast<T*>(ensure_workspace_bytes(kind, count * Index(sizeof(T))));
}
inline bfloat16* ensure_bf16_gradient_workspace(Index n) { return ensure_workspace<bfloat16>(device::GraphWorkspaceKind::Bf16Gradient, n); }
inline bfloat16* ensure_int8_dequant_workspace(Index n)  { return ensure_workspace<bfloat16>(device::GraphWorkspaceKind::Int8Dequant, n); }
inline float*    ensure_bf16_to_fp32_workspace(Index n)  { return ensure_workspace<float>(device::GraphWorkspaceKind::Bf16ToFp32, n); }
inline void*     ensure_shared_scratch(size_t bytes)     { return ensure_workspace_bytes(device::GraphWorkspaceKind::SharedScratch, Index(bytes)); }
inline float*    ensure_flash_attention_workspace(Index n) { return ensure_workspace<float>(device::GraphWorkspaceKind::FlashAttention, n); }

void release_thread_workspaces();

// D = alpha * op(A) * op(B) + beta * C, with C the addend when one is given
// and D itself otherwise -- the two scalars the wrapper used to hardcode as
// &one and &zero. lda, ldb and ldd are 0 for "derive from m, n and k", which
// is what it did before they were parameters. The operands carry a type each
// because gemm_strided_batched_cuda below already takes an Atype and a Btype:
// nothing can move off that call and onto this one until this one can say the
// same thing.
void run_lt_matmul_cached(
    int, int, int,
    BlasOperation transA,
    BlasOperation transB,
    LinearEpilogue epilogue,
    const void*, const void*, void*,
    const void*,
    DeviceDataType dtype_a   = CUDA_R_32F,
    DeviceDataType dtype_b   = CUDA_R_32F,
    DeviceDataType out_dtype = CUDA_R_32F,
    const void* aux_pointer  = nullptr,
    const void* addend       = nullptr,
    float alpha              = 1.0f,
    float beta               = 0.0f,
    int lda = 0, int ldb = 0, int ldd = 0);

void gemm_strided_batched_cuda(BlasOperation transa, BlasOperation transb,
                               int, int, int,
                               const void*, DeviceDataType Atype, int, long long stride_a,
                               const void*, DeviceDataType Btype, int, long long stride_b,
                               void*, DeviceDataType Ctype, int, long long stride_c,
                               int,
                               float alpha = 1.0f, float beta = 0.0f);

// D_i = A_i * B + bias_i for i < batch_count, column-major without transposes:
// products that read the same B, launched once. Strides count elements, and A,
// B, D and the bias share one type. false when no cuBLASLt kernel serves the
// shape, or none may be planned now (under capture, in deterministic mode); the
// caller then runs the products one by one.
bool gemm_strided_batched_bias_cuda(int m, int n, int k,
                                    const void* A, long long stride_a,
                                    const void* B,
                                    void* D, long long stride_d,
                                    const void* bias, long long stride_bias,
                                    DeviceDataType type, int batch_count);
#endif

}
