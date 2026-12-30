// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#ifndef KERNEL_COMMON_CUH
#define KERNEL_COMMON_CUH

#ifdef OPENNN_HAS_CUDA

#include <limits>
#include <stdexcept>

#include "opennn/core/cuda/kernel_prelude.cuh"
#include "opennn/core/configuration.h"
#include "opennn/core/activation_math.h"

namespace opennn::device
{

void check_last_error();
void* allocate(Device, Index);
void deallocate(Device, void*, Index) noexcept;
void set_zero_async(void*, Index, cudaStream_t);
cudaStream_t get_compute_stream();
int cuda_compute_capability() noexcept;   // defined in device_backend.cpp

// Ampere's TF32 and BF16 mma trap below compute capability 8.0.
static inline bool has_tensor_core_tiles()
{
    static const bool supported = cuda_compute_capability() >= 80;
    return supported;
}

}

static constexpr int block_size = 256;

template<typename I>
static inline I ceil_div(I a, I b)
{
    return (a + b - 1) / b;
}

static inline int grid_size_for(int n)
{
    return ceil_div(n, block_size);
}

// The card's multiprocessors, queried once; 0 when the query fails.
static inline int multiprocessor_count()
{
    static const int count = [] {
        int device = 0, sm_count = 0;
        if (cudaGetDevice(&device) == cudaSuccess
            && cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device) == cudaSuccess
            && sm_count > 0)
            return sm_count;
        cudaGetLastError();
        return 0;
    }();
    return count;
}

static inline int grid_size_strided_for(int n)
{
    static const int max_blocks = multiprocessor_count() > 0 ? 32 * multiprocessor_count()
                                                             : std::numeric_limits<int>::max();
    const int blocks = ceil_div(n, block_size);
    return blocks < max_blocks ? blocks : max_blocks;
}

// Blocks of `kernel` one multiprocessor holds at once, at least one.
template<typename K>
static inline int resident_per_multiprocessor(K kernel, int threads, size_t shared_bytes)
{
    int blocks = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, threads, shared_bytes) != cudaSuccess
        || blocks < 1)
    {
        cudaGetLastError();
        return 1;
    }
    return blocks;
}

static inline int checked_int(Index value)
{
    if (value > Index(std::numeric_limits<int>::max())
        || value < Index(std::numeric_limits<int>::min()))
        throw std::runtime_error("CUDA wrapper value exceeds int range.");
    return static_cast<int>(value);
}

static inline void checked_host_condition(bool condition, const char* message)
{
    if (condition) throw std::runtime_error(message);
}

#define OPENNN_CUDA_LAUNCH(...) \
    do {                        \
        __VA_ARGS__;            \
        opennn::device::check_last_error(); \
    } while (false)

template<typename K, typename... Args>
static inline void launch_elementwise(Index n, K kernel, Args... args)
{
    if (n <= 0) return;
    const int total = checked_int(n);
    OPENNN_CUDA_LAUNCH(kernel<<<grid_size_for(total), block_size, 0,
                       opennn::device::get_compute_stream()>>>(total, args...));
}

template<typename K, typename... Args>
static inline void launch_warp_rows(cudaStream_t stream, Index rows, K kernel, Args... args)
{
    if (rows <= 0) return;
    if (stream == nullptr) stream = opennn::device::get_compute_stream();
    const int blocks = checked_int(ceil_div(rows * 32, Index(block_size)));
    OPENNN_CUDA_LAUNCH(kernel<<<blocks, block_size, 0, stream>>>(checked_int(rows), args...));
}

static inline int threads_for_width(int width)
{
    if (width <= 32)  return 32;
    if (width <= 64)  return 64;
    if (width <= 128) return 128;
    return block_size;
}

template<typename K, typename... Args>
static inline void launch_elementwise_strided(Index n, K kernel, Args... args)
{
    if (n == 0) return;
    const int total = checked_int(n);
    OPENNN_CUDA_LAUNCH(kernel<<<grid_size_strided_for(total), block_size, 0, opennn::device::get_compute_stream()>>>(total, args...));
}

template<typename K, typename... Args>
static inline void launch_single(cudaStream_t stream, K kernel, Args... args)
{
    if (stream == nullptr) stream = opennn::device::get_compute_stream();
    OPENNN_CUDA_LAUNCH(kernel<<<1, 1, 0, stream>>>(args...));
}

#define OPENNN_INSTANTIATE_FLOAT_BF16(X) \
    X(float)                             \
    X(__nv_bfloat16)

#define OPENNN_INSTANTIATE_FLOAT_BF16_2(X) \
    X(float, float)                        \
    X(float, __nv_bfloat16)                \
    X(__nv_bfloat16, float)                \
    X(__nv_bfloat16, __nv_bfloat16)

template<int BYTES> struct RawBytes;
template<> struct RawBytes<1>  { unsigned char v; };
template<> struct RawBytes<2>  { unsigned short v; };
template<> struct RawBytes<4>  { unsigned int v; };
template<> struct RawBytes<8>  { uint2 v; };
template<> struct RawBytes<16> { uint4 v; };

__device__ static inline float element_to_float(float x) { return x; }
__device__ static inline float element_to_float(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ static inline void element_from_float(float x, float& out) { out = x; }
__device__ static inline void element_from_float(float x, __nv_bfloat16& out) { out = __float2bfloat16(x); }

// The indices of [0, count) this thread visits when the whole grid strides
// over them: for (const Index i : grid_stride(count)).
struct GridStride
{
    Index first;
    Index count;
    Index step;

    struct Cursor
    {
        Index i;
        Index step;
        __device__ Index operator*() const { return i; }
        __device__ void operator++() { i += step; }
        __device__ bool operator!=(const Index end) const { return i < end; }
    };

    __device__ Cursor begin() const { return {first, step}; }
    __device__ Index end() const { return count; }
};

__device__ __forceinline__ GridStride grid_stride(const Index count)
{
    return {Index(blockIdx.x) * blockDim.x + threadIdx.x, count, Index(blockDim.x) * gridDim.x};
}

template<typename T, int VEC> struct VecIO
{
    using Raw = RawBytes<int(sizeof(T)) * VEC>;
    __device__ static void load(const T* p, T* out)
    {
        const Raw raw = *reinterpret_cast<const Raw*>(p);
        const T* e = reinterpret_cast<const T*>(&raw);
        #pragma unroll
        for (int k = 0; k < VEC; ++k) out[k] = e[k];
    }
    __device__ static void store(T* p, const T* v)
    {
        Raw raw;
        T* e = reinterpret_cast<T*>(&raw);
        #pragma unroll
        for (int k = 0; k < VEC; ++k) e[k] = v[k];
        *reinterpret_cast<Raw*>(p) = raw;
    }
    __device__ static void load_float(const T* p, float* out)
    {
        T v[VEC];
        load(p, v);
        #pragma unroll
        for (int k = 0; k < VEC; ++k) out[k] = element_to_float(v[k]);
    }
    __device__ static void store_float(T* p, const float* v)
    {
        T e[VEC];
        #pragma unroll
        for (int k = 0; k < VEC; ++k) element_from_float(v[k], e[k]);
        store(p, e);
    }
};

template<int BYTES>
static inline bool is_aligned(const void* ptr)
{
    return ptr == nullptr || (reinterpret_cast<std::uintptr_t>(ptr) & (BYTES - 1)) == 0;
}
template<int BYTES, typename... Ptrs>
static inline bool are_aligned(const Ptrs*... ptrs)
{
    return (is_aligned<BYTES>(ptrs) && ...);
}
template<typename T> constexpr int vec16 = 16 / int(sizeof(T));

template<int VEC, typename K, typename... Args>
static inline void launch_vec_on(cudaStream_t stream, Index n, bool aligned, K kernel, Args... args)
{
    if (n == 0) return;
    const int total = checked_int(n);
    const int n_vec = aligned ? total / VEC : 0;
    const int n_tail = total - n_vec * VEC;
    OPENNN_CUDA_LAUNCH(kernel<<<grid_size_for(n_vec > n_tail ? n_vec : n_tail), block_size, 0,
                       stream>>>(n_vec, total, args...));
}

template<typename F>
static inline void dispatch_float_bf16(bool bf16, F&& f)
{
    if (bf16) f.template operator()<__nv_bfloat16>();
    else      f.template operator()<float>();
}

// The activation a launch parameter names by its ActivationFunction code.
__device__ __forceinline__ float opennn_activation_value(float x, int function)
{
    return opennn::activation_value(opennn::ActivationFunction(function), x);
}

static constexpr float padding_epsilon = opennn::PADDING_EPSILON;

template<typename T>
__device__ __forceinline__ bool token_is_padding(const T* token, int features)
{
    for (int e = 0; e < features; ++e)
        if (fabsf(static_cast<float>(token[e])) > padding_epsilon) return false;
    return true;
}

__device__ __forceinline__ float warp_reduce_sum(float x)
{
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        x += __shfl_xor_sync(0xffffffff, x, offset);
    return x;
}

__device__ __forceinline__ float warp_reduce_max(float x)
{
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, offset));
    return x;
}

__device__ __forceinline__ void warp_reduce_sum2(float& a, float& b)
{
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
    {
        a += __shfl_down_sync(0xffffffff, a, offset);
        b += __shfl_down_sync(0xffffffff, b, offset);
    }
}

__device__ __forceinline__ bool block_reduce_sum(float& a)
{
    a = warp_reduce_sum(a);

    __shared__ float warp_a[32];
    const int lane    = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    if (lane == 0) warp_a[warp_id] = a;
    __syncthreads();

    const int num_warps = (blockDim.x + 31) >> 5;
    if (warp_id == 0)
        a = warp_reduce_sum(threadIdx.x < num_warps ? warp_a[threadIdx.x] : 0.0f);
    return threadIdx.x == 0;
}

__device__ __forceinline__ bool block_reduce_sum2(float& a, float& b)
{
    warp_reduce_sum2(a, b);

    __shared__ float warp_a[32];
    __shared__ float warp_b[32];

    const int lane    = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;

    if (lane == 0)
    {
        warp_a[warp_id] = a;
        warp_b[warp_id] = b;
    }
    __syncthreads();

    const int num_warps = (blockDim.x + 31) >> 5;
    if (warp_id == 0)
    {
        a = (threadIdx.x < num_warps) ? warp_a[threadIdx.x] : 0.0f;
        b = (threadIdx.x < num_warps) ? warp_b[threadIdx.x] : 0.0f;
        warp_reduce_sum2(a, b);
    }
    return threadIdx.x == 0;
}

#endif

#endif
