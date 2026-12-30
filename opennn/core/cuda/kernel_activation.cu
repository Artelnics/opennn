// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/core/cuda/kernel_common.cuh"
#include "opennn/core/cuda/kernel_activation.cuh"
#include <curand_kernel.h>

// The kernels below visit n_vec vectors of VEC elements, then the n - n_vec * VEC
// left over one at a time: `at<VEC>` and `at<1>` of the same body.
template<typename T, int VEC>
__device__ static __forceinline__ void swiglu_forward_at(const Index i, const T* __restrict__ gate,
                                                         const T* __restrict__ up, T* __restrict__ out)
{
    float g[VEC], u[VEC];
    VecIO<T, VEC>::load_float(gate + i, g);
    VecIO<T, VEC>::load_float(up + i, u);

    #pragma unroll
    for (int k = 0; k < VEC; ++k) g[k] = opennn::silu_value(g[k]) * u[k];

    VecIO<T, VEC>::store_float(out + i, g);
}

template<typename T, int VEC>
__global__ void swiglu_forward_kernel(const int n_vec, const int n, const T* __restrict__ gate,
                                      const T* __restrict__ up, T* __restrict__ out)
{
    const Index tid = Index(blockIdx.x) * blockDim.x + threadIdx.x;
    const Index stride = Index(blockDim.x) * gridDim.x;

    for (Index i = tid; i < n_vec; i += stride) swiglu_forward_at<T, VEC>(i * VEC, gate, up, out);
    for (Index i = Index(n_vec) * VEC + tid; i < n; i += stride) swiglu_forward_at<T, 1>(i, gate, up, out);
}

template<typename T, int VEC>
__device__ static __forceinline__ void swiglu_backward_at(const Index i, const T* __restrict__ dout,
                                                          const T* __restrict__ gate, const T* __restrict__ up,
                                                          T* __restrict__ dgate, T* __restrict__ dup)
{
    float d[VEC], g[VEC], u[VEC];
    VecIO<T, VEC>::load_float(dout + i, d);
    VecIO<T, VEC>::load_float(gate + i, g);
    VecIO<T, VEC>::load_float(up + i, u);

    #pragma unroll
    for (int k = 0; k < VEC; ++k)
    {
        const float d_up = d[k] * u[k];
        u[k] = d[k] * opennn::silu_value(g[k]);
        g[k] = opennn::silu_gradient(g[k], d_up);
    }

    VecIO<T, VEC>::store_float(dup + i, u);
    VecIO<T, VEC>::store_float(dgate + i, g);
}

template<typename T, int VEC>
__global__ void swiglu_backward_kernel(const int n_vec, const int n, const T* __restrict__ dout,
                                       const T* __restrict__ gate, const T* __restrict__ up,
                                       T* __restrict__ dgate, T* __restrict__ dup)
{
    const Index tid = Index(blockIdx.x) * blockDim.x + threadIdx.x;
    const Index stride = Index(blockDim.x) * gridDim.x;

    for (Index i = tid; i < n_vec; i += stride) swiglu_backward_at<T, VEC>(i * VEC, dout, gate, up, dgate, dup);
    for (Index i = Index(n_vec) * VEC + tid; i < n; i += stride) swiglu_backward_at<T, 1>(i, dout, gate, up, dgate, dup);
}

template<typename T>
void swiglu_forward_cuda(const Index n, const T* gate, const T* up, T* out)
{
    launch_vec_on<vec16<T>>(opennn::device::get_compute_stream(), n, are_aligned<16>(gate, up, out),
                            swiglu_forward_kernel<T, vec16<T>>, gate, up, out);
}

template<typename T>
void swiglu_backward_cuda(const Index n, const T* dout, const T* gate, const T* up, T* dgate, T* dup)
{
    launch_vec_on<vec16<T>>(opennn::device::get_compute_stream(), n, are_aligned<16>(dout, gate, up, dgate, dup),
                            swiglu_backward_kernel<T, vec16<T>>, dout, gate, up, dgate, dup);
}

// Forward: destination = activation(source). Backward: destination = source
// times the derivative at values. A null source is the destination itself.
template<typename T, int VEC, bool Backward>
__device__ static __forceinline__ void activation_at(const Index i, const T* __restrict__ values,
                                                     const T* source, T* destination, const int function)
{
    float y[VEC], v[VEC];
    if constexpr (Backward) VecIO<T, VEC>::load_float(values + i, y);
    VecIO<T, VEC>::load_float(source + i, v);

    const auto activation = opennn::ActivationFunction(function);
    #pragma unroll
    for (int k = 0; k < VEC; ++k)
    {
        if constexpr (Backward) v[k] = opennn::activation_gradient(activation, y[k], v[k]);
        else                    v[k] = opennn::activation_value(activation, v[k]);
    }

    VecIO<T, VEC>::store_float(destination + i, v);
}

template<typename T, int VEC, bool Backward>
__global__ void activation_kernel(const int n_vec, const int n,
                                  const T* __restrict__ values,
                                  const T* __restrict__ source,
                                  T* __restrict__ destination, const int function)
{
    const Index tid = Index(blockIdx.x) * blockDim.x + threadIdx.x;
    const Index stride = Index(blockDim.x) * gridDim.x;
    const T* const read = source ? source : destination;

    for (Index i = tid; i < n_vec; i += stride)
        activation_at<T, VEC, Backward>(i * VEC, values, read, destination, function);

    for (Index i = Index(n_vec) * VEC + tid; i < n; i += stride)
        activation_at<T, 1, Backward>(i, values, read, destination, function);
}

template<bool Backward, typename T>
static void launch_activation(const Index n, const T* values, const T* source, T* destination,
                              const int function)
{
    launch_vec_on<vec16<T>>(opennn::device::get_compute_stream(), n, are_aligned<16>(values, source, destination),
                            activation_kernel<T, vec16<T>, Backward>, values, source, destination, function);
}

template<typename T>
void activation_forward_cuda(const Index n, const T* source, T* destination, const int function)
{
    launch_activation<false, T>(n, nullptr, source, destination, function);
}

template<typename T>
void activation_backward_cuda(const Index n, const T* outputs, const T* output_delta, T* input_delta,
                              const int function)
{
    launch_activation<true>(n, outputs, output_delta, input_delta, function);
}

// `input` may be `output`, so neither is __restrict__: each thread reads its
// element before it writes it.
template<typename T>
__global__ void dropout_forward_kernel(
    int n, const T* input, T* output, uint8_t* __restrict__ mask,
    float scale, float rate, const unsigned long long* __restrict__ seed_state)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n)
        return;

    curandStatePhilox4_32_10_t state;
    curand_init(seed_state[0], idx, 0, &state);

    const uint8_t keep = static_cast<uint8_t>(curand_uniform(&state) >= rate);

    mask[idx] = keep;
    output[idx] = static_cast<T>(static_cast<float>(input[idx]) * keep * scale);
}

__global__ void advance_dropout_seed_kernel(unsigned long long* seed_state)
{
    seed_state[0] += 0x9E3779B97F4A7C15ull;
}

void advance_dropout_seed_cuda(unsigned long long* seed_state)
{
    launch_single(nullptr, advance_dropout_seed_kernel, seed_state);
}

template<typename T>
void dropout_forward_cuda(const Index n, const T* input, T* output, uint8_t* mask, const float rate,
                          const unsigned long long* seed_state)
{
    launch_elementwise(n, dropout_forward_kernel<T>, input, output, mask, 1.0f / (1.0f - rate), rate, seed_state);
}

template<typename T>
__global__ void dropout_backward_kernel(const int n, const T* __restrict__ output_delta, T* __restrict__ input_delta, const uint8_t* __restrict__ mask, const float scale)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    const float dy = static_cast<float>(output_delta[idx]);
    const float m  = static_cast<float>(mask[idx]) * scale;
    input_delta[idx] = static_cast<T>(dy * m);
}

template<typename T>
void dropout_backward_cuda(const Index n, const T* output_delta, T* input_delta, const uint8_t* mask, const float rate)
{
    launch_elementwise(n, dropout_backward_kernel<T>, output_delta, input_delta, mask, 1.0f / (1.0f - rate));
}

#define INSTANTIATE(T) \
    template void swiglu_forward_cuda<T>(const Index, const T*, const T*, T*); \
    template void swiglu_backward_cuda<T>(const Index, const T*, const T*, const T*, T*, T*); \
    template void activation_forward_cuda<T>(const Index, const T*, T*, const int); \
    template void activation_backward_cuda<T>(const Index, const T*, const T*, T*, const int); \
    template void dropout_forward_cuda<T>(const Index, const T*, T*, uint8_t*, const float, const unsigned long long*); \
    template void dropout_backward_cuda<T>(const Index, const T*, T*, const uint8_t*, const float);

OPENNN_INSTANTIATE_FLOAT_BF16(INSTANTIATE)
#undef INSTANTIATE
