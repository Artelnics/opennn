// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/core/cuda/kernel_common.cuh"
#include "opennn/core/device_backend.h"
#include "opennn/network/layers/kernel_pool3d.cuh"

// The valid steps of sequence b: its exported length clamped to [0, S], or all
// S steps when no lengths were exported.
static __device__ inline int clamped_length(const int* __restrict__ lengths, const int b, const int S)
{
    if (lengths == nullptr) return S;
    const int length = lengths[b];
    if (length < 0) return 0;
    return length < S ? length : S;
}

// Each feature keeps its first maximum over the valid steps, starting from step
// 0, so a feature that is -inf or NaN at every step still names a step. An
// empty sequence pools to zero and names step -1, which matches no step in the
// backward pass.
template<typename T>
static __global__ void max_pooling_3d_forward_kernel(const int n, const T* __restrict__ in, T* __restrict__ out,
                                                     float* __restrict__ indices, const int S, const int F,
                                                     const int* __restrict__ lengths)
{
    for (const Index idx : grid_stride(n))
    {
        const int f = idx % F;
        const int b = idx / F;

        const int steps = clamped_length(lengths, b, S);

        if (steps == 0)
        {
            out[idx] = static_cast<T>(0.0f);
            if (indices != nullptr) indices[idx] = -1.0f;
            continue;
        }

        float max_val = -INFINITY;
        int max_index = 0;

        for (int s = 0; s < steps; ++s)
        {
            const float val = static_cast<float>(in[(int64_t(b) * S + s) * F + f]);
            if (val > max_val) { max_val = val; max_index = s; }
        }

        out[idx] = static_cast<T>(max_val);
        if (indices != nullptr) indices[idx] = static_cast<float>(max_index);
    }
}

template<typename T>
void max_pooling_3d_forward_cuda(const Index n, const T* in, T* out, float* indices, const int S, const int F,
                                 const int* valid_lengths)
{
    launch_elementwise_strided(n, max_pooling_3d_forward_kernel<T>, in, out, indices, S, F, valid_lengths);
}

// One thread per (sample, feature) writes all its steps: the delta at the
// selected one and zero elsewhere, so no memset has to come first.
template<typename T>
static __global__ void selected_step_3d_backward_kernel(const int n, const T* __restrict__ delta,
                                                        T* __restrict__ in_gradient,
                                                        const float* __restrict__ indices, const int S, const int F)
{
    for (const Index idx : grid_stride(n))
    {
        const int f = idx % F;
        const int b = idx / F;
        const int selected = indices != nullptr ? static_cast<int>(indices[idx]) : 0;
        const T value = delta[idx];
        const T zero = static_cast<T>(0.0f);

        for (int s = 0; s < S; ++s)
            in_gradient[(int64_t(b) * S + s) * F + f] = s == selected ? value : zero;
    }
}

template<typename T>
void selected_step_3d_backward_cuda(const Index n, const T* delta, T* in_gradient, const float* indices,
                                    const int S, const int F)
{
    launch_elementwise_strided(n, selected_step_3d_backward_kernel<T>, delta, in_gradient, indices, S, F);
}

template<typename T>
static __global__ void pooling_3d_valid_mask_kernel(const int BS, const int S, const int F,
                                                    const T* __restrict__ in,
                                                    float* __restrict__ valid_mask,
                                                    float* __restrict__ counts)
{
    const int bs = blockIdx.x * blockDim.x + threadIdx.x;
    if (bs >= BS) return;

    const T* token = in + int64_t(bs) * F;
    const bool valid = !token_is_padding(token, F);

    valid_mask[bs] = valid ? 1.0f : 0.0f;
    if (valid) atomicAdd(&counts[bs / S], 1.0f);
}

// Without exported lengths the valid tokens are found by scanning the input:
// a mask per token and a count per sequence, in the PoolingMask workspace.
template<typename T>
static void scan_valid_tokens(const int B, const int S, const int F, const T* in,
                              float*& valid_mask, float*& counts)
{
    const int BS = checked_int(Index(B) * S);

    float* const scratch = opennn::ensure_workspace<float>(opennn::device::GraphWorkspaceKind::PoolingMask,
                                                           Index(BS) + Index(B));
    valid_mask = scratch;
    counts     = scratch + BS;

    opennn::device::set_zero_async(counts, Index(B) * Index(sizeof(float)), opennn::device::get_compute_stream());

    launch_elementwise(BS, pooling_3d_valid_mask_kernel<T>, S, F, in, valid_mask, counts);
}

// With exported lengths the first length steps of a sequence are averaged and
// the padding after them is not read; otherwise the scanned mask weighs every
// step.
template<typename T>
static __global__ void average_pooling_3d_forward_kernel(const int n, const T* __restrict__ in, T* __restrict__ out,
                                                         const int S, const int F,
                                                         const int* __restrict__ lengths,
                                                         const float* __restrict__ valid_mask,
                                                         const float* __restrict__ counts)
{
    for (const Index idx : grid_stride(n))
    {
        const int f = idx % F;
        const int b = idx / F;
        const int64_t first = int64_t(b) * S;

        float sum = 0.0f;
        float count = 0.0f;

        if (lengths != nullptr)
        {
            const int length = clamped_length(lengths, b, S);
            for (int s = 0; s < length; ++s)
                sum += static_cast<float>(in[(first + s) * F + f]);
            count = static_cast<float>(length);
        }
        else
        {
            for (int s = 0; s < S; ++s)
                sum += valid_mask[first + s] * static_cast<float>(in[(first + s) * F + f]);
            count = counts[b];
        }

        out[idx] = static_cast<T>(count == 0.0f ? 0.0f : sum / count);
    }
}

template<typename T>
void average_pooling_3d_forward_cuda(const Index n, const T* in, T* out, const int S, const int F,
                                     const int* valid_lengths)
{
    if (n == 0) return;

    float* valid_mask = nullptr;
    float* counts     = nullptr;
    if (valid_lengths == nullptr)
        scan_valid_tokens(checked_int(n) / F, S, F, in, valid_mask, counts);

    launch_elementwise_strided(n, average_pooling_3d_forward_kernel<T>, in, out, S, F,
                               valid_lengths, valid_mask, counts);
}

template<typename T>
static __global__ void average_pooling_3d_backward_kernel(const int n, const T* __restrict__ delta, T* __restrict__ in_gradient,
                                                          const int S, const int F,
                                                          const int* __restrict__ lengths,
                                                          const float* __restrict__ valid_mask,
                                                          const float* __restrict__ counts)
{
    for (const Index idx : grid_stride(n))
    {
        const int f = idx % F;
        const int b = idx / F;
        const int64_t first = int64_t(b) * S;

        const int length = clamped_length(lengths, b, S);
        const float count = lengths != nullptr ? static_cast<float>(length) : counts[b];
        const float gradient_val = count > 0.0f
                                 ? static_cast<float>(delta[idx]) / count
                                 : 0.0f;

        for (int s = 0; s < S; ++s)
        {
            const float weight = lengths != nullptr ? (s < length ? 1.0f : 0.0f) : valid_mask[first + s];
            in_gradient[(first + s) * F + f] = static_cast<T>(weight * gradient_val);
        }
    }
}

template<typename T>
void average_pooling_3d_backward_cuda(const Index n, const T* in, const T* delta, T* in_gradient, const int S, const int F,
                                      const int* valid_lengths)
{
    if (n == 0) return;

    float* valid_mask = nullptr;
    float* counts     = nullptr;
    if (valid_lengths == nullptr)
        scan_valid_tokens(checked_int(n) / F, S, F, in, valid_mask, counts);

    launch_elementwise_strided(n, average_pooling_3d_backward_kernel<T>, delta, in_gradient, S, F,
                               valid_lengths, valid_mask, counts);
}

#define INSTANTIATE(T) \
    template void max_pooling_3d_forward_cuda<T>(const Index, const T*, T*, float*, const int, const int, const int*); \
    template void selected_step_3d_backward_cuda<T>(const Index, const T*, T*, const float*, const int, const int); \
    template void average_pooling_3d_forward_cuda<T>(const Index, const T*, T*, const int, const int, const int*); \
    template void average_pooling_3d_backward_cuda<T>(const Index, const T*, const T*, T*, const int, const int, const int*);

OPENNN_INSTANTIATE_FLOAT_BF16(INSTANTIATE)
#undef INSTANTIATE
