// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/core/cuda/kernel_common.cuh"
#include "opennn/network/layers/kernel_recurrent.cuh"

// The derivative of the four recurrent activations, from their output h.
__device__ static __forceinline__ float rnn_derivative_from_output(float h, int activation)
{
    using enum opennn::ActivationFunction;
    const auto function = opennn::ActivationFunction(activation);
    if (function == Sigmoid) return opennn::sigmoid_gradient(h, 1.0f);
    if (function == Tanh)    return opennn::tanh_gradient(h, 1.0f);
    if (function == ReLU)    return opennn::relu_gradient(h, 1.0f);
    return 1.0f;
}

struct RnnCopyParams
{
    RnnCopySpec specs[RNN_COPY_MAX_REGIONS];
    int count;
};

__global__ void rnn_copy_regions_kernel(const RnnCopyParams params)
{
    const int region = blockIdx.y;
    if (region >= params.count) return;

    const RnnCopySpec spec = params.specs[region];
    const int total = spec.rows * spec.cols;

    for (int idx = blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += gridDim.x * blockDim.x)
    {
        const int r = idx / spec.cols;
        const int c = idx - r * spec.cols;
        const int src_index = r * spec.src_stride + c;
        const int dst_index = c * spec.dst_stride + r;

        const float value = spec.src_bf16
            ? __bfloat162float(static_cast<const __nv_bfloat16*>(spec.src)[src_index])
            : static_cast<const float*>(spec.src)[src_index];
        if (spec.dst_bf16)
            static_cast<__nv_bfloat16*>(spec.dst)[dst_index] = __float2bfloat16(value);
        else
            static_cast<float*>(spec.dst)[dst_index] = value;
    }
}

// Batch-major [batch, time, features] to time-major [time, batch, padded]
// with zero padding, iterated in source order; and back, cropping the
// padding, iterated in destination order. Equal features and padded features
// make them plain transposes.
template<typename T, bool Crop>
__global__ void transpose_padded_batch_time_kernel(
    const Index n, const int batch, const int time_steps,
    const int features, const int padded_features,
    const T* __restrict__ src, T* __restrict__ dst)
{
    for (const Index idx : grid_stride(n))
    {
        if constexpr (!Crop)
        {
            const int f = int(idx % padded_features);
            const Index outer = idx / padded_features;
            const int t = int(outer % time_steps);
            const int b = int(outer / time_steps);
            dst[(Index(t) * batch + b) * padded_features + f] =
                f < features ? src[(Index(b) * time_steps + t) * features + f]
                             : T(0);
        }
        else
        {
            const int f = int(idx % features);
            const Index outer = idx / features;
            const int t = int(outer % time_steps);
            const int b = int(outer / time_steps);
            dst[idx] = src[(Index(t) * batch + b) * padded_features + f];
        }
    }
}

template<typename T>
void batch_time_to_time_batch_padded_cuda(
    const Index batch, const Index time_steps, const Index features,
    const Index padded_features, const T* src, T* dst)
{
    launch_elementwise(batch * time_steps * padded_features,
                       transpose_padded_batch_time_kernel<T, false>,
                       checked_int(batch), checked_int(time_steps),
                       checked_int(features), checked_int(padded_features), src, dst);
}

template<typename T>
void time_batch_to_batch_time_cropped_cuda(
    const Index batch, const Index time_steps, const Index features,
    const Index padded_features, const T* src, T* dst)
{
    launch_elementwise(batch * time_steps * features,
                       transpose_padded_batch_time_kernel<T, true>,
                       checked_int(batch), checked_int(time_steps),
                       checked_int(features), checked_int(padded_features), src, dst);
}

void rnn_copy_regions_cuda(const RnnCopySpec* specs, int count)
{
    if (count <= 0) return;

    checked_host_condition(count > RNN_COPY_MAX_REGIONS,
                           "rnn_copy_regions_cuda: more regions than the launch can carry.");

    RnnCopyParams params;
    int max_total = 0;
    for (int i = 0; i < count; ++i)
    {
        params.specs[i] = specs[i];
        max_total = max(max_total, specs[i].rows * specs[i].cols);
    }
    params.count = count;

    const dim3 grid(grid_size_for(max_total), count);
    OPENNN_CUDA_LAUNCH(rnn_copy_regions_kernel<<<grid, block_size, 0,
                                                 opennn::device::get_compute_stream()>>>(params));
}

template<typename T>
static __global__ void rnn_forward_step_kernel(const int time_steps,
                                               const int t,
                                               const int in_features,
                                               const int out_features,
                                               const T* __restrict__ input,
                                               const T* __restrict__ W_in,
                                               const T* __restrict__ W_rec,
                                               const T* __restrict__ bias,
                                               T* hidden,
                                               T* __restrict__ last,
                                               const int activation)
{
    extern __shared__ float smem[];
    float* sX = smem;
    float* sH = smem + in_features;

    const Index b = blockIdx.x;
    const int j = threadIdx.x;
    const Index row = b * time_steps + t;

    for (int i = j; i < in_features; i += blockDim.x)
        sX[i] = static_cast<float>(input[row * in_features + i]);

    if (t > 0)
        for (int k = j; k < out_features; k += blockDim.x)
            sH[k] = static_cast<float>(hidden[(row - 1) * out_features + k]);

    __syncthreads();

    float z = static_cast<float>(bias[j]);

    for (int i = 0; i < in_features; ++i)
        z += sX[i] * static_cast<float>(W_in[i * out_features + j]);

    if (t > 0)
        for (int k = 0; k < out_features; ++k)
            z += sH[k] * static_cast<float>(W_rec[k * out_features + j]);

    const T h = static_cast<T>(opennn_activation_value(z, activation));

    hidden[row * out_features + j] = h;
    if (last) last[b * out_features + j] = h;
}

template<typename T>
void rnn_forward_step_cuda(const Index batch,
                           const Index time_steps,
                           const Index t,
                           const Index in_features,
                           const Index out_features,
                           const T* input,
                           const T* W_in,
                           const T* W_rec,
                           const T* bias,
                           T* hidden,
                           T* last,
                           const int activation)
{
    if (batch == 0 || out_features == 0) return;

    const int threads    = checked_int(out_features);
    const int grid_size  = checked_int(batch);
    checked_host_condition(threads > 1024,
                           "rnn_forward_step_cuda: out_features exceeds CUDA max threads per block.");
    const Index shmem_floats = in_features + (t > 0 ? out_features : Index(0));
    const size_t shmem_bytes = static_cast<size_t>(shmem_floats) * sizeof(float);

    OPENNN_CUDA_LAUNCH(rnn_forward_step_kernel<T><<<grid_size, threads, shmem_bytes,
                                       opennn::device::get_compute_stream()>>>(
        checked_int(time_steps), checked_int(t),
        checked_int(in_features), checked_int(out_features),
        input, W_in, W_rec, bias, hidden, last, activation));
}

template<typename T>
static __global__ void rnn_backward_step_kernel(const int n,
                                                const int time_steps,
                                                const int t,
                                                const int features,
                                                const T* __restrict__ output_delta,
                                                const int sequence_output_delta,
                                                const T* __restrict__ hidden,
                                                T* __restrict__ delta,
                                                const int activation)
{
    for (const Index idx : grid_stride(n))
    {
        const Index b = idx / features;
        const Index at = (b * time_steps + t) * features + (idx - b * features);

        float dh = t < time_steps - 1 ? static_cast<float>(delta[at]) : 0.0f;

        if (sequence_output_delta)       dh += static_cast<float>(output_delta[at]);
        else if (t == time_steps - 1)    dh += static_cast<float>(output_delta[idx]);

        delta[at] = static_cast<T>(dh * rnn_derivative_from_output(static_cast<float>(hidden[at]), activation));
    }
}

template<typename T>
void rnn_backward_step_cuda(const Index batch,
                            const Index time_steps,
                            const Index t,
                            const Index features,
                            const T* output_delta,
                            bool sequence_output_delta,
                            const T* hidden,
                            T* delta,
                            const int activation)
{
    launch_elementwise(batch * features, rnn_backward_step_kernel<T>,
                       checked_int(time_steps), checked_int(t), checked_int(features),
                       output_delta, int(sequence_output_delta), hidden, delta, activation);
}

#define INSTANTIATE(T) \
    template void batch_time_to_time_batch_padded_cuda<T>(const Index, const Index, const Index, const Index, const T*, T*); \
    template void time_batch_to_batch_time_cropped_cuda<T>(const Index, const Index, const Index, const Index, const T*, T*); \
    template void rnn_forward_step_cuda<T>(const Index, const Index, const Index, const Index, const Index, const T*, const T*, const T*, const T*, T*, T*, const int); \
    template void rnn_backward_step_cuda<T>(const Index, const Index, const Index, const Index, const T*, bool, const T*, T*, const int);

OPENNN_INSTANTIATE_FLOAT_BF16(INSTANTIATE)
#undef INSTANTIATE
