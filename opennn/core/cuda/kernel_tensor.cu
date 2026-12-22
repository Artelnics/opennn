// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/core/cuda/kernel_common.cuh"
#include "opennn/core/device_backend.h"
#include "opennn/core/cuda/kernel_tensor.cuh"

template<typename T>
__global__ void transpose_2d_kernel(const int total,
                                    const int rows,
                                    const int cols,
                                    const T* __restrict__ src,
                                    T* __restrict__ dst)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int r = idx / cols;
    const int c = idx - r * cols;
    dst[c * rows + r] = src[r * cols + c];
}

template<typename T>
void transpose_2d_cuda(const Index rows,
                       const Index cols,
                       const T* src,
                       T* dst)
{
    launch_elementwise(rows * cols, transpose_2d_kernel<T>, checked_int(rows), checked_int(cols), src, dst);
}

// bias_grad += the column sums of a rows x features delta, by atomics, so it
// must start zeroed. With RELU the delta is first masked in place where the
// layer's output is not positive: its ReLU backward in the same pass.
template<typename T, int VEC, bool RELU>
__global__ void bias_grad_kernel(const int rows, const int vectors, const int chunk,
                                 const T* output, T* delta, float* __restrict__ bias_grad)
{
    const int v = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (v >= vectors) return;

    const size_t features = size_t(vectors) * VEC;
    const int first = int(blockIdx.y) * chunk;
    const int last = min(rows, first + chunk);

    float sum[VEC] = {};
    for (int row = first; row < last; ++row)
    {
        const size_t at = size_t(row) * features + size_t(v) * VEC;
        float d[VEC];
        VecIO<T, VEC>::load_float(delta + at, d);
        if constexpr (RELU)
        {
            float y[VEC];
            VecIO<T, VEC>::load_float(output + at, y);
            #pragma unroll
            for (int k = 0; k < VEC; ++k) d[k] = y[k] > 0.0f ? d[k] : 0.0f;
            VecIO<T, VEC>::store_float(delta + at, d);
        }
        #pragma unroll
        for (int k = 0; k < VEC; ++k) sum[k] += d[k];
    }

    #pragma unroll
    for (int k = 0; k < VEC; ++k) atomicAdd(bias_grad + size_t(v) * VEC + k, sum[k]);
}

// 16-byte loads when the rows allow them; enough row chunks per column block
// to fill the GPU, at least 64 rows each.
template<typename T, bool RELU>
static void launch_bias_grad(const Index rows, const Index features,
                             const T* output, T* delta, float* bias_grad)
{
    if (rows == 0 || features == 0) return;

    constexpr int WIDE = int(sizeof(uint4) / sizeof(T));
    const bool wide = features % WIDE == 0 && are_aligned<16>(output, delta);
    const int vectors = checked_int(features / (wide ? WIDE : 1));
    const int column_blocks = ceil_div(vectors, block_size);
    const int desired_chunks = column_blocks < 256 ? 256 / column_blocks : 1;
    int chunk = checked_int(ceil_div(rows, Index(desired_chunks)));
    if (chunk < 64) chunk = 64;
    const dim3 grid(column_blocks, checked_int(ceil_div(rows, Index(chunk))));
    const cudaStream_t stream = opennn::device::get_compute_stream();

    if (wide)
        OPENNN_CUDA_LAUNCH((bias_grad_kernel<T, WIDE, RELU><<<grid, block_size, 0, stream>>>(
            checked_int(rows), vectors, chunk, output, delta, bias_grad)));
    else
        OPENNN_CUDA_LAUNCH((bias_grad_kernel<T, 1, RELU><<<grid, block_size, 0, stream>>>(
            checked_int(rows), vectors, chunk, output, delta, bias_grad)));
}

template<typename T>
void bias_grad_sum_cuda(const Index batch, const Index features, const T* delta, float* bias_grad)
{
    launch_bias_grad<T, false>(batch, features, nullptr, const_cast<T*>(delta), bias_grad);
}

template<typename T>
void relu_backward_bias_grad_cuda(const Index rows, const Index features,
                                  const T* output, T* delta, float* bias_grad)
{
    launch_bias_grad<T, true>(rows, features, output, delta, bias_grad);
}

template<typename T>
__global__ void linear_forward_single_output_kernel(const int rows,
                                                    const int features,
                                                    const T* __restrict__ input,
                                                    const T* __restrict__ weights,
                                                    const T* __restrict__ bias,
                                                    const int activation,
                                                    T* __restrict__ output)
{
    constexpr int VEC = int(sizeof(uint4) / sizeof(T));

    const int row = int((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    if (row >= rows) return;

    const int lane = int(threadIdx.x & 31);
    const T* row_data = input + size_t(row) * size_t(features);

    float sum = 0.0f;
    for (int base = lane * VEC; base < features; base += 32 * VEC)
    {
        float a[VEC];
        float w[VEC];
        VecIO<T, VEC>::load_float(row_data + base, a);
        VecIO<T, VEC>::load_float(weights + base, w);

        #pragma unroll
        for (int k = 0; k < VEC; ++k) sum += a[k] * w[k];
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xffffffffu, sum, offset);

    if (lane != 0) return;

    if (bias) sum += element_to_float(bias[0]);

    if (activation != activation_identity) sum = opennn_activation_value(sum, activation);

    element_from_float(sum, output[row]);
}

template<typename T>
void linear_forward_single_output_cuda(const Index rows,
                                       const Index features,
                                       const T* input,
                                       const T* weights,
                                       const T* bias,
                                       const int activation,
                                       T* output)
{
    launch_warp_rows(nullptr, rows, linear_forward_single_output_kernel<T>,
                     checked_int(features), input, weights, bias, activation, output);
}

template<typename T>
__global__ void pad_channels_kernel(const int n,
                                    const int channels,
                                    const int padded,
                                    const T* __restrict__ input,
                                    T* __restrict__ output)
{
    const int index = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (index >= n) return;

    const int row = index / padded;
    const int channel = index - row * padded;

    if (channel < channels) output[index] = input[size_t(row) * size_t(channels) + size_t(channel)];
    else element_from_float(0.0f, output[index]);
}

template<typename T>
void pad_channels_cuda(const Index rows, const int channels, const int padded,
                       const T* input, T* output)
{
    launch_elementwise(rows * padded, pad_channels_kernel<T>, channels, padded, input, output);
}

template<typename T>
__global__ void relu_head_finish_kernel(const int rows,
                                        const int tiles,
                                        const float* __restrict__ partials,
                                        const void* __restrict__ bias,
                                        const int bias_fp32,
                                        const int activation,
                                        T* __restrict__ output)
{
    const int row = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= rows) return;

    const float* row_partials = partials + size_t(row) * size_t(tiles);

    float sum = 0.0f;
    for (int tile = 0; tile < tiles; ++tile) sum += row_partials[tile];

    if (bias) sum += bias_fp32 ? *static_cast<const float*>(bias)
                               : element_to_float(*static_cast<const T*>(bias));

    if (activation != activation_identity) sum = opennn_activation_value(sum, activation);

    element_from_float(sum, output[row]);
}

template<typename T>
void relu_head_finish_cuda(const Index rows, const int tiles, const float* partials,
                           const void* bias, const bool bias_fp32, const int activation, T* output)
{
    launch_elementwise(rows, relu_head_finish_kernel<T>, tiles, partials, bias, int(bias_fp32),
                       activation, output);
}

// The block's column sums, one warp at a time into shared memory so the order
// is fixed, written as the block's row of partials. Lane 0's lane_sum goes to
// lane_partials, when given.
template<int CHUNKS, int VEC>
__device__ void store_block_column_sums(const float (&sums)[CHUNKS][VEC],
                                        const float lane_sum,
                                        float* block_sums,
                                        const int features,
                                        float* partials,
                                        float* lane_partials)
{
    const int lane  = int(threadIdx.x & 31);
    const int warp  = int(threadIdx.x >> 5);
    const int warps = int(blockDim.x >> 5);

    __syncthreads();
    for (int i = int(threadIdx.x); i <= features; i += int(blockDim.x)) block_sums[i] = 0.0f;
    __syncthreads();

    for (int owner = 0; owner < warps; ++owner)
    {
        if (owner == warp)
        {
            #pragma unroll
            for (int chunk = 0; chunk < CHUNKS; ++chunk)
            {
                #pragma unroll
                for (int k = 0; k < VEC; ++k) block_sums[(chunk * 32 + lane) * VEC + k] += sums[chunk][k];
            }
            if (lane == 0) block_sums[features] += lane_sum;
        }
        __syncthreads();
    }

    partials += size_t(blockIdx.x) * size_t(features);
    for (int i = int(threadIdx.x); i < features; i += int(blockDim.x)) partials[i] = block_sums[i];
    if (threadIdx.x == 0 && lane_partials) lane_partials[blockIdx.x] = block_sums[features];
}

template<typename T, int CHUNKS, bool INPUT_BIAS>
__global__ void linear_backward_single_output_kernel(const int rows,
                                                     const int features,
                                                     const T* __restrict__ output_delta,
                                                     const T* __restrict__ input,
                                                     const T* __restrict__ weights,
                                                     T* __restrict__ input_delta,
                                                     const bool fuse_input_relu,
                                                     float* __restrict__ weight_gradient_partials,
                                                     float* __restrict__ bias_gradient_partials,
                                                     float* __restrict__ input_bias_partials)
{
    constexpr int VEC = int(sizeof(uint4) / sizeof(T));

    const int lane  = int(threadIdx.x & 31);
    const int warp  = int(threadIdx.x >> 5);
    const int warps = int(blockDim.x >> 5);

    // INPUT_BIAS also sums the input delta's columns: the bias gradient of
    // the ReLU layer feeding this one, which then skips its own reduction.
    float weight[CHUNKS][VEC];
    float weight_gradient[CHUNKS][VEC];
    float input_bias[INPUT_BIAS ? CHUNKS : 1][VEC];
    #pragma unroll
    for (int chunk = 0; chunk < CHUNKS; ++chunk)
    {
        VecIO<T, VEC>::load_float(weights + (chunk * 32 + lane) * VEC, weight[chunk]);
        #pragma unroll
        for (int k = 0; k < VEC; ++k)
        {
            weight_gradient[chunk][k] = 0.0f;
            if constexpr (INPUT_BIAS) input_bias[chunk][k] = 0.0f;
        }
    }
    float bias_gradient = 0.0f;

    for (int row = int(blockIdx.x) * warps + warp; row < rows; row += int(gridDim.x) * warps)
    {
        const float delta = element_to_float(output_delta[row]);
        if (lane == 0) bias_gradient += delta;

        const T* input_row = input + size_t(row) * size_t(features);
        T* input_delta_row = input_delta ? input_delta + size_t(row) * size_t(features) : nullptr;

        #pragma unroll
        for (int chunk = 0; chunk < CHUNKS; ++chunk)
        {
            const int base = (chunk * 32 + lane) * VEC;
            float values[VEC];
            VecIO<T, VEC>::load_float(input_row + base, values);

            float deltas[VEC];
            #pragma unroll
            for (int k = 0; k < VEC; ++k)
            {
                weight_gradient[chunk][k] += values[k] * delta;
                deltas[k] = (fuse_input_relu && !(values[k] > 0.0f))
                    ? 0.0f
                    : delta * weight[chunk][k];
                if constexpr (INPUT_BIAS) input_bias[chunk][k] += deltas[k];
            }
            if (input_delta_row) VecIO<T, VEC>::store_float(input_delta_row + base, deltas);
        }
    }

    extern __shared__ float block_sums[];
    store_block_column_sums(weight_gradient, bias_gradient, block_sums, features,
                            weight_gradient_partials, bias_gradient_partials);
    if constexpr (INPUT_BIAS)
        store_block_column_sums(input_bias, 0.0f, block_sums, features,
                                input_bias_partials, nullptr);
}

__global__ void single_output_gradient_finalize_kernel(const int features,
                                                       const int blocks,
                                                       const float* __restrict__ weight_partials,
                                                       const float* __restrict__ bias_partials,
                                                       const float* __restrict__ input_bias_partials,
                                                       float* __restrict__ weight_gradient,
                                                       float* __restrict__ bias_gradient,
                                                       float* __restrict__ input_bias_gradient)
{
    const int feature = int(blockIdx.x * blockDim.x + threadIdx.x);

    if (feature < features)
    {
        float sum = 0.0f;
        for (int block = 0; block < blocks; ++block)
            sum += weight_partials[size_t(block) * size_t(features) + feature];
        weight_gradient[feature] = sum;

        if (input_bias_gradient)
        {
            float input_sum = 0.0f;
            for (int block = 0; block < blocks; ++block)
                input_sum += input_bias_partials[size_t(block) * size_t(features) + feature];
            input_bias_gradient[feature] = input_sum;
        }
    }

    if (feature == 0 && bias_gradient)
    {
        float sum = 0.0f;
        for (int block = 0; block < blocks; ++block) sum += bias_partials[block];
        bias_gradient[0] = sum;
    }
}

static constexpr int single_output_maximum_blocks = 240;

template<typename T>
bool linear_backward_single_output_cuda(const Index rows,
                                        const Index features,
                                        const T* output_delta,
                                        const T* input,
                                        const T* weights,
                                        T* input_delta,
                                        bool fuse_input_relu,
                                        float* weight_gradient,
                                        float* bias_gradient,
                                        float* input_bias_gradient)
{
    constexpr int VEC = int(sizeof(uint4) / sizeof(T));
    constexpr int block_size = 256;
    constexpr int warps = block_size / 32;

    const int feature_count = checked_int(features);
    const int chunks = feature_count / (32 * VEC);
    if (chunks * 32 * VEC != feature_count) return false;

    const int row_count = checked_int(rows);
    const int needed = (row_count + warps - 1) / warps;
    const int blocks = needed < single_output_maximum_blocks ? needed : single_output_maximum_blocks;
    if (blocks <= 0) return false;

    const bool input_bias = input_bias_gradient && input_delta && fuse_input_relu;
    float* const partials = opennn::ensure_workspace<float>(
        opennn::device::GraphWorkspaceKind::GradientPartials,
        Index(blocks) * ((input_bias ? 2 : 1) * features + 1));
    float* const bias_partials = partials + size_t(blocks) * size_t(feature_count);
    float* const input_bias_partials = bias_partials + blocks;

    const cudaStream_t stream = opennn::device::get_compute_stream();
    const size_t shared_bytes = size_t(feature_count + 1) * sizeof(float);

    const auto launch = [&]<int CHUNKS>()
    {
        const auto kernel = input_bias ? linear_backward_single_output_kernel<T, CHUNKS, true>
                                       : linear_backward_single_output_kernel<T, CHUNKS, false>;
        OPENNN_CUDA_LAUNCH((kernel<<<blocks, block_size, shared_bytes, stream>>>(
            row_count, feature_count, output_delta, input, weights, input_delta, fuse_input_relu,
            partials, bias_gradient ? bias_partials : nullptr,
            input_bias ? input_bias_partials : nullptr)));
    };

    switch (chunks)
    {
    case 1: launch.template operator()<1>(); break;
    case 2: launch.template operator()<2>(); break;
    case 4: launch.template operator()<4>(); break;
    case 8: launch.template operator()<8>(); break;
    default: return false;
    }

    launch_elementwise_on(stream, feature_count, single_output_gradient_finalize_kernel,
                          blocks, partials, bias_partials, input_bias_partials,
                          weight_gradient, bias_gradient, input_bias ? input_bias_gradient : nullptr);
    return true;
}

#define INSTANTIATE(T) \
    template void transpose_2d_cuda<T>(const Index, const Index, const T*, T*); \
    template void bias_grad_sum_cuda<T>(const Index, const Index, const T*, float*); \
    template void relu_backward_bias_grad_cuda<T>(const Index, const Index, const T*, T*, float*); \
    template void linear_forward_single_output_cuda<T>(const Index, const Index, \
                                                       const T*, const T*, const T*, const int, T*); \
    template void pad_channels_cuda<T>(const Index, const int, const int, const T*, T*); \
    template void relu_head_finish_cuda<T>(const Index, const int, const float*, const void*, \
                                           const bool, const int, T*); \
    template bool linear_backward_single_output_cuda<T>(const Index, const Index, \
                                                        const T*, const T*, const T*, T*, bool, \
                                                        float*, float*, float*);

OPENNN_INSTANTIATE_FLOAT_BF16(INSTANTIATE)
#undef INSTANTIATE

template void transpose_2d_cuda<int8_t>(const Index, const Index, const int8_t*, int8_t*);
