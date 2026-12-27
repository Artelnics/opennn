// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include <algorithm>

#include "opennn/core/cuda/kernel_common.cuh"
#include "opennn/core/device_backend.h"
#include "opennn/core/cuda/kernel_tensor.cuh"
#include "opennn/core/cuda/kernel_space_to_depth.cuh"

// One thread waiting on the global timer, which counts nanoseconds whatever
// the clock does, so the hold lasts the same at any SM frequency.
__global__ void hold_stream_kernel(const unsigned long long nanoseconds)
{
    unsigned long long begin = 0;
    unsigned long long now = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(begin));
    do
    {
#if __CUDA_ARCH__ >= 700
        __nanosleep(1000);
#endif
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    } while (now - begin < nanoseconds);
}

void opennn::device::hold_stream(const DeviceStream stream, const unsigned long long nanoseconds)
{
    hold_stream_kernel<<<1, 1, 0, stream>>>(nanoseconds);
}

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

constexpr int bias_grad_lanes = 8;

// bias_grad += the column sums of a rows x features delta, by atomics, so it
// must start zeroed. With RELU the delta is first masked in place where the
// layer's output is not positive: its ReLU backward in the same pass. With
// MASK that test reads the layer's ReLU bitmask instead of its output, one
// byte per eight features rather than sixteen. A block is 32 column vectors
// by bias_grad_lanes row lanes, which add up in shared memory, so each column
// takes one atomic per block.
template<typename T, int VEC, bool RELU, bool MASK = false>
__global__ void bias_grad_kernel(const int rows, const int vectors, const int chunk,
                                 const T* output, const uint8_t* __restrict__ mask,
                                 T* delta, float* __restrict__ bias_grad)
{
    static_assert(!MASK || (RELU && VEC == 8), "a mask byte covers one eight-wide vector");

    __shared__ float lane_sums[bias_grad_lanes][VEC][32];

    const int v = int(blockIdx.x) * 32 + int(threadIdx.x);
    const size_t features = size_t(vectors) * VEC;
    const int first = int(blockIdx.y) * chunk;
    const int last = min(rows, first + chunk);

    float sum[VEC] = {};
    if (v < vectors)
        for (int row = first + int(threadIdx.y); row < last; row += bias_grad_lanes)
        {
            const size_t at = size_t(row) * features + size_t(v) * VEC;
            float d[VEC];
            VecIO<T, VEC>::load_float(delta + at, d);
            if constexpr (MASK)
            {
                const unsigned bits = mask[size_t(row) * vectors + v];
                #pragma unroll
                for (int k = 0; k < VEC; ++k) d[k] = (bits >> k) & 1u ? d[k] : 0.0f;
                VecIO<T, VEC>::store_float(delta + at, d);
            }
            else if constexpr (RELU)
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
    for (int k = 0; k < VEC; ++k) lane_sums[threadIdx.y][k][threadIdx.x] = sum[k];
    __syncthreads();

    if (threadIdx.y != 0 || v >= vectors) return;

    #pragma unroll
    for (int k = 0; k < VEC; ++k)
    {
        float total = 0.0f;
        for (int lane = 0; lane < bias_grad_lanes; ++lane) total += lane_sums[lane][k][threadIdx.x];
        atomicAdd(bias_grad + size_t(v) * VEC + k, total);
    }
}

// 16-byte loads when the rows allow them, and enough row chunks for about four
// blocks per multiprocessor, each lane walking at least eight rows. A fixed
// 256 chunks left a 1024-wide delta at 128 blocks, half their threads idle: a
// third of the bandwidth on a 132-SM H100, where this pass was 20% of a step.
template<typename T, bool RELU, bool MASK = false>
static void launch_bias_grad(const Index rows, const Index features,
                             const T* output, const uint8_t* mask, T* delta, float* bias_grad)
{
    if (rows == 0 || features == 0) return;

    constexpr int WIDE = int(sizeof(uint4) / sizeof(T));
    const bool wide = features % WIDE == 0 && are_aligned<16>(output, delta);
    const int vectors = checked_int(features / (wide ? WIDE : 1));
    const int column_blocks = ceil_div(vectors, 32);
    const int wanted_chunks = std::max(1, 4 * std::max(multiprocessor_count(), 1) / column_blocks);
    const int chunk = std::max(checked_int(ceil_div(rows, Index(wanted_chunks))), 8 * bias_grad_lanes);
    const dim3 grid(column_blocks, checked_int(ceil_div(rows, Index(chunk))));
    const dim3 block(32, bias_grad_lanes);
    const cudaStream_t stream = opennn::device::get_compute_stream();

    if constexpr (MASK)
        OPENNN_CUDA_LAUNCH((bias_grad_kernel<T, WIDE, true, true><<<grid, block, 0, stream>>>(
            checked_int(rows), vectors, chunk, nullptr, mask, delta, bias_grad)));
    else if (wide)
        OPENNN_CUDA_LAUNCH((bias_grad_kernel<T, WIDE, RELU><<<grid, block, 0, stream>>>(
            checked_int(rows), vectors, chunk, output, nullptr, delta, bias_grad)));
    else
        OPENNN_CUDA_LAUNCH((bias_grad_kernel<T, 1, RELU><<<grid, block, 0, stream>>>(
            checked_int(rows), vectors, chunk, output, nullptr, delta, bias_grad)));
}

template<typename T>
void bias_grad_sum_cuda(const Index batch, const Index features, const T* delta, float* bias_grad)
{
    launch_bias_grad<T, false>(batch, features, nullptr, nullptr, const_cast<T*>(delta), bias_grad);
}

template<typename T>
void relu_backward_bias_grad_cuda(const Index rows, const Index features,
                                  const T* output, T* delta, float* bias_grad)
{
    launch_bias_grad<T, true>(rows, features, output, nullptr, delta, bias_grad);
}

template<typename T>
bool relu_mask_backward_bias_grad_cuda(const Index rows, const Index features,
                                       const uint8_t* mask, T* delta, float* bias_grad)
{
    if constexpr (sizeof(T) != 2)
        return false;
    else
    {
        if (features % 8 != 0 || !are_aligned<16>(delta)) return false;
        launch_bias_grad<T, true, true>(rows, features, nullptr, mask, delta, bias_grad);
        return true;
    }
}

// Four sums a thread when every slice starts on a 16-byte boundary.
__global__ void sum_slices_kernel(const int n_vec, const int n, const int slices,
                                  const float* __restrict__ partials, float* __restrict__ out)
{
    const Index first = Index(blockIdx.x) * blockDim.x + threadIdx.x;
    const Index stride = Index(blockDim.x) * gridDim.x;

    for (Index i = first; i < n_vec; i += stride)
    {
        float4 sum = reinterpret_cast<const float4*>(partials)[i];
        for (int s = 1; s < slices; ++s)
        {
            const float4 part = reinterpret_cast<const float4*>(partials + size_t(s) * size_t(n))[i];
            sum.x += part.x; sum.y += part.y; sum.z += part.z; sum.w += part.w;
        }
        reinterpret_cast<float4*>(out)[i] = sum;
    }

    for (Index i = Index(n_vec) * 4 + first; i < n; i += stride)
    {
        float sum = partials[i];
        for (int s = 1; s < slices; ++s) sum += partials[size_t(s) * size_t(n) + size_t(i)];
        out[i] = sum;
    }
}

void sum_slices_cuda(const int slices, const Index n, const float* partials, float* out)
{
    const bool aligned = n % 4 == 0 && is_aligned<16>(partials) && is_aligned<16>(out);
    launch_vec_on<4>(opennn::device::get_compute_stream(), n, aligned, sum_slices_kernel, slices, partials, out);
}

__global__ void zero_floats_kernel(const int n_vec, const int n, float* __restrict__ data)
{
    const Index first = Index(blockIdx.x) * blockDim.x + threadIdx.x;
    const Index stride = Index(blockDim.x) * gridDim.x;
    for (Index i = first; i < n_vec; i += stride) reinterpret_cast<float4*>(data)[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (Index i = Index(n_vec) * 4 + first; i < n; i += stride) data[i] = 0.0f;
}

void zero_floats_cuda(const Index n, float* data)
{
    launch_vec_on<4>(opennn::device::get_compute_stream(), n, is_aligned<16>(data), zero_floats_kernel, data);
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
__global__ void space_to_depth_kernel(const int pixels,
                                      const int height, const int width, const int channels,
                                      const int pad_top, const int pad_left,
                                      const int out_height, const int out_width, const int out_channels,
                                      const T* __restrict__ input,
                                      T* __restrict__ output)
{
    const auto load = [&](const Index input_pixel, const int channel) {
        return element_to_float(input[input_pixel * channels + channel]);
    };

    for (Index pixel = Index(blockIdx.x) * blockDim.x + threadIdx.x; pixel < pixels; pixel += Index(blockDim.x) * gridDim.x)
        write_space_to_depth_pixel(pixel, height, width, channels, pad_top, pad_left,
                                   out_height, out_width, out_channels, load, output);
}

template<typename T>
void space_to_depth_cuda(const Index images, const Index height, const Index width, const int channels,
                         const Index pad_top, const Index pad_left,
                         const Index out_height, const Index out_width, const int out_channels,
                         const T* input, T* output)
{
    checked_host_condition(out_channels % 4 != 0 || out_channels < 4 * channels,
                           "space_to_depth_cuda needs a multiple of four output channels, at least four times the input's.");
    launch_elementwise_strided(images * out_height * out_width, space_to_depth_kernel<T>,
                               checked_int(height), checked_int(width), channels,
                               checked_int(pad_top), checked_int(pad_left),
                               checked_int(out_height), checked_int(out_width), out_channels,
                               input, output);
}

template<typename T>
__global__ void relu_head_finish_kernel(const int rows,
                                        const int tiles,
                                        const int row_stride,
                                        const int tile_stride,
                                        const float* __restrict__ partials,
                                        const void* __restrict__ bias,
                                        const int bias_fp32,
                                        const int activation,
                                        T* __restrict__ output)
{
    const int row = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= rows) return;

    const float* row_partials = partials + size_t(row) * size_t(row_stride);

    float sum = 0.0f;
    for (int tile = 0; tile < tiles; ++tile) sum += row_partials[size_t(tile) * size_t(tile_stride)];

    if (bias) sum += bias_fp32 ? *static_cast<const float*>(bias)
                               : element_to_float(*static_cast<const T*>(bias));

    if (activation != activation_identity) sum = opennn_activation_value(sum, activation);

    element_from_float(sum, output[row]);
}

template<typename T>
void relu_head_finish_cuda(const Index rows, const int tiles, const int row_stride, const int tile_stride,
                           const float* partials, const void* bias, const bool bias_fp32, const int activation,
                           T* output)
{
    launch_elementwise(rows, relu_head_finish_kernel<T>, tiles, row_stride, tile_stride, partials, bias,
                       int(bias_fp32), activation, output);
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

    // Two rows a warp at a time, both rows' loads issued before either is
    // used: the register file holds one block per SM, eight warps, and one
    // row's loads in flight left the pass a third under the bandwidth.
    // Wider layers keep one row: their values would not fit the registers twice.
    constexpr int ROWS = CHUNKS <= 4 ? 2 : 1;
    const int stride = int(gridDim.x) * warps;
    for (int row = int(blockIdx.x) * warps + warp; row < rows; row += ROWS * stride)
    {
        const int rows_here = min(ROWS, (rows - 1 - row) / stride + 1);

        float delta[ROWS];
        float values[ROWS][CHUNKS][VEC];
        #pragma unroll
        for (int r = 0; r < ROWS; ++r)
        {
            if (r == rows_here) break;
            const int current = row + r * stride;
            delta[r] = element_to_float(output_delta[current]);
            const T* input_row = input + size_t(current) * size_t(features);
            #pragma unroll
            for (int chunk = 0; chunk < CHUNKS; ++chunk)
                VecIO<T, VEC>::load_float(input_row + (chunk * 32 + lane) * VEC, values[r][chunk]);
        }

        #pragma unroll
        for (int r = 0; r < ROWS; ++r)
        {
            if (r == rows_here) break;
            const int current = row + r * stride;
            if (lane == 0) bias_gradient += delta[r];
            T* input_delta_row = input_delta ? input_delta + size_t(current) * size_t(features) : nullptr;

            #pragma unroll
            for (int chunk = 0; chunk < CHUNKS; ++chunk)
            {
                float deltas[VEC];
                #pragma unroll
                for (int k = 0; k < VEC; ++k)
                {
                    weight_gradient[chunk][k] += values[r][chunk][k] * delta[r];
                    deltas[k] = (fuse_input_relu && !(values[r][chunk][k] > 0.0f))
                        ? 0.0f
                        : delta[r] * weight[chunk][k];
                    if constexpr (INPUT_BIAS) input_bias[chunk][k] += deltas[k];
                }
                if (input_delta_row)
                    VecIO<T, VEC>::store_float(input_delta_row + (chunk * 32 + lane) * VEC, deltas);
            }
        }
    }

    extern __shared__ float block_sums[];
    store_block_column_sums(weight_gradient, bias_gradient, block_sums, features,
                            weight_gradient_partials, bias_gradient_partials);
    if constexpr (INPUT_BIAS)
        store_block_column_sums(input_bias, 0.0f, block_sums, features,
                                input_bias_partials, nullptr);
}

constexpr int finalize_lanes = 8;

// The partials' column sums: a block per 32 features, whose finalize_lanes
// warps each add every finalize_lanes-th block's row before the first warp adds
// the lanes, in a fixed order. One thread per feature walking every row left
// four blocks on the card, as long as the backward pass itself on an H100.
// Block 0's second warp sums the output's bias.
__global__ void single_output_gradient_finalize_kernel(const int features,
                                                       const int blocks,
                                                       const float* __restrict__ weight_partials,
                                                       const float* __restrict__ bias_partials,
                                                       const float* __restrict__ input_bias_partials,
                                                       float* __restrict__ weight_gradient,
                                                       float* __restrict__ bias_gradient,
                                                       float* __restrict__ input_bias_gradient)
{
    __shared__ float lane_sums[2][finalize_lanes][32];

    const int lane = int(threadIdx.x & 31);
    const int warp = int(threadIdx.x >> 5);
    const int feature = int(blockIdx.x) * 32 + lane;

    float weight_sum = 0.0f;
    float input_sum = 0.0f;
    if (feature < features)
        for (int block = warp; block < blocks; block += finalize_lanes)
        {
            const size_t at = size_t(block) * size_t(features) + size_t(feature);
            weight_sum += weight_partials[at];
            if (input_bias_gradient) input_sum += input_bias_partials[at];
        }
    lane_sums[0][warp][lane] = weight_sum;
    lane_sums[1][warp][lane] = input_sum;
    __syncthreads();

    if (warp == 0 && feature < features)
    {
        float weight_total = 0.0f;
        float input_total = 0.0f;
        for (int w = 0; w < finalize_lanes; ++w)
        {
            weight_total += lane_sums[0][w][lane];
            input_total += lane_sums[1][w][lane];
        }
        weight_gradient[feature] = weight_total;
        if (input_bias_gradient) input_bias_gradient[feature] = input_total;
    }

    if (blockIdx.x == 0 && warp == 1 && bias_gradient)
    {
        float sum = 0.0f;
        for (int block = lane; block < blocks; block += 32) sum += bias_partials[block];
        for (int offset = 16; offset > 0; offset >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, offset);
        if (lane == 0) bias_gradient[0] = sum;
    }
}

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
    if (needed <= 0) return false;

    const bool input_bias = input_bias_gradient && input_delta && fuse_input_relu;
    const cudaStream_t stream = opennn::device::get_compute_stream();
    const size_t shared_bytes = size_t(feature_count + 1) * sizeof(float);

    // One full wave: the blocks the card holds at once, each warp walking its
    // rows. A fixed 240 made two uneven waves on a 132-SM H100, whose register
    // file holds one of these blocks per SM.
    const auto launch = [&]<int CHUNKS>()
    {
        const auto kernel = input_bias ? linear_backward_single_output_kernel<T, CHUNKS, true>
                                       : linear_backward_single_output_kernel<T, CHUNKS, false>;

        static int resident[2] = {0, 0};
        int& per_multiprocessor = resident[input_bias ? 1 : 0];
        if (per_multiprocessor == 0
            && (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_multiprocessor, kernel,
                                                              block_size, shared_bytes) != cudaSuccess
                || per_multiprocessor < 1))
        {
            cudaGetLastError();
            per_multiprocessor = 1;
        }
        const int blocks = std::min(needed, per_multiprocessor * std::max(multiprocessor_count(), 1));

        float* const partials = opennn::ensure_workspace<float>(
            opennn::device::GraphWorkspaceKind::GradientPartials,
            Index(blocks) * ((input_bias ? 2 : 1) * features + 1));
        float* const bias_partials = partials + size_t(blocks) * size_t(feature_count);
        float* const input_bias_partials = bias_partials + blocks;

        OPENNN_CUDA_LAUNCH((kernel<<<blocks, block_size, shared_bytes, stream>>>(
            row_count, feature_count, output_delta, input, weights, input_delta, fuse_input_relu,
            partials, bias_gradient ? bias_partials : nullptr,
            input_bias ? input_bias_partials : nullptr)));

        OPENNN_CUDA_LAUNCH((single_output_gradient_finalize_kernel
                            <<<ceil_div(feature_count, 32), 32 * finalize_lanes, 0, stream>>>(
            feature_count, blocks, partials, bias_partials, input_bias_partials,
            weight_gradient, bias_gradient, input_bias ? input_bias_gradient : nullptr)));
    };

    switch (chunks)
    {
    case 1: launch.template operator()<1>(); break;
    case 2: launch.template operator()<2>(); break;
    case 4: launch.template operator()<4>(); break;
    case 8: launch.template operator()<8>(); break;
    default: return false;
    }

    return true;
}

#define INSTANTIATE(T) \
    template void transpose_2d_cuda<T>(const Index, const Index, const T*, T*); \
    template void bias_grad_sum_cuda<T>(const Index, const Index, const T*, float*); \
    template void relu_backward_bias_grad_cuda<T>(const Index, const Index, const T*, T*, float*); \
    template bool relu_mask_backward_bias_grad_cuda<T>(const Index, const Index, const uint8_t*, T*, float*); \
    template void linear_forward_single_output_cuda<T>(const Index, const Index, \
                                                       const T*, const T*, const T*, const int, T*); \
    template void pad_channels_cuda<T>(const Index, const int, const int, const T*, T*); \
    template void space_to_depth_cuda<T>(const Index, const Index, const Index, const int, \
                                         const Index, const Index, const Index, const Index, const int, \
                                         const T*, T*); \
    template void relu_head_finish_cuda<T>(const Index, const int, const int, const int, const float*, \
                                           const void*, const bool, const int, T*); \
    template bool linear_backward_single_output_cuda<T>(const Index, const Index, \
                                                        const T*, const T*, const T*, T*, bool, \
                                                        float*, float*, float*);

OPENNN_INSTANTIATE_FLOAT_BF16(INSTANTIATE)
#undef INSTANTIATE

template void transpose_2d_cuda<int8_t>(const Index, const Index, const int8_t*, int8_t*);
