// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/core/cuda/kernel_common.cuh"
#include "opennn/network/layers/kernel_embedding.cuh"

// The kernels give each thread VEC consecutive features of one row. The
// element count is checked to fit an int, so every index into the ids, the
// deltas, the outputs and the positional table does too; table rows are
// addressed in size_t because the table can be larger than a batch.

// VEC consecutive values as floats, through accesses of at most 16 bytes, so
// operands of different element widths share the vector width of a row.
template<int VEC, typename T>
static __device__ __forceinline__ void load_floats(const T* source, float* values)
{
    constexpr int chunk = VEC < vec16<T> ? VEC : vec16<T>;
    #pragma unroll
    for (int c = 0; c < VEC; c += chunk)
    {
        T raw[chunk];
        VecIO<T, chunk>::load(source + c, raw);
        #pragma unroll
        for (int k = 0; k < chunk; ++k) values[c + k] = static_cast<float>(raw[k]);
    }
}

template<int VEC, typename T>
static __device__ __forceinline__ void store_floats(T* destination, const float* values)
{
    constexpr int chunk = VEC < vec16<T> ? VEC : vec16<T>;
    #pragma unroll
    for (int c = 0; c < VEC; c += chunk)
    {
        T raw[chunk];
        #pragma unroll
        for (int k = 0; k < chunk; ++k) raw[k] = static_cast<T>(values[c + k]);
        VecIO<T, chunk>::store(destination + c, raw);
    }
}

// INT8 weights carry one scale per row; the other weight types ignore weight_scales.
template<int VEC, typename TW, typename T>
__global__ void embedding_forward_kernel(const int groups, const float* __restrict__ inputs, const TW* __restrict__ weights, const float* __restrict__ weight_scales, const float* __restrict__ positional_encoding, T* __restrict__ outputs, const int sequence_length, const int embedding_dimension, const int vocabulary_size, const float scale)
{
    const int groups_per_token = embedding_dimension / VEC;

    for (const Index g : grid_stride(groups))
    {
        const int group = int(g);
        const int token_index = group / groups_per_token;
        const int dim_index = (group - token_index * groups_per_token) * VEC;
        const int token_id = static_cast<int>(inputs[token_index]);

        float values[VEC] = {};

        if (token_id > 0 && token_id < vocabulary_size)
        {
            float row_scale = scale;
            if constexpr (std::is_same_v<TW, int8_t>) row_scale *= weight_scales[token_id];

            load_floats<VEC>(weights + size_t(token_id) * embedding_dimension + dim_index, values);
            #pragma unroll
            for (int k = 0; k < VEC; ++k) values[k] = row_scale * values[k];

            if (positional_encoding != nullptr)
            {
                float positional[VEC];
                load_floats<VEC>(positional_encoding + (token_index % sequence_length) * embedding_dimension + dim_index,
                                 positional);
                #pragma unroll
                for (int k = 0; k < VEC; ++k) values[k] += positional[k];
            }
        }

        store_floats<VEC>(outputs + group * VEC, values);
    }
}

template<typename TW, typename T>
void embedding_forward_cuda(const Index n, const float* inputs, const TW* weights, const float* weight_scales, const float* positional_encoding, T* outputs, const int sequence_length, const int embedding_dimension, const int vocabulary_size, const float scale)
{
    constexpr int VEC = vec16<T>;
    const int total = checked_int(n);
    const bool vectorised = embedding_dimension % VEC == 0
                         && are_aligned<16>(weights, positional_encoding, outputs);
    const auto kernel = vectorised ? embedding_forward_kernel<VEC, TW, T> : embedding_forward_kernel<1, TW, T>;
    launch_elementwise_strided(vectorised ? total / VEC : total, kernel, inputs, weights, weight_scales, positional_encoding, outputs,
                               sequence_length, embedding_dimension, vocabulary_size, scale);
}

template<int VEC, typename T>
__global__ void embedding_backward_kernel(const int groups, const float* __restrict__ inputs, const T* __restrict__ output_deltas, float* __restrict__ weight_gradients, const int embedding_dimension, const int vocabulary_size, const float scale)
{
    const int groups_per_token = embedding_dimension / VEC;

    for (const Index g : grid_stride(groups))
    {
        const int group = int(g);
        const int token_index = group / groups_per_token;
        const int token_id = static_cast<int>(inputs[token_index]);

        if (token_id <= 0 || token_id >= vocabulary_size) continue;

        const int dim_index = (group - token_index * groups_per_token) * VEC;
        float deltas[VEC];
        load_floats<VEC>(output_deltas + group * VEC, deltas);

        float* gradient = weight_gradients + size_t(token_id) * embedding_dimension + dim_index;
        #pragma unroll
        for (int k = 0; k < VEC; ++k) atomicAdd(gradient + k, scale * deltas[k]);
    }
}

// One thread per VEC features of a position. It walks the batch, scattering
// each token's delta like the kernel above, and writes the position's sum
// once, so the positional gradient needs neither atomics nor clearing.
template<int VEC, typename T>
static __global__ void embedding_backward_positional_kernel(const int groups, const float* __restrict__ inputs, const T* __restrict__ output_deltas, float* __restrict__ weight_gradients, float* __restrict__ positional_gradients, const int batch_size, const int sequence_length, const int embedding_dimension, const int vocabulary_size, const float scale)
{
    const int groups_per_token = embedding_dimension / VEC;

    for (const Index g : grid_stride(groups))
    {
        const int group = int(g);
        const int position = group / groups_per_token;
        const int dim_index = (group - position * groups_per_token) * VEC;

        float positional[VEC] = {};

        for (int sample = 0; sample < batch_size; ++sample)
        {
            const int token_index = sample * sequence_length + position;
            const int token_id = static_cast<int>(inputs[token_index]);

            if (token_id <= 0 || token_id >= vocabulary_size) continue;

            float deltas[VEC];
            load_floats<VEC>(output_deltas + token_index * embedding_dimension + dim_index, deltas);

            float* gradient = weight_gradients + size_t(token_id) * embedding_dimension + dim_index;
            #pragma unroll
            for (int k = 0; k < VEC; ++k)
            {
                atomicAdd(gradient + k, scale * deltas[k]);
                positional[k] += deltas[k];
            }
        }

        store_floats<VEC>(positional_gradients + group * VEC, positional);
    }
}

template<typename T>
void embedding_backward_cuda(const Index n, const float* inputs, const T* output_deltas, float* weight_gradients, float* positional_gradients, const int sequence_length, const int embedding_dimension, const int vocabulary_size, const float scale)
{
    constexpr int VEC = vec16<T>;
    const int total = checked_int(n);
    const bool vectorised = embedding_dimension % VEC == 0
                         && are_aligned<16>(output_deltas, positional_gradients);
    const int vec = vectorised ? VEC : 1;

    if (positional_gradients == nullptr)
    {
        const auto kernel = vectorised ? embedding_backward_kernel<VEC, T> : embedding_backward_kernel<1, T>;
        launch_elementwise(total / vec, kernel, inputs, output_deltas, weight_gradients,
                           embedding_dimension, vocabulary_size, scale);
        return;
    }

    const Index position_features = Index(sequence_length) * embedding_dimension;
    if (position_features == 0) return;

    const auto kernel = vectorised ? embedding_backward_positional_kernel<VEC, T>
                                   : embedding_backward_positional_kernel<1, T>;
    launch_elementwise(position_features / vec, kernel, inputs, output_deltas, weight_gradients, positional_gradients,
                       int(total / position_features), sequence_length, embedding_dimension, vocabulary_size, scale);
}

// One warp per sequence: its length is one past the last id inside the table,
// the prefix that attention and pooling read.
__global__ void token_valid_lengths_kernel(const int batch_size, const int sequence_length, const int vocabulary_size,
                                           const float* __restrict__ token_ids, int* __restrict__ lengths)
{
    const int sample = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (sample >= batch_size) return;

    const float* row = token_ids + Index(sample) * sequence_length;
    int length = 0;
    for (int s = lane; s < sequence_length; s += 32)
    {
        const int token_id = static_cast<int>(row[s]);
        if (token_id > 0 && token_id < vocabulary_size) length = s + 1;
    }

    for (int offset = 16; offset > 0; offset >>= 1)
        length = max(length, __shfl_xor_sync(0xffffffffu, length, offset));

    if (lane == 0) lengths[sample] = length;
}

void token_valid_lengths_cuda(const Index batch_size, const Index sequence_length, const Index vocabulary_size,
                              const float* token_ids, int* lengths, cudaStream_t stream)
{
    launch_warp_rows(stream, batch_size, token_valid_lengths_kernel,
                     checked_int(sequence_length), checked_int(vocabulary_size), token_ids, lengths);
}

#define INSTANTIATE(T) \
    template void embedding_backward_cuda<T>(const Index, const float*, const T*, float*, float*, const int, const int, const int, const float);

OPENNN_INSTANTIATE_FLOAT_BF16(INSTANTIATE)
#undef INSTANTIATE

#define INSTANTIATE(TIn, TOut) \
    template void embedding_forward_cuda<TIn, TOut>(const Index, const float*, const TIn*, const float*, const float*, TOut*, const int, const int, const int, const float);

OPENNN_INSTANTIATE_FLOAT_BF16_2(INSTANTIATE)
INSTANTIATE(int8_t, float)
INSTANTIATE(int8_t, __nv_bfloat16)
#undef INSTANTIATE
