// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/core/cuda/kernel_common.cuh"
#include "opennn/network/operators/kernel_embedding.cuh"

// INT8 weights carry one scale per row; the other weight types ignore weight_scales.
template<typename TW, typename T>
__global__ void embedding_forward_kernel(const int n, const float* __restrict__ inputs, const TW* __restrict__ weights, const float* __restrict__ weight_scales, const float* __restrict__ positional_encoding, T* __restrict__ outputs, const int sequence_length, const int embedding_dimension, const int vocabulary_size, const bool scale_embedding)
{
    const float scale = scale_embedding ? sqrtf(static_cast<float>(embedding_dimension)) : 1.0f;

    for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += Index(blockDim.x) * gridDim.x)
    {
        const int token_index = i / embedding_dimension;
        const int dim_index = i % embedding_dimension;
        const int token_id = static_cast<int>(inputs[token_index]);

        const bool valid_token = token_id > 0 && token_id < vocabulary_size;
        float val = 0.0f;

        if (valid_token)
        {
            float row_scale = scale;
            if constexpr (std::is_same_v<TW, int8_t>) row_scale *= weight_scales[token_id];
            val = row_scale * static_cast<float>(weights[size_t(token_id) * embedding_dimension + dim_index]);
        }

        if (positional_encoding != nullptr && valid_token)
        {
            const int seq_index = token_index % sequence_length;
            val += positional_encoding[seq_index * embedding_dimension + dim_index];
        }

        outputs[i] = static_cast<T>(val);
    }
}

template<typename TW, typename T>
void embedding_forward_cuda(const Index n, const float* inputs, const TW* weights, const float* weight_scales, const float* positional_encoding, T* outputs, const int sequence_length, const int embedding_dimension, const int vocabulary_size, const bool scale_embedding)
{
    launch_elementwise_strided(n, embedding_forward_kernel<TW, T>, inputs, weights, weight_scales, positional_encoding, outputs,
                       sequence_length, embedding_dimension, vocabulary_size, scale_embedding);
}

template<typename T>
__global__ void embedding_backward_kernel(const int n, const float* __restrict__ inputs, const T* __restrict__ output_deltas, float* __restrict__ weight_gradients, float* __restrict__ positional_gradients, const int sequence_length, const int embedding_dimension, const int vocabulary_size, const bool scale_embedding)
{
    const float scale = scale_embedding ? sqrtf(static_cast<float>(embedding_dimension)) : 1.0f;

    for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += Index(blockDim.x) * gridDim.x)
    {
        const int token_index = i / embedding_dimension;
        const int dim_index = i % embedding_dimension;
        const int token_id = static_cast<int>(inputs[token_index]);

        if (token_id <= 0 || token_id >= vocabulary_size) continue;

        const float delta = static_cast<float>(output_deltas[i]);
        atomicAdd(&weight_gradients[token_id * embedding_dimension + dim_index], scale * delta);

        if (positional_gradients != nullptr)
        {
            const int seq_index = token_index % sequence_length;
            atomicAdd(&positional_gradients[seq_index * embedding_dimension + dim_index], delta);
        }
    }
}

template<typename T>
void embedding_backward_cuda(const Index n, const float* inputs, const T* output_deltas, float* weight_gradients, float* positional_gradients, const int sequence_length, const int embedding_dimension, const int vocabulary_size, const bool scale_embedding)
{
    launch_elementwise(n, embedding_backward_kernel<T>, inputs, output_deltas, weight_gradients, positional_gradients,
                       sequence_length, embedding_dimension, vocabulary_size, scale_embedding);
}

__global__ void token_valid_lengths_kernel(const int batch_size, const int sequence_length,
                                           const float* __restrict__ token_ids, int* __restrict__ lengths)
{
    const int sample = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (sample >= batch_size) return;

    const float* row = token_ids + Index(sample) * sequence_length;
    int count = 0;
    for (int s = lane; s < sequence_length; s += 32)
        count += static_cast<int>(row[s]) != 0;

    for (int offset = 16; offset > 0; offset >>= 1)
        count += __shfl_xor_sync(0xffffffffu, count, offset);

    if (lane == 0) lengths[sample] = count;
}

void token_valid_lengths_cuda(const Index batch_size, const Index sequence_length,
                              const float* token_ids, int* lengths, cudaStream_t stream)
{
    launch_warp_rows(stream, batch_size, token_valid_lengths_kernel,
                     int(sequence_length), token_ids, lengths);
}

#define INSTANTIATE(T) \
    template void embedding_backward_cuda<T>(const Index, const float*, const T*, float*, float*, const int, const int, const int, const bool);

OPENNN_INSTANTIATE_FLOAT_BF16(INSTANTIATE)
#undef INSTANTIATE

#define INSTANTIATE(TIn, TOut) \
    template void embedding_forward_cuda<TIn, TOut>(const Index, const float*, const TIn*, const float*, const float*, TOut*, const int, const int, const int, const bool);

OPENNN_INSTANTIATE_FLOAT_BF16_2(INSTANTIATE)
INSTANTIATE(int8_t, float)
INSTANTIATE(int8_t, __nv_bfloat16)
#undef INSTANTIATE
