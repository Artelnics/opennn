// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/core/cuda/kernel_common.cuh"
#include "opennn/network/layers/kernel_multihead_attention.cuh"

// Keys at or past the length of their sample are padding; without lengths no
// key is.
template<typename T, int MAX_ELEMS>
__global__ void masked_softmax_rows_kernel(const int rows, const int source_sequence_length,
                                           const int heads_number, const int query_sequence_length,
                                           T* __restrict__ attention_weights,
                                           const int* __restrict__ lengths,
                                           const int use_causal_mask,
                                           const int zero_padded_queries)
{
    const int warps_per_block = blockDim.x >> 5;
    const int row = blockIdx.x * warps_per_block + (int(threadIdx.x) >> 5);
    if (row >= rows) return;

    const int lane = threadIdx.x & 31;
    const int sq = row % query_sequence_length;
    const int b  = row / (query_sequence_length * heads_number);
    const int length = lengths != nullptr ? lengths[b] : source_sequence_length;

    T* row_values = attention_weights + Index(row) * source_sequence_length;

    if (zero_padded_queries && sq < source_sequence_length && sq >= length)
    {
        #pragma unroll
        for (int e = 0; e < MAX_ELEMS; ++e)
        {
            const int sk = lane + e * 32;
            if (sk < source_sequence_length)
                row_values[sk] = static_cast<T>(0.0f);
        }
        return;
    }

    float values[MAX_ELEMS];
    float row_max = -1e30f;
    bool any_valid = false;

    #pragma unroll
    for (int e = 0; e < MAX_ELEMS; ++e)
    {
        const int sk = lane + e * 32;
        float value = -INFINITY;
        if (sk < source_sequence_length)
        {
            const bool masked = (use_causal_mask && sk > sq) || sk >= length;
            value = masked ? -1e9f : static_cast<float>(row_values[sk]);
            any_valid = any_valid || !masked;
        }
        values[e] = value;
        row_max = fmaxf(row_max, value);
    }

    // A row with every source position masked attends to nothing.
    if (!__any_sync(0xffffffffu, any_valid))
    {
        #pragma unroll
        for (int e = 0; e < MAX_ELEMS; ++e)
        {
            const int sk = lane + e * 32;
            if (sk < source_sequence_length)
                row_values[sk] = static_cast<T>(0.0f);
        }
        return;
    }

    row_max = warp_reduce_max(row_max);

    float row_sum = 0.0f;
    #pragma unroll
    for (int e = 0; e < MAX_ELEMS; ++e)
    {
        values[e] = expf(values[e] - row_max);
        row_sum += values[e];
    }

    row_sum = warp_reduce_sum(row_sum);

    const float inv_row_sum = 1.0f / row_sum;

    #pragma unroll
    for (int e = 0; e < MAX_ELEMS; ++e)
    {
        const int sk = lane + e * 32;
        if (sk < source_sequence_length)
            row_values[sk] = static_cast<T>(values[e] * inv_row_sum);
    }
}

template<typename T>
void attention_masked_softmax_cuda(const int batch_size, const int heads_number,
                                   const int query_sequence_length, const int source_sequence_length,
                                   const int* lengths, T* attention_weights,
                                   const bool use_causal_mask, const bool zero_padded_queries)
{
    const int rows = batch_size * heads_number * query_sequence_length;
    if (rows <= 0 || source_sequence_length <= 0) return;

    constexpr int threads = 128;
    constexpr int warps_per_block = threads / 32;
    const int blocks = (rows + warps_per_block - 1) / warps_per_block;
    const int causal = use_causal_mask ? 1 : 0;
    const int zero_queries = zero_padded_queries ? 1 : 0;
    cudaStream_t stream = opennn::device::get_compute_stream();

    const auto launch = [&](auto elems_tag)
    {
        constexpr int ELEMS = decltype(elems_tag)::value;
        OPENNN_CUDA_LAUNCH(masked_softmax_rows_kernel<T, ELEMS><<<blocks, threads, 0, stream>>>(
            rows, source_sequence_length, heads_number, query_sequence_length,
            attention_weights, lengths, causal, zero_queries));
    };

    const int elems = ceil_div(source_sequence_length, 32);
    if      (elems <= 4)  launch(std::integral_constant<int, 4>{});
    else if (elems <= 8)  launch(std::integral_constant<int, 8>{});
    else if (elems <= 16) launch(std::integral_constant<int, 16>{});
    else if (elems <= 32) launch(std::integral_constant<int, 32>{});
    else if (elems <= 64) launch(std::integral_constant<int, 64>{});
    else
        throw std::runtime_error("masked softmax: source sequence length above 2048 is not supported.");
}

__global__ void attention_sdpa_lengths_kernel(const int batch_size, const int query_sequence_length,
                                              const int source_sequence_length,
                                              const int* __restrict__ record,
                                              int32_t* __restrict__ query_lengths,
                                              int32_t* __restrict__ source_lengths)
{
    const int batch = blockIdx.x * blockDim.x + threadIdx.x;
    if (batch >= batch_size) return;

    query_lengths[batch] = query_sequence_length;
    source_lengths[batch] = record != nullptr
        ? max(1, min(record[batch], source_sequence_length))
        : source_sequence_length;
}

void attention_sdpa_lengths_cuda(const int batch_size, const int query_sequence_length,
                                 const int source_sequence_length, const int* record,
                                 int32_t* query_lengths, int32_t* source_lengths)
{
    launch_elementwise(batch_size, attention_sdpa_lengths_kernel,
                       query_sequence_length, source_sequence_length, record, query_lengths, source_lengths);
}

template<typename T>
static __global__ void zero_padding_kernel(Index rows, Index width, T* __restrict__ data,
                                           const int* __restrict__ lengths)
{
    const int sample = blockIdx.x;
    const Index valid = max(0, lengths[sample]);
    if (valid >= rows) return;

    T* padding = data + (Index(sample) * rows + valid) * width;
    for (Index i = threadIdx.x; i < (rows - valid) * width; i += blockDim.x)
        padding[i] = static_cast<T>(0.0f);
}

template<typename T>
void attention_zero_padding_cuda(int batch_size, Index rows, Index width, T* data, const int* lengths)
{
    if (batch_size == 0 || width == 0 || !lengths) return;
    OPENNN_CUDA_LAUNCH((zero_padding_kernel<T><<<batch_size, 256, 0, opennn::device::get_compute_stream()>>>(
        rows, width, data, lengths)));
}

#define INSTANTIATE(T) \
    template void attention_masked_softmax_cuda<T>(int, int, int, int, const int*, T*, bool, bool); \
    template void attention_zero_padding_cuda<T>(int, Index, Index, T*, const int*);

OPENNN_INSTANTIATE_FLOAT_BF16(INSTANTIATE)
#undef INSTANTIATE
