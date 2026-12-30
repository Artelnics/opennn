// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/core/cuda/kernel_common.cuh"
#include "opennn/network/kernel_sampling.cuh"
#include <curand_kernel.h>
#include <cub/block/block_reduce.cuh>

namespace
{

constexpr int SAMPLING_BLOCK_THREADS = 256;
using BlockArgMaxReduce = cub::BlockReduce<cub::KeyValuePair<int, float>, SAMPLING_BLOCK_THREADS>;

}

template<int SLOTS, typename Store>
__device__ __forceinline__ void block_top_candidates(float (&values)[SLOTS], const int (&indices)[SLOTS],
                                                     const int k, Store store)
{
    __shared__ typename BlockArgMaxReduce::TempStorage temp;
    __shared__ cub::KeyValuePair<int, float> winner;

    for (int round = 0; round < k; ++round)
    {
        float best = -1e30f;
        int best_index = 0x7fffffff, slot = -1;
        #pragma unroll
        for (int j = 0; j < SLOTS; ++j)
            if (values[j] > best || (values[j] == best && indices[j] < best_index))
            {
                best = values[j];
                best_index = indices[j];
                slot = j;
            }

        const auto reduced = BlockArgMaxReduce(temp).Reduce(
            cub::KeyValuePair<int, float>(best_index, best), cub::ArgMax());
        if (threadIdx.x == 0) winner = reduced;
        __syncthreads();
        const float value = winner.value;
        const int index = winner.key;
        __syncthreads();

        if (threadIdx.x == 0) store(round, value, index);
        if (slot >= 0 && best_index == index) values[slot] = -1e30f;
        __syncthreads();
    }
}

template<typename T, int SLOTS>
__global__ void logits_top_candidates_kernel(const int first_token, const int n, const int k,
                                             const T* __restrict__ logits, float2* __restrict__ out)
{
    const int stride = gridDim.x * blockDim.x;

    float v[SLOTS]; int vi[SLOTS];
    #pragma unroll
    for (int j = 0; j < SLOTS; ++j) { v[j] = -1e30f; vi[j] = 0x7fffffff; }

    int cnt = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n && cnt < SLOTS; i += stride)
    {
        if (i < first_token) continue;
        v[cnt] = static_cast<float>(logits[i]); vi[cnt] = i; ++cnt;
    }

    block_top_candidates(v, vi, k, [&](const int round, const float value, const int index)
    {
        out[blockIdx.x * k + round] = make_float2(value, __int_as_float(index));
    });
}

template<int SLOTS>
__global__ void sample_from_candidates_kernel(const int m, const int k,
                                              const float temperature, const float top_p,
                                              const unsigned long long seed, const unsigned long long step,
                                              const float2* __restrict__ candidates,
                                              int* __restrict__ id_out, float* __restrict__ token_out)
{
    float v[SLOTS]; int vi[SLOTS];
    #pragma unroll
    for (int j = 0; j < SLOTS; ++j) { v[j] = -1e30f; vi[j] = 0x7fffffff; }

    int cnt = 0;
    for (int i = threadIdx.x; i < m && cnt < SLOTS; i += blockDim.x)
    {
        const float2 c = candidates[i];
        v[cnt] = c.x; vi[cnt] = __float_as_int(c.y); ++cnt;
    }

    __shared__ float top_v[32];
    __shared__ int   top_i[32];

    block_top_candidates(v, vi, k, [&](const int round, const float value, const int index)
    {
        top_v[round] = value;
        top_i[round] = index;
    });

    if (threadIdx.x != 0) return;

    int pick = top_i[0];

    if (temperature > 0.0f)
    {
        float p[32];
        float sum = 0.0f;
        for (int j = 0; j < k; ++j)
        {
            p[j] = __expf((top_v[j] - top_v[0]) / temperature);
            sum += p[j];
        }
        for (int j = 0; j < k; ++j) p[j] /= sum;

        float kept = 1.0f;
        int keep = k;
        if (top_p > 0.0f && top_p < 1.0f)
        {
            float cumulative = 0.0f;
            for (int j = 0; j < k; ++j) { cumulative += p[j]; keep = j + 1; if (cumulative >= top_p) break; }
            kept = cumulative;
        }

        curandStatePhilox4_32_10_t state;
        curand_init(seed, 0, step, &state);
        const float u = curand_uniform(&state) * kept;

        float cumulative = 0.0f;
        pick = top_i[keep - 1];
        for (int j = 0; j < keep; ++j) { cumulative += p[j]; if (u <= cumulative) { pick = top_i[j]; break; } }
    }

    *id_out = pick;
    if (token_out) *token_out = float(pick);
}

template<typename T>
void sample_logits_row_cuda(const int first_token, const int n, const float temperature, const int top_k,
                            const float top_p, const unsigned long long seed, const unsigned long long step,
                            const T* logits, float2* candidates_scratch, int* id_out, float* token_out)
{
    static_assert(LOGITS_SAMPLE_CAPACITY == LOGITS_SAMPLE_BLOCKS * SAMPLING_BLOCK_THREADS * 8,
                  "LOGITS_SAMPLE_CAPACITY must match the launch geometry below.");
    checked_host_condition(n > LOGITS_SAMPLE_CAPACITY,
                           "sample_logits_row_cuda: vocabulary exceeds the GPU sampler capacity.");

    cudaStream_t stream = opennn::device::get_compute_stream();
    const int k = temperature <= 0.0f ? 1 : std::max(1, std::min(top_k, 32));
    const int blocks = LOGITS_SAMPLE_BLOCKS;

    OPENNN_CUDA_LAUNCH((logits_top_candidates_kernel<T, 8><<<blocks, SAMPLING_BLOCK_THREADS, 0, stream>>>(
        first_token, n, k, logits, candidates_scratch)));
    OPENNN_CUDA_LAUNCH((sample_from_candidates_kernel<16><<<1, SAMPLING_BLOCK_THREADS, 0, stream>>>(
        blocks * k, k, temperature, top_p, seed, step, candidates_scratch, id_out, token_out)));
}

#define INSTANTIATE(T) \
    template void sample_logits_row_cuda<T>(const int, const int, const float, const int, const float, const unsigned long long, const unsigned long long, const T*, float2*, int*, float*);

OPENNN_INSTANTIATE_FLOAT_BF16(INSTANTIATE)
#undef INSTANTIATE
