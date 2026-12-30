// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/core/cuda/kernel_common.cuh"
#include "opennn/network/layers/kernel_clamping.cuh"

template<typename TIn, typename TOut>
__global__ void clamping_kernel(const int n, const int features,
                                const TIn* __restrict__ input,
                                const float* __restrict__ lower,
                                const float* __restrict__ upper,
                                TOut* __restrict__ output)
{
    // min(max(x, lower), upper) as std::max and std::min, and the CPU, take it:
    // comparisons with a NaN are false, so a NaN passes through. The launch
    // checked that n fits in an int, so the position does too.
    for (const Index i : grid_stride(n))
    {
        const int f = int(i) % features;
        const float x = static_cast<float>(input[i]);
        const float raised = x < lower[f] ? lower[f] : x;
        output[i] = static_cast<TOut>(upper[f] < raised ? upper[f] : raised);
    }
}

template<typename TIn, typename TOut>
void clamping_cuda(const Index n, const int features,
                   const TIn* input, const float* lower, const float* upper,
                   TOut* output)
{
    launch_elementwise_strided(n, clamping_kernel<TIn, TOut>, features, input, lower, upper, output);
}

#define INSTANTIATE(TIn, TOut) \
    template void clamping_cuda<TIn, TOut>(const Index, const int, const TIn*, const float*, const float*, TOut*);

OPENNN_INSTANTIATE_FLOAT_BF16_2(INSTANTIATE)
#undef INSTANTIATE
