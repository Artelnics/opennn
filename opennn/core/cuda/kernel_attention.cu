// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/core/cuda/kernel_common.cuh"
#include "opennn/core/cuda/kernel_attention.cuh"

template<typename T>
__global__ void swap_heads_kernel(const int n, const T* __restrict__ in, T* __restrict__ out, const int P, const int Q, const int D)
{
    for (const Index i : grid_stride(n))
    {
        const int d = i % D;
        const int q = (i / D) % Q;
        const int p = (i / (D * Q)) % P;
        const int b = i / (D * Q * P);

        out[((int64_t(b) * Q + q) * P + p) * D + d] = in[i];
    }
}

template<typename T>
void split_heads_cuda(const Index n, const T* in, T* out, const int S, const int H, const int D)
{
    if (n == 0) return;

    if (D % vec16<T> == 0 && are_aligned<16>(in, out))
        launch_elementwise_strided(n / vec16<T>, swap_heads_kernel<float4>,
                                   reinterpret_cast<const float4*>(in), reinterpret_cast<float4*>(out),
                                   S, H, D / vec16<T>);
    else
        launch_elementwise_strided(n, swap_heads_kernel<T>, in, out, S, H, D);
}

template<typename T>
void concatenate_heads_cuda(const Index n, const T* in, T* out, const int S, const int H, const int D)
{
    split_heads_cuda(n, in, out, H, S, D);
}

#define INSTANTIATE(T) \
    template void split_heads_cuda<T>(const Index, const T*, T*, const int, const int, const int); \
    template void concatenate_heads_cuda<T>(const Index, const T*, T*, const int, const int, const int);

OPENNN_INSTANTIATE_FLOAT_BF16(INSTANTIATE)
#undef INSTANTIATE
