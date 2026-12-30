// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#ifndef KERNEL_GROUPED_QUERY_ATTENTION_CUH
#define KERNEL_GROUPED_QUERY_ATTENTION_CUH

#ifdef OPENNN_HAS_CUDA

#include "opennn/core/cuda/kernel_prelude.cuh"

template<typename T>
void rope_forward_cuda(const int rows, const int seq, const int model_dim, const int head_dim, const int rotary_dim, const int offset, const T* in, T* out, const float* cos, const float* sin);

inline constexpr int GROUPED_ATTENTION_DECODE_SPLITS = 128;

constexpr bool grouped_attention_decode_supported(int head_dim, int query_heads, int kv_heads)
{
    if (kv_heads <= 0 || query_heads % kv_heads != 0) return false;
    const int group = query_heads / kv_heads;
    const bool dim_ok = head_dim == 64 || head_dim == 128 || head_dim == 256;
    const bool group_ok = group == 1 || group == 2 || group == 4 || group == 8;
    return dim_ok && group_ok && group * head_dim <= 1024;
}

// Only the single-token causal path passes a non-null decode_partials buffer.
template<typename T>
void grouped_attention_cuda(const int batch, const int query_seq, const int key_seq,
                            const int n_query_heads, const int n_kv_heads, const int head_dim,
                            const float scale, const int query_position_offset, const bool causal,
                            const int* position_device, float* decode_partials,
                            const T* Q, const T* K, const T* V, T* O);

template<typename T>
void grouped_attention_softmax_cuda(const int rows, const int query_seq, const int key_seq,
                                    const int query_position_offset, const bool causal,
                                    const float* scores, T* probs);

template<typename T>
void qk_rope_cache_append_cuda(const int n_q_heads, const int n_kv_heads, const int head_dim,
                               const float eps, const int* position,
                               const T* qkv, const float* q_norm_w, const float* k_norm_w,
                               const float* cos_table, const float* sin_table,
                               T* q_out, T* k_cache, T* v_cache);

#endif

#endif
