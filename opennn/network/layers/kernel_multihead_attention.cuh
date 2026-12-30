// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#ifndef KERNEL_MULTIHEAD_ATTENTION_CUH
#define KERNEL_MULTIHEAD_ATTENTION_CUH

#ifdef OPENNN_HAS_CUDA

#include "opennn/core/cuda/kernel_prelude.cuh"

// Masks the keys at or past each sample's length; null lengths mask none.
template<typename T>
void attention_masked_softmax_cuda(const int batch_size, const int heads_number, const int query_sequence_length,
                                   const int source_sequence_length, const int* lengths,
                                   T* attention_weights,
                                   const bool use_causal_mask, const bool zero_padded_queries);

// The source lengths are the exported ones clamped to [1, source length], or
// the whole source when record is null.
void attention_sdpa_lengths_cuda(const int batch_size, const int query_sequence_length,
                                 const int source_sequence_length, const int* record,
                                 int32_t* query_lengths, int32_t* source_lengths);

// Clear rows past each source length. One row per sample clears only empty samples.
template<typename T>
void attention_zero_padding_cuda(int batch_size, Index rows, Index width, T* data, const int* lengths);

#endif

#endif
