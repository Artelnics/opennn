// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#ifndef KERNEL_SAMPLING_CUH
#define KERNEL_SAMPLING_CUH

#ifdef OPENNN_HAS_CUDA

#include "opennn/core/cuda/kernel_prelude.cuh"

inline constexpr int LOGITS_SAMPLE_BLOCKS = 128;

inline constexpr int LOGITS_SAMPLE_CAPACITY = LOGITS_SAMPLE_BLOCKS * 256 * 8;

// Draws a token of [first_token, n): the largest logit when temperature is not
// positive, else one of the top_k largest (1 to 32).
template<typename T>
void sample_logits_row_cuda(const int first_token, const int n, const float temperature, const int top_k,
                            const float top_p, const unsigned long long seed, const unsigned long long step,
                            const T* logits, float2* candidates_scratch, int* id_out, float* token_out);

#endif

#endif
