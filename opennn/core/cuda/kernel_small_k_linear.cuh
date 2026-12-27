// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#ifndef KERNEL_SMALL_K_LINEAR_CUH
#define KERNEL_SMALL_K_LINEAR_CUH

#ifdef OPENNN_HAS_CUDA

#include "opennn/core/cuda/kernel_prelude.cuh"

// output = relu?(input * weights + bias) for a bf16 linear whose contraction
// is at most 32 - a first layer over tabular features. Returns false for a
// shape it does not cover, and the caller runs cuBLASLt instead.
//
// input is rows x contraction, weights contraction x out_features, output
// rows x out_features, all row-major bf16. bias has out_features entries,
// bf16 or fp32 (bias_fp32), or is null. relu_mask, when not null (relu
// only), receives cuBLASLt's ReLU bitmask: rows x out_features / 8 bytes,
// bit f % 8 of byte f / 8 set where feature f's pre-activation was positive.
bool small_k_linear_forward_cuda(Index rows, Index contraction, Index out_features,
                                 const void* input, const void* weights,
                                 const void* bias, bool bias_fp32,
                                 void* output, bool relu, void* relu_mask, cudaStream_t stream);

// Whether the kernel takes a bf16 contraction x out_features product at all.
bool small_k_linear_covers(Index contraction, Index out_features);

#endif

#endif
