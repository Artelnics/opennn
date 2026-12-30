// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#ifndef KERNEL_CLAMPING_CUH
#define KERNEL_CLAMPING_CUH

#ifdef OPENNN_HAS_CUDA

#include "opennn/core/cuda/kernel_prelude.cuh"

// Every value of feature f, the position modulo `features`, raised to lower[f]
// and lowered to upper[f]; a NaN passes through.
template<typename TIn, typename TOut>
void clamping_cuda(const Index n, const int features, const TIn* input, const float* lower, const float* upper, TOut* output);

#endif

#endif
