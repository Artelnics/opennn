// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#ifndef CUTLASS_LAUNCH_CUH
#define CUTLASS_LAUNCH_CUH

#include <cuda_runtime.h>

#include "cutlass/cutlass.h"

// Launches a CUTLASS device operator -- a GEMM or a convolution, CUTLASS 2.x or
// 3.x -- that needs no workspace. Returns false, having launched nothing, when
// the operator cannot serve the arguments, and false as well when the launch
// fails.
template<class CutlassOperator>
static inline bool launch_cutlass(const typename CutlassOperator::Arguments& arguments, cudaStream_t stream)
{
    CutlassOperator cutlass_operator;
    return cutlass_operator.can_implement(arguments) == cutlass::Status::kSuccess
        && CutlassOperator::get_workspace_size(arguments) == 0
        && cutlass_operator.initialize(arguments, nullptr, stream) == cutlass::Status::kSuccess
        && cutlass_operator.run(stream) == cutlass::Status::kSuccess;
}

#endif
