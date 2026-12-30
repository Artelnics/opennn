// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#ifndef KERNEL_DETECTION_CUH
#define KERNEL_DETECTION_CUH

#ifdef OPENNN_HAS_CUDA

#include "opennn/core/cuda/kernel_prelude.cuh"
#include "opennn/network/layers/detection_math.h"

// boxes counts every box of the batch; box i holds values i * (5 + classes) onwards and uses
// anchor i % boxes_per_cell.
void detection_forward_cuda(Index boxes,
                            Index boxes_per_cell,
                            Index classes_number,
                            bool sigmoid_classes,
                            const opennn::DetectionAnchors& anchors,
                            const float* input,
                            float* output);

void detection_backward_cuda(Index boxes,
                             Index boxes_per_cell,
                             Index classes_number,
                             bool sigmoid_classes,
                             bool logit_deltas,
                             const opennn::DetectionAnchors& anchors,
                             const float* output,
                             const float* output_delta,
                             float* input_delta);

// Copies the channels below sigmoid_begin and passes the rest through a sigmoid.
void detection_v8_forward_cuda(Index size,
                               Index channels,
                               Index sigmoid_begin,
                               const float* input,
                               float* output);

// Applies the sigmoid derivative to the channels in [derivative_begin, derivative_end) and
// passes the other deltas through.
void detection_v8_backward_cuda(Index size,
                                Index channels,
                                Index derivative_begin,
                                Index derivative_end,
                                const float* output,
                                const float* output_delta,
                                float* input_delta);

#endif

#endif
