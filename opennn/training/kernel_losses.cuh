// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#ifndef KERNEL_LOSSES_CUH
#define KERNEL_LOSSES_CUH

#ifdef OPENNN_HAS_CUDA

#include "opennn/core/cuda/kernel_prelude.cuh"
#include "opennn/training/yolo_loss_math.h"

template<typename TIn, typename TOut>
void scaled_diff_cuda_typed(const Index n, const TIn* input, const float* target,
                            float scale, TOut* output);

template<typename TIn, typename TOut>
void mean_squared_error_metrics_gradient_cuda(const Index n, const Index batch,
                                              const TIn* input, const float* target,
                                              TOut* delta, float* error_sum);

template<typename T>
void minkowski_error_cuda(const Index, float*, const float*, const T*, const float);

template<typename T>
void minkowski_error_gradient_cuda(const Index, T*, const float*, const T*, const float, const float);

template<typename T>
void binary_cross_entropy_cuda(const Index, float*, const float*, const T*, const float);

template<typename T>
void binary_cross_entropy_logits_cuda(const Index, float*, const float*, const T*);

template<typename TIn, typename TOut>
void binary_cross_entropy_logits_gradient_cuda(const Index, const TIn*, const float*, float, TOut*);

template<typename T>
void binary_cross_entropy_gradient_cuda(const Index, T*, const float*, const T*, const float, const float);

template<typename T>
void categorical_cross_entropy_cuda(const Index, float*, const float*, const T*, const float,
                                    const float* class_weights = nullptr, const int classes = 1);

template<typename T>
void categorical_cross_entropy_gradient_cuda(const Index, T*, const float*, const T*, const float);

template<typename T>
void weighted_cross_entropy_gradient_cuda(const Index, T*, const float*, const T*, const float*, const int, const float);

template<typename T>
void weighted_squared_error_cuda(const Index, float*, const float*, const T*, const float, const float);

template<typename T>
void weighted_squared_error_gradient_cuda(const Index, T*, const float*, const T*, const float, const float, const float);

template<typename T>
void cross_entropy_3d_metrics_cuda(const Index, const int, const T*, const float*, float*);

template<typename T>
void cross_entropy_3d_multiple_backward_cuda(const Index, const int, const T*, const float*, T*, const float scale,
                                             const float* active_count_device = nullptr);

void accumulate_scaled_metric_cuda(const float*, float, float*);

// error_sum[0] += scale times the sum of |terms| (or of their squares), in one
// launch and a fixed order. false when n is too large for one block; the
// caller then reduces with cuBLAS and accumulate_scaled_metric_cuda.
bool accumulate_metric_terms_cuda(const float* terms, Index n, bool squared, float scale, float* error_sum);

// The same for binary cross-entropy from the logits, its terms never stored.
template<typename T>
bool accumulate_binary_cross_entropy_logits_cuda(const Index n, const float* targets, const T* logits,
                                                 const float scale, float* error_sum);

void accumulate_cross_entropy_3d_metrics_cuda(const float*, float*, float*);

template<typename T>
void l1_gradient_cuda(const Index, T*, const T*, const float);

void yolo_error_cuda(const float* output, const float* target, float* error_accumulator,
                     int batch, int grid, int boxes_per_cell, int values_per_box,
                     int classes_number, int sigmoid_classes, const opennn::YoloLambdas& lambdas);

void yolo_gradient_cuda(const float* output, const float* target, float* delta,
                        int batch, int grid, int boxes_per_cell, int values_per_box,
                        int classes_number, int sigmoid_classes, float inv_batch,
                        const opennn::YoloLambdas& lambdas);

void yolo_assemble_head_target_cuda(const float* target_flat, float* head_target,
                                    Index batch, Index per_sample_floats,
                                    Index head_offset, Index head_floats);

#endif

#endif
