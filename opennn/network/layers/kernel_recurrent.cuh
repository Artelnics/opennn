// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#ifndef KERNEL_RECURRENT_CUH
#define KERNEL_RECURRENT_CUH

#ifdef OPENNN_HAS_CUDA

#include "opennn/core/cuda/kernel_prelude.cuh"

inline constexpr int RNN_COPY_MAX_REGIONS = 16;

// A rows x cols region copied as a transpose: element (r, c) is read at
// r * src_stride + c and written at c * dst_stride + r, converting between
// FP32 and BF16 on the way. A vector is one row written with a unit stride.
struct RnnCopySpec
{
    const void* src = nullptr;
    void*       dst = nullptr;
    int rows = 0;
    int cols = 0;
    int src_stride = 0;
    int dst_stride = 0;
    int src_bf16 = 0;
    int dst_bf16 = 0;
};

void rnn_copy_regions_cuda(const RnnCopySpec* specs, int count);

template<typename T>
void batch_time_to_time_batch_padded_cuda(const Index batch, const Index time_steps,
                                          const Index features,
                                          const Index padded_features,
                                          const T* src, T* dst);

template<typename T>
void time_batch_to_batch_time_cropped_cuda(const Index batch, const Index time_steps,
                                           const Index features,
                                           const Index padded_features,
                                           const T* src, T* dst);

// Step t of h_t = f(x_t W + h_{t-1} U + b), one block per sample, reading x_t
// and h_{t-1} and writing h_t in place in the batch-major [batch, time,
// features] input and hidden-state sequences. last, when given, takes h_t too.
template<typename T>
void rnn_forward_step_cuda(const Index batch,
                           const Index time_steps,
                           const Index t,
                           const Index in_features,
                           const Index out_features,
                           const T* input,
                           const T* W_in,
                           const T* W_rec,
                           const T* bias,
                           T* hidden,
                           T* last,
                           const int activation);

// delta_t = (carry + output delta) * f'(h_t) in place in the batch-major
// sequence delta, with f' taken from the hidden state. The carry, the next
// step's delta times U transposed, already sits there below the last step;
// the output delta is every step's with sequences, the last step's without.
template<typename T>
void rnn_backward_step_cuda(const Index batch,
                            const Index time_steps,
                            const Index t,
                            const Index features,
                            const T* output_delta,
                            bool sequence_output_delta,
                            const T* hidden,
                            T* delta,
                            const int activation);

#endif

#endif
