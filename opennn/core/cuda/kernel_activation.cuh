// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#ifndef KERNEL_ACTIVATION_CUH
#define KERNEL_ACTIVATION_CUH

#ifdef OPENNN_HAS_CUDA

#include "opennn/core/cuda/kernel_prelude.cuh"

// output = dropout(input); input may be output.
template<typename T>
void dropout_forward_cuda(const Index n, const T* input, T* output, uint8_t* mask, const float rate,
                          const unsigned long long* seed_state);

void advance_dropout_seed_cuda(unsigned long long* seed_state);

template<typename T>
void dropout_backward_cuda(const Index n, const T* output_delta, T* input_delta, const uint8_t* mask, const float rate);

// destination = activation(source); a null source works in place on destination.
template<typename T>
void activation_forward_cuda(const Index n, const T* source, T* destination, const int function);

// input_delta = output_delta times the derivative at outputs (the inputs for
// GELU, GELUTanh and SiLU); a null output_delta works in place on input_delta.
template<typename T>
void activation_backward_cuda(const Index n, const T* outputs, const T* output_delta, T* input_delta,
                              const int function);

template<typename T>
void swiglu_forward_cuda(const Index n, const T* gate, const T* up, T* out);

template<typename T>
void swiglu_backward_cuda(const Index n, const T* dout, const T* gate, const T* up, T* dgate, T* dup);

#endif

#endif
