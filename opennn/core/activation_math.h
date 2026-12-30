// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include <cmath>

#include "opennn/core/configuration.h"

#ifdef __CUDACC__
#define OPENNN_HOST_DEVICE __host__ __device__ __forceinline__
#else
#define OPENNN_HOST_DEVICE inline
#endif

// The activation formulas, written once for the CPU code and the CUDA kernels. A gradient is
// delta times the derivative, in the order the kernels multiply them; with a delta of one it
// is the derivative, exactly.

namespace opennn
{

inline constexpr float INV_SQRT_2      = 0.70710678118654752440f;
inline constexpr float INV_SQRT_2_PI   = 0.39894228040143267794f;
inline constexpr float SQRT_2_OVER_PI  = 0.7978845608028654f;
inline constexpr float GELU_TANH_CUBIC = 0.044715f;

OPENNN_HOST_DEVICE float sigmoid_value(float x)
{
    return 1.0f / (1.0f + expf(-x));
}

OPENNN_HOST_DEVICE float gelu_value(float x)
{
    return 0.5f * x * (1.0f + erff(x * INV_SQRT_2));
}

OPENNN_HOST_DEVICE float gelu_tanh_value(float x)
{
    return 0.5f * x * (1.0f + tanhf(SQRT_2_OVER_PI * (x + GELU_TANH_CUBIC * x * x * x)));
}

OPENNN_HOST_DEVICE float silu_value(float x)
{
    return x * sigmoid_value(x);
}

// Identity, and Softmax, which needs its whole row, give x. ReLU is a compare and select, which
// maps NaN to 0: without fast math, GCC and MSVC make fmaxf a C library call, and nvcc compiles
// either form to one FMNMX.
OPENNN_HOST_DEVICE float activation_value(ActivationFunction function, float x)
{
    using enum ActivationFunction;
    if (function == Sigmoid)   return sigmoid_value(x);
    if (function == Tanh)      return tanhf(x);
    if (function == ReLU)      return x > 0.0f ? x : 0.0f;
    if (function == LeakyReLU) return x >= 0.0f ? x : LEAKY_RELU_SLOPE * x;
    if (function == GELU)      return gelu_value(x);
    if (function == GELUTanh)  return gelu_tanh_value(x);
    if (function == SiLU)      return silu_value(x);
    return x;
}

// Sigmoid, Tanh and ReLU take their derivative at the output y.
OPENNN_HOST_DEVICE float sigmoid_gradient(float y, float delta) { return delta * y * (1.0f - y); }
OPENNN_HOST_DEVICE float tanh_gradient(float y, float delta) { return delta * (1.0f - y * y); }
OPENNN_HOST_DEVICE float relu_gradient(float y, float delta) { return y > 0.0f ? delta : 0.0f; }

// GELU, GELUTanh and SiLU take it at the input x.
OPENNN_HOST_DEVICE float gelu_gradient(float x, float delta)
{
    const float cdf = 0.5f * (1.0f + erff(x * INV_SQRT_2));
    const float pdf = INV_SQRT_2_PI * expf(-0.5f * x * x);
    return delta * (cdf + x * pdf);
}

OPENNN_HOST_DEVICE float gelu_tanh_gradient(float x, float delta)
{
    const float x2 = x * x;
    const float t = tanhf(SQRT_2_OVER_PI * (x + GELU_TANH_CUBIC * x * x2));
    const float du = SQRT_2_OVER_PI * (1.0f + 3.0f * GELU_TANH_CUBIC * x2);
    return delta * (0.5f * (1.0f + t) + 0.5f * x * (1.0f - t * t) * du);
}

OPENNN_HOST_DEVICE float silu_gradient(float x, float delta)
{
    const float s = sigmoid_value(x);
    return delta * s * (1.0f + x * (1.0f - s));
}

OPENNN_HOST_DEVICE float gelu_derivative(float x) { return gelu_gradient(x, 1.0f); }
OPENNN_HOST_DEVICE float gelu_tanh_derivative(float x) { return gelu_tanh_gradient(x, 1.0f); }
OPENNN_HOST_DEVICE float silu_derivative(float x) { return silu_gradient(x, 1.0f); }

// y is the output, or the input of the functions activation_needs_input names. Identity and
// Softmax give delta.
OPENNN_HOST_DEVICE float activation_gradient(ActivationFunction function, float y, float delta)
{
    using enum ActivationFunction;
    if (function == Sigmoid)   return sigmoid_gradient(y, delta);
    if (function == Tanh)      return tanh_gradient(y, delta);
    if (function == ReLU)      return relu_gradient(y, delta);
    if (function == LeakyReLU) return y >= 0.0f ? delta : LEAKY_RELU_SLOPE * delta;
    if (function == GELU)      return gelu_gradient(y, delta);
    if (function == GELUTanh)  return gelu_tanh_gradient(y, delta);
    if (function == SiLU)      return silu_gradient(y, delta);
    return delta;
}

}
