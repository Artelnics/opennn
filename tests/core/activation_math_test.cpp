// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"

#include <cfloat>
#include <cmath>
#include <limits>
#include <numbers>

#include "opennn/core/activation_math.h"
#include "opennn/core/tensor_operations.h"
#include "opennn/core/tensor_types.h"

using namespace opennn;

static constexpr ActivationFunction elementwise_functions[] = {
    ActivationFunction::Identity, ActivationFunction::Sigmoid, ActivationFunction::Tanh,
    ActivationFunction::ReLU, ActivationFunction::LeakyReLU, ActivationFunction::GELU,
    ActivationFunction::GELUTanh, ActivationFunction::SiLU};

// Zero, small and large magnitudes of both signs; 5.15 is where the GELUTanh derivative rounds
// worst. Below -87.34 sigmoid_value is subnormal; below -88.72, where expf(-x) overflows, it is 0.
static constexpr float points[] = {
    0.0f, 1e-6f, -1e-6f, 1e-3f, -1e-3f, 0.1f, -0.1f, 0.5f, -0.5f, 1.0f, -1.0f, 1.5f, -1.5f,
    2.0f, -2.0f, 3.0f, -3.0f, 5.15f, -5.15f, 8.0f, -8.0f, 20.0f, -20.0f, 80.0f, -80.0f,
    -87.5f, -88.7f, 89.0f, -89.0f};

static constexpr double sqrt_2_over_pi = std::numbers::sqrt2 * std::numbers::inv_sqrtpi;

static double reference_value(ActivationFunction function, double x)
{
    using enum ActivationFunction;
    switch (function)
    {
    case Sigmoid:   return 1.0 / (1.0 + exp(-x));
    case Tanh:      return tanh(x);
    case ReLU:      return max(x, 0.0);
    case LeakyReLU: return x >= 0.0 ? x : double(LEAKY_RELU_SLOPE) * x;
    case GELU:      return 0.5 * x * erfc(-x / std::numbers::sqrt2);
    case GELUTanh:  return 0.5 * x * (1.0 + tanh(sqrt_2_over_pi * (x + 0.044715 * x * x * x)));
    case SiLU:      return x / (1.0 + exp(-x));
    default:        return x;
    }
}

// With respect to the input x, whichever variable the formula reads.
static double reference_derivative(ActivationFunction function, double x)
{
    using enum ActivationFunction;
    const double s = 1.0 / (1.0 + exp(-x));
    switch (function)
    {
    case Sigmoid:   return s * (1.0 - s);
    case Tanh:      return 1.0 - tanh(x) * tanh(x);
    case ReLU:      return x > 0.0 ? 1.0 : 0.0;
    case LeakyReLU: return x >= 0.0 ? 1.0 : double(LEAKY_RELU_SLOPE);
    case GELU:
        return 0.5 * erfc(-x / std::numbers::sqrt2)
             + x * exp(-0.5 * x * x) * std::numbers::inv_sqrtpi / std::numbers::sqrt2;
    case GELUTanh:
    {
        const double t = tanh(sqrt_2_over_pi * (x + 0.044715 * x * x * x));
        return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * sqrt_2_over_pi * (1.0 + 3.0 * 0.044715 * x * x);
    }
    case SiLU:      return s * (1.0 + x * (1.0 - s));
    default:        return 1.0;
    }
}

// What the gradient formula reads: the output, or the input when the function needs it.
static float gradient_argument(ActivationFunction function, float x)
{
    return activation_needs_input(function) ? x : activation_value(function, x);
}

// Below this x, expf(-x) overflows and sigmoid_value gives 0, where the exact sigmoid is subnormal.
static const double sigmoid_underflow = -log(double(FLT_MAX));

// A formula rounds a few times, so its result lies within a few epsilons of `scale`, the size of
// what it adds or subtracts. A subnormal result rounds to its last bit, a sigmoid flushed to 0 is
// off by less than the smallest normal float, and SiLU multiplies either by x.
static double tolerance(double scale, double x)
{
    const double floor = x < sigmoid_underflow ? FLT_MIN : numeric_limits<float>::denorm_min();
    return 8.0 * FLT_EPSILON * scale + floor * max(1.0, abs(x));
}

// A value carries a few epsilons of itself, but GELU's 1 + erf and GELUTanh's 1 + tanh cancel for
// negative x, which leaves a few epsilons of |x|.
static double value_tolerance(ActivationFunction function, double x, double expected)
{
    using enum ActivationFunction;
    return tolerance(function == GELU || function == GELUTanh ? abs(x) : abs(expected), x);
}

// A gradient carries a few epsilons of itself and of delta times what its formula cancels: the
// output, which Sigmoid and Tanh subtract from 1; sigmoid(x) |x| for SiLU's x (1 - sigmoid(x));
// GELU's cumulative distribution, at most 1; and |x|, at least 1, for GELUTanh, which scales its
// 1 - tanh^2 by x.
static double gradient_tolerance(ActivationFunction function, double x, double delta, double expected)
{
    using enum ActivationFunction;
    double cancelled = 0.0;
    if (function == Sigmoid || function == Tanh) cancelled = abs(reference_value(function, x));
    if (function == SiLU) cancelled = reference_value(Sigmoid, x) * max(1.0, abs(x));
    if (function == GELU) cancelled = 1.0;
    if (function == GELUTanh) cancelled = max(1.0, abs(x));
    return tolerance(abs(expected) + abs(delta) * cancelled, x);
}

static void expect_value(ActivationFunction function, float x, float value)
{
    const double expected = reference_value(function, x);
    EXPECT_NEAR(value, expected, value_tolerance(function, x, expected))
        << activation_function_to_string(function) << " at " << x;
}

static void expect_gradient(ActivationFunction function, float x, float delta, float gradient)
{
    const double expected = delta * reference_derivative(function, x);
    EXPECT_NEAR(gradient, expected, gradient_tolerance(function, x, delta, expected))
        << activation_function_to_string(function) << " at " << x << ", delta " << delta;
}

TEST(ActivationMathTest, ValuesMatchDoublePrecision)
{
    for (const ActivationFunction function : elementwise_functions)
        for (const float x : points)
            expect_value(function, x, activation_value(function, x));
}

TEST(ActivationMathTest, GradientsMatchDoublePrecision)
{
    for (const ActivationFunction function : elementwise_functions)
        for (const float x : points)
            for (const float delta : {1.0f, -0.75f})
                expect_gradient(function, x, delta,
                                activation_gradient(function, gradient_argument(function, x), delta));
}

// NaN stays NaN, but ReLU's compare gives 0, as the kernels' FMNMX does. The infinities give the
// limits, except GELU, GELUTanh and SiLU at -infinity, which multiply it by 0.
TEST(ActivationMathTest, NonFiniteInputsGiveTheLimits)
{
    using enum ActivationFunction;
    for (const float not_a_number : {numeric_limits<float>::quiet_NaN(), numeric_limits<float>::signaling_NaN()})
        for (const ActivationFunction function : elementwise_functions)
        {
            const float value = activation_value(function, not_a_number);
            if (function == ReLU) EXPECT_EQ(value, 0.0f);
            else EXPECT_TRUE(isnan(value)) << activation_function_to_string(function) << " gives " << value;
        }

    constexpr float infinity = numeric_limits<float>::infinity();
    for (const ActivationFunction function : elementwise_functions)
        EXPECT_EQ(activation_value(function, infinity), function == Sigmoid || function == Tanh ? 1.0f : infinity)
            << activation_function_to_string(function);
    EXPECT_EQ(activation_value(Identity, -infinity), -infinity);
    EXPECT_EQ(activation_value(Sigmoid, -infinity), 0.0f);
    EXPECT_EQ(activation_value(Tanh, -infinity), -1.0f);
    EXPECT_EQ(activation_value(ReLU, -infinity), 0.0f);
    EXPECT_EQ(activation_value(LeakyReLU, -infinity), -infinity);
}

TEST(ActivationMathTest, HostWrappersMatchDoublePrecisionOrThrow)
{
    using enum ActivationFunction;
    EXPECT_THROW(activation_forward_value(Softmax, 1.0f), runtime_error);
    for (const ActivationFunction function : {Softmax, GELU, GELUTanh, SiLU})
        EXPECT_THROW(activation_derivative_from_output_value(function, 0.5f), runtime_error);

    for (const ActivationFunction function : elementwise_functions)
        for (const float x : points)
            expect_value(function, x, activation_forward_value(function, x));
    for (const ActivationFunction function : {Identity, Sigmoid, Tanh, ReLU, LeakyReLU})
        for (const float x : points)
            expect_gradient(function, x, 1.0f,
                            activation_derivative_from_output_value(function, activation_value(function, x)));
}

#ifdef OPENNN_HAS_CUDA

static Buffer to_device(const vector<float>& host)
{
    Buffer buffer(Device::CUDA);
    buffer.resize_bytes(Index(host.size() * sizeof(float)), Device::CUDA);
    device::copy_async(buffer.data(), host.data(), buffer.byte_size(), device::CopyKind::HostToDevice);
    return buffer;
}

static vector<float> from_device(const Buffer& buffer)
{
    vector<float> host(size_t(buffer.byte_size()) / sizeof(float));
    device::copy_async(host.data(), buffer.data(), buffer.byte_size(), device::CopyKind::DeviceToHost);
    device::synchronize();
    return host;
}

// Equal, or both NaN.
static bool same_result(float a, float b)
{
    return a == b || (isnan(a) && isnan(b));
}

TEST(ActivationMathTest, CudaKernelsMatchHostFormulas)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";

    vector<float> inputs(begin(points), end(points));
    for (const float x : {numeric_limits<float>::infinity(), -numeric_limits<float>::infinity(),
                          numeric_limits<float>::quiet_NaN()})
        inputs.push_back(x);
    const Index count = Index(inputs.size());
    constexpr float delta = -0.75f;

    for (const ActivationFunction function : elementwise_functions)
    {
        SCOPED_TRACE(activation_function_to_string(function));

        Buffer values = to_device(inputs);
        TensorView values_view(values.as<float>(), {count}, Type::FP32, Device::CUDA);
        activation_forward(values_view, function);
        const vector<float> device_values = from_device(values);

        vector<float> arguments(inputs.size());
        for (size_t i = 0; i < inputs.size(); ++i) arguments[i] = gradient_argument(function, inputs[i]);
        Buffer saved = to_device(arguments), gradients = to_device(vector<float>(inputs.size(), delta));
        TensorView saved_view(saved.as<float>(), {count}, Type::FP32, Device::CUDA);
        TensorView gradients_view(gradients.as<float>(), {count}, Type::FP32, Device::CUDA);
        activation_backward(saved_view, gradients_view, function);
        const vector<float> device_gradients = from_device(gradients);

        for (size_t i = 0; i < inputs.size(); ++i)
        {
            const float x = inputs[i];
            const float value = activation_value(function, x);
            const float gradient = activation_gradient(function, arguments[i], delta);
            if (!isfinite(x))
            {
                EXPECT_TRUE(same_result(device_values[i], value))
                    << "value at " << x << ": " << device_values[i] << " against " << value;
                EXPECT_TRUE(same_result(device_gradients[i], gradient))
                    << "gradient at " << x << ": " << device_gradients[i] << " against " << gradient;
                continue;
            }
            EXPECT_NEAR(device_values[i], value, value_tolerance(function, x, value)) << "value at " << x;
            EXPECT_NEAR(device_gradients[i], gradient, gradient_tolerance(function, x, delta, gradient))
                << "gradient at " << x;
        }
    }
}

#endif
