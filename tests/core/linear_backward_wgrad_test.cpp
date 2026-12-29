// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

// A BF16 linear backward chooses between two ways of producing the FP32 weight
// gradient: cuBLASLt writes it in FP32 with the bias gradient fused (BGRADA),
// or the product is stored in BF16, cast to FP32, and the bias gradient is
// reduced by a separate kernel. A feature count that is not a multiple of
// eight BF16 values takes the staged route, as do compact gradients with a
// long reduction; aligned layers keep the fused store.
//
// These tests drive both routes from device views and compare all three
// gradients with a host reference. The gradient buffers are poisoned first,
// so a store that skips elements, or a bias reduction that accumulates into an
// uncleared destination, cannot pass by coincidence.

#include "tests/common/pch.h"

#include "opennn/core/device_backend.h"
#include "opennn/core/tensor_operations.h"
#include "opennn/core/tensor_types.h"

using namespace opennn;

namespace
{

#ifdef OPENNN_HAS_CUDA

constexpr float poison = -123456.0f;

// One device allocation holding a BF16 or FP32 copy of a host vector.
struct DeviceTensor
{
    void* data = nullptr;
    Index bytes = 0;
    Type type = Type::FP32;

    DeviceTensor(const vector<float>& host, Type new_type) : type(new_type)
    {
        const size_t element_bytes = type == Type::BF16 ? sizeof(uint16_t) : sizeof(float);
        bytes = Index(host.size() * element_bytes);
        data = device::allocate(Device::CUDA, bytes);

        if (type == Type::BF16)
        {
            vector<uint16_t> staged(host.size());
            for (size_t i = 0; i < host.size(); ++i)
                staged[i] = float_to_bfloat16_host(host[i]);
            device::copy_async(data, staged.data(), bytes, device::CopyKind::HostToDevice);
        }
        else
            device::copy_async(data, host.data(), bytes, device::CopyKind::HostToDevice);

        device::synchronize();
    }

    TensorView view(const Shape& shape) const
    {
        return TensorView(data, shape, type, Device::CUDA);
    }

    vector<float> to_host(Index size) const
    {
        vector<float> host(static_cast<size_t>(size), 0.0f);
        copy_device_to_host_float(data, type, size, host.data(), device::get_compute_stream());
        device::synchronize(device::get_compute_stream());
        return host;
    }

    ~DeviceTensor() { device::deallocate(Device::CUDA, data, bytes); }

    DeviceTensor(const DeviceTensor&) = delete;
    DeviceTensor& operator=(const DeviceTensor&) = delete;
};

// Values representable in BF16, so the reference sums exactly the operands
// the device reads.
vector<float> bf16_pattern(Index count, Index stride, Index period, float scale, float offset)
{
    vector<float> values(static_cast<size_t>(count));
    for (Index i = 0; i < count; ++i)
        values[static_cast<size_t>(i)] = bfloat16_to_float_host(float_to_bfloat16_host(
            scale * float((i * stride) % period) + offset));
    return values;
}

// The stored result is rounded once to BF16 on the staged route, so compare
// against the largest reference magnitude rather than element by element. The
// tuner may also keep a cuBLASLt kernel that rounds partial sums to BF16, whose
// error follows the sum of the terms' magnitudes: 1.3e-4 of it on an RTX 5070
// Ti, over 1% of an input delta whose terms cancel.
void expect_close(const vector<float>& measured, const vector<float>& expected,
                  const vector<float>& magnitudes, const string& what, const string& shape)
{
    float largest = 1.0f;
    for (const float value : expected) largest = max(largest, fabs(value));

    Index reported = 0;
    for (size_t i = 0; i < expected.size() && reported < 5; ++i)
        if (const float tolerance = max(1.0e-2f * largest, 3.0e-4f * magnitudes[i]);
            !(fabs(measured[i] - expected[i]) <= tolerance))
        {
            ++reported;
            EXPECT_NEAR(measured[i], expected[i], tolerance) << what << ' ' << shape << ", element " << i;
        }
}

void check_backward(Index rows, Index inputs, Index outputs, bool with_bias)
{
    const vector<float> input_host = bf16_pattern(rows * inputs, 7, 101, 0.01f, -0.5f);
    const vector<float> weight_host = bf16_pattern(inputs * outputs, 5, 17, 0.0625f, -0.5f);
    const vector<float> delta_host = bf16_pattern(rows * outputs, 3, 29, 0.03125f, -0.4375f);

    const DeviceTensor input(input_host, Type::BF16);
    const DeviceTensor weights(weight_host, Type::BF16);
    const DeviceTensor output_delta(delta_host, Type::BF16);
    const DeviceTensor weight_gradient(vector<float>(static_cast<size_t>(inputs * outputs), poison), Type::FP32);
    const DeviceTensor bias_gradient(vector<float>(static_cast<size_t>(outputs), poison), Type::FP32);
    const DeviceTensor input_delta(vector<float>(static_cast<size_t>(rows * inputs), poison), Type::BF16);

    TensorView input_delta_view = input_delta.view(Shape{rows, inputs});
    linear_backward(output_delta.view(Shape{rows, outputs}),
                    input.view(Shape{rows, inputs}),
                    weights.view(Shape{inputs, outputs}),
                    weight_gradient.view(Shape{inputs, outputs}),
                    with_bias ? bias_gradient.view(Shape{outputs}) : TensorView(),
                    input_delta_view);
    device::synchronize(device::get_compute_stream());

    vector<float> expected_weight_gradient(static_cast<size_t>(inputs * outputs), 0.0f);
    vector<float> expected_bias_gradient(static_cast<size_t>(outputs), 0.0f);
    vector<float> expected_input_delta(static_cast<size_t>(rows * inputs), 0.0f);
    vector<float> weight_magnitudes(expected_weight_gradient.size(), 0.0f);
    vector<float> bias_magnitudes(expected_bias_gradient.size(), 0.0f);
    vector<float> input_magnitudes(expected_input_delta.size(), 0.0f);

    for (Index row = 0; row < rows; ++row)
        for (Index output = 0; output < outputs; ++output)
        {
            const float delta = delta_host[static_cast<size_t>(row * outputs + output)];
            expected_bias_gradient[static_cast<size_t>(output)] += delta;
            bias_magnitudes[static_cast<size_t>(output)] += fabs(delta);

            for (Index feature = 0; feature < inputs; ++feature)
            {
                const size_t weight_index = static_cast<size_t>(feature * outputs + output);
                const size_t input_index = static_cast<size_t>(row * inputs + feature);
                const float weight_term = input_host[input_index] * delta;
                const float input_term = delta * weight_host[weight_index];
                expected_weight_gradient[weight_index] += weight_term;
                weight_magnitudes[weight_index] += fabs(weight_term);
                expected_input_delta[input_index] += input_term;
                input_magnitudes[input_index] += fabs(input_term);
            }
        }

    const string shape = "rows " + to_string(rows) + ", inputs " + to_string(inputs)
                       + ", outputs " + to_string(outputs) + (with_bias ? ", bias" : ", no bias");

    expect_close(weight_gradient.to_host(inputs * outputs), expected_weight_gradient, weight_magnitudes, "weight gradient", shape);
    expect_close(input_delta.to_host(rows * inputs), expected_input_delta, input_magnitudes, "input delta", shape);

    if (with_bias)
        expect_close(bias_gradient.to_host(outputs), expected_bias_gradient, bias_magnitudes, "bias gradient", shape);
}

#endif

}

// An output width that is not a multiple of eight, like a 14,730-word
// target vocabulary: 1,474 leaves the same remainder of two.
TEST(LinearBackwardWeightGradient, MisalignedOutputWidth)
{
#ifdef OPENNN_HAS_CUDA
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";

    check_backward(236, 64, 1474, true);
#else
    GTEST_SKIP() << "Built without CUDA.";
#endif
}

// A misaligned input width, like the 28 HIGGS features, at a reduction too
// short for the compact-gradient rule and at one long enough for it.
TEST(LinearBackwardWeightGradient, MisalignedInputWidth)
{
#ifdef OPENNN_HAS_CUDA
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";

    check_backward(256, 28, 1024, true);
    check_backward(2560, 28, 1024, true);
#else
    GTEST_SKIP() << "Built without CUDA.";
#endif
}

// Both widths misaligned and no bias: the staged store without the reduction.
TEST(LinearBackwardWeightGradient, MisalignedWidthsWithoutBias)
{
#ifdef OPENNN_HAS_CUDA
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";

    check_backward(100, 30, 50, false);
#else
    GTEST_SKIP() << "Built without CUDA.";
#endif
}

// Aligned widths keep the fused FP32 store with the BGRADA bias gradient.
TEST(LinearBackwardWeightGradient, AlignedWidths)
{
#ifdef OPENNN_HAS_CUDA
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";

    check_backward(256, 64, 256, true);
#else
    GTEST_SKIP() << "Built without CUDA.";
#endif
}
