// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

// linear_forward and linear_forward_transposed check one epilogue contract
// before anything runs: a bias epilogue needs a bias, a bias needs a bias
// epilogue, the auxiliary epilogues are CUDA-only, and BiasGradient, a
// backward epilogue, is refused. A bias epilogue reads the bias, and the CPU
// adds any bias it is given where CUDA adds only the epilogue's, so a call
// outside the contract would fail on the device or give the two devices
// different results.

#include "tests/common/pch.h"

#include <functional>
#include <string>
#include <vector>

#include "opennn/core/device_backend.h"
#include "opennn/core/tensor_operations.h"
#include "opennn/core/tensor_types.h"

using namespace opennn;

namespace
{

// A 2 x 3 input times 3 x 4 weights on one device, zeroed. The transposed
// weights view the same storage held [outputs, inputs].
struct LinearOperands
{
    explicit LinearOperands(Device device)
    {
        for (Buffer& buffer : buffers)
        {
            buffer.resize_bytes(Index(12 * sizeof(float)), device);
            buffer.setZero();
        }
        input = TensorView(buffers[0].data(), {2, 3}, Type::FP32, device);
        weights = TensorView(buffers[1].data(), {3, 4}, Type::FP32, device);
        transposed_weights = TensorView(buffers[1].data(), {4, 3}, Type::FP32, device);
        bias = TensorView(buffers[2].data(), {4}, Type::FP32, device);
        output = TensorView(buffers[3].data(), {2, 4}, Type::FP32, device);
    }

    Buffer buffers[4];
    TensorView input, weights, transposed_weights, bias, output;
};

}

// The call throws, and for the rule under test.
static void expect_contract_error(const function<void()>& call, const string& message)
{
    try
    {
        call();
        ADD_FAILURE() << "accepted; expected: " << message;
    }
    catch (const runtime_error& error)
    {
        EXPECT_NE(string(error.what()).find(message), string::npos) << error.what();
    }
}

static vector<Device> available_devices()
{
    return device::has_cuda_device() ? vector<Device>{Device::CPU, Device::CUDA} : vector<Device>{Device::CPU};
}

TEST(LinearEpilogueContract, BiasEpilogueNeedsBias)
{
    for (const Device device : available_devices())
    {
        SCOPED_TRACE(device == Device::CPU ? "cpu" : "cuda");
        LinearOperands x(device);
        const TensorView none;

        // linear_forward's default epilogue is Bias.
        expect_contract_error([&] { linear_forward(x.input, x.weights, none, x.output); },
                              "linear_forward: a bias epilogue needs a bias.");

        for (const LinearEpilogue epilogue : {LinearEpilogue::Bias, LinearEpilogue::ReluBias,
                                              LinearEpilogue::ReluAuxBias, LinearEpilogue::GeluAuxBias})
            expect_contract_error([&] { linear_forward(x.input, x.weights, none, x.output, epilogue); },
                                  "linear_forward: a bias epilogue needs a bias.");

        for (const LinearEpilogue epilogue : {LinearEpilogue::Bias, LinearEpilogue::ReluBias})
            expect_contract_error([&]
            {
                linear_forward_transposed(x.input, x.transposed_weights, x.output, {}, none, epilogue);
            }, "linear_forward_transposed: a bias epilogue needs a bias.");
    }
}

TEST(LinearEpilogueContract, BiasNeedsBiasEpilogue)
{
    for (const Device device : available_devices())
    {
        SCOPED_TRACE(device == Device::CPU ? "cpu" : "cuda");
        LinearOperands x(device);

        for (const LinearEpilogue epilogue : {LinearEpilogue::Default, LinearEpilogue::Relu})
        {
            expect_contract_error([&] { linear_forward(x.input, x.weights, x.bias, x.output, epilogue); },
                                  "linear_forward: a bias needs a bias epilogue.");
            expect_contract_error([&]
            {
                linear_forward_transposed(x.input, x.transposed_weights, x.output, {}, x.bias, epilogue);
            }, "linear_forward_transposed: a bias needs a bias epilogue.");
        }
    }
}

TEST(LinearEpilogueContract, WeightOrientationMustMatchTheInput)
{
    for (const Device device : available_devices())
    {
        SCOPED_TRACE(device == Device::CPU ? "cpu" : "cuda");
        LinearOperands x(device);
        expect_contract_error([&] { linear_forward(x.input, x.transposed_weights, x.bias, x.output); },
                              "linear_forward: input and weight feature dimensions do not match.");
        expect_contract_error([&] { linear_forward_transposed(x.input, x.weights, x.output); },
                              "linear_forward_transposed: input and weight feature dimensions do not match.");
    }
}

TEST(LinearEpilogueContract, AuxiliaryEpiloguesNeedCudaAndAnOutput)
{
    for (const Device device : available_devices())
    {
        SCOPED_TRACE(device == Device::CPU ? "cpu" : "cuda");
        LinearOperands x(device);
        expect_contract_error([&]
        {
            linear_forward(x.input, x.weights, x.bias, x.output, LinearEpilogue::Bias, &x.output);
        }, "linear_forward: auxiliary output requires an auxiliary epilogue.");

        for (const LinearEpilogue epilogue : {LinearEpilogue::ReluAuxBias, LinearEpilogue::GeluAuxBias})
        {
            expect_contract_error([&] { linear_forward(x.input, x.weights, x.bias, x.output, epilogue); },
                                  device == Device::CPU
                                      ? "linear_forward: the auxiliary epilogues are CUDA-only."
                                      : "linear_forward: an auxiliary epilogue needs an auxiliary output.");
            expect_contract_error([&]
            {
                linear_forward_transposed(x.input, x.transposed_weights, x.output, {}, x.bias, epilogue);
            }, "linear_forward_transposed: only bias and ReLU epilogues are supported.");
        }
    }
}

// BiasGradient is linear_backward's epilogue, which writes the bias gradient
// through the bias pointer: no forward product takes it, with a bias or
// without one.
TEST(LinearEpilogueContract, BiasGradientIsABackwardEpilogue)
{
    for (const Device device : available_devices())
    {
        SCOPED_TRACE(device == Device::CPU ? "cpu" : "cuda");
        LinearOperands x(device);

        for (const TensorView& bias : {TensorView{}, x.bias})
        {
            expect_contract_error([&]
            {
                linear_forward(x.input, x.weights, bias, x.output, LinearEpilogue::BiasGradient);
            }, "linear_forward: BiasGradient is a backward epilogue.");
            expect_contract_error([&]
            {
                linear_forward_transposed(x.input, x.transposed_weights, x.output, {}, bias,
                                          LinearEpilogue::BiasGradient);
            }, "linear_forward_transposed: only bias and ReLU epilogues are supported.");
        }
    }
}
