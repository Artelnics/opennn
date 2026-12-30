// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

// A bf16 dense forward whose contraction is at most 32 runs
// small_k_linear_forward_cuda (opennn/core/cuda/kernel_linear.cu)
// instead of cuBLASLt: the layer is an output write, and the kernel keeps it
// near the write floor. The arithmetic is the same fp32 accumulation, so the
// test compares against a host reference at bf16 tolerance.
//
// What needs a test is the tiling. Rows are worked 64 at a time, 16 per
// warp, in a grid-stride loop over whole columns of tiles, so the row counts
// here cover a single partial tile, tiles with a ragged last one, more tiles
// than resident blocks, and the row-chunked forward above 16,384 rows. The
// contraction is padded to 32 with zeros, so it is exercised at the HIGGS
// width, at the pad boundary, and at the narrowest even width. The kernel
// declines what it does not cover - fp32, an odd contraction, an output
// width that is not a multiple of 64 - and cuBLASLt must then give the same
// answer, which the last cases check. The kernel straight from device views,
// with an fp32 bias and writing the ReLU mask, is tested in
// linear_kernels_test.cpp.

#include "tests/common/pch.h"

#include "opennn/core/configuration.h"
#include "opennn/core/device_backend.h"
#include "opennn/core/tensor_operations.h"
#include "opennn/core/tensor_types.h"
#include "opennn/network/forward_propagation.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/network/network.h"

using namespace opennn;

namespace
{

const TensorView* find_parameter(const vector<TensorView>& parameters, size_t rank)
{
    for (const TensorView& parameter : parameters)
        if (parameter.get_shape().get_rank() == rank) return &parameter;
    return nullptr;
}

void check_forward(Index rows, Index features, Index outputs, const string& activation,
                   Type precision, float tolerance)
{
    Configuration::instance().set(Device::CUDA, precision);

    Network network;
    network.add_layer(make_unique<opennn::Dense>(Shape{features}, Shape{outputs}, activation));
    network.compile();
    network.set_parameters_glorot();
    network.copy_parameters_device();

    const vector<TensorView>& parameters = network.get_layer(0)->get_parameter_views();
    const TensorView* weights = find_parameter(parameters, 2);
    const TensorView* bias = find_parameter(parameters, 1);
    ASSERT_NE(weights, nullptr);
    ASSERT_NE(bias, nullptr);

    vector<float> weight_host(static_cast<size_t>(features * outputs), 0.0f);
    vector<float> bias_host(static_cast<size_t>(outputs), 0.0f);
    copy_device_to_host_float(weights->get_data(), weights->get_type(), features * outputs,
                              weight_host.data(), device::get_compute_stream());
    copy_device_to_host_float(bias->get_data(), bias->get_type(), outputs,
                              bias_host.data(), device::get_compute_stream());
    device::synchronize(device::get_compute_stream());

    // Every row distinct, so a row written from the wrong tile cannot pass by
    // coincidence, and a mix of signs so the ReLU clamps some of the output.
    MatrixR inputs(rows, features);
    for (Index row = 0; row < rows; ++row)
        for (Index feature = 0; feature < features; ++feature)
            inputs(row, feature) = 0.01f * float((row * 7 + feature * 13) % 101) - 0.5f;

    const TensorView input_view(const_cast<float*>(inputs.data()),
                                Shape{rows, features}, Type::FP32);

    ForwardPropagation forward_propagation(rows, &network);
    network.forward_propagate({input_view}, forward_propagation, ForwardPropagationMode::Inference);

    const TensorView& output = forward_propagation.get_outputs();
    vector<float> measured(static_cast<size_t>(rows * outputs), 0.0f);
    copy_device_to_host_float(output.get_data(), output.get_type(), rows * outputs,
                              measured.data(), device::get_compute_stream());
    device::synchronize(device::get_compute_stream());

    Index reported = 0;
    for (Index row = 0; row < rows && reported < 5; ++row)
        for (Index column = 0; column < outputs; ++column)
        {
            float expected = bias_host[static_cast<size_t>(column)];
            for (Index feature = 0; feature < features; ++feature)
                expected += inputs(row, feature)
                          * weight_host[static_cast<size_t>(feature * outputs + column)];
            if (activation == "ReLU") expected = expected > 0.0f ? expected : 0.0f;

            const float got = measured[static_cast<size_t>(row * outputs + column)];
            if (fabs(got - expected) > tolerance)
            {
                ++reported;
                EXPECT_NEAR(got, expected, tolerance)
                    << "rows " << rows << ", features " << features << ", outputs " << outputs
                    << ", row " << row << ", column " << column;
                break;
            }
        }
}

}

// Rows are worked 64 at a time: one tile with 24 rows past the end and three
// of the four warps idle (40); fifteen full tiles and a 40-row one, fewer
// tiles than blocks (1000); the benchmark shape, more tiles than resident
// blocks, so blocks loop (8192); two chunks of the row-chunked forward, the
// second partial (20,000). Then the contraction at the pad boundary and at
// the narrowest even width, with a bias-only epilogue (the activation is not
// fused), and the shapes the kernel declines -- an odd contraction, outputs
// not a multiple of 64, fp32 -- which fall through to cuBLASLt.
TEST(SmallKLinear, DenseForwardMatchesHost)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";

    struct Case { Index rows, features, outputs; const char* activation; Type precision; float tolerance; };
    const vector<Case> cases = {
        {40, 28, 1024, "ReLU", Type::BF16, 4e-2f},
        {1000, 28, 1024, "ReLU", Type::BF16, 4e-2f},
        {8192, 28, 1024, "ReLU", Type::BF16, 4e-2f},
        {20000, 28, 256, "ReLU", Type::BF16, 4e-2f},
        {777, 32, 64, "ReLU", Type::BF16, 4e-2f},
        {777, 2, 128, "Identity", Type::BF16, 4e-2f},
        {1000, 27, 1024, "ReLU", Type::BF16, 4e-2f},
        {1000, 28, 96, "ReLU", Type::BF16, 4e-2f},
        {1000, 28, 1024, "ReLU", Type::FP32, 1e-4f},
    };

    for (const Case& c : cases)
        check_forward(c.rows, c.features, c.outputs, c.activation, c.precision, c.tolerance);
}
