// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"

#include "opennn/core/configuration.h"
#include "opennn/core/tensor_operations.h"
#include "opennn/core/tensor_types.h"
#include "opennn/network/forward_propagation.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/network/network.h"

using namespace opennn;

namespace
{

// Selects a BLAS for one test and puts the previous one back.
struct ScopedBlas
{
    explicit ScopedBlas(Blas blas) : previous(Configuration::instance().get_blas())
    {
        Configuration::instance().set_blas(blas);
    }

    ~ScopedBlas() { Configuration::instance().set_blas(previous); }

    Blas previous;
};

// A dense ReLU forward large enough for the CPU to share it out over threads,
// against the definition. Under Blas::Mkl the rows go to the workers in guided
// shares, each running its GEMM and then the bias and the ReLU on its own rows
// (blocked_linear_forward in tensor_operations.cpp), so a share placed at the
// wrong offset shows up past the first rows: the rows checked are spread over
// the whole batch, the last one included.
//
// MKL and Eigen sum in their own order, not the reference's, so this asks for
// agreement with the definition to a tolerance, not to the bit.
void expect_large_batch_forward_matches_the_definition()
{
    const Index batch = 8192;
    const Index inputs_number = 1024;
    const Index outputs_number = 1024;

    Network network;
    network.add_layer(make_unique<opennn::Dense>(Shape{inputs_number}, Shape{outputs_number}, "ReLU"));
    network.compile();
    network.set_parameters_glorot();

    const MatrixR inputs_host = MatrixR::Random(batch, inputs_number);
    const TensorView input_view(const_cast<float*>(inputs_host.data()),
                                Shape{batch, inputs_number}, Type::FP32);

    ForwardPropagation forward_propagation(batch, &network);
    network.forward_propagate({input_view}, forward_propagation, ForwardPropagationMode::Inference);

    const MatrixMap outputs = forward_propagation.get_outputs().as_matrix();

    // A Dense keeps its parameters as views; take them by rank rather than by
    // position, which is not part of the contract.
    const vector<TensorView>& parameters = network.get_layer(0)->get_parameter_views();

    const TensorView* weight_view = nullptr;
    const TensorView* bias_view = nullptr;

    for (const TensorView& parameter : parameters)
    {
        if (parameter.get_shape().get_rank() == 2) weight_view = &parameter;
        if (parameter.get_shape().get_rank() == 1) bias_view = &parameter;
    }

    ASSERT_NE(weight_view, nullptr);
    ASSERT_NE(bias_view, nullptr);

    const MatrixMap weights = weight_view->as_matrix();
    const float* const bias = bias_view->as<float>();

    ASSERT_EQ(weights.rows(), inputs_number);
    ASSERT_EQ(weights.cols(), outputs_number);

    // Only a few rows: the reference is the whole point, so it is computed the
    // slow, obvious way.
    const Index checked_rows = 16;

    for (Index checked = 0; checked < checked_rows; ++checked)
    {
        const Index row = checked * (batch - 1) / (checked_rows - 1);
        const MatrixR reference = (inputs_host.row(row) * weights).eval();

        for (Index column = 0; column < outputs_number; ++column)
        {
            const float expected = max(0.0f, reference(0, column) + bias[column]);
            const float tolerance = 1.0e-3f * max(1.0f, abs(expected));

            ASSERT_NEAR(outputs(row, column), expected, tolerance)
                << "row " << row << " column " << column;
        }
    }
}

} // namespace

TEST(LargeBatchDenseForwardTest, EigenMatchesTheDefinition)
{
    const ScopedBlas blas(Blas::Eigen);

    expect_large_batch_forward_matches_the_definition();
}

TEST(LargeBatchDenseForwardTest, MklMatchesTheDefinition)
{
    if (!blas_mkl_available()) GTEST_SKIP() << "this build has no MKL kernels";

    const ScopedBlas blas(Blas::Mkl);

    expect_large_batch_forward_matches_the_definition();
}

TEST(LargeBatchDenseBackwardTest, MklHandlesPartialTilesAndAccumulation)
{
    if (!blas_mkl_available()) GTEST_SKIP() << "this build has no MKL kernels";
    const ScopedBlas blas(Blas::Mkl);

    // Both products exceed the parallel threshold and end in partial blocks.
    constexpr Index rows = 1025, inputs = 257, outputs = 259;
    MatrixR x(rows, inputs), w(inputs, outputs), dy(rows, outputs);
    for (MatrixR* matrix : {&x, &w, &dy})
        for (Index i = 0; i < matrix->size(); ++i)
            matrix->data()[i] = float(i % 13 - 6);

    MatrixR dw(inputs, outputs), dx = MatrixR::Ones(rows, inputs);
    const MatrixR expected_dw = x.transpose() * dy;
    const MatrixR expected_dx = dy * w.transpose();
    TensorView input_delta(dx.data(), {rows, inputs});
    for (const bool accumulate : {false, true})
    {
        dw.setConstant(numeric_limits<float>::quiet_NaN());
        linear_backward({dy.data(), {rows, outputs}}, {x.data(), {rows, inputs}},
                        {w.data(), {inputs, outputs}}, {dw.data(), {inputs, outputs}}, {},
                        input_delta, accumulate);
        EXPECT_TRUE(dw == expected_dw);
        EXPECT_TRUE(dx == (accumulate ? 2.0f : 1.0f) * expected_dx);
    }

    linear_backward({dy.data(), {rows, outputs}}, {x.data(), {rows, inputs}},
                    {w.data(), {inputs, outputs}}, {}, {}, input_delta, true);
    EXPECT_TRUE(dx == 3.0f * expected_dx);
}
