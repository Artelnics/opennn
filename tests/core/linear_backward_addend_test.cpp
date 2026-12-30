// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

// On the CPU, linear_backward with an addend writes
// input_delta = output_delta * weights^T + addend: the input delta of a Dense
// layer that folds in the delta of the other consumer of its input
// (BackPropagation::plan_delta_addends). The MKL route declines an addend, so
// Eigen runs every case here. The shapes take Eigen's blocked product, one of
// them with a contraction long enough for several depth panels and one with
// rank-3 inputs, which are flattened. input_delta is poisoned first, so a
// product accumulated onto it instead of onto the addend cannot pass.

#include "tests/common/pch.h"

#include "opennn/core/tensor_operations.h"
#include "opennn/core/tensor_types.h"

using namespace opennn;

using MatrixRD = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

// Values in [-0.5, 0.5), a different sequence for each seed.
static void fill_pattern(MatrixR& values, Index seed)
{
    for (Index i = 0; i < values.size(); ++i)
        values.data()[i] = float((i * 37 + seed * 53) % 101) / 101.0f - 0.5f;
}

static void expect_input_delta_with_addend(const Shape& input_shape, const Shape& output_shape)
{
    const Index inputs = input_shape.back();
    const Index outputs = output_shape.back();
    const Index rows = input_shape.size() / inputs;
    ASSERT_EQ(output_shape.size() / outputs, rows);

    MatrixR input(rows, inputs);
    MatrixR weights(inputs, outputs);
    MatrixR output_delta(rows, outputs);
    MatrixR addend(rows, inputs);
    fill_pattern(input, 1);
    fill_pattern(weights, 2);
    fill_pattern(output_delta, 3);
    fill_pattern(addend, 4);

    MatrixR weight_gradient(inputs, outputs);
    MatrixR input_delta(rows, inputs);
    weight_gradient.setConstant(1.0e6f);
    input_delta.setConstant(1.0e6f);

    TensorView input_view(input.data(), input_shape);
    TensorView weights_view(weights.data(), {inputs, outputs});
    TensorView output_delta_view(output_delta.data(), output_shape);
    TensorView weight_gradient_view(weight_gradient.data(), {inputs, outputs});
    TensorView input_delta_view(input_delta.data(), input_shape);
    const TensorView addend_view(addend.data(), input_shape);
    const TensorView no_bias_gradient;

    linear_backward(output_delta_view, input_view, weights_view, weight_gradient_view, no_bias_gradient,
                    input_delta_view, false, {.addend = &addend_view});

    // The references in double, so only the float results carry rounding.
    const MatrixRD expected_input_delta =
        output_delta.cast<double>() * weights.cast<double>().transpose() + addend.cast<double>();
    const MatrixRD expected_weight_gradient = input.cast<double>().transpose() * output_delta.cast<double>();

    const double input_delta_tolerance = 1.0e-5 * (1.0 + expected_input_delta.cwiseAbs().maxCoeff());
    const double weight_gradient_tolerance = 1.0e-5 * (1.0 + expected_weight_gradient.cwiseAbs().maxCoeff());

    EXPECT_LT((input_delta.cast<double>() - expected_input_delta).cwiseAbs().maxCoeff(), input_delta_tolerance)
        << "input delta, " << rows << " x " << inputs << " from " << outputs << " outputs";
    EXPECT_LT((weight_gradient.cast<double>() - expected_weight_gradient).cwiseAbs().maxCoeff(),
              weight_gradient_tolerance)
        << "weight gradient, " << inputs << " x " << outputs << " over " << rows << " rows";

    // Frozen projections still fold in the other consumer's delta exactly once.
    input_delta.setConstant(1.0e6f);
    bool fused = true;
    linear_backward(output_delta_view, input_view, weights_view, {}, {}, input_delta_view, false,
                    {.addend = &addend_view, .fused_input_relu = &fused});
    EXPECT_FALSE(fused);
    EXPECT_LT((input_delta.cast<double>() - expected_input_delta).cwiseAbs().maxCoeff(), input_delta_tolerance);
}

TEST(LinearBackwardAddendTest, InputDeltaIsTheProductPlusTheAddend)
{
    expect_input_delta_with_addend({96, 80}, {96, 72});
}

TEST(LinearBackwardAddendTest, LongContraction)
{
    expect_input_delta_with_addend({33, 17}, {33, 600});
}

TEST(LinearBackwardAddendTest, Rank3InputsAreFlattened)
{
    expect_input_delta_with_addend({4, 6, 40}, {4, 6, 24});
}
