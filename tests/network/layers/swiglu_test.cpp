// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"
#include "tests/common/numerical_derivatives.h"

#include "opennn/core/tensor_types.h"
#include "opennn/dataset/tabular_dataset.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/network/network.h"
#include "opennn/training/loss.h"

using namespace opennn;

// SwiGLU(gate, up) = SiLU(gate) * up, written out separately from the
// implementation so a change to both at once is what it takes to fool this.
static double reference_swiglu(double gate, double up)
{
    const double sigmoid = 1.0 / (1.0 + exp(-gate));

    return gate * sigmoid * up;
}

// A gated Dense with one input and no bias: fed a 1, its gate and up products
// are the rows of its two weight matrices, so SwiGLU sees the given values.
static void build_gated_identity(Network& network, const VectorR& gate, const VectorR& up)
{
    auto dense = make_unique<opennn::Dense>(Shape{1}, Shape{gate.size()}, "Identity",
                                            BatchNormalization::No, "gate_up");
    dense->set_use_bias(false);
    dense->set_gated(true);
    network.add_layer(std::move(dense));
    network.compile();

    auto& views = network.get_layer(Index(0))->get_parameter_views();
    ASSERT_EQ(views.size(), size_t(2));
    views[0].as_vector() = gate;
    views[1].as_vector() = up;
}

TEST(SwiGluTest, ForwardMatchesTheClosedForm)
{
    VectorR gate(7);
    VectorR up(7);

    // Spans both signs and zero: SiLU is not symmetric and the negative tail is
    // where a sign slip hides.
    gate << -6.0f, -1.5f, -0.25f, 0.0f, 0.25f, 1.5f, 6.0f;
    up   <<  2.0f,  0.5f, -1.0f,  3.0f, -0.75f, 1.25f, -2.5f;

    Network network;
    build_gated_identity(network, gate, up);

    const MatrixR input = MatrixR::Ones(1, 1);
    const MatrixR outputs = network.calculate_outputs(input);

    for (Index i = 0; i < gate.size(); ++i)
        EXPECT_NEAR(outputs(0, i), float(reference_swiglu(gate(i), up(i))), 1.0e-5f)
            << "at index " << i;
}

TEST(SwiGluTest, GradientMatchesCentralDifferences)
{
    VectorR gate(5);
    VectorR up(5);

    gate << -2.0f, -0.5f, 0.0f, 0.75f, 3.0f;
    up   <<  1.5f,  2.0f, -1.0f, 0.5f, -2.0f;

    VectorR output_delta = VectorR::Constant(5, 1.0f);
    output_delta(1) = -2.0f;
    output_delta(3) = 0.5f;

    Network network;
    build_gated_identity(network, gate, up);

    // One sample of input 1 and targets output - delta: the mean squared
    // error's delta is the given one, and each weight's gradient is its
    // SwiGLU derivative times it.
    MatrixR data(1, 1 + gate.size());
    data(0, 0) = 1.0f;
    for (Index i = 0; i < gate.size(); ++i)
        data(0, 1 + i) = float(reference_swiglu(gate(i), up(i))) - output_delta(i);

    TabularDataset dataset(1, Shape{1}, Shape{gate.size()});
    dataset.set_data(data);
    dataset.set_sample_roles("Training");

    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);

    const VectorR gradient = calculate_gradient(loss);

    const auto& views = network.get_layer(Index(0))->get_parameter_views();
    const Index gate_offset = views[0].as<float>() - network.get_parameters_data();
    const Index up_offset = views[1].as<float>() - network.get_parameters_data();

    constexpr double step = 1.0e-4;

    for (Index i = 0; i < gate.size(); ++i)
    {
        const double d_gate =
            (reference_swiglu(gate(i) + step, up(i)) - reference_swiglu(gate(i) - step, up(i)))
            / (2.0 * step);

        const double d_up =
            (reference_swiglu(gate(i), up(i) + step) - reference_swiglu(gate(i), up(i) - step))
            / (2.0 * step);

        EXPECT_NEAR(gradient(gate_offset + i), float(d_gate * output_delta(i)), 1.0e-3f)
            << "gate gradient at index " << i;
        EXPECT_NEAR(gradient(up_offset + i), float(d_up * output_delta(i)), 1.0e-4f)
            << "up gradient at index " << i;
    }
}
