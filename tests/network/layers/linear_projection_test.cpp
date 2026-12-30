// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"

#include "opennn/network/layers/dense_layer.h"
#include "opennn/network/layers/linear_projection.h"

using namespace opennn;

static constexpr Index input_features = 3;
static constexpr Index output_features = 2;

TEST(LinearProjectionTest, BiasComesFirstInTheParameterSpecs)
{
    const opennn::Dense dense({input_features}, {output_features});
    const auto specs = dense.get_parameter_specs();

    ASSERT_EQ(specs.size(), 2u);
    EXPECT_EQ(specs[0].shape, (Shape{output_features}));
    EXPECT_EQ(specs[1].shape, (Shape{input_features, output_features}));
}

TEST(LinearProjectionTest, WithoutBiasTheWeightsAreTheOnlySlot)
{
    opennn::Dense dense({input_features}, {output_features});
    dense.set_use_bias(false);
    const auto specs = dense.get_parameter_specs();

    ASSERT_EQ(specs.size(), 1u);
    EXPECT_EQ(specs[0].shape, (Shape{input_features, output_features}));
}

TEST(LinearProjectionTest, LinkParametersBindsInSpecOrder)
{
    VectorR bias = VectorR::Zero(output_features);
    MatrixR weights = MatrixR::Zero(input_features, output_features);
    const TensorView bias_view(bias.data(), {output_features});
    const TensorView weight_view(weights.data(), {input_features, output_features});

    opennn::Dense dense({input_features}, {output_features});
    const LinearProjection& projection = dense.get_projection();
    dense.link_parameters(std::array{bias_view, weight_view});
    EXPECT_EQ(projection.bias.get_data(), bias.data());
    EXPECT_EQ(projection.weights.get_data(), weights.data());

    dense.set_use_bias(false);
    dense.link_parameters(std::array{weight_view});
    EXPECT_EQ(projection.weights.get_data(), weights.data());
    EXPECT_TRUE(projection.bias.empty());
}

TEST(LinearProjectionTest, TiedProjectionsOwnNothingToInitialise)
{
    MatrixR weights = MatrixR::Ones(input_features, output_features);
    LinearProjection projection;
    projection.set(input_features, output_features);
    projection.use_bias = false;
    EXPECT_FALSE(projection.owns_initializable_weights());

    projection.weights = TensorView(weights.data(), {input_features, output_features});
    EXPECT_TRUE(projection.owns_initializable_weights());

    projection.tied_transposed = true;
    EXPECT_FALSE(projection.owns_initializable_weights());
    projection.set_parameters_glorot();
    EXPECT_TRUE(weights.isOnes());
}

TEST(LinearProjectionTest, GlorotInitialisationStaysInsideItsLimit)
{
    MatrixR weights = MatrixR::Zero(input_features, output_features);
    VectorR bias = VectorR::Constant(output_features, 7.0f);
    opennn::Dense dense({input_features}, {output_features});
    dense.link_parameters(std::array{TensorView(bias.data(), {output_features}),
                                     TensorView(weights.data(), {input_features, output_features})});

    dense.set_parameters_glorot();

    const float limit = sqrt(6.0f / float(input_features + output_features));
    EXPECT_GT(weights.cwiseAbs().maxCoeff(), 0.0f);
    EXPECT_LE(weights.cwiseAbs().maxCoeff(), limit + 1.0e-5f);
    EXPECT_EQ(bias.cwiseAbs().maxCoeff(), 0.0f);
}
