// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"

#include "opennn/core/random_utilities.h"
#include "opennn/core/tensor_types.h"
#include "opennn/dataset/dataset.h"
#include "opennn/dataset/tabular_dataset.h"
#include "opennn/core/scaling.h"
#include "opennn/core/statistics.h"
#include "opennn/core/tensor_operations.h"
#include "opennn/network/layers/scaling_layer.h"

using namespace opennn;

namespace
{

// Scales every input column the way training batches do, fitted on all the samples.
MatrixR scale_like_training(TabularDataset& dataset, const string& scaler, FeatureScaling* fitted = nullptr)
{
    dataset.set_variable_scalers(scaler);
    dataset.set_sample_roles("Training");

    const Index inputs_number = dataset.get_features_number(VariableRole::Input);
    const FeatureScaling scaling = dataset.prepare_training_scaling(VariableRole::Input, FeatureScaling{}, inputs_number);
    if (fitted) *fitted = scaling;

    MatrixR batch(dataset.get_samples_number(), inputs_number);
    dataset.fill_inputs(dataset.get_sample_indices("Training"), dataset.get_feature_indices(VariableRole::Input),
                        batch.data(), FillMode::Training);
    return batch;
}

// Undoes a scaling with an Unscaling layer.
MatrixR unscale(MatrixR batch, const FeatureScaling& scaling)
{
    Scaling layer(Scaling::Direction::Inverse, Shape{batch.cols()});
    layer.set_feature_scaling(scaling);
    layer.link_states(nullptr, Device::CPU);
    TensorView view(batch.data(), {batch.rows(), batch.cols()});
    layer.apply(view, view);
    return batch;
}

// Scales with the per-batch training transform and undoes it again.
MatrixR round_trip(const MatrixR& matrix, const string& scaler)
{
    TabularDataset dataset(matrix.rows(), { matrix.cols() }, { 0 });
    dataset.set_data(matrix);
    FeatureScaling fitted;
    const MatrixR scaled = scale_like_training(dataset, scaler, &fitted);
    return unscale(scaled, fitted);
}

}

TEST(ScalingTest, ScaleDataMeanStandardDeviation)
{
    const Index samples_number = random_integer(10, 19);

    MatrixR data(samples_number, 1);
    data.setRandom();

    TabularDataset dataset(samples_number, { 1 }, { 0 });
    dataset.set_data(data);

    const vector<Descriptives> scaled = descriptives(scale_like_training(dataset, "MeanStandardDeviation"));

    EXPECT_NEAR(scaled[0].mean, type(0), EPSILON);
    EXPECT_NEAR(scaled[0].standard_deviation, type(1), EPSILON);
}

TEST(ScalingTest, ScaleDataMinimumMaximum)
{
    const Index samples_number = random_integer(10, 19);

    MatrixR matrix(samples_number, 1);
    matrix.setRandom();

    TabularDataset dataset(samples_number, { 1 }, { 0 });
    dataset.set_data(matrix);

    const vector<Descriptives> scaled = descriptives(scale_like_training(dataset, "MinimumMaximum"));

    EXPECT_NEAR(scaled[0].minimum, type(-1.0), EPSILON);
    EXPECT_NEAR(scaled[0].maximum, type(1.0), EPSILON);
}

TEST(ScalingTest, ScaleDataNoScaling2d)
{
    const Index samples_number = random_integer(1, 10);

    MatrixR matrix(samples_number, samples_number);
    matrix.setRandom();

    TabularDataset dataset(samples_number, { samples_number }, { 0 });
    dataset.set_data(matrix);

    const MatrixR scaled_matrix = scale_like_training(dataset, "None");

    EXPECT_TRUE(scaled_matrix == matrix);
    EXPECT_TRUE(dataset.get_data() == matrix);
}

TEST(ScalingTest, ScaleDataStandardDeviation)
{
    const Index samples_number = random_integer(10, 19);

    MatrixR matrix(samples_number, 1);
    matrix.setRandom();

    TabularDataset dataset(samples_number, { 1 }, { 0 });
    dataset.set_data(matrix);

    const vector<Descriptives> scaled = descriptives(scale_like_training(dataset, "StandardDeviation"));

    EXPECT_NEAR(abs(scaled[0].standard_deviation), type(1), EPSILON);
}

TEST(ScalingTest, ScaleDataLogarithmic)
{
    const Index samples_number = random_integer(10, 19);

    MatrixR matrix(samples_number, 1);
    matrix.setRandom();
    matrix.array() = matrix.array().abs() + 1.0f;

    TabularDataset dataset(samples_number, { 1 }, { 0 });
    dataset.set_data(matrix);

    const MatrixR scaled_matrix = scale_like_training(dataset, "Logarithm");

    EXPECT_LT((scaled_matrix.array() - matrix.array().log()).abs().maxCoeff(), type(1e-4));
}

TEST(ScalingTest, UnscaleDataMeanStandardDeviation)
{
    const Index samples_number = random_integer(1, 10);

    MatrixR matrix(samples_number, samples_number);
    matrix.setRandom();

    const MatrixR unscaled_matrix = round_trip(matrix, "MeanStandardDeviation");

    // A scale/unscale round trip is a subtract, a divide, a multiply and an add:
    // the residue is a few ULP of the data magnitude, not zero.
    EXPECT_LT((matrix - unscaled_matrix).array().abs().maxCoeff(),
              8.0f * EPSILON * max(1.0f, matrix.array().abs().maxCoeff()));
}

TEST(ScalingTest, UnscaleDataMinimumMaximum)
{
    const Index samples_number = random_integer(1, 10);

    MatrixR matrix(samples_number, samples_number);
    matrix.setRandom();

    const MatrixR unscaled_matrix = round_trip(matrix, "MinimumMaximum");

    // Same few-ULP round-trip residue as the MeanStandardDeviation case above.
    EXPECT_LT((matrix - unscaled_matrix).array().abs().maxCoeff(),
              8.0f * EPSILON * max(1.0f, matrix.array().abs().maxCoeff()));
}

TEST(ScalingTest, UnscaleDataNoScaling2d)
{
    const Index samples_number = random_integer(1, 10);

    MatrixR matrix(samples_number, samples_number);
    matrix.setRandom();

    EXPECT_TRUE(round_trip(matrix, "None") == matrix);
}

TEST(ScalingTest, UnscaleDataStandardDeviation)
{
    const Index samples_number = random_integer(2, 11);

    MatrixR matrix(samples_number, samples_number);
    matrix.setRandom();

    const MatrixR unscaled_matrix = round_trip(matrix, "StandardDeviation");

    EXPECT_LT((matrix - unscaled_matrix).array().abs().maxCoeff(), type(1e-4));
}

TEST(ScalingTest, UnscaleDataLogarithmic)
{
    const Index samples_number = random_integer(1, 10);

    MatrixR matrix(samples_number, samples_number);
    matrix.setRandom();
    matrix.array() = matrix.array().abs() + 1.0f;

    const MatrixR unscaled_matrix = round_trip(matrix, "Logarithm");

    EXPECT_LT((matrix - unscaled_matrix).array().abs().maxCoeff(), type(1e-4));
}

TEST(ScalingTest, ScaleLogarithmicClampsNonPositiveValues)
{
    MatrixR matrix(3, 1);
    matrix << type(-2), type(0), type(3);

    TabularDataset dataset(3, { 1 }, { 0 });
    dataset.set_data(matrix);

    const MatrixR scaled = scale_like_training(dataset, "Logarithm");

    EXPECT_NEAR(scaled(0, 0), std::log(EPSILON), 1e-5f);
    EXPECT_NEAR(scaled(1, 0), std::log(EPSILON), 1e-5f);
    EXPECT_NEAR(scaled(2, 0), std::log(3.0f), 1e-5f);

    EXPECT_TRUE(scaled.array().isFinite().all());
}

TEST(ScalingTest, ConstantStandardDeviationColumnScalesToZeroAndUnscalesToItsMean)
{
    MatrixR matrix(3, 1);
    matrix << type(1), type(1), type(1);

    TabularDataset dataset(3, { 1 }, { 0 });
    dataset.set_data(matrix);

    FeatureScaling fitted;
    const MatrixR scaled = scale_like_training(dataset, "StandardDeviation", &fitted);
    ASSERT_NEAR(fitted.descriptives[0].standard_deviation, type(0), 1e-6);
    EXPECT_TRUE(scaled.isZero(0.0f));

    const MatrixR unscaled = unscale(scaled, fitted);

    EXPECT_NEAR(unscaled(0, 0), type(1), 1e-6);
    EXPECT_NEAR(unscaled(1, 0), type(1), 1e-6);
    EXPECT_NEAR(unscaled(2, 0), type(1), 1e-6);

    EXPECT_TRUE(unscaled.array().isFinite().all());
}

TEST(ScalingTest, StandardDeviationInverseMatchesTheAffineFormAroundTheThreshold)
{
    const MatrixR values = MatrixR::Constant(1, 3, 8388608.0f);
    // With a mean of 7, deviations up to 7 * EPSILON describe a constant feature.
    const float threshold = 7 * EPSILON;
    const float above = nextafter(threshold, 1.0f);
    const vector<Descriptives> stats = {{0, 0, 7, nextafter(threshold, 0.0f)}, {0, 0, 7, threshold}, {0, 0, 7, above}};
    const FeatureScaling config{stats, vector<ScalerMethod>(3, ScalerMethod::StandardDeviation)};

    const MatrixR unscaled = unscale(values, config);
    EXPECT_FLOAT_EQ(unscaled(0, 0), 7.0f);
    EXPECT_FLOAT_EQ(unscaled(0, 1), 7.0f);
    EXPECT_FLOAT_EQ(unscaled(0, 2), values(0, 2) * above);

    vector<float> slopes, offsets;
    for (const Descriptives& descriptives : stats)
    {
        const AffineMap affine = scaling_affine(true, ScalerMethod::StandardDeviation, descriptives,
                                                config.min_range, config.max_range);
        slopes.push_back(affine.slope);
        offsets.push_back(affine.offset);
    }
    EXPECT_EQ(slopes, (vector<float>{0, 0, above}));
    EXPECT_EQ(offsets, (vector<float>{7, 7, 0}));
}

// The constant threshold follows the feature's magnitude: values around 1e-8 still vary.
TEST(ScalingTest, FeatureOfMagnitudeOneHundredMillionthIsNotConstant)
{
    MatrixR matrix(3, 1);
    matrix << type(1e-8), type(2e-8), type(3e-8);

    for (const string scaler : {"MinimumMaximum", "MeanStandardDeviation"})
    {
        SCOPED_TRACE(scaler);
        TabularDataset dataset(3, { 1 }, { 0 });
        dataset.set_data(matrix);

        FeatureScaling fitted;
        const MatrixR scaled = scale_like_training(dataset, scaler, &fitted);
        EXPECT_NEAR(scaled(0, 0), type(-1), 1e-5);
        EXPECT_NEAR(scaled(1, 0), type(0), 1e-5);
        EXPECT_NEAR(scaled(2, 0), type(1), 1e-5);

        const auto [centers, divisors, multipliers, offsets, logarithmic] = fitted.export_factors(false);
        EXPECT_NE(multipliers[0], 0.0f);
        EXPECT_TRUE(unscale(scaled, fitted).isApprox(matrix, 1e-4f));
    }
}

TEST(ScalingTest, ScaleValueMinimumMaximumUsesMinusOneOneRange)
{
    Descriptives descriptives;
    descriptives.minimum = type(2);
    descriptives.maximum = type(6);

    EXPECT_NEAR(scale_value(ScalerMethod::MinimumMaximum, descriptives, type(2)), type(-1), 1e-6);
    EXPECT_NEAR(scale_value(ScalerMethod::MinimumMaximum, descriptives, type(4)), type(0), 1e-6);
    EXPECT_NEAR(scale_value(ScalerMethod::MinimumMaximum, descriptives, type(6)), type(1), 1e-6);

    Descriptives constant;
    constant.minimum = type(3);
    constant.maximum = type(3);

    EXPECT_NEAR(scale_value(ScalerMethod::MinimumMaximum, constant, type(3)), type(0), 1e-6);
}

TEST(ScalingTest, ScaleValueGuardsDegenerateDeviationToZero)
{
    Descriptives descriptives;
    descriptives.mean = type(5);
    descriptives.standard_deviation = type(0);

    EXPECT_NEAR(scale_value(ScalerMethod::MeanStandardDeviation, descriptives, type(7)), type(0), 1e-6);
    EXPECT_NEAR(scale_value(ScalerMethod::StandardDeviation, descriptives, type(7)), type(0), 1e-6);

    descriptives.standard_deviation = type(2);

    EXPECT_NEAR(scale_value(ScalerMethod::MeanStandardDeviation, descriptives, type(7)), type(1), 1e-6);
    EXPECT_NEAR(scale_value(ScalerMethod::StandardDeviation, descriptives, type(7)), type(3.5), 1e-6);
    EXPECT_NEAR(scale_value(ScalerMethod::None, descriptives, type(7)), type(7), 1e-6);
}

TEST(ScalingTest, ScalingAffineMatchesScaleValue)
{
    Descriptives descriptives;
    descriptives.minimum = type(0);
    descriptives.maximum = type(255);
    descriptives.mean = type(100);
    descriptives.standard_deviation = type(50);

    const auto [minmax_scale, minmax_offset] =
        scaling_affine(false, ScalerMethod::MinimumMaximum, descriptives, type(0), type(1));
    EXPECT_NEAR(minmax_scale, type(1) / type(255), 1e-9);
    EXPECT_NEAR(minmax_offset, type(0), 1e-9);

    const auto [meanstd_scale, meanstd_offset] =
        scaling_affine(false, ScalerMethod::MeanStandardDeviation, descriptives, type(0), type(1));
    EXPECT_NEAR(meanstd_scale, type(1) / type(50), 1e-9);
    EXPECT_NEAR(meanstd_offset, type(-100) / type(50), 1e-6);

    const auto [image_scale, image_offset] =
        scaling_affine(false, ScalerMethod::ImageMinMax, descriptives, type(0), type(1));
    EXPECT_NEAR(image_scale, type(1) / type(255), 1e-9);
    EXPECT_NEAR(image_offset, type(0), 1e-9);

    Descriptives constant;
    constant.minimum = type(3);
    constant.maximum = type(3);
    constant.standard_deviation = type(0);

    // A feature with no spread collapses to zero, exactly as scale_value does.
    const auto [flat_scale, flat_offset] =
        scaling_affine(false, ScalerMethod::MinimumMaximum, constant, type(-1), type(1));
    EXPECT_NEAR(flat_scale, type(0), 1e-9);
    EXPECT_NEAR(flat_offset, type(0), 1e-9);

    const auto [zero_deviation_scale, zero_deviation_offset] =
        scaling_affine(false, ScalerMethod::StandardDeviation, constant, type(0), type(1));
    EXPECT_NEAR(zero_deviation_scale, type(0), 1e-9);
    EXPECT_NEAR(zero_deviation_offset, type(0), 1e-9);
}

// ---------------------------------------------------------------------------
// Degenerate-range agreement.
//
// Six places in the library divide by a range that can be zero, and they do not
// agree on what a constant feature means. The tests above pin each behaviour on
// its own; these pin the RELATIONSHIP between them, which is what any future
// consolidation has to preserve or deliberately change.
// ---------------------------------------------------------------------------

namespace
{

Descriptives constant_feature()
{
    Descriptives descriptives;
    descriptives.minimum = type(3);
    descriptives.maximum = type(3);
    descriptives.mean = type(3);
    descriptives.standard_deviation = type(0);
    return descriptives;
}

}

// scale_value and the tensor path agree: a constant feature scales to zero.
TEST(ScalerDegenerateAgreement, ScalarAndTensorPathsBothCollapseToZero)
{
    const Descriptives descriptives = constant_feature();

    EXPECT_NEAR(scale_value(ScalerMethod::MinimumMaximum, descriptives, type(3)), type(0), 1e-6);
    EXPECT_NEAR(scale_value(ScalerMethod::MeanStandardDeviation, descriptives, type(3)), type(0), 1e-6);

    MatrixR values = MatrixR::Constant(2, 1, type(3));
    MatrixR scaled = values;

    Scaling layer(Shape{1});
    layer.set_feature_scaling({{descriptives}, {ScalerMethod::MinimumMaximum}});
    layer.link_states(nullptr, Device::CPU);
    TensorView output(scaled.data(), Shape{2, 1});
    layer.apply(TensorView(values.data(), Shape{2, 1}), output);

    EXPECT_NEAR(scaled(0, 0), type(0), 1e-6);
    EXPECT_NEAR(scaled(1, 0), type(0), 1e-6);
}

// All three forward paths now agree on a constant feature. scaling_affine used to
// add EPSILON to the denominator instead of guarding, which turned a constant image
// channel into a ~1.7e7 multiplier, and nothing downstream checked it.
TEST(ScalerDegenerateAgreement, AffinePathAgreesWithScaleValue)
{
    const Descriptives descriptives = constant_feature();

    const auto [affine_scale, affine_offset] =
        scaling_affine(false, ScalerMethod::MinimumMaximum, descriptives, type(-1), type(1));

    EXPECT_NEAR(affine_scale, type(0), 1e-9);
    EXPECT_NEAR(affine_offset, type(0), 1e-9);

    // Agreement must hold away from the minimum too. The old behaviour only looked
    // correct at x == minimum, where float cancellation hid the divergence.
    for (const float x : {type(3), type(4), type(-2)})
    {
        const float scalar_result =
            scale_value(ScalerMethod::MinimumMaximum, descriptives, x, type(-1), type(1));
        const float affine_result = x * affine_scale + affine_offset;

        EXPECT_NEAR(scalar_result, type(0), 1e-6);
        EXPECT_NEAR(affine_result, scalar_result, 1e-6);
    }
}
