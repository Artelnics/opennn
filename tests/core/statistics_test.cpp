// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"

#include "opennn/core/statistics.h"
#include "opennn/core/string_utilities.h"
#include "opennn/core/random_utilities.h"
#include "opennn/core/io_utilities.h"

using namespace opennn;

TEST(StatisticsTest, MinmaxScoreHandlesWideFiniteRanges)
{
    const float largest = numeric_limits<float>::max();
    VectorR values(5);
    values << -largest, -largest/2.0f, 0.0f, largest/2.0f, largest;
    const VectorR scores = minmax_score(values);
    const VectorR inverted = minmax_score(values, true);
    EXPECT_TRUE(scores.allFinite());
    EXPECT_TRUE(inverted.allFinite());
    for (Index i = 0; i < values.size(); i++)
    {
        EXPECT_FLOAT_EQ(scores(i), float(i)/4.0f);
        EXPECT_FLOAT_EQ(inverted(i), 1.0f - float(i)/4.0f);
    }

    MatrixR matrix(5, 2);
    matrix.col(0) = values;
    matrix.col(1).setConstant(largest);
    const MatrixR normalized = minmax_score(matrix);
    EXPECT_TRUE(normalized.allFinite());
    EXPECT_TRUE(normalized.col(0).isApprox(scores));
    EXPECT_TRUE(normalized.col(1).isZero());
}

TEST(StatisticsTest, MinmaxScorePreservesSmallRangeConvention)
{
    VectorR values(3);
    values << 0.0f, EPSILON/4.0f, EPSILON/2.0f;
    EXPECT_TRUE(minmax_score(values).isZero());
    EXPECT_TRUE(minmax_score(values, true).isOnes());
    values << 0.0f, EPSILON/2.0f, EPSILON;
    const VectorR scores = minmax_score(values);
    EXPECT_FLOAT_EQ(scores(0), 0.0f);
    EXPECT_FLOAT_EQ(scores(1), 0.5f);
    EXPECT_FLOAT_EQ(scores(2), 1.0f);
}

TEST(StatisticsTest, Minimum)
{
    VectorR vector;

    EXPECT_EQ(isnan(type(minimum(vector))),true);

    vector.resize(3);
    vector << type(0), type(1), type(9);

    EXPECT_NEAR(minimum(vector), type(0), EPSILON);

    vector.resize(3);
    vector << type(1),type(2),type(3);

    EXPECT_NEAR(minimum(vector), type(1), EPSILON);

    vector.resize(3);
    vector <<  type(-1),type(2),type(3);

    EXPECT_NEAR(minimum(vector), type(-1), EPSILON);
}

TEST(StatisticsTest, Maximum)
{
    VectorR vector;

    EXPECT_EQ(isnan(maximum(vector)), true);

    vector.resize(3);
    vector <<  type(0), type(1), type(9);

    EXPECT_NEAR(maximum(vector), type(9), EPSILON);

    vector.resize(3);
    vector << type(1),type(2),type(3);

    EXPECT_NEAR(maximum(vector), type(3), EPSILON);

    vector.resize(3);
    vector <<  type(-1),type(-2),type(-3);

    EXPECT_NEAR(maximum(vector), type(-1), EPSILON);
}

TEST(StatisticsTest, Mean)
{
    MatrixR matrix(3,3);
    matrix.setZero();

    EXPECT_NEAR(mean(matrix)(0), 0, EPSILON);

    matrix << type(0),type(1),type(-2),
              type(0),type(1),type(8),
              type(0),type(1),type(6);

    EXPECT_NEAR(mean(matrix)(0), 0, EPSILON);
    EXPECT_NEAR(mean(matrix)(1), type(1), EPSILON);
    EXPECT_NEAR(mean(matrix)(2), type(4), EPSILON);

    VectorR vector(3);
    vector << type(0.5), type(2.5), type(6);

    EXPECT_NEAR(mean(vector), type(3), EPSILON);

    vector.resize(2);
    vector << type(-3), type(5);

    EXPECT_NEAR(mean(vector), type(1), EPSILON);

    vector.resize(5);
    vector <<  type(1), type(NAN), type(2.0), type(3.0), type(4.0);

    EXPECT_NEAR(mean(vector), type(2.5), EPSILON);

    vector.resize(4);
    vector <<  type(1), type(1), type(NAN), type(1) ;

    EXPECT_NEAR(mean(vector), type(1), EPSILON);

    EXPECT_TRUE(isnan(mean(VectorR())));
}

TEST(StatisticsTest, MeansAccumulateInDouble)
{
    // A float sum of these three values gives 5592405.5.
    MatrixR values(3, 1);
    values << 16777216.0f, 1.0f, 1.0f;

    EXPECT_EQ(mean(VectorR(values.col(0))), 5592406.0f);
    EXPECT_EQ(mean(values)(0), 5592406.0f);
    EXPECT_EQ(mean(values, {0, 1, 2}, {0})(0), 5592406.0f);
}

TEST(StatisticsTest, StandardDeviation)
{
    VectorR vector(1);
    vector.setZero();

    type standard_deviation;

    EXPECT_NEAR(opennn::standard_deviation(vector), type(0), EPSILON);

    vector.resize(4);
    vector <<  type(2),type(4),type(8),type(10);

    EXPECT_NEAR(opennn::standard_deviation(vector), std::sqrt(type(40)/type(3)), EPSILON);

    vector.resize(4);
    vector.setConstant(type(-11));

    EXPECT_NEAR(opennn::standard_deviation(vector), type(0), EPSILON);

    vector.resize(3);
    vector.setZero();

    EXPECT_NEAR(opennn::standard_deviation(vector), 0, EPSILON);

    // Two values 4 apart: the sample variance is 4^2 / 2 = 8.
    vector.resize(2);
    vector << type(3), type(7);

    standard_deviation = opennn::standard_deviation(vector);

    EXPECT_NEAR(standard_deviation, std::sqrt(type(8)), EPSILON);

    vector.resize(1);
    vector[0] = type(NAN);

    standard_deviation = opennn::standard_deviation(vector);

    EXPECT_NEAR(standard_deviation, 0, EPSILON);
}

TEST(StatisticsTest, Median)
{
    
    VectorR vector(2);
    vector.setZero();

    type median = opennn::median(vector);
    
    EXPECT_NEAR(median, type(0), EPSILON);

    vector.resize(4);
    vector << type(2),type(4),type(8),type(10);

    median = opennn::median(vector);

    EXPECT_NEAR(median, type(6), EPSILON);

    vector.resize(4);
    vector << type(-11),type(-11),type(-11),type(-11);

    median = opennn::median(vector);

    EXPECT_NEAR(median, type(-11), EPSILON);

    vector.resize(4);
    vector <<  type(1),type(2),type(3),type(4);

    median = opennn::median(vector);

    EXPECT_NEAR(median, type(2.5), EPSILON);

    vector.resize(5);
    vector <<  type(1),type(2),type(3),type(4),type(5);

    median = opennn::median(vector);

    EXPECT_NEAR(abs(median), type(3), EPSILON);

    vector.resize(4);
    vector << type(3),type(NAN),type(1),type(NAN);

    median = opennn::median(vector);

    EXPECT_NEAR(abs(median), type(2), EPSILON);
    
    MatrixR matrix(3,2);

    matrix << type(1),type(1),
              type(2),type(3),
              type(3),type(4);

    EXPECT_NEAR(abs(opennn::median(VectorR(matrix.col(0)))), type(2), EPSILON);
    EXPECT_NEAR(abs(opennn::median(VectorR(matrix.col(1)))), type(3), EPSILON);

    matrix.resize(3,2);
    matrix << type(1),type(NAN),
              type(NAN),type(NAN),
              type(3),type(3.5);

    EXPECT_NEAR(abs(opennn::median(VectorR(matrix.col(0)))), type(2), EPSILON);
    EXPECT_NEAR(abs(opennn::median(VectorR(matrix.col(1)))), type(3.5), EPSILON);

}

TEST(StatisticsTest, Variance)
{
    VectorR vector;

    vector.resize(3);
    vector.setZero();

    EXPECT_EQ(Index(variance(vector)), 0);

    vector.resize(4);
    vector <<  type(2),type(4),type(8),type(10);

    EXPECT_NEAR(variance(vector), type(40)/type(3), EPSILON);

    vector.resize(4);
    vector <<  type(-11),type(-11),type(-11),type(-11);

    EXPECT_NEAR(variance(vector), type(0), EPSILON);

    vector.resize(1);
    vector.setConstant(type(1));

    EXPECT_NEAR(abs(variance(vector)), type(0), EPSILON);

    vector.resize(3);
    vector << type(2),type(1),type(2);

    EXPECT_NEAR(abs(variance(vector)), type(1)/type(3), EPSILON);

    vector.resize(3);
    vector << type(1),type(NAN),type(2);

    EXPECT_NEAR(abs(variance(vector)), type(0.5), EPSILON);
}

TEST(StatisticsTest, BoxPlotUsesFiniteValuesWithoutChangingInput)
{
    VectorR data(9);
    data << 5, QUIET_NAN, 1, POS_INFINITY, 3, 5, -POS_INFINITY, 9, 2;
    const BoxPlot plot = box_plot(data);
    EXPECT_EQ(plot.minimum, 1);
    EXPECT_EQ(plot.first_quartile, 2);
    EXPECT_EQ(plot.median, 4);
    EXPECT_EQ(plot.third_quartile, 5);
    EXPECT_EQ(plot.maximum, 9);
    EXPECT_EQ(median(data), plot.median);
    EXPECT_EQ(data(0), 5);
    EXPECT_TRUE(isnan(data(1)));

    data.setConstant(QUIET_NAN);
    EXPECT_TRUE(quartiles(data).array().isNaN().all());
    EXPECT_TRUE(isnan(box_plot(data).median));
}

TEST(StatisticsTest, Quartiles)
{
    VectorR vector;
    VectorR quartiles;

    vector.resize(1);
    vector.setZero();

    quartiles = opennn::quartiles(vector);

    EXPECT_NEAR(Index(quartiles(0)),type(0), EPSILON);
    EXPECT_NEAR(Index(quartiles(1)), type(0), EPSILON);
    EXPECT_NEAR(Index(quartiles(2)), type(0), EPSILON);

    vector.resize(2);
    vector << type(0), type(1);

    quartiles = opennn::quartiles(vector);

    EXPECT_NEAR(abs(quartiles(0)) , type(0.25), EPSILON);
    EXPECT_NEAR(abs(quartiles(1)), type(0.5), EPSILON);

    vector.resize(3);
    vector <<  type(0),type(1),type(2);

    quartiles = opennn::quartiles(vector);

    EXPECT_NEAR(abs(quartiles(0)), type(0.5), EPSILON);
    EXPECT_NEAR(abs(quartiles(1)), type(1), EPSILON);
    EXPECT_NEAR(abs(quartiles(2)), type(1.5), EPSILON);

    vector.resize(4);
    vector <<  type(0),type(1),type(2),type(3);

    quartiles = opennn::quartiles(vector);

    EXPECT_NEAR(abs(quartiles(0)), type(0.5), EPSILON);
    EXPECT_NEAR(abs(quartiles(1)), type(1.5), EPSILON);
    EXPECT_NEAR(abs(quartiles(2)), type(2.5), EPSILON);    

    vector.resize(5);
    vector <<  type(0),type(1),type(2),type(3),type(4);

    quartiles = opennn::quartiles(vector);

    EXPECT_NEAR(abs(quartiles(0)), type(0.5), EPSILON);
    EXPECT_NEAR(abs(quartiles(1)), type(2), EPSILON);
    EXPECT_NEAR(abs(quartiles(2)), type(3.5), EPSILON);

    vector.resize(6);
    vector <<  type(0),type(1),type(2),type(3),type(4),type(5);

    quartiles = opennn::quartiles(vector);

    EXPECT_NEAR(abs(quartiles(0)), type(1), EPSILON);
    EXPECT_NEAR(abs(quartiles(1)), type(2.5), EPSILON);
    EXPECT_NEAR(abs(quartiles(2)), type(4), EPSILON);

    vector.resize(7);
    vector <<  type(0),type(1),type(2),type(3),type(4),type(5),type(6);

    quartiles = opennn::quartiles(vector);

    EXPECT_NEAR(abs(quartiles(0)), type(1), EPSILON);
    EXPECT_NEAR(abs(quartiles(1)), type(3.0), EPSILON);
    EXPECT_NEAR(abs(quartiles(2)), type(5.0), EPSILON);

    vector.resize(8);
    vector <<  type(0),type(1),type(2),type(3),type(4),type(5),type(6),type(7);

    quartiles = opennn::quartiles(vector);

    EXPECT_NEAR(abs(quartiles(0)), type(1.5), EPSILON);
    EXPECT_NEAR(abs(quartiles(1)), type(3.5), EPSILON);
    EXPECT_NEAR(abs(quartiles(2)), type(5.5), EPSILON);

    vector.resize(9);
    vector <<  type(0),type(1),type(2),type(3),type(4),type(5),type(6),type(7),type(8);

    quartiles = opennn::quartiles(vector);

    EXPECT_NEAR(abs(quartiles(0)), type(1.5), EPSILON);
    EXPECT_NEAR(abs(quartiles(1)), type(4.0), EPSILON);
    EXPECT_NEAR(abs(quartiles(2)), type(6.5), EPSILON);

    vector.resize(9);
    vector <<  type(1),type(4),type(6),type(2),type(0),type(3),type(4),type(7),type(10);

    quartiles = opennn::quartiles(vector);

    EXPECT_NEAR(abs(quartiles(0)), type(1.5), EPSILON);
    EXPECT_NEAR(abs(quartiles(1)), type(4.0), EPSILON);
    EXPECT_NEAR(abs(quartiles(2)), type(6.5), EPSILON);

    vector.resize(20);
    vector << type(12),type(14),type(50),type(76),type(12),type(34),type(56),type(74),type(89),type(60),type(96),type(24),type(53),type(25),type(67),type(84),type(92),type(45),type(62),type(86);

    quartiles = opennn::quartiles(vector);

    EXPECT_NEAR(abs(quartiles(0)), type(29.5), EPSILON);
    EXPECT_NEAR(abs(quartiles(1)), type(58.0), EPSILON);
    EXPECT_NEAR(abs(quartiles(2)), type(80.0), EPSILON);

    vector.resize(5);
    vector << type(1), type(2), type(3), type(NAN), type(4);

    quartiles = opennn::quartiles(vector);

    EXPECT_NEAR(abs(quartiles(0)), type(1.5), EPSILON);
    EXPECT_NEAR(abs(quartiles(1)), type(2.5), EPSILON);
    EXPECT_NEAR(abs(quartiles(2)), type(3.5), EPSILON);

    vector.resize(6);
    vector << type(1), type(2), type(3), type(NAN), type(4), type(5);

    quartiles = opennn::quartiles(vector);

    EXPECT_NEAR(abs(quartiles(0)), type(1.5), EPSILON);
    EXPECT_NEAR(abs(quartiles(1)), type(3.0), EPSILON);
    EXPECT_NEAR(abs(quartiles(2)), type(4.5), EPSILON);
    
}

TEST(StatisticsTest, IndexedBoxPlotIsThePlainBoxPlotOfTheSelection)
{
    VectorR values(7);
    values << QUIET_NAN, POS_INFINITY, NEG_INFINITY, 8.0f, 2.0f, 4.0f, 6.0f;
    const vector<Index> indices{3, 0, 6, 1, 4, 2, 5, 4};

    // Non-finite values are skipped and repeated indices count twice: the selection is {8, 6, 2, 4, 2}.
    const BoxPlot indexed = box_plot(values, indices);
    EXPECT_EQ(indexed.minimum, 2.0f);
    EXPECT_EQ(indexed.maximum, 8.0f);
    EXPECT_EQ(indexed.first_quartile, 2.0f);
    EXPECT_EQ(indexed.median, 4.0f);
    EXPECT_EQ(indexed.third_quartile, 7.0f);

    const BoxPlot plain = box_plot(values);
    EXPECT_EQ(plain.minimum, 2.0f);
    EXPECT_EQ(plain.maximum, 8.0f);
    EXPECT_EQ(plain.first_quartile, 3.0f);
    EXPECT_EQ(plain.median, 5.0f);
    EXPECT_EQ(plain.third_quartile, 7.0f);

    const BoxPlot missing = box_plot(values, {0, 0});
    EXPECT_TRUE(isnan(missing.minimum));
    EXPECT_TRUE(isnan(missing.maximum));
    EXPECT_TRUE(isnan(missing.median));
    EXPECT_TRUE(isnan(box_plot(values, {}).minimum));
}

TEST(StatisticsTest, ColumnMeanExcludesNonfiniteValuesAndRetainsEmptyGuard)
{
    MatrixR values(4, 2);
    values << QUIET_NAN, POS_INFINITY,
              POS_INFINITY, NEG_INFINITY,
              2.0f, QUIET_NAN,
              6.0f, QUIET_NAN;
    const VectorR means = mean(values);
    EXPECT_EQ(means(0), 4.0f);
    EXPECT_TRUE(isnan(means(1)));
    EXPECT_TRUE(mean(MatrixR(0, 2)).array().isNaN().all());
    EXPECT_EQ(mean(MatrixR(2, 0)).size(), 0);
}

TEST(StatisticsTest, DescriptivesSkipNonfiniteValuesInEveryPath)
{
    MatrixR values(4, 2);
    values << 1.0f, QUIET_NAN,
              2.0f, POS_INFINITY,
              POS_INFINITY, NEG_INFINITY,
              QUIET_NAN, QUIET_NAN;

    const vector<Descriptives> whole = descriptives(values);
    const vector<Descriptives> indexed = descriptives(values, {0, 1, 2, 3}, {0, 1});

    for (const vector<Descriptives>& result : {whole, indexed})
    {
        ASSERT_EQ(ssize(result), 2);
        EXPECT_EQ(result[0].minimum, 1.0f);
        EXPECT_EQ(result[0].maximum, 2.0f);
        EXPECT_EQ(result[0].mean, 1.5f);
        EXPECT_NEAR(result[0].standard_deviation, sqrt(0.5f), 1.0e-6f);

        // A column without finite values describes as zeros.
        EXPECT_EQ(result[1].minimum, 0.0f);
        EXPECT_EQ(result[1].maximum, 0.0f);
        EXPECT_EQ(result[1].mean, 0.0f);
        EXPECT_EQ(result[1].standard_deviation, 0.0f);
    }

    const vector<Descriptives> empty = descriptives(MatrixR(0, 1));
    ASSERT_EQ(ssize(empty), 1);
    EXPECT_EQ(empty[0].mean, 0.0f);
}

TEST(StatisticsTest, Histogram)
{
    VectorR vector;

    VectorR centers;
    VectorR frequencies;

    vector.resize(11);
    vector << type(0),type(1),type(2),type(3),type(4),type(5),type(6),type(7),type(8),type(9),type(10);
    const Histogram bins = histogram(vector, 10);

    centers = bins.centers;
    frequencies = bins.frequencies;

    for (Index bin = 0; bin < 10; ++bin)
    {
        EXPECT_NEAR(abs(centers[bin]), type(bin) + type(0.5), type(1.0e-3));
        EXPECT_EQ(frequencies[bin], bin < 9 ? type(1) : type(2));
    }

    type sum_frec_1 = frequencies.sum();

    EXPECT_EQ(sum_frec_1, 11);

    vector.resize(20);
    vector.setRandom();

    const Histogram bins_2 = histogram(vector, 10);

    centers = bins_2.centers;
    frequencies = bins_2.frequencies;

    type sum_frec_2 = frequencies.sum();

    EXPECT_EQ(sum_frec_2, 20);
}

TEST(StatisticsTest, HistogramOfAnEmptyVectorHasEmptyBins)
{
    const Histogram result = histogram(VectorR(), 3);
    ASSERT_EQ(result.frequencies.size(), 3);
    ASSERT_EQ(result.centers.size(), 3);
    EXPECT_EQ(result.frequencies.sum(), 0);
    EXPECT_TRUE(result.centers.array().isNaN().all());
}

TEST(StatisticsTest, HistogramCountsDistinctTinyValuesExactly)
{
    VectorR values(4);
    values << 1.0e-12f, 2.0e-12f, 2.0e-12f, 5.0e-12f;

    const Histogram result = histogram(values, 10);

    ASSERT_EQ(result.frequencies.size(), 3);
    EXPECT_EQ(result.frequencies(0), 1);
    EXPECT_EQ(result.frequencies(1), 2);
    EXPECT_EQ(result.frequencies(2), 1);
    EXPECT_EQ(result.centers(1), 2.0e-12f);
}

TEST(StatisticsTest, HistogramPreservesBinsForAllMissingData)
{
    const Histogram result = histogram(VectorR::Constant(8, QUIET_NAN), 3);
    ASSERT_EQ(result.frequencies.size(), 3);
    EXPECT_EQ(result.frequencies.sum(), 0);
    EXPECT_TRUE(result.centers.array().isNaN().all());
    EXPECT_TRUE(result.minimums.array().isNaN().all());
    EXPECT_TRUE(result.maximums.array().isNaN().all());
}

TEST(StatisticsTest, HistogramSkipsAMissingValueWhereverItIs)
{
    // The range comes from a SIMD reduction. A missing value first in the column fills the
    // accumulator it starts from, which returned NaN on x86; on ARM any position did.
    for (const Index missing : {Index(0), Index(1), Index(20), Index(39)})
    {
        VectorR data(40);
        for (Index i = 0; i < 40; ++i) data(i) = float(i + 1);
        data(missing) = QUIET_NAN;

        const Histogram result = histogram(data, 10);

        ASSERT_EQ(result.frequencies.size(), 10);
        EXPECT_TRUE(result.centers.allFinite()) << "missing value at " << missing;
        EXPECT_EQ(result.frequencies.sum(), 39.0f) << "missing value at " << missing;
        EXPECT_FLOAT_EQ(result.minimums(0), missing == 0 ? 2.0f : 1.0f) << "missing value at " << missing;
        EXPECT_FLOAT_EQ(result.maximums(9), missing == 39 ? 39.0f : 40.0f) << "missing value at " << missing;
    }
}

TEST(StatisticsTest, CenteredHistogramHandlesZeroWidth)
{
    for (const float value : {0.0f, 12.0f})
    {
        const VectorR data = VectorR::Constant(3, value);
        const Histogram result = histogram_centered(data, 0.0f, 5);
        EXPECT_EQ(result.frequencies.sum(), 3.0f);
        EXPECT_TRUE(result.frequencies.allFinite());
        EXPECT_TRUE(result.centers.allFinite());
    }
}

TEST(StatisticsTest, CenteredHistogramBinsAreContiguousAndEqual)
{
    // Range 10 over 5 bins gives width 2; the middle bin is centred on the requested value.
    VectorR data(7);
    data << -6.0f, -3.0f, -0.5f, 0.0f, 0.9f, 2.5f, 4.0f;

    const Histogram result = histogram_centered(data, 0.0f, 5);

    ASSERT_EQ(result.frequencies.size(), 5);

    for (Index k = 0; k < 5; ++k)
    {
        EXPECT_NEAR(result.maximums(k) - result.minimums(k), 2.0f, 1e-6f);
        EXPECT_NEAR(result.centers(k), 0.5f * (result.minimums(k) + result.maximums(k)), 1e-6f);
        if (k > 0) EXPECT_NEAR(result.minimums(k), result.maximums(k - 1), 1e-6f);
    }

    EXPECT_NEAR(result.centers(2), 0.0f, 1e-6f);
    EXPECT_NEAR(result.minimums(2), -1.0f, 1e-6f);
    EXPECT_NEAR(result.maximums(2), 1.0f, 1e-6f);

    // -6 lies below the first bin [-5, -3) and is counted there; -3 opens the second bin.
    EXPECT_EQ(result.frequencies(0), 1.0f);
    EXPECT_EQ(result.frequencies(1), 1.0f);
    EXPECT_EQ(result.frequencies(2), 3.0f);
    EXPECT_EQ(result.frequencies(3), 1.0f);
    EXPECT_EQ(result.frequencies(4), 1.0f);
    EXPECT_EQ(result.frequencies.sum(), 7.0f);
}

TEST(StatisticsTest, CenteredHistogramSkipsMissingValuesAndEvenBinCounts)
{
    VectorR data(5);
    data << -2.0f, -1.0f, QUIET_NAN, 1.0f, 2.0f;

    const Histogram result = histogram_centered(data, 0.0f, 4);

    ASSERT_EQ(result.frequencies.size(), 4);
    EXPECT_EQ(result.frequencies.sum(), 4.0f);
    // With an even count the central bin is the lower of the two middle ones.
    EXPECT_NEAR(result.centers(1), 0.0f, 1e-6f);
}

TEST(StatisticsTest, HistogramHandlesSubnormalBinWidth)
{
    VectorR data(5);
    data << 0.0f, 1.0e-40f, 2.0e-40f, 3.0e-40f, 4.0e-40f;
    const Histogram result = histogram(data, 3);
    ASSERT_EQ(result.frequencies.size(), 3);
    EXPECT_EQ(result.frequencies(0), 2.0f);
    EXPECT_EQ(result.frequencies(1), 1.0f);
    EXPECT_EQ(result.frequencies(2), 2.0f);
}

TEST(StatisticsTest, Histograms)
{
    MatrixR matrix(3, 3);
    matrix << type(1), type(1), type(1),
              type(2), type(2), type(2),
              type(3), type(3), type(3);

    for (Index column = 0; column < matrix.cols(); ++column)
    {
        const Histogram column_histogram = histogram(VectorR(matrix.col(column)), 3);

        ASSERT_EQ(column_histogram.frequencies.size(), 3);
        EXPECT_EQ(column_histogram.frequencies.sum(), 3);
        EXPECT_EQ(column_histogram.frequencies(0), 1);
        EXPECT_EQ(column_histogram.frequencies(1), 1);
        EXPECT_EQ(column_histogram.frequencies(2), 1);
    }
}

TEST(StatisticsTest, MinimalIndex)
{
    EXPECT_EQ(minimal_index(VectorR()), 0);

    VectorR vector(4);
    vector << type(4), type(-2.5), type(3), type(-2);

    EXPECT_EQ(minimal_index(vector), 1);
}

TEST(StatisticsTest, MaximalIndex)
{
    EXPECT_EQ(maximal_index(VectorR()), 0);

    VectorR vector(4);
    vector << type(-3), type(2), type(8.5), type(8);

    EXPECT_EQ(maximal_index(vector), 2);
}

TEST(StatisticsTest, MaximalIndices)
{
    
    VectorR vector;

    EXPECT_EQ(maximal_indices(vector,0).rows(), 0);

    vector.resize(4);
    vector << type(0.2), type(9), type(-4), type(3);

    EXPECT_EQ(maximal_indices(vector, 1)[0], 1);

    vector.resize(4);
    vector <<  type(1),type(1),type(1),type(1) ;

    EXPECT_EQ(maximal_indices(vector, 4)[0], 0);
    EXPECT_EQ(maximal_indices(vector, 4)[1], 1);
    EXPECT_EQ(maximal_indices(vector, 4)[3], 3);

    vector.resize(5);
    vector <<  type(1),type(5),type(6),type(7),type(2) ;

    EXPECT_EQ(maximal_indices(vector, 5)[0], 3);
    EXPECT_EQ(maximal_indices(vector, 5)[1], 2);
    EXPECT_EQ(maximal_indices(vector, 5)[3], 4);

}

TEST(StatisticsTest, BoxPlot)
{
    
    const Index size = random_integer(1, 10);

    VectorR vector(size);

    BoxPlot box_plot;
    BoxPlot solution;

    vector.setZero(4);
    
    box_plot = opennn::box_plot(vector);

    EXPECT_NEAR(box_plot.minimum, type(0), EPSILON);
    EXPECT_NEAR(box_plot.first_quartile, type(0), EPSILON);
    EXPECT_NEAR(box_plot.median, type(0), EPSILON);
    EXPECT_NEAR(box_plot.third_quartile, type(0), EPSILON);
    EXPECT_NEAR(box_plot.maximum, type(0), EPSILON);

    vector.resize(8);
    vector <<  type(2.0), type(2.0), type(3.0), type(5.0), type(6.0), type(7.0), type(8.0), type(9.0) ;

    box_plot = opennn::box_plot(vector);

    solution = BoxPlot(type(2.0), type(2.5), type(5.5), type(7.5), type(9.0));

    EXPECT_NEAR(box_plot.minimum, solution.minimum, EPSILON);

    EXPECT_NEAR(box_plot.first_quartile, solution.first_quartile, EPSILON);
    EXPECT_NEAR(box_plot.median, solution.median, EPSILON);
    EXPECT_NEAR(box_plot.third_quartile, solution.third_quartile, EPSILON);
    EXPECT_NEAR(box_plot.maximum, solution.maximum, EPSILON);

    vector.resize(9);
    vector <<  type(2.0), type(2.0), type(3.0), type(5.0), type(6.0), type(7.0), type(NAN), type(8.0), type(9.0);

    box_plot = opennn::box_plot(vector);

    solution = BoxPlot(type(2.0), type(2.5), type(5.5), type(7.5), type(9.0));

    EXPECT_NEAR(box_plot.minimum, solution.minimum, EPSILON);

    EXPECT_NEAR(box_plot.first_quartile, solution.first_quartile, EPSILON);
    EXPECT_NEAR(box_plot.median, solution.median, EPSILON);
    EXPECT_NEAR(box_plot.third_quartile, solution.third_quartile, EPSILON);
    EXPECT_NEAR(box_plot.maximum, solution.maximum, EPSILON);
    
}
