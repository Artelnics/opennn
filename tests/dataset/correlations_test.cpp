// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"

#include "opennn/dataset/correlations.h"
#include "opennn/core/tensor_types.h"
#include "opennn/core/statistics.h"
#include "opennn/dataset/dataset.h"
#include "opennn/network/network.h"
#include "opennn/training/training.h"
#include "opennn/network/layers/scaling_layer.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/core/string_utilities.h"
#include "opennn/core/random_utilities.h"

using namespace opennn;

class CorrelationsTest : public ::testing::Test 
{
protected:
    
    unique_ptr<ThreadPool> thread_pool;
    unique_ptr<ThreadPoolDevice> device;

    void SetUp() override {
        const unsigned int threads_number = thread::hardware_concurrency();
        thread_pool = make_unique<ThreadPool>(threads_number);
        device = make_unique<ThreadPoolDevice>(thread_pool.get(), threads_number);
    }

    void TearDown() override {
    }
};

TEST_F(CorrelationsTest, SpearmanCorrelation)
{

    VectorR x(10);
    x << type(1), type(2), type(3), type(4), type(5), type(6), type(7), type(8), type(9), type(10);

    VectorR y(10);
    y << type(1), type(4), type(9), type(16), type(25), type(36), type(49), type(64), type(81), type(100);
    
    Correlation result = linear_correlation_spearman(x, y);

    EXPECT_NEAR(result.coefficient, type(1), EPSILON);

}

TEST_F(CorrelationsTest, LinearCorrelation)
{
    VectorR x(10);
    x << type(1), type(2), type(3), type(4), type(5), type(6), type(7), type(8), type(9), type(10);

    VectorR y(10);
    y << type(10), type(20), type(30),type(40),type(50),type(60),type(70),type(80),type(90),type(100);

    EXPECT_NEAR(linear_correlation(x, y).coefficient, type(1), EPSILON);
    
    y << type(10), type(9), type(8),type(7),type(6),type(5),type(4),type(3),type(2),type(1);

    EXPECT_NEAR(linear_correlation(x, y).coefficient, type(- 1), EPSILON);

    x.setRandom();
    y.setRandom();

    EXPECT_NE(linear_correlation(x, y).coefficient, type(-1));
    EXPECT_NE(linear_correlation(x, y).coefficient, type( 0));
    EXPECT_NE(linear_correlation(x, y).coefficient, type( 1));
}

TEST_F(CorrelationsTest, LogisticCorrelation)
{
    VectorR x(20);
    x << -10,-9,-8,-7,-6,-5,-4,-3,-2,-1,0,1,2,3,4,5,6,7,8,9;

    VectorR y(20);
    y << 0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1;

    Correlation correlation = logistic_correlation(x, y);

    EXPECT_LE(abs(correlation.coefficient), type(0.1));
    EXPECT_EQ(correlation.form, Correlation::Form::Sigmoid);

    Index size = 10;

    x.resize(size);
    x << -5,-4,-3,-2,-1,1,2,3,4,5;

    y.resize(size);
    y << 0,0,0,0,0,1,1,1,1,1;

    correlation = logistic_correlation(x, y);

    EXPECT_GE(correlation.coefficient, type(0.9));
    EXPECT_LE(correlation.coefficient, type(1));
    EXPECT_EQ(correlation.form, Correlation::Form::Sigmoid);

    EXPECT_NEAR(correlation.coefficient, type(1), EPSILON);

    size = 100;

    x.resize(size);

    for (Index i = 0; i < size; i++) x[i] = type(i);

    y.resize(size);

    for (Index i = 0; i < size / 2; i++) y[i] = 0;

    for (Index i = size - (size / 2); i < size; i++) y[i] = 1;

    correlation = logistic_correlation(x, y);

    EXPECT_LE(correlation.coefficient, type(1));

    for (Index i = 0; i < size; i++)
        y[i] = std::exp(type(2.5) * x[i] + type(1.4));

    for (Index i = 0; i < size / 2; i++) y[i] = 1.0;

    for (Index i = size - (size / 2); i < size; i++) y[i] = 0.0;

    correlation = logistic_correlation(x, y);

    EXPECT_LE(abs(correlation.coefficient), type(1));

    y.setConstant(type(0));

    correlation = logistic_correlation(x, y);

    EXPECT_EQ(isnan(correlation.coefficient), true);

    y.setConstant(type(0));

    for (Index i = size - (size / 2); i < size; i++) y[i] = 1;

    correlation = logistic_correlation(x, y);

    size = 100;

    x.resize(size);

    for (Index i = 0; i < size; i++) x[i] = type(i);

    y.resize(size);

    for (Index i = 0; i < size / 2; i++) y[i] = 0;

    for (Index i = size - (size / 2); i < size; i++) y[i] = 1;

    correlation = logistic_correlation(x, y);

    EXPECT_LE(correlation.coefficient, type(1));

    for (Index i = 0; i < size; i++)
        y[i] = std::exp(type(2.5) * x[i] + type(1.4));

    for (Index i = 0; i < size / 2; i++) y[i] = 1.0;

    for (Index i = size - (size / 2); i < size; i++) y[i] = 0.0;

    correlation = logistic_correlation(x, y);

    EXPECT_GE(abs(correlation.coefficient), type(-0.95));

    y.setConstant(type(0));

    correlation = logistic_correlation(x, y);

    EXPECT_EQ(isnan(correlation.coefficient), true);

}

TEST_F(CorrelationsTest, LogarithmicCorrelation)
{
    VectorR x;
    VectorR y;
    Index size;
    Correlation correlation;
    type solution;

    size = 10;

    x.resize(size);
    y.resize(size);

    x << type(1), type(2), type(3), type(4), type(5), type(6), type(7), type(8), type(9), type(10);
    for (Index i = 0; i < size; i++)
        y[i] = type(4) * std::log(x[i]);

    correlation = logarithmic_correlation(x, y);

    solution = type(1);

    EXPECT_NEAR(correlation.coefficient, solution, EPSILON);
    EXPECT_NEAR(correlation.slope, type(4), EPSILON);
    EXPECT_NEAR(correlation.intercept, type(0), EPSILON);
}

TEST_F(CorrelationsTest, ExponentialCorrelation)
{
    VectorR x;
    VectorR y;
    Index size;
    Correlation correlation;

    size = 10;

    x.resize(size);
    y.resize(size);

    for (Index i = 0; i < size; i++)
    {
        x[i] = type(i);
        y[i] = std::exp(type(0.5) * x[i]);
    }

    correlation = exponential_correlation(x, y);

    EXPECT_NEAR(correlation.coefficient, type(1), EPSILON);
    EXPECT_NEAR(correlation.intercept, type(1), EPSILON);
    EXPECT_NEAR(correlation.slope, type(0.5), EPSILON);

    size = 5;

    x.resize(size);
    y.resize(size);

    x << type(1),type(2),type(3),type(4),type(NAN);
    for(Index i = 0; i < size; i++)
        y[i] = type(1.4) * std::exp(type(2.5) * x[i]);

    correlation = exponential_correlation(x, y);

    EXPECT_NEAR(correlation.coefficient, type(1), type(1.0e-3));
    EXPECT_NEAR(correlation.slope, type(2.5), type(1.0e-6));
    EXPECT_NEAR(correlation.intercept, type(1.4), type(1.0e-6));

}

TEST_F(CorrelationsTest, PowerCorrelation)
{

    VectorR x;
    VectorR y;
    Index size;
    Correlation correlation;

    size = 10;

    x.resize(size);
    y.resize(size);

    for (Index i = 0; i < size; i++)
    {
        x[i] = type(i + 1);
        y[i] = x[i] * x[i];
    }

    correlation = power_correlation(x, y);

    EXPECT_NEAR(correlation.coefficient, type(1), EPSILON);
    EXPECT_NEAR(correlation.intercept, type(1), EPSILON);
    EXPECT_NEAR(correlation.slope, type(2), EPSILON);

}

TEST_F(CorrelationsTest, Autocorrelation)
{

    Index size = 1000;
    VectorR x(size);
    VectorR y;
    VectorR correlation;

    for (Index i = 0; i < size; i++) x[i] = type(i);

    correlation = autocorrelations(x, size/100);

    EXPECT_GT(minimum(correlation), type(0.9));

}

TEST_F(CorrelationsTest, CrossCorrelation)
{

    Index size = 1000;
    VectorR x(size);
    VectorR y(size);
    VectorR cross_correlation;

    for (Index i = 0; i < size; i++) x[i] = type(i);

    y = x;

    cross_correlation = cross_correlations(x, y, 10);

    EXPECT_LT(cross_correlation(0), type(5));
    EXPECT_GT(cross_correlation(1), type(0.9));

}

TEST_F(CorrelationsTest, MicroscaleDataCorrelates)
{
    VectorR x(10);

    for (Index i = 0; i < 10; i++) x[i] = type(1.0e-6) * type(i + 1);

    const VectorR y = type(2) * x;

    const Correlation linear = linear_correlation(x, y);

    EXPECT_NEAR(linear.coefficient, type(1), type(1.0e-5));
    EXPECT_NEAR(linear.slope, type(2), type(1.0e-4));

    EXPECT_NEAR(correlation(MatrixR(x), MatrixR(y)).coefficient, type(1), type(1.0e-5));
}

TEST_F(CorrelationsTest, CategoriesAgainstLargeNumericValues)
{
    set_seed(7);

    const Index samples_number = 60;

    MatrixR categories = MatrixR::Zero(samples_number, 3);
    MatrixR prices(samples_number, 1);

    for (Index i = 0; i < samples_number; i++)
    {
        const Index category = i % 3;
        categories(i, category) = type(1);
        prices(i, 0) = type(100) * type(category + 1) + type(i % 7) - type(3);
    }

    const Correlation categories_first = correlation(categories, prices);
    const Correlation prices_first = correlation(prices, categories);
    const Correlation in_thousandths = correlation(categories, MatrixR(type(1000) * prices));

    EXPECT_TRUE(isfinite(categories_first.coefficient));
    EXPECT_GT(categories_first.coefficient, type(0.8));
    EXPECT_NEAR(prices_first.coefficient, categories_first.coefficient, type(0.1));
    EXPECT_NEAR(in_thousandths.coefficient, categories_first.coefficient, type(0.1));
}

TEST_F(CorrelationsTest, CorrelationMatrixMatchesEveryPair)
{
    const Index samples_number = 50;

    vector<MatrixR> variables(4, MatrixR(samples_number, 1));

    for (Index i = 0; i < samples_number; i++)
    {
        variables[0](i, 0) = type(i);
        variables[1](i, 0) = type((i * 37) % 50) + type(0.5) * type(i);
        variables[2](i, 0) = i % 9 == 0 ? type(NAN) : type((i * 13) % 17);
        variables[3](i, 0) = type(5);
    }

    for (const Correlation::Method method : {Correlation::Method::Pearson, Correlation::Method::Spearman})
    {
        const Tensor<Correlation, 2> correlations = correlation_matrix(variables, method);

        for (Index i = 0; i < 3; i++)
        {
            EXPECT_EQ(correlations(i, i).coefficient, type(1));

            for (Index j = i + 1; j < 4; j++)
            {
                const Correlation expected = method == Correlation::Method::Spearman
                    ? correlation_spearman(variables[i], variables[j])
                    : correlation(variables[i], variables[j]);

                if (isnan(expected.coefficient))
                {
                    EXPECT_TRUE(isnan(correlations(i, j).coefficient));
                    continue;
                }

                EXPECT_NEAR(correlations(i, j).coefficient, expected.coefficient, type(1.0e-6));
                EXPECT_EQ(correlations(j, i).coefficient, correlations(i, j).coefficient);
            }
        }

        EXPECT_TRUE(isnan(correlations(3, 3).coefficient));
    }
}
