// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/core/opennn_types.h"

namespace opennn
{

struct Correlation
{
    enum class Method{Pearson, Spearman};

    enum class Form{Identity, Sigmoid, Logarithmic, Exponential, Power};

    void set_perfect();

    float intercept = QUIET_NAN;
    float slope = QUIET_NAN;
    float coefficient = QUIET_NAN;

    float lower_confidence = QUIET_NAN;
    float upper_confidence = QUIET_NAN;

    Method method = Method::Pearson;
    Form form = Form::Identity;
};

Correlation linear_correlation(const VectorR&, const VectorR&);

Correlation logarithmic_correlation(const VectorR&, const VectorR&);

Correlation exponential_correlation(const VectorR&, const VectorR&);

Correlation power_correlation(const VectorR&, const VectorR&);

Correlation logistic_correlation(const VectorR&, const VectorR&);

Correlation logistic_correlation(const MatrixR&, const MatrixR&);

Correlation correlation(const MatrixR&, const MatrixR&);
Correlation correlation_spearman(const MatrixR&, const MatrixR&);
Correlation linear_correlation_spearman(const VectorR&, const VectorR&);

// Symmetric matrix of the correlations between every pair of variables (one
// matrix of columns each), with `correlation` or `correlation_spearman`. The
// diagonal is perfect except for constant variables, whose row stays empty.
Tensor<Correlation, 2> correlation_matrix(const vector<MatrixR>&, Correlation::Method);

VectorR calculate_spearman_ranks(const VectorR&);

VectorR autocorrelations(const VectorR&, Index  = 10);

VectorR cross_correlations(const VectorR&, const VectorR&, Index);

MatrixR get_correlation_values(const Tensor<Correlation, 2>&);

}
