// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/dataset/correlations.h"
#include "opennn/core/log.h"

#include "opennn/core/parallel_algorithms.h"
#include "opennn/core/tensor_types.h"
#include "opennn/dataset/tabular_dataset.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/network/layers/scaling_layer.h"
#include "opennn/network/network.h"
#include "opennn/models/models.h"
#include "opennn/network/layers/layer_registry.h"
#include "opennn/training/levenberg_marquardt.h"
#include "opennn/training/quasi_newton.h"

namespace opennn
{

// 95% confidence interval of r through Fisher's z-transform.
static void set_confidence_interval(Correlation& correlation, Index sample_count)
{
    const float r = clamp(correlation.coefficient, -0.9999f, 0.9999f);
    const float z = 0.5f * log((1 + r) / (1 - r));
    const float margin = sample_count > 3 ? 1.959964f / float(sqrt(sample_count - 3)) : 0.0f;

    correlation.lower_confidence = tanh(z - margin);
    correlation.upper_confidence = tanh(z + margin);
}

// Trains `network` with `train` to predict y from x (mean squared error, inputs
// scaled with `scaler`) and sets the coefficient to the correlation between its
// outputs and y. A fit that throws or whose outputs do not correlate to a finite
// value gives a coefficient of 0 and returns false.
template <typename Train>
static bool fit_correlation(Network& network,
                            const MatrixR& x,
                            const MatrixR& y,
                            const string& scaler,
                            Correlation& correlation,
                            Train&& train)
{
    MatrixR data(x.rows(), x.cols() + y.cols());
    data << x, y;

    TabularDataset dataset(x.rows(), { x.cols() }, { y.cols() });
    dataset.set_data(data);
    dataset.set_sample_roles(SampleRole::Training);
    dataset.set_variable_scalers(scaler);
    dataset.set_display(false);

    Loss loss(&network, &dataset);
    loss.set_error("MeanSquaredError");
    loss.set_regularization("None");

    try
    {
        train(loss);
    }
    catch (const exception&)
    {
        correlation.coefficient = 0.0f;
        return false;
    }

    const MatrixR outputs = network.calculate_outputs(x);
    correlation.coefficient = linear_correlation(outputs.reshaped(), y.reshaped()).coefficient;

    if (!isfinite(correlation.coefficient))
    {
        correlation.coefficient = 0.0f;
        return false;
    }

    set_confidence_interval(correlation, x.rows());

    return true;
}

static constexpr Index maximum_levenberg_marquardt_samples = 10000;

// Sigmoid fit of a binary y on x (Pearson) or on the ranks of x (Spearman).
static Correlation logistic_correlation(const VectorR& x, const VectorR& y, Correlation::Method method)
{
    Correlation correlation;
    correlation.form = Correlation::Form::Sigmoid;

    const auto [x_filter, y_filter] = filter_missing_values(x, y);

    if (x_filter.size() < 2 || is_constant(x_filter) || is_constant(y_filter))
        return correlation;

    const bool spearman = method == Correlation::Method::Spearman;
    const bool large = x_filter.size() > maximum_levenberg_marquardt_samples;

    Network network;
    network.add_layer(make_unique<Scaling>(Shape{ 1 }));
    network.add_layer(make_unique<Dense>(Shape{ 1 }, Shape{ 1 }, "Sigmoid"));
    network.compile(Device::CPU);

    const auto train = [large](Loss& loss)
    {
        if (large)
        {
            QuasiNewton quasi_newton(&loss);
            quasi_newton.set_minimum_loss_decrease(1.0e-6f);
            quasi_newton.set_display(false);
            quasi_newton.train();
        }
        else
        {
            LevenbergMarquardt levenberg_marquardt(&loss);
            levenberg_marquardt.set_display(false);
            levenberg_marquardt.train();
        }
    };

    if (!fit_correlation(network, spearman ? calculate_spearman_ranks(x_filter) : x_filter, y_filter,
                         spearman ? "MinimumMaximum" : "MeanStandardDeviation", correlation, train))
        return correlation;

    // The flat parameter vector is alignment-padded, so the Dense layer's bias
    // and weight do not sit at indices 0 and 1: for this one-input network they
    // are 16 floats apart, with untouched padding in between. Reading index 1 as
    // the slope only ever worked because that padding happened to be exactly
    // zero, so the test below never fired. Under MKL it holds a few parts in a
    // million of noise, which is negative about half the time and silently
    // inverted the sign of an otherwise correct correlation. Ask the layer for
    // its own parameters rather than assuming how they are laid out.
    const vector<TensorView>& regression_parameters =
        network.get_layer(1)->get_parameter_views();

    correlation.intercept = *regression_parameters[0].as<float>();
    correlation.slope     = *regression_parameters[1].as<float>();

    if (correlation.slope < 0.0f)
    {
        const float lower_bound = correlation.lower_confidence;
        const float upper_bound = correlation.upper_confidence;

        correlation.coefficient = -correlation.coefficient;
        correlation.lower_confidence = -upper_bound;
        correlation.upper_confidence = -lower_bound;
    }

    return correlation;
}

// Linear correlation after taking logarithms: of x for the logarithmic form, of
// y for the exponential one and of both for the power one.
static Correlation log_linear_correlation(const VectorR& x, const VectorR& y, Correlation::Form form)
{
    const bool log_x = form != Correlation::Form::Exponential;
    const bool log_y = form != Correlation::Form::Logarithmic;

    if ((log_x && (x.array() <= 0.0f).any()) || (log_y && (y.array() <= 0.0f).any()))
        return {.coefficient = QUIET_NAN};

    Correlation result = linear_correlation(log_x ? VectorR(x.array().log()) : x,
                                            log_y ? VectorR(y.array().log()) : y);
    result.form = form;

    if (log_y)
        result.intercept = exp(result.intercept);

    return result;
}

VectorR autocorrelations(const VectorR& x, Index past_time_steps)
{
    VectorR autocorrelation(past_time_steps);
    const Index this_size = x.size();

    for (Index i = 0; i < past_time_steps; ++i)
        autocorrelation(i) = linear_correlation(x.head(this_size - i), x.tail(this_size - i)).coefficient;

    return autocorrelation;
}

Correlation correlation(const MatrixR& x, const MatrixR& y)
{
    if (is_constant(x) || is_constant(y))
        return Correlation();

    const Index x_columns = x.cols();
    const Index y_columns = y.cols();

    const bool x_binary = is_binary(x);
    const bool y_binary = is_binary(y);

    if (x_columns == 1 && y_columns == 1)
    {
        const VectorR x_vector = x.col(0);
        const VectorR y_vector = y.col(0);

        if (!x_binary && !y_binary)
        {
            // A form that could not be computed (NaN) never wins.
            const auto strength = [](const Correlation& c)
            {
                return isnan(c.coefficient) ? -1.0f : abs(c.coefficient);
            };

            return max({opennn::linear_correlation(x_vector, y_vector),
                        opennn::exponential_correlation(x_vector, y_vector),
                        opennn::logarithmic_correlation(x_vector, y_vector),
                        opennn::power_correlation(x_vector, y_vector)},
                       [&](const Correlation& a, const Correlation& b) { return strength(a) < strength(b); });
        }

        if (x_binary && y_binary)
            return opennn::linear_correlation(x_vector, y_vector);

        // Exactly one side is binary: it is the target, the other the predictor.
        return x_binary
            ? opennn::logistic_correlation(y_vector, x_vector)
            : opennn::logistic_correlation(x_vector, y_vector);
    }

    // Categories are always the target of a numeric variable, whatever the
    // argument order: fitting one output per category to raw numeric values
    // saturates the outputs.
    if (x_columns > 1 && y_columns == 1 && !y_binary)
        return logistic_correlation(y, x);

    return logistic_correlation(x, y);
}

Correlation correlation_spearman(const MatrixR& x, const MatrixR& y)
{
    if (is_constant(x) || is_constant(y))
        return Correlation();

    if (x.cols() != 1 || y.cols() != 1)
        return correlation(x, y);

    const VectorR x_vector = x.col(0);
    const VectorR y_vector = y.col(0);

    const bool x_binary = is_binary(x_vector);
    const bool y_binary = is_binary(y_vector);

    Correlation spearman_correlation;

    if (x_binary == y_binary)
        spearman_correlation = linear_correlation_spearman(x_vector, y_vector);
    else if (x_binary)
        spearman_correlation = logistic_correlation(y_vector, x_vector, Correlation::Method::Spearman);
    else
        spearman_correlation = logistic_correlation(x_vector, y_vector, Correlation::Method::Spearman);

    spearman_correlation.method = Correlation::Method::Spearman;

    return spearman_correlation;
}

Tensor<Correlation, 2> correlation_matrix(const vector<MatrixR>& variables, Correlation::Method method)
{
    const Index variables_number = ssize(variables);
    const bool spearman = method == Correlation::Method::Spearman;

    // The Spearman correlation of two numeric columns without missing values is
    // the linear correlation of their ranks: rank each such column once instead
    // of once per pair.
    vector<VectorR> ranks(variables_number);

    if (spearman)
        for (Index i = 0; i < variables_number; ++i)
            if (variables[i].cols() == 1 && !variables[i].hasNaN() && !is_binary(variables[i]))
                ranks[i] = calculate_spearman_ranks(variables[i].col(0));

    Tensor<Correlation, 2> correlations(variables_number, variables_number);

    #pragma omp parallel for schedule(dynamic)
    for (Index i = 0; i < variables_number; ++i)
    {
        if (is_constant(variables[i])) continue;

        correlations(i, i).set_perfect();
        correlations(i, i).method = method;

        for (Index j = i + 1; j < variables_number; ++j)
        {
            Correlation& cell = correlations(i, j);

            if (ranks[i].size() == 0 || ranks[j].size() == 0)
                cell = spearman ? correlation_spearman(variables[i], variables[j])
                                : correlation(variables[i], variables[j]);
            else if (!is_constant(ranks[j]))
            {
                cell = linear_correlation(ranks[i], ranks[j]);
                cell.method = Correlation::Method::Spearman;
            }

            if (cell.coefficient > 1.0f - EPSILON)
                cell.coefficient = 1.0f;

            correlations(j, i) = cell;
        }
    }

    return correlations;
}

VectorR cross_correlations(const VectorR& x,
                           const VectorR& y,
                           Index maximum_past_time_steps)
{
    throw_if(y.size() != x.size(),
             "Both vectors must have the same size.\n");

    VectorR cross_correlation(maximum_past_time_steps);

    const Index this_size = x.size();

    for (Index i = 0; i < maximum_past_time_steps; ++i)
        cross_correlation[i] = linear_correlation(x.head(this_size - i), y.segment(i, this_size - i)).coefficient;

    return cross_correlation;
}

Correlation exponential_correlation(const VectorR& x, const VectorR& y)
{
    return log_linear_correlation(x, y, Correlation::Form::Exponential);
}

MatrixR get_correlation_values(const Tensor<Correlation, 2>& correlations)
{
    const Index rows_number = correlations.dimension(0);
    const Index columns_number = correlations.dimension(1);

    MatrixR values(rows_number, columns_number);

    for (Index i = 0; i < rows_number; ++i)
        for (Index j = 0; j < columns_number; ++j)
            values(i, j) = correlations(i, j).coefficient;

    return values;
}

Correlation linear_correlation(const VectorR& x,
                               const VectorR& y)
{
    throw_if(x.size() != y.size(),
             "Y size must be equal to X size.\n");

    if (is_constant(x) || is_constant(y))
        return Correlation();

    const auto [x_filter, y_filter] = filter_missing_values(x, y);

    const Index sample_count = x_filter.size();

    if (sample_count == 0)
        return Correlation();

    // Centred sums: no cancellation for columns with a large offset, and no
    // absolute threshold, so data at any scale correlates.
    const double mean_x = x_filter.cast<double>().mean();
    const double mean_y = y_filter.cast<double>().mean();

    const auto x_centred = x_filter.cast<double>().array() - mean_x;
    const auto y_centred = y_filter.cast<double>().array() - mean_y;

    const double s_xx = x_centred.square().sum();
    const double s_yy = y_centred.square().sum();
    const double s_xy = (x_centred * y_centred).sum();

    if (!(s_xx > 0.0 && s_yy > 0.0))
        return Correlation();

    Correlation linear_correlation;
    linear_correlation.form = Correlation::Form::Identity;
    linear_correlation.slope = static_cast<float>(s_xy / s_xx);
    linear_correlation.intercept = static_cast<float>(mean_y - s_xy / s_xx * mean_x);
    linear_correlation.coefficient = static_cast<float>(s_xy / (sqrt(s_xx) * sqrt(s_yy)));

    set_confidence_interval(linear_correlation, sample_count);
    linear_correlation.coefficient = clamp(linear_correlation.coefficient, -1.0f, 1.0f);

    return linear_correlation;
}

VectorR calculate_spearman_ranks(const VectorR& x)
{
    const Index size = x.size();

    if (size == 0) return {};

    VectorI sorted_indices(size);

    iota(sorted_indices.data(), sorted_indices.data() + size, 0);

    sort_parallel_if_large(sorted_indices.data(), sorted_indices.data() + size,
                           [&x](Index left, Index right) { return x(left) < x(right); });

    VectorR ranks(size);

    Index tie_start = 0;
    while (tie_start < size)
    {
        Index tie_end = tie_start;
        while (tie_end + 1 < size && x(sorted_indices(tie_end + 1)) == x(sorted_indices(tie_start)))
            ++tie_end;

        const float average_rank = float(tie_start + tie_end + 2) / 2.0f;

        for (Index i = tie_start; i <= tie_end; ++i)
            ranks(sorted_indices(i)) = average_rank;

        tie_start = tie_end + 1;
    }

    return ranks;
}

Correlation linear_correlation_spearman(const VectorR& x, const VectorR& y)
{
    const auto [x_filter, y_filter] = filter_missing_values(x, y);

    const VectorR x_rank = calculate_spearman_ranks(x_filter);
    const VectorR y_rank = calculate_spearman_ranks(y_filter);

    return linear_correlation(x_rank, y_rank);
}

Correlation logarithmic_correlation(const VectorR& x,
                                    const VectorR& y)
{
    return log_linear_correlation(x, y, Correlation::Form::Logarithmic);
}

Correlation logistic_correlation(const VectorR& x, const VectorR& y)
{
    return logistic_correlation(x, y, Correlation::Method::Pearson);
}

Correlation logistic_correlation(const MatrixR& x, const MatrixR& y)
{
    Correlation correlation;
    correlation.form = Correlation::Form::Sigmoid;

    const auto [x_filter, y_filter] = filter_missing_values(x, y);

    if (x_filter.rows() == y_filter.rows()
        && x_filter.cols() == y_filter.cols()
        && (x_filter.array() == y_filter.array()).all())
    {
        correlation.coefficient = 1.0f;
        return correlation;
    }

    if (x.cols() > 50 || y.cols() > 50)
    {
        logging::warning() << "Warning: One variable has too many categories.\n";
        return correlation;
    }

    if (x_filter.size() == 0 && y_filter.size() == 0)
        return correlation;

    ClassificationNetwork network({ x_filter.cols() }, Shape{}, { y_filter.cols() });
    network.compile(Device::CPU);
    network.set_parameters_glorot();

    fit_correlation(network, x_filter, y_filter, "MeanStandardDeviation", correlation, [](Loss& loss)
    {
        QuasiNewton quasi_newton(&loss);
        quasi_newton.set_maximum_epochs(500);
        quasi_newton.set_display(false);
        quasi_newton.train();
    });

    return correlation;
}

Correlation power_correlation(const VectorR& x, const VectorR& y)
{
    return log_linear_correlation(x, y, Correlation::Form::Power);
}

void Correlation::set_perfect()
{
    coefficient = 1.0f;
    intercept = 0.0f;
    slope = 1.0f;

    upper_confidence = 1.0f;
    lower_confidence = 1.0f;
    form = Correlation::Form::Identity;
}

}
