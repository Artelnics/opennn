// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/evaluation/evaluation.h"

#include <sstream>
#include <numeric>
#include <span>
#include <ranges>
#include <utility>
#include <limits>

#include "opennn/dataset/dataset.h"
#include "opennn/core/parallel_algorithms.h"
#include "opennn/network/layers/scaling_layer.h"
#include "opennn/network/network.h"
#include "opennn/core/statistics.h"
#include "opennn/training/error_functions.h"
#include "opennn/network/forward_propagation.h"
#include "opennn/dataset/batch.h"

namespace opennn
{

static VectorR get_scaling_ranges(const Network& network, Index outputs_number)
{
    const auto* endpoint = find_scaling_endpoint(network, VariableRole::Target);
    if (!endpoint) throw runtime_error("Output scaling endpoint not found.\n");
    const auto& scaling = endpoint->get_feature_scaling();
    throw_if(ssize(scaling.descriptives) != outputs_number,
             "Output scaling expects {} features, got {}.",
             outputs_number, scaling.descriptives.size());

    VectorR ranges(outputs_number);
    for (Index i = 0; i < outputs_number; ++i)
    {
        const Descriptives& descriptives = scaling.descriptives[size_t(i)];
        ranges(i) = abs(descriptives.maximum - descriptives.minimum);
    }

    return ranges;
}

static void check_classification_data(const MatrixR& targets, const MatrixR& outputs, bool binary = false)
{
    throw_if(targets.rows() != outputs.rows() || targets.cols() != outputs.cols()
             || targets.cols() == 0 || (binary && targets.cols() != 1),
             "Classification requires equally shaped targets and outputs with {}.",
             binary ? "one column" : "at least one column");
}

template<typename Visit>
static void for_each_classification(const MatrixR& targets, const MatrixR& outputs, float threshold, Visit&& visit,
                                    bool binary_only = false)
{
    check_classification_data(targets, outputs, binary_only);
    const bool binary = outputs.cols() == 1;
    for (Index row = 0; row < targets.rows(); ++row)
    {
        const Index target = binary ? (targets(row, 0) >= threshold ? 0 : 1)
                                    : maximal_index(targets.row(row));
        const Index output = binary ? (outputs(row, 0) >= threshold ? 0 : 1)
                                    : maximal_index(outputs.row(row));
        visit(row, target, output);
    }
}

static float classification_ratio(float numerator, Index denominator)
{
    return denominator == 0 ? 0.0f : numerator / float(denominator);
}

Evaluation::Evaluation(Network* new_network, Dataset* new_dataset)
    : network(new_network), dataset(new_dataset)
{
}

void Evaluation::check() const
{
    throw_if(!network, "Neural network is not set.");
    throw_if(!dataset, "Dataset is not set.");
}

Tensor<Evaluation::GoodnessOfFitAnalysis, 1> Evaluation::perform_goodness_of_fit_analysis() const
{
    const auto [all_targets, all_outputs] = get_targets_and_outputs();
    const Index outputs_number = all_outputs.cols();
    Tensor<GoodnessOfFitAnalysis, 1> goodness_of_fit_results(outputs_number);

    for (Index i = 0; i < outputs_number; ++i)
    {
        auto& fit = goodness_of_fit_results[i];
        fit.targets = all_targets.col(i);
        fit.outputs = all_outputs.col(i);
        fit.determination = calculate_determination(fit.outputs, fit.targets);
    }

    return goodness_of_fit_results;
}

void Evaluation::print_goodness_of_fit_analysis() const
{
    const auto fits = perform_goodness_of_fit_analysis();
    for (Index i = 0; i < fits.size(); ++i)
        fits(i).print();
}

pair<MatrixR, MatrixR> Evaluation::get_targets_and_outputs(const string& sample_role) const
{
    check();

    return infer(dataset->get_sample_indices(sample_role));
}

pair<MatrixR, MatrixR> Evaluation::infer(const vector<Index>& samples) const
{
    const Index count = ssize(samples);
    throw_if(count == 0, "Number of samples is zero.");

    Index limit = batch_size;
    if (limit <= 0)
    {
        limit = 256;
        if (!network->is_gpu())
        {
            // Wide CPU activations can require megabytes per sample.
            constexpr Index budget = Index(512) << 20;
            const Index bytes = get_aligned_bytes(network->get_forward_specs(1))
                              + dataset->get_shape(VariableRole::Input).size() * Index(sizeof(float));
            limit = clamp<Index>(budget / max<Index>(bytes, 1), 1, 4096);
        }
    }

    const auto features = dataset->get_feature_selection();
    const Index width = dataset->get_target_shape().size();
    vector<Index> rows;
    MatrixR targets(count, width), outputs, buffer;

    // Release the full batch and its arena before allocating a smaller final batch.
    for (Index start = 0; start < count;)
    {
        const Index size = min(limit, count - start);
        Batch batch(size, dataset, EffectiveConfig{});
        ForwardPropagation forward(size, network, ForwardPropagationMode::Inference);
        const auto predict = [&](const vector<Index>& indices, MatrixR& predictions)
        {
            batch.fill(indices, features, FillMode::Inference);
            if (width) targets.middleRows(start, size) = batch.get_targets().as_matrix();
            network->calculate_outputs(batch.get_inputs(), forward, predictions);
        };

        if (size == count)
        {
            predict(samples, outputs);
            break;
        }

        do
        {
            rows.assign(samples.begin() + start, samples.begin() + start + size);
            predict(rows, buffer);
            if (!start) outputs.resize(count, buffer.cols());
            outputs.middleRows(start, size) = buffer;
            start += size;
        }
        while (count - start >= size);
    }
    return {std::move(targets), std::move(outputs)};
}

Tensor3 Evaluation::calculate_error_data() const
{
    const auto testing = get_targets_and_outputs(); // A structured binding crashes Clang 17 in the loop.
    const Index testing_samples_number = testing.first.rows();
    const Index outputs_number = testing.second.cols();

    const VectorR ranges = get_scaling_ranges(*network, outputs_number);

    Tensor3 error_data(testing_samples_number, 3, outputs_number);

#pragma omp parallel for
    for (Index sample = 0; sample < testing_samples_number; ++sample)
    {
        // Each sample owns one contiguous 3-by-outputs block of the row-major tensor.
        Eigen::Map<MatrixR> channels(error_data.data() + sample * 3 * outputs_number,
                                     3, outputs_number);
        channels.row(0) = (testing.first.row(sample) - testing.second.row(sample)).cwiseAbs();
        channels.row(1) = channels.row(0).array() / ranges.transpose().array();
        channels.row(2) = channels.row(1) * 100.0f;
    }

    return error_data;
}

MatrixR Evaluation::calculate_percentage_error_data() const
{
    const auto [targets, outputs] = get_targets_and_outputs();

    const VectorR ranges = get_scaling_ranges(*network, outputs.cols());
    const MatrixR errors = targets - outputs;
    MatrixR error_data = ((errors.array() * 100.0f).rowwise() / ranges.transpose().array()).matrix();
    error_data = error_data.array().isFinite().select(error_data.array(), 0.0f).matrix();

    return error_data;
}

vector<vector<Descriptives>> Evaluation::calculate_error_data_descriptives() const
{

    const Tensor3 error_data = calculate_error_data();

    const Index testing_samples_number = error_data.dimension(0);
    const Index outputs_number = error_data.dimension(2);

    vector<vector<Descriptives>> descriptives(outputs_number);

    for (Index i = 0; i < outputs_number; ++i)
    {
        MatrixR matrix_error(testing_samples_number, 3);

        for (Index sample = 0; sample < testing_samples_number; ++sample)
            for (Index column = 0; column < 3; ++column)
                matrix_error(sample, column) = error_data(sample, column, i);

        descriptives[i] = opennn::descriptives(matrix_error);
    }

    return descriptives;
}

vector<Histogram> Evaluation::calculate_error_data_histograms(const Index bins_number) const
{
    const MatrixR error_data = calculate_percentage_error_data();

    vector<Histogram> histograms(error_data.cols());
    for (Index i = 0; i < error_data.cols(); ++i)
        histograms[i] = histogram_centered(error_data.col(i), 0.0f, bins_number);

    return histograms;
}

static void squared_errors(const MatrixR& targets, const MatrixR& outputs, VectorR& errors)
{
    const float sum = (outputs.array() - targets.array()).square().sum();
    const VectorR center = mean(targets);
    const float variation = (targets.rowwise() - center.transpose()).squaredNorm();
    errors(0) = sum;
    errors(1) = sum / (2.0f * float(targets.rows()));
    errors(2) = sqrt(errors(1));
    errors(3) = sum / (2.0f * (variation + EPSILON));
}

VectorR Evaluation::calculate_errors(const MatrixR& targets, const MatrixR& outputs) const
{
    VectorR errors(5);
    squared_errors(targets, outputs, errors);
    errors(4) = (outputs - targets).array().abs().pow(1.5f).sum() / float(targets.rows());
    return errors;
}

VectorR Evaluation::calculate_errors(const string& sample_role) const
{
    const auto [targets, outputs] = get_targets_and_outputs(sample_role);

    return calculate_errors(targets, outputs);
}

VectorR Evaluation::calculate_reconstruction_errors(const MatrixR& targets,
                                                    const MatrixR& reconstructions) const
{
    throw_if(targets.rows() == 0 || targets.cols() == 0,
             "Evaluation::calculate_reconstruction_errors: matrices cannot be empty.");
    throw_if(targets.rows() != reconstructions.rows() || targets.cols() != reconstructions.cols(),
             "Evaluation::calculate_reconstruction_errors: target and reconstruction shapes must match.");
    throw_if(!targets.array().isFinite().all() || !reconstructions.array().isFinite().all(),
             "Evaluation::calculate_reconstruction_errors: matrices must contain finite values.");

    return (targets - reconstructions).array().abs().rowwise().mean();
}

VectorR Evaluation::calculate_reconstruction_errors(const string& sample_role) const
{
    const auto [targets, reconstructions] = get_targets_and_outputs(sample_role);
    return calculate_reconstruction_errors(targets, reconstructions);
}

Evaluation::ReconstructionErrorStatistics
Evaluation::calculate_reconstruction_error_statistics(const VectorR& errors) const
{
    throw_if(errors.size() == 0,
             "Evaluation::calculate_reconstruction_error_statistics: errors cannot be empty.");
    throw_if(!errors.array().isFinite().all(),
             "Evaluation::calculate_reconstruction_error_statistics: errors must be finite.");

    const auto errors_double = errors.cast<double>();
    const double mean = errors_double.mean();
    const double variance = (errors_double.array() - mean).square().mean();

    return {errors.minCoeff(), errors.maxCoeff(), static_cast<float>(mean),
            static_cast<float>(sqrt(variance))};
}

float Evaluation::calculate_anomaly_threshold(
    const ReconstructionErrorStatistics& statistics,
    const float standard_deviations) const
{
    throw_if(!isfinite(standard_deviations) || standard_deviations < 0.0f,
             "Evaluation::calculate_anomaly_threshold: standard deviation multiplier must be finite and nonnegative.");
    throw_if(!isfinite(statistics.mean)
             || !isfinite(statistics.population_standard_deviation),
             "Evaluation::calculate_anomaly_threshold: statistics must be finite.");
    throw_if(statistics.population_standard_deviation < 0.0f,
             "Evaluation::calculate_anomaly_threshold: standard deviation cannot be negative.");

    const float threshold = statistics.mean
                          + standard_deviations * statistics.population_standard_deviation;
    throw_if(!isfinite(threshold),
             "Evaluation::calculate_anomaly_threshold: calculated threshold must be finite.");
    return threshold == 0.0f ? nextafter(0.0f, 1.0f) : threshold;
}

VectorI Evaluation::calculate_anomaly_predictions(const VectorR& errors,
                                                  const float threshold) const
{
    throw_if(!isfinite(threshold),
             "Evaluation::calculate_anomaly_predictions: threshold must be finite.");
    throw_if(!errors.array().isFinite().all(),
             "Evaluation::calculate_anomaly_predictions: errors must be finite.");

    return (errors.array() >= threshold).cast<Index>().matrix();
}

VectorR Evaluation::calculate_classification_errors(const string& sample_role) const
{
    auto [targets, outputs] = get_targets_and_outputs(sample_role);
    check_classification_data(targets, outputs);
    const bool binary = outputs.cols() == 1;
    const TensorView outputs_view(outputs.data(), {outputs.rows(), outputs.cols()});
    const TensorView targets_view(targets.data(), {targets.rows(), targets.cols()});

    VectorR errors(binary ? 6 : 5);
    squared_errors(targets, outputs, errors);
    if (binary)
    {
        binary_cross_entropy(outputs_view, targets_view, errors(4), nullptr);

        const auto [negatives, positives] = dataset->count_binary_targets("Training");
        const float positive_weight = negatives && positives ? float(negatives) / float(positives) : 1.0f;
        weighted_squared_error(outputs_view, targets_view, positive_weight, 1.0f, errors(5), nullptr);
    }
    else
        categorical_cross_entropy(outputs_view, targets_view, errors(4), nullptr);

    return errors;
}

float Evaluation::calculate_determination(const VectorR& outputs, const VectorR& targets) const
{
    const auto x = targets.array() - targets.mean();
    const auto y = outputs.array() - outputs.mean();
    const float denominator = sqrt(x.square().sum() * y.square().sum());
    if (denominator < EPSILON) return 0.0f;

    const float r = (x * y).sum() / denominator;
    return r * r;
}

MatrixI Evaluation::calculate_confusion(const float decision_threshold) const
{
    const auto [targets, outputs] = get_targets_and_outputs();

    return calculate_confusion(targets, outputs, decision_threshold);
}

MatrixI Evaluation::calculate_confusion(const MatrixR& targets,
                                        const MatrixR& outputs,
                                        float decision_threshold) const
{
    const Index num_classes = max<Index>(outputs.cols(), 2);

    MatrixI confusion = MatrixI::Zero(num_classes + 1, num_classes + 1);

    for_each_classification(targets, outputs, decision_threshold, [&](Index, Index target_class, Index output_class)
    {
        confusion(target_class, output_class)++;
        confusion(target_class, num_classes)++;
        confusion(num_classes, output_class)++;
    });

    confusion(num_classes, num_classes) = targets.rows();

    return confusion;
}

static vector<Index> rank_scores(const MatrixR& outputs)
{
    // Ranking: descending score, ascending index on ties, NaN scores last.
    // The key (is NaN, -score, index) is a strict total order for every input.

    vector<Index> ranking(static_cast<size_t>(outputs.rows()));
    iota(ranking.begin(), ranking.end(), Index(0));

    sort_parallel_if_large(ranking.begin(), ranking.end(), [&outputs](Index a, Index b)
    {
        const float score_a = outputs(a, 0);
        const float score_b = outputs(b, 0);
        const bool nan_a = isnan(score_a);
        const bool nan_b = isnan(score_b);

        if (nan_a != nan_b) return nan_b;
        if (!nan_a && score_a != score_b) return score_a > score_b;
        return a < b;
    });

    return ranking;
}

static Index check_ranking_data(const MatrixR& targets, const MatrixR& outputs, bool require_roc)
{
    check_classification_data(targets, outputs, true);
    const Index positives = (targets.array() >= 0.5f).count();
    throw_if(positives == 0, "Ranking requires positive samples.");
    if (require_roc)
    {
        throw_if(positives == targets.rows(), "ROC requires negative samples.");
        throw_if(!targets.allFinite() || !outputs.allFinite(), "ROC targets and scores must be finite.");
    }
    return positives;
}

// Gain visits high scores first. ROC uses the same ranking from low to high,
// emitting one point per distinct score before removing its entire tie group.
static MatrixR roc_from_ranking(const MatrixR& targets, const MatrixR& outputs,
                                span<const Index> ranking, Index total_positives)
{
    const Index total_negatives = targets.rows() - total_positives;
    MatrixR roc_curve(outputs.rows() + 1, 3);
    Index true_positive = total_positives;
    Index false_positive = total_negatives;
    Index row = 0;
    for (const Index index : views::reverse(ranking))
    {
        const float threshold = outputs(index, 0);
        if (row == 0 || threshold != roc_curve(row - 1, 2))
        {
            roc_curve(row, 0) = float(false_positive) / float(total_negatives);
            roc_curve(row, 1) = float(true_positive) / float(total_positives);
            roc_curve(row++, 2) = threshold;
        }
        if (targets(index, 0) >= 0.5f) --true_positive;
        else --false_positive;
    }
    roc_curve(row, 0) = 0.0f;
    roc_curve(row, 1) = 0.0f;
    roc_curve(row++, 2) = nextafter(outputs(ranking.front(), 0),
                                   numeric_limits<float>::infinity());
    roc_curve.conservativeResize(row, 3);

    return roc_curve;
}

static MatrixR gain_from_ranking(const MatrixR& targets, span<const Index> ranking, Index total_positives)
{
    const Index samples_number = targets.rows();
    constexpr Index steps_number = 20;

    MatrixR cumulative_gain(steps_number + 1, 2);
    cumulative_gain.row(0) << 0.0f, 0.0f;

    Index ranked = 0;
    Index positives_found = 0;

    for (Index step = 1; step <= steps_number; ++step)
    {
        const Index depth = step * samples_number / steps_number;

        for (; ranked < depth; ++ranked)
            if (targets(ranking[size_t(ranked)], 0) >= 0.5f)
                ++positives_found;

        cumulative_gain(step, 0) = float(step) / float(steps_number);
        cumulative_gain(step, 1) = float(positives_found) / float(total_positives);
    }

    return cumulative_gain;
}

Evaluation::BinaryClassificationAnalysis Evaluation::perform_binary_classification_analysis(float threshold) const
{
    const auto [targets, outputs] = get_targets_and_outputs();
    return perform_binary_classification_analysis(targets, outputs, threshold);
}

Evaluation::BinaryClassificationAnalysis Evaluation::perform_binary_classification_analysis(
    const MatrixR& targets, const MatrixR& outputs, float threshold) const
{
    const Index positives = check_ranking_data(targets, outputs, true);
    const auto ranking = rank_scores(outputs);

    BinaryClassificationAnalysis result;
    result.confusion = calculate_confusion(targets, outputs, threshold);
    result.metrics = calculate_binary_classification_tests(result.confusion);
    result.roc_curve = roc_from_ranking(targets, outputs, ranking, positives);
    result.area_under_curve = calculate_area_under_curve(result.roc_curve);
    result.confidence_limit = calculate_area_under_curve_confidence_limit(
        result.area_under_curve, positives, targets.rows() - positives);
    result.optimal_threshold = calculate_optimal_threshold(result.roc_curve);
    result.cumulative_gain = gain_from_ranking(targets, ranking, positives);
    result.lift_chart = calculate_lift_chart(result.cumulative_gain);
    return result;
}

MatrixR Evaluation::calculate_roc_curve(const MatrixR& targets, const MatrixR& outputs) const
{
    const Index positives = check_ranking_data(targets, outputs, true);
    return roc_from_ranking(targets, outputs, rank_scores(outputs), positives);
}

float Evaluation::calculate_area_under_curve(const MatrixR& roc_curve) const
{
    double area_under_curve = 0.0;

    for (Index i = 1; i < roc_curve.rows(); ++i)
        area_under_curve += (double(roc_curve(i,0)) - double(roc_curve(i-1,0)))
                          * (double(roc_curve(i,1)) + double(roc_curve(i-1,1)));

    return float(fabs(area_under_curve) / 2.0);
}

float Evaluation::calculate_area_under_curve_confidence_limit(const MatrixR& targets, const MatrixR& outputs) const
{
    const Index positives = check_ranking_data(targets, outputs, true);
    const auto curve = roc_from_ranking(targets, outputs, rank_scores(outputs), positives);
    return calculate_area_under_curve_confidence_limit(calculate_area_under_curve(curve),
                                                       positives, targets.rows() - positives);
}

float Evaluation::calculate_area_under_curve_confidence_limit(float area_under_curve,
                                                              Index total_positives,
                                                              Index total_negatives) const
{
    throw_if(total_positives <= 0 || total_negatives <= 0, "AUC confidence requires both classes.");

    const float Q_1 = area_under_curve/(2.0f - area_under_curve);
    const float Q_2 = (2.0f * area_under_curve * area_under_curve) / (1.0f + area_under_curve);

    constexpr float z_95 = 1.64485f;
    const float auc_squared = area_under_curve * area_under_curve;
    return z_95 * sqrt((area_under_curve * (1.0f - area_under_curve)
                        + (float(total_positives) - 1.0f) * (Q_1 - auc_squared)
                        + (float(total_negatives) - 1.0f) * (Q_2 - auc_squared))
                       / float(total_positives * total_negatives));
}

float Evaluation::calculate_optimal_threshold(const MatrixR& roc_curve) const
{
    float optimal_threshold = 0.5f;
    float minimum_distance = MAX;
    for (Index i = 0; i < roc_curve.rows(); ++i)
    {
        const float distance = hypot(roc_curve(i, 0), roc_curve(i, 1) - 1.0f);

        if (distance < minimum_distance)
        {
            optimal_threshold = roc_curve(i, 2);
            minimum_distance = distance;
        }
    }

    return optimal_threshold;
}

MatrixR Evaluation::calculate_cumulative_gain(const MatrixR& targets, const MatrixR& outputs) const
{
    const Index positives = check_ranking_data(targets, outputs, false);
    return gain_from_ranking(targets, rank_scores(outputs), positives);
}

MatrixR Evaluation::calculate_lift_chart(const MatrixR& cumulative_gain) const
{
    throw_if(cumulative_gain.rows() == 0 || cumulative_gain.cols() != 2,
             "Lift chart requires a nonempty two-column cumulative gain curve.");
    MatrixR lift_chart = cumulative_gain;
    lift_chart.row(0) << 0.0f, 1.0f;
    for (Index i = 1; i < lift_chart.rows(); ++i)
        lift_chart(i, 1) /= lift_chart(i, 0);
    return lift_chart;
}

MatrixR Evaluation::perform_lift_chart_analysis() const
{
    const auto [targets, outputs] = get_targets_and_outputs();
    return calculate_lift_chart(calculate_cumulative_gain(targets, outputs));
}

Evaluation::BinaryClassificationRates Evaluation::calculate_binary_classification_rates(float threshold) const
{
    check();
    const auto indices = dataset->get_sample_indices(SampleRole::Testing);
    const auto [targets, outputs] = infer(indices);
    return calculate_binary_classification_rates(targets, outputs, indices, threshold);
}

Evaluation::BinaryClassificationRates Evaluation::calculate_binary_classification_rates(
    const MatrixR& targets, const MatrixR& outputs, const vector<Index>& indices, float threshold) const
{
    throw_if(ssize(indices) != targets.rows(), "Classification sample-index count must match the data rows.");
    BinaryClassificationRates rates;
    for_each_classification(targets, outputs, threshold, [&](Index row, Index target, Index output)
    {
        auto& cell = target == 0
            ? (output == 0 ? rates.true_positives_indices : rates.false_negatives_indices)
            : (output == 0 ? rates.false_positives_indices : rates.true_negatives_indices);
        cell.push_back(indices[row]);
    }, true);
    return rates;
}

Tensor<VectorI, 2> Evaluation::calculate_multiple_classification_rates() const
{
    check();
    const auto indices = dataset->get_sample_indices(SampleRole::Testing);
    const auto [targets, outputs] = infer(indices);
    return calculate_multiple_classification_rates(targets, outputs, indices);
}

Tensor<VectorI, 2> Evaluation::calculate_multiple_classification_rates(
    const MatrixR& targets, const MatrixR& outputs, const vector<Index>& testing_indices) const
{
    const Index targets_number = targets.cols();

    throw_if(targets_number < 2 || outputs.cols() != targets_number,
             "Evaluation::calculate_multiple_classification_rates requires one column per class "
             "(got {} target and {} output columns); use calculate_binary_classification_rates for a single output.",
             targets_number, outputs.cols());
    throw_if(ssize(testing_indices) != targets.rows(), "Classification sample-index count must match the data rows.");

    Tensor<VectorI, 2> multiple_classification_rates(targets_number, targets_number);

    MatrixI positions = calculate_confusion(targets, outputs);

    for (Index i = 0; i < targets_number; ++i)
        for (Index j = 0; j < targets_number; ++j)
            multiple_classification_rates(i, j).resize(positions(i, j));

    positions.setZero();
    for_each_classification(targets, outputs, 0.5f, [&](Index row, Index target_index, Index output_index)
    {
        VectorI& samples = multiple_classification_rates(target_index, output_index);
        samples(positions(target_index, output_index)++) = testing_indices[size_t(row)];
    });

    return multiple_classification_rates;
}

VectorR Evaluation::calculate_binary_classification_tests(const float decision_threshold) const
{
    const auto [targets, outputs] = get_targets_and_outputs();
    return calculate_binary_classification_tests(targets, outputs, decision_threshold);
}

VectorR Evaluation::calculate_binary_classification_tests(const MatrixR& targets, const MatrixR& outputs,
                                                          float threshold) const
{
    check_classification_data(targets, outputs, true);
    return calculate_binary_classification_tests(calculate_confusion(targets, outputs, threshold));
}

VectorR Evaluation::calculate_binary_classification_tests(const MatrixI& confusion) const
{
    throw_if(confusion.rows() != confusion.cols() || (confusion.rows() != 2 && confusion.rows() != 3),
             "Binary confusion requires a 2 by 2 matrix, optionally with a totals row and column.");
    const Index tp = confusion(0, 0), fn = confusion(0, 1);
    const Index fp = confusion(1, 0), tn = confusion(1, 1);
    throw_if(min({tp, fn, fp, tn}) < 0, "Confusion counts cannot be negative.");
    const Index positive = tp + fn, negative = fp + tn;
    const Index predicted_positive = tp + fp, predicted_negative = fn + tn;
    const Index count = positive + negative;

    VectorR metrics = VectorR::Zero(BinaryMetricCount);
    metrics(Accuracy) = classification_ratio(float(tp + tn), count);
    metrics(ErrorRate) = classification_ratio(float(fp + fn), count);
    metrics(Sensitivity) = classification_ratio(float(tp), positive);
    metrics(Specificity) = classification_ratio(float(tn), negative);
    metrics(Precision) = classification_ratio(float(tp), predicted_positive);
    metrics(F1Score) = classification_ratio(2.0f * float(tp), 2 * tp + fp + fn);
    metrics(FalsePositiveRate) = classification_ratio(float(fp), negative);
    metrics(FalseDiscoveryRate) = classification_ratio(float(fp), predicted_positive);
    metrics(FalseNegativeRate) = classification_ratio(float(fn), positive);
    metrics(NegativePredictiveValue) = classification_ratio(float(tn), predicted_negative);

    // Preserve the conventions for perfect accuracy and zero denominators.
    if (abs(metrics(Accuracy) - 1.0f) < EPSILON)
        metrics(PositiveLikelihoodRatio) = metrics(NegativeLikelihoodRatio) = 1.0f;
    else
    {
        if (abs(1.0f - metrics(Specificity)) >= EPSILON)
            metrics(PositiveLikelihoodRatio) = metrics(Sensitivity) / (1.0f - metrics(Specificity));
        if (metrics(Specificity) >= EPSILON)
            metrics(NegativeLikelihoodRatio) = (1.0f - metrics(Sensitivity)) / metrics(Specificity);
    }

    const double normalization = sqrt(double(predicted_positive) * double(positive)
                                      * double(negative) * double(predicted_negative));
    if (normalization != 0.0)
        metrics(MatthewsCorrelation) = float((double(tp) * double(tn) - double(fp) * double(fn)) / normalization);
    metrics(Informedness) = metrics(Sensitivity) + metrics(Specificity) - 1.0f;
    metrics(Markedness) = metrics(Precision) + (negative ? metrics(NegativePredictiveValue) : 0.0f) - 1.0f;
    return metrics;
}

void Evaluation::print_binary_classification_tests() const
{
    const auto metrics = calculate_binary_classification_tests();
    logging::info() << "Binary classification tests: \n"
                    << "Classification accuracy : " << metrics(Accuracy) << "\n"
                    << "Error rate              : " << metrics(ErrorRate) << "\n"
                    << "Sensitivity             : " << metrics(Sensitivity) << "\n"
                    << "Specificity             : " << metrics(Specificity) << "\n";
}

void Evaluation::print_multiple_classification_tests() const
{
    const auto [targets, outputs] = get_targets_and_outputs();
    const Index classes_number = targets.cols();

    throw_if(classes_number < 2 || outputs.cols() != classes_number,
             "Evaluation::print_multiple_classification_tests requires one column per class "
             "(got {} target and {} output columns); use print_binary_classification_tests for a single output.",
             classes_number, outputs.cols());

    const MatrixI confusion = calculate_confusion(targets, outputs);
    const Index samples_number = confusion(classes_number, classes_number);

    const Index correct = confusion.topLeftCorner(classes_number, classes_number).trace();
    const float accuracy = classification_ratio(float(correct), samples_number);

    ostringstream report;
    report << "Multiple classification tests: \n"
           << "Classification accuracy : " << accuracy << "\n"
           << "Confusion matrix:\n" << confusion << "\n";
    logging::info() << report.str();
}

void Evaluation::GoodnessOfFitAnalysis::save(const filesystem::path& file_name) const
{
    ofstream file(file_name);

    throw_if(!file.is_open(), "Cannot open file {}.", file_name.string());

    file << "Goodness-of-fit analysis\n"
         << "Determination: " << determination << "\n";
}

void Evaluation::GoodnessOfFitAnalysis::print() const
{
    logging::info() << "Goodness-of-fit analysis" << "\n"
         << "Determination: " << determination << "\n";

}

void Evaluation::BinaryClassificationAnalysis::print() const
{
    logging::info() << "Binary classification analysis\n";
    if (metrics.size() == BinaryMetricCount)
        logging::info() << "Accuracy: " << metrics(Accuracy) << "\nF1 score: " << metrics(F1Score) << "\n";
    logging::info() << "Area Under Curve: " << area_under_curve << "\n"
                    << "Confidence Limit: " << confidence_limit << "\n"
                    << "Optimal Threshold: " << optimal_threshold << "\n";
}

}
