// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/core/opennn_types.h"

namespace opennn
{

class Dataset;
class Network;

struct Descriptives;
struct Histogram;

class Evaluation
{
public:

    explicit Evaluation(Network* = nullptr, Dataset* = nullptr);

    struct GoodnessOfFitAnalysis
    {
        float determination = 0.0f;
        VectorR targets;
        VectorR outputs;

        void save(const filesystem::path&) const;
        void print() const;
    };

    // Stable positions in the binary metrics vector.
    enum BinaryMetric : Index
    {
        Accuracy, ErrorRate, Sensitivity, Specificity, Precision,
        PositiveLikelihoodRatio, NegativeLikelihoodRatio, F1Score,
        FalsePositiveRate, FalseDiscoveryRate, FalseNegativeRate, NegativePredictiveValue,
        MatthewsCorrelation, Informedness, Markedness, BinaryMetricCount
    };

    struct BinaryClassificationAnalysis
    {
        MatrixI confusion;
        VectorR metrics;
        MatrixR roc_curve, cumulative_gain, lift_chart;
        float area_under_curve = 0;
        float confidence_limit = 0;
        float optimal_threshold = 0;

        void print() const;
    };

    // Neural Designer reads the ROC members of the binary analysis through this name.
    using RocAnalysis = BinaryClassificationAnalysis;

    struct BinaryClassificationRates
    {
        vector<Index> true_positives_indices;
        vector<Index> false_positives_indices;
        vector<Index> false_negatives_indices;
        vector<Index> true_negatives_indices;
    };

    struct ReconstructionErrorStatistics
    {
        float minimum = 0.0f;
        float maximum = 0.0f;
        float mean = 0.0f;
        float population_standard_deviation = 0.0f;
    };

    const Network* get_network() const { return network; }
    const Dataset* get_dataset() const { return dataset; }
    void set_network(Network* new_network) { network = new_network; }
    void set_dataset(Dataset* new_dataset) { dataset = new_dataset; }
    void set_batch_size(Index new_batch_size) { batch_size = new_batch_size; }
    void check() const;
    pair<MatrixR, MatrixR> get_targets_and_outputs(const string& sample_role = "Testing") const;

    // Regression errors and fit.
    Tensor3 calculate_error_data() const;
    MatrixR calculate_percentage_error_data() const;
    vector<vector<Descriptives>> calculate_error_data_descriptives() const;
    vector<Histogram> calculate_error_data_histograms(const Index = 10) const;
    VectorR calculate_errors(const MatrixR&, const MatrixR&) const;
    VectorR calculate_errors(const string&) const;
    float calculate_determination(const VectorR&, const VectorR&) const;
    Tensor<GoodnessOfFitAnalysis, 1> perform_goodness_of_fit_analysis() const;
    void print_goodness_of_fit_analysis() const;

    // Reconstruction and anomaly detection.
    VectorR calculate_reconstruction_errors(const MatrixR&, const MatrixR&) const;
    VectorR calculate_reconstruction_errors(const string&) const;
    ReconstructionErrorStatistics calculate_reconstruction_error_statistics(const VectorR&) const;
    float calculate_anomaly_threshold(const ReconstructionErrorStatistics&, float = 1.0f) const;
    VectorI calculate_anomaly_predictions(const VectorR&, float) const;

    // Classification metrics, confusion counts and original sample IDs.
    VectorR calculate_classification_errors(const string& sample_role) const;
    // Neural Designer calls these names. The output width selects the binary or multiple-class errors.
    VectorR calculate_binary_classification_errors(const string& sample_role) const
    { return calculate_classification_errors(sample_role); }
    VectorR calculate_multiple_classification_errors(const string& sample_role) const
    { return calculate_classification_errors(sample_role); }
    // The full analysis requires finite scores and both classes. Only the decision
    // metrics use the custom threshold. ROC and gain use 0.5 for the target labels.
    BinaryClassificationAnalysis perform_binary_classification_analysis(float threshold = 0.5f) const;
    BinaryClassificationAnalysis perform_binary_classification_analysis(
        const MatrixR& targets, const MatrixR& outputs, float threshold = 0.5f) const;
    // Neural Designer calls this name for the analysis of the testing samples.
    RocAnalysis perform_roc_analysis() const { return perform_binary_classification_analysis(); }
    VectorR calculate_binary_classification_tests(float threshold = 0.5f) const;
    VectorR calculate_binary_classification_tests(const MatrixR&, const MatrixR&, float threshold = 0.5f) const;
    // Rows are actual classes, columns are predictions. Positive comes first, totals are optional.
    VectorR calculate_binary_classification_tests(const MatrixI& confusion) const;
    void print_binary_classification_tests() const;
    void print_multiple_classification_tests() const;
    MatrixI calculate_confusion(const MatrixR&, const MatrixR&, float = 0.50) const;
    MatrixI calculate_confusion(const float = 0.50) const;
    BinaryClassificationRates calculate_binary_classification_rates(float threshold = 0.5f) const;
    BinaryClassificationRates calculate_binary_classification_rates(
        const MatrixR&, const MatrixR&, const vector<Index>& indices, float threshold = 0.5f) const;
    Tensor<VectorI, 2> calculate_multiple_classification_rates() const;
    Tensor<VectorI, 2> calculate_multiple_classification_rates(const MatrixR&, const MatrixR&, const vector<Index>&) const;

    // Ranking curves.
    MatrixR calculate_roc_curve(const MatrixR&, const MatrixR&) const;
    float calculate_area_under_curve(const MatrixR&) const;
    float calculate_area_under_curve_confidence_limit(const MatrixR&, const MatrixR&) const;
    float calculate_area_under_curve_confidence_limit(float, Index, Index) const;
    float calculate_optimal_threshold(const MatrixR&) const;
    MatrixR calculate_cumulative_gain(const MatrixR&, const MatrixR&) const;
    MatrixR calculate_lift_chart(const MatrixR&) const;
    // Lift chart of the testing samples, which Neural Designer calls. It requires positive
    // samples but, unlike the full analysis, neither negative samples nor finite scores.
    MatrixR perform_lift_chart_analysis() const;

private:

    pair<MatrixR, MatrixR> infer(const vector<Index>& samples) const;

    Network* network = nullptr;
    Dataset* dataset = nullptr;
    Index batch_size = 0;
};

}
