// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/dataset/dataset.h"
#include "opennn/dataset/correlations.h"
#include "opennn/core/statistics.h"
#include "opennn/core/io_utilities.h"
#include "opennn/dataset/field_parsing.h"

#include <utility>

namespace opennn
{

class TabularDataset : public Dataset
{

public:

    enum class MissingValuesMethod{Unuse, Mean, Median, Interpolation};

    TabularDataset(const Index = 0,
                   const Shape& = {0},
                   const Shape& = {0});

    TabularDataset(const filesystem::path&,
                   const string&,
                   bool has_header = true,
                   bool has_sample_ids = false,
                   const Codification& = Codification::UTF8);

    Index get_samples_number() const noexcept override
    {
        return storage_mode == StorageMode::BinaryFile
             ? ssize(sample_roles)
             : data.rows();
    }
    using Dataset::get_samples_number;

    using Dataset::get_data;
    MatrixR get_data(const string& sample_role, const string& variable_role) const { return get_data_from_indices(get_sample_indices(sample_role), get_feature_indices(variable_role)); }
    MatrixR get_data_from_indices(const vector<Index>&, const vector<Index>&) const;

    MatrixR get_variable_data(Index) const;
    MatrixR get_variable_data(Index, const vector<Index>&) const;

    MatrixR get_feature_data(const string&) const;

    // Windows use the current feature roles; sample indices remain raw row starts.
    // Configuration creates chronological splits with complete windows in each split.
    void configure_forecasting(Index past, Index future = 1, bool multi_target = false);
    void clear_forecasting();
    bool is_forecasting() const noexcept { return past_time_steps > 0; }
    Index get_past_time_steps() const noexcept { return past_time_steps; }
    Index get_future_time_steps() const noexcept { return future_time_steps; }
    bool get_multi_target() const noexcept { return multi_target; }
    // Returns a copy of the selected input windows in sample/time/feature order.
    Tensor3 get_sequence_data(const string& sample_role, const string& feature_role) const;

    MatrixR calculate_autocorrelations(Index = 10) const;
    Tensor3 calculate_cross_correlations(Index = 10) const;
    vector<Variable> get_model_input_variables() const override;
    vector<Variable> get_model_target_variables() const override;
    bool sample_order_matters() const noexcept override { return is_forecasting(); }
    void resize_input_shape(Index) override;
    void resize_target_shape(Index) override;

    void set(Index = 0, const Shape& = {}, const Shape& = {});
    void set(const filesystem::path&,
             const string&,
             bool new_has_header = true,
             bool new_has_ids = false,
             const Codification& = Codification::UTF8);
    void set(const filesystem::path&);

    using Dataset::set_storage_mode;
    void set_storage_mode(StorageMode) override;

    void set_binary_cache_path(const filesystem::path&);

    vector<string> get_feature_scalers(const string&) const;

    void set_variable_scalers(const string&);
    void set_variable_scalers(const vector<string>&);
    void set_default_variable_scalers();

    MissingValuesMethod get_missing_values_method() const { return missing_values_method; }
    string get_missing_values_method_string() const;
    const string& get_missing_values_label() const { return missing_values_label; }
    Index get_missing_values_number() const { return missing_values_number; }

    const NumberFormat& get_number_format() const { return number_format; }

    void set_number_format(const NumberFormat& new_number_format)
    {
        number_format = new_number_format;
        number_format_automatic = false;
    }

    void set_number_format_auto() { number_format = {}; number_format_automatic = true; }

    void set_missing_values_label(string label) { missing_values_label = std::move(label); }
    void set_missing_values_method(const MissingValuesMethod& method) { missing_values_method = method; }
    void set_missing_values_method(const string&);

    void scrub_missing_values() override;
    void calculate_missing_values_statistics();
    void impute_missing_values_statistic(const MissingValuesMethod&);
    void reuse_input_incomplete_rows_binary();
    virtual void impute_missing_values_unuse();
    virtual void impute_missing_values_interpolate();

    vector<string> unuse_uncorrelated_variables(const float = 0.25f);
    vector<string> unuse_collinear_variables(const float = 0.95f);
    vector<string> unuse_least_correlated_variables(const Index inputs_to_keep);

    vector<Descriptives> calculate_feature_descriptives() const;
    vector<Descriptives> calculate_feature_descriptives(const string&) const;
    vector<Descriptives> calculate_feature_descriptives(const string&, const vector<Index>&) const;

    vector<Descriptives> calculate_variable_descriptives_positive_samples() const { return calculate_variable_descriptives_samples(true); }
    vector<Descriptives> calculate_variable_descriptives_negative_samples() const { return calculate_variable_descriptives_samples(false); }
    vector<Descriptives> calculate_variable_descriptives_categories(Index) const;

    vector<Histogram> calculate_variable_distributions(const Index = 10) const;
    vector<BoxPlot> calculate_variables_box_plots() const;

    Tensor<Correlation, 2> calculate_input_variable_correlations(Correlation::Method, const string&) const;
    Tensor<Correlation, 2> calculate_input_variable_pearson_correlations() const { return calculate_input_variable_correlations(Correlation::Method::Pearson, "pearson"); }
    Tensor<Correlation, 2> calculate_input_variable_spearman_correlations() const { return calculate_input_variable_correlations(Correlation::Method::Spearman, "spearman"); }

    Tensor<Correlation, 2> calculate_input_target_variable_correlations(
        Correlation (*)(const MatrixR&, const MatrixR&), const string&) const;
    Tensor<Correlation, 2> calculate_input_target_variable_pearson_correlations() const { return calculate_input_target_variable_correlations(correlation, "pearson"); }
    Tensor<Correlation, 2> calculate_input_target_variable_spearman_correlations() const { return calculate_input_target_variable_correlations(correlation_spearman, "spearman"); }

    MatrixR calculate_input_target_correlation_values() const override { return get_correlation_values(calculate_input_target_variable_pearson_correlations()); }

    FeatureScaling calculate_used_feature_scaling(VariableRole) const override;

    FeatureScaling prepare_training_scaling(
        VariableRole,
        const FeatureScaling&,
        Index) override;
    bool configure_training_inputs(bool apply_in_batch) override;
    void clear_training_scaling() noexcept override;
    void enable_device_residency() override;

    VectorI calculate_target_distribution() const override;
    vector<vector<Index>> calculate_Tukey_outliers(float cleaning_parameter = 1.5f, bool replace_with_nan = false);
    vector<vector<Index>> replace_Tukey_outliers_with_NaN(const float = 1.5f);

    bool has_nan() const override;
    bool has_nan_row(Index row_index) const { return data.row(row_index).array().isNaN().any(); }

    VectorI count_nans_per_variable() const;
    Index count_rows_with_nan() const { return data.array().isNaN().rowwise().any().count(); }
    Index count_nan() const { return data.array().isNaN().count(); }

    void set_data_random();
    void set_data_integer(const Index);
    void set_data_binary_classification();

    void from_JSON(const Json&) override;
    void to_JSON(Json&) const override;

    void read_csv();

    // Appends the rows of a CSV file laid out like the data source, matching
    // columns by header name, and returns how many. Variables and existing roles
    // do not change; a new sample is Training, or None when a used variable is
    // missing or has an unknown category. The first verified_rows rows of the
    // file must be the samples already held. Requires StorageMode::Matrix.
    Index append_csv(const filesystem::path&, Index verified_rows = 0);

    void fill_inputs(const vector<Index>&,
                     const vector<Index>&,
                     float*,
                     FillMode,
                     ColumnContiguity column_contiguity = ColumnContiguity::Unknown) const override;

    void fill_decoder(const vector<Index>&,
                      const vector<Index>&,
                      float*,
                      FillMode,
                      ColumnContiguity column_contiguity = ColumnContiguity::Unknown) const override;

    void fill_targets(const vector<Index>&,
                      const vector<Index>&,
                      float*,
                      FillMode,
                      ColumnContiguity column_contiguity = ColumnContiguity::Unknown) const override;

    void fill_batch(Batch&, const vector<Index>&, const FeatureSelection&, FillMode) const override;

protected:

    Index past_time_steps = 0;
    Index future_time_steps = 1;
    bool multi_target = false;

    void set_forecasting_window(Index, Index, bool);
    void refresh_forecasting_roles();
    pair<vector<Index>, Index> correlation_lags(Index) const;
    void fill_window_features(const vector<Index>&, const vector<Index>&, float*,
                              Index row_offset, Index steps, bool feature_major,
                              FillMode, ColumnContiguity) const;

    string missing_values_label = "NA";
    NumberFormat number_format;
    bool number_format_automatic = true;
    // Day and month order of each DateTime variable as read_csv found it, so
    // append_csv reads new rows the same way. Not saved.
    vector<DateFormat> date_formats;
    MissingValuesMethod missing_values_method = MissingValuesMethod::Mean;
    Index missing_values_number = 0;
    VectorI variables_missing_values_number;
    Index rows_missing_values_number = 0;

    void missing_values_to_JSON(Json&) const;
    void missing_values_from_JSON(const Json*) override;

    void resize_data_from_JSON(Index) override;

    filesystem::path cache_file_path() const;

    void fill_features(const vector<Index>&,
                       const vector<Index>&,
                       float*,
                       FillMode, ColumnContiguity column_contiguity = ColumnContiguity::Unknown) const;

    void fill_from_binary_cache(const vector<Index>&,
                                const vector<Index>&,
                                float*,
                                ColumnContiguity column_contiguity = ColumnContiguity::Unknown) const;

    void apply_training_scaling(const vector<Index>&,
                                float*,
                                Index) const;

    vector<Index> filter_used_samples_by_column(Index column, bool positive) const;

    vector<Descriptives> calculate_variable_descriptives_samples(bool positive) const;

    vector<ScalerMethod> get_feature_scaler_methods() const;
    vector<ScalerMethod> get_feature_scaler_methods(VariableRole) const;

    // Rows the used samples read: the sample rows, or every row of each used forecasting window.
    vector<Index> get_used_rows() const;
    // Element r counts the rows before r with a NaN in any of the columns, in memory or in the cache.
    vector<Index> count_missing_rows(const vector<Index>& columns) const;
    void unuse_samples_with_missing_targets(const vector<Index>&, const vector<Index>&);

    void on_used_samples_changed() override;
    void clear_cache_derived_state();
    void refresh_cache_statistics();
    vector<Descriptives> compute_descriptives_streaming(const vector<Index>&) const;
    vector<Descriptives> fit_scaling_descriptives(const vector<Index>& features) const;

    void configure_csv_columns(vector<string_view>&, char, bool);
    void load_csv_data(const vector<string_view>&, char, bool);

    filesystem::path cache_path;
    filesystem::path cache_path_override;
    mutable FileReader cache_reader;
    Index cache_columns_number = 0;

    vector<Descriptives> cache_feature_descriptives;
    vector<float> cache_feature_replacement;

    struct TrainingTransform
    {
        Descriptives descriptives;
        ScalerMethod scaler = ScalerMethod::None;
        float min_range = -1.0f;
        float max_range = 1.0f;
        bool configured = false;

        float apply(float value) const
        {
            return configured
                ? scale_value(scaler, descriptives, value, min_range, max_range)
                : value;
        }

        // Factors of an affine scaling; constant and logarithmic columns have none.
        optional<scaling_detail::Factors> affine_factors() const
        {
            if (!configured || scaler == ScalerMethod::None || scaler == ScalerMethod::Logarithm) return nullopt;
            const scaling_detail::Factors factors = scaling_factors(false, scaler, descriptives, min_range, max_range);
            if (factors.multiplier == 0.0f) return nullopt;
            return factors;
        }
    };

    vector<TrainingTransform> training_transforms;
    bool defer_input_scaling = false;

    void infer_column_types(const vector<string_view>&, char, bool has_quotes = false);
};

}
