// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/dataset/tabular_dataset.h"
#include "opennn/dataset/batch.h"
#include "opennn/core/log.h"
#include "opennn/core/io_utilities.h"
#include "opennn/core/string_utilities.h"
#include "opennn/core/scaling.h"
#include "opennn/core/tensor_types.h"
#include "opennn/core/random_utilities.h"

namespace opennn
{

void TabularDataset::set(const Index new_samples_number,
                         const Shape& new_input_shape,
                         const Shape& new_target_shape)
{
    if (new_samples_number == 0 || new_input_shape.empty() || new_target_shape.empty())
        return;

    invalidate_data();
    past_time_steps = 0;
    future_time_steps = 1;
    multi_target = false;
    input_shape = new_input_shape;

    const Index new_inputs_number = new_input_shape.size();
    const Index new_targets_number = new_target_shape.size();
    const Index new_features_number = new_inputs_number + new_targets_number;

    target_shape = { new_targets_number };
    data.resize(new_samples_number, new_features_number);
    set_storage_mode(StorageMode::Matrix);
    variables.assign(size_t(new_features_number), Variable{});

    for (Index i = 0; i < new_features_number; ++i)
    {
        Variable& variable = variables[i];

        variable.type = VariableType::Numeric;
        variable.name = format("variable_{}", i + 1);
        variable.role = (i < new_inputs_number) ? VariableRole::Input : VariableRole::Target;
    }

    sample_roles.assign(size_t(new_samples_number), SampleRole::Training);
    split_samples_random();
}

MatrixR TabularDataset::get_feature_data(const string& variable_role) const
{
    vector<Index> indices(get_samples_number());
    iota(indices.begin(), indices.end(), 0);

    return get_data_from_indices(indices, get_feature_indices(variable_role));
}

MatrixR TabularDataset::get_data_from_indices(const vector<Index>& sample_indices, const vector<Index>& feature_indices) const
{
    MatrixR this_data(sample_indices.size(), feature_indices.size());
    fill_tensor_data(data, sample_indices, feature_indices, span<float>(this_data.data(), static_cast<size_t>(this_data.size())));
    return this_data;
}

MatrixR TabularDataset::get_variable_data(Index variable_index) const
{
    const Index start_column = transform_reduce(variables.begin(), variables.begin() + variable_index,
        Index(0), plus<>{}, [](const Variable& v) { return v.get_feature_count(); });
    return data.block(0, start_column, data.rows(), variables[variable_index].get_feature_count());
}

MatrixR TabularDataset::get_variable_data(Index variable_index, const vector<Index>& row_indices) const
{
    const vector<Index> feature_indices = get_feature_indices(variable_index);
    MatrixR variable_data(row_indices.size(), feature_indices.size());
    fill_tensor_data(data, row_indices, feature_indices,
                     span<float>(variable_data.data(), size_t(variable_data.size())));
    return variable_data;
}

bool TabularDataset::has_nan() const
{
    for (Index i = 0; i < data.rows(); ++i)
        if (sample_roles[i] != SampleRole::None && has_nan_row(i))
            return true;

    return false;
}

VectorI TabularDataset::count_nans_per_variable() const
{
    const VectorI per_column = data.array().isNaN().cast<Index>().colwise().sum();

    VectorI per_variable = VectorI::Zero(ssize(variables));

    Index column = 0;

    for (Index i = 0; i < ssize(variables); ++i)
    {
        const Index feature_count = variables[size_t(i)].get_feature_count();

        if (feature_count > 0 && column < per_column.size())
            per_variable(i) = per_column(column);

        column += feature_count;
    }

    return per_variable;
}

void TabularDataset::set_storage_mode(StorageMode new_storage_mode)
{
    Dataset::set_storage_mode(new_storage_mode);

    if (new_storage_mode != StorageMode::BinaryFile)
    {
        cache_columns_number = 0;
        clear_cache_derived_state();
        cache_reader.close();
    }
}

filesystem::path TabularDataset::cache_file_path() const
{

    if (!cache_path_override.empty()) return cache_path_override;

    return data_path.parent_path() / ".cache" / (data_path.stem().string() + ".bin");
}

void TabularDataset::set_binary_cache_path(const filesystem::path& new_cache_path)
{
    cache_path_override = new_cache_path;
    invalidate_data();

    // Release the old file before anything else: Windows cannot replace an open file.
    cache_reader.close();
    clear_cache_derived_state();

    cache_path = cache_file_path();

    if (storage_mode != StorageMode::BinaryFile || !filesystem::exists(cache_path))
        return;

    cache_reader.open(cache_path);

    if (cache_columns_number > 0 && get_samples_number() > 0)
        refresh_cache_statistics();
}

void TabularDataset::clear_cache_derived_state()
{
    cache_feature_descriptives.clear();
    cache_transform_descriptives.clear();
    cache_feature_transforms.clear();
    cache_feature_replacement.clear();
}

void TabularDataset::refresh_cache_statistics()
{
    cache_feature_descriptives = compute_descriptives_streaming(get_used_sample_indices());

    const Index columns_number = cache_columns_number;
    vector<float> replacement(size_t(columns_number), 0.0f);

    const vector<vector<Index>> variable_columns = get_feature_indices();
    const size_t groups_number = min(variable_columns.size(), variables.size());

    for (size_t v = 0; v < groups_number; ++v)
    {
        const vector<Index>& columns = variable_columns[v];

        if (columns.empty()) continue;

        switch (variables[v].type)
        {
        case VariableType::Categorical:
        {
            // Most frequent category: the largest non-NaN mean, earliest column on ties.
            Index winner = -1;
            float winner_mean = 0.0f;

            for (const Index column : columns)
            {
                const float column_mean = cache_feature_descriptives[size_t(column)].mean;

                if (isnan(column_mean)) continue;

                if (winner < 0 || column_mean > winner_mean)
                {
                    winner = column;
                    winner_mean = column_mean;
                }
            }

            if (winner >= 0)
                replacement[size_t(winner)] = 1.0f;
        }
        break;

        case VariableType::Binary:
            for (const Index column : columns)
                replacement[size_t(column)] =
                    cache_feature_descriptives[size_t(column)].mean >= 0.5f ? 1.0f : 0.0f;
            break;

        case VariableType::None:
        case VariableType::Numeric:
        case VariableType::Integer:
        case VariableType::DateTime:
        case VariableType::Constant:
            for (const Index column : columns)
                replacement[size_t(column)] = cache_feature_descriptives[size_t(column)].mean;
            break;
        }
    }

    cache_feature_replacement = std::move(replacement);
}

void TabularDataset::on_used_samples_changed()
{
    if (storage_mode == StorageMode::BinaryFile
        && cache_columns_number > 0
        && cache_reader.is_open())
        refresh_cache_statistics();
}

void TabularDataset::fill_from_binary_cache(const vector<Index>& sample_indices,
                                            const vector<Index>& feature_indices,
                                            float* output,
                                            ColumnContiguity column_contiguity) const
{
    if (sample_indices.empty() || feature_indices.empty()) return;

    const Index columns_number = cache_columns_number;
    const Index rows_number = get_samples_number();
    const Index features_number = ssize(feature_indices);
    const bool contiguous = resolve_column_contiguity(column_contiguity, feature_indices);

    throw_if(ssize(cache_feature_replacement) != columns_number,
             "TabularDataset: binary-cache statistics are not initialized.");

    const Index first_column = feature_indices.front();
    if (contiguous)
    {
        throw_if(first_column < 0 || first_column + features_number > columns_number,
                 "Binary data feature index is out of range.");
    }
    else
    {
        for (const Index feature_index : feature_indices)
            throw_if(feature_index < 0 || feature_index >= columns_number,
                     "Binary data feature index is out of range.");
    }

    for (const Index row : sample_indices)
        throw_if(row < 0 || row >= rows_number,
                 "Binary data row index is out of range.");

    vector<float> row_buffer(contiguous ? 0 : size_t(columns_number));

    for (Index i = 0; i < ssize(sample_indices); ++i)
    {
        const Index row = sample_indices[size_t(i)];
        float* const dst = output + i * features_number;

        if (!contiguous)
        {
            const uint64_t offset = uint64_t(row) * uint64_t(columns_number) * sizeof(float);
            cache_reader.read_at(span(row_buffer), offset);

            ranges::transform(feature_indices, dst, [&](const Index column)
            {
                const float value = row_buffer[size_t(column)];
                return isnan(value) ? cache_feature_replacement[size_t(column)] : value;
            });
            continue;
        }

        const uint64_t offset =
            (uint64_t(row) * uint64_t(columns_number) + uint64_t(first_column)) * sizeof(float);
        cache_reader.read_at(span(dst, size_t(features_number)), offset);

        const float* const column_replacement = cache_feature_replacement.data() + first_column;

        for (Index j = 0; j < features_number; ++j)
            if (isnan(dst[j]))
                dst[j] = column_replacement[j];
    }

    if (cache_feature_transforms.empty()) return;

    const Index batch_size = ssize(sample_indices);

    for (Index j = 0; j < features_number; ++j)
    {
        const Index column = feature_indices[size_t(j)];
        const ScalerMethod method = cache_feature_transforms[size_t(column)];

        if (method == ScalerMethod::None) continue;

        const Descriptives& desc = cache_transform_descriptives.empty()
                                 ? cache_feature_descriptives[size_t(column)]
                                 : cache_transform_descriptives[size_t(column)];

        for (Index i = 0; i < batch_size; ++i)
        {
            float& value = output[i * features_number + j];
            value = scale_value(method, desc, value);
        }
    }
}

vector<Descriptives> TabularDataset::compute_descriptives_streaming(const vector<Index>& sample_indices) const
{
    const Index columns_number = cache_columns_number;

    vector<float> minimums(size_t(columns_number), POS_INFINITY);
    vector<float> maximums(size_t(columns_number), NEG_INFINITY);
    vector<double> sums(size_t(columns_number), 0.0);
    vector<double> squared_sums(size_t(columns_number), 0.0);
    vector<Index> counts(size_t(columns_number), 0);

    vector<float> row(static_cast<size_t>(columns_number));

    for (const Index sample_index : sample_indices)
    {
        cache_reader.read_at(span(row),
                             uint64_t(sample_index) * uint64_t(columns_number) * sizeof(float));

        for (Index j = 0; j < columns_number; ++j)
        {
            const float value = row[size_t(j)];

            if (isnan(value)) continue;

            minimums[size_t(j)] = std::min(minimums[size_t(j)], value);
            maximums[size_t(j)] = std::max(maximums[size_t(j)], value);

            sums[size_t(j)] += value;
            squared_sums[size_t(j)] += double(value) * double(value);
            ++counts[size_t(j)];
        }
    }

    vector<Descriptives> feature_descriptives(static_cast<size_t>(columns_number));

    for (Index j = 0; j < columns_number; ++j)
    {
        const Index count = counts[size_t(j)];

        if (count == 0)
        {
            minimums[size_t(j)] = 0;
            maximums[size_t(j)] = 0;
        }

        const double mean = count > 0 ? sums[size_t(j)] / double(count) : 0.0;

        double standard_deviation = 0.0;

        if (count > 1)
        {
            const double variance = (squared_sums[size_t(j)] - sums[size_t(j)] * sums[size_t(j)] / double(count))
                                  / (double(count) - 1.0);
            standard_deviation = sqrt(max(0.0, variance));
        }

        feature_descriptives[size_t(j)].set(minimums[size_t(j)],
                                            maximums[size_t(j)],
                                            float(mean),
                                            float(standard_deviation));
    }

    return feature_descriptives;
}

void TabularDataset::fill_features(const vector<Index>& sample_indices, const vector<Index>& feature_indices,
                                   float* output, ColumnContiguity column_contiguity) const
{
    if (storage_mode == StorageMode::BinaryFile)
        fill_from_binary_cache(sample_indices, feature_indices, output, column_contiguity);
    else
        fill_tensor_data(data, sample_indices, feature_indices,
                         span<float>(output, size_t(ssize(sample_indices) * ssize(feature_indices))),
                         column_contiguity);

    apply_training_scaling(feature_indices, output, ssize(sample_indices));
}

float TabularDataset::apply_training_scaling(Index feature_index, float value) const
{
    if (feature_index < 0
        || size_t(feature_index) >= training_transforms.size())
        return value;

    return training_transforms[size_t(feature_index)].apply(value);
}

void TabularDataset::apply_training_scaling(const vector<Index>& feature_indices,
                                            float* output,
                                            Index samples_number) const
{
    if (training_transforms.empty() || !output) return;

    const Index features_number = ssize(feature_indices);
    for (Index j = 0; j < features_number; ++j)
    {
        const Index feature_index = feature_indices[size_t(j)];
        if (feature_index < 0
            || size_t(feature_index) >= training_transforms.size())
            continue;

        const TrainingTransform& transform = training_transforms[size_t(feature_index)];
        if (!transform.configured) continue;

        for (Index i = 0; i < samples_number; ++i)
        {
            float& value = output[i * features_number + j];
            value = transform.apply(value);
        }
    }
}

void TabularDataset::fill_inputs(const vector<Index>& sample_indices, const vector<Index>& input_indices,
                                 float* input_data, FillMode, ColumnContiguity column_contiguity) const
{
    if (is_forecasting())
        fill_window_features(sample_indices, input_indices, input_data, 0, past_time_steps,
                              false, column_contiguity);
    else
        fill_features(sample_indices, input_indices, input_data, column_contiguity);
}

void TabularDataset::fill_decoder(const vector<Index>& sample_indices, const vector<Index>& decoder_indices,
                                  float* decoder_data, FillMode, ColumnContiguity column_contiguity) const
{
    fill_features(sample_indices, decoder_indices, decoder_data, column_contiguity);
}

void TabularDataset::fill_targets(const vector<Index>& sample_indices, const vector<Index>& target_indices,
                                  float* target_data, FillMode, ColumnContiguity column_contiguity) const
{
    if (!is_forecasting())
        return fill_features(sample_indices, target_indices, target_data, column_contiguity);

    const Index steps = multi_target ? future_time_steps : 1;
    throw_if(target_shape.size() != detail::checked_index_multiply(
                 ssize(target_indices), steps, "Forecasting targets"),
             "TabularDataset target shape does not match the forecasting horizon.");
    fill_window_features(sample_indices, target_indices, target_data,
                          past_time_steps + (multi_target ? 0 : future_time_steps - 1),
                          steps, multi_target, column_contiguity);
}

void TabularDataset::resize_data_from_JSON(Index samples_number)
{
    if (storage_mode == StorageMode::BinaryFile || variables.empty())
        data.resize(0, 0);
    else
        data = MatrixR::Zero(samples_number, get_features_number());
}

TabularDataset::TabularDataset(const Index new_samples_number,
                                         const Shape& new_input_shape,
                                         const Shape& new_target_shape)
{
    set(new_samples_number, new_input_shape, new_target_shape);
}

TabularDataset::TabularDataset(const filesystem::path& data_path,
                                         const string& separator,
                                         bool has_header,
                                         bool has_sample_ids,
                                         const Codification& data_codification)
{
    set(data_path, separator, has_header, has_sample_ids, data_codification);
}

void TabularDataset::set(const filesystem::path& new_data_path,
                              const string& new_separator,
                              bool new_has_header,
                              bool new_has_ids,
                              const Codification& new_codification)
{
    clear_forecasting();
    set_data_path(new_data_path);

    set_separator_string(new_separator);

    set_has_header(new_has_header);

    set_has_ids(new_has_ids);

    set_codification(new_codification);

    read_csv();

    set_default_variable_scalers();

    set_default_variable_roles();

    missing_values_method = MissingValuesMethod::Mean;

    input_shape = { get_features_number(VariableRole::Input) };
    target_shape = { get_features_number(VariableRole::Target) };

    record_memory("after read_csv");
}

void TabularDataset::set(const filesystem::path& file_name)
{
    load(file_name);
}

vector<string> TabularDataset::unuse_uncorrelated_variables(const float minimum_correlation)
{
    vector<string> unused_variables;

    const Tensor<Correlation, 2> correlations = calculate_input_target_variable_pearson_correlations();

    const Index input_variables_number = get_variables_number(VariableRole::Input);
    const Index target_variables_number = get_variables_number(VariableRole::Target);

    const vector<Index> input_variable_indices = get_variable_indices(VariableRole::Input);

    for (Index i = 0; i < input_variables_number; ++i)
    {
        const Index input_variable_index = input_variable_indices[i];

        const bool has_significant_correlation =
            ranges::any_of(views::iota(Index(0), target_variables_number), [&](Index j)
            {
                const float correlation_value = correlations(i, j).coefficient;
                return !isnan(correlation_value) && abs(correlation_value) >= minimum_correlation;
            });

        Variable& variable = variables[input_variable_index];

        if (!has_significant_correlation && variable.role != VariableRole::None)
        {
            variable.set_role("None");
            unused_variables.push_back(variable.name);
        }
    }

    resize_input_shape(get_features_number(VariableRole::Input));
    set_shape(VariableRole::Target, { get_features_number(VariableRole::Target) });

    return unused_variables;
}

vector<string> TabularDataset::unuse_least_correlated_variables(const Index inputs_to_keep)
{
    vector<string> unused_variables;

    const Index input_variables_number = get_variables_number(VariableRole::Input);

    if (inputs_to_keep <= 0 || input_variables_number <= inputs_to_keep)
        return unused_variables;

    const Tensor<Correlation, 2> correlations = calculate_input_target_variable_pearson_correlations();

    const Index target_variables_number = get_variables_number(VariableRole::Target);

    const vector<Index> input_variable_indices = get_variable_indices(VariableRole::Input);

    vector<pair<float, Index>> ranking(input_variables_number);

    for (Index i = 0; i < input_variables_number; ++i)
    {
        float best_correlation = -1.0f;

        for (Index j = 0; j < target_variables_number; ++j)
        {
            const float correlation_value = correlations(i, j).coefficient;

            if (!isnan(correlation_value))
                best_correlation = max(best_correlation, abs(correlation_value));
        }

        ranking[i] = { best_correlation, i };
    }

    ranges::stable_sort(ranking, greater<>{},
                        [](const auto& item) { return item.first; });

    for (Index rank = inputs_to_keep; rank < input_variables_number; ++rank)
    {
        Variable& variable = variables[input_variable_indices[ranking[rank].second]];

        if (variable.role == VariableRole::None) continue;

        variable.set_role("None");
        unused_variables.push_back(variable.name);
    }

    resize_input_shape(get_features_number(VariableRole::Input));
    set_shape(VariableRole::Target, { get_features_number(VariableRole::Target) });

    return unused_variables;
}

vector<string> TabularDataset::unuse_collinear_variables(const float maximum_correlation)
{
    vector<string> unused_variables;

    const vector<Index> input_variable_indices = get_variable_indices("Input");
    const Index inputs_number = ssize(input_variable_indices);

    const Tensor<Correlation, 2> correlations = calculate_input_variable_pearson_correlations();

    // Per input: how many strong partners it has and its mean absolute correlation with the others.

    vector<Index> strong_partners(size_t(inputs_number), 0);
    vector<float> mean_absolute_correlations(size_t(inputs_number), 0.0f);

    for (Index a = 0; a < inputs_number; ++a)
    {
        float absolute_sum = 0.0f;

        for (Index b = 0; b < inputs_number; ++b)
        {
            if (b == a) continue;

            const float correlation_value = correlations(a, b).coefficient;

            if (isnan(correlation_value)) continue;

            absolute_sum += abs(correlation_value);

            if (abs(correlation_value) >= maximum_correlation)
                ++strong_partners[size_t(a)];
        }

        if (inputs_number > 1)
            mean_absolute_correlations[size_t(a)] = absolute_sum / float(inputs_number - 1);
    }

    // Greedy pass: in each strongly correlated pair, drop the more redundant input (the earlier on a tie).

    vector<bool> flagged(size_t(inputs_number), false);

    for (Index a = 0; a < inputs_number; ++a)
        for (Index b = a + 1; b < inputs_number; ++b)
        {
            if (flagged[size_t(a)] || flagged[size_t(b)]) continue;

            const float correlation_value = correlations(a, b).coefficient;

            if (isnan(correlation_value) || abs(correlation_value) < maximum_correlation) continue;

            const Index count_a = strong_partners[size_t(a)];
            const Index count_b = strong_partners[size_t(b)];

            const bool drop_a = count_a > count_b
                || (count_a == count_b
                    && mean_absolute_correlations[size_t(a)] >= mean_absolute_correlations[size_t(b)]);

            flagged[size_t(drop_a ? a : b)] = true;
        }

    for (Index a = 0; a < inputs_number; ++a)
    {
        if (!flagged[size_t(a)]) continue;

        Variable& variable = variables[size_t(input_variable_indices[size_t(a)])];

        if (variable.role == VariableRole::None) continue;

        variable.set_role(VariableRole::None);
        unused_variables.push_back(variable.name);
    }

    resize_input_shape(get_features_number(VariableRole::Input));
    set_shape(VariableRole::Target, { get_features_number(VariableRole::Target) });

    return unused_variables;
}

vector<Histogram> TabularDataset::calculate_variable_distributions(const Index bins_number) const
{
    require_in_memory_data("TabularDataset::calculate_variable_distributions");

    const vector<Index> used_sample_indices = get_used_sample_indices();
    const Index used_samples_number = used_sample_indices.size();

    vector<Histogram> histograms(variables.size());

    Index feature_index = 0;

    for (Index i = 0; i < ssize(variables); ++i)
    {
        const Variable& variable = variables[i];

        if (variable.role == VariableRole::None)
        {
            feature_index += variable.get_feature_count();
            continue;
        }

        using enum VariableType;
        switch (variable.type)
        {

        case Numeric:
        case Integer:
        case Constant:
        {
            const VectorR variable_data = data(used_sample_indices, feature_index);

            histograms[i] = histogram(variable_data, bins_number);

            ++feature_index;
        }
        break;

        case Categorical:
        {
            const Index categories_number = variable.get_categories_number();

            VectorR categories_frequencies = VectorR::Zero(categories_number);
            VectorR centers(categories_number);

            for (Index j = 0; j < categories_number; ++j)
            {
                for (Index k = 0; k < used_samples_number; ++k)
                    if (abs(data(used_sample_indices[k], feature_index) - 1.0f) < EPSILON)
                        categories_frequencies(j)++;

                centers(j) = float(j);

                ++feature_index;
            }

            histograms[i].frequencies = categories_frequencies;
            histograms[i].centers = centers;
        }
        break;

        case Binary:
        {
            VectorR binary_frequencies = VectorR::Zero(2);

            for (Index j = 0; j < used_samples_number; ++j)
                binary_frequencies(abs(data(used_sample_indices[j], feature_index) - 1.0f) < EPSILON
                   ? 1
                   : 0)++;

            histograms[i].frequencies = binary_frequencies;

            ++feature_index;
        }
        break;

        case DateTime:

            ++feature_index;

            break;

        case None:
            throw runtime_error("Cannot calculate distributions for a variable with type None.");
        }
    }

    return histograms;
}

vector<BoxPlot> TabularDataset::calculate_variables_box_plots() const
{
    require_in_memory_data("TabularDataset::calculate_variables_box_plots");

    const Index variables_number = get_variables_number();

    const vector<Index> used_sample_indices = get_used_sample_indices();

    vector<BoxPlot> box_plots(variables_number);

    Index feature_index = 0;

    for (Index i = 0; i < variables_number; ++i)
    {
        const Variable& variable = variables[i];

        if (is_one_of(variable.type, VariableType::Numeric, VariableType::Binary, VariableType::Integer)
            && variable.role != VariableRole::None)
            box_plots[i] = box_plot(data.col(feature_index), used_sample_indices);

        feature_index += variable.get_feature_count();
    }

    return box_plots;
}

vector<Descriptives> TabularDataset::calculate_feature_descriptives() const
{
    if (storage_mode == StorageMode::BinaryFile)
    {
        throw_if(ssize(cache_feature_descriptives) != cache_columns_number,
                 "TabularDataset: binary-cache descriptives are not initialized.");
        return cache_feature_descriptives;
    }

    return descriptives(data);
}

vector<Descriptives> TabularDataset::calculate_feature_descriptives(const string& variable_role) const
{
    if (storage_mode == StorageMode::BinaryFile)
    {
        throw_if(ssize(cache_feature_descriptives) != cache_columns_number,
                 "TabularDataset: binary-cache descriptives are not initialized.");
        const vector<Index> feature_indices = get_feature_indices(variable_role);

        vector<Descriptives> result(feature_indices.size());
        ranges::transform(feature_indices, result.begin(),
                          [this](Index feature_index) { return cache_feature_descriptives[size_t(feature_index)]; });

        return result;
    }

    return calculate_feature_descriptives(variable_role, get_used_sample_indices());
}

vector<Descriptives> TabularDataset::calculate_feature_descriptives(const string& variable_role,
                                                                    const vector<Index>& sample_indices) const
{
    const vector<Index> input_feature_indices = get_feature_indices(variable_role);

    if (storage_mode == StorageMode::BinaryFile)
    {
        if (sample_indices.empty() || input_feature_indices.empty())
            return vector<Descriptives>(input_feature_indices.size());

        MatrixR block(ssize(sample_indices), ssize(input_feature_indices));

        fill_from_binary_cache(sample_indices, input_feature_indices, block.data());

        return descriptives(block);
    }

    return descriptives(data, sample_indices, input_feature_indices);
}

vector<Index> TabularDataset::filter_used_samples_by_column(Index column, bool positive) const
{
    const vector<Index> used_sample_indices = get_used_sample_indices();

    vector<Index> selected;
    selected.reserve(used_sample_indices.size());

    ranges::copy_if(used_sample_indices, back_inserter(selected), [&](const Index sample)
    {
        const float value = data(sample, column);
        return positive ? value > 0.5f : value < 0.5f;
    });

    return selected;
}

vector<Descriptives> TabularDataset::calculate_variable_descriptives_samples(bool positive) const
{
    const vector<Index> target_feature_indices = get_feature_indices(VariableRole::Target);

    if (target_feature_indices.empty())
        return {};

    return descriptives(data,
                        filter_used_samples_by_column(target_feature_indices.front(), positive),
                        get_feature_indices(VariableRole::Input));
}

vector<Descriptives> TabularDataset::calculate_variable_descriptives_categories(Index class_index) const
{
    return descriptives(data,
                        filter_used_samples_by_column(class_index, true),
                        get_feature_indices(VariableRole::Input));
}

Tensor<Correlation, 2> TabularDataset::calculate_input_target_variable_correlations(
    Correlation (*correlation_function)(const MatrixR&, const MatrixR&),
    const string& method_name) const
{
    if (display) logging::info() << "Calculating " << method_name << " correlations..." << "\n";

    const Index input_variables_number = get_variables_number(VariableRole::Input);
    const Index target_variables_number = get_variables_number(VariableRole::Target);

    const vector<Index> input_variable_indices = get_variable_indices(VariableRole::Input);
    const vector<Index> target_variable_indices = get_variable_indices(VariableRole::Target);

    const vector<Index> used_sample_indices = get_used_sample_indices();

    Tensor<Correlation, 2> correlations(input_variables_number, target_variables_number);

    #pragma omp parallel for schedule(dynamic)
    for (Index i = 0; i < input_variables_number; ++i)
    {
        const Index input_variable_index = input_variable_indices[i];
        const MatrixR input_variable_data = get_variable_data(input_variable_index, used_sample_indices);

        for (Index j = 0; j < target_variables_number; ++j)
        {
            const Index target_variable_index = target_variable_indices[j];
            const MatrixR target_variable_data = get_variable_data(target_variable_index, used_sample_indices);
            correlations(i, j) = correlation_function(input_variable_data, target_variable_data);
        }
    }

    return correlations;
}

Tensor<Correlation, 2> TabularDataset::calculate_input_variable_correlations(
    Correlation (*correlation_function)(const MatrixR&, const MatrixR&),
    Correlation::Method method,
    const string& method_name) const
{
    if (display) logging::info() << "Calculating " << method_name << " inputs correlations..." << "\n";

    const vector<Index> input_variable_indices = get_variable_indices(VariableRole::Input);
    const vector<Index> used_sample_indices = get_used_sample_indices();

    const Index input_variables_number = input_variable_indices.size();

    Tensor<Correlation, 2> correlations(input_variables_number, input_variables_number);

    for (Index i = 0; i < input_variables_number; ++i)
    {
        if (display) logging::info() << "Correlation " << i + 1 << " of " << input_variables_number << "\n";

        const MatrixR input_i = get_variable_data(input_variable_indices[i], used_sample_indices);

        if (is_constant(input_i)) continue;

        correlations(i, i).set_perfect();
        correlations(i, i).method = method;

        for (Index j = i + 1; j < input_variables_number; ++j)
        {
            const MatrixR input_j = get_variable_data(input_variable_indices[j], used_sample_indices);

            correlations(i, j) = correlation_function(input_i, input_j);

            if (correlations(i, j).coefficient > 1.0f - EPSILON)
                correlations(i, j).coefficient = 1.0f;

            correlations(j, i) = correlations(i, j);
        }
    }

    return correlations;
}

FeatureScaling TabularDataset::calculate_used_feature_scaling(VariableRole role) const
{
    FeatureScaling scaling;
    scaling.descriptives = calculate_feature_descriptives(variable_role_to_string(role));
    scaling.scalers = get_feature_scaler_methods(role);

    return scaling;
}

void TabularDataset::apply_scaler(Index feature_index, ScalerMethod method,
                                  const Descriptives& desc, bool unscale)
{
    if (method == ScalerMethod::None)
        return;

    auto column = data.col(feature_index);

    constexpr float min_range = -1.0f;
    constexpr float max_range = 1.0f;

    using enum ScalerMethod;
    switch (method)
    {
    case None:
        break;

    case MinimumMaximum:
        if (unscale)
        {
            column.array() = (column.array() - min_range) / (max_range - min_range)
                           * (desc.maximum - desc.minimum) + desc.minimum;
            break;
        }

        if (desc.maximum - desc.minimum < EPSILON)
            column.setZero();
        else
            column.array() = scale_minimum_maximum_formula(column.array(), desc, min_range, max_range);
        break;

    case MeanStandardDeviation:
        if (!unscale)
        {
            if (desc.standard_deviation > EPSILON)
                column.array() = scale_mean_standard_deviation_formula(column.array(), desc);
            else
                column.setZero();
            break;
        }

        if (desc.standard_deviation < EPSILON)
            column.setConstant(desc.mean);
        else
            column.array() = desc.mean + column.array() * desc.standard_deviation;
        break;

    case StandardDeviation:
        column *= unscale
            ? (abs(desc.standard_deviation) < EPSILON ? 1.0f : desc.standard_deviation)
            : (desc.standard_deviation > EPSILON ? 1.0f / desc.standard_deviation : 0.0f);
        break;

    case Logarithm:
        if (unscale)
        {
            column.array() = column.array().exp();
            break;
        }
        column.array() = column.array().max(EPSILON).log();
        break;

    case ImageMinMax:
        if (unscale) column *= 255.0f;
        else         column /= 255.0f;
        break;
    }
}

vector<Descriptives> TabularDataset::scale_data()
{
    invalidate_data();
    const Index features_number = get_features_number();

    const vector<Descriptives> feature_descriptives = calculate_feature_descriptives();
    const vector<ScalerMethod> feature_scalers = get_feature_scaler_methods();

    #pragma omp parallel for
    for (Index i = 0; i < features_number; ++i)
        apply_scaler(i, feature_scalers[size_t(i)], feature_descriptives[i], false);

    return feature_descriptives;
}

vector<Descriptives> TabularDataset::scale_features(const string& variable_role)
{
    invalidate_data();
    const vector<Index> feature_indices = get_feature_indices(variable_role);
    const vector<ScalerMethod> scalers =
        get_feature_scaler_methods(string_to_variable_role(variable_role));

    vector<Index> statistic_sample_indices = get_sample_indices(SampleRole::Training);
    if (statistic_sample_indices.empty())
        statistic_sample_indices = get_used_sample_indices();

    if (storage_mode == StorageMode::BinaryFile)
    {

        if (cache_transform_descriptives.empty())
            cache_transform_descriptives = compute_descriptives_streaming(statistic_sample_indices);

        if (cache_feature_transforms.empty())
            cache_feature_transforms.assign(size_t(cache_columns_number), ScalerMethod::None);

        for (size_t i = 0; i < feature_indices.size(); ++i)
            cache_feature_transforms[size_t(feature_indices[i])] = scalers[i];

        vector<Descriptives> feature_descriptives(feature_indices.size());
        ranges::transform(feature_indices, feature_descriptives.begin(),
                          [this](Index feature_index) { return cache_transform_descriptives[size_t(feature_index)]; });

        return feature_descriptives;
    }

    const vector<Descriptives> feature_descriptives =
        calculate_feature_descriptives(variable_role, statistic_sample_indices);

    #pragma omp parallel for
    for (Index i = 0; i < Index(feature_indices.size()); ++i)
        apply_scaler(feature_indices[i], scalers[i], feature_descriptives[i], false);

    return feature_descriptives;
}

FeatureScaling TabularDataset::prepare_training_scaling(
    VariableRole role,
    const FeatureScaling& requested,
    Index expected_features)
{
    throw_if(!is_one_of(role, VariableRole::Input, VariableRole::Target),
             "TabularDataset supports training scaling only for inputs and targets.");
    throw_if(!(requested.min_range < requested.max_range),
             "TabularDataset training scaling range is invalid.");

    const vector<Index> feature_indices = get_feature_indices(role);
    const vector<Index> input_feature_indices =
        role == VariableRole::Target
        ? get_feature_indices(VariableRole::Input)
        : vector<Index>{};
    const Index target_steps = is_forecasting() && role == VariableRole::Target && multi_target
                             ? future_time_steps : 1;
    const Index scaling_features = detail::checked_index_multiply(
        ssize(feature_indices), target_steps, "Training scaling features");
    throw_if(expected_features != scaling_features,
             "TabularDataset {} training scaling expects {} features, got {}.",
             variable_role_to_string(role), scaling_features, expected_features);

    vector<Index> statistic_sample_indices = get_sample_indices(SampleRole::Training);
    if (statistic_sample_indices.empty())
        statistic_sample_indices = get_used_sample_indices();

    vector<Descriptives> feature_descriptives;
    if (requested.keep_descriptives)
    {
        throw_if(requested.size() < ssize(feature_indices),
                 "TabularDataset {} training scaling has no descriptives to keep.",
                 variable_role_to_string(role));

        // One per feature: the first block when they repeat per step ahead.
        feature_descriptives.assign(requested.descriptives.begin(),
                                    requested.descriptives.begin() + ssize(feature_indices));
    }
    else if (storage_mode == StorageMode::BinaryFile)
    {
        const vector<Descriptives> all_descriptives =
            compute_descriptives_streaming(statistic_sample_indices);
        feature_descriptives.reserve(feature_indices.size());
        ranges::transform(feature_indices,
                          back_inserter(feature_descriptives),
                          [&](Index feature)
                          {
                              return all_descriptives[size_t(feature)];
                          });
    }
    else
    {
        feature_descriptives =
            calculate_feature_descriptives(variable_role_to_string(role),
                                            statistic_sample_indices);
    }

    const vector<ScalerMethod> feature_scalers = get_feature_scaler_methods(role);

    const Index columns_number = storage_mode == StorageMode::BinaryFile
                               ? cache_columns_number
                               : data.cols();
    disable_device_residency();
    training_transforms.resize(size_t(columns_number));

    FeatureScaling effective;
    effective.descriptives.reserve(size_t(scaling_features));
    effective.scalers.reserve(size_t(scaling_features));
    effective.min_range = requested.min_range;
    effective.max_range = requested.max_range;

    for (size_t i = 0; i < feature_indices.size(); ++i)
    {
        const size_t feature = size_t(feature_indices[i]);
        TrainingTransform& transform = training_transforms[feature];
        const bool shared_with_input = role == VariableRole::Target
                                    && ranges::find(input_feature_indices, feature_indices[i])
                                       != input_feature_indices.end();
        const bool reuse_input_transform = shared_with_input && transform.configured;

        throw_if(shared_with_input && !reuse_input_transform,
                 "Input-target feature {} requires an input Scaling layer.",
                 feature_indices[i]);

        throw_if(reuse_input_transform
                 && (transform.min_range != requested.min_range
                     || transform.max_range != requested.max_range),
                 "Input-target feature {} cannot use different input and output scaling ranges.",
                 feature_indices[i]);

        if (!reuse_input_transform)
        {
            transform = {feature_descriptives[i],
                         feature_scalers[i],
                         requested.min_range,
                         requested.max_range,
                         true};
        }

        for (Index step = 0; step < target_steps; ++step)
        {
            effective.descriptives.push_back(transform.descriptives);
            effective.scalers.push_back(transform.scaler);
        }

    }

    return effective;
}

void TabularDataset::clear_training_scaling() noexcept
{
    training_transforms.clear();

    if (is_device_resident()) disable_device_residency();
}

void TabularDataset::enable_device_residency()
{
    if (training_transforms.empty())
        return Dataset::enable_device_residency();

    MatrixR staged = data;
    for (Index row = 0; row < staged.rows(); ++row)
        for (Index column = 0; column < staged.cols(); ++column)
            staged(row, column) = apply_training_scaling(column, staged(row, column));

    upload_device_matrix(staged);
}

void TabularDataset::unscale_features(const string& variable_role,
                                            const vector<Descriptives>& feature_descriptives)
{
    invalidate_data();
    const vector<Index> feature_indices = get_feature_indices(variable_role);
    const vector<ScalerMethod> scalers =
        get_feature_scaler_methods(string_to_variable_role(variable_role));

    if (storage_mode == StorageMode::BinaryFile)
    {
        if (cache_feature_transforms.empty()) return;

        for (const Index feature_index : feature_indices)
            cache_feature_transforms[size_t(feature_index)] = ScalerMethod::None;

        cache_transform_descriptives.clear();

        return;
    }

    #pragma omp parallel for
    for (Index i = 0; i < Index(feature_indices.size()); ++i)
        apply_scaler(feature_indices[i], scalers[i], feature_descriptives[i], true);
}

void TabularDataset::set_data_random()
{
    invalidate_data();
    set_random_uniform(data);
}

void TabularDataset::set_data_integer(const Index vocabulary_size)
{
    invalidate_data();
    set_random_integer(data, 0, vocabulary_size - 1);
}

void TabularDataset::from_JSON(const JsonDocument& data_set_document)
{
    cache_reader.close();
    cache_columns_number = 0;
    clear_cache_derived_state();

    const Json* root = get_json_root(data_set_document, "Dataset");

    const Json* src = require_json_field(root, "DataSource");

    set_data_path(read_json_string(src, "Path"));
    set_separator_name(read_json_string(src, "Separator"));
    set_has_header(read_json_bool(src, "HasHeader"));
    set_has_ids(read_json_bool(src, "HasSamplesId"));
    set_missing_values_label(read_json_string(src, "MissingValuesLabel"));
    set_codification(read_json_string(src, "Codification"));
    set_storage_mode(src->has("StorageMode") ? read_json_string(src, "StorageMode") : "Matrix");

    const string decimal_separator_name =
        src->has("DecimalSeparator") ? read_json_string(src, "DecimalSeparator") : "Auto";

    if (decimal_separator_name == "Auto")
        set_number_format_auto();
    else
    {
        const string group_separator_name =
            src->has("ThousandsSeparator") ? read_json_string(src, "ThousandsSeparator") : "None";

        set_number_format(
            {number_format_separator(decimal_separator_name, "DecimalSeparator"),
             group_separator_name == "Auto"
                 ? '\0'
                 : number_format_separator(group_separator_name, "ThousandsSeparator")});
    }

    read_json_blocks(root);

    set_display(read_json_bool(root, "Display"));

    if (storage_mode == StorageMode::BinaryFile)
    {
        const vector<vector<Index>> feature_indices = get_feature_indices();
        cache_columns_number = feature_indices.empty() ? 0 : feature_indices.back().back() + 1;

        cache_path = cache_file_path();

        if (filesystem::exists(cache_path))
        {
            cache_reader.open(cache_path);

            const uint64_t expected_bytes =
                uint64_t(get_samples_number()) * uint64_t(cache_columns_number) * sizeof(float);

            throw_if(cache_reader.file_size() != expected_bytes,
                     "Binary data cache size mismatch for {} (got {} bytes, expected {}).",
                            cache_path.string(), cache_reader.file_size(), expected_bytes);

            refresh_cache_statistics();
        }
    }

    const Index past = src->has("LagsNumber") ? read_json_index(src, "LagsNumber") : 0;
    throw_if(past < 0, "Past time steps cannot be negative.");
    if (past > 0)
        set_forecasting_window(past,
            src->has("StepsAhead") ? read_json_index(src, "StepsAhead") : 1,
            src->has("MultiTarget") && read_json_bool(src, "MultiTarget"));
    else
        clear_forecasting();
}

VectorI TabularDataset::calculate_target_distribution() const
{
    require_in_memory_data("TabularDataset::calculate_target_distribution");

    const vector<Index> target_columns = get_feature_indices(VariableRole::Target);

    // Comparisons with NaN are false, so missing targets fall in no count.
    if (target_columns.size() == 1)
    {
        // A single binary target: 0.5 or more is the positive class, at index 1.
        const auto labels = data.col(target_columns.front()).array();
        return (VectorI(2) << (labels < 0.5f).count(), (labels >= 0.5f).count()).finished();
    }

    // One-hot targets use the same rule: a class counts the samples whose column is 0.5 or more.
    VectorI counts(ssize(target_columns));
    ranges::transform(target_columns, counts.begin(),
                      [&](Index column) { return Index((data.col(column).array() >= 0.5f).count()); });
    return counts;
}

vector<vector<Index>> TabularDataset::calculate_Tukey_outliers(const float cleaning_parameter, bool replace_with_nan)
{
    require_in_memory_data("TabularDataset::calculate_Tukey_outliers");
    if (replace_with_nan) invalidate_data();

    const Index samples_number = get_used_samples_number();
    const vector<Index> sample_indices = get_used_sample_indices();

    const Index variables_number = get_variables_number();
    const Index used_variables_number = get_used_variables_number();

    vector<vector<Index>> return_values(2);

    return_values[0].resize(samples_number, 0);
    return_values[1].resize(used_variables_number, 0);

    const vector<BoxPlot> box_plots = calculate_variables_box_plots();

    Index feature_index = 0;
    Index used_feature_index = 0;

    for (Index i = 0; i < variables_number; ++i)
    {
        const Variable& variable = variables[i];

        if (!variable.is_used())
        {
            feature_index += variable.get_feature_count();
            continue;
        }

        if (is_one_of(variable.type, VariableType::Categorical, VariableType::Binary,
                      VariableType::DateTime))
        {
            feature_index += variable.get_feature_count();
            ++used_feature_index;
            continue;
        }

        const float interquartile_range = box_plots[i].third_quartile - box_plots[i].first_quartile;

        if (interquartile_range < EPSILON)
        {
            ++feature_index;
            ++used_feature_index;
            continue;
        }

        const float lower = box_plots[i].first_quartile - cleaning_parameter * interquartile_range;
        const float upper = box_plots[i].third_quartile + cleaning_parameter * interquartile_range;

        Index variables_outliers = 0;

        for (Index j = 0; j < samples_number; ++j)
        {
            const Index sample_index = sample_indices[j];
            const float value = data(sample_index, feature_index);

            if (value < lower || value > upper)
            {
                return_values[0][j] = 1;
                ++variables_outliers;

                if (replace_with_nan)
                {
                    data(sample_index, feature_index) = QUIET_NAN;
                }
            }
        }

        return_values[1][used_feature_index] = variables_outliers;

        ++feature_index;
        ++used_feature_index;
    }

    return return_values;
}

vector<vector<Index>> TabularDataset::replace_Tukey_outliers_with_NaN(const float cleaning_parameter)
{
    return calculate_Tukey_outliers(cleaning_parameter, true);
}

void TabularDataset::set_data_binary_classification()
{
    const Index samples_number = get_samples_number();
    const Index features_number = get_features_number();

    set_data_random();

    for (Index i = 0; i < samples_number; ++i)
        data(i, features_number - 1) = float(random_bool());

}

static const EnumMap<TabularDataset::MissingValuesMethod>& missing_values_method_map()
{
    static const EnumMap<TabularDataset::MissingValuesMethod> map{
        {TabularDataset::MissingValuesMethod::Unuse,         "Unuse"},
        {TabularDataset::MissingValuesMethod::Mean,          "Mean"},
        {TabularDataset::MissingValuesMethod::Median,        "Median"},
        {TabularDataset::MissingValuesMethod::Interpolation, "Interpolation"}
    };
    return map;
}

string TabularDataset::get_missing_values_method_string() const
{
    return missing_values_method_map().to_string(missing_values_method);
}

void TabularDataset::set_missing_values_method(const string& new_missing_values_method)
{
    missing_values_method = missing_values_method_map().from_string(new_missing_values_method);
}

void TabularDataset::missing_values_to_JSON(JsonWriter &printer) const
{
    printer.open_element("MissingValues");

    if (missing_values_number > 0)
        write_json(printer, {
            {"MissingValuesNumber", missing_values_number},
            {"MissingValuesMethod", get_missing_values_method_string()},
            {"VariablesMissingValuesNumber", vector_to_string(variables_missing_values_number)},
            {"SamplesMissingValuesNumber", rows_missing_values_number}
        });
    else
        add_json_field(printer, "MissingValuesNumber", missing_values_number);

    printer.close_element();
}

void TabularDataset::missing_values_from_JSON(const Json *missing_values_element)
{
    throw_if(!missing_values_element,
             "Missing values element is nullptr.\n");

    missing_values_number = read_json_index(missing_values_element, "MissingValuesNumber");

    if (missing_values_number <= 0) return;

    set_missing_values_method(read_json_string(missing_values_element, "MissingValuesMethod"));

    const string variables_string = read_json_string_fallback(missing_values_element,
        {"VariablesMissingValuesNumber", "RawVariablesMissingValuesNumber"});

    const vector<string> tokens = get_tokens(variables_string, " ");

    vector<Index> counts;
    counts.reserve(tokens.size());

    for (const string& token : tokens)
        if (!token.empty())
            counts.push_back(parse_number<Index>(token, "VariablesMissingValuesNumber", "integer"));

    variables_missing_values_number = VectorI::Zero(ssize(counts));

    for (size_t i = 0; i < counts.size(); ++i)
        variables_missing_values_number(Index(i)) = counts[i];

    if (variables_missing_values_number.sum() != missing_values_number)
        variables_missing_values_number.resize(0);

    rows_missing_values_number = parse_long(read_json_string_fallback(missing_values_element,
        {"SamplesMissingValuesNumber", "RowsMissingValuesNumber"}), "SamplesMissingValuesNumber");
}

void TabularDataset::impute_missing_values_unuse()
{
    const Index samples_number = get_samples_number();
    const Index window_span = is_forecasting() ? past_time_steps + future_time_steps : 1;
    vector<Index> missing_prefix(size_t(samples_number + 1), 0);
    vector<float> row(storage_mode == StorageMode::BinaryFile ? size_t(cache_columns_number) : 0);
    for (Index i = 0; i < samples_number; ++i)
    {
        bool missing;
        if (storage_mode == StorageMode::BinaryFile)
        {
            cache_reader.read_at(span(row), uint64_t(i) * uint64_t(cache_columns_number) * sizeof(float));
            missing = ranges::any_of(row, [](float value) { return isnan(value); });
        }
        else
            missing = has_nan_row(i);
        missing_prefix[size_t(i + 1)] = missing_prefix[size_t(i)] + Index(missing);
    }

    vector<Index> unused_samples;
    for (Index i = 0; i < samples_number; ++i)
        if (window_span > samples_number - i
            || missing_prefix[size_t(i + window_span)] != missing_prefix[size_t(i)])
            unused_samples.push_back(i);
    if (!unused_samples.empty()) set_sample_roles(unused_samples, SampleRole::None);
}

void TabularDataset::unuse_samples_with_missing_targets(const vector<Index>& sample_indices,
                                                        const vector<Index>& target_feature_indices)
{
    for (const Index current_variable : target_feature_indices)
        for (const Index current_sample : sample_indices)
            if (isnan(data(current_sample, current_variable)))
                set_sample_role(current_sample, "None");
}

void TabularDataset::impute_missing_values_statistic(const MissingValuesMethod& method)
{
    require_in_memory_data("TabularDataset::impute_missing_values_statistic");
    invalidate_data();

    const vector<Index> used_sample_indices = get_used_sample_indices();
    const vector<Index> used_feature_indices = get_used_feature_indices();
    const vector<Index> target_feature_indices = get_feature_indices(VariableRole::Target);

    if (used_sample_indices.empty() || used_feature_indices.empty())
        return;

    VectorR replacements = (method == MissingValuesMethod::Mean)
        ? mean(data, used_sample_indices, used_feature_indices)
        : median(data, used_sample_indices, used_feature_indices);

    // A feature missing in every used sample has no statistic; never write NaN or inf into data.
    replacements = replacements.unaryExpr([](const float value) { return isfinite(value) ? value : 0.0f; });

    const Index samples_number = used_sample_indices.size();
    const Index features_number = used_feature_indices.size();

    for (Index j = 0; j < features_number; ++j)
    {
        const Index current_variable = used_feature_indices[j];

        if (ranges::find(target_feature_indices, current_variable) != target_feature_indices.end())
            continue;

        for (Index i = 0; i < samples_number; ++i)
        {
            const Index current_sample = used_sample_indices[i];

            if (isnan(data(current_sample, current_variable)))
            {
                data(current_sample, current_variable) = replacements(j);
            }
        }
    }

    unuse_samples_with_missing_targets(used_sample_indices, target_feature_indices);
}

void TabularDataset::reuse_input_incomplete_rows_binary()
{
    if (!cache_reader.is_open()
        || cache_columns_number <= 0
        || storage_mode != StorageMode::BinaryFile)
        return;

    const vector<Index> target_columns = get_feature_indices(VariableRole::Target);
    const Index samples_number = get_samples_number();
    const uint64_t columns_number = uint64_t(cache_columns_number);

    // Only the span of cache columns that covers every target is read per row.
    const Index first_target = target_columns.empty() ? 0 : ranges::min(target_columns);
    const Index last_target = target_columns.empty() ? -1 : ranges::max(target_columns);
    vector<float> target_cells(size_t(last_target - first_target + 1));

    bool roles_changed = false;

    for (Index sample = 0; sample < samples_number; ++sample)
    {
        bool target_complete = true;

        if (!target_columns.empty())
        {
            const uint64_t offset =
                (uint64_t(sample) * columns_number + uint64_t(first_target)) * sizeof(float);
            cache_reader.read_at(span(target_cells), offset);

            target_complete = ranges::none_of(target_columns, [&](const Index column)
            {
                return isnan(target_cells[size_t(column - first_target)]);
            });
        }

        SampleRole& role = sample_roles[size_t(sample)];

        const SampleRole new_role = !target_complete ? SampleRole::None
                                  : role == SampleRole::None ? SampleRole::Training
                                  : role;

        if (new_role == role) continue;

        role = new_role;
        roles_changed = true;
    }

    if (roles_changed)
        on_used_samples_changed();
}

void TabularDataset::impute_missing_values_interpolate()
{
    require_in_memory_data("TabularDataset::impute_missing_values_interpolate");
    invalidate_data();
    const vector<Index> samples = get_used_sample_indices();
    vector<Index> features = get_feature_indices(VariableRole::Input);
    if (is_forecasting())
    {
        features.resize(size_t(get_features_number()));
        iota(features.begin(), features.end(), Index(0));
    }

    for (const Index feature : features)
        for (Index i = 0; i < ssize(samples);)
        {
            if (!isnan(data(samples[size_t(i)], feature)))
            {
                ++i;
                continue;
            }
            const Index first = i;
            while (i < ssize(samples) && isnan(data(samples[size_t(i)], feature))) ++i;
            const float left = first > 0 ? data(samples[size_t(first - 1)], feature) : QUIET_NAN;
            const float right = i < ssize(samples) ? data(samples[size_t(i)], feature) : QUIET_NAN;
            for (Index gap = first; gap < i; ++gap)
            {
                float value = isnan(left) ? right : left;
                if (!isnan(left) && !isnan(right))
                {
                    const float fraction = is_forecasting()
                        ? float(gap - first + 1) / float(i - first + 1)
                        : float(samples[size_t(gap)] - samples[size_t(first - 1)])
                            / float(samples[size_t(i)] - samples[size_t(first - 1)]);
                    value = lerp(left, right, fraction);
                }
                data(samples[size_t(gap)], feature) = value;
            }
        }

    if (!is_forecasting())
        unuse_samples_with_missing_targets(samples, get_feature_indices(VariableRole::Target));
}

void TabularDataset::scrub_missing_values()
{

    if (storage_mode == StorageMode::BinaryFile)
    {

        using enum MissingValuesMethod;
        if (is_forecasting() && missing_values_method == Unuse)
            impute_missing_values_unuse();
        else if (missing_values_method != Unuse)
            reuse_input_incomplete_rows_binary();

        return;
    }

    using enum MissingValuesMethod;
    switch (missing_values_method)
    {
    case Unuse:
        impute_missing_values_unuse();
        break;

    case Mean:
    case Median:
        impute_missing_values_statistic(missing_values_method);
        break;

    case Interpolation:
        impute_missing_values_interpolate();
        break;
    }

    missing_values_number = count_nan();
}

void TabularDataset::calculate_missing_values_statistics()
{
    missing_values_number = count_nan();
    variables_missing_values_number = count_nans_per_variable();
    rows_missing_values_number = count_rows_with_nan();
}

vector<string> TabularDataset::get_feature_scalers(const string& variable_role) const
{
    const vector<ScalerMethod> methods =
        get_feature_scaler_methods(string_to_variable_role(variable_role));

    vector<string> scalers(methods.size());
    ranges::transform(methods, scalers.begin(),
                      [](ScalerMethod method) { return scaler_method_to_string(method); });

    return scalers;
}

vector<ScalerMethod> TabularDataset::get_feature_scaler_methods() const
{
    vector<ScalerMethod> scalers;
    scalers.reserve(size_t(get_features_number()));

    for (const Variable& variable : variables)
        scalers.insert(scalers.end(), size_t(variable.get_feature_count()), variable.scaler);

    return scalers;
}

vector<ScalerMethod> TabularDataset::get_feature_scaler_methods(VariableRole role) const
{
    vector<ScalerMethod> scalers;
    scalers.reserve(size_t(get_features_number(role)));

    for (const Variable& variable : variables)
        if (role_applies_to(variable.role, role))
            scalers.insert(scalers.end(), size_t(variable.get_feature_count()), variable.scaler);

    return scalers;
}

void TabularDataset::set_variable_scalers(const string& scalers)
{
    const ScalerMethod method = string_to_scaler_method(scalers);
    for (Variable& variable : variables)
        variable.scaler = method;
}

void TabularDataset::set_variable_scalers(const vector<string>& new_scalers)
{
    const size_t variables_number = get_variables_number();

    throw_if(new_scalers.size() != variables_number,
             "Size of variable scalers({}) has to be the same as variables numbers({}).\n",
                    new_scalers.size(), variables_number);

    for (size_t i = 0; i < variables_number; ++i)
        variables[i].set_scaler(new_scalers[i]);
}

void TabularDataset::set_default_variable_scalers()
{
    for (Variable& variable : variables)
        variable.scaler = is_one_of(variable.type, VariableType::Numeric, VariableType::Integer)
                                  ? ScalerMethod::MeanStandardDeviation
                                  : ScalerMethod::MinimumMaximum;
}

void TabularDataset::to_JSON(JsonWriter& printer) const
{
    const string decimal_separator_name =
        number_format_automatic
        ? "Auto"
        : number_format_name(number_format.decimal_separator);

    const string group_separator_name =
        number_format_automatic
        ? "Auto"
        : number_format_name(number_format.group_separator);

    write_json_header(printer, {
        {"FileType", "csv"},
        {"Path", data_path.string()},
        {"Separator", get_separator_name()},
        {"HasHeader", has_header},
        {"HasSamplesId", has_sample_ids},
        {"MissingValuesLabel", missing_values_label},
        {"DecimalSeparator", decimal_separator_name},
        {"ThousandsSeparator", group_separator_name},
        {"Codification", get_codification_string()},
        {"StorageMode", get_storage_mode_string()},
        {"LagsNumber", past_time_steps},
        {"StepsAhead", future_time_steps},
        {"MultiTarget", multi_target}
    });

    missing_values_to_JSON(printer);
    preview_data_to_JSON(printer);

    write_json_footer(printer);
}

void TabularDataset::set_forecasting_window(Index past, Index future, bool multiple_targets)
{
    throw_if(past <= 0 || future <= 0, "Forecasting time steps must be positive.");
    detail::checked_index_add(past, future, "Forecasting window");
    const Shape inputs{past, get_features_number(VariableRole::Input)};
    const Shape targets{detail::checked_index_multiply(get_features_number(VariableRole::Target),
                         multiple_targets ? future : 1, "Forecasting targets")};
    static_cast<void>(inputs.size());
    clear_training_scaling();
    past_time_steps = past;
    future_time_steps = future;
    multi_target = multiple_targets;
    input_shape = inputs;
    target_shape = targets;
}

void TabularDataset::configure_forecasting(Index past, Index future, bool multiple_targets)
{
    set_forecasting_window(past, future, multiple_targets);
    refresh_forecasting_roles();
}

void TabularDataset::clear_forecasting()
{
    clear_training_scaling();
    past_time_steps = 0;
    future_time_steps = 1;
    multi_target = false;
    input_shape = {get_features_number(VariableRole::Input)};
    target_shape = {get_features_number(VariableRole::Target)};
}

void TabularDataset::resize_input_shape(Index feature_count)
{
    set_shape(VariableRole::Input, is_forecasting() ? Shape{past_time_steps, feature_count}
                                                   : Shape{feature_count});
}

Tensor3 TabularDataset::get_sequence_data(const string& sample_role, const string& feature_role) const
{
    throw_if(!is_forecasting(), "Sequence data requires a forecasting window.");
    const VariableRole role = string_to_variable_role(feature_role);
    throw_if(!is_one_of(role, VariableRole::Input, VariableRole::InputTarget),
             "Sequence data is available only for input variables.");
    const vector<Index> samples = get_sample_indices(sample_role);
    const vector<Index> features = get_feature_indices(role);
    if (samples.empty() || features.empty()) return {};
    Tensor3 result(ssize(samples), past_time_steps, ssize(features));
    fill_inputs(samples, features, result.data(), FillMode::Inference);
    return result;
}

void TabularDataset::fill_window_features(const vector<Index>& samples,
                                          const vector<Index>& features,
                                          float* output, Index row_offset, Index steps,
                                          bool feature_major, ColumnContiguity column_contiguity) const
{
    if (samples.empty() || features.empty()) return;
    const Index row_count = get_samples_number();
    const Index feature_count = ssize(features);
    const Index values_per_sample = detail::checked_index_multiply(steps, feature_count, "Forecasting inputs");
    for (Index sample : samples)
        throw_if(sample < 0 || sample >= row_count, "Forecasting sample index is out of range.");
    for (Index feature : features)
        throw_if(feature < 0 || feature >= get_features_number(), "Forecasting feature index is out of range.");

    const bool contiguous = resolve_column_contiguity(column_contiguity, features);
    const bool direct = storage_mode != StorageMode::BinaryFile && contiguous && !feature_major;
    const auto fill_sample = [&](Index sample)
    {
        const Index available = row_count - samples[size_t(sample)];
        const Index valid_steps = min(steps, max(Index(0), available - row_offset));
        float* const destination = output + sample * values_per_sample;
        if (valid_steps == 0)
        {
            fill_n(destination, values_per_sample, 0.0f);
            return;
        }
        const Index start = samples[size_t(sample)] + row_offset;
        if (direct)
        {
            if (features.front() == 0 && feature_count == data.cols())
                memcpy(destination, data.data() + start * data.cols(),
                       size_t(valid_steps * feature_count) * sizeof(float));
            else
                for (Index step = 0; step < valid_steps; ++step)
                    memcpy(destination + step * feature_count,
                           data.data() + (start + step) * data.cols() + features.front(),
                           size_t(feature_count) * sizeof(float));
            apply_training_scaling(features, destination, valid_steps);
        }
        else
        {
            vector<Index> rows(size_t(valid_steps), 0);
            iota(rows.begin(), rows.end(), start);
            vector<float> gathered(feature_major ? size_t(valid_steps * feature_count) : 0);
            fill_features(rows, features, feature_major ? gathered.data() : destination, column_contiguity);
            if (feature_major)
            {
                for (Index feature = 0; feature < feature_count; ++feature)
                    for (Index step = 0; step < steps; ++step)
                        destination[feature * steps + step] = step < valid_steps
                            ? gathered[size_t(step * feature_count + feature)] : 0.0f;
                return;
            }
        }
        fill_n(destination + valid_steps * feature_count,
               (steps - valid_steps) * feature_count, 0.0f);
    };

    // Cache reads can fail; keep their exceptions outside OpenMP regions.
    if (storage_mode == StorageMode::BinaryFile)
    {
        for (Index sample = 0; sample < ssize(samples); ++sample) fill_sample(sample);
        return;
    }
    #pragma omp parallel for schedule(static) if(ssize(samples) * values_per_sample >= 262144)
    for (Index sample = 0; sample < ssize(samples); ++sample) fill_sample(sample);
}

void TabularDataset::refresh_forecasting_roles()
{
    const Index samples_number = get_samples_number();
    const Index window_span = past_time_steps + future_time_steps;

    if (samples_number == 0 || window_span <= 0) return;

    const Index a = Index(0.6f * float(samples_number));
    const Index b = a + Index(0.2f * float(samples_number));

    auto mark = [&](Index lo, Index hi, SampleRole role)
    {
        const Index last_valid_start = hi - window_span + 1;
        for (Index i = lo; i < hi; ++i)
            sample_roles[i] = (i < last_valid_start) ? role : SampleRole::None;
    };

    mark(0, a, SampleRole::Training);
    mark(a, b, SampleRole::Validation);
    mark(b, samples_number, SampleRole::Testing);
    on_used_samples_changed();
}

vector<Variable> TabularDataset::get_model_input_variables() const
{
    if (!is_forecasting()) return Dataset::get_model_input_variables();
    const vector<string> feature_names = get_feature_names(VariableRole::Input);
    vector<Variable> model_variables;
    model_variables.reserve(feature_names.size() * size_t(past_time_steps));

    for (Index lag = 0; lag < past_time_steps; ++lag)
        for (const string& feature_name : feature_names)
            model_variables.emplace_back(
                format("{}_lag{}", feature_name.empty() ? "variable" : feature_name, lag),
                "Input",
                VariableType::Numeric,
                "None");

    return model_variables;
}

vector<Variable> TabularDataset::get_model_target_variables() const
{
    if (!is_forecasting() || !multi_target) return Dataset::get_model_target_variables();
    const vector<string> feature_names = get_feature_names(VariableRole::Target);
    vector<Variable> model_variables;
    model_variables.reserve(feature_names.size() * size_t(future_time_steps));

    // fill_targets writes every step ahead of a feature before the next feature.
    for (const string& feature_name : feature_names)
        for (Index step = 1; step <= future_time_steps; ++step)
            model_variables.emplace_back(
                format("{}_ahead_t{}", feature_name.empty() ? "variable" : feature_name, step),
                "Target",
                VariableType::Numeric,
                "None");

    return model_variables;
}

void TabularDataset::fill_batch(Batch& batch,
                                const vector<Index>& sample_indices,
                                const FeatureSelection& features,
                                FillMode mode) const
{
    const Shape expected_input = input_shape.empty() ? Shape{} : Shape({batch.batch_size}).append(input_shape);
    const Shape expected_target = target_shape.empty() ? Shape{} : Shape({batch.batch_size}).append(target_shape);
    throw_if(batch.input.shape != expected_input || batch.target.shape != expected_target,
             "TabularDataset batch shape is stale; recreate it after changing the dataset layout.");
    if (!is_forecasting()) return Dataset::fill_batch(batch, sample_indices, features, mode);
    const vector<Index>& input_indices = features.inputs;
    const vector<Index>& target_indices = features.targets;

    throw_if(Index(sample_indices.size()) != batch.batch_size,
             "fill_batch sample count does not match the batch size.");
    throw_if((batch.input.shape != Shape{batch.batch_size, past_time_steps, ssize(input_indices)}
             || batch.target.shape != Shape{batch.batch_size,
                 detail::checked_index_multiply(ssize(target_indices),
                     multi_target ? future_time_steps : 1, "Forecasting targets")}),
             "TabularDataset batch shape does not match the forecasting window.");

    if (batch.input.type != Type::BF16
        && can_device_gather(batch, features))
    {
        DeviceGather& gather = start_device_gather(batch, sample_indices, features);
        gather.window_past = past_time_steps;
        gather.window_future = future_time_steps;
        gather.window_features = ssize(input_indices);
        gather.window_target_cols = ssize(target_indices);
        gather.window_multi_target = multi_target;
        gather.window_matrix_rows = get_samples_number();
        return;
    }

    fill_batch_host(batch, sample_indices, features, mode);
}

pair<vector<Index>, Index> TabularDataset::correlation_lags(Index lags) const
{
    require_in_memory_data("TabularDataset temporal correlations");
    const Index samples = get_samples_number();
    throw_if(lags < 0 || lags > samples, "Lag count must be between zero and the sample count.");
    const Index effective = samples <= lags && lags > 2 ? lags - 2
                          : samples == lags + 1 && lags > 1 ? lags - 1 : lags;
    vector<Index> numeric;
    for (Index i = 0; i < ssize(variables); ++i)
        if (variables[size_t(i)].role != VariableRole::None && variables[size_t(i)].type == VariableType::Numeric)
            numeric.push_back(i);
    return {std::move(numeric), effective};
}

MatrixR TabularDataset::calculate_autocorrelations(const Index lags_number) const
{
    const auto [numeric_variable_indices, effective_lags_number] = correlation_lags(lags_number);
    const Index numeric_variables_number = ssize(numeric_variable_indices);

    MatrixR autocorrelations(numeric_variables_number, effective_lags_number);

    for (Index i = 0; i < numeric_variables_number; ++i)
    {
        const Index variable_index = numeric_variable_indices[i];

        const MatrixR input_i = get_variable_data(variable_index);
        if (display) logging::info() << "Calculating " << variables[variable_index].name << " autocorrelations" << "\n";

        const Map<const VectorR> current_input_i(input_i.data(), input_i.rows());

        autocorrelations.row(i) = opennn::autocorrelations(current_input_i, effective_lags_number).transpose();
    }

    return autocorrelations;
}

Tensor3 TabularDataset::calculate_cross_correlations(const Index lags_number) const
{
    const auto [numeric_variable_indices, effective_lags_number] = correlation_lags(lags_number);
    const Index numeric_variables_number = ssize(numeric_variable_indices);

    Tensor3 cross_correlations(numeric_variables_number,
                               numeric_variables_number,
                               effective_lags_number);

    VectorR cross_correlations_vector(effective_lags_number);

    for (Index i = 0; i < numeric_variables_number; ++i)
    {
        const Index variable_i = numeric_variable_indices[i];

        const MatrixR input_i = get_variable_data(variable_i);

        if (display) logging::info() << "Calculating " << variables[variable_i].name << " cross correlations:" << "\n";

        for (Index j = 0; j < numeric_variables_number; ++j)
        {
            const Index variable_j = numeric_variable_indices[j];

            const MatrixR input_j = get_variable_data(variable_j);

            if (display) logging::info() << "  vs. " << variables[variable_j].name << "\n";

            const Map<const VectorR> current_input_i(input_i.data(), input_i.rows());
            const Map<const VectorR> current_input_j(input_j.data(), input_j.rows());

            cross_correlations_vector =
                opennn::cross_correlations(current_input_i, current_input_j, effective_lags_number);

            for (Index k = 0; k < effective_lags_number; ++k)
                cross_correlations(i, j, k) = cross_correlations_vector(k);
        }
    }

    return cross_correlations;
}

}
