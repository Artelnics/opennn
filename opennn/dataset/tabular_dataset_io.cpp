// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/dataset/tabular_dataset.h"
#include "opennn/core/log.h"
#include "opennn/core/io_utilities.h"
#include "opennn/core/random_utilities.h"
#include "opennn/core/string_utilities.h"
#include "opennn/core/tensor_types.h"

#include <ranges>

namespace opennn
{

static constexpr size_t maximum_expanded_data_bytes = size_t(2) * 1024 * 1024 * 1024;

static bool looks_like_id_variable(const Variable& variable, const Index samples_number)
{
    if (!variable.is_categorical() || samples_number == 0)
        return false;

    const Index categories_number = ssize(variable.categories);

    if (categories_number * 20 >= samples_number * 19)
        return true;

    string name = variable.name;
    ranges::transform(name, name.begin(), [](unsigned char c) { return char(tolower(c)); });

    const bool id_name = name == "id"
                      || name.ends_with(" id")
                      || name.ends_with("_id")
                      || name.ends_with("-id")
                      || name.ends_with(".id");

    return id_name && categories_number * 10 >= samples_number * 9;
}

static float parse_float_or_nan(string_view token, const NumberFormat& number_format)
{
    float value;

    // "inf" and "-inf" do parse -- from_chars reads them -- but an infinity is
    // not a value a model can be fitted on, and the statistics skip it anyway.
    // Letting it through left a field that was neither usable nor counted as
    // missing; as a quiet NaN it is both counted and imputed like any other gap.
    if (parse_real(token, value, number_format))
        return isfinite(value) ? value : QUIET_NAN;

    // A float refuses what it cannot hold: "1e-50", a p-value of a large study,
    // was imputed with the column mean. Read as a double it becomes zero or a
    // subnormal; a number too large for a float stays missing.
    double wide;
    return parse_real(token, wide, number_format) && isfinite(float(wide))
         ? float(wide)
         : QUIET_NAN;
}

static bool is_missing_token(string_view token, string_view missing_label)
{
    return token.empty() || token == missing_label;
}

static void parse_numeric_token(float* row, Index feature_index,
                         string_view token, string_view missing_label,
                         const NumberFormat& number_format)
{
    row[feature_index] = is_missing_token(token, missing_label)
                       ? QUIET_NAN
                       : parse_float_or_nan(token, number_format);
}

static void parse_datetime_token(float* row, Index feature_index,
                          string_view token, string_view missing_label,
                          const DateFormat& date_format)
{
    if (is_missing_token(token, missing_label))
    {
        row[feature_index] = QUIET_NAN;
        return;
    }

    const optional<time_t> timestamp = parse_timestamp(token, 0, date_format);
    throw_if(!timestamp, "Date format is unsupported: {}.", token);
    row[feature_index] = float(*timestamp);
}

static void parse_categorical_token(float* row, const vector<Index>& feature_indices,
                             string_view token, string_view missing_label,
                             const unordered_map<string_view, Index>& category_map)
{
    if (is_missing_token(token, missing_label))
        for (const Index cat_index : feature_indices)
            row[cat_index] = QUIET_NAN;
    else
    {
        const auto it = category_map.find(token);
        if (it != category_map.end())
            row[feature_indices[it->second]] = 1;
    }
}

// The category decides, in the order order_binary_categories gave it. The word
// lists only code a token that is neither category, such as a "yes" in rows
// appended later.
static void parse_binary_token(float* row, Index feature_index,
                        string_view token, string_view missing_label,
                        const vector<string>& categories,
                        const NumberFormat& number_format)
{
    row[feature_index] =
        is_missing_token(token, missing_label) ? QUIET_NAN :
        !categories.empty() && token == categories[0] ? 0.0f :
        categories.size() > 1 && token == categories[1] ? 1.0f :
        contains(positive_words, token) ? 1.0f :
        contains(negative_words, token) ? 0.0f :
        parse_float_or_nan(token, number_format);
}

using CategoryMaps = vector<unordered_map<string_view, Index>>;

struct NumericColumnValues
{
    bool has_value = false;
    float first_value = 0.0f;
    bool constant = true;
    bool zero_one = true;
};

static CategoryMaps make_category_maps(const vector<Variable>& variables)
{
    CategoryMaps maps(variables.size());
    for(size_t i = 0; i < variables.size(); ++i)
    {
        const Variable& variable = variables[i];
        if(!variable.is_categorical()) continue;
        for(Index category = 0; category < ssize(variable.categories); ++category)
            maps[i].emplace(variable.categories[size_t(category)], category);
    }
    return maps;
}

static void check_expanded_data_size(const vector<Variable>& variables,
                                     Index samples_number,
                                     Index feature_columns_number)
{
    const size_t bytes = size_t(samples_number) * size_t(feature_columns_number) * sizeof(float);
    if(feature_columns_number <= 0 || bytes <= maximum_expanded_data_bytes) return;

    const auto largest = ranges::max_element(variables, {}, [](const Variable& variable) {
        return variable.is_categorical() ? variable.categories.size() : size_t(0);
    });
    const Index categories = largest == variables.end() ? 0 : ssize(largest->categories);
    const string name = largest == variables.end() ? string() : largest->name;
    throw runtime_error(format(
        "Expanding the categorical variables of this file would produce {} feature "
        "columns for {} samples ({:.1f} GB). The largest contributor is '{}' with {} "
        "categories. If that column is meant to be numeric, check its number format; "
        "if it is an identifier, remove it from the file.",
        feature_columns_number, samples_number,
        double(bytes) / (1024.0 * 1024.0 * 1024.0), name, categories));
}

class CsvDataParser
{
public:
    CsvDataParser(const vector<string_view>& lines,
                  const vector<Variable>& variables,
                  const vector<Index>& token_indices,
                  const vector<vector<Index>>& feature_indices,
                  const CategoryMaps& category_maps,
                  vector<string>& sample_ids,
                  vector<SampleRole>& sample_roles,
                  VectorI& variables_missing,
                  Index& rows_missing,
                  Index& missing,
                  string_view missing_label,
                  const NumberFormat& number_format,
                  const vector<DateFormat>& date_formats,
                  char separator,
                  bool has_quotes,
                  bool has_sample_ids,
                  bool binary_storage,
                  Index file_columns,
                  Index feature_columns)
        : lines(lines), variables(variables), token_indices(token_indices),
          feature_indices(feature_indices), category_maps(category_maps),
          sample_ids(sample_ids), sample_roles(sample_roles),
          variables_missing(variables_missing), rows_missing(rows_missing), missing(missing),
          missing_label(missing_label), number_format(number_format), date_formats(date_formats),
          separator(separator), has_quotes(has_quotes), has_sample_ids(has_sample_ids),
          binary_storage(binary_storage), file_columns(file_columns),
          required_tokens(token_indices.empty() ? 0 : ranges::max(token_indices) + 1),
          feature_columns(feature_columns), numeric_values(variables.size()),
          bad_row_index(ssize(lines)), parse_error_index(ssize(lines))
    {
    }

    void parse_rows(Index base, Index end, float* destination)
    {
        Index range_rows_missing = 0;
        Index range_missing = 0;
        vector<Index> range_variables_missing(variables.size(), 0);

#pragma omp parallel
        {
            string scratch;
            vector<string_view> tokens;
            vector<Index> thread_variables_missing(variables.size(), 0);
            Index thread_rows_missing = 0;
            Index thread_missing = 0;

#pragma omp for schedule(static) nowait
            for(Index row_index = base; row_index < end; ++row_index)
            {
                get_token_views_maybe_quoted(lines[size_t(row_index)], separator,
                                             has_quotes, scratch, tokens);
                float* row = destination
                           + size_t(row_index - base) * size_t(feature_columns);

                if(ssize(tokens) < required_tokens || has_extra_fields(tokens))
                {
#pragma omp critical
                    record_bad_row(row_index, ssize(tokens));
                    continue;
                }

                if(has_sample_ids) sample_ids[size_t(row_index)] = string(tokens[0]);

                try { parse_row(row, tokens); }
                catch(const exception& error)
                {
#pragma omp critical
                    record_parse_error(row_index, error.what());
                    continue;
                }

                // Counted after parsing, not before: for a numeric variable the
                // parsed value is what tells the truth.
                const bool row_has_missing = count_missing(
                    tokens, row, thread_rows_missing, thread_missing,
                    thread_variables_missing);

                if(binary_storage && row_has_missing)
                    sample_roles[size_t(row_index)] = SampleRole::None;
            }

#pragma omp critical
            {
                range_rows_missing += thread_rows_missing;
                range_missing += thread_missing;
                for(size_t i = 0; i < variables.size(); ++i)
                    range_variables_missing[i] += thread_variables_missing[i];
            }
        }

        rows_missing += range_rows_missing;
        missing += range_missing;
        for(Index i = 0; i < ssize(variables); ++i)
            variables_missing(i) += range_variables_missing[size_t(i)];
        for(Index i = base; i < end; ++i)
            refine_numeric(destination + size_t(i - base) * size_t(feature_columns));
    }

    // Numbered as the line the user will find when they open the file, which is
    // what they need in order to go and look: the index among the data rows is
    // one short of it whenever the file has a header. Blank lines are dropped
    // before the rows are numbered, so a file padded with them counts short.
    // The two column counts are both named, because "fewer columns than expected
    // (2)" never said which of the two the 2 was.
    void throw_parse_error(const Index first_data_line) const
    {
        if(bad_row_index < ssize(lines) && bad_row_index <= parse_error_index)
            throw runtime_error(
                format("Line {} of the data file has {} columns; {} were expected.",
                       bad_row_index + first_data_line, bad_row_columns,
                       file_columns));

        if(parse_error_index < ssize(lines))
            throw runtime_error(format("Line {} of the data file: {}",
                                       parse_error_index + first_data_line,
                                       parse_error_message));
    }

    void refine_variable_types(vector<Variable>& mutable_variables) const
    {
        for(size_t i = 0; i < mutable_variables.size(); ++i)
        {
            Variable& variable = mutable_variables[i];
            if(variable.type == VariableType::Numeric)
            {
                if(numeric_values[i].constant)
                    variable.set(variable.name, "None", VariableType::Constant);
                else if(numeric_values[i].zero_one)
                {
                    variable.type = VariableType::Binary;
                    variable.categories = {"0", "1"};
                }
            }
            else if(is_one_of(variable.type, VariableType::Binary, VariableType::Categorical)
                    && variable.get_categories_number() == 1)
                variable.set(variable.name, "None", VariableType::Constant);
        }
    }

private:
    void parse_row(float* row, const vector<string_view>& tokens) const
    {
        for(size_t i = 0; i < variables.size(); ++i)
        {
            const Variable& variable = variables[i];
            const string_view token = tokens[size_t(token_indices[i])];
            const vector<Index>& features = feature_indices[i];
            switch(variable.type)
            {
                case VariableType::None:
                case VariableType::Constant: break;
                case VariableType::Numeric:
                case VariableType::Integer:
                    parse_numeric_token(row, features[0], token, missing_label, number_format);
                    break;
                case VariableType::DateTime:
                    parse_datetime_token(row, features[0], token, missing_label, date_formats[i]);
                    break;
                case VariableType::Categorical:
                    parse_categorical_token(row, features, token, missing_label, category_maps[i]);
                    break;
                case VariableType::Binary:
                    parse_binary_token(row, features[0], token, missing_label,
                                       variable.categories, number_format);
                    break;
            }
        }
    }

    // A numeric field is missing when the value it parsed to is not a number.
    // A blank, the missing label, "inf", "NaN" and a value too large for the
    // storage type all arrive as the same quiet NaN and are all imputed the same
    // way; counting tokens instead saw only the first two, so a file whose
    // values had in fact been replaced was reported as having none missing.
    // Fields of every other type still go by their token: for those, text that
    // is not a blank is a value.
    bool count_missing(const vector<string_view>& tokens, const float* row,
                       Index& rows, Index& count, vector<Index>& columns) const
    {
        bool row_has_missing = false;
        for(size_t i = 0; i < variables.size(); ++i)
        {
            const size_t token = size_t(token_indices[i]);
            if(token >= tokens.size()) break;

            const bool field_is_missing =
                variables[i].type == VariableType::Numeric
                    ? isnan(row[size_t(feature_indices[i][0])])
                    : is_missing_token(tokens[token], missing_label);

            if(!field_is_missing) continue;

            row_has_missing = true;
            ++count;
            ++columns[i];
        }
        if(row_has_missing) ++rows;
        return row_has_missing;
    }

    void refine_numeric(const float* row)
    {
        for(size_t i = 0; i < variables.size(); ++i)
        {
            if(variables[i].type != VariableType::Numeric) continue;
            NumericColumnValues& column = numeric_values[i];
            const float value = row[size_t(feature_indices[i][0])];
            if(isnan(value)) continue;
            if(!column.has_value)
            {
                column.has_value = true;
                column.first_value = value;
            }
            else if(abs(value - column.first_value) > numeric_limits<float>::min())
                column.constant = false;
            if(value != 0.0f && value != 1.0f) column.zero_one = false;
        }
    }

    // A row with more fields than the file has columns had a separator inside a
    // field: its values have moved one column on. Excel ends rows with
    // separators, so only an extra field with text in it counts.
    bool has_extra_fields(const vector<string_view>& tokens) const
    {
        return ssize(tokens) > file_columns
            && any_of(tokens.begin() + file_columns, tokens.end(),
                      [](const string_view token) { return !trim_view(token).empty(); });
    }

    void record_bad_row(Index row, Index columns)
    {
        if(row >= bad_row_index) return;
        bad_row_index = row;
        bad_row_columns = columns;
    }

    void record_parse_error(Index row, const char* message)
    {
        if(row >= parse_error_index) return;
        parse_error_index = row;
        parse_error_message = message;
    }

    const vector<string_view>& lines;
    const vector<Variable>& variables;
    const vector<Index>& token_indices;
    const vector<vector<Index>>& feature_indices;
    const CategoryMaps& category_maps;
    vector<string>& sample_ids;
    vector<SampleRole>& sample_roles;
    VectorI& variables_missing;
    Index& rows_missing;
    Index& missing;
    string_view missing_label;
    const NumberFormat& number_format;
    const vector<DateFormat>& date_formats;
    char separator;
    bool has_quotes;
    bool has_sample_ids;
    bool binary_storage;
    Index file_columns;
    Index required_tokens;
    Index feature_columns;
    vector<NumericColumnValues> numeric_values;
    Index bad_row_index;
    Index bad_row_columns = 0;
    Index parse_error_index;
    string parse_error_message;
};

// The day and month order of each DateTime variable, in the file's column
// columns[i]: the first of its values that settles it, a field above 12 or a
// year written first. A column whose every date reads both ways stays Auto.
// Each column has its own, so an ISO column beside a day-first one no longer
// makes the other unreadable.
static vector<DateFormat> detect_date_formats(const vector<string_view>& lines,
                                              const vector<Variable>& variables,
                                              const vector<Index>& columns,
                                              const char separator,
                                              const bool has_quotes,
                                              const string& missing_label)
{
    vector<DateFormat> formats(variables.size(), Auto);
    vector<size_t> undecided;

    for (size_t i = 0; i < variables.size(); ++i)
        if (variables[i].type == VariableType::DateTime)
            undecided.push_back(i);

    string scratch;
    vector<string_view> tokens;

    for (size_t line = 0; line < lines.size() && !undecided.empty(); ++line)
    {
        get_token_views_maybe_quoted(lines[line], separator, has_quotes, scratch, tokens);

        erase_if(undecided, [&](const size_t i)
        {
            const size_t column = size_t(columns[i]);

            if (column >= tokens.size() || is_missing_token(tokens[column], missing_label))
                return false;

            formats[i] = detect_date_format(tokens[column]);
            return formats[i] != Auto;
        });
    }

    return formats;
}

static NumberFormat detect_number_format(const vector<string_view>& lines,
                                         const char file_separator,
                                         const bool has_quotes)
{
    constexpr size_t maximum_rows_to_check = 100;

    const size_t total_rows = lines.size();

    if (total_rows == 0) return {};

    const size_t rows_to_check = min(maximum_rows_to_check, total_rows);

    NumberFormatVotes votes;

    string scratch;
    vector<string_view> tokens;

    for (size_t i = 0; i < rows_to_check; ++i)
    {
        get_token_views_maybe_quoted(
            lines[i * total_rows / rows_to_check],
            file_separator,
            has_quotes,
            scratch,
            tokens);

        for (const string_view token : tokens)
            vote_number_format(token, votes);
    }

    return decide_number_format(votes);
}

void TabularDataset::read_csv()
{
    invalidate_data();
    const string separator_string = get_separator_string();
    const char file_separator = separator_string.empty() ? ',' : separator_string[0];

    CsvFile parsed = CsvFile::load(data_path);

    const bool has_quotes = parsed.has_quotes;
    vector<string_view>& lines = parsed.lines;

    throw_if(lines.empty(),
             "File {} is empty or contains no valid data rows.",
             data_path.string());

    check_separators(lines, data_path);

    read_data_file_preview(lines, file_separator, has_quotes);

    configure_csv_columns(lines, file_separator, has_quotes);

    load_csv_data(lines, file_separator, has_quotes);
    if (is_forecasting()) configure_forecasting(past_time_steps, future_time_steps, multi_target);
}

static bool parsed_from_csv(const Variable& variable)
{
    return variable.type != VariableType::None && variable.type != VariableType::Constant;
}

// Column of each variable, found by header name: the columns left out at
// import have no variable. Gives the file's own count of columns and removes
// the header line.
static vector<Index> csv_variable_columns(vector<string_view>& lines, const vector<Variable>& variables,
                                          const bool has_header, const Index id_offset,
                                          const char separator, const bool has_quotes,
                                          Index& file_columns)
{
    string scratch;
    const vector<string_view> first = get_token_views_maybe_quoted(lines[0], separator, has_quotes, scratch);
    vector<Index> columns(variables.size());
    file_columns = ssize(first);

    if (!has_header)
    {
        throw_if(ssize(first) != ssize(variables) + id_offset,
                 "Without a header, the data file needs one column per variable.");
        iota(columns.begin(), columns.end(), id_offset);
        return columns;
    }

    for (size_t i = 0; i < variables.size(); ++i)
    {
        const auto column = find_if(first.begin() + id_offset, first.end(),
                                    [&](const string_view token) { return trim_view(token) == variables[i].name; });
        throw_if(column == first.end(), "The data file has no column named {}.", variables[i].name);
        columns[i] = Index(distance(first.begin(), column));
    }

    lines.erase(lines.begin());
    return columns;
}

// A value missing on either side, imputed or cleaned since the import, is not compared.
static bool same_row(const MatrixR& stored, const Index stored_row, const MatrixR& read, const Index read_row,
                     const vector<Variable>& variables, const vector<vector<Index>>& feature_indices)
{
    for (size_t i = 0; i < variables.size(); ++i)
        if (parsed_from_csv(variables[i]))
            for (const Index column : feature_indices[i])
            {
                const float a = stored(stored_row, column);
                const float b = read(read_row, column);
                if (!isnan(a) && !isnan(b) && a != b) return false;
            }

    return true;
}

// Every used variable has a value the model knows: an unknown category leaves
// all its indicators at zero.
static bool usable_row(const MatrixR& rows, const Index row,
                       const vector<Variable>& variables, const vector<vector<Index>>& feature_indices)
{
    for (size_t i = 0; i < variables.size(); ++i)
    {
        if (!parsed_from_csv(variables[i]) || variables[i].role == VariableRole::None) continue;

        float indicators = 0.0f;

        for (const Index column : feature_indices[i])
        {
            if (isnan(rows(row, column))) return false;
            indicators += rows(row, column);
        }

        if (variables[i].type == VariableType::Categorical && indicators == 0.0f) return false;
    }

    return true;
}

// The first rows of the file are parsed again, in chunks, and compared with the samples held.
static void verify_csv_rows(CsvDataParser& parser, const Index rows_number,
                            const vector<string>& file_ids, const TabularDataset& dataset)
{
    constexpr Index chunk_size = 16384;

    const Index first_line = dataset.get_header_line() ? 2 : 1;
    const vector<vector<Index>> feature_indices = dataset.get_feature_indices();

    for (Index base = 0; base < rows_number; base += chunk_size)
    {
        const Index end = min(base + chunk_size, rows_number);
        MatrixR chunk = MatrixR::Zero(end - base, dataset.get_data().cols());

        parser.parse_rows(base, end, chunk.data());
        parser.throw_parse_error(first_line);

        for (Index row = base; row < end; ++row)
            throw_if((dataset.get_has_sample_ids() && file_ids[size_t(row)] != dataset.get_sample_ids()[size_t(row)])
                     || !same_row(dataset.get_data(), row, chunk, row - base, dataset.get_variables(), feature_indices),
                     "Line {} of the data file differs from sample {} already loaded. The file must keep "
                     "the rows already imported, unchanged and in order, before the new ones.",
                     row + first_line, row + 1);
    }
}

Index TabularDataset::append_csv(const filesystem::path& path, const Index verified_rows)
{
    const Index samples_number = get_samples_number();

    throw_if(storage_mode != StorageMode::Matrix || is_forecasting() || samples_number == 0 || variables.empty(),
             "TabularDataset::append_csv needs the data of a tabular dataset in memory.");
    throw_if(verified_rows < 0 || verified_rows > samples_number,
             "TabularDataset::append_csv cannot verify {} of {} samples.", verified_rows, samples_number);

    const string separator_string = get_separator_string();
    const char separator = separator_string.empty() ? ',' : separator_string[0];

    CsvFile parsed = CsvFile::load(path);
    vector<string_view>& lines = parsed.lines;

    throw_if(lines.empty(), "File {} is empty or contains no valid data rows.", path.string());

    check_separators(lines, path);

    Index file_columns = 0;
    const vector<Index> columns = csv_variable_columns(lines, variables, has_header, has_sample_ids ? 1 : 0,
                                                       separator, parsed.has_quotes, file_columns);
    const Index rows_number = ssize(lines);

    throw_if(rows_number < verified_rows,
             "The data file has fewer rows than the {} samples already loaded.", verified_rows);

    // The parser keeps references to these. Numbers and dates are read the way
    // the import read them: detected again on the new file, an ambiguous first
    // date flipped the order and the rows already loaded no longer matched.
    const vector<vector<Index>> feature_indices = get_feature_indices();
    const CategoryMaps category_maps = make_category_maps(variables);
    const NumberFormat file_number_format = number_format_automatic && number_format.is_default()
        ? detect_number_format(lines, separator, parsed.has_quotes)
        : number_format;
    const vector<DateFormat> file_date_formats = date_formats.size() == variables.size()
        ? date_formats
        : detect_date_formats(lines, variables, columns, separator, parsed.has_quotes, missing_values_label);
    vector<string> file_ids(has_sample_ids ? size_t(rows_number) : 0);
    vector<SampleRole> file_roles(size_t(rows_number), SampleRole::Training);
    VectorI file_variables_missing = VectorI::Zero(ssize(variables));
    Index file_rows_missing = 0;
    Index file_missing = 0;

    CsvDataParser parser(lines, variables, columns, feature_indices, category_maps, file_ids, file_roles,
                         file_variables_missing, file_rows_missing, file_missing,
                         missing_values_label, file_number_format, file_date_formats,
                         separator, parsed.has_quotes, has_sample_ids, false, file_columns, data.cols());

    verify_csv_rows(parser, verified_rows, file_ids, *this);

    const Index new_rows = rows_number - verified_rows;

    if (new_rows == 0) return 0;

    file_variables_missing.setZero();
    file_rows_missing = file_missing = 0;

    MatrixR new_data = MatrixR::Zero(new_rows, data.cols());

    parser.parse_rows(verified_rows, rows_number, new_data.data());
    parser.throw_parse_error(has_header ? 2 : 1);

    // Columns the parser leaves alone keep the value the dataset holds.
    for (size_t i = 0; i < variables.size(); ++i)
        if (!parsed_from_csv(variables[i]))
            for (const Index column : feature_indices[i])
                new_data.col(column).setConstant(data(0, column));

    for (Index row = 0; row < new_rows; ++row)
        if (!usable_row(new_data, row, variables, feature_indices))
            file_roles[size_t(verified_rows + row)] = SampleRole::None;

    invalidate_data();

    data.conservativeResize(samples_number + new_rows, data.cols());
    data.bottomRows(new_rows) = new_data;

    sample_roles.insert(sample_roles.end(), file_roles.begin() + verified_rows, file_roles.end());

    if (has_sample_ids)
        sample_ids.insert(sample_ids.end(), file_ids.begin() + verified_rows, file_ids.end());

    missing_values_number += file_missing;
    rows_missing_values_number += file_rows_missing;

    if (variables_missing_values_number.size() == file_variables_missing.size())
        variables_missing_values_number += file_variables_missing;

    return new_rows;
}

// The first column holds sample ids when its values are all different and are
// neither numbers nor dates. The cheap tests go first: a unique index or
// timestamp, the usual first column of a large log, filled a set as long as the
// file -- about a gigabyte for ten million rows -- before being turned down.
static bool first_column_holds_ids(const vector<string_view>& lines, const char separator,
                                   const bool has_quotes, const string& missing_label,
                                   const NumberFormat& number_format)
{
    string scratch;
    const auto first_token = [&](const string_view line)
    {
        return first_token_maybe_quoted(line, separator, has_quotes, scratch);
    };

    constexpr Index maximum_date_checks = 20;
    Index date_checks = 0;
    bool dates = true;

    for (const string_view line : lines)
    {
        if (date_checks == maximum_date_checks) break;

        const string_view token = first_token(line);
        if (is_missing_token(token, missing_label)) continue;

        dates = is_date_time_string(token);
        if (!dates) break;

        ++date_checks;
    }

    if (dates && date_checks > 0) return false;

    // A repeated value near the top settles most columns without reading on.
    constexpr size_t leading_rows = 4096;
    const size_t rows = lines.size();
    unordered_set<string> seen;

    for (size_t row = 0; row < min(rows, leading_rows); ++row)
        if (!seen.emplace(first_token(lines[row])).second)
            return false;

    atomic<bool> numeric{true};

#pragma omp parallel
    {
        string thread_scratch;

#pragma omp for schedule(static)
        for (Index row = 0; row < Index(rows); ++row)
        {
            if (!numeric.load(memory_order_relaxed)) continue;

            const string_view token = first_token_maybe_quoted(lines[size_t(row)], separator,
                                                               has_quotes, thread_scratch);

            if (!is_missing_token(token, missing_label) && !is_numeric_string(token, number_format))
                numeric.store(false, memory_order_relaxed);
        }
    }

    if (numeric.load()) return false;

    for (size_t row = leading_rows; row < rows; ++row)
        if (!seen.emplace(first_token(lines[row])).second)
            return false;

    return true;
}

void TabularDataset::configure_csv_columns(vector<string_view>& lines,
                                           const char file_separator,
                                           const bool has_quotes)
{
    string header_scratch;

    const vector<string_view> header_tokens =
        get_token_views_maybe_quoted(
            lines[0],
            file_separator,
            has_quotes,
            header_scratch);

    if(has_header)
    {
        const auto is_number = [](const string_view token)
        {
            return is_numeric_string(token);
        };

        throw_if(ranges::any_of(header_tokens, is_number),
                 "Some header names are numeric.");

        lines.erase(lines.begin());
    }

    throw_if(lines.empty(),
             "Data file only contains a header.");

    if(number_format_automatic)
        number_format = detect_number_format(lines, file_separator, has_quotes);

    if(display && !number_format.is_default())
    {
        logging::info() << "Reading numbers in " << data_path.string()
             << " with decimal separator "
             << number_format_name(number_format.decimal_separator)
             << " and thousands separator "
             << number_format_name(number_format.group_separator)
             << ".\n";
    }

    if(!has_sample_ids)
        has_sample_ids = first_column_holds_ids(lines, file_separator, has_quotes,
                                                missing_values_label, number_format);

    const Index columns_number = ssize(header_tokens);
    const Index id_offset = has_sample_ids ? 1 : 0;

    throw_if(columns_number <= id_offset,
             "Data file contains no variables.");

    const vector<Variable> previous_variables = variables;

    const Index variables_number = columns_number - id_offset;

    variables.assign(size_t(variables_number), Variable{});

    if(has_header)
    {
        set_variable_names(
            vector<string>(
                header_tokens.begin() + id_offset,
                header_tokens.end()));
    }
    else
        set_default_variable_names();

    infer_column_types(lines, file_separator, has_quotes);

    for(Variable& variable : variables)
    {
        if(variable.is_categorical() && variable.get_categories_number() == 2)
        {
            variable.type = VariableType::Binary;
            order_binary_categories(variable.categories);
        }
    }

    for(Variable& variable : variables)
    {
        const vector<Variable>::const_iterator previous =
            ranges::find_if(
                previous_variables,
                [&](const Variable& candidate)
                {
                    return candidate.name == variable.name;
                });

        if(previous == previous_variables.end())
            continue;

        variable.role = previous->role;
        variable.scaler = previous->scaler;
    }
}

void TabularDataset::load_csv_data(const vector<string_view>& lines,
                                   const char file_separator,
                                   const bool has_quotes)
{
    const Index samples_number = ssize(lines);
    const Index id_offset = has_sample_ids ? 1 : 0;
    const Index file_columns = ssize(variables) + id_offset;
    vector<Index> variable_token_indices(variables.size());
    iota(variable_token_indices.begin(), variable_token_indices.end(), id_offset);

    for(const size_t i : views::iota(size_t(0), variables.size()) | views::reverse)
    {
        if(!looks_like_id_variable(variables[i], samples_number)) continue;
        logging::info() << "Excluding identifier column: " << variables[i].name << endl;
        variables.erase(variables.begin() + Index(i));
        variable_token_indices.erase(variable_token_indices.begin() + Index(i));
    }

    throw_if(variables.empty(),
             "Data file contains no variables (all columns are identifiers).");
    const Index variables_number = ssize(variables);

    date_formats = detect_date_formats(lines, variables, variable_token_indices,
                                       file_separator, has_quotes, missing_values_label);

    sample_roles.assign(size_t(samples_number), SampleRole::Training);
    if(has_sample_ids) sample_ids.assign(size_t(samples_number), {});
    else sample_ids.clear();

    const vector<vector<Index>> feature_indices = get_feature_indices();
    const Index feature_columns = feature_indices.empty()
                                ? 0 : feature_indices.back().back() + 1;
    check_expanded_data_size(variables, samples_number, feature_columns);

    const bool binary_storage = storage_mode == StorageMode::BinaryFile;
    FileWriter cache_writer;
    if(binary_storage)
    {
        cache_reader.close();
        clear_cache_derived_state();
        cache_path = cache_file_path();
        cache_writer.open(cache_path);
        cache_columns_number = feature_columns;
    }
    else
        data = MatrixR::Zero(samples_number, feature_columns);

    rows_missing_values_number = 0;
    missing_values_number = 0;
    variables_missing_values_number = VectorI::Zero(variables_number);
    const CategoryMaps category_maps = make_category_maps(variables);
    CsvDataParser parser(lines, variables, variable_token_indices, feature_indices,
                         category_maps, sample_ids, sample_roles,
                         variables_missing_values_number, rows_missing_values_number,
                         missing_values_number, missing_values_label, number_format,
                         date_formats, file_separator, has_quotes, has_sample_ids,
                         binary_storage, file_columns, feature_columns);

    if(binary_storage)
    {
        constexpr Index chunk_size = 16384;
        vector<float> chunk;
        for(Index base = 0; base < samples_number; base += chunk_size)
        {
            const Index end = min(base + chunk_size, samples_number);
            chunk.assign(size_t(end - base) * size_t(feature_columns), 0.0f);
            parser.parse_rows(base, end, chunk.data());
            cache_writer.write(span(chunk));
        }
    }
    else
        parser.parse_rows(0, samples_number, data.data());

    parser.throw_parse_error(has_header ? 2 : 1);
    if(binary_storage)
    {
        cache_writer.commit();
        cache_reader.open(cache_path);
    }

    parser.refine_variable_types(variables);
    split_samples_random();
    if(binary_storage) refresh_cache_statistics();
}
void TabularDataset::infer_column_types(
    const vector<string_view>& sample_lines,
    const char file_separator,
    const bool has_quotes)
{
    const Index variables_number = ssize(variables);
    const size_t total_rows = sample_lines.size();

    if(total_rows == 0) return;

    constexpr size_t max_rows_to_check = 100;

    const size_t rows_to_check = min(max_rows_to_check, total_rows);
    const size_t id_offset = has_sample_ids ? 1 : 0;

    vector<vector<string_view>> sampled_tokens(rows_to_check);
    vector<string> sampled_scratch(rows_to_check);

    for(size_t i = 0; i < rows_to_check; ++i)
    {
        const size_t row = i * total_rows / rows_to_check;

        sampled_tokens[i] = get_token_views_maybe_quoted(
            sample_lines[row],
            file_separator,
            has_quotes,
            sampled_scratch[i]);
    }

    for(Index col_index = 0; col_index < variables_number; ++col_index)
    {
        Variable& variable = variables[size_t(col_index)];
        variable.type = VariableType::None;

        const size_t token_index = size_t(col_index) + id_offset;

        size_t checked_tokens = 0;
        size_t numeric_tokens = 0;
        string first_unparseable;

        for(const vector<string_view>& tokens : sampled_tokens)
        {
            if(token_index >= tokens.size()) continue;

            const string_view token = tokens[token_index];

            if(is_missing_token(token, missing_values_label))
                continue;

            ++checked_tokens;

            const bool numeric = is_numeric_string(token, number_format);

            if(numeric)
                ++numeric_tokens;
            else if(first_unparseable.empty())
                first_unparseable = token;

            if(variable.is_categorical())
                continue;

            if(numeric)
            {
                if(variable.type == VariableType::None)
                    variable.type = VariableType::Numeric;

                continue;
            }

            if(is_date_time_string(token))
            {
                if(variable.type == VariableType::None)
                    variable.type = VariableType::DateTime;

                continue;
            }

            variable.type = VariableType::Categorical;
        }

        if(variable.type == VariableType::None)
            variable.type = VariableType::Numeric;

        if(variable.type == VariableType::Categorical
           && checked_tokens > 0
           && numeric_tokens * 10 >= checked_tokens * 9)
        {
            logging::warning() << "Warning: variable '" << variable.name
                 << "' was classified as categorical, but "
                 << numeric_tokens << " of its " << checked_tokens
                 << " sampled values are numeric. First value that failed to parse: '"
                 << first_unparseable
                 << "'. Check the number format (thousands separators, decimal commas); "
                    "otherwise this column expands into one column per distinct value.\n";
        }
    }

    if(ranges::none_of(
           variables,
           [](const Variable& variable)
           {
               return variable.is_categorical();
           }))
        return;

    vector<unordered_set<string>>
        unique_categories(static_cast<size_t>(variables_number));

    const Index lines_number = ssize(sample_lines);

#pragma omp parallel
    {
        vector<unordered_set<string>>
            local_categories(static_cast<size_t>(variables_number));

        string scratch;
        vector<string_view> tokens;

#pragma omp for schedule(static) nowait
        for(Index row = 0; row < lines_number; ++row)
        {
            get_token_views_maybe_quoted(
                sample_lines[size_t(row)],
                file_separator,
                has_quotes,
                scratch,
                tokens);

            for(Index col_index = 0;
                col_index < variables_number;
                ++col_index)
            {
                const size_t index = size_t(col_index);

                if(!variables[index].is_categorical())
                    continue;

                const size_t token_index =
                    index + id_offset;

                if(token_index >= tokens.size())
                    continue;

                const string_view token =
                    tokens[token_index];

                if(is_missing_token(token, missing_values_label))
                    continue;

                local_categories[index].emplace(token);
            }
        }

#pragma omp critical
        {
            for(Index col_index = 0;
                col_index < variables_number;
                ++col_index)
            {
                const size_t index = size_t(col_index);

                unique_categories[index].insert(
                    local_categories[index].begin(),
                    local_categories[index].end());
            }
        }
    }

    for(Index col_index = 0;
        col_index < variables_number;
        ++col_index)
    {
        Variable& variable =
            variables[size_t(col_index)];

        if(!variable.is_categorical())
            continue;

        const unordered_set<string>& unique =
            unique_categories[size_t(col_index)];

        variable.categories.assign(
            unique.begin(),
            unique.end());

        ranges::sort(variable.categories);
    }
}

}
