// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"
#include "tests/common/test_helpers.h"

#include "opennn/dataset/dataset.h"
#include "opennn/dataset/tabular_dataset.h"

#include <future>

using namespace opennn;

namespace
{

void create_temp_csv_file(const string& file_path, const string& content)
{
    ofstream outfile(file_path);
    if(!outfile.is_open())
        throw runtime_error("Failed to open temporary CSV file for writing: " + file_path);

    outfile << content;
    outfile.close();
}

}

TEST(TabularDataset, DefaultConstructor)
{
    TabularDataset dataset;

    EXPECT_EQ(dataset.get_variables_number(), 0);
    EXPECT_EQ(dataset.get_samples_number(), 0);
}

TEST(TabularDataset, DimensionsConstructor)
{
    TabularDataset dataset(1, { 1 }, { 1 });

    EXPECT_EQ(dataset.get_samples_number(), 1);
    EXPECT_EQ(dataset.get_samples_number(SampleRole::Training), 1);
    EXPECT_EQ(dataset.get_samples_number("Training"), 1);
    EXPECT_EQ(dataset.get_variables_number(), 2);
    EXPECT_EQ(dataset.get_variables_number("Input"), 1);
    EXPECT_EQ(dataset.get_variables_number("Target"), 1);
}

TEST(TabularDataset, TemporalCorrelationsKeepLagDirectionAndSkipUnusedColumns)
{
    TabularDataset dataset(6, {2}, {1});
    dataset.set_display(false);
    dataset.set_variable_role(1, VariableRole::None);
    MatrixR data(6, 3);
    data << 2, 0, 7,
            4, 0, 2,
            9, 0, 4,
            5, 0, 9,
            8, 0, 5,
            7, 0, 8;
    dataset.set_data(data);

    const MatrixR self = dataset.calculate_autocorrelations(2);
    const Tensor3 cross = dataset.calculate_cross_correlations(2);
    ASSERT_EQ(self.rows(), 2);
    ASSERT_EQ(cross.dimension(0), 2);
    EXPECT_FLOAT_EQ(cross(0, 1, 1), 1.0f);
    EXPECT_LT(cross(1, 0, 1), 0.9f);
    EXPECT_FLOAT_EQ(cross(0, 0, 1), self(0, 1));
    EXPECT_FLOAT_EQ(cross(1, 1, 1), self(1, 1));
}

TEST(TabularDataset, SetResetsPreviousRolesAndScalers)
{
    TabularDataset dataset(4, {1}, {1});
    dataset.set_sample_role(0, SampleRole::None);
    dataset.set_variable_scalers("Logarithm");

    dataset.set(4, {1}, {1});

    EXPECT_EQ(dataset.get_samples_number(SampleRole::None), 0);
    EXPECT_EQ(dataset.get_feature_scalers("Input"),
              vector<string>{"MeanStandardDeviation"});
    EXPECT_EQ(dataset.get_feature_scalers("Target"),
              vector<string>{"MeanStandardDeviation"});
}

TEST(TabularDataset, VariableDescriptivesZero)
{
    TabularDataset dataset(1, { 1 }, { 1 });
    dataset.set_data_constant(type(0));

    const vector<Descriptives> variable_descriptives = dataset.calculate_feature_descriptives();

    EXPECT_EQ(variable_descriptives.size(), 2);

    EXPECT_NEAR(variable_descriptives[0].minimum, 0, EPSILON);
    EXPECT_NEAR(variable_descriptives[0].maximum, 0, EPSILON);
    EXPECT_NEAR(variable_descriptives[0].mean, 0, EPSILON);
    EXPECT_NEAR(variable_descriptives[0].standard_deviation, 0, EPSILON);
}

TEST(TabularDataset, VariableDescriptives)
{
    const Index samples_number = 3;
    const Index inputs_number = 2;
    const Index targets_number = 1;

    TabularDataset dataset(samples_number, { inputs_number }, { targets_number });

    MatrixR data(samples_number, inputs_number + targets_number);

    data << type(-1000),type(2),type(0),
            type(1)    ,type(4),type(2),
            type(1)    ,type(4),type(0);

    dataset.set_data(data);

    const vector<Descriptives> variable_descriptives = dataset.calculate_feature_descriptives();

    EXPECT_EQ(variable_descriptives.size(), 3);
    EXPECT_NEAR(variable_descriptives[0].minimum, type(-1000), EPSILON);
    EXPECT_NEAR(variable_descriptives[1].minimum, type(2), EPSILON);
    EXPECT_NEAR(variable_descriptives[2].minimum, 0, EPSILON);
    EXPECT_NEAR(variable_descriptives[0].maximum, type(1), EPSILON);
    EXPECT_NEAR(variable_descriptives[1].maximum, type(4), EPSILON);
    EXPECT_NEAR(variable_descriptives[2].maximum, type(2), EPSILON);
}

TEST(TabularDataset, RawVariableDistributions)
{
    TabularDataset dataset(3, { 2 }, { 1 });

    MatrixR data(3, 3);

    data << type(2),type(2),type(1),
            type(1),type(1),type(1),
            type(1),type(2),type(2);

    dataset.set_data(data);

    const vector<Histogram> histograms = dataset.calculate_variable_distributions(2);

    EXPECT_EQ(histograms.size(), 3);

    EXPECT_NEAR(histograms[0].frequencies(0), 2, EPSILON);
    EXPECT_NEAR(histograms[1].frequencies(0), 1, EPSILON);
    EXPECT_NEAR(histograms[2].frequencies(0), 2, EPSILON);

    EXPECT_NEAR(histograms[0].centers(0), 1, EPSILON);
    EXPECT_NEAR(histograms[1].centers(0), 1, EPSILON);
    EXPECT_NEAR(histograms[2].centers(0), 1, EPSILON);
}

TEST(TabularDataset, TrainingScalingTransformsBatchesWithoutMutatingData)
{
    TabularDataset dataset(3, {1}, {1});
    MatrixR raw(3, 2);
    raw << 10.0f, 100.0f,
           20.0f, 200.0f,
           30.0f, 300.0f;
    dataset.set_data(raw);
    dataset.set_sample_roles(SampleRole::Training);
    dataset.set_variable_scalers("MinimumMaximum");

    FeatureScaling requested;
    requested.descriptives.resize(1);
    requested.scalers.resize(1, ScalerMethod::None);

    const FeatureScaling input_scaling = dataset.prepare_training_scaling(
        VariableRole::Input, requested, 1);
    const FeatureScaling target_scaling = dataset.prepare_training_scaling(
        VariableRole::Target, requested, 1);

    EXPECT_EQ(input_scaling.scalers, vector<ScalerMethod>{ScalerMethod::MinimumMaximum});
    EXPECT_EQ(target_scaling.scalers, vector<ScalerMethod>{ScalerMethod::MinimumMaximum});
    EXPECT_TRUE(dataset.get_data().isApprox(raw, 0.0f));

    std::array<float, 3> inputs{};
    std::array<float, 3> targets{};
    dataset.fill_inputs({0, 1, 2}, {0}, inputs.data(), FillMode::Training);
    dataset.fill_targets({0, 1, 2}, {1}, targets.data(), FillMode::Validation);

    EXPECT_NEAR(inputs[0], -1.0f, EPSILON);
    EXPECT_NEAR(inputs[1],  0.0f, EPSILON);
    EXPECT_NEAR(inputs[2],  1.0f, EPSILON);
    EXPECT_NEAR(targets[0], -1.0f, EPSILON);
    EXPECT_NEAR(targets[1],  0.0f, EPSILON);
    EXPECT_NEAR(targets[2],  1.0f, EPSILON);
    EXPECT_TRUE(dataset.get_data().isApprox(raw, 0.0f));

    requested.min_range = 0.0f;
    const FeatureScaling repeated_target_scaling = dataset.prepare_training_scaling(
        VariableRole::Target, requested, 1);
    EXPECT_FLOAT_EQ(repeated_target_scaling.min_range, 0.0f);
    dataset.fill_targets({0, 1, 2}, {1}, targets.data(), FillMode::Validation);
    EXPECT_NEAR(targets[0], 0.0f, EPSILON);
    EXPECT_NEAR(targets[1], 0.5f, EPSILON);
    EXPECT_NEAR(targets[2], 1.0f, EPSILON);

    dataset.clear_training_scaling();
    dataset.fill_inputs({0, 1, 2}, {0}, inputs.data(), FillMode::Training);
    EXPECT_NEAR(inputs[0], 10.0f, EPSILON);
    EXPECT_NEAR(inputs[1], 20.0f, EPSILON);
    EXPECT_NEAR(inputs[2], 30.0f, EPSILON);
}

TEST(TabularDataset, ReplacingDataDiscardsPreviouslyFittedTrainingScaling)
{
    TabularDataset dataset(3, {1}, {1});
    MatrixR raw(3, 2);
    raw << 10.0f, 100.0f, 20.0f, 200.0f, 30.0f, 300.0f;
    dataset.set_data(raw);
    dataset.set_sample_roles(SampleRole::Training);
    dataset.set_variable_scalers("MinimumMaximum");
    dataset.prepare_training_scaling(VariableRole::Input, FeatureScaling{}, 1);

    const MatrixR replacement = 10.0f * raw;
    dataset.set_data(replacement);
    std::array<float, 3> inputs{};
    dataset.fill_inputs({0, 1, 2}, {0}, inputs.data(), FillMode::Training);
    EXPECT_EQ(inputs, (std::array<float, 3>{100.0f, 200.0f, 300.0f}));

    const FeatureScaling scaling =
        dataset.prepare_training_scaling(VariableRole::Input, FeatureScaling{}, 1);
    EXPECT_FLOAT_EQ(scaling.descriptives[0].minimum, 100.0f);
    EXPECT_FLOAT_EQ(scaling.descriptives[0].maximum, 300.0f);
    dataset.fill_inputs({0, 1, 2}, {0}, inputs.data(), FillMode::Training);
    EXPECT_EQ(inputs, (std::array<float, 3>{-1.0f, 0.0f, 1.0f}));

    dataset.set_data_constant(7.0f);
    dataset.fill_inputs({0, 1, 2}, {0}, inputs.data(), FillMode::Training);
    EXPECT_EQ(inputs, (std::array<float, 3>{7.0f, 7.0f, 7.0f}));

    dataset.prepare_training_scaling(VariableRole::Input, FeatureScaling{}, 1);
    dataset.set(3, {2}, {1});
    dataset.set_data_constant(9.0f);
    std::array<float, 6> resized_inputs{};
    dataset.fill_inputs({0, 1, 2}, {0, 1}, resized_inputs.data(), FillMode::Training);
    EXPECT_TRUE(ranges::all_of(resized_inputs, [](float value) { return value == 9.0f; }));
    EXPECT_NO_THROW(dataset.prepare_training_scaling(VariableRole::Input, FeatureScaling{}, 2));
}

TEST(TabularDataset, SharedTargetReusesConfiguredInputTransform)
{
    TabularDataset dataset(3, {1}, {1});
    MatrixR raw(3, 2);
    raw << 10.0f, 0.0f,
           20.0f, 0.0f,
           30.0f, 0.0f;
    dataset.set_data(raw);
    dataset.set_variable_indices({0}, {0});
    dataset.set_variable_scalers("MinimumMaximum");

    FeatureScaling requested;
    requested.descriptives.resize(1);
    requested.scalers.resize(1, ScalerMethod::None);

    EXPECT_THROW(dataset.prepare_training_scaling(
        VariableRole::Target, requested, 1), runtime_error);

    const FeatureScaling input_scaling = dataset.prepare_training_scaling(
        VariableRole::Input, requested, 1);
    const FeatureScaling target_scaling = dataset.prepare_training_scaling(
        VariableRole::Target, requested, 1);

    ASSERT_EQ(input_scaling.descriptives.size(), 1);
    ASSERT_EQ(target_scaling.descriptives.size(), 1);
    EXPECT_FLOAT_EQ(target_scaling.descriptives[0].minimum,
                    input_scaling.descriptives[0].minimum);
    EXPECT_FLOAT_EQ(target_scaling.descriptives[0].maximum,
                    input_scaling.descriptives[0].maximum);
    EXPECT_EQ(target_scaling.scalers, input_scaling.scalers);
    EXPECT_TRUE(dataset.get_data().isApprox(raw, 0.0f));
}

TEST(TabularDataset, UnuseConstantRawVariables)
{
    TabularDataset dataset(3, { 2 }, { 1 });

    MatrixR data(3, 3);

    data << type(1),type(2),type(0),
            type(1),type(2),type(1),
            type(1),type(2),type(2);

    dataset.set_data(data);

    EXPECT_GE(dataset.get_variables_number(), 0);
}

TEST(TabularDataset, CalculateTargetDistribution)
{
    TabularDataset dataset(5, { 3 }, { 1 });
    MatrixR data(5, 4);

    data << type(2),type(5),type(6),type(0),
            type(2),type(9),type(1),type(0),
            type(2),type(9),type(1),type(NAN),
            type(6),type(5),type(6),type(1),
            type(0),type(1),type(0),type(1);

    dataset.set_data(data);
    vector<Index> input_variables_indices;
    vector<Index> target_variables_indices;

    for (Index i = 0; i < 3; i++)
        input_variables_indices.push_back(i);

    target_variables_indices.push_back(3);

    dataset.set_variable_indices(input_variables_indices, target_variables_indices);

    VectorI target_distribution = dataset.calculate_target_distribution();

    VectorI solution(2);
    solution(0) = 2;
    solution(1) = 2;

    EXPECT_EQ(target_distribution(0), solution(0));
    EXPECT_EQ(target_distribution(1), solution(1));

    TabularDataset dataset_2(5, { 6 }, { 3 });

    data.resize(5, 9);
    data.setZero();

    data << type(2),type(5),type(6),type(9),type(8),type(7),type(1),type(0),type(0),
            type(2),type(9),type(1),type(9),type(4),type(5),type(0),type(1),type(0),
            type(6),type(5),type(6),type(7),type(3),type(2),type(0),type(0),type(1),
            type(6),type(5),type(6),type(7),type(3),type(2),type(0),type(0),type(1),
            type(0),type(NAN),type(1),type(0),type(2),type(2),type(0),type(1),type(0);

    dataset_2.set_data(data);

    vector<Index> input_variables_indices_2;
    vector<Index> target_variables_indices_2;

    target_variables_indices_2.push_back(6);
    target_variables_indices_2.push_back(7);
    target_variables_indices_2.push_back(8);

    for (Index i = 0; i < 6; i++)
        input_variables_indices_2.push_back(i);

    dataset_2.set_variable_indices(input_variables_indices_2, target_variables_indices_2);

    VectorI target_distribution_2 = dataset_2.calculate_target_distribution();

    EXPECT_EQ(target_distribution_2[0], 1);
    EXPECT_EQ(target_distribution_2[1], 2);
    EXPECT_EQ(target_distribution_2[2], 2);
}

TEST(TabularDataset, ReadCSV_Basic)
{
    const string temp_csv_file_path = "temp_data_readcsv_test_basic.csv";

    const string csv_content =
        "variable_1,variable_2,target_1\n"
        "10,10,0\n"
        "20,20,1\n";

    create_temp_csv_file(temp_csv_file_path, csv_content);

    TabularDataset dataset;

    dataset.set_data_path(temp_csv_file_path);
    dataset.set_separator(Dataset::Separator::Comma);
    dataset.set_has_header(true);
    dataset.set_has_ids(false);
    dataset.set_missing_values_label("NA");
    dataset.set_codification(Dataset::Codification::UTF8);
    dataset.set_display(false);

    ASSERT_NO_THROW(dataset.read_csv());

    EXPECT_EQ(dataset.get_samples_number(), 2);
    EXPECT_EQ(dataset.get_variables_number(), 3);

    const auto& raw_vars = dataset.get_variables();
    ASSERT_EQ(raw_vars.size(), 3);
    EXPECT_EQ(raw_vars[0].name, "variable_1");
    EXPECT_EQ(raw_vars[1].name, "variable_2");
    EXPECT_EQ(raw_vars[2].name, "target_1");

    EXPECT_EQ(raw_vars[0].type, VariableType::Numeric);
    EXPECT_EQ(raw_vars[1].type, VariableType::Numeric);
    EXPECT_EQ(raw_vars[2].type, VariableType::Binary);

    dataset.set_variable_role(0, "Input");
    dataset.set_variable_role(1, "Input");
    dataset.set_variable_role(2, "Target");

    dataset.set_shape("Input", { dataset.get_variables_number("Input") });
    dataset.set_shape("Target", { dataset.get_variables_number("Target") });

    EXPECT_EQ(dataset.get_variables()[0].role, VariableRole::Input);
    EXPECT_EQ(dataset.get_variables()[1].role, VariableRole::Input);
    EXPECT_EQ(dataset.get_variables()[2].role, VariableRole::Target);

    const MatrixR& data = dataset.get_data();
    ASSERT_EQ(data.rows(), 2);
    ASSERT_EQ(data.cols(), 3);

    Index var1_index = dataset.get_variable_index("variable_1");
    Index var2_index = dataset.get_variable_index("variable_2");
    Index target1_index = dataset.get_variable_index("target_1");

    EXPECT_EQ(var1_index, 0);
    EXPECT_EQ(var2_index, 1);
    EXPECT_EQ(target1_index, 2);

    vector<Index> all_indices_ordered = { var1_index, var2_index, target1_index };
    vector<Index> sorted_indices = all_indices_ordered;
    sort(sorted_indices.begin(), sorted_indices.end());
    EXPECT_TRUE(sorted_indices[0] == 0 && sorted_indices[1] == 1 && sorted_indices[2] == 2);

    EXPECT_NEAR(data(0, var1_index), 10.0, 1e-9);
    EXPECT_NEAR(data(0, var2_index), 10.0, 1e-9);
    EXPECT_NEAR(data(0, target1_index), 0.0, 1e-9);

    EXPECT_NEAR(data(1, var1_index), 20.0, 1e-9);
    EXPECT_NEAR(data(1, var2_index), 20.0, 1e-9);
    EXPECT_NEAR(data(1, target1_index), 1.0, 1e-9);

    Shape input_shape = dataset.get_shape("Input");
    Shape target_shape = dataset.get_shape("Target");

    ASSERT_EQ(input_shape.get_rank(), 1);
    EXPECT_EQ(input_shape[0], 2);

    ASSERT_EQ(target_shape.get_rank(), 1);
    EXPECT_EQ(target_shape[0], 1);

    EXPECT_EQ(dataset.get_missing_values_number(), 0);
    EXPECT_FALSE(dataset.has_nan());
    EXPECT_EQ(dataset.count_rows_with_nan(), 0);
    VectorI nans_per_raw_var = dataset.count_nans_per_variable();
    ASSERT_EQ(nans_per_raw_var.size(), 3);
    for (Index i = 0; i < 3; ++i) EXPECT_EQ(nans_per_raw_var(i), 0);

    const auto& preview = dataset.get_data_file_preview();
    ASSERT_EQ(preview.size(), 3);
    if (preview.size() >= 1)
    {
        ASSERT_EQ(preview[0].size(), 3);
        EXPECT_EQ(preview[0][0], "variable_1");
        EXPECT_EQ(preview[0][1], "variable_2");
        EXPECT_EQ(preview[0][2], "target_1");
    }
    if (preview.size() >= 2)
    {
        ASSERT_EQ(preview[1].size(), 3);
        EXPECT_EQ(preview[1][0], "10");
        EXPECT_EQ(preview[1][1], "10");
        EXPECT_EQ(preview[1][2], "0");
    }
    if (preview.size() >= 3)
    {
        ASSERT_EQ(preview[2].size(), 3);
        EXPECT_EQ(preview[2][0], "20");
        EXPECT_EQ(preview[2][1], "20");
        EXPECT_EQ(preview[2][2], "1");
    }

    remove(temp_csv_file_path.c_str());
}

TEST(TabularDataset, ReadCSV_ReplacesStaleColumnMetadata)
{
    const string file_path = "temp_data_readcsv_reuse.csv";

    create_temp_csv_file(file_path,
        "feature,target\n"
        "red,0\n"
        "blue,1\n"
        "green,0\n"
        "red,1\n");

    TabularDataset dataset;
    dataset.set_data_path(file_path);
    dataset.set_separator(Dataset::Separator::Comma);
    dataset.set_has_header(true);
    dataset.set_display(false);
    ASSERT_NO_THROW(dataset.read_csv());
    ASSERT_EQ(dataset.get_variable_type(0), VariableType::Categorical);
    ASSERT_FALSE(dataset.get_variables()[0].categories.empty());

    create_temp_csv_file(file_path,
        "feature,target\n"
        "1,0\n"
        "2,1\n"
        "3,0\n"
        "4,1\n");

    ASSERT_NO_THROW(dataset.read_csv());
    EXPECT_EQ(dataset.get_variable_type(0), VariableType::Numeric);
    EXPECT_TRUE(dataset.get_variables()[0].categories.empty());

    filesystem::remove(file_path);
}

TEST(TabularDataset, ReadCSV_DecimalComma)
{
    const string temp_csv_file_path = "temp_data_decimal_comma.csv";

    const string csv_content =
        "gender;age;height;weight;calories;obesity_level\n"
        "Female;24,443011;1,699998;81,66995;2.150,75;Overweight\n"
        "Male;18,0;1,56;57,0;1.980,5;Normal\n"
        "Male;56,0;1,7;131,274;3.010,25;Obesity\n"
        "Female;22,0;1,62;64,0;1.750,0;Normal\n"
        "Male;31,5;1,8;99,5;2.640,5;Obesity\n";

    create_temp_csv_file(temp_csv_file_path, csv_content);

    TabularDataset dataset;

    dataset.set_data_path(temp_csv_file_path);
    dataset.set_separator(Dataset::Separator::Semicolon);
    dataset.set_has_header(true);
    dataset.set_has_ids(false);
    dataset.set_missing_values_label("NA");
    dataset.set_codification(Dataset::Codification::UTF8);
    dataset.set_display(false);

    ASSERT_NO_THROW(dataset.read_csv());

    EXPECT_EQ(dataset.get_number_format().decimal_separator, ',');
    EXPECT_EQ(dataset.get_number_format().group_separator, '.');

    EXPECT_EQ(dataset.get_samples_number(), 5);
    ASSERT_EQ(dataset.get_variables_number(), 6);

    const auto& raw_vars = dataset.get_variables();

    EXPECT_EQ(raw_vars[0].type, VariableType::Binary);
    EXPECT_EQ(raw_vars[1].type, VariableType::Numeric);
    EXPECT_EQ(raw_vars[2].type, VariableType::Numeric);
    EXPECT_EQ(raw_vars[3].type, VariableType::Numeric);
    EXPECT_EQ(raw_vars[4].type, VariableType::Numeric);
    EXPECT_EQ(raw_vars[5].type, VariableType::Categorical);

    EXPECT_EQ(raw_vars[5].categories.size(), 3);

    const MatrixR& data = dataset.get_data();
    ASSERT_EQ(data.rows(), 5);

    EXPECT_NEAR(data(0, 1), 24.443011f, 1e-4);
    EXPECT_NEAR(data(0, 2), 1.699998f, 1e-5);
    EXPECT_NEAR(data(0, 3), 81.66995f, 1e-4);
    EXPECT_NEAR(data(0, 4), 2150.75f, 1e-2);

    EXPECT_NEAR(data(2, 1), 56.0f, 1e-5);
    EXPECT_NEAR(data(2, 3), 131.274f, 1e-3);
    EXPECT_NEAR(data(4, 4), 2640.5f, 1e-2);

    EXPECT_EQ(dataset.get_missing_values_number(), 0);
    EXPECT_FALSE(dataset.has_nan());

    remove(temp_csv_file_path.c_str());
}

TEST(TabularDataset, ReadCSV_DecimalCommaCanBeForced)
{
    const string temp_csv_file_path = "temp_data_forced_number_format.csv";

    const string csv_content =
        "variable_1;variable_2;target\n"
        "1,234;5,678;0\n"
        "2,345;6,789;1\n"
        "1,234;5,678;0\n"
        "3,456;7,890;1\n"
        "2,345;6,789;0\n"
        "3,456;7,890;1\n"
        "1,234;5,678;0\n"
        "2,345;6,789;1\n";

    create_temp_csv_file(temp_csv_file_path, csv_content);

    TabularDataset detected;
    detected.set_data_path(temp_csv_file_path);
    detected.set_separator(Dataset::Separator::Semicolon);
    detected.set_has_header(true);
    detected.set_display(false);

    ASSERT_NO_THROW(detected.read_csv());

    // "1,234" reads either way, and nothing else in the file settles it. Left
    // undecided the comma is not part of a number at all, so these columns used
    // to arrive as categorical -- which for a file of values all different means
    // they are taken for identifiers and dropped. Detection now resolves the tie
    // towards the decimal mark, which is what such a file means far more often.
    EXPECT_EQ(detected.get_number_format().decimal_separator, ',');
    EXPECT_EQ(detected.get_variables()[0].type, VariableType::Numeric);
    EXPECT_EQ(detected.get_variables()[1].type, VariableType::Numeric);

    TabularDataset forced;
    forced.set_data_path(temp_csv_file_path);
    forced.set_separator(Dataset::Separator::Semicolon);
    forced.set_has_header(true);
    forced.set_display(false);
    forced.set_number_format({',', '.'});

    ASSERT_NO_THROW(forced.read_csv());

    EXPECT_EQ(forced.get_number_format().decimal_separator, ',');
    ASSERT_EQ(forced.get_variables_number(), 3);
    EXPECT_EQ(forced.get_variables()[0].type, VariableType::Numeric);
    EXPECT_EQ(forced.get_variables()[1].type, VariableType::Numeric);

    const MatrixR& data = forced.get_data();
    ASSERT_EQ(data.rows(), 8);
    EXPECT_NEAR(data(0, 0), 1.234f, 1e-5);
    EXPECT_NEAR(data(3, 1), 7.890f, 1e-5);

    remove(temp_csv_file_path.c_str());
}

TEST(TabularDataset, ReadCSV_RejectsNumericHeader)
{
    const string temp_csv_file_path = "temp_data_numeric_header.csv";
    create_temp_csv_file(temp_csv_file_path, "1,feature\n10,20\n");

    TabularDataset dataset;
    dataset.set_data_path(temp_csv_file_path);
    dataset.set_separator(Dataset::Separator::Comma);
    dataset.set_has_header(true);
    dataset.set_display(false);

    EXPECT_THROW(dataset.read_csv(), runtime_error);

    remove(temp_csv_file_path.c_str());
}

TEST(TabularDataset, ReadCSV_SpaceSeparator)
{
    const string temp_csv_file_path = "temp_data_space_sep.csv";
    const string csv_content =
        "var1 var2 target\n"
        "100 200 1\n"
        "150 250 0\n";

    create_temp_csv_file(temp_csv_file_path, csv_content);

    TabularDataset dataset;
    dataset.set_data_path(temp_csv_file_path);
    dataset.set_separator(Dataset::Separator::Space);
    dataset.set_has_header(true);
    dataset.set_display(false);

    ASSERT_NO_THROW(dataset.read_csv());

    EXPECT_EQ(dataset.get_samples_number(), 2);
    EXPECT_EQ(dataset.get_variables_number(), 3);

    const auto& raw_vars = dataset.get_variables();
    EXPECT_EQ(raw_vars[0].name, "var1");
    EXPECT_EQ(raw_vars[1].name, "var2");
    EXPECT_EQ(raw_vars[2].name, "target");
    EXPECT_EQ(raw_vars[2].type, VariableType::Binary);

    const MatrixR& data = dataset.get_data();
    Index v1_idx = dataset.get_variable_index(0);
    Index v2_idx = dataset.get_variable_index(1);
    Index t_idx = dataset.get_variable_index(2);

    EXPECT_NEAR(data(0, v1_idx), 100.0, 1e-9);
    EXPECT_NEAR(data(0, v2_idx), 200.0, 1e-9);
    EXPECT_NEAR(data(0, t_idx), 1.0, 1e-9);
    EXPECT_NEAR(data(1, v1_idx), 150.0, 1e-9);
    EXPECT_NEAR(data(1, v2_idx), 250.0, 1e-9);
    EXPECT_NEAR(data(1, t_idx), 0.0, 1e-9);

    remove(temp_csv_file_path.c_str());
}

TEST(TabularDataset, ReadCSV_WithSampleIDs)
{
    const string temp_csv_file_path = "temp_data_sample_ids.csv";
    const string csv_content =
        "ID,feature1,feature2\n"
        "sampleA,10,20\n"
        "sampleB,15,25\n";

    create_temp_csv_file(temp_csv_file_path, csv_content);

    TabularDataset dataset;
    dataset.set_data_path(temp_csv_file_path);
    dataset.set_separator(Dataset::Separator::Comma);
    dataset.set_has_header(true);
    dataset.set_has_ids(true);
    dataset.set_display(false);

    ASSERT_NO_THROW(dataset.read_csv());

    EXPECT_EQ(dataset.get_samples_number(), 2);
    EXPECT_EQ(dataset.get_variables_number(), 2);

    const auto& raw_vars = dataset.get_variables();
    ASSERT_EQ(raw_vars.size(), 2);
    EXPECT_EQ(raw_vars[0].name, "feature1");
    EXPECT_EQ(raw_vars[1].name, "feature2");

    const MatrixR& data = dataset.get_data();
    Index f1_idx = dataset.get_variable_index(0);
    Index f2_idx = dataset.get_variable_index(1);

    EXPECT_NEAR(data(0, f1_idx), 10.0, 1e-9);
    EXPECT_NEAR(data(0, f2_idx), 20.0, 1e-9);
    EXPECT_NEAR(data(1, f1_idx), 15.0, 1e-9);
    EXPECT_NEAR(data(1, f2_idx), 25.0, 1e-9);

    remove(temp_csv_file_path.c_str());
}

TEST(TabularDataset, ReadCSV_EmptyLinesAndWhitespaceSkipped)
{
    const string temp_csv_file_path = "temp_data_emptylines.csv";
    const string csv_content =
        "h1,h2\n"
        "\n"
        "  \t  \n"
        "1,10\n"
        "\n"
        "2,20\n";
    create_temp_csv_file(temp_csv_file_path, csv_content);

    TabularDataset dataset;
    dataset.set_data_path(temp_csv_file_path);
    dataset.set_separator(opennn::Dataset::Separator::Comma);
    dataset.set_has_header(true);
    dataset.set_display(false);

    ASSERT_NO_THROW(dataset.read_csv());

    EXPECT_EQ(dataset.get_samples_number(), 2);
    const MatrixR& data = dataset.get_data();
    Index h1_idx = dataset.get_variable_index(0);
    Index h2_idx = dataset.get_variable_index(1);
    EXPECT_NEAR(data(0, h1_idx), 1.0, 1e-9);
    EXPECT_NEAR(data(0, h2_idx), 10.0, 1e-9);
    EXPECT_NEAR(data(1, h1_idx), 2.0, 1e-9);
    EXPECT_NEAR(data(1, h2_idx), 20.0, 1e-9);

    remove(temp_csv_file_path.c_str());
}

TEST(TabularDataset, InputTargetVariableCorrelations)
{
    MatrixR data;
    TabularDataset dataset(3, {3}, {1});

    data.resize(3, 4);

    data << type(1), type(1), type(-1), type(1),
        type(2), type(2), type(-2), type(2),
        type(-1), type(-1), type(1), type(-1);

    dataset.set_data(data);
    dataset.set_display(false);
    dataset.set_sample_roles("Training");
    vector<Index> input_features_indices(3);
    input_features_indices[0] = Index(0);
    input_features_indices[1] = Index(1);
    input_features_indices[2] = Index(2);

    vector<Index> target_features_indices(1);
    target_features_indices[0] = Index(3);

    dataset.set_variable_indices(input_features_indices, target_features_indices);

    Tensor<Correlation, 2> input_target_raw_variable_correlations = dataset.calculate_input_target_variable_pearson_correlations();

    EXPECT_EQ(input_target_raw_variable_correlations(0, 0).coefficient, 1.0);

    EXPECT_EQ(input_target_raw_variable_correlations(1,0).coefficient, 1.0);
    EXPECT_EQ(input_target_raw_variable_correlations(2, 0).coefficient, -1.0);

    data.resize(3, 4);
    data << type(1), type(2), type(4), type(1),
        type(2), type(3), type(9), type(2),
        type(3), type(1), type(10), type(2);

    dataset.set_data(data);

    input_features_indices = { 0, 1 };
    target_features_indices.resize(2);
    target_features_indices = { 2, 3 };

    dataset.set_variable_indices(input_features_indices, target_features_indices);

    input_target_raw_variable_correlations = dataset.calculate_input_target_variable_pearson_correlations();

    EXPECT_EQ(input_target_raw_variable_correlations.dimension(0), 2);
    EXPECT_EQ(input_target_raw_variable_correlations.dimension(1), 2);

    for(Index i = 0; i < input_target_raw_variable_correlations.dimension(0); ++i)
        for(Index j = 0; j < input_target_raw_variable_correlations.dimension(1); ++j)
            EXPECT_TRUE(-1 < input_target_raw_variable_correlations(i, j).coefficient
                        && input_target_raw_variable_correlations(i, j).coefficient < 1);

    data << type(0), type(0), type(1), type(0),
        type(1), type(0), type(0), type(1),
        type(1), type(0), type(0), type(1);

    dataset.set_data(data);

    input_features_indices.resize(3);
    input_features_indices = {0, 1, 2};

    target_features_indices = {3};

    dataset.set_variable_indices(input_features_indices, target_features_indices);

    input_target_raw_variable_correlations = dataset.calculate_input_target_variable_pearson_correlations();

    EXPECT_EQ(input_target_raw_variable_correlations(0,0).coefficient, 1);
    EXPECT_EQ(input_target_raw_variable_correlations(0,0).form, Correlation::Form::Identity);

    EXPECT_TRUE(isnan(input_target_raw_variable_correlations(1,0).coefficient));
    EXPECT_EQ(input_target_raw_variable_correlations(1,0).form, Correlation::Form::Identity);

    EXPECT_EQ(input_target_raw_variable_correlations(2,0).coefficient, -1);
    EXPECT_EQ(input_target_raw_variable_correlations(2,0).form, Correlation::Form::Identity);

    data << type(0), type(0), type(0), type(0),
        type(1), type(1), type(1), type(1),
        type(1), type(1), type(1), type(1);

    dataset.set_data(data);

    input_features_indices.resize(3);
    input_features_indices = {0, 1, 2};

    target_features_indices = {3};

    dataset.set_variable_indices(input_features_indices, target_features_indices);

    input_target_raw_variable_correlations = dataset.calculate_input_target_variable_pearson_correlations();

    for(Index i = 0; i < input_target_raw_variable_correlations.size(); i++)
    {
        EXPECT_EQ(input_target_raw_variable_correlations(i).coefficient, 1);
        EXPECT_EQ(input_target_raw_variable_correlations(i).form, Correlation::Form::Identity);
    }
}

TEST(TabularDataset, InputSelectionCapabilitiesWorkThroughDatasetContract)
{
    TabularDataset tabular(3, {2}, {1});
    MatrixR data(3, 3);
    data << 1.0f, 3.0f, 1.0f,
            2.0f, 2.0f, 2.0f,
            3.0f, 1.0f, 3.0f;
    tabular.set_data(data);
    tabular.set_sample_roles(SampleRole::Training);
    tabular.set_variable_scalers("MinimumMaximum");
    tabular.set_display(false);

    const Dataset& dataset = tabular;
    const MatrixR correlations = dataset.calculate_input_target_correlation_values();
    const FeatureScaling scaling =
        dataset.calculate_used_feature_scaling(VariableRole::Input);

    ASSERT_EQ(correlations.rows(), 2);
    ASSERT_EQ(correlations.cols(), 1);
    EXPECT_NEAR(correlations(0, 0), 1.0f, EPSILON);
    EXPECT_NEAR(correlations(1, 0), -1.0f, EPSILON);

    ASSERT_EQ(scaling.descriptives.size(), 2);
    EXPECT_EQ(scaling.scalers,
              vector<ScalerMethod>({ScalerMethod::MinimumMaximum,
                                    ScalerMethod::MinimumMaximum}));
    EXPECT_FLOAT_EQ(scaling.descriptives[0].minimum, 1.0f);
    EXPECT_FLOAT_EQ(scaling.descriptives[0].maximum, 3.0f);
}

TEST(TabularDataset, InputVariableCorrelations)
{
    MatrixR data;
    TabularDataset dataset(3, { 3 }, { 1 });
    data.resize(3, 4);

    data << type(1), type(1), type(-1), type(1),
            type(2), type(2), type(-2), type(2),
            type(3), type(3), type(-3), type(3);

    dataset.set_data(data);
    dataset.set_display(false);

    vector<Index> input_features_indices(3);
    input_features_indices[0] = Index(0);
    input_features_indices[1] = Index(1);
    input_features_indices[2] = Index(2);

    vector<Index> target_features_indices(1);
    target_features_indices[0] = Index(3);

    dataset.set_variable_indices(input_features_indices, target_features_indices);

    Tensor<Correlation, 2> input_correlations = dataset.calculate_input_variable_pearson_correlations();

    EXPECT_EQ(input_correlations(0,0).coefficient, 1);
    EXPECT_EQ(input_correlations(0,1).coefficient, 1);
    EXPECT_EQ(input_correlations(0,2).coefficient, -1);

    EXPECT_EQ(input_correlations(1,0).coefficient, 1);
    EXPECT_EQ(input_correlations(1,1).coefficient, 1);
    EXPECT_EQ(input_correlations(1,2).coefficient, -1);

    EXPECT_EQ(input_correlations(2,0).coefficient, -1);
    EXPECT_EQ(input_correlations(2,1).coefficient, -1);
    EXPECT_EQ(input_correlations(2,2).coefficient, 1);

    data.resize(3, 4);
    data << type(1), type(2), type(4), type(1),
            type(2), type(3), type(9), type(2),
            type(3), type(1), type(10), type(2);

    dataset.set_data(data);

    input_features_indices = {0, 1};

    target_features_indices = {2,3};

    dataset.set_variable_indices(input_features_indices, target_features_indices);

    input_correlations = dataset.calculate_input_variable_pearson_correlations();

    for(Index i = 0; i <  dataset.get_variables_number("Input"); i++)
    {
        EXPECT_EQ(input_correlations(i,i).coefficient, 1);

        for(Index j = 0; j < i; j++)
        {
            const type coefficient = input_correlations(i,j).coefficient;

            EXPECT_TRUE(coefficient > type(-1) && coefficient < type(1));
        }
    }

    data.resize(3, 4);
    data << type(0), type(0), type(1), type(1),
            type(1), type(0), type(0), type(2),
            type(1), type(0), type(0), type(2);

    dataset.set_data(data);

    input_features_indices.resize(3);
    input_features_indices = {0, 1, 2};

    target_features_indices = {3};

    dataset.set_variable_indices(input_features_indices, target_features_indices);

    input_correlations = dataset.calculate_input_variable_pearson_correlations();

    EXPECT_EQ(input_correlations(0,0).coefficient, 1);
    EXPECT_EQ(input_correlations(0,0).form, Correlation::Form::Identity);

    EXPECT_TRUE(isnan(input_correlations(1,0).coefficient));

    EXPECT_EQ(input_correlations(1,0).form, Correlation::Form::Identity);

    EXPECT_TRUE(isnan(input_correlations(1,1).coefficient));
    EXPECT_EQ(input_correlations(1,1).form, Correlation::Form::Identity);

    EXPECT_EQ(input_correlations(2,0).coefficient, -1);
    EXPECT_EQ(input_correlations(2,0).form, Correlation::Form::Identity);

    EXPECT_TRUE(isnan(input_correlations(2,1).coefficient));
    EXPECT_EQ(input_correlations(2,1).form, Correlation::Form::Identity);

    EXPECT_EQ(input_correlations(2,2).coefficient, 1);
    EXPECT_EQ(input_correlations(2,2).form, Correlation::Form::Identity);

    data << type(1), type(0), type(1), type(1),
            type(0), type(1), type(1), type(1),
            type(1), type(1), type(0), type(0);

    dataset.set_data(data);

    input_features_indices.resize(3);
    input_features_indices = {0, 1, 2};

    target_features_indices = {3};

    dataset.set_variable_indices(input_features_indices, target_features_indices);

    input_correlations = dataset.calculate_input_variable_pearson_correlations();

    EXPECT_EQ(input_correlations(0,0).coefficient, 1);
    EXPECT_EQ(input_correlations(0,0).form, Correlation::Form::Identity);

    EXPECT_TRUE(input_correlations(0,1).coefficient < 0 && input_correlations(0,1).coefficient > -1);
    EXPECT_EQ(input_correlations(0,1).form, Correlation::Form::Identity);

    EXPECT_TRUE(input_correlations(0,2).coefficient < 0 && input_correlations(0,2).coefficient > -1);
    EXPECT_EQ(input_correlations(0,2).form, Correlation::Form::Identity);

    EXPECT_TRUE(input_correlations(1,0).coefficient < 0 && input_correlations(1,0).coefficient > -1);
    EXPECT_EQ(input_correlations(1,0).form, Correlation::Form::Identity);

    EXPECT_EQ(input_correlations(1,1).coefficient, 1);
    EXPECT_EQ(input_correlations(1,1).form, Correlation::Form::Identity);

    EXPECT_EQ(input_correlations(1,2).coefficient, -0.5);
    EXPECT_EQ(input_correlations(1,2).form, Correlation::Form::Identity);

    EXPECT_TRUE(input_correlations(2,0).coefficient < 0 && input_correlations(2,0).coefficient > -1);
    EXPECT_EQ(input_correlations(2,0).form, Correlation::Form::Identity);

    EXPECT_EQ(input_correlations(2,1).coefficient, -0.5);
    EXPECT_EQ(input_correlations(2,1).form, Correlation::Form::Identity);

    EXPECT_EQ(input_correlations(2,2).coefficient, 1);
    EXPECT_EQ(input_correlations(2,2).form, Correlation::Form::Identity);
}

TEST(TabularDataset, UnuseUncorrelatedVariables)
{
    MatrixR data;
    data.resize(4, 4);

    data << type(1), type(1), type(0), type(2),
            type(2), type(0), type(0), type(4),
            type(3), type(0), type(0), type(6),
            type(4), type(1), type(0), type(8);

    TabularDataset dataset(4, { 3 }, { 1 });
    dataset.set_variable_names({ "A", "B", "C", "T" });
    dataset.set_data(data);

    const vector<Index> input_indices = { 0, 1, 2 };
    const vector<Index> target_indices = { 3 };

    dataset.set_variable_indices(input_indices, target_indices);

    type min_correlation = 0.25;
    vector<string> unused = dataset.unuse_uncorrelated_variables(min_correlation);

    ASSERT_EQ(unused.size(), 2);

    sort(unused.begin(), unused.end());
    EXPECT_EQ(unused[0], "B");
    EXPECT_EQ(unused[1], "C");

    const auto& raw_vars = dataset.get_variables();
    EXPECT_EQ(raw_vars[0].role, VariableRole::Input);
    EXPECT_EQ(raw_vars[1].role, VariableRole::None);
    EXPECT_EQ(raw_vars[2].role, VariableRole::None);
    EXPECT_EQ(raw_vars[3].role, VariableRole::Target);
}

TEST(TabularDataset, TargetDistributionBinaryCountsUnusedSamples)
{
    TabularDataset dataset(4, { 2 }, { 1 });

    MatrixR data(4, 3);
    data << type(1), type(2), type(0),
            type(3), type(4), type(1),
            type(5), type(6), type(0),
            type(7), type(8), type(1);
    dataset.set_data(data);

    dataset.set_sample_roles("Training");
    dataset.set_sample_role(0, "None");
    dataset.set_sample_role(1, "None");

    const VectorI distribution = dataset.calculate_target_distribution();

    ASSERT_EQ(distribution.size(), 2);
    EXPECT_EQ(distribution(0), 2);
    EXPECT_EQ(distribution(1), 2);
}

TEST(TabularDataset, TargetDistributionThresholdsAndMissingTargets)
{
    // A single target splits at 0.5 inclusive; missing targets are not counted.
    TabularDataset binary(5, { 1 }, { 1 });

    MatrixR binary_data(5, 2);
    binary_data << type(0), type(0.5),
                   type(1), type(0.49),
                   type(2), type(NAN),
                   type(3), type(0.9),
                   type(4), type(0);
    binary.set_data(binary_data);

    const VectorI binary_distribution = binary.calculate_target_distribution();

    ASSERT_EQ(binary_distribution.size(), 2);
    EXPECT_EQ(binary_distribution(0), 2);
    EXPECT_EQ(binary_distribution(1), 2);

    // One-hot targets use the same inclusive 0.5 threshold; missing values do not count.
    TabularDataset one_hot(4, { 1 }, { 3 });

    MatrixR one_hot_data(4, 4);
    one_hot_data << type(0), type(1),   type(0),    type(0),
                    type(1), type(0.5), type(0.49), type(0),
                    type(2), type(NAN), type(0),    type(1),
                    type(3), type(0),   type(0.7),  type(0.3);
    one_hot.set_data(one_hot_data);

    const VectorI one_hot_distribution = one_hot.calculate_target_distribution();

    ASSERT_EQ(one_hot_distribution.size(), 3);
    EXPECT_EQ(one_hot_distribution(0), 2);
    EXPECT_EQ(one_hot_distribution(1), 1);
    EXPECT_EQ(one_hot_distribution(2), 1);
}

TEST(TabularDataset, MissingValuesUnuseMarksRowsUnused)
{
    TabularDataset dataset(3, { 2 }, { 1 });

    MatrixR data(3, 3);
    data << type(1),   type(2), type(0),
            type(NAN), type(5), type(1),
            type(3),   type(4), type(1);
    dataset.set_data(data);
    dataset.set_sample_roles("Training");

    EXPECT_EQ(dataset.count_nan(), 1);

    dataset.set_missing_values_method(TabularDataset::MissingValuesMethod::Unuse);
    dataset.scrub_missing_values();

    EXPECT_EQ(dataset.get_used_samples_number(), 2);
    EXPECT_EQ(dataset.get_sample_roles()[1], SampleRole::None);

    EXPECT_EQ(dataset.get_missing_values_number(), 1);
}

TEST(TabularDataset, BinaryFileStorageStreamsCsvToCache)
{
    const filesystem::path csv_path =
        filesystem::temp_directory_path() / "opennn_test_binary_storage.csv";
    const filesystem::path cache_path =
        csv_path.parent_path() / ".cache" / "opennn_test_binary_storage.bin";

    create_temp_csv_file(csv_path.string(),
                         "a,b,target\n"
                         "1,10,0\n"
                         "2,20,1\n"
                         "3,30,0\n"
                         "4,40,1\n");

    {
        TabularDataset dataset;

        dataset.set_storage_mode(Dataset::StorageMode::BinaryFile);
        dataset.set_data_path(csv_path);
        dataset.set_separator(Dataset::Separator::Comma);
        dataset.set_has_header(true);
        dataset.set_has_ids(false);
        dataset.set_display(false);

        ASSERT_NO_THROW(dataset.read_csv());

        EXPECT_EQ(dataset.get_storage_mode(), Dataset::StorageMode::BinaryFile);
        EXPECT_EQ(dataset.get_samples_number(), 4);
        EXPECT_EQ(dataset.get_data().size(), 0);

        ASSERT_TRUE(filesystem::exists(cache_path));
        EXPECT_EQ(filesystem::file_size(cache_path), 4 * 3 * sizeof(float));

        EXPECT_EQ(dataset.get_variable_type(2), VariableType::Binary);

        dataset.set_variable_indices({0, 1}, {2});
        MatrixR expected(4, 2);
        expected << 1, 10, 2, 20, 3, 30, 4, 40;
        EXPECT_EQ(dataset.get_feature_data("Input"), expected);
        EXPECT_EQ(dataset.get_variable_data(1), expected.col(1));
        EXPECT_EQ(dataset.get_variable_data(0, {3, 1}), (VectorR(2) << 4, 2).finished());
        EXPECT_EQ(dataset.get_data_from_indices({2, 0}, {1, 0}), (MatrixR(2, 2) << 30, 3, 10, 1).finished());
        EXPECT_EQ(dataset.get_data().size(), 0);

        vector<float> inputs(4);
        dataset.fill_inputs({0, 2}, {0, 1}, inputs.data(), FillMode::Inference);

        EXPECT_NEAR(inputs[0], 1, EPSILON);
        EXPECT_NEAR(inputs[1], 10, EPSILON);
        EXPECT_NEAR(inputs[2], 3, EPSILON);
        EXPECT_NEAR(inputs[3], 30, EPSILON);

        vector<float> targets(4);
        dataset.fill_targets({0, 1, 2, 3}, {2}, targets.data(), FillMode::Inference);

        EXPECT_NEAR(targets[0], 0, EPSILON);
        EXPECT_NEAR(targets[1], 1, EPSILON);
        EXPECT_NEAR(targets[2], 0, EPSILON);
        EXPECT_NEAR(targets[3], 1, EPSILON);
    }

    filesystem::remove(csv_path);
    filesystem::remove(cache_path);
}

TEST(TabularDataset, RefittingTargetScalingKeepsTheFittedInputStatistics)
{
    const opennn_test::TempDir dir("scaling_roles");
    const auto csv = dir.path / "values.csv";
    create_temp_csv_file(csv.string(), "x;y\n0;1\n10;2\n20;3\n100;4\n");
    for (const auto storage : {Dataset::StorageMode::Matrix, Dataset::StorageMode::BinaryFile})
    {
        TabularDataset dataset;
        dataset.set_display(false);
        dataset.set_storage_mode(storage);
        dataset.set_binary_cache_path(dir.path / "values.bin");
        dataset.set_data_path(csv);
        dataset.set_separator(Dataset::Separator::Semicolon);
        dataset.set_has_header(true);
        dataset.read_csv();
        dataset.set_variable_indices({0}, {1});
        dataset.set_variable_scalers("MinimumMaximum");
        dataset.set_sample_roles(SampleRole::Training);
        dataset.set_sample_role(3, SampleRole::Validation);

        // Fitted on the training rows only: x in [0, 20], y in [1, 3].
        dataset.prepare_training_scaling(VariableRole::Input, FeatureScaling{}, 1);
        dataset.prepare_training_scaling(VariableRole::Target, FeatureScaling{}, 1);
        float value;
        dataset.fill_inputs({2}, {0}, &value, FillMode::Training);
        EXPECT_FLOAT_EQ(value, 1.0f);
        dataset.fill_targets({2}, {1}, &value, FillMode::Training);
        EXPECT_FLOAT_EQ(value, 1.0f);

        FeatureScaling unit_range;
        unit_range.min_range = 0.0f;
        dataset.prepare_training_scaling(VariableRole::Target, unit_range, 1);
        dataset.fill_inputs({2}, {0}, &value, FillMode::Training);
        EXPECT_FLOAT_EQ(value, 1.0f);
        dataset.fill_targets({1}, {1}, &value, FillMode::Training);
        EXPECT_FLOAT_EQ(value, 0.5f);
        dataset.fill_inputs({2}, {0}, &value, FillMode::Inference);
        EXPECT_FLOAT_EQ(value, 20.0f);
        EXPECT_FLOAT_EQ(dataset.get_data("Validation", "Input")(0, 0), 100.0f);

        // Both storage modes refit on every training row: x in [0, 100].
        dataset.clear_training_scaling();
        dataset.set_sample_roles(SampleRole::Training);
        dataset.prepare_training_scaling(VariableRole::Input, FeatureScaling{}, 1);
        dataset.fill_inputs({2}, {0}, &value, FillMode::Training);
        EXPECT_FLOAT_EQ(value, -0.6f);
    }
}

TEST(TabularDataset, ConcurrentBinaryFillsReadPreparedStatistics)
{
    const filesystem::path csv_path =
        filesystem::temp_directory_path() / "opennn_test_concurrent_binary_storage.csv";
    const filesystem::path cache_path =
        csv_path.parent_path() / ".cache" / "opennn_test_concurrent_binary_storage.bin";

    create_temp_csv_file(csv_path.string(),
                         "a,b,target\n"
                         "1,NA,0\n"
                         "3,5,1\n"
                         "5,7,0\n"
                         "7,9,1\n");

    {
        TabularDataset dataset;
        dataset.set_storage_mode(Dataset::StorageMode::BinaryFile);
        dataset.set_data_path(csv_path);
        dataset.set_separator(Dataset::Separator::Comma);
        dataset.set_has_header(true);
        dataset.set_display(false);
        dataset.read_csv();
        dataset.set_sample_role(3, SampleRole::None);

        const auto read_inputs = [&dataset]
        {
            vector<float> inputs(8);
            for (Index repetition = 0; repetition < 16; ++repetition)
                dataset.fill_inputs({0, 1, 2, 3}, {0, 1}, inputs.data(), FillMode::Inference);
            return inputs;
        };

        future<vector<float>> first = async(launch::async, read_inputs);
        future<vector<float>> second = async(launch::async, read_inputs);
        const vector<float> first_inputs = first.get();
        const vector<float> second_inputs = second.get();

        EXPECT_EQ(first_inputs, second_inputs);
        EXPECT_FLOAT_EQ(first_inputs[0], 1.0f);
        EXPECT_FLOAT_EQ(first_inputs[1], 6.0f);
        EXPECT_FLOAT_EQ(first_inputs[7], 9.0f);
    }

    error_code error;
    filesystem::remove(csv_path, error);
    filesystem::remove(cache_path, error);
}

namespace
{

void read_plant_csv(TabularDataset& dataset, const string& path)
{
    dataset.set_data_path(path);
    dataset.set_separator(Dataset::Separator::Comma);
    dataset.set_has_header(true);
    dataset.set_has_ids(false);
    dataset.set_missing_values_label("NA");
    dataset.set_display(false);
    dataset.read_csv();
    dataset.set_variable_roles(vector<string>{"Input", "Input", "Input", "Target"});
}

const string plant_csv =
    "temperature,mode,pressure,flow\n"
    "10,A,1.5,100\n"
    "20,B,2.5,200\n"
    "30,C,3.5,300\n"
    "40,A,4.5,400\n"
    "50,B,5.5,500\n"
    "60,C,6.5,600\n";

const vector<SampleRole> plant_roles = {SampleRole::Training, SampleRole::Testing,
                                        SampleRole::Training, SampleRole::Validation,
                                        SampleRole::Training, SampleRole::None};

void set_plant_roles(TabularDataset& dataset)
{
    for (Index i = 0; i < ssize(plant_roles); ++i)
        dataset.set_sample_role(i, plant_roles[size_t(i)]);
}

}

TEST(TabularDataset, AppendCsvAddsRowsAndKeepsExistingRoles)
{
    const string base_path = "temp_append_base.csv";
    const string batch_path = "temp_append_batch.csv";

    create_temp_csv_file(base_path, plant_csv);

    // Columns in another order, an extra column, a missing value and a category
    // the model has never seen.
    create_temp_csv_file(batch_path,
        "flow,pressure,extra,mode,temperature\n"
        "700,7.5,x,B,70\n"
        "800,NA,x,A,80\n"
        "900,9.5,x,D,90\n");

    TabularDataset dataset;
    read_plant_csv(dataset, base_path);
    set_plant_roles(dataset);

    const Index columns = dataset.get_data().cols();
    const MatrixR before = dataset.get_data();

    EXPECT_EQ(dataset.append_csv(batch_path), 3);

    ASSERT_EQ(dataset.get_samples_number(), 9);
    EXPECT_EQ(dataset.get_missing_values_number(), 1);
    EXPECT_EQ(dataset.get_data().cols(), columns);
    EXPECT_TRUE(dataset.get_data().topRows(6).isApprox(before, 0.0f));

    const vector<SampleRole>& roles = dataset.get_sample_roles();
    for (Index i = 0; i < 6; ++i)
        EXPECT_EQ(roles[size_t(i)], plant_roles[size_t(i)]) << "sample " << i;

    EXPECT_EQ(roles[6], SampleRole::Training);
    EXPECT_EQ(roles[7], SampleRole::None);
    EXPECT_EQ(roles[8], SampleRole::None);

    const vector<Index> temperature = dataset.get_feature_indices(Index(0));
    const vector<Index> mode = dataset.get_feature_indices(Index(1));
    const vector<Index> flow = dataset.get_feature_indices(Index(3));

    EXPECT_FLOAT_EQ(dataset.get_data()(6, temperature[0]), 70.0f);
    EXPECT_FLOAT_EQ(dataset.get_data()(6, flow[0]), 700.0f);
    ASSERT_EQ(mode.size(), 3u);
    EXPECT_FLOAT_EQ(dataset.get_data()(6, mode[0]), 0.0f);
    EXPECT_FLOAT_EQ(dataset.get_data()(6, mode[1]), 1.0f);
    EXPECT_FLOAT_EQ(dataset.get_data()(6, mode[2]), 0.0f);

    remove(base_path.c_str());
    remove(batch_path.c_str());
}

TEST(TabularDataset, AppendCsvVerifiesTheRowsOfAGrownFile)
{
    const string base_path = "temp_append_grown_base.csv";
    const string grown_path = "temp_append_grown.csv";
    const string rewritten_path = "temp_append_rewritten.csv";

    const string base = plant_csv + "70,A,NA,700\n";
    create_temp_csv_file(base_path, base);
    create_temp_csv_file(grown_path, base + "80,B,NA,NA\n");

    string rewritten = base;
    rewritten.replace(rewritten.find("4.5"), 3, "4.6");
    create_temp_csv_file(rewritten_path, rewritten);

    TabularDataset dataset;
    read_plant_csv(dataset, base_path);
    set_plant_roles(dataset);

    EXPECT_THROW(dataset.append_csv(rewritten_path, 7), runtime_error);
    EXPECT_EQ(dataset.get_samples_number(), 7);
    EXPECT_EQ(dataset.get_missing_values_number(), 1);

    EXPECT_EQ(dataset.append_csv(grown_path, 7), 1);
    EXPECT_EQ(dataset.get_samples_number(), 8);
    EXPECT_EQ(dataset.get_missing_values_number(), 3);
    EXPECT_EQ(dataset.get_sample_roles()[1], SampleRole::Testing);
    EXPECT_FLOAT_EQ(dataset.get_data()(7, dataset.get_feature_indices(Index(0))[0]), 80.0f);

    // Nothing new: the file holds only the rows already loaded.
    EXPECT_EQ(dataset.append_csv(grown_path, 8), 0);
    EXPECT_EQ(dataset.get_samples_number(), 8);
    EXPECT_EQ(dataset.get_missing_values_number(), 3);

    remove(base_path.c_str());
    remove(grown_path.c_str());
    remove(rewritten_path.c_str());
}

TEST(TabularDataset, AppendCsvRejectsAFileWithoutAVariable)
{
    const string base_path = "temp_append_missing_base.csv";
    const string batch_path = "temp_append_missing_batch.csv";

    create_temp_csv_file(base_path, plant_csv);
    create_temp_csv_file(batch_path, "temperature,mode,flow\n" "70,A,700\n");

    TabularDataset dataset;
    read_plant_csv(dataset, base_path);

    EXPECT_THROW(dataset.append_csv(batch_path), runtime_error);
    EXPECT_EQ(dataset.get_samples_number(), 6);

    remove(base_path.c_str());
    remove(batch_path.c_str());
}

TEST(TabularDataset, TrainingScalingCanKeepTheRequestedDescriptives)
{
    TabularDataset dataset(3, {1}, {1});
    MatrixR raw(3, 2);
    raw << 10.0f, 100.0f,
           20.0f, 200.0f,
           30.0f, 300.0f;
    dataset.set_data(raw);
    dataset.set_sample_roles(SampleRole::Training);
    dataset.set_variable_scalers("MinimumMaximum");

    FeatureScaling requested;
    requested.descriptives = {Descriptives(0.0f, 40.0f, 20.0f, 10.0f)};
    requested.scalers = {ScalerMethod::MinimumMaximum};
    requested.keep_descriptives = true;

    const FeatureScaling kept = dataset.prepare_training_scaling(VariableRole::Input, requested, 1);

    ASSERT_EQ(kept.size(), 1);
    EXPECT_FLOAT_EQ(kept.descriptives[0].minimum, 0.0f);
    EXPECT_FLOAT_EQ(kept.descriptives[0].maximum, 40.0f);

    std::array<float, 3> inputs{};
    dataset.fill_inputs({0, 1, 2}, {0}, inputs.data(), FillMode::Training);
    EXPECT_NEAR(inputs[0], -0.5f, EPSILON);
    EXPECT_NEAR(inputs[1],  0.0f, EPSILON);
    EXPECT_NEAR(inputs[2],  0.5f, EPSILON);

    requested.keep_descriptives = false;
    const FeatureScaling refitted = dataset.prepare_training_scaling(VariableRole::Input, requested, 1);
    EXPECT_FLOAT_EQ(refitted.descriptives[0].minimum, 10.0f);
    EXPECT_FLOAT_EQ(refitted.descriptives[0].maximum, 30.0f);
}

// Per-batch training scaling must give what scale_value gives, for every scaler, in any column order.
TEST(TabularDataset, TrainingScalingMatchesScaleValueForEveryScaler)
{
    TabularDataset dataset(4, {6}, {1});
    MatrixR raw(4, 7);
    raw << 1.0f,  10.0f,  0.5f,   1.0f, 3.0f, -7.0f, 0.0f,
           2.0f,  -5.0f,  1.5f,  10.0f, 3.0f,  0.0f, 1.0f,
           4.0f,   3.0f, -2.0f, 100.0f, 3.0f,  2.5f, 0.0f,
           8.0f,   7.0f,  3.0f,   0.5f, 3.0f,  9.0f, 1.0f;
    dataset.set_data(raw);
    dataset.set_sample_roles(SampleRole::Training);
    dataset.set_variable_scalers(vector<string>{"MeanStandardDeviation", "MinimumMaximum", "StandardDeviation",
                                                "Logarithm", "MinimumMaximum", "None", "None"});

    const FeatureScaling fitted = dataset.prepare_training_scaling(VariableRole::Input, {}, 6);
    ASSERT_EQ(fitted.size(), 6);

    for (const vector<Index>& columns : {vector<Index>{0, 1, 2, 3, 4, 5}, vector<Index>{4, 3, 0}})
    {
        vector<float> inputs(4 * columns.size());
        dataset.fill_inputs({0, 1, 2, 3}, columns, inputs.data(), FillMode::Training);

        for (Index sample = 0; sample < 4; ++sample)
            for (size_t j = 0; j < columns.size(); ++j)
            {
                const size_t column = size_t(columns[j]);
                EXPECT_FLOAT_EQ(inputs[size_t(sample) * columns.size() + j],
                                scale_value(fitted.scalers[column], fitted.descriptives[column],
                                            raw(sample, Index(column)), fitted.min_range, fitted.max_range))
                    << "sample " << sample << ", column " << column;
            }
    }

    EXPECT_TRUE(dataset.get_data().isApprox(raw, 0.0f));
}

// A column the user unused cannot make a sample incomplete.
TEST(TabularDataset, MissingValuesInUnusedColumnsAreIgnored)
{
    TabularDataset dataset(4, {2}, {1});
    MatrixR data(4, 3);
    data << 1.0f, QUIET_NAN, 0.0f,
            2.0f, QUIET_NAN, 1.0f,
            3.0f, QUIET_NAN, 0.0f,
            4.0f, QUIET_NAN, 1.0f;
    dataset.set_data(data);
    dataset.set_variable_roles(vector<string>{"Input", "None", "Target"});
    dataset.set_sample_roles("Training");

    EXPECT_FALSE(dataset.has_nan());

    dataset.set_missing_values_method(TabularDataset::MissingValuesMethod::Unuse);
    dataset.scrub_missing_values();

    EXPECT_EQ(dataset.get_used_samples_number(), 4);
}

// Mean and median fill missing inputs with the statistic of the used rows; a missing target unuses its row.
TEST(TabularDataset, MeanAndMedianImputeInputsAndUnuseMissingTargets)
{
    MatrixR data(4, 2);
    data << 1.0f, 0.0f,
            QUIET_NAN,  1.0f,
            2.0f, QUIET_NAN,
            9.0f, 1.0f;

    using enum TabularDataset::MissingValuesMethod;
    for (const auto& [method, expected] : {pair{Mean, 4.0f}, pair{Median, 2.0f}})
    {
        TabularDataset dataset(4, {1}, {1});
        dataset.set_data(data);
        dataset.set_sample_roles("Training");
        dataset.set_missing_values_method(method);
        dataset.scrub_missing_values();

        EXPECT_FLOAT_EQ(dataset.get_data()(1, 0), expected);
        EXPECT_TRUE(isnan(dataset.get_data()(2, 1)));
        EXPECT_EQ(dataset.get_sample_roles()[2], SampleRole::None);
        EXPECT_EQ(dataset.get_used_samples_number(), 3);
    }
}
