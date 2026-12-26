// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"
#include "tests/common/test_helpers.h"

#include "opennn/core/json.h"
#include "opennn/dataset/field_parsing.h"
#include "opennn/dataset/tabular_dataset.h"

using namespace opennn;

// read_csv end to end, on the kinds of file users bring: each test is a few
// lines that a fix in field parsing or in the import was needed for.

namespace
{

struct CsvImport
{
    opennn_test::TempDir dir{"opennn_csv_import_"};
    TabularDataset dataset;

    void read(const string& content,
              const Dataset::Separator separator = Dataset::Separator::Comma,
              const bool has_ids = false)
    {
        const filesystem::path path = dir.path / "data.csv";
        opennn_test::write_text_file(path, content);

        dataset.set_data_path(path);
        dataset.set_separator(separator);
        dataset.set_has_header(true);
        dataset.set_has_ids(has_ids);
        dataset.set_missing_values_label("NA");
        dataset.set_display(false);
        dataset.read_csv();
    }

    float value(const Index row, const string& variable) const
    {
        return dataset.get_data()(row, dataset.get_feature_indices(dataset.get_variable_index(variable))[0]);
    }
};

float timestamp(const string& text, const DateFormat format = Auto)
{
    const optional<time_t> value = parse_timestamp(text, 0, format);
    EXPECT_TRUE(value.has_value()) << text;
    return value ? float(*value) : QUIET_NAN;
}

}

// A time column beside an ISO date column, and a day-first column beside an ISO
// one: the first decisive date of the file used to set one order for every
// column, and the others failed to load.
TEST(TabularCsvImport, EachDateColumnHasItsOwnOrder)
{
    CsvImport csv;

    ASSERT_NO_THROW(csv.read("date,time,y\n"
                             "2020-01-15,13:45:30,1\n"
                             "2020-01-16,08:00:00,0\n"
                             "2020-01-17,23:59:59,1\n"));

    EXPECT_EQ(csv.dataset.get_variable_type(csv.dataset.get_variable_index("time")), VariableType::DateTime);
    EXPECT_EQ(csv.value(0, "time"), timestamp("13:45:30"));
    EXPECT_EQ(csv.value(1, "date"), timestamp("2020-01-16"));

    ASSERT_NO_THROW(csv.read("created,birth,y\n"
                             "2020-01-15 10:00:00,15/01/1990,1\n"
                             "2020-01-16 11:00:00,20/02/1985,0\n"
                             "2020-01-17 12:00:00,03/04/1975,1\n"));

    EXPECT_EQ(csv.value(2, "birth"), timestamp("1975-04-03"));
    EXPECT_EQ(csv.value(0, "created"), timestamp("2020-01-15 10:00:00"));
}

TEST(TabularCsvImport, IsoDatesWithATAreDates)
{
    CsvImport csv;

    ASSERT_NO_THROW(csv.read("stamp,x\n"
                             "2020-01-15T13:45:30Z,1\n"
                             "2020-01-16T08:00:00,2\n"
                             "2020-01-17T09:30:00,3\n"));

    EXPECT_FALSE(csv.dataset.get_has_sample_ids());
    EXPECT_EQ(csv.dataset.get_variable_type(csv.dataset.get_variable_index("stamp")), VariableType::DateTime);
    EXPECT_EQ(csv.value(0, "stamp"), timestamp("2020-01-15 13:45:30"));
}

// Birth dates stopped the whole import on Windows.
TEST(TabularCsvImport, DatesBefore1970Load)
{
    CsvImport csv;

    ASSERT_NO_THROW(csv.read("birth,y\n"
                             "1965-03-01,1\n"
                             "1975-06-01,0\n"
                             "1980-01-01,1\n"));

    EXPECT_TRUE(isfinite(csv.value(0, "birth")));
    EXPECT_LT(csv.value(0, "birth"), csv.value(1, "birth"));
}

// Two-digit years and version numbers have no year to read them by: they used
// to be typed as dates and fail every row.
TEST(TabularCsvImport, ShortYearsAndVersionsAreText)
{
    CsvImport csv;

    ASSERT_NO_THROW(csv.read("version,y\n"
                             "1.2.3,1\n"
                             "1.2.3,0\n"
                             "2.0.1,1\n"
                             "15/01/20,0\n"));

    EXPECT_EQ(csv.dataset.get_variable_type(csv.dataset.get_variable_index("version")), VariableType::Categorical);
}

TEST(TabularCsvImport, PercentAndSignedValuesAreNumbers)
{
    CsvImport csv;

    ASSERT_NO_THROW(csv.read("rate,sign,y\n"
                             "12.5%,+1.5,1\n"
                             "7%,-0.5,0\n"
                             "3%,+2,1\n"));

    EXPECT_EQ(csv.dataset.get_variable_type(csv.dataset.get_variable_index("rate")), VariableType::Numeric);
    EXPECT_EQ(csv.dataset.get_variable_type(csv.dataset.get_variable_index("sign")), VariableType::Numeric);
    EXPECT_EQ(csv.dataset.get_missing_values_number(), 0);
    EXPECT_FLOAT_EQ(csv.value(0, "rate"), 12.5f);
    EXPECT_FLOAT_EQ(csv.value(0, "sign"), 1.5f);
    EXPECT_FLOAT_EQ(csv.value(1, "sign"), -0.5f);
}

// A float cannot hold 1e-50, and the value was imputed with the column mean.
TEST(TabularCsvImport, ValuesBelowFloatRangeAreZero)
{
    CsvImport csv;

    ASSERT_NO_THROW(csv.read("x,y\n"
                             "1e-50,1\n"
                             "2,0\n"
                             "3,1\n"));

    EXPECT_EQ(csv.value(0, "x"), 0.0f);
    EXPECT_EQ(csv.dataset.get_missing_values_number(), 0);
}

// Word pairs where one value is a list word and the other is not were coded
// with one code for both: a binary target without positives.
TEST(TabularCsvImport, BinaryWordPairsKeepTwoCodes)
{
    CsvImport csv;

    ASSERT_NO_THROW(csv.read("quality,answer,flag,y\n"
                             "good,Yes,no,0\n"
                             "poor,no,yes,1\n"
                             "good,no,no,0\n"
                             "poor,Yes,yes,1\n"));

    const vector<Variable>& variables = csv.dataset.get_variables();

    EXPECT_EQ(variables[0].categories, (vector<string>{"poor", "good"}));
    EXPECT_EQ(variables[1].categories, (vector<string>{"no", "Yes"}));
    EXPECT_EQ(variables[2].categories, (vector<string>{"no", "yes"}));

    EXPECT_EQ(csv.value(0, "quality"), 1.0f);
    EXPECT_EQ(csv.value(1, "quality"), 0.0f);
    EXPECT_EQ(csv.value(0, "answer"), 1.0f);
    EXPECT_EQ(csv.value(1, "answer"), 0.0f);
    EXPECT_EQ(csv.value(0, "flag"), 0.0f);
    EXPECT_EQ(csv.value(1, "flag"), 1.0f);
}

// Dotted dates voted for thousands grouping, and values with three decimals
// were read a thousand times too large.
TEST(TabularCsvImport, DottedDatesDoNotChangeTheNumberFormat)
{
    CsvImport csv;

    ASSERT_NO_THROW(csv.read("fecha;valor;y\n"
                             "15.03.2024;0.125;1\n"
                             "16.03.2024;12.500;0\n"
                             "17.03.2024;3.250;1\n",
                             Dataset::Separator::Semicolon));

    EXPECT_TRUE(csv.dataset.get_number_format().is_default());
    EXPECT_FLOAT_EQ(csv.value(0, "valor"), 0.125f);
}

// A comma in a text field of a semicolon or tab file is text: Excel quotes only
// the fields that hold the separator. A small file used to be refused.
TEST(TabularCsvImport, CommasInTextAreNotAWrongSeparator)
{
    CsvImport csv;

    EXPECT_NO_THROW(csv.read("address;rooms;y\n"
                             "Calle Mayor, 5;3;1\n"
                             "Gran Via 12;2;0\n"
                             "Calle Sol, 7;4;1\n"
                             "Plaza 1;3;0\n",
                             Dataset::Separator::Semicolon));
    EXPECT_EQ(csv.dataset.get_samples_number(), 4);

    EXPECT_NO_THROW(csv.read("name\tx\ty\n"
                             "Smith, John\t3\t1\n"
                             "Doe\t4\t0\n"
                             "Roe\t5\t1\n",
                             Dataset::Separator::Tab));
    EXPECT_EQ(csv.dataset.get_samples_number(), 3);

    EXPECT_NO_THROW(csv.read("value\n1.5\n2.5\n3.5\n"));
    EXPECT_EQ(csv.dataset.get_variables_number(), 1);

    // Semicolons on every line, the header included: the file is not
    // comma-separated.
    EXPECT_THROW(csv.read("a;b\n1,5;2,5\n2,5;3,5\n"), runtime_error);
}

// A row with one field too many has a separator inside a field: its values
// had moved one column on, silently.
TEST(TabularCsvImport, RowsWithExtraFieldsAreRejected)
{
    CsvImport csv;

    EXPECT_THROW(csv.read("a,b\n1,2\n3,4,5\n"), runtime_error);

    // Excel ends rows with separators.
    EXPECT_NO_THROW(csv.read("a,b\n1,2,\n3,4,\n"));
    EXPECT_EQ(csv.dataset.get_variables_number(), 2);

    // The last column is left out as an identifier; the file still has three.
    EXPECT_NO_THROW(csv.read("x,y,name\n1,0,alpha\n2,1,beta\n3,0,gamma\n"));
    EXPECT_EQ(csv.dataset.get_variables_number(), 2);
}

// Only text whose values are all different is taken for sample ids; numbers and
// dates never were, and no longer fill a set as long as the file to say so.
TEST(TabularCsvImport, SampleIdsAreDetectedOnlyInText)
{
    CsvImport csv;

    csv.read("name,x\nalpha,1\nbeta,2\ngamma,3\n");
    EXPECT_TRUE(csv.dataset.get_has_sample_ids());
    EXPECT_EQ(csv.dataset.get_sample_ids(), (vector<string>{"alpha", "beta", "gamma"}));

    csv.read("index,x\n1,5\n2,6\n3,7\n");
    EXPECT_FALSE(csv.dataset.get_has_sample_ids());

    csv.read("stamp,x\n2020-01-01 00:00:00,1\n2020-01-01 01:00:00,2\n2020-01-01 02:00:00,3\n");
    EXPECT_FALSE(csv.dataset.get_has_sample_ids());

    csv.read("name,x\nalpha,1\nbeta,2\nalpha,3\n");
    EXPECT_FALSE(csv.dataset.get_has_sample_ids());
}

// A month-first file whose first dates read both ways: append_csv used to read
// them day-first and refuse the very rows it had loaded.
TEST(TabularCsvImport, AppendKeepsTheDateOrderOfTheImport)
{
    CsvImport csv;

    const string base = "d,y\n"
                        "03/04/2024,1\n"
                        "03/15/2024,2\n";

    csv.read(base);
    EXPECT_EQ(csv.value(0, "d"), timestamp("2024-03-04"));

    const filesystem::path grown = csv.dir.path / "grown.csv";
    opennn_test::write_text_file(grown, base + "03/05/2024,3\n");

    ASSERT_EQ(csv.dataset.append_csv(grown, 2), 1);
    EXPECT_EQ(csv.value(2, "d"), timestamp("2024-03-05"));

    const filesystem::path other = csv.dir.path / "other.csv";
    opennn_test::write_text_file(other, "d,y\n03/06/2024,4\n");

    ASSERT_EQ(csv.dataset.append_csv(other), 1);
    EXPECT_EQ(csv.value(3, "d"), timestamp("2024-03-06"));
}

// Ids were saved joined with the separator: one holding it came back split, and
// every later sample showed the id of the next.
TEST(TabularCsvImport, SampleIdsSurviveSavingAndLoading)
{
    CsvImport csv;

    csv.read("id,x,y\n"
             "\"Doe, Jane\",1,0\n"
             "Roe,2,1\n"
             "Poe,3,0\n",
             Dataset::Separator::Comma, true);

    const vector<string> ids = {"Doe, Jane", "Roe", "Poe"};
    ASSERT_EQ(csv.dataset.get_sample_ids(), ids);

    Json document;
    csv.dataset.to_JSON(document);

    TabularDataset loaded;
    loaded.from_JSON(document);
    EXPECT_EQ(loaded.get_sample_ids(), ids);

    // As written before: the ids no longer match the samples and are dropped.
    Json legacy = document;
    legacy["Dataset"]["Samples"].set("SamplesId", Json("Doe, Jane,Roe,Poe"));
    TabularDataset from_legacy;
    from_legacy.from_JSON(legacy);
    EXPECT_EQ(from_legacy.get_sample_ids(), vector<string>(3));

    Json short_list = document;
    Json two = Json::make_array();
    two.push_back(Json("Roe"));
    two.push_back(Json("Poe"));
    short_list["Dataset"]["Samples"].set("SamplesId", two);
    TabularDataset mismatched;
    EXPECT_THROW(mismatched.from_JSON(short_list), runtime_error);
}
