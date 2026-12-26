// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"

#include <array>

#include "tests/common/test_helpers.h"

#include "opennn/dataset/field_parsing.h"

using namespace opennn;
using opennn_test::write_text_file;

TEST(FieldParsingTest, IsNumericStringBasic)
{
    EXPECT_TRUE(is_numeric_string("0"));
    EXPECT_TRUE(is_numeric_string("123"));
    EXPECT_TRUE(is_numeric_string("-42"));
    EXPECT_TRUE(is_numeric_string("3.14159"));
    EXPECT_TRUE(is_numeric_string("1e9"));
    EXPECT_TRUE(is_numeric_string("-2.5e-3"));
}

TEST(FieldParsingTest, IsNumericStringNonNumeric)
{
    EXPECT_FALSE(is_numeric_string(""));
    EXPECT_FALSE(is_numeric_string("abc"));
    EXPECT_FALSE(is_numeric_string("12abc"));
    EXPECT_FALSE(is_numeric_string("1.2.3"));
    EXPECT_FALSE(is_numeric_string("nan_text"));
}

TEST(FieldParsingTest, IsNumericStringPercent)
{
    EXPECT_TRUE(is_numeric_string("50%"));
    EXPECT_TRUE(is_numeric_string("12.5%"));
    EXPECT_FALSE(is_numeric_string("%"));
    EXPECT_FALSE(is_numeric_string("5%5"));
}

TEST(FieldParsingTest, ParseRealDefaultFormat)
{
    float value = 0.0f;

    EXPECT_TRUE(parse_real("3.14159", value));
    EXPECT_NEAR(value, 3.14159f, 1e-5f);

    EXPECT_TRUE(parse_real("-2.5e-3", value));
    EXPECT_NEAR(value, -0.0025f, 1e-9f);

    EXPECT_FALSE(parse_real("24,44", value));
    EXPECT_FALSE(parse_real("", value));
}

// The column a '%' typed numeric used to parse to NaN in every row, and a
// leading '+' made signed values text.
TEST(FieldParsingTest, ParseRealReadsPercentAndPlusAsWritten)
{
    float value = 0.0f;

    EXPECT_TRUE(parse_real("50%", value));
    EXPECT_FLOAT_EQ(value, 50.0f);

    EXPECT_TRUE(parse_real(" 12.5 % ", value));
    EXPECT_FLOAT_EQ(value, 12.5f);

    EXPECT_TRUE(parse_real("+5", value));
    EXPECT_FLOAT_EQ(value, 5.0f);

    EXPECT_TRUE(parse_real("+.5", value));
    EXPECT_FLOAT_EQ(value, 0.5f);

    EXPECT_TRUE(parse_real("+1,5", value, {',', '.'}));
    EXPECT_FLOAT_EQ(value, 1.5f);

    EXPECT_FALSE(parse_real("+", value));
    EXPECT_FALSE(parse_real("+-5", value));
    EXPECT_FALSE(parse_real("%", value));

    EXPECT_TRUE(is_numeric_string("+1.5"));
}

TEST(FieldParsingTest, ParseRealDecimalComma)
{
    const NumberFormat european{',', '.'};

    float value = 0.0f;

    EXPECT_TRUE(parse_real("24,44", value, european));
    EXPECT_NEAR(value, 24.44f, 1e-4f);

    EXPECT_TRUE(parse_real("-0,5", value, european));
    EXPECT_NEAR(value, -0.5f, 1e-6f);

    EXPECT_TRUE(parse_real("1.234,56", value, european));
    EXPECT_NEAR(value, 1234.56f, 1e-2f);

    EXPECT_TRUE(parse_real("1.234.567,89", value, european));
    EXPECT_NEAR(value, 1234567.89f, 1.0f);

    EXPECT_TRUE(parse_real("81", value, european));
    EXPECT_NEAR(value, 81.0f, 1e-6f);

    EXPECT_FALSE(parse_real("1.23,4", value, european));
    EXPECT_FALSE(parse_real("1.2345,6", value, european));
    EXPECT_FALSE(parse_real("1,234.5", value, european));
    EXPECT_FALSE(parse_real("24,4,4", value, european));
}

TEST(FieldParsingTest, ParseRealThousandsComma)
{
    const NumberFormat grouped{'.', ','};

    float value = 0.0f;

    EXPECT_TRUE(parse_real("1,234.56", value, grouped));
    EXPECT_NEAR(value, 1234.56f, 1e-2f);

    EXPECT_TRUE(parse_real("1,234,567", value, grouped));
    EXPECT_NEAR(value, 1234567.0f, 1.0f);

    EXPECT_TRUE(parse_real("12.5", value, grouped));
    EXPECT_NEAR(value, 12.5f, 1e-6f);

    EXPECT_FALSE(parse_real("1,23.4", value, grouped));
}

TEST(FieldParsingTest, IsNumericStringHonoursNumberFormat)
{
    const NumberFormat european{',', '.'};

    EXPECT_FALSE(is_numeric_string("24,44"));
    EXPECT_TRUE(is_numeric_string("24,44", european));
    EXPECT_TRUE(is_numeric_string("24,4%", european));
    EXPECT_TRUE(is_numeric_string("1.699", european));
    EXPECT_FALSE(is_numeric_string("abc", european));
}

TEST(FieldParsingTest, DetectNumberFormat)
{
    const auto detect = [](const vector<string>& fields)
    {
        NumberFormatVotes votes;
        for (const string& field : fields) vote_number_format(field, votes);
        return decide_number_format(votes);
    };

    const NumberFormat european = detect({"Female", "24,443011", "1,699998", "81,66995", "no"});
    EXPECT_EQ(european.decimal_separator, ',');
    EXPECT_EQ(european.group_separator, '.');

    EXPECT_TRUE(detect({"Female", "24.443011", "1.699998", "81.66995"}).is_default());
    EXPECT_TRUE(detect({"a", "1", "2", "3"}).is_default());
    EXPECT_TRUE(detect({}).is_default());
    EXPECT_TRUE(detect({"1.5", "2.5"}).is_default());
    EXPECT_TRUE(detect({"2020-01-15", "12:30:45"}).is_default());
    EXPECT_TRUE(detect({"24,44", "3.14"}).is_default());

    // "1,234" reads both ways. Nothing else in the file settles it, and leaving
    // it undecided is not neutral: the default format rejects the comma, so the
    // column is taken for text and, with every value different, for identifiers
    // -- and dropped. Read it as a decimal mark, which is what such a file means
    // far more often than a column of grouped four-digit integers.
    const NumberFormat ambiguous = detect({"1,234", "5,678"});
    EXPECT_EQ(ambiguous.decimal_separator, ',');
    EXPECT_EQ(ambiguous.group_separator, '.');

    // Only ambiguous while the leading part could be a group of its own.
    EXPECT_EQ(detect({"12345,678"}).decimal_separator, ',');

    // One token that does settle it is enough; the ambiguous ones follow.
    EXPECT_EQ(detect({"1,234", "56,7"}).decimal_separator, ',');

    // Both shapes present and neither decisive: still undecided.
    EXPECT_TRUE(detect({"1,234", "5.678"}).is_default());

    // The same shape with a point needs no rule of its own: the default format
    // already reads it as a decimal mark.
    EXPECT_TRUE(detect({"1.234", "5.678"}).is_default());

    EXPECT_EQ(detect({"1.234.567", "2.345.678"}).decimal_separator, ',');
    EXPECT_EQ(detect({"-1.234.567", "+2.345.678"}).decimal_separator, ',');
    EXPECT_EQ(detect({"1,234,567", "2,345,678"}).group_separator, ',');
    EXPECT_EQ(detect({"1,234.5", "9,876.5"}).group_separator, ',');

    // A dotted date is no grouped number: it read "0.125" as 125.
    EXPECT_TRUE(detect({"15.03.2024", "0.125", "1.500"}).is_default());
    EXPECT_TRUE(detect({"2024.03.15", "16.03.2024", "12.500"}).is_default());

    // A percent votes as the number it holds.
    EXPECT_EQ(detect({"12,5%", "7%"}).decimal_separator, ',');
}

TEST(FieldParsingTest, NumberFormatNames)
{
    EXPECT_EQ(number_format_name(','), "Comma");
    EXPECT_EQ(number_format_name('.'), "Point");
    EXPECT_EQ(number_format_name('\0'), "None");

    EXPECT_EQ(number_format_separator("Comma", "test"), ',');
    EXPECT_EQ(number_format_separator("Point", "test"), '.');
    EXPECT_EQ(number_format_separator("None", "test"), '\0');

    EXPECT_THROW(number_format_separator("Dot", "test"), runtime_error);
}

TEST(FieldParsingTest, IsDateTimeString)
{
    EXPECT_TRUE(is_date_time_string("2020-01-15"));
    EXPECT_TRUE(is_date_time_string("2020/01/15"));
    EXPECT_TRUE(is_date_time_string("2020-01-15 13:45:30"));
    EXPECT_TRUE(is_date_time_string("15/01/2020"));
    EXPECT_TRUE(is_date_time_string("13:45:30"));

    EXPECT_FALSE(is_date_time_string("not a date"));
    EXPECT_FALSE(is_date_time_string("123"));
    EXPECT_FALSE(is_date_time_string(""));
}

// A date the converter cannot read is no date: typed as one, every row of the
// file failed to load. Without a four-digit year a date and a version number
// cannot be told apart, so both stay text.
TEST(FieldParsingTest, DatesNeedAFourDigitYearFirstOrLast)
{
    for (const char* text : {"1.2.3", "10.0.1", "15/01/20", "01-15-24", "12-34-56", "15/2020/01"})
    {
        EXPECT_FALSE(is_date_time_string(text)) << text;
        EXPECT_FALSE(parse_timestamp(text).has_value()) << text;
    }

    for (const char* text : {"2020-01-15T13:45:30", "2020-01-15T13:45:30Z", "15.03.2024", "2020-01-15 13:45"})
    {
        EXPECT_TRUE(is_date_time_string(text)) << text;
        EXPECT_TRUE(parse_timestamp(text).has_value()) << text;
    }

    EXPECT_EQ(parse_timestamp("2020-01-15T13:45:30Z"), parse_timestamp("2020-01-15 13:45:30"));
}

// The format of a column orders the day and month of dates written year last,
// and nothing else: a time of day, or a year written first, read under any of
// them. One hint for the whole file used to make such columns unloadable.
TEST(FieldParsingTest, DateFormatOnlyOrdersYearLastDates)
{
    for (const DateFormat format : {Auto, Dmy, Mdy, Ymd})
    {
        EXPECT_EQ(parse_timestamp("2020-01-15", 0, format), parse_timestamp("2020-01-15", 0, Auto));
        EXPECT_TRUE(parse_timestamp("13:45:30", 0, format).has_value());
    }

    EXPECT_EQ(parse_timestamp("15/01/1990", 0, Ymd), parse_timestamp("15/01/1990", 0, Dmy));
    EXPECT_EQ(parse_timestamp("05/06/2020", 0, Dmy), parse_timestamp("2020-06-05", 0, Auto));
    EXPECT_EQ(parse_timestamp("05/06/2020", 0, Mdy), parse_timestamp("2020-05-06", 0, Auto));
}

// A time of day alone falls on 2 January 1970, local time: Windows could not
// count the day the parser used to give it, 31 December 1899, and a float
// keeps the seconds this close to the epoch.
TEST(FieldParsingTest, TimeOfDayFallsOnTheSecondOfJanuary1970)
{
    tm expected{};
    expected.tm_year = 70;
    expected.tm_mday = 2;
    expected.tm_hour = 13;
    expected.tm_min = 45;
    expected.tm_sec = 30;
    expected.tm_isdst = -1;

    EXPECT_EQ(date_to_timestamp("13:45:30"), mktime(&expected));
    EXPECT_EQ(date_to_timestamp("1:45:30 PM"), mktime(&expected));
}

// MSVC's mktime refuses dates before 1970, which glibc reads: a column of birth
// dates stopped the whole import on Windows.
TEST(FieldParsingTest, DatesBefore1970AreRead)
{
    const optional<time_t> before = parse_timestamp("1965-03-01");
    const optional<time_t> same_day_later = parse_timestamp("1965-03-01 12:00:00");
    const optional<time_t> after = parse_timestamp("1970-06-01");

    ASSERT_TRUE(before.has_value());
    ASSERT_TRUE(same_day_later.has_value());
    ASSERT_TRUE(after.has_value());

    EXPECT_LT(*before, 0);
    EXPECT_LT(*before, *after);
    EXPECT_EQ(*same_day_later - *before, 12 * 3600);
    EXPECT_EQ(parse_timestamp("01/03/1965", 0, Dmy), before);

    // The last second before the epoch is a valid instant somewhere, and -1
    // alone does not say the date failed.
    EXPECT_TRUE(parse_timestamp("1969-12-31 23:59:59").has_value());
}

TEST(FieldParsingTest, BinaryCategoriesPutThePositiveValueSecond)
{
    const auto ordered = [](vector<string> categories)
    {
        order_binary_categories(categories);
        return categories;
    };

    EXPECT_EQ(ordered({"good", "poor"}), (vector<string>{"poor", "good"}));
    EXPECT_EQ(ordered({"Yes", "no"}), (vector<string>{"no", "Yes"}));
    EXPECT_EQ(ordered({"maybe", "no"}), (vector<string>{"no", "maybe"}));
    EXPECT_EQ(ordered({"+", "-"}), (vector<string>{"-", "+"}));

    EXPECT_EQ(ordered({"no", "yes"}), (vector<string>{"no", "yes"}));
    EXPECT_EQ(ordered({"0", "1"}), (vector<string>{"0", "1"}));
    EXPECT_EQ(ordered({"bad", "good"}), (vector<string>{"bad", "good"}));
    EXPECT_EQ(ordered({"Female", "Male"}), (vector<string>{"Female", "Male"}));
}

TEST(FieldParsingTest, PaddedFieldsAreNumbers)
{
    float spaced_value = -1.0f;
    ASSERT_TRUE(parse_real(" 4.00 ", spaced_value));
    EXPECT_FLOAT_EQ(spaced_value, 4.0f);

    float control_padded_value = 0.0f;
    ASSERT_TRUE(parse_real("\t-0.75\r\n", control_padded_value));
    EXPECT_FLOAT_EQ(control_padded_value, -0.75f);

    EXPECT_FALSE(is_date_time_string("\t1e3 "));
    EXPECT_FALSE(is_date_time_string(" 4.00 "));

    for (const char* field : {"\t7\n", " 50% ", "50 %", "  -2.5e-3", "\r12.5% \n", " 4.00 "})
        EXPECT_TRUE(is_numeric_string(field)) << '[' << field << ']';

    for (const char* field : {"\t\n", " % ", "   ", " 4 2 "})
        EXPECT_FALSE(is_numeric_string(field)) << '[' << field << ']';
}

TEST(FieldParsingTest, TwoFieldDatesNeedALeadingYear)
{
    for (const char* year_first : {"1987-03", "2020-01", "2011/11"})
    {
        EXPECT_TRUE(is_date_time_string(year_first)) << year_first;
        EXPECT_NE(date_to_timestamp(year_first, 0, Auto), time_t(-1)) << year_first;
    }

    for (const char* other_order : {"12/05", "7-15", "03/2021", "1-2"})
    {
        EXPECT_FALSE(is_date_time_string(other_order)) << other_order;
        EXPECT_EQ(date_to_timestamp(other_order, 0, Auto), time_t(-1)) << other_order;
    }
}

// The local time read back is the one written, in summer as in winter: with tm_isdst
// left at 0, mktime read every summer time as winter time, an hour off.
TEST(FieldParsingTest, DateToTimestampRoundTrip)
{
    for (const int month : {1, 6})
    {
        const string text = "2020-0" + to_string(month) + "-15 12:30:45";
        const time_t timestamp = date_to_timestamp(text, 0, Ymd);

        ASSERT_NE(timestamp, time_t(-1)) << text;

        struct tm expected = {};
        expected.tm_year = 2020 - 1900;
        expected.tm_mon  = month - 1;
        expected.tm_mday = 15;
        expected.tm_hour = 12;
        expected.tm_min  = 30;
        expected.tm_sec  = 45;
        expected.tm_isdst = -1;

        EXPECT_EQ(timestamp, mktime(&expected)) << text;

        struct tm decoded = {};
#if defined(_WIN32)
        localtime_s(&decoded, &timestamp);
#else
        localtime_r(&timestamp, &decoded);
#endif

        EXPECT_EQ(decoded.tm_year + 1900, 2020) << text;
        EXPECT_EQ(decoded.tm_mon + 1, month) << text;
        EXPECT_EQ(decoded.tm_mday, 15) << text;
        EXPECT_EQ(decoded.tm_hour, 12) << text;
        EXPECT_EQ(decoded.tm_min, 30) << text;
        EXPECT_EQ(decoded.tm_sec, 45) << text;
    }
}

TEST(FieldParsingTest, DateToTimestampInvalid)
{
    EXPECT_EQ(date_to_timestamp("not a date", 0, Auto), time_t(-1));
}

TEST(FieldParsingTest, DateToTimestampMeridiem)
{
    const auto expected_timestamp = [](int hour)
    {
        struct tm expected = {};
        expected.tm_year = 2020 - 1900;
        expected.tm_mon = 6 - 1;
        expected.tm_mday = 15;
        expected.tm_hour = hour;
        expected.tm_isdst = -1;
        return mktime(&expected);
    };

    EXPECT_EQ(date_to_timestamp("2020-06-15 12:00 AM", 0, Ymd), expected_timestamp(0));
    EXPECT_EQ(date_to_timestamp("2020-06-15 12:00 PM", 0, Ymd), expected_timestamp(12));
    EXPECT_EQ(date_to_timestamp("2020-06-15 1:00 PM", 0, Ymd), expected_timestamp(13));
}

TEST(FieldParsingTest, CsvFileCommaSeparated)
{
    opennn_test::TempDir dir("opennn_csv_");
    const auto path = dir.path / "comma.csv";

    write_text_file(path, "a,b,c\n1,2,3\n4,5,6\n");

    const CsvFile result = CsvFile::load(path);

    ASSERT_EQ(result.lines.size(), size_t(3));
    EXPECT_EQ(string(result.lines[0]), "a,b,c");
    EXPECT_EQ(string(result.lines[1]), "1,2,3");
    EXPECT_EQ(string(result.lines[2]), "4,5,6");
}

TEST(FieldParsingTest, CsvFileEmptyFile)
{
    opennn_test::TempDir dir("opennn_csv_");
    const auto path = dir.path / "empty.csv";
    write_text_file(path, "");

    const CsvFile result = CsvFile::load(path);
    EXPECT_TRUE(result.lines.empty());
}

TEST(FieldParsingTest, CsvFileSkipsBlankLinesAndCarriageReturns)
{
    opennn_test::TempDir dir("opennn_csv_");
    const auto path = dir.path / "blanks.csv";

    write_text_file(path, "x,y\r\n\r\n1,2\r\n   \n3,4\r\n");

    const CsvFile result = CsvFile::load(path);

    ASSERT_EQ(result.lines.size(), size_t(3));
    EXPECT_EQ(string(result.lines[0]), "x,y");
    EXPECT_EQ(string(result.lines[1]), "1,2");
    EXPECT_EQ(string(result.lines[2]), "3,4");
}

TEST(FieldParsingTest, CsvFilePreservesQuotedFieldsForTokenizer)
{
    opennn_test::TempDir dir("opennn_csv_");
    const auto path = dir.path / "quoted.csv";

    write_text_file(path, "name,note\n\"hello, world\",ok\n\"a;b\",plain\n");

    const CsvFile result = CsvFile::load(path);

    ASSERT_EQ(result.lines.size(), size_t(3));
    EXPECT_EQ(string(result.lines[0]), "name,note");
    EXPECT_EQ(string(result.lines[1]), "\"hello, world\",ok");
    EXPECT_EQ(string(result.lines[2]), "\"a;b\",plain");
}

TEST(FieldParsingTest, CsvFileStripsBom)
{
    opennn_test::TempDir dir("opennn_csv_");
    const auto path = dir.path / "bom.csv";

    write_text_file(path, "\xEF\xBB\xBF" "h1,h2\n10,20\n");

    CsvFile result;
    {
        CsvFile source = CsvFile::load(path);
        result = std::move(source);
    }

    ASSERT_EQ(result.lines.size(), size_t(2));
    EXPECT_EQ(string(result.lines[0]), "h1,h2");
    EXPECT_EQ(string(result.lines[1]), "10,20");
}

#ifdef _WIN32
TEST(FieldParsingTest, CsvFileCanReadAFileOpenForEditing)
{
    opennn_test::TempDir dir("opennn_csv_");
    const auto path = dir.path / "shared.csv";
    fstream editor(path, ios::in | ios::out | ios::binary | ios::trunc);
    ASSERT_TRUE(editor.is_open());
    editor << "x,y\n1,2\n" << flush;
    auto csv = CsvFile::load(path);
    editor.seekp(0);
    editor << "a,b\n3,4\n" << flush;
    EXPECT_EQ(csv.lines, (vector<string_view>{"x,y", "1,2"}));
}
#endif

TEST(FieldParsingTest, CsvFilePreservesSemicolonLines)
{
    opennn_test::TempDir dir("opennn_csv_");
    const auto path = dir.path / "semicolon.csv";

    write_text_file(path, "a;b;c\n7;8;9\n");

    const CsvFile result = CsvFile::load(path);

    ASSERT_EQ(result.lines.size(), size_t(2));
    EXPECT_EQ(string(result.lines[0]), "a;b;c");
    EXPECT_EQ(string(result.lines[1]), "7;8;9");
}

TEST(FieldParsingTest, CsvFileEmptyPathThrows)
{
    EXPECT_THROW((void)CsvFile::load(filesystem::path()), runtime_error);
}
