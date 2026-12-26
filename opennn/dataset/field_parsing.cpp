// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/dataset/field_parsing.h"
#include "opennn/core/string_utilities.h"

#include <array>
#include <cctype>
#include <chrono>

namespace opennn
{

CsvFile CsvFile::load(const filesystem::path& path)
{
    throw_if(path.empty(), "Data path is empty.\n");

    CsvFile result;
    string_view content = result.reader.open_view(path);

    constexpr string_view bom = "\xEF\xBB\xBF";
    if (content.starts_with(bom)) content.remove_prefix(bom.size());
    result.has_quotes = content.find('"') != string_view::npos;

    result.lines.reserve(ranges::count(content, '\n') + 1);

    size_t line_start = 0;

    while (line_start < content.size())
    {
        size_t line_end = content.find('\n', line_start);
        if (line_end == string_view::npos) line_end = content.size();

        string_view line = content.substr(line_start, line_end - line_start);
        line_start = line_end + 1;

        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        if (trim_view(line).empty()) continue;

        result.lines.push_back(line);
    }

    return result;
}

const vector<string> positive_words =
    {"1", "yes", "positive", "+", "true", "good", "si", "s\xC3\xAD", "S\xC3\xAD"};

const vector<string> negative_words =
    {"0", "no", "negative", "-", "false", "bad", "not", "No"};

// The second category of a binary variable is the one coded 1. Byte order put
// "good" before "poor" and "Yes" before "no", and coding by the word lists then
// gave both values the same code; a positive word goes second, a negative one
// first. Pairs the lists say nothing of, such as {"Female", "Male"}, keep it.
void order_binary_categories(vector<string>& categories)
{
    if (categories.size() == 2
        && (contains(positive_words, categories[0]) || contains(negative_words, categories[1])))
        swap(categories[0], categories[1]);
}

constexpr size_t maximum_number_length = 64;

static bool has_digit_groups(const string_view integer_part, const char group_separator)
{
    if (integer_part.empty()) return false;

    size_t group_start = 0;

    for (bool first_group = true; ; first_group = false)
    {
        const size_t separator = integer_part.find(group_separator, group_start);

        const size_t group_end = separator == string_view::npos
                               ? integer_part.size()
                               : separator;

        const size_t group_size = group_end - group_start;

        if (first_group ? (group_size < 1 || group_size > 3) : group_size != 3)
            return false;

        for (size_t i = group_start; i < group_end; ++i)
            if (!isdigit(static_cast<unsigned char>(integer_part[i])))
                return false;

        if (separator == string_view::npos) return true;

        group_start = separator + 1;
    }
}

template <typename T>
static bool parse_real_value(string_view text, T& value, const NumberFormat& format)
{
    text = trim_view(text);

    // Read as written: "12.5%" is 12.5, and "+1.5", which from_chars refuses,
    // is 1.5.
    if (text.ends_with('%'))
        text = trim_view(text.substr(0, text.size() - 1));

    if (text.size() > 1 && text.front() == '+'
        && (isdigit(static_cast<unsigned char>(text[1])) || text[1] == '.'))
        text.remove_prefix(1);

    if (text.empty()) return false;

    const bool has_groups = format.group_separator != '\0'
                         && format.group_separator != format.decimal_separator
                         && text.find(format.group_separator) != string_view::npos;

    const bool has_foreign_mark = format.decimal_separator != '.'
                               && text.find(format.decimal_separator) != string_view::npos;

    if (!has_groups && !has_foreign_mark)
        return try_parse_number(text, value);

    if (text.size() > maximum_number_length) return false;

    const size_t decimal_mark = text.find(format.decimal_separator);

    if (has_groups
        && decimal_mark != string_view::npos
        && text.find(format.group_separator, decimal_mark) != string_view::npos)
        return false;

    if (has_groups)
    {
        const size_t sign_length = text.front() == '+' || text.front() == '-' ? 1 : 0;

        const size_t integer_end = decimal_mark == string_view::npos
                                 ? text.size()
                                 : decimal_mark;

        if (integer_end < sign_length
            || !has_digit_groups(text.substr(sign_length, integer_end - sign_length),
                                 format.group_separator))
            return false;
    }

    char buffer[maximum_number_length];
    size_t length = 0;

    for (const char character : text)
    {
        if (has_groups && character == format.group_separator) continue;

        buffer[length++] = character == format.decimal_separator
                         ? '.'
                         : character;
    }

    return try_parse_number(string_view(buffer, length), value);
}

bool parse_real(const string_view text, float& value, const NumberFormat& format)
{
    return parse_real_value(text, value, format);
}

bool parse_real(const string_view text, double& value, const NumberFormat& format)
{
    return parse_real_value(text, value, format);
}

bool is_numeric_string(const string_view text, const NumberFormat& format)
{
    double value = 0.0;
    return parse_real(text, value, format);
}

void vote_number_format(string_view text, NumberFormatVotes& votes)
{
    if (text.ends_with('%')) text.remove_suffix(1);

    if (text.empty() || text.size() > maximum_number_length) return;

    size_t digits = 0;
    size_t commas = 0;
    size_t points = 0;

    size_t last_comma = 0;
    size_t last_point = 0;

    for (size_t position = 0; position < text.size(); ++position)
    {
        const char character = text[position];

        if (isdigit(static_cast<unsigned char>(character)))
            ++digits;
        else if (character == ',')
            ++commas, last_comma = position;
        else if (character == '.')
            ++points, last_point = position;
        else if (position > 0 || (character != '+' && character != '-'))
            return;
    }

    if (digits == 0 || commas + points == 0) return;

    // A single separator with exactly three digits after it is the one shape
    // that reads both ways: "9,465" is nine point four six five in a European
    // file and nine thousand four hundred and sixty-five where the comma groups
    // thousands. It is only really ambiguous when what precedes the mark could
    // be a group as well, that is, one to three digits: "12345,678" cannot be
    // grouped and is a decimal whatever the file does elsewhere.
    const auto could_be_a_group = [&](const size_t mark)
    {
        if(text.size() - mark - 1 != 3) return false;

        const size_t leading =
            mark - size_t(text[0] == '+' || text[0] == '-' ? 1 : 0);

        return leading >= 1 && leading <= 3;
    };

    // Several marks of one kind group thousands only when the groups say so: a
    // dotted date such as "15.03.2024" is no number, and voting for it read the
    // three decimals of the file's numbers as thousands.
    const string_view digits_and_marks =
        text.front() == '+' || text.front() == '-' ? text.substr(1) : text;

    if (commas > 0 && points > 0)
    {
        if (last_comma > last_point && commas == 1)
            ++votes.comma_decimal, ++votes.point_group;
        else if (last_point > last_comma && points == 1)
            ++votes.point_decimal, ++votes.comma_group;
    }
    else if (commas > 1)
    {
        if (has_digit_groups(digits_and_marks, ',')) ++votes.comma_group;
    }
    else if (points > 1)
    {
        if (has_digit_groups(digits_and_marks, '.')) ++votes.point_group;
    }
    else if (commas == 1)
    {
        if(could_be_a_group(last_comma)) ++votes.comma_ambiguous;
        else                             ++votes.comma_decimal;
    }
    else if (points == 1)
    {
        if(could_be_a_group(last_point)) ++votes.point_ambiguous;
        else                             ++votes.point_decimal;
    }
}

NumberFormat decide_number_format(const NumberFormatVotes& votes)
{
    if (votes.point_decimal == 0 && (votes.comma_decimal > 0 || votes.point_group > 0))
        return {',', '.'};

    if (votes.comma_decimal == 0 && votes.comma_group > 0)
        return {'.', ','};

    // Nothing in the file settles it and the only numbers seen are of the shape
    // that reads both ways. Both readings keep those columns numeric; leaving
    // the format undecided does not, because the default rejects the comma, the
    // column is then taken for text, and a column of values all different is
    // taken for identifiers and dropped from the data set. So the cost of not
    // choosing is the whole column, while the cost of choosing wrongly is a
    // scale factor the user can see in the statistics -- and the engine says
    // which format it read the file with. A file whose every number is a
    // four-digit integer written with thousands separators is far rarer than a
    // European file with three decimals, so read the comma as a decimal mark.
    if (votes.point_decimal == 0 && votes.comma_decimal == 0
        && votes.point_group == 0 && votes.comma_group == 0
        && votes.comma_ambiguous > 0 && votes.point_ambiguous == 0)
        return {',', '.'};

    return {};
}

string number_format_name(const char separator)
{
    return separator == ','  ? "Comma"
         : separator == '.'  ? "Point"
         : separator == '\0' ? "None"
                             : string(1, separator);
}

char number_format_separator(const string& name, const string_view context)
{
    if (name == "Comma") return ',';
    if (name == "Point") return '.';
    if (name == "None")  return '\0';

    throw runtime_error(format("{}: unknown number separator \"{}\".", context, name));
}

enum class Meridiem {None, Am, Pm};

struct ParsedDateTime
{
    std::array<int, 4> date{};
    std::array<int, 4> time{};
    size_t date_count = 0;
    size_t time_count = 0;
    int year_index = -1;
    Meridiem meridiem = Meridiem::None;
};

static size_t parse_fields(string_view text,
                           string_view separators,
                           std::array<int, 4>& values,
                           int* year_index = nullptr)
{
    if (year_index) *year_index = -1;

    size_t count = 0;
    const char* current = text.data();
    const char* const text_end = current + text.size();

    while (current < text_end)
    {
        if (count == values.size()
            || !isdigit(static_cast<unsigned char>(*current)))
            return 0;

        const auto [field_end, error] = from_chars(current, text_end, values[count]);
        if (error != errc{}) return 0;

        if (year_index && *year_index < 0 && field_end - current == 4)
            *year_index = int(count);

        ++count;
        if (field_end == text_end) break;
        if (separators.find(*field_end) == string_view::npos) return 0;
        current = field_end + 1;
    }

    return count;
}

static optional<ParsedDateTime> parse_date_time(string_view text)
{
    text = trim_view(text);
    if (text.empty()) return nullopt;

    ParsedDateTime parsed;

    if (text.ends_with(" AM"))
        parsed.meridiem = Meridiem::Am;
    else if (text.ends_with(" PM"))
        parsed.meridiem = Meridiem::Pm;

    if (parsed.meridiem != Meridiem::None)
        text.remove_suffix(3);

    // ISO 8601: "2020-01-15T13:45:30Z". The zone mark is read as the file's own
    // time, as every other value is.
    if (text.size() > 1 && text.back() == 'Z'
        && isdigit(static_cast<unsigned char>(text[text.size() - 2])))
        text.remove_suffix(1);

    const size_t space = text.find_first_of(" T");
    if (space == string_view::npos)
    {
        if (text.find(':') != string_view::npos)
        {
            parsed.time_count = parse_fields(text, ":", parsed.time);
            if (parsed.time_count != 3) return nullopt;
        }
        else
        {
            parsed.date_count = parse_fields(text, "-/.", parsed.date, &parsed.year_index);
            if (parsed.date_count < 2 || parsed.date_count > 3) return nullopt;
        }

        return parsed;
    }

    parsed.date_count =
        parse_fields(text.substr(0, space), "-/.", parsed.date, &parsed.year_index);
    if (parsed.date_count < 2 || parsed.date_count > 3)
        return nullopt;

    parsed.time_count = parse_fields(text.substr(space + 1), ":.", parsed.time);
    if (parsed.time_count < 2 || parsed.time_count > 4)
        return nullopt;

    return parsed;
}

bool is_date_time_string(string_view text)
{
    if (is_numeric_string(text)) return false;

    const optional<ParsedDateTime> parsed = parse_date_time(text);
    if (!parsed) return false;

    // The shapes parse_timestamp reads, and only those: a time of day, a date
    // whose four-digit year comes first, or a full date whose year comes last.
    // "15/01/20" and "1.2.3" have no year to anchor them and stay text; typed
    // as dates, every row of the file failed to load.
    return parsed->date_count == 0
        || parsed->year_index == 0
        || (parsed->date_count == 3 && parsed->year_index == 2);
}

DateFormat detect_date_format(string_view text)
{
    const optional<ParsedDateTime> parsed = parse_date_time(text);
    if (!parsed || parsed->date_count != 3) return Auto;
    if (parsed->year_index == 0) return Ymd;
    if (parsed->date[0] > 12) return Dmy;
    if (parsed->date[1] > 12) return Mdy;
    return Auto;
}

// Seconds of a calendar date and time counted as if it were UTC. Fields out of
// range carry over, as mktime carries them.
static long long civil_seconds(const tm& time)
{
    const chrono::year_month year_and_month =
        chrono::year_month{chrono::year{time.tm_year + 1900}, chrono::January}
        + chrono::months{time.tm_mon};

    const chrono::sys_days date =
        chrono::sys_days{year_and_month / 1} + chrono::days{time.tm_mday - 1};

    return date.time_since_epoch().count() * 86400LL
         + time.tm_hour * 3600LL + time.tm_min * 60LL + time.tm_sec;
}

// The zone's offset from UTC, as it stood in the winter of 1970.
static long long zone_offset()
{
    static const long long offset = []
    {
        tm day{};
        day.tm_year = 70;
        day.tm_mday = 2;
        day.tm_isdst = -1;

        const long long civil = civil_seconds(day);
        const time_t local = mktime(&day);

        return local == -1 ? 0LL : civil - local;
    }();

    return offset;
}

// mktime, with its failure told apart from the one instant it returns -1 for.
// MSVC's mktime refuses every date before 1970, which glibc reads: such a date,
// a birth date for instance, is counted on the calendar less the zone's offset.
static optional<time_t> local_timestamp(tm time)
{
    const tm requested = time;
    const time_t result = mktime(&time);

    if (result != -1) return result;

    tm next_second = requested;
    ++next_second.tm_sec;
    if (mktime(&next_second) == 0) return result;

    if (requested.tm_year >= 70) return nullopt;

    return time_t(civil_seconds(requested) - zone_offset());
}

optional<time_t> parse_timestamp(string_view text, Index gmt, DateFormat format)
{
    const optional<ParsedDateTime> parsed = parse_date_time(text);
    if (!parsed) return nullopt;

    tm time_components{};
    time_components.tm_isdst = -1;   // mktime finds whether summer time applies

    if (parsed->date_count == 0)
    {
        // A time of day alone falls on 2 January 1970: a day every time zone
        // can count from the epoch, which 1 January is not east of Greenwich,
        // and near enough to it that a float keeps the seconds.
        time_components.tm_year = 70;
        time_components.tm_mday = 2;
    }
    else if (parsed->year_index == 0)
    {
        // A year written first is followed by the month whatever the column's
        // format, which only orders the day and month of dates written year last.
        time_components.tm_year = parsed->date[0] - 1900;
        time_components.tm_mon = parsed->date[1] - 1;
        time_components.tm_mday = parsed->date_count == 3 ? parsed->date[2] : 1;
    }
    else
    {
        if (parsed->date_count != 3 || parsed->year_index != 2)
            return nullopt;

        const bool month_first = format == Mdy
            || (format != Dmy && parsed->date[0] <= 12 && parsed->date[1] > 12);
        time_components.tm_mday = month_first ? parsed->date[1] : parsed->date[0];
        time_components.tm_mon = (month_first ? parsed->date[0] : parsed->date[1]) - 1;
        time_components.tm_year = parsed->date[2] - 1900;
    }

    if (parsed->time_count > 0)
    {
        int hour = parsed->time[0];
        if (parsed->meridiem == Meridiem::Pm && hour < 12) hour += 12;
        if (parsed->meridiem == Meridiem::Am && hour == 12) hour = 0;

        time_components.tm_hour = hour - int(gmt);
        time_components.tm_min = parsed->time[1];
        time_components.tm_sec = parsed->time_count >= 3 ? parsed->time[2] : 0;
    }

    return local_timestamp(time_components);
}

time_t date_to_timestamp(string_view text, Index gmt, DateFormat format)
{
    return parse_timestamp(text, gmt, format).value_or(-1);
}

}
