// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/core/opennn_types.h"
#include "opennn/core/io_utilities.h"

namespace opennn
{

class CsvFile
{
public:
    static CsvFile load(const filesystem::path&);

    vector<string_view> lines;
    bool has_quotes = false;

private:
    FileReader reader;
};

struct NumberFormat
{
    char decimal_separator = '.';
    char group_separator = '\0';

    bool is_default() const
    {
        return decimal_separator == '.' && group_separator == '\0';
    }
};

struct NumberFormatVotes
{
    Index point_decimal = 0;
    Index comma_decimal = 0;
    Index point_group = 0;
    Index comma_group = 0;

    // Tokens that read both ways, such as "9,465": three digits after a single
    // separator, and a leading part short enough to be a group of its own. They
    // decide nothing on their own, and are only consulted when no other token
    // in the file settles the format.
    Index point_ambiguous = 0;
    Index comma_ambiguous = 0;
};

void vote_number_format(string_view, NumberFormatVotes&);
NumberFormat decide_number_format(const NumberFormatVotes&);

string number_format_name(char);
char number_format_separator(const string&, string_view);

bool parse_real(string_view, float&, const NumberFormat& = {});
bool parse_real(string_view, double&, const NumberFormat& = {});

bool is_numeric_string(string_view, const NumberFormat& = {});
bool is_date_time_string(string_view);

extern const vector<string> positive_words;
extern const vector<string> negative_words;

void order_binary_categories(vector<string>&);

enum DateFormat {Auto, Dmy, Mdy, Ymd};

DateFormat detect_date_format(string_view);
optional<time_t> parse_timestamp(string_view, Index = 0, DateFormat format = Auto);
time_t date_to_timestamp(string_view, Index = 0, DateFormat format = Auto);

}
