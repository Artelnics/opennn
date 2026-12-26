// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/core/opennn_types.h"

#include <charconv>
#include <chrono>
#include <cctype>
#include <initializer_list>
#include <limits>
#include <type_traits>
#ifdef __APPLE__
#include <cstdlib>
#include <cerrno>
#include <cmath>
#include <type_traits>
#endif

namespace opennn
{

#ifdef __APPLE__

    template <typename T>
    inline from_chars_result from_chars(const char* first, const char* last, T& value)
    {
        if constexpr (is_floating_point_v<T>)
        {
            // strtof and strtod read up to a NUL, which [first, last) does not have to contain.

            const string buffer(first, last);
            const char* const begin = buffer.c_str();
            char* end = nullptr;

            errno = 0;

            if constexpr (is_same_v<T, float>)
                value = strtof(begin, &end);
            else
                value = static_cast<T>(strtod(begin, &end));

            // strtof also flags ERANGE for a subnormal it did represent; std::from_chars only
            // refuses a value that overflows to infinity or underflows all the way to zero.
            const bool out_of_range = errno == ERANGE && (value == T(0) || !isfinite(value));
            const ptrdiff_t consumed = end - begin;

            if (consumed == 0)
                return {first, errc::invalid_argument};

            return {first + consumed, out_of_range ? errc::result_out_of_range : errc{}};
        }
        else
            return std::from_chars(first, last, value);
    }
#endif

    struct TransparentStringHash
    {
        using is_transparent = void;

        size_t operator()(string_view value) const noexcept
        {
            return hash<string_view>{}(value);
        }
    };

    template <typename Value>
    using StringMap = unordered_map<string, Value, TransparentStringHash, equal_to<>>;

    vector<string> get_tokens(string_view, string_view);

    vector<string_view> get_token_views(string_view, char);
    void split_views(string_view, char, vector<string_view>&);

    vector<string_view> get_token_views_maybe_quoted(string_view line, char separator,
                                                     bool file_has_quotes, string& scratch);

    void get_token_views_maybe_quoted(string_view line, char separator, bool file_has_quotes,
                                      string& scratch, vector<string_view>& out);

    string_view first_token_maybe_quoted(string_view line, char separator,
                                         bool file_has_quotes, string& scratch);

    string_view trim_view(string_view);
    void ascii_lowercase_in_place(string&) noexcept;
    string ascii_lowercase(string_view);
    void append_utf8(string&, uint32_t);

    inline constexpr size_t utf8_sequence_length(unsigned char lead) noexcept
    {
        if ((lead & 0xE0) == 0xC0) return 2;
        if ((lead & 0xF0) == 0xE0) return 3;
        if ((lead & 0xF8) == 0xF0) return 4;
        return 1;
    }

    inline constexpr bool is_utf8_continuation(unsigned char byte) noexcept
    {
        return (byte & 0xC0) == 0x80;
    }

    // The codepoint at position, which moves past it. A malformed or truncated sequence
    // decodes as its first byte alone, read as Latin-1.
    optional<uint32_t> next_utf8_codepoint(string_view, size_t& position);

    vector<string> tokenize(const string&);

    vector<string_view> tokenize_views(string_view);

    vector<string> convert_string_vector(const vector<vector<string>>&, const string&);

    void replace_all_word_appearances(string&, const string&, const string&);

    string join_strings(span<const string>, string_view = " ");

    // True when the whole of text is one number in the C locale's grammar.
    template <typename T>
    bool try_parse_number(string_view text, T& value)
    {
        const char* const first = text.data();
        const char* const last = first + text.size();
        const auto [end, error] = from_chars(first, last, value);

        return error == errc{} && end == last;
    }

    template <typename T>
    T parse_number(string_view text, string_view context)
    {
        T value{};

        if (!try_parse_number(text, value))
            throw runtime_error(format("{}: invalid {} value \"{}\".", context,
                                       is_integral_v<T> ? "integer" : "numeric", text));

        return value;
    }

    template <typename T>
    vector<T> parse_number_list(string_view text, string_view context, char separator = ' ')
    {
        vector<T> values;
        size_t position = 0;

        const auto is_separator = [separator](char character)
        {
            return separator == ' '
                ? isspace(static_cast<unsigned char>(character)) != 0
                : character == separator;
        };

        while (position < text.size())
        {
            while (position < text.size() && is_separator(text[position])) ++position;
            if (position == text.size()) break;

            size_t end = position;
            while (end < text.size() && !is_separator(text[end])) ++end;

            const string_view token = trim_view(text.substr(position, end - position));
            if (!token.empty()) values.push_back(parse_number<T>(token, context));
            position = end;
        }

        return values;
    }

    float parse_float(string_view, string_view);

    void replace(string&, const string&, const string&);

    void display_progress_bar(Index, Index);

    // Seconds on the monotonic clock since start.
    float get_elapsed_time(chrono::steady_clock::time_point start);

    string get_time(float);

    string get_first_word(const string&);

    template <typename T>
    string vector_to_string(const vector<T>& values, const string& separator = " ")
    {
        ostringstream buffer;

        if constexpr (is_floating_point_v<T>)
            buffer.precision(numeric_limits<T>::max_digits10);

        for (size_t i = 0; i < values.size(); ++i)
        {
            buffer << values[i];
            if (i < values.size() - 1)
                buffer << separator;
        }

        return buffer.str();
    }

    inline string vector_to_string(const vector<string>& values, const string& separator = " ")
    {
        return join_strings(values, separator);
    }

    template <typename Derived>
    inline string vector_to_string(const Eigen::DenseBase<Derived>& values, const string& separator = " ")
    {
        ostringstream buffer;

        using Scalar = typename Derived::Scalar;
        if constexpr (is_floating_point_v<Scalar>)
            buffer.precision(numeric_limits<Scalar>::max_digits10);

        for (Index i = 0; i < values.size(); ++i) buffer << values(i) << separator;
        return buffer.str();
    }

    void string_to_vector(const string&, VectorR&);

    bool contains(const vector<string>&, string_view);
    bool contains(initializer_list<string_view>, string_view);
    bool starts_with_any(string_view, initializer_list<string_view>);
    bool env_flag_enabled(const char*, bool default_value = false) noexcept;
    long long env_int_or(const char*, long long default_value) noexcept;

}
