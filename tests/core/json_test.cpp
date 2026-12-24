// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"

#include "opennn/core/json.h"

namespace opennn
{

TEST(JsonTest, InPlaceWritesPreserveMemberOrderAndRepeatedNames)
{
    Json root;
    root.append_object("layer").set("index", 1);
    root.append_member("layer", Json::make_array()).push_back(Json::make_object()).set("index", 2);
    root.set("empty", Json::make_array());

    const std::string expected = R"({"layer":{"index":1},"layer":[{"index":2}],"empty":[]})";
    EXPECT_EQ(root.dump(0), expected);
    EXPECT_EQ(Json::parse(expected).dump(0), expected);
    root.set("layer", 3);
    EXPECT_EQ(root.dump(0), R"({"layer":3,"layer":[{"index":2}],"empty":[]})");
}

TEST(JsonTest, FieldReadersUseDefaultsOnlyForAbsentFields)
{
    const Json root = Json::parse(R"({"count":7,"count":9,"empty":null})");
    EXPECT_EQ(read_json_index(&root, "count"), 7);
    EXPECT_EQ(read_json_index(&root, "count", -1), 7);
    EXPECT_EQ(read_json_index(&root, "missing"), 0);
    EXPECT_EQ(read_json_index(&root, "missing", -1), -1);
    EXPECT_EQ(read_json_index(&root, "empty", -1), 0);
    EXPECT_TRUE(read_json_bool(nullptr, "flag", true));
    EXPECT_FALSE(read_json_bool(&root, "empty", true));
    EXPECT_FLOAT_EQ(read_json_float(nullptr, "ratio"), 0.0f);
    EXPECT_EQ(read_json_string(&root, "missing", "unknown"), "unknown");
    EXPECT_EQ(read_json_string(&root, "empty", "unknown"), "");
}

TEST(JsonTest, AcceptsStrictNumbers)
{
    for (const std::string_view text : {"0", "-0", "12", "-12.5", "1e3", "1E-3"})
        EXPECT_NO_THROW(Json::parse(text));
}

TEST(JsonTest, RequiresMatchingContainerDelimitersAndSeparators)
{
    const Json nested = Json::parse(R"( [ { "a" : [ ] }, { }, [ true , null ] ] )");
    EXPECT_EQ(nested.dump(0), R"([{"a":[]},{},[true,null]])");

    for (const std::string_view text : {"[", "{", "[}", "{]", "[1}", R"({"a":1])",
                                        "[1 2]", R"({"a":1 "b":2})", R"({"a" 1})",
                                        "[1,]", R"({"a":1,})"})
        EXPECT_THROW(Json::parse(text), std::runtime_error) << text;
}

TEST(JsonTest, RejectsNonstandardNumbers)
{
    for (const std::string_view text : {"01", "-01", "1.", "1e", "1e+", "+1", ".5"})
        EXPECT_THROW(Json::parse(text), std::runtime_error) << text;
}

TEST(JsonTest, RejectsUnescapedControlCharacters)
{
    EXPECT_THROW(Json::parse("\"line\nfeed\""), std::runtime_error);
    EXPECT_THROW(Json::parse(std::string("\"") + char(1) + "\""), std::runtime_error);
    EXPECT_NO_THROW(Json::parse("\"line\\nfeed\""));
}

TEST(JsonTest, RequiresValidUnicodeSurrogatePairs)
{
    EXPECT_NO_THROW(Json::parse("\"\\uD83D\\uDE00\""));
    EXPECT_THROW(Json::parse("\"\\uD83D\""), std::runtime_error);
    EXPECT_THROW(Json::parse("\"\\uDE00\""), std::runtime_error);
    EXPECT_THROW(Json::parse("\"\\uD83D\\u0041\""), std::runtime_error);
}

TEST(JsonTest, RequiresValidUtf8)
{
    EXPECT_NO_THROW(Json::parse("\"Espa\xC3\xB1" "a\""));
    EXPECT_THROW(Json::parse("\"\xC0\xAF\""), std::runtime_error);
    EXPECT_THROW(Json::parse("\"\xE2\x82\""), std::runtime_error);
    EXPECT_THROW(Json::parse("\"\xED\xA0\x80\""), std::runtime_error);
}

TEST(JsonTest, LimitsNestingDepth)
{
    std::string accepted(256, '[');
    accepted += '0';
    accepted.append(256, ']');
    EXPECT_NO_THROW(Json::parse(accepted));

    std::string rejected(257, '[');
    rejected += '0';
    rejected.append(257, ']');
    EXPECT_THROW(Json::parse(rejected), std::runtime_error);
}

}
