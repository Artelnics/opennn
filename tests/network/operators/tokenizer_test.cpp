// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"

#include <future>

#include "opennn/network/operators/tokenizer_operator.h"
#include "opennn/network/layers/tokenizer_layer.h"
#include "opennn/core/json.h"

using namespace opennn;

namespace
{
    const vector<string> wordpiece_vocabulary = {
        "[PAD]",
        "[UNK]",
        "play",
        "##ing",
        "##ed",
        "un",
        "##aff",
        "##able",
        "love",
        "i",
        ",",
        "!"
    };

    string write_temp_vocabulary(const string& name, const vector<string>& tokens)
    {
        const string file_path = (filesystem::temp_directory_path() / name).string();

        ofstream file(file_path);
        for (const string& token : tokens)
            file << token << "\n";
        file.close();

        return file_path;
    }

    void write_file(const filesystem::path& path, string_view contents)
    {
        ofstream file(path, ios::binary);
        file << contents;
    }

    filesystem::path make_qwen_tokenizer_directory()
    {
        const filesystem::path directory =
            filesystem::temp_directory_path() / "opennn_qwen3_tokenizer_test";

        filesystem::create_directories(directory);

        write_file(directory / "vocab.json",
                   R"({"h":0,"i":1,"hi":2,"1":3,"2":4,"12":5})");
        write_file(directory / "merges.txt",
                   "#version: 0.2\nh i\n1 2\n");
        write_file(directory / "qwen3_special.tsv",
                   "6\t<|im_start|>\n7\t<|im_end|>\n8\t<|endoftext|>\n");

        return directory;
    }
}

TEST(WordLevelTokenizer, TokenizeLowercasesAndSeparatesWordsAndPunctuation)
{
    WordLevelTokenizer tokenizer;

    EXPECT_EQ(tokenizer.tokenize("The quick, brown Fox!"),
              (vector<string>{"the", "quick", ",", "brown", "fox", "!"}));
}

TEST(WordLevelTokenizer, BuildVocabularyReservedFirstThenByFrequency)
{
    WordLevelTokenizer tokenizer;

    const vector<vector<string>> documents = { {"a", "b", "a"}, {"a", "c"} };
    tokenizer.build_vocabulary(documents, 20000, 1);

    const vector<string>& vocabulary = tokenizer.get_vocabulary();

    ASSERT_EQ(tokenizer.get_vocabulary_size(), 7);
    EXPECT_EQ(vocabulary[0], "[PAD]");
    EXPECT_EQ(vocabulary[1], "[UNK]");
    EXPECT_EQ(vocabulary[2], "[START]");
    EXPECT_EQ(vocabulary[3], "[END]");
    EXPECT_EQ(vocabulary[4], "a");
    EXPECT_EQ(vocabulary[5], "b");
    EXPECT_EQ(vocabulary[6], "c");
    EXPECT_EQ(tokenizer.token_to_id("a"), 4);

    EXPECT_NE(tokenizer.token_to_id("b"), tokenizer.get_unk_id());
    EXPECT_NE(tokenizer.token_to_id("c"), tokenizer.get_unk_id());
}

TEST(WordLevelTokenizer, BuildVocabularyRespectsMinimumFrequency)
{
    WordLevelTokenizer tokenizer;

    const vector<vector<string>> documents = { {"a", "b", "a"}, {"a", "c"} };
    tokenizer.build_vocabulary(documents, 20000, 2);

    EXPECT_EQ(tokenizer.get_vocabulary_size(), 5);
    EXPECT_EQ(tokenizer.token_to_id("a"), 4);
    EXPECT_EQ(tokenizer.token_to_id("b"), tokenizer.get_unk_id());
}

TEST(WordLevelTokenizer, BuildVocabularyRespectsMaximumSize)
{
    WordLevelTokenizer tokenizer;

    const vector<vector<string>> documents = { {"a", "b", "a"}, {"a", "c"} };
    tokenizer.build_vocabulary(documents, 5, 1);

    EXPECT_EQ(tokenizer.get_vocabulary_size(), 5);
    EXPECT_EQ(tokenizer.token_to_id("a"), 4);
}

TEST(WordLevelTokenizer, TokenToIdReturnsUnkForUnknownTokens)
{
    WordLevelTokenizer tokenizer;

    const vector<vector<string>> documents = { {"a", "b"} };
    tokenizer.build_vocabulary(documents, 20000, 1);

    EXPECT_EQ(tokenizer.get_unk_id(), 1);
    EXPECT_EQ(tokenizer.token_to_id("not_in_vocabulary"), 1);
}

TEST(WordLevelTokenizer, EncodeAndDecodeRoundTrip)
{
    WordLevelTokenizer tokenizer;
    tokenizer.set_vocabulary({"[PAD]", "[UNK]", "hello", "world"});

    const vector<Index> ids = tokenizer.encode("Hello World");
    EXPECT_EQ(ids, (vector<Index>{2, 3}));

    EXPECT_EQ(tokenizer.decode(ids), "hello world");
    EXPECT_EQ(tokenizer.decode({0, 2, 0, 3}), "hello world");
}

TEST(WordLevelTokenizer, EncodeSequenceAddsConfiguredFraming)
{
    WordLevelTokenizer tokenizer;
    tokenizer.set_vocabulary({"[PAD]", "[UNK]", "[START]", "[END]", "hello"});

    EXPECT_EQ(tokenizer.encode_sequence("hello", 4), (vector<Index>{2, 4, 3}));
    // Truncation keeps the end token, for datasets and inference alike.
    EXPECT_EQ(tokenizer.encode_sequence(vector<string>{"hello", "hello"}, 2),
              (vector<Index>{2, 3}));
    EXPECT_EQ(tokenizer.encode_sequence(vector<string>{"hello", "hello"}, 3),
              (vector<Index>{2, 4, 3}));
    EXPECT_EQ(tokenizer.encode_sequence("hello hello", 3), (vector<Index>{2, 4, 3}));
}

TEST(WordLevelTokenizer, LayerJsonRoundTripPreservesCustomFramingAndVocabularyBuilding)
{
    const vector<vector<string>> configurations = {
        {"[PAD]", "[UNK]", "[START]", "[END]"},
        {"[PAD]", "[UNK]"},
        {"[PAD]", "[UNK]", "reserved", "[END]", "[START]"}
    };
    for (const auto& reserved : configurations)
    {
        SCOPED_TRACE(reserved.size());
        auto tokenizer = make_unique<WordLevelTokenizer>(reserved);
        tokenizer->build_vocabulary({{"hello"}}, 20, 1);
        const auto expected = tokenizer->encode_sequence("hello", 4);
        const auto fingerprint = tokenizer->fingerprint();

        Tokenizer original(Shape{4});
        original.set_tokenizer(std::move(tokenizer));
        Json document;
        original.to_JSON(document);
        Tokenizer restored;
        restored.from_JSON(Json::parse(document.dump()));

        ASSERT_NE(restored.get_tokenizer(), nullptr);
        EXPECT_EQ(restored.get_tokenizer()->encode_sequence("hello", 4), expected);
        EXPECT_EQ(restored.get_tokenizer()->fingerprint(), fingerprint);
        EXPECT_EQ(restored.get_vocabulary(), original.get_vocabulary());

        auto rebuilt = restored.get_tokenizer()->clone();
        rebuilt->build_vocabulary({{"world"}}, 20, 1);
        vector<string> expected_vocabulary = reserved;
        expected_vocabulary.push_back("world");
        EXPECT_EQ(rebuilt->get_vocabulary(), expected_vocabulary);
    }
}

TEST(WordLevelTokenizer, LegacyJsonKeepsDefaultFraming)
{
    const Json legacy = Json::parse(
        R"({"Vocabulary":["[PAD]","[UNK]","[START]","[END]","hello"]})");
    // Loading a legacy document restores the same defaults even on an object
    // previously configured without sequence framing.
    WordLevelTokenizer restored({"[PAD]", "[UNK]"});
    restored.from_JSON(&legacy);
    EXPECT_EQ(restored.encode_sequence("hello", 4), (vector<Index>{2, 4, 3}));
}

TEST(WordLevelTokenizer, FingerprintIncludesFramingAndUnknownFallback)
{
    const vector<string> vocabulary = {"[PAD]", "[UNK]", "[START]", "[END]", "hello"};
    WordLevelTokenizer framed;
    WordLevelTokenizer unframed({"[PAD]", "[UNK]"});
    framed.set_vocabulary(vocabulary);
    unframed.set_vocabulary(vocabulary);
    EXPECT_NE(framed.fingerprint(), unframed.fingerprint());

    WordLevelTokenizer different_unknown({"[PAD]", "[UNK]"});
    different_unknown.set_vocabulary({"[PAD]", "reserved", "[UNK]"});
    const vector<string> no_unknown = {"[PAD]", "alpha", "beta"};
    unframed.set_vocabulary(no_unknown);
    different_unknown.set_vocabulary(no_unknown);
    EXPECT_NE(unframed.fingerprint(), different_unknown.fingerprint());

    Json saved;
    different_unknown.to_JSON(saved.append_object("WordLevel"));
    WordLevelTokenizer restored;
    restored.from_JSON(saved.find("WordLevel"));
    EXPECT_EQ(restored.token_to_id("missing"), different_unknown.token_to_id("missing"));
    EXPECT_EQ(restored.fingerprint(), different_unknown.fingerprint());
}

TEST(WordPieceTokenizer, GreedyLongestMatchSubwords)
{
    WordPieceTokenizer tokenizer(wordpiece_vocabulary);

    EXPECT_EQ(tokenizer.tokenize("playing"),   (vector<string>{"play", "##ing"}));
    EXPECT_EQ(tokenizer.tokenize("played"),    (vector<string>{"play", "##ed"}));
    EXPECT_EQ(tokenizer.tokenize("unaffable"), (vector<string>{"un", "##aff", "##able"}));
}

TEST(WordPieceTokenizer, UnknownWordBecomesSingleUnk)
{
    WordPieceTokenizer tokenizer(wordpiece_vocabulary);

    EXPECT_EQ(tokenizer.get_unk_id(), 1);
    EXPECT_EQ(tokenizer.tokenize("xyz"), (vector<string>{"[UNK]"}));
    EXPECT_EQ(tokenizer.token_to_id("xyz"), 1);
}

TEST(WordPieceTokenizer, LowercasesAndSplitsPunctuation)
{
    WordPieceTokenizer tokenizer(wordpiece_vocabulary);

    EXPECT_EQ(tokenizer.tokenize("I love, playing!"),
              (vector<string>{"i", "love", ",", "play", "##ing", "!"}));
}

TEST(WordPieceTokenizer, StripsAccentsAndLowercasesUnicode)
{
    WordPieceTokenizer tokenizer({"[UNK]", "cafe", "nino", "hello"});

    EXPECT_EQ(tokenizer.tokenize("Café"),  (vector<string>{"cafe"}));
    EXPECT_EQ(tokenizer.tokenize("NIÑO"),  (vector<string>{"nino"}));
    EXPECT_EQ(tokenizer.tokenize("Héllo"), (vector<string>{"hello"}));
}

TEST(WordPieceTokenizer, EncodeMapsSubwordsToIds)
{
    WordPieceTokenizer tokenizer(wordpiece_vocabulary);

    EXPECT_EQ(tokenizer.encode("playing"), (vector<Index>{2, 3}));
}

TEST(WordPieceTokenizer, EncodeSequenceUsesClsAndSepWhenAvailable)
{
    WordPieceTokenizer tokenizer(
        {"[PAD]", "[UNK]", "[CLS]", "[SEP]", "play", "##ing"});

    EXPECT_EQ(tokenizer.encode_sequence("playing", 6),
              (vector<Index>{2, 4, 5, 3}));
    // Truncated BERT inputs end with [SEP], as Hugging Face's truncation does.
    EXPECT_EQ(tokenizer.encode_sequence("playing", 3),
              (vector<Index>{2, 4, 3}));
    EXPECT_EQ(tokenizer.encode_sequence(vector<string>{"play", "##ing"}, 3),
              (vector<Index>{2, 4, 3}));
}

TEST(WordPieceTokenizer, SetVocabularyResolvesUnkId)
{
    WordPieceTokenizer tokenizer;
    tokenizer.set_vocabulary({"[PAD]", "token", "[UNK]", "x"});

    EXPECT_EQ(tokenizer.get_unk_id(), 2);
    EXPECT_EQ(tokenizer.token_to_id("missing"), 2);
}

TEST(WordPieceTokenizer, BuildVocabularyIsNoOpForFixedVocabulary)
{
    WordPieceTokenizer tokenizer(wordpiece_vocabulary);

    tokenizer.build_vocabulary({ {"foo", "bar"} }, 10, 1);

    EXPECT_EQ(tokenizer.get_vocabulary_size(), Index(wordpiece_vocabulary.size()));
    EXPECT_EQ(tokenizer.tokenize("playing"), (vector<string>{"play", "##ing"}));
}

TEST(WordPieceTokenizer, CasedModeKeepsOriginalCase)
{
    WordPieceTokenizer tokenizer({"[UNK]", "Play"});
    tokenizer.set_lower_case(false);

    EXPECT_EQ(tokenizer.tokenize("Play"), (vector<string>{"Play"}));
    EXPECT_EQ(tokenizer.tokenize("play"), (vector<string>{"[UNK]"}));
}

TEST(WordPieceTokenizer, LoadVocabularyFromFile)
{
    const string vocabulary_path = write_temp_vocabulary("opennn_wordpiece_vocab.txt", wordpiece_vocabulary);

    WordPieceTokenizer tokenizer;
    tokenizer.load_vocabulary(vocabulary_path);

    EXPECT_EQ(tokenizer.get_vocabulary_size(), Index(wordpiece_vocabulary.size()));
    EXPECT_EQ(tokenizer.get_unk_id(), 1);
    EXPECT_EQ(tokenizer.tokenize("playing"), (vector<string>{"play", "##ing"}));

    error_code error;
    filesystem::remove(vocabulary_path, error);
}

TEST(BytePairTokenizer, EncodeSequenceDoesNotAssumeWordLevelFraming)
{
    BytePairTokenizer tokenizer;
    tokenizer.set_vocabulary({"[PAD]", "a", "b"});

    EXPECT_EQ(tokenizer.encode_sequence(vector<string>{"a", "b"}, 4),
              (vector<Index>{1, 2}));
}

TEST(BytePairTokenizer, ChangingMergesInvalidatesCachedSubwords)
{
    BytePairTokenizer tokenizer;
    tokenizer.set_vocabulary({"[PAD]", "a", "b", "ab"});
    tokenizer.set_merges({"a b"});

    EXPECT_EQ(tokenizer.encode("ab"), (vector<Index>{3}));

    tokenizer.set_merges({});

    EXPECT_EQ(tokenizer.encode("ab"), (vector<Index>{1, 2}));
}

TEST(BytePairTokenizer, SharedInstanceEncodesConcurrently)
{
    BytePairTokenizer tokenizer;
    tokenizer.set_vocabulary({"[PAD]", "a", "b", "ab"});
    tokenizer.set_merges({"a b"});

    vector<future<bool>> workers;
    for (Index worker = 0; worker < 8; ++worker)
        workers.push_back(async(launch::async, [&tokenizer]
        {
            for (Index iteration = 0; iteration < 100; ++iteration)
                if (tokenizer.encode("ab") != vector<Index>{3})
                    return false;
            return true;
        }));

    for (future<bool>& worker : workers)
        EXPECT_TRUE(worker.get());
}

TEST(BytePairTokenizer, Qwen3PreservesSpecialTokensAndProfileWhenCloned)
{
    const filesystem::path directory = make_qwen_tokenizer_directory();
    const auto tokenizer = BytePairTokenizer::qwen3(directory);

    EXPECT_EQ(tokenizer.get_special_token_id("<|im_start|>"), 7);
    EXPECT_EQ(tokenizer.get_special_token_id("<|im_end|>"), 8);
    EXPECT_EQ(tokenizer.get_special_token_id("<|endoftext|>"), 9);
    EXPECT_EQ(tokenizer.tokenize("hi<|im_end|>"),
              (vector<string>{"hi", "<|im_end|>"}));
    EXPECT_EQ(tokenizer.encode("hi<|im_end|>"), (vector<Index>{3, 8}));
    EXPECT_EQ(tokenizer.decode({3, 8}), "hi");

    const unique_ptr<TokenizerOperator> cloned = tokenizer.clone();
    EXPECT_EQ(cloned->get_kind(), "Qwen3");
    EXPECT_EQ(cloned->fingerprint(), tokenizer.fingerprint());
    EXPECT_EQ(cloned->encode("12<|im_end|>"), (vector<Index>{4, 5, 8}));

    error_code error;
    filesystem::remove_all(directory, error);
}

TEST(BytePairTokenizer, Qwen3KeepsDigitsAsSeparatePretokens)
{
    const filesystem::path directory = make_qwen_tokenizer_directory();

    BytePairTokenizer gpt_tokenizer(directory / "vocab.json",
                                    directory / "merges.txt");
    const auto qwen_tokenizer = BytePairTokenizer::qwen3(directory);

    EXPECT_EQ(gpt_tokenizer.encode("12"), (vector<Index>{6}));
    EXPECT_EQ(qwen_tokenizer.encode("12"), (vector<Index>{4, 5}));

    error_code error;
    filesystem::remove_all(directory, error);
}


TEST(BytePairTokenizer, ReadsLegacyQwen3LayerAndPreservesCacheFingerprint)
{
    const Json legacy = Json::parse(R"({"Tokenizer":{
        "Label":"tokenizer","InputDimensions":"4 ","OutputDimensions":"4 ","Trainable":false,"Role":"Input",
        "TokenizerKind":"Qwen3","Vocabulary":["[PAD]","h","i","hi","1","2","12","<|im_start|>","<|im_end|>","<|endoftext|>"],
        "Merges":["h i","1 2"],"SpecialTokens":["<|endoftext|>","<|im_start|>","<|im_end|>"]}})");
    Tokenizer layer;
    layer.from_JSON(legacy);

    const TokenizerOperator* tokenizer = layer.get_tokenizer();
    ASSERT_NE(tokenizer, nullptr);
    EXPECT_EQ(tokenizer->get_kind(), "Qwen3");
    EXPECT_EQ(tokenizer->encode("hi12<|im_end|>"), (vector<Index>{3, 4, 5, 8}));
    EXPECT_EQ(tokenizer->fingerprint(), 16192685661870339716ull);

    Json saved;
    layer.to_JSON(saved);
    EXPECT_EQ(saved.dump(), legacy.dump());
}

// unk_id comes from the reserved tokens at construction. That matches the
// vocabulary whenever make_vocabulary built it, since reserved tokens go first
// -- so the interesting case is a vocabulary that puts [UNK] somewhere else,
// where the constructor's answer is stale and set_vocabulary has to re-resolve.
TEST(TokenizerOperator, SetVocabularyReResolvesTheUnknownId)
{
    WordLevelTokenizer tokenizer;

    // Constructed with [PAD], [UNK], [START], [END], so unk_id starts at 1.
    ASSERT_EQ(tokenizer.get_unk_id(), 1);

    // This vocabulary puts [UNK] at 2 instead.
    tokenizer.set_vocabulary({"alpha", "beta", "[UNK]", "gamma"});

    EXPECT_EQ(tokenizer.get_unk_id(), 2) << "unk_id is stale from construction";
    EXPECT_EQ(tokenizer.token_to_id("delta"), 2) << "an unknown token maps to [UNK]";

    // And it must not answer with the token that happens to sit at the old id.
    EXPECT_NE(tokenizer.token_to_id("delta"), 1);
}


TEST(TokenizerOperator, AVocabularyWithoutUnkKeepsWhateverUnknownIdItHad)
{
    WordLevelTokenizer tokenizer;

    // Nothing to resolve: the id is left alone rather than guessed at.
    tokenizer.set_vocabulary({"alpha", "beta"});

    EXPECT_EQ(tokenizer.token_to_id("alpha"), 0);
    EXPECT_EQ(tokenizer.token_to_id("beta"), 1);
}
