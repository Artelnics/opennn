// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"
#include "opennn/dataset/text_dataset.h"
#include "opennn/dataset/dataset.h"
#include "tests/common/numerical_derivatives.h"
#include <cmath>
#include "opennn/models/models.h"
#include "opennn/network/network.h"
#include "opennn/network/forward_propagation.h"
#include "opennn/training/loss.h"
#include "opennn/core/configuration.h"
#include "opennn/evaluation/evaluation.h"
#include "opennn/dataset/batch.h"

using namespace opennn;

namespace
{
    string temp_language_file(const string& name, const string& content)
    {
        const string file_path = (filesystem::temp_directory_path() / name).string();

        ofstream outfile(file_path);
        if (!outfile.is_open())
            throw runtime_error("Failed to open temporary language file for writing: " + file_path);

        outfile << content;
        outfile.close();

        return file_path;
    }

    void remove_language_file(const string& file_path)
    {
        error_code error;
        filesystem::remove(file_path, error);
        filesystem::remove_all(file_path + ".cache", error);
    }

    const string sentiment_content =
        "great phone excellent product\tGood\n"
        "terrible battery awful screen\tBad\n"
        "amazing camera fantastic value\tGood\n"
        "broken charger useless device\tBad\n";
}

TEST(TextDatasetClassification, DefaultConstructorIsEmpty)
{
    TextDataset dataset;

    EXPECT_EQ(dataset.get_samples_number(), 0);
    EXPECT_EQ(dataset.get_vocabulary_size(), 0);
    EXPECT_EQ(dataset.get_vocabulary_size(VariableRole::Target), 0);
    EXPECT_EQ(dataset.get_sequence_length(), 0);
    EXPECT_EQ(dataset.get_sequence_length(VariableRole::Target), 0);
}

TEST(TextDatasetClassification, CudaBinaryBatchMatchesSeparateReads)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    const string path = temp_language_file("opennn_text_combined_batch.txt",
        sentiment_content + "some ordinary words\tNeutral\n");
    ScopeExit cleanup([&] { remove_language_file(path); });
    TextDataset dataset(TextDataset::Options{.sequence_length = 11});
    dataset.set_display(false);
    dataset.read_txt(path);
    ASSERT_EQ(dataset.get_storage_mode(), Dataset::StorageMode::BinaryFile);
    Batch actual(3, &dataset, {Device::CUDA, Type::FP32, 0}, true);
    Batch expected(3, &dataset, {Device::CUDA, Type::FP32, 0}, true);
    const vector<Index> samples{4, 0, 4};
    FeatureSelection features = dataset.get_feature_selection();
    for (bool reordered : {false, true})
    {
        if (reordered)
        {
            ranges::reverse(features.inputs);
            ranges::reverse(features.targets);
        }
        actual.fill(samples, features);
        dataset.Dataset::fill_batch(expected, samples, features, FillMode::Training);
        for (Index i = 0; i < actual.input.shape.size(); ++i)
            EXPECT_EQ(actual.input.host.as<float>()[i], expected.input.host.as<float>()[i]);
        for (Index i = 0; i < actual.target.shape.size(); ++i)
            EXPECT_EQ(actual.target.host.as<float>()[i], expected.target.host.as<float>()[i]);
        EXPECT_THROW(actual.fill({0, 1}, features), runtime_error);
        EXPECT_THROW(actual.fill({0, 1, 99}, features), runtime_error);
    }
}

TEST(TextDatasetClassification, ClassificationLabelsRemainAtomicAndInputLengthIsCapped)
{
    const string file_path = temp_language_file("opennn_atomic_labels.txt",
        "one two three four five\tSci_Tech\n"
        "six seven eight nine ten\tWorld News\n");
    TextDataset dataset(TextDataset::Options{.sequence_length = 3});
    dataset.set_storage_mode(Dataset::StorageMode::Matrix);
    dataset.set_separator(Dataset::Separator::Tab);
    dataset.set_has_header(false);
    dataset.set_display(false);
    dataset.set_data_path(file_path);
    ASSERT_NO_THROW(dataset.read_txt(dataset.get_data_path()));
    EXPECT_EQ(dataset.get_vocabulary_size(VariableRole::Target), 2);
    const auto& vocabulary = dataset.get_vocabulary(VariableRole::Target);
    EXPECT_NE(find(vocabulary.begin(), vocabulary.end(), "sci_tech"), vocabulary.end());
    EXPECT_NE(find(vocabulary.begin(), vocabulary.end(), "world news"), vocabulary.end());
    EXPECT_EQ(dataset.get_sequence_length(VariableRole::Target), 1);
    EXPECT_LE(dataset.get_sequence_length(), 3);
    remove_language_file(file_path);
}

TEST(TextDatasetClassification, TokenizerFramingTokenIds)
{
    const string path = temp_language_file("opennn_text_framing.txt", sentiment_content);
    TextDataset dataset;
    dataset.read_txt(path);
    const TextTokenizer* tokenizer = dataset.get_tokenizer();
    ASSERT_NE(tokenizer, nullptr);
    EXPECT_EQ(tokenizer->token_to_id("[PAD]"), 0);
    EXPECT_EQ(tokenizer->token_to_id("[UNK]"), 1);
    EXPECT_EQ(tokenizer->token_to_id("[START]"), 2);
    EXPECT_EQ(tokenizer->token_to_id("[END]"), 3);
    remove_language_file(path);
}

TEST(TextDatasetClassification, ReadTxtBuildsVocabularyAndSequences)
{
    const string file_path = temp_language_file("opennn_language_sentiment.txt", sentiment_content);

    TextDataset dataset;
    dataset.set_storage_mode(Dataset::StorageMode::Matrix);
    dataset.set_separator(Dataset::Separator::Tab);
    dataset.set_has_header(false);
    dataset.set_display(false);
    dataset.set_data_path(file_path);

    ASSERT_NO_THROW(dataset.read_txt(dataset.get_data_path()));

    EXPECT_EQ(dataset.get_samples_number(), 4);
    EXPECT_GT(dataset.get_vocabulary_size(), Index(4));
    EXPECT_EQ(dataset.get_vocabulary_size(VariableRole::Target), 2);
    EXPECT_GT(dataset.get_sequence_length(), 0);
    EXPECT_EQ(dataset.get_sequence_length(VariableRole::Target), 1);

    dataset.set_sample_role(0, SampleRole::None);
    ASSERT_NO_THROW(dataset.read_txt(dataset.get_data_path()));
    EXPECT_EQ(dataset.get_samples_number(SampleRole::None), 0);

    remove_language_file(file_path);
}

TEST(TextDatasetClassification, ReadTxtInputVocabularyContainsReservedTokens)
{
    const string file_path = temp_language_file("opennn_language_reserved.txt", sentiment_content);

    TextDataset dataset;
    dataset.set_storage_mode(Dataset::StorageMode::Matrix);
    dataset.set_separator(Dataset::Separator::Tab);
    dataset.set_has_header(false);
    dataset.set_display(false);
    dataset.set_data_path(file_path);

    ASSERT_NO_THROW(dataset.read_txt(dataset.get_data_path()));

    const vector<string>& input_vocabulary = dataset.get_vocabulary();

    ASSERT_GE(ssize(input_vocabulary), 4);

    EXPECT_EQ(input_vocabulary[0], "[PAD]");
    EXPECT_EQ(input_vocabulary[1], "[UNK]");
    EXPECT_EQ(input_vocabulary[2], "[START]");
    EXPECT_EQ(input_vocabulary[3], "[END]");

    EXPECT_EQ(ssize(input_vocabulary), dataset.get_vocabulary_size());

    remove_language_file(file_path);
}

TEST(TextDatasetClassification, ReadTxtMatrixShapesAndStartToken)
{
    const string file_path = temp_language_file("opennn_language_matrix.txt", sentiment_content);

    TextDataset dataset;
    dataset.set_storage_mode(Dataset::StorageMode::Matrix);
    dataset.set_separator(Dataset::Separator::Tab);
    dataset.set_has_header(false);
    dataset.set_display(false);
    dataset.set_data_path(file_path);

    ASSERT_NO_THROW(dataset.read_txt(dataset.get_data_path()));

    const Index input_sequence_length = dataset.get_sequence_length();
    const Index target_sequence_length = dataset.get_sequence_length(VariableRole::Target);

    const Shape input_shape = dataset.get_shape("Input");
    const Shape target_shape = dataset.get_shape("Target");

    ASSERT_EQ(input_shape.get_rank(), 1);
    EXPECT_EQ(input_shape[0], input_sequence_length);

    ASSERT_EQ(target_shape.get_rank(), 1);
    EXPECT_EQ(target_shape[0], target_sequence_length);

    const MatrixR& data = dataset.get_data();
    ASSERT_EQ(data.rows(), 4);
    ASSERT_EQ(data.cols(), input_sequence_length + target_sequence_length);

    for (Index i = 0; i < data.rows(); ++i)
        EXPECT_FLOAT_EQ(data(i, 0), TextTokenizer::START_INDEX);

    remove_language_file(file_path);
}

TEST(TextDatasetClassification, ReadTxtTargetDistribution)
{
    const string file_path = temp_language_file("opennn_language_distribution.txt", sentiment_content);

    TextDataset dataset;
    dataset.set_storage_mode(Dataset::StorageMode::Matrix);
    dataset.set_separator(Dataset::Separator::Tab);
    dataset.set_has_header(false);
    dataset.set_display(false);
    dataset.set_data_path(file_path);

    ASSERT_NO_THROW(dataset.read_txt(dataset.get_data_path()));

    const VectorI distribution = dataset.calculate_target_distribution();

    ASSERT_EQ(distribution.size(), 2);
    EXPECT_EQ(distribution(0), 2);
    EXPECT_EQ(distribution(1), 2);

    remove_language_file(file_path);
}

TEST(TextDatasetClassification, ExplicitReadAndCacheRestoreVocabulary)
{
    const string file_path = temp_language_file("opennn_language_ctor.txt", sentiment_content);

    TextDataset dataset;
    dataset.read_txt(file_path);

    EXPECT_EQ(dataset.get_samples_number(), 4);
    EXPECT_GT(dataset.get_vocabulary_size(), Index(4));
    EXPECT_EQ(dataset.get_vocabulary_size(VariableRole::Target), 2);

    TextDataset cached_dataset;
    cached_dataset.read_txt(file_path);
    EXPECT_EQ(cached_dataset.get_vocabulary(), dataset.get_vocabulary());
    EXPECT_EQ(cached_dataset.get_vocabulary(VariableRole::Target), dataset.get_vocabulary(VariableRole::Target));
    EXPECT_EQ(cached_dataset.get_samples_number(), dataset.get_samples_number());

    remove_language_file(file_path);
}

TEST(TextDatasetClassification, BinaryStorageDoesNotPretendDeviceResidency)
{
    const string file_path = temp_language_file(
        "opennn_language_residency.txt", sentiment_content);

    TextDataset dataset;
    dataset.read_txt(file_path);
    ASSERT_EQ(dataset.get_storage_mode(), Dataset::StorageMode::BinaryFile);
    ASSERT_EQ(dataset.get_data().size(), 0);

    dataset.set_storage_mode(Dataset::StorageMode::GPUPersistantData);
    EXPECT_TRUE(dataset.requests_device_residency());
    EXPECT_FALSE(dataset.is_device_resident());

    dataset.enable_device_residency();
    EXPECT_FALSE(dataset.is_device_resident());

    remove_language_file(file_path);
}

TEST(TextDatasetClassification, MatrixStorageAfterReadingIsRefused)
{
    const string file_path = temp_language_file(
        "opennn_language_late_matrix.txt", sentiment_content);

    TextDataset dataset;
    dataset.read_txt(file_path);
    ASSERT_EQ(dataset.get_storage_mode(), Dataset::StorageMode::BinaryFile);
    ASSERT_EQ(dataset.get_data().size(), 0);

    // The Matrix fill paths index the data matrix, which read_txt only fills
    // when the mode was already Matrix. Switching now used to segfault on the
    // first batch rather than say anything.
    EXPECT_THROW(dataset.set_storage_mode(Dataset::StorageMode::Matrix),
                 runtime_error);
    EXPECT_EQ(dataset.get_storage_mode(), Dataset::StorageMode::BinaryFile);

    remove_language_file(file_path);
}

TEST(TextDatasetClassification, CsvFilePreservesQuotedSeparators)
{
    const string file_path = temp_language_file(
        "opennn_language_quoted.txt",
        "\"hello\tworld\"\tGood\n"
        "\"goodbye\tworld\"\tBad\n");

    TextDataset dataset;
    dataset.set_storage_mode(Dataset::StorageMode::Matrix);
    dataset.set_separator(Dataset::Separator::Tab);
    dataset.set_display(false);
    dataset.set_data_path(file_path);

    ASSERT_NO_THROW(dataset.read_txt(dataset.get_data_path()));
    EXPECT_EQ(dataset.get_samples_number(), 2);

    const vector<string>& input_vocabulary = dataset.get_vocabulary();
    EXPECT_NE(ranges::find(input_vocabulary, "hello"), input_vocabulary.end());
    EXPECT_NE(ranges::find(input_vocabulary, "world"), input_vocabulary.end());

    remove_language_file(file_path);
}

TEST(TextDatasetClassification, CsvFileAcceptsUnbalancedQuotes)
{
    const string file_path = temp_language_file(
        "opennn_language_stray_quote.txt",
        "looks great and is strong.\"\tGood\n"
        "she said \"whoa\tBad\n"
        "\"hello\tworld\"\tGood\n");

    TextDataset dataset;
    dataset.set_storage_mode(Dataset::StorageMode::Matrix);
    dataset.set_separator(Dataset::Separator::Tab);
    dataset.set_display(false);
    dataset.set_data_path(file_path);

    ASSERT_NO_THROW(dataset.read_txt(dataset.get_data_path()));
    EXPECT_EQ(dataset.get_samples_number(), 3);

    const vector<string>& target_vocabulary = dataset.get_vocabulary(VariableRole::Target);
    EXPECT_NE(ranges::find(target_vocabulary, "good"), target_vocabulary.end());
    EXPECT_NE(ranges::find(target_vocabulary, "bad"), target_vocabulary.end());

    remove_language_file(file_path);
}




namespace
{

filesystem::path write_text_generation_file(string_view name, string_view contents)
{
    const filesystem::path path = filesystem::temp_directory_path() / name;
    error_code error;
    filesystem::remove_all(path.string() + ".cache", error);

    ofstream file(path, ios::binary);
    file << contents;
    return path;
}

void remove_text_generation_files(const filesystem::path& path)
{
    error_code error;
    filesystem::remove(path, error);
    filesystem::remove_all(path.string() + ".cache", error);
}

}

TEST(TextDatasetNextToken, OwnsVocabularyThroughTokenizer)
{
    const filesystem::path path = write_text_generation_file(
        "opennn_text_generation_vocabulary.txt",
        "alpha beta alpha gamma beta delta alpha beta gamma delta");

    TextDataset dataset(TextDataset::Options{.task = TextDataset::Task::NextToken, .sequence_length = 3});
    dataset.set_storage_mode(Dataset::StorageMode::Matrix);
    dataset.set_data_path(path);
    dataset.set_display(false);
    dataset.read_txt(dataset.get_data_path());

    const vector<string> expected_vocabulary =
        {"[PAD]", "[UNK]", "alpha", "beta", "delta", "gamma"};

    EXPECT_EQ(dataset.get_vocabulary(), expected_vocabulary);
    EXPECT_EQ(dataset.get_tokenizer()->get_vocabulary(), expected_vocabulary);

    const Index sequence_length = dataset.get_sequence_length();
    const MatrixR& data = dataset.get_data();

    for (Index sample = 0; sample < data.rows(); ++sample)
        for (Index token = 0; token + 1 < sequence_length; ++token)
            EXPECT_FLOAT_EQ(data(sample, sequence_length + token),
                            data(sample, token + 1));

    dataset.set_sample_role(0, SampleRole::None);
    dataset.read_txt(dataset.get_data_path());
    EXPECT_EQ(dataset.get_samples_number(SampleRole::None), 0);

    remove_text_generation_files(path);
}

TEST(TextDatasetNextToken, MatrixAndBinaryStorageProduceEqualBatches)
{
    const filesystem::path path = write_text_generation_file(
        "opennn_text_generation_storage.txt",
        "zero one two three four five six seven eight nine ten eleven");

    constexpr Index sequence_length = 3;

    TextDataset matrix_dataset(TextDataset::Options{.task = TextDataset::Task::NextToken, .sequence_length = sequence_length});
    matrix_dataset.set_storage_mode(Dataset::StorageMode::Matrix);
    matrix_dataset.set_data_path(path);
    matrix_dataset.set_display(false);
    matrix_dataset.read_txt(matrix_dataset.get_data_path());

    TextDataset binary_dataset(TextDataset::Options{.task = TextDataset::Task::NextToken, .sequence_length = sequence_length});
    binary_dataset.read_txt(path);
    binary_dataset.set_display(false);

    const vector<Index> all_samples = [&]
    {
        vector<Index> indices(size_t(binary_dataset.get_samples_number()));
        iota(indices.begin(), indices.end(), Index(0));
        return indices;
    }();

    vector<float> matrix_inputs(size_t(all_samples.size() * sequence_length));
    vector<float> matrix_targets(size_t(all_samples.size() * sequence_length));
    vector<float> binary_inputs(size_t(all_samples.size() * sequence_length));
    vector<float> binary_targets(size_t(all_samples.size() * sequence_length));

    matrix_dataset.fill_inputs(all_samples,
                               matrix_dataset.get_feature_indices("Input"),
                               matrix_inputs.data(),
                               FillMode::Inference);
    matrix_dataset.fill_targets(all_samples,
                                matrix_dataset.get_feature_indices("Target"),
                                matrix_targets.data(),
                                FillMode::Inference);
    binary_dataset.fill_inputs(all_samples,
                               binary_dataset.get_feature_indices("Input"),
                               binary_inputs.data(),
                               FillMode::Inference);
    binary_dataset.fill_targets(all_samples,
                                binary_dataset.get_feature_indices("Target"),
                                binary_targets.data(),
                                FillMode::Inference);

    EXPECT_EQ(binary_inputs, matrix_inputs);
    EXPECT_EQ(binary_targets, matrix_targets);

    TextDataset cached_dataset(TextDataset::Options{.task = TextDataset::Task::NextToken, .sequence_length = sequence_length});
    cached_dataset.read_txt(path);
    EXPECT_EQ(cached_dataset.get_vocabulary(), binary_dataset.get_vocabulary());
    EXPECT_EQ(cached_dataset.get_samples_number(), binary_dataset.get_samples_number());

    remove_text_generation_files(path);
}

TEST(TextDatasetNextToken, UsesLoadedBytePairTokenizer)
{
    const filesystem::path directory =
        filesystem::temp_directory_path() / "opennn_text_generation_bpe";
    filesystem::create_directories(directory);

    const filesystem::path text_path = directory / "corpus.txt";
    const filesystem::path vocabulary_path = directory / "vocab.json";
    const filesystem::path merges_path = directory / "merges.txt";

    {
        ofstream file(text_path);
        file << "abababababab";
    }
    {
        ofstream file(vocabulary_path);
        file << R"({"a":0,"b":1,"ab":2})";
    }
    {
        ofstream file(merges_path);
        file << "#version: 0.2\na b\n";
    }

    TextDataset dataset(TextDataset::Options{.task = TextDataset::Task::NextToken, .sequence_length = 2});
    dataset.set_storage_mode(Dataset::StorageMode::Matrix);
    dataset.set_tokenizer(
        make_unique<BytePairTokenizer>(vocabulary_path, merges_path));
    dataset.set_data_path(text_path);
    dataset.set_display(false);
    dataset.read_txt(dataset.get_data_path());

    EXPECT_EQ(dataset.get_vocabulary_size(), 4);
    EXPECT_EQ(dataset.get_vocabulary()[3], "ab");
    EXPECT_GT(dataset.get_samples_number(), 0);

    Json saved;
    dataset.to_JSON(saved);
    Json document = saved;
    TextDataset loaded;
    loaded.from_JSON(document);
    ASSERT_NE(loaded.get_tokenizer(), nullptr);
    EXPECT_EQ(loaded.get_tokenizer()->get_kind(), "BytePair");
    EXPECT_EQ(loaded.get_tokenizer()->encode("abababab"), dataset.get_tokenizer()->encode("abababab"));
    EXPECT_TRUE(loaded.get_data().isApprox(dataset.get_data()));

    error_code error;
    filesystem::remove_all(directory, error);
}

TEST(TextDatasetNextToken, CacheIdentityIncludesSequenceConfiguration)
{
    const filesystem::path path = write_text_generation_file(
        "opennn_text_generation_cache.txt",
        "a b c d e f g h i j k l m n o p q r s t");

    TextDataset short_sequences(TextDataset::Options{.task = TextDataset::Task::NextToken, .sequence_length = 2});
    short_sequences.read_txt(path);
    TextDataset long_sequences(TextDataset::Options{.task = TextDataset::Task::NextToken, .sequence_length = 3});
    long_sequences.read_txt(path);

    const filesystem::path cache_directory = path.string() + ".cache";
    Index cache_files = 0;
    for (const filesystem::directory_entry& entry :
         filesystem::directory_iterator(cache_directory))
        if (entry.is_regular_file()) ++cache_files;

    EXPECT_GE(cache_files, 2);

    remove_text_generation_files(path);
}

TEST(TextDatasetNextToken, CachePreservesUnfittedTokenizerConfiguration)
{
    const filesystem::path path = write_text_generation_file(
        "opennn_text_custom_reserved.txt", "a b c d e f g h i");
    const TextDataset::Options options{.task = TextDataset::Task::NextToken, .sequence_length = 2};
    TextDataset defaults(options);
    defaults.read_txt(path);

    const vector<string> reserved{"[PAD]", "[UNK]", "[EXTRA]"};
    TextDataset custom(options);
    custom.set_tokenizer(make_unique<WordLevelTokenizer>(reserved));
    custom.read_txt(path);
    ASSERT_GE(custom.get_vocabulary_size(), 3);
    EXPECT_EQ(custom.get_vocabulary()[2], "[EXTRA]");
    EXPECT_EQ(custom.get_tokenizer()->get_reserved_tokens(), reserved);
    const vector<string> vocabulary = custom.get_vocabulary();
    custom.read_txt(path);
    EXPECT_EQ(custom.get_vocabulary(), vocabulary);

    TextDataset cached(options);
    cached.set_tokenizer(make_unique<WordLevelTokenizer>(reserved));
    cached.read_txt(path);
    EXPECT_EQ(cached.get_vocabulary(), vocabulary);
    EXPECT_EQ(cached.get_tokenizer()->get_reserved_tokens(), reserved);
    EXPECT_EQ(cached.get_tokenizer()->encode("a b c"), custom.get_tokenizer()->encode("a b c"));
    remove_text_generation_files(path);
}

namespace
{
    void load_wordpiece_corpus(TextDataset& dataset, const string& text_path, const string& vocabulary_path)
    {
        auto tokenizer = make_unique<WordPieceTokenizer>();
        tokenizer->load_vocabulary(vocabulary_path);
        dataset.set_tokenizer(std::move(tokenizer), VariableRole::Decoder);
        dataset.read_txt(text_path);
    }

    string write_lines(const string& name, const vector<string>& lines)
    {
        const string path = (filesystem::temp_directory_path() / name).string();
        ofstream file(path);
        for (const string& line : lines)
            file << line << "\n";
        file.close();
        return path;
    }

    const vector<string> bert_vocabulary = {
        "[PAD]", "[UNK]", "[CLS]", "[SEP]",
        "good", "movie", "bad", "film", "great", "terrible"
    };

    const vector<string> labelled_text = {
        "good movie\tpositive",
        "bad film\tnegative",
        "great movie\tpositive",
        "terrible film\tnegative",
        "good film\tpositive",
        "bad movie\tnegative",
        "great film\tpositive",
        "terrible movie\tnegative",
        "good great\tpositive",
        "bad terrible\tnegative"
    };

    void clean_up(const string& vocab_path, const string& text_path, Index seq)
    {
        error_code error;
        filesystem::remove(vocab_path, error);
        filesystem::remove(text_path, error);
        filesystem::remove(text_path + ".bert_v2_" + to_string(seq) + ".csv", error);
        filesystem::remove(text_path + ".bert_v3_" + to_string(seq) + ".bin", error);
        filesystem::remove_all(text_path + ".cache", error);
    }
}

TEST(TextDatasetMasked, TokenizesAndWiresRoles)
{
    const string vocab_path = write_lines("opennn_bertds_vocab.txt", bert_vocabulary);
    const string text_path  = write_lines("opennn_bertds_text.txt",  labelled_text);

    const Index seq = 8;
    TextDataset dataset(TextDataset::Options{.input_layout = TextDataset::InputLayout::TokensAndMask, .sequence_length = seq});
    load_wordpiece_corpus(dataset, text_path, vocab_path);

    EXPECT_EQ(dataset.get_sequence_length(), seq);
    EXPECT_EQ(dataset.get_samples_number(), Index(labelled_text.size()));

    EXPECT_EQ(dataset.get_features_number("Decoder"), seq);
    EXPECT_EQ(dataset.get_features_number("Input"), seq);
    EXPECT_GE(dataset.get_features_number("Target"), 1);
    EXPECT_EQ(dataset.get_training_tokenizer(VariableRole::Input), nullptr);
    ASSERT_NE(dataset.get_training_tokenizer(VariableRole::Decoder), nullptr);
    EXPECT_EQ(dataset.get_training_tokenizer(VariableRole::Decoder)->get_kind(), "WordPiece");

    const MatrixR& data = dataset.get_data();
    EXPECT_FLOAT_EQ(data(0, 0), 2.0f);
    EXPECT_FLOAT_EQ(data(0, 1), 4.0f);
    EXPECT_FLOAT_EQ(data(0, 2), 5.0f);
    EXPECT_FLOAT_EQ(data(0, 3), 3.0f);
    EXPECT_FLOAT_EQ(data(0, 4), 0.0f);
    EXPECT_FLOAT_EQ(data(0, seq), 1.0f);

    TextDataset cached_dataset(TextDataset::Options{.input_layout = TextDataset::InputLayout::TokensAndMask, .sequence_length = seq});
    load_wordpiece_corpus(cached_dataset, text_path, vocab_path);
    EXPECT_TRUE(cached_dataset.get_data().isApprox(data));

    clean_up(vocab_path, text_path, seq);
}

TEST(TextDatasetMasked, RecordsFollowTheLoadedRowsAndPreserveEmbeddedTabs)
{
    const string vocab = write_lines("opennn_bert_records_vocab.txt", bert_vocabulary);
    const string text = write_lines("opennn_bert_records_text.txt",
        {"text\tlabel", "malformed", "good\tmovie\tpositive", " \tbad", "film\t ", "bad film\tnegative"});
    const ScopeExit cleanup([&] { clean_up(vocab, text, 8); });
    TextDataset dataset({.input_layout = TextDataset::InputLayout::TokensAndMask, .sequence_length = 8});
    dataset.set_has_header(true);
    load_wordpiece_corpus(dataset, text, vocab);
    ASSERT_EQ(dataset.get_samples_number(), 2);

    vector<Index> indices;
    vector<string> texts, labels;
    dataset.for_each_record([&](Index index, const TextDataset::Record& record) {
        indices.push_back(index);
        texts.push_back(record.texts.at(0));
        labels.push_back(record.target);
        return true;
    });
    EXPECT_EQ(indices, (vector<Index>{0, 1}));
    EXPECT_EQ(texts, (vector<string>{"good\tmovie", "bad film"}));
    EXPECT_EQ(labels, (vector<string>{"positive", "negative"}));
}

TEST(TextDatasetMasked, FeedsBertClassifierForward)
{
    const string vocab_path = write_lines("opennn_bertds_vocab2.txt", bert_vocabulary);
    const string text_path  = write_lines("opennn_bertds_text2.txt",  labelled_text);

    const Index seq = 8;
    TextDataset dataset(TextDataset::Options{.input_layout = TextDataset::InputLayout::TokensAndMask, .sequence_length = seq});
    load_wordpiece_corpus(dataset, text_path, vocab_path);

    const Index batch  = dataset.get_samples_number();
    const Index labels = dataset.get_features_number("Target");
    const MatrixR& data = dataset.get_data();

    vector<float> input_ids(size_t(batch * seq));
    vector<float> token_type(size_t(batch * seq));
    for (Index b = 0; b < batch; ++b)
        for (Index s = 0; s < seq; ++s)
        {
            input_ids[size_t(b * seq + s)]  = data(b, s);
            token_type[size_t(b * seq + s)] = data(b, seq + s);
        }

    auto model = Bert::for_sequence_classification(seq, Index(bert_vocabulary.size()),
                                                   8,           2,                  16,
                                                   1, labels);
    model.set_parameters_random();

    ForwardPropagation forward_propagation(batch, &model);
    vector<TensorView> inputs = {
        TensorView(input_ids.data(),  {batch, seq}),
        TensorView(token_type.data(), {batch, seq})
    };
    model.forward_propagate(inputs, forward_propagation, ForwardPropagationMode::Inference);

    const TensorView output = forward_propagation.get_outputs();
    ASSERT_EQ(output.get_shape().get_rank(), 2);
    EXPECT_EQ(output.get_shape()[0], batch);
    EXPECT_EQ(output.get_shape()[1], labels);

    const float* values = output.as<float>();
    for (Index i = 0; i < output.size(); ++i)
        EXPECT_TRUE(isfinite(values[i])) << "non-finite output at " << i;

    clean_up(vocab_path, text_path, seq);
}

TEST(TextDatasetMasked, BertClassifierGradientOnCpu)
{
    const string vocab_path = write_lines("opennn_bertds_vocab3.txt", bert_vocabulary);
    const string text_path  = write_lines("opennn_bertds_text3.txt",  labelled_text);

    const Index seq = 8;
    TextDataset dataset(TextDataset::Options{.input_layout = TextDataset::InputLayout::TokensAndMask, .sequence_length = seq});
    load_wordpiece_corpus(dataset, text_path, vocab_path);

    const Index labels = dataset.get_features_number("Target");

    auto model = Bert::for_sequence_classification(seq, Index(bert_vocabulary.size()),
                                                   8,           2,                  16,
                                                   1, labels);
    model.set_parameters_random();

    Loss loss(&model, &dataset);
    loss.set_error(Loss::Error::CrossEntropy);

    const VectorR gradient = calculate_gradient(loss);
    ASSERT_GT(gradient.size(), 0);
    EXPECT_TRUE(gradient.allFinite());

    clean_up(vocab_path, text_path, seq);
}

TEST(TextDatasetMasked, EvaluationSupportsMultipleInputs)
{
    const string vocab_path = write_lines("opennn_bertds_vocab4.txt", bert_vocabulary);
    const string text_path  = write_lines("opennn_bertds_text4.txt", labelled_text);

    const Index seq = 8;
    TextDataset dataset(TextDataset::Options{.input_layout = TextDataset::InputLayout::TokensAndMask, .sequence_length = seq});
    load_wordpiece_corpus(dataset, text_path, vocab_path);
    dataset.set_sample_roles("Testing");

    const Index labels = dataset.get_features_number("Target");
    auto model = Bert::for_sequence_classification(
        seq, Index(bert_vocabulary.size()), 8, 2, 16, 1, labels);
    model.set_parameters_random();

    Evaluation evaluation(&model, &dataset);
    evaluation.set_batch_size(3);

    const MatrixI confusion = evaluation.calculate_confusion();

    EXPECT_EQ(confusion.rows(), 3);
    EXPECT_EQ(confusion.cols(), 3);
    EXPECT_EQ(confusion.bottomRightCorner(1, 1)(0, 0), dataset.get_samples_number());

    clean_up(vocab_path, text_path, seq);
}

TEST(TextDatasetSequenceToSequence, ShiftedDecoderAndFeatureSelectionsMatchMatrix)
{
    const string path = temp_language_file("opennn_text_pairs.txt",
        "hello world\tbonjour\nhello\tbonne nuit\n");
    const TextDataset::Options options{.task = TextDataset::Task::SequenceToSequence};
    TextDataset matrix(options), binary(options);
    matrix.set_storage_mode(Dataset::StorageMode::Matrix);
    matrix.read_txt(path);
    binary.read_txt(path);
    ASSERT_EQ(matrix.get_sequence_length(), 4);
    ASSERT_EQ(matrix.get_sequence_length(VariableRole::Target), 3);
    EXPECT_EQ(matrix.get_tokenizer(VariableRole::Decoder), matrix.get_tokenizer(VariableRole::Target));
    EXPECT_NE(matrix.get_tokenizer(), matrix.get_tokenizer(VariableRole::Target));
    const MatrixR& data = matrix.get_data();
    EXPECT_FLOAT_EQ(data(0, 4), TextTokenizer::START_INDEX);
    EXPECT_FLOAT_EQ(data(0, 5), data(0, 7));
    EXPECT_FLOAT_EQ(data(0, 6), data(0, 8));
    EXPECT_FLOAT_EQ(data(0, 8), TextTokenizer::END_INDEX);
    EXPECT_FLOAT_EQ(data(0, 9), 0.0f);

    const vector<Index> samples{1, 0};
    for (VariableRole role : {VariableRole::Input, VariableRole::Decoder, VariableRole::Target})
    {
        const vector<Index> all_features = matrix.get_feature_indices(role);
        for (const vector<Index>& features : {all_features, vector<Index>{all_features.back(), all_features.front()}})
        {
            vector<float> actual(samples.size() * features.size() + 1, -99.0f);
            const auto fill = [&](const TextDataset& dataset, float* values)
            {
                if (role == VariableRole::Input) dataset.fill_inputs(samples, features, values, FillMode::Inference);
                else if (role == VariableRole::Decoder) dataset.fill_decoder(samples, features, values, FillMode::Inference);
                else dataset.fill_targets(samples, features, values, FillMode::Inference);
            };
            vector<float> expected(samples.size() * features.size());
            fill(matrix, expected.data());
            fill(binary, actual.data());
            EXPECT_EQ(actual.back(), -99.0f);
            actual.pop_back();
            EXPECT_EQ(actual, expected);
        }
    }
    for (const TextDataset* dataset : {&matrix, &binary})
    {
        float sentinel = -99.0f;
        EXPECT_THROW(dataset->fill_inputs({0}, {999}, &sentinel, FillMode::Inference), std::exception);
        EXPECT_THROW(dataset->fill_inputs({-1}, {0}, &sentinel, FillMode::Inference), std::exception);
        EXPECT_THROW(dataset->fill_inputs({2}, {0}, &sentinel, FillMode::Inference), std::exception);
        EXPECT_FLOAT_EQ(sentinel, -99.0f);
    }
    remove_language_file(path);
}

TEST(TextDatasetClassification, JsonRestoresSplitAndVariableMetadata)
{
    const string path = temp_language_file("opennn_text_roundtrip.txt", sentiment_content);
    for (const auto storage : {Dataset::StorageMode::Matrix, Dataset::StorageMode::BinaryFile})
    {
        TextDataset dataset;
        dataset.set_storage_mode(storage);
        dataset.read_txt(path);
        dataset.set_sample_roles("Training");
        dataset.set_sample_role(0, SampleRole::Testing);
        dataset.set_sample_role(1, SampleRole::None);
        dataset.set_sample_role(2, SampleRole::Validation);
        dataset.set_variable_names({"review", "sentiment"});
        Json saved;
        dataset.to_JSON(saved);
        Json document = saved;
        TextDataset restored;
        restored.from_JSON(document);
        EXPECT_EQ(restored.get_variable_names(), dataset.get_variable_names());
        EXPECT_EQ(restored.get_vocabulary(), dataset.get_vocabulary());
        EXPECT_EQ(restored.get_vocabulary(VariableRole::Target), dataset.get_vocabulary(VariableRole::Target));
        for (SampleRole role : {SampleRole::Training, SampleRole::Validation, SampleRole::Testing, SampleRole::None})
            EXPECT_EQ(restored.get_sample_indices(role), dataset.get_sample_indices(role));
        if (storage == Dataset::StorageMode::Matrix)
            EXPECT_TRUE(restored.get_data().isApprox(dataset.get_data()));

        document["Dataset"]["DataSource"]["Path"] = path + ".missing";
        TextDataset deployment;
        deployment.from_JSON(document);
        EXPECT_EQ(deployment.get_samples_number(), 0);
        EXPECT_TRUE(deployment.get_data().size() == 0);
        EXPECT_EQ(deployment.get_variable_names(), dataset.get_variable_names());
        EXPECT_EQ(deployment.get_vocabulary(), dataset.get_vocabulary());
    }
    remove_language_file(path);
}

TEST(TextDatasetClassification, JsonRejectsChangedClassMappings)
{
    const string name = "opennn_text_changed_labels.txt";
    const string path = temp_language_file(name,
        "same\ta\nsame\ta\nsame\ta\nsame\tb\nsame\tb\nsame\tc\n");
    TextDataset original;
    original.set_storage_mode(Dataset::StorageMode::Matrix);
    original.read_txt(path);
    ASSERT_EQ(original.get_vocabulary(VariableRole::Target), (vector<string>{"a", "b", "c"}));
    Json saved;
    original.to_JSON(saved);
    Json document = saved;

    temp_language_file(name, "same\tc\nsame\tc\nsame\tc\nsame\tb\nsame\tb\nsame\ta\n");
    TextDataset restored;
    EXPECT_THROW(restored.from_JSON(document), std::exception);
    remove_language_file(path);
}

TEST(TextDatasetClassification, JsonFromAChangedCorpusKeepsTheRescannedSamples)
{
    const string name = "opennn_text_changed_samples.txt";
    const string corpus = "same\ta\nsame\ta\nsame\ta\nsame\tb\nsame\tb\nsame\tc\n";
    const string path = temp_language_file(name, corpus);
    TextDataset original;
    original.set_storage_mode(Dataset::StorageMode::Matrix);
    original.read_txt(path);
    original.set_sample_roles("Training");
    original.set_sample_role(5, SampleRole::Testing);
    Json document;
    original.to_JSON(document);

    TextDataset unchanged;
    unchanged.from_JSON(document);
    EXPECT_EQ(unchanged.get_sample_roles(), original.get_sample_roles());

    // Same tokens and labels, one more sample: the saved roles no longer fit the corpus.
    temp_language_file(name, corpus + "same\ta\n");
    TextDataset restored;
    EXPECT_NO_THROW(restored.from_JSON(document));
    ASSERT_EQ(restored.get_samples_number(), 7);
    EXPECT_EQ(ssize(restored.get_sample_roles()), 7);
    EXPECT_EQ(restored.get_data().rows(), 7);
    remove_language_file(path);
}

namespace
{
    const string multi_column_content =
        "id\ttitle\tbody\tlabel\n"
        "r1\tgreat phone\texcellent product works\tGood\n"
        "r2\tterrible battery\tawful screen\tBad\n"
        "r3\tamazing camera\tfantastic value\tGood\n"
        "r4\tbroken charger\tuseless device\tBad\n";

    vector<float> data_row(const TextDataset& dataset, Index sample)
    {
        const MatrixR& data = dataset.get_data();
        const Index length = dataset.get_sequence_length();
        vector<float> row(static_cast<size_t>(length));
        for (Index i = 0; i < length; ++i) row[size_t(i)] = data(sample, i);
        return row;
    }

    vector<float> as_floats(const vector<Index>& ids, Index length)
    {
        vector<float> row(size_t(length), 0.0f);
        for (size_t i = 0; i < ids.size() && Index(i) < length; ++i) row[i] = float(ids[i]);
        return row;
    }
}

TEST(TextDatasetClassification, SampleIdColumnIsSkippedAndKept)
{
    const string path = temp_language_file("opennn_text_ids.txt",
        "r1\tgreat phone excellent product\tGood\n"
        "r2\tterrible battery awful screen\tBad\n"
        "r3\tamazing camera fantastic value\tGood\n"
        "r4\tbroken charger useless device\tBad\n");
    const string plain_path = temp_language_file("opennn_text_ids_plain.txt", sentiment_content);
    TextDataset dataset;
    dataset.set_storage_mode(Dataset::StorageMode::Matrix);
    dataset.set_has_ids(true);
    ASSERT_NO_THROW(dataset.read_txt(path));
    TextDataset plain;
    plain.set_storage_mode(Dataset::StorageMode::Matrix);
    plain.read_txt(plain_path);

    EXPECT_EQ(dataset.get_samples_number(), 4);
    EXPECT_EQ(dataset.get_sample_ids(), (vector<string>{"r1", "r2", "r3", "r4"}));
    EXPECT_EQ(dataset.get_text_columns(), (vector<string>{"variable_2"}));
    EXPECT_TRUE(dataset.get_text_column_markers().empty());
    EXPECT_EQ(dataset.get_vocabulary(), plain.get_vocabulary());
    EXPECT_TRUE(dataset.get_data().isApprox(plain.get_data()));
    remove_language_file(path);
    remove_language_file(plain_path);
}

TEST(TextDatasetClassification, SingleColumnHeaderKeepsLegacyFraming)
{
    const string path = temp_language_file("opennn_text_single_header.txt",
        "review\tsentiment\n" + sentiment_content);
    TextDataset dataset;
    dataset.set_storage_mode(Dataset::StorageMode::Matrix);
    dataset.set_has_header(true);
    dataset.read_txt(path);
    EXPECT_EQ(dataset.get_samples_number(), 4);
    EXPECT_EQ(dataset.get_text_columns(), (vector<string>{"review"}));
    EXPECT_EQ(dataset.get_tokenizer()->get_reserved_tokens(),
              (vector<string>{"[PAD]", "[UNK]", "[START]", "[END]"}));
    EXPECT_EQ(dataset.get_vocabulary(VariableRole::Target), (vector<string>{"bad", "good"}));
    remove_language_file(path);
}

TEST(TextDatasetClassification, SeveralTextColumnsAreFramedWithColumnMarkers)
{
    const string path = temp_language_file("opennn_text_multi.txt", multi_column_content);
    TextDataset dataset;
    dataset.set_storage_mode(Dataset::StorageMode::Matrix);
    dataset.set_has_header(true);
    dataset.set_has_ids(true);
    ASSERT_NO_THROW(dataset.read_txt(path));

    EXPECT_EQ(dataset.get_samples_number(), 4);
    EXPECT_EQ(dataset.get_sample_ids(), (vector<string>{"r1", "r2", "r3", "r4"}));
    EXPECT_EQ(dataset.get_text_columns(), (vector<string>{"title", "body"}));
    EXPECT_EQ(dataset.get_text_column_markers(), (vector<string>{"[title]", "[body]"}));
    EXPECT_EQ(dataset.get_vocabulary(VariableRole::Target), (vector<string>{"bad", "good"}));
    const TextTokenizer* tokenizer = dataset.get_tokenizer();
    EXPECT_EQ(tokenizer->token_to_id("[START]"), 2);
    EXPECT_EQ(tokenizer->token_to_id("[END]"), 3);
    EXPECT_EQ(tokenizer->token_to_id("[title]"), 4);
    EXPECT_EQ(tokenizer->token_to_id("[body]"), 5);

    EXPECT_EQ(dataset.get_sequence_length(), 9);
    const vector<float> expected{2, 4, float(tokenizer->token_to_id("great")), float(tokenizer->token_to_id("phone")),
                                 5, float(tokenizer->token_to_id("excellent")), float(tokenizer->token_to_id("product")),
                                 float(tokenizer->token_to_id("works")), 3};
    EXPECT_EQ(data_row(dataset, 0), expected);
    EXPECT_EQ(as_floats(dataset.encode_text(vector<string>{"great phone", "excellent product works"}), 9), expected);
    EXPECT_THROW(dataset.encode_text(vector<string>{"great phone"}), std::exception);
    remove_language_file(path);
}

TEST(TextDatasetClassification, ColumnsWithoutHeaderAreNamedAndTruncatedFairly)
{
    const string path = temp_language_file("opennn_text_multi_noheader.txt",
        "one two three four five six\tseven\tGood\n"
        "eight\tnine ten eleven\tBad\n");
    TextDataset dataset(TextDataset::Options{.sequence_length = 8});
    dataset.set_storage_mode(Dataset::StorageMode::Matrix);
    dataset.read_txt(path);
    EXPECT_EQ(dataset.get_text_columns(), (vector<string>{"variable_1", "variable_2"}));
    EXPECT_EQ(dataset.get_sequence_length(), 8);
    const TextTokenizer* tokenizer = dataset.get_tokenizer();
    const auto id = [&](const char* token) { return float(tokenizer->token_to_id(token)); };
    EXPECT_EQ(data_row(dataset, 0), (vector<float>{2, id("[variable_1]"), id("one"), id("two"), id("three"),
                                                    id("[variable_2]"), id("seven"), 3}));
    EXPECT_EQ(data_row(dataset, 1), (vector<float>{2, id("[variable_1]"), id("eight"), id("[variable_2]"),
                                                    id("nine"), id("ten"), id("eleven"), 3}));

    TextDataset too_short(TextDataset::Options{.sequence_length = 5});
    EXPECT_THROW(too_short.read_txt(path), std::exception);
    remove_language_file(path);
}

TEST(TextDatasetClassification, RecordsAreReadTheWayTheModelReadsThem)
{
    const string path = temp_language_file("opennn_text_records.csv",
        "id;title;body;label\n"
        "r1;\"great phone; really\";excellent product works;Good\n"
        "r2;terrible battery;awful screen;Bad\n");

    TextDataset dataset;
    dataset.set_storage_mode(Dataset::StorageMode::Matrix);
    dataset.set_separator_name("Semicolon");
    dataset.set_has_header(true);
    dataset.set_has_ids(true);
    ASSERT_NO_THROW(dataset.read_txt(path));

    const vector<TextDataset::Record> records = dataset.read_records();

    ASSERT_EQ(records.size(), size_t(dataset.get_samples_number()));
    EXPECT_EQ(records[0].id, "r1");
    EXPECT_EQ(records[0].texts, (vector<string>{"great phone; really", "excellent product works"}));
    EXPECT_EQ(records[0].target, "Good");
    EXPECT_EQ(records[1].id, "r2");
    EXPECT_EQ(records[1].texts, (vector<string>{"terrible battery", "awful screen"}));

    vector<Index> visited;
    dataset.for_each_record([&](const Index row, const TextDataset::Record&)
    {
        visited.push_back(row);
        return row < 0;
    });
    EXPECT_EQ(visited, (vector<Index>{0}));

    const optional<TextDataset::Record> typed = dataset.split_line("r9;a title;a body", true);
    ASSERT_TRUE(typed.has_value());
    EXPECT_EQ(typed->id, "r9");
    EXPECT_EQ(typed->texts, (vector<string>{"a title", "a body"}));

    const optional<TextDataset::Record> without_id = dataset.split_line("a title;a body", false);
    ASSERT_TRUE(without_id.has_value());
    EXPECT_TRUE(without_id->id.empty());
    EXPECT_EQ(without_id->texts, (vector<string>{"a title", "a body"}));

    EXPECT_FALSE(dataset.split_line("only one text").has_value());

    remove_language_file(path);
}

TEST(TextDatasetClassification, MalformedRecordKeepsItsWholeLine)
{
    const string path = temp_language_file("opennn_text_records_bad.csv",
        "title;body;label\n"
        "great phone;excellent product;Good\n"
        "a line with no fields at all\n");

    TextDataset dataset;
    dataset.set_storage_mode(Dataset::StorageMode::Matrix);
    dataset.set_separator_name("Semicolon");
    dataset.set_has_header(true);

    EXPECT_THROW(dataset.read_txt(path), std::exception);

    const vector<TextDataset::Record> records = dataset.read_records();

    ASSERT_EQ(records.size(), size_t(2));
    EXPECT_EQ(records[0].texts, (vector<string>{"great phone", "excellent product"}));
    EXPECT_EQ(records[0].target, "Good");
    EXPECT_EQ(records[1].texts, (vector<string>{"a line with no fields at all"}));
    EXPECT_TRUE(records[1].target.empty());

    remove_language_file(path);
}

TEST(TextDatasetClassification, SeveralTextColumnsSurviveCacheAndJson)
{
    const string path = temp_language_file("opennn_text_multi_cache.txt", multi_column_content);
    TextDataset dataset;
    dataset.set_has_header(true);
    dataset.set_has_ids(true);
    dataset.read_txt(path);
    TextDataset cached;
    cached.set_has_header(true);
    cached.set_has_ids(true);
    cached.read_txt(path);
    EXPECT_EQ(cached.get_text_columns(), dataset.get_text_columns());
    EXPECT_EQ(cached.get_sample_ids(), dataset.get_sample_ids());
    EXPECT_EQ(cached.get_vocabulary(), dataset.get_vocabulary());

    Json saved;
    dataset.to_JSON(saved);
    Json document = saved;
    TextDataset restored;
    ASSERT_NO_THROW(restored.from_JSON(document));
    EXPECT_EQ(restored.get_text_columns(), dataset.get_text_columns());
    EXPECT_EQ(restored.get_sample_ids(), dataset.get_sample_ids());

    document["Dataset"]["DataSource"]["Path"] = path + ".missing";
    TextDataset deployment;
    deployment.from_JSON(document);
    EXPECT_EQ(deployment.get_text_columns(), dataset.get_text_columns());
    const vector<string> texts{"great phone", "excellent product works"};
    EXPECT_EQ(deployment.encode_text(texts), dataset.encode_text(texts));
    remove_language_file(path);
}

namespace
{
    const string target_first_content =
        "label\ttitle\tbody\n"
        "Good\tgreat phone\texcellent product works\n"
        "Bad\tterrible battery\tawful screen\n"
        "Good\tamazing camera\tfantastic value\n"
        "Bad\tbroken charger\tuseless device\n";

    const string rated_content =
        "id\trating\treview\tlabel\n"
        "r1\t5\tgreat phone excellent product\tGood\n"
        "r2\t1\tterrible battery awful screen\tBad\n"
        "r3\t5\tamazing camera fantastic value\tGood\n"
        "r4\t1\tbroken charger useless device\tBad\n";

    vector<string> column_summary(const TextDataset& dataset)
    {
        vector<string> summary;
        for (const TextDataset::Column& column : dataset.get_columns())
            summary.push_back(column.name + ":" + variable_role_to_string(column.role));
        return summary;
    }
}

TEST(TextDatasetClassification, DeclaredRolesChooseTheTargetColumn)
{
    const string path = temp_language_file("opennn_text_target_first.txt", target_first_content);
    TextDataset dataset;
    dataset.set_storage_mode(Dataset::StorageMode::Matrix);
    dataset.set_has_header(true);
    dataset.set_columns({{"label", VariableRole::Target},
                         {"title", VariableRole::Input},
                         {"body", VariableRole::Input}});
    ASSERT_NO_THROW(dataset.read_txt(path));

    EXPECT_EQ(dataset.get_samples_number(), 4);
    EXPECT_EQ(dataset.get_text_columns(), (vector<string>{"title", "body"}));
    EXPECT_EQ(dataset.get_text_column_markers(), (vector<string>{"[title]", "[body]"}));
    EXPECT_EQ(dataset.get_vocabulary(VariableRole::Target), (vector<string>{"bad", "good"}));
    EXPECT_EQ(column_summary(dataset),
              (vector<string>{"label:Target", "title:Input", "body:Input"}));

    const TextTokenizer* tokenizer = dataset.get_tokenizer();
    EXPECT_EQ(tokenizer->token_to_id("good"), tokenizer->get_unk_id());
    const vector<float> expected{2, float(tokenizer->token_to_id("[title]")),
                                 float(tokenizer->token_to_id("great")), float(tokenizer->token_to_id("phone")),
                                 float(tokenizer->token_to_id("[body]")), float(tokenizer->token_to_id("excellent")),
                                 float(tokenizer->token_to_id("product")), float(tokenizer->token_to_id("works")), 3};
    EXPECT_EQ(data_row(dataset, 0), expected);
    EXPECT_EQ(as_floats(dataset.encode_text(vector<string>{"great phone", "excellent product works"}),
                        dataset.get_sequence_length()), expected);
    remove_language_file(path);
}

TEST(TextDatasetClassification, ColumnsWithRoleNoneAreIgnored)
{
    const string path = temp_language_file("opennn_text_none_columns.txt", rated_content);
    TextDataset dataset;
    dataset.set_storage_mode(Dataset::StorageMode::Matrix);
    dataset.set_has_header(true);
    dataset.set_has_ids(true);
    dataset.set_columns({{"id", VariableRole::None},
                         {"rating", VariableRole::None},
                         {"review", VariableRole::Input},
                         {"label", VariableRole::Target}});
    ASSERT_NO_THROW(dataset.read_txt(path));

    EXPECT_EQ(dataset.get_samples_number(), 4);
    EXPECT_EQ(dataset.get_text_columns(), (vector<string>{"review"}));
    EXPECT_TRUE(dataset.get_text_column_markers().empty());
    EXPECT_EQ(dataset.get_sample_ids(), (vector<string>{"r1", "r2", "r3", "r4"}));

    const TextTokenizer* tokenizer = dataset.get_tokenizer();
    EXPECT_EQ(tokenizer->token_to_id("5"), tokenizer->get_unk_id());
    EXPECT_EQ(tokenizer->token_to_id("r1"), tokenizer->get_unk_id());

    const vector<TextDataset::Record> records = dataset.read_records();
    ASSERT_EQ(records.size(), size_t(4));
    EXPECT_EQ(records[0].id, "r1");
    EXPECT_EQ(records[0].texts, (vector<string>{"great phone excellent product"}));
    EXPECT_EQ(records[0].target, "Good");
    remove_language_file(path);
}

TEST(TextDatasetClassification, ColumnRolesKeyTheCacheAndTravelInJson)
{
    const string path = temp_language_file("opennn_text_roles_cache.txt", rated_content);
    TextDataset positional;
    positional.set_has_header(true);
    positional.set_has_ids(true);
    positional.read_txt(path);
    EXPECT_EQ(positional.get_text_columns(), (vector<string>{"rating", "review"}));

    TextDataset declared;
    declared.set_has_header(true);
    declared.set_has_ids(true);
    declared.set_columns({{"id", VariableRole::None},
                          {"rating", VariableRole::None},
                          {"review", VariableRole::Input},
                          {"label", VariableRole::Target}});
    declared.read_txt(path);
    EXPECT_EQ(declared.get_text_columns(), (vector<string>{"review"}));
    EXPECT_NE(declared.get_vocabulary(), positional.get_vocabulary());

    TextDataset cached;
    cached.set_has_header(true);
    cached.set_has_ids(true);
    cached.set_columns(declared.get_columns());
    cached.read_txt(path);
    EXPECT_EQ(column_summary(cached), column_summary(declared));
    EXPECT_EQ(cached.get_vocabulary(), declared.get_vocabulary());

    Json saved;
    declared.to_JSON(saved);
    Json document = saved;
    TextDataset restored;
    ASSERT_NO_THROW(restored.from_JSON(document));
    EXPECT_EQ(column_summary(restored), column_summary(declared));

    document["Dataset"]["DataSource"]["Path"] = path + ".missing";
    TextDataset deployment;
    deployment.from_JSON(document);
    EXPECT_EQ(deployment.get_text_columns(), (vector<string>{"review"}));
    remove_language_file(path);
}

TEST(TextDatasetClassification, RenamedColumnsRebuildTheCachedMarkers)
{
    for (const bool has_header : {false, true})
    {
        const string header = has_header ? "\t\" body \"\tlabel\n" : "";
        const string path = temp_language_file("opennn_text_renamed_columns.txt",
            header + "first\tgood movie\tpositive\nsecond\tbad film\tnegative\n");
        const ScopeExit cleanup([&] { remove_language_file(path); });
        for (const string name : {"title", "", "", "headline", "title"})
        {
            TextDataset dataset;
            dataset.set_has_header(has_header);
            dataset.set_columns({{name, VariableRole::Input}, {"review", VariableRole::Input},
                                 {"label", VariableRole::Target}});
            dataset.read_txt(path);
            const string first = name.empty() ? "variable_1" : name;
            const string second = has_header ? "body" : "review";
            EXPECT_EQ(dataset.get_text_columns(), (vector<string>{first, second}));
            const auto* tokenizer = dataset.get_tokenizer();
            ASSERT_NE(tokenizer, nullptr);
            EXPECT_EQ(tokenizer->token_to_id("[" + first + "]"), 4);
            EXPECT_EQ(tokenizer->token_to_id("[" + second + "]"), 5);
        }
    }
}

TEST(TextDatasetClassification, LegacyColumnNamesFallBackToThePositionalLayout)
{
    Json names = Json::make_object();
    names.set("TextColumns", json_array(vector<string>{"title", "body"}));
    EXPECT_TRUE(TextDataset::columns_from_JSON(&names).empty());

    Json roles = Json::make_object();
    Json array = Json::make_array();
    Json item = Json::make_object();
    item.set("Name", Json("label"));
    item.set("Role", Json("Target"));
    array.push_back(std::move(item));
    roles.set("TextColumns", std::move(array));

    const vector<TextDataset::Column> parsed = TextDataset::columns_from_JSON(&roles);
    ASSERT_EQ(parsed.size(), size_t(1));
    EXPECT_EQ(parsed[0].name, "label");
    EXPECT_EQ(parsed[0].role, VariableRole::Target);
}

TEST(TextDatasetClassification, ColumnRolesNeedExactlyOneTarget)
{
    TextDataset dataset;
    EXPECT_THROW(dataset.set_columns({{"first", VariableRole::Target},
                                      {"second", VariableRole::Target}}), std::exception);

    const string path = temp_language_file("opennn_text_no_target.txt", target_first_content);
    dataset.set_has_header(true);
    dataset.set_columns({{"label", VariableRole::Input},
                         {"title", VariableRole::Input},
                         {"body", VariableRole::Input}});
    EXPECT_THROW(dataset.read_txt(path), std::exception);
    remove_language_file(path);
}

namespace
{
void check_resident_text_matrix(TextDataset& dataset)
{
    const vector<Index> samples{2, 0};
    for (const Type precision : {Type::FP32, Type::BF16})
    {
        if (precision == Type::BF16 && device::cuda_compute_capability() < 80) continue;
        SCOPED_TRACE(precision == Type::FP32 ? "FP32" : "BF16");
        Configuration::instance().set(Device::CUDA, precision);
        dataset.enable_device_residency();
        ASSERT_TRUE(dataset.is_device_resident());
        Batch batch(Index(samples.size()), &dataset, Configuration::instance().resolve());
        batch.fill(samples, dataset.get_feature_selection(), FillMode::Inference);
        EXPECT_EQ(batch.device_gather.has_value(), dataset.get_shape(VariableRole::Decoder).empty());
        batch.upload_to_device_batch_async(batch, device::get_transfer_stream());
        batch.wait_h2d_on_compute_stream();
        const DeviceStream stream = device::get_compute_stream();
        for (VariableRole role : {VariableRole::Input, VariableRole::Decoder, VariableRole::Target})
        {
            const vector<Index> features = dataset.get_feature_indices(role);
            if (features.empty()) continue;
            const BatchSlot& slot = role == VariableRole::Input ? batch.input
                                  : role == VariableRole::Decoder ? batch.decoder : batch.target;
            vector<float> actual(size_t(slot.shape.size()));
            copy_device_to_host_float(slot.buffer.data(), slot.type, slot.shape.size(), actual.data(), stream);
            device::synchronize(stream);
            vector<float> expected(samples.size() * features.size());
            if (role == VariableRole::Input) dataset.fill_inputs(samples, features, expected.data(), FillMode::Inference);
            else if (role == VariableRole::Decoder) dataset.fill_decoder(samples, features, expected.data(), FillMode::Inference);
            else dataset.fill_targets(samples, features, expected.data(), FillMode::Inference);
            for (size_t i = 0; i < expected.size(); ++i)
                EXPECT_FLOAT_EQ(actual[i], expected[i]);
        }
    }
}
}

TEST(TextDataset, CudaResidentMatricesPreserveTokenAndMaskLayouts)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    const ScopeExit reset_configuration([] { Configuration::instance().set(Device::CPU, Type::FP32); });
    const filesystem::path corpus = write_text_generation_file("opennn_resident_text.txt",
        "zero one two three four five six seven eight nine ten eleven");
    TextDataset next_token(TextDataset::Options{.task = TextDataset::Task::NextToken, .sequence_length = 3});
    next_token.set_storage_mode(Dataset::StorageMode::Matrix);
    next_token.read_txt(corpus);
    ASSERT_EQ(next_token.get_data().cols(), 6);
    next_token.set_sample_roles("Training");
    next_token.set_sample_role(2, SampleRole::Testing);
    ASSERT_NE(next_token.get_training_tokenizer(), next_token.get_tokenizer());
    check_resident_text_matrix(next_token);

    const string vocabulary = write_lines("opennn_resident_wordpiece_vocab.txt", bert_vocabulary);
    const string text = write_lines("opennn_resident_wordpiece_text.txt", labelled_text);
    TextDataset masked(TextDataset::Options{.input_layout = TextDataset::InputLayout::TokensAndMask, .sequence_length = 8});
    load_wordpiece_corpus(masked, text, vocabulary);
    check_resident_text_matrix(masked);
    remove_text_generation_files(corpus);
    clean_up(vocabulary, text, 8);
}

TEST(TextDatasetClassification, WordsOutsideTrainingAreReadAsUnknown)
{
    const string path = temp_language_file("opennn_text_training_vocabulary.txt",
        "good phone good screen\tGood\n"
        "bad phone bad screen\tBad\n"
        "good battery\tGood\n"
        "bad battery\tBad\n"
        "zebra phone\tGood\n");
    const ScopeExit cleanup([&] { remove_language_file(path); });
    for (const auto storage : {Dataset::StorageMode::Matrix, Dataset::StorageMode::BinaryFile})
    {
        TextDataset dataset;
        dataset.set_storage_mode(storage);
        dataset.read_txt(path);
        dataset.set_sample_roles("Training");
        dataset.set_sample_role(4, SampleRole::Testing);

        const TextTokenizer* tokenizer = dataset.get_tokenizer();
        const Index unknown = tokenizer->get_unk_id();
        const Index zebra = tokenizer->token_to_id("zebra");
        const Index phone = tokenizer->token_to_id("phone");
        ASSERT_NE(zebra, unknown);

        const vector<Index> features = dataset.get_feature_indices(VariableRole::Input);
        vector<float> tokens(features.size());
        dataset.fill_inputs({4}, features, tokens.data(), FillMode::Inference);
        EXPECT_EQ(tokens[1], float(unknown));
        EXPECT_EQ(tokens[2], float(phone));
        EXPECT_EQ(dataset.encode_text(vector<string>{"zebra phone"})[1], unknown);
        if (storage == Dataset::StorageMode::Matrix)
            EXPECT_EQ(dataset.get_data()(4, 1), float(zebra));

        const TextTokenizer* training_tokenizer = dataset.get_training_tokenizer();
        EXPECT_EQ(training_tokenizer->get_vocabulary_size(), tokenizer->get_vocabulary_size());
        EXPECT_EQ(training_tokenizer->token_to_id("zebra"), unknown);
        EXPECT_EQ(training_tokenizer->token_to_id("phone"), phone);

        Json saved;
        dataset.to_JSON(saved);
        Json document = saved;
        TextDataset restored;
        restored.from_JSON(document);
        vector<float> restored_tokens(features.size());
        restored.fill_inputs({4}, features, restored_tokens.data(), FillMode::Inference);
        EXPECT_EQ(restored_tokens, tokens);

        dataset.set_sample_role(4, SampleRole::Training);
        dataset.fill_inputs({4}, features, tokens.data(), FillMode::Inference);
        EXPECT_EQ(tokens[1], float(zebra));
        EXPECT_EQ(dataset.get_training_tokenizer(), tokenizer);
    }
}

TEST(TextDatasetClassification, MinimumFrequencyCountsTrainingSamplesOnly)
{
    const string path = temp_language_file("opennn_text_training_frequency.txt",
        "rare common\tGood\n"
        "common\tBad\n"
        "common\tGood\n"
        "rare common\tBad\n");
    const ScopeExit cleanup([&] { remove_language_file(path); });
    TextDataset dataset(TextDataset::Options{.minimum_token_frequency = 2});
    dataset.read_txt(path);
    dataset.set_sample_roles("Training");
    dataset.set_sample_role(3, SampleRole::Testing);

    const TextTokenizer* tokenizer = dataset.get_tokenizer();
    const Index rare = tokenizer->token_to_id("rare");
    ASSERT_NE(rare, tokenizer->get_unk_id());

    const vector<Index> features = dataset.get_feature_indices(VariableRole::Input);
    vector<float> tokens(features.size());
    dataset.fill_inputs({0}, features, tokens.data(), FillMode::Inference);
    EXPECT_EQ(tokens[1], float(tokenizer->get_unk_id()));
    EXPECT_EQ(tokens[2], float(tokenizer->token_to_id("common")));

    dataset.set_sample_role(3, SampleRole::Training);
    dataset.fill_inputs({0}, features, tokens.data(), FillMode::Inference);
    EXPECT_EQ(tokens[1], float(rare));
}

TEST(TextDatasetNextToken, WordsOutsideTrainingAreReadAsUnknown)
{
    const filesystem::path path = write_text_generation_file("opennn_text_generation_training_vocabulary.txt",
        "alpha beta gamma delta alpha beta gamma delta alpha beta gamma omega");
    const ScopeExit cleanup([&] { remove_text_generation_files(path); });
    TextDataset dataset(TextDataset::Options{.task = TextDataset::Task::NextToken, .sequence_length = 3});
    dataset.read_txt(path);
    dataset.set_sample_roles("Training");
    dataset.set_sample_role(2, SampleRole::Testing);

    // "delta" only ever appears as the last target token of a Training sample.
    const TextTokenizer* tokenizer = dataset.get_tokenizer();
    const vector<Index> features = dataset.get_feature_indices(VariableRole::Target);
    vector<float> targets(features.size());
    dataset.fill_targets({0}, features, targets.data(), FillMode::Inference);
    EXPECT_EQ(targets.back(), float(tokenizer->token_to_id("delta")));
    dataset.fill_targets({2}, features, targets.data(), FillMode::Inference);
    EXPECT_EQ(targets.back(), float(tokenizer->get_unk_id()));
    EXPECT_EQ(dataset.get_training_tokenizer(VariableRole::Target)->token_to_id("omega"), tokenizer->get_unk_id());
}

TEST(TextDatasetSequenceToSequence, WordsOutsideTrainingAreReadAsUnknown)
{
    const string path = temp_language_file("opennn_text_pairs_training_vocabulary.txt",
        "hello world\tbonjour monde\n"
        "hello\tbonjour\n"
        "world\tmonde\n"
        "hello friend\tbonjour ami\n");
    const ScopeExit cleanup([&] { remove_language_file(path); });
    TextDataset dataset(TextDataset::Options{.task = TextDataset::Task::SequenceToSequence});
    dataset.read_txt(path);
    dataset.set_sample_roles("Training");
    dataset.set_sample_role(3, SampleRole::Testing);

    const auto fill = [&](VariableRole role)
    {
        const vector<Index> features = dataset.get_feature_indices(role);
        vector<float> tokens(features.size());
        if (role == VariableRole::Input) dataset.fill_inputs({3}, features, tokens.data(), FillMode::Inference);
        else if (role == VariableRole::Decoder) dataset.fill_decoder({3}, features, tokens.data(), FillMode::Inference);
        else dataset.fill_targets({3}, features, tokens.data(), FillMode::Inference);
        return tokens;
    };
    const TextTokenizer* input_tokenizer = dataset.get_tokenizer();
    const TextTokenizer* target_tokenizer = dataset.get_tokenizer(VariableRole::Target);
    EXPECT_EQ(fill(VariableRole::Input)[2], float(input_tokenizer->get_unk_id()));
    EXPECT_EQ(fill(VariableRole::Decoder)[2], float(target_tokenizer->get_unk_id()));
    EXPECT_EQ(fill(VariableRole::Target)[0], float(target_tokenizer->token_to_id("bonjour")));
    EXPECT_EQ(fill(VariableRole::Target)[1], float(target_tokenizer->get_unk_id()));
}

TEST(TextDatasetMasked, BinaryLabelsKeepBothClassesAndTheirNames)
{
    // '1'/'2' is the Yelp and Amazon polarity convention; 'good'/'poor' used to give one
    // class for every row and '+'/'-' the right targets under swapped names.
    const string vocab_path = write_lines("opennn_bert_binary_vocab.txt", bert_vocabulary);
    const vector<pair<string, string>> pairs = {{"1", "2"}, {"good", "poor"}, {"+", "-"}, {"positive", "negative"}};
    for (size_t p = 0; p < pairs.size(); ++p)
    {
        const auto& [first, second] = pairs[p];
        SCOPED_TRACE(first + "/" + second);
        const string text_path = write_lines(format("opennn_bert_binary_text_{}.txt", p),
            {"good movie\t" + first, "bad film\t" + second, "great movie\t" + first, "terrible film\t" + second});
        TextDataset dataset(TextDataset::Options{.input_layout = TextDataset::InputLayout::TokensAndMask, .sequence_length = 6});
        load_wordpiece_corpus(dataset, text_path, vocab_path);
        const vector<string>& labels = dataset.get_vocabulary(VariableRole::Target);
        ASSERT_EQ(labels.size(), 2);
        if (first == "positive")
            EXPECT_EQ(labels, (vector<string>{"negative", "positive"}));
        const Index target = dataset.get_feature_indices(VariableRole::Target).front();
        const MatrixR& data = dataset.get_data();
        EXPECT_NE(data(0, target), data(1, target));
        for (Index sample = 0; sample < 4; ++sample)
            EXPECT_EQ(labels[size_t(data(sample, target))], sample % 2 == 0 ? first : second);
        error_code error;
        filesystem::remove(text_path, error);
        filesystem::remove_all(text_path + ".cache", error);
    }
    error_code error;
    filesystem::remove(vocab_path, error);
}

TEST(TextDatasetClassification, RareClassesAreNotPrunedLikeWords)
{
    const string path = temp_language_file("opennn_text_rare_class.txt",
        "good phone\tpositive\ngood screen\tpositive\ngood battery\tpositive\n"
        "bad phone\tnegative\nbad screen\tnegative\nbad battery\tnegative\n"
        "plain phone\tneutral\n");
    const ScopeExit cleanup([&] { remove_language_file(path); });
    TextDataset dataset(TextDataset::Options{.maximum_vocabulary_size = 5, .minimum_token_frequency = 3});
    dataset.set_storage_mode(Dataset::StorageMode::Matrix);
    ASSERT_NO_THROW(dataset.read_txt(path));
    EXPECT_EQ(dataset.get_vocabulary(VariableRole::Target),
              (vector<string>{"negative", "positive", "neutral"}));
    const vector<Index> targets = dataset.get_feature_indices(VariableRole::Target);
    ASSERT_EQ(targets.size(), 3);
    EXPECT_EQ(dataset.get_data()(6, targets[2]), 1.0f);
    EXPECT_EQ(dataset.get_data()(6, targets[0]) + dataset.get_data()(6, targets[1]), 0.0f);
}

TEST(TextDatasetClassification, CacheBelongsToItsSourceFile)
{
    const filesystem::path root = filesystem::temp_directory_path() / "opennn_text_cache_source";
    error_code error;
    filesystem::remove_all(root, error);
    filesystem::create_directories(root / "a");
    filesystem::create_directories(root / "b");
    const ScopeExit cleanup([&] { error_code ignored; filesystem::remove_all(root, ignored); });
    const auto write = [](const filesystem::path& path, const string& content)
    {
        ofstream file(path, ios::binary);
        file << content;
    };
    const auto read_labels = [&](const filesystem::path& path)
    {
        TextDataset dataset;
        dataset.set_cache_directory(root / "cache");
        dataset.read_txt(path);
        return dataset.get_vocabulary(VariableRole::Target);
    };

    // Two projects reading files of the same name share one cache folder.
    write(root / "a" / "corpus.txt", "alpha beta\tcat\nalpha gamma\tdog\nalpha delta\tdog\n");
    write(root / "b" / "corpus.txt", "omega beta\tred\nomega gamma\tblue\nomega delta\tblue\n");
    EXPECT_EQ(read_labels(root / "a" / "corpus.txt"), (vector<string>{"dog", "cat"}));
    EXPECT_EQ(read_labels(root / "b" / "corpus.txt"), (vector<string>{"blue", "red"}));

    // A replaced source whose timestamp is older than the cache (mv, cp -p, unzip).
    const filesystem::path source = root / "a" / "corpus.txt";
    const auto old_time = filesystem::last_write_time(source);
    write(source, "alpha beta\tsun\nalpha gamma\tsun\nalpha delta\tmoon\n");
    filesystem::last_write_time(source, old_time - chrono::hours(1));
    EXPECT_EQ(read_labels(source), (vector<string>{"sun", "moon"}));
}

TEST(TextDatasetClassification, StorageSwitchesAfterReadingKeepWorking)
{
    const string path = temp_language_file("opennn_text_storage_switches.txt", sentiment_content);
    const ScopeExit cleanup([&] { remove_language_file(path); });
    const auto tokens = [](const TextDataset& dataset)
    {
        const vector<Index> features = dataset.get_feature_indices(VariableRole::Input);
        vector<float> values(3 * features.size());
        dataset.fill_inputs({0, 1, 3}, features, values.data(), FillMode::Inference);
        return values;
    };

    TextDataset matrix;
    matrix.set_storage_mode(Dataset::StorageMode::Matrix);
    matrix.read_txt(path);
    matrix.set_sample_roles("Training");
    const vector<float> expected = tokens(matrix);

    // Set before reading, the records stay in memory so the dataset can become resident.
    TextDataset resident;
    resident.set_storage_mode(Dataset::StorageMode::GPUPersistantData);
    resident.read_txt(path);
    resident.set_sample_roles("Training");
    EXPECT_GT(resident.get_data().size(), 0);
    EXPECT_EQ(tokens(resident), expected);

    // A Matrix read has no cache: GPUPersistantData keeps its rows, BinaryFile is refused.
    matrix.set_storage_mode(Dataset::StorageMode::GPUPersistantData);
    EXPECT_EQ(tokens(matrix), expected);
    EXPECT_THROW(matrix.set_storage_mode(Dataset::StorageMode::BinaryFile), runtime_error);
    EXPECT_EQ(tokens(matrix), expected);

    if (device::has_cuda_device())
    {
        const ScopeExit reset_configuration([] { Configuration::instance().set(Device::CPU, Type::FP32); });
        Configuration::instance().set(Device::CUDA, Type::FP32);
        resident.enable_device_residency();
        EXPECT_TRUE(resident.is_device_resident());
    }
}

TEST(TextDataset, TruncatedInputsKeepTheirEndToken)
{
    const string vocab_path = write_lines("opennn_bert_truncation_vocab.txt", bert_vocabulary);
    const string text_path = write_lines("opennn_bert_truncation_text.txt",
        {"good movie great film\tpositive", "bad film\tnegative"});
    TextDataset masked(TextDataset::Options{.input_layout = TextDataset::InputLayout::TokensAndMask, .sequence_length = 4});
    load_wordpiece_corpus(masked, text_path, vocab_path);
    EXPECT_EQ(data_row(masked, 0), (vector<float>{2, 4, 5, 3}));
    for (Index i = 0; i < 4; ++i)
        EXPECT_EQ(masked.get_data()(0, 4 + i), 1.0f);
    clean_up(vocab_path, text_path, 4);

    const string path = temp_language_file("opennn_text_truncation.txt", "alpha beta gamma\tGood\nbeta\tBad\n");
    const ScopeExit cleanup([&] { remove_language_file(path); });
    TextDataset tokens(TextDataset::Options{.sequence_length = 3});
    tokens.set_storage_mode(Dataset::StorageMode::Matrix);
    tokens.read_txt(path);
    const TextTokenizer* tokenizer = tokens.get_tokenizer();
    EXPECT_EQ(data_row(tokens, 0), (vector<float>{2.0f, float(tokenizer->token_to_id("alpha")), 3.0f}));
}
