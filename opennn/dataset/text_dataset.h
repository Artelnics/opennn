// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/dataset/dataset.h"
#include "opennn/core/io_utilities.h"
#include "opennn/network/operators/tokenizer_operator.h"

#include <mutex>

namespace opennn
{

class TextDataset final : public Dataset
{
public:
    enum class Task { Classification, SequenceToSequence, NextToken };
    enum class InputLayout { Tokens, TokensAndMask };

    struct Options
    {
        Task task = Task::Classification;
        InputLayout input_layout = InputLayout::Tokens;
        Index sequence_length = 0;
        Index maximum_vocabulary_size = 20000;
        Index minimum_token_frequency = 1;
    };

    TextDataset();
    explicit TextDataset(Options);

    const Options& get_options() const noexcept { return options; }
    void read_txt(const filesystem::path&);
    void set_tokenizer(unique_ptr<TokenizerOperator>, VariableRole = VariableRole::Input);
    const TokenizerOperator* get_tokenizer(VariableRole = VariableRole::Input) const noexcept;
    const vector<string>& get_vocabulary(VariableRole = VariableRole::Input) const noexcept;
    Index get_vocabulary_size(VariableRole role = VariableRole::Input) const noexcept
    {
        return Index(get_vocabulary(role).size());
    }
    Index get_sequence_length(VariableRole role = VariableRole::Input) const
    {
        const Shape& shape = get_shape(role);
        return shape.empty() ? 0 : shape.size();
    }

    // One entry per field of the data file, in file order. Role::Input feeds the
    // network, Role::Target carries the class and Role::None is ignored; the
    // identifier column, when there is one, is the first field and has_sample_ids
    // tells the reader to keep it. An empty vector means the positional default:
    // identifier first, target last, every other field an input.
    struct Column
    {
        string name;
        VariableRole role = VariableRole::Input;

        friend bool operator==(const Column&, const Column&) = default;
    };

    const vector<Column>& get_columns() const noexcept { return columns; }
    void set_columns(vector<Column>);
    static vector<Column> columns_from_JSON(const Json*);

    vector<string> get_text_columns() const;
    vector<string> get_text_column_markers() const;
    vector<Index> encode_text(span<const string> texts) const;

    struct Record
    {
        string id;
        vector<string> texts;
        string target;
    };

    void for_each_record(const function<bool(Index, const Record&)>&) const;
    vector<Record> read_records() const;

    optional<Record> split_line(string_view line, bool with_id = true) const;

    // The tokenizer the network keeps: words absent from the Training samples are
    // renamed [unused_N], so that the network reads them as [UNK].
    const TokenizerOperator* get_training_tokenizer() const override { return get_training_tokenizer(VariableRole::Input); }
    const TokenizerOperator* get_training_tokenizer(VariableRole) const override;
    bool supports_bf16_inputs() const override { return options.input_layout == InputLayout::TokensAndMask; }
    VectorI calculate_target_distribution() const override;

    using Dataset::set_storage_mode;
    void set_storage_mode(StorageMode) override;
    void enable_device_residency() override;
    void to_JSON(JsonWriter&) const override;
    void from_JSON(const JsonDocument&) override;

    void fill_inputs(const vector<Index>&, const vector<Index>&, float*, FillMode,
                     ColumnContiguity = ColumnContiguity::Unknown) const override;
    void fill_targets(const vector<Index>&, const vector<Index>&, float*, FillMode,
                      ColumnContiguity = ColumnContiguity::Unknown) const override;
    void fill_decoder(const vector<Index>&, const vector<Index>&, float*, FillMode,
                      ColumnContiguity = ColumnContiguity::Unknown) const override;

    void fill_batch(Batch&, const vector<Index>&, const FeatureSelection&, FillMode) const override;

private:
    struct Segment
    {
        VariableRole role;
        Index length;
        Index offset;
        Index prefix = -1;
    };

    struct Documents
    {
        vector<Column> columns;
        vector<vector<string>> input;
        vector<vector<Index>> input_lengths;
        vector<vector<string>> target;
        vector<string> ids;
    };

    // Maps every token id to itself, or to [UNK] when the token occurs fewer than
    // minimum_token_frequency times in the Training samples. Empty when nothing changes.
    struct TrainingVocabulary
    {
        vector<Index> ids;
        unique_ptr<TokenizerOperator> tokenizer;
    };

    VariableRole token_role() const noexcept;
    void configure(Index samples, Index input_length, Index target_length);
    void load_documents(Documents&) const;
    void prepare_tokenizer();
    vector<Index> encode_input(span<const string> tokens, span<const Index> lengths, Index length) const;
    void build_labels(const vector<vector<string>>&);
    void read_rows();
    void read_corpus();
    bool uses_cache() const noexcept;
    void store_matrix_record(Index, span<const int32_t>);
    void write_records(Index, const function<void(Index, span<int32_t>)>&);
    void read_sequences(VariableRole, const vector<Index>&, const vector<Index>&,
                        float*, ColumnContiguity) const;
    void fill_sequences(VariableRole, const vector<Index>&, const vector<Index>&,
                        float*, ColumnContiguity) const;
    void on_sample_roles_changed() noexcept override;
    TrainingVocabulary fit_training_vocabulary(const TokenizerOperator&, VariableRole) const;
    const TrainingVocabulary& get_training_vocabulary(VariableRole) const;
    void write_configuration(JsonWriter&) const;
    void read_configuration(const Json*);
    bool load_cache(const filesystem::path&);
    void save_cache(const filesystem::path&) const;

    Options options;
    unique_ptr<TokenizerOperator> tokenizer;
    unique_ptr<TokenizerOperator> target_tokenizer;
    bool fixed_vocabulary = false;
    bool fixed_target_vocabulary = false;
    string tokenizer_identity;
    string target_tokenizer_identity;
    vector<string> labels;
    vector<Column> columns;
    vector<Segment> segments;
    Index record_tokens = 0;
    filesystem::path cache_path;
    mutable FileReader cache_reader;

    mutable std::mutex training_vocabulary_mutex;
    mutable TrainingVocabulary input_training_vocabulary;
    mutable TrainingVocabulary target_training_vocabulary;
    mutable bool training_vocabulary_valid = false;
};

}
