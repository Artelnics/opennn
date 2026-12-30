// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/dataset/batch.h"
#include "opennn/core/tensor_types.h"
#include "opennn/core/enum_map.h"
#include "opennn/core/scaling.h"
#include "opennn/core/string_utilities.h"
#include "opennn/core/variable.h"

namespace opennn
{

enum class SampleRole{Training, Validation, Testing, None};

inline const EnumMap<SampleRole>& sample_role_map()
{
    static const EnumMap<SampleRole> map{
        {SampleRole::Training,   "Training"},
        {SampleRole::Validation, "Validation"},
        {SampleRole::Testing,    "Testing"},
        {SampleRole::None,       "None"}
    };
    return map;
}

inline const string& sample_role_to_string(SampleRole role)
{
    return sample_role_map().to_string(role);
}

inline SampleRole string_to_sample_role(string_view name)
{
    if (name == "0") return SampleRole::Training;
    if (name == "1") return SampleRole::Validation;
    if (name == "2") return SampleRole::Testing;
    if (name == "3") return SampleRole::None;
    return sample_role_map().from_string(name);
}

enum class Shuffle { No, Yes };

class TextTokenizer;

class Dataset
{

public:

    enum class Codification { UTF8, SHIFT_JIS };

    virtual ~Dataset() = default;

    enum class Separator{Space, Tab, Comma, Semicolon};
    enum class StorageMode{Matrix, BinaryFile, GPUPersistantData};

    virtual Index get_samples_number() const noexcept { return ssize(sample_roles); }

    Index get_samples_number(SampleRole role_type) const { return ranges::count(active_sample_roles(), role_type); }
    Index get_samples_number(string_view role) const { return get_samples_number(string_to_sample_role(role)); }

    Index get_used_samples_number() const { return get_samples_number() - get_samples_number(SampleRole::None); }

    vector<Index> get_sample_indices(SampleRole) const;
    vector<Index> get_sample_indices(string_view role) const { return get_sample_indices(string_to_sample_role(role)); }

    vector<Index> get_used_sample_indices() const;

    const vector<SampleRole>& get_sample_roles() const noexcept { return sample_roles; }

    void set_fold_split(const vector<Index>& training, const vector<Index>& validation);
    void clear_fold_split() noexcept { on_sample_roles_changed(); fold_split_roles.reset(); }

    static constexpr Index MAX_AUGMENTATION_FACTOR = 10;

    void set_augmentation_epoch(Index);
    Index get_augmentation_epoch() const noexcept { return augmentation_epoch; }

    // Augmented copies trained per Training sample and epoch; 0 without augmentation.
    virtual Index get_augmentation_factor() const { return 0; }

    // Training samples followed by their augmented copies. Copy c of sample s is
    // addressed as s + c * get_samples_number(); copy 0 is the original sample.
    vector<Index> get_augmented_sample_indices() const;
    Index get_augmented_samples_number() const
    {
        return get_samples_number(SampleRole::Training) * (1 + get_augmentation_factor());
    }

    Index get_variables_number() const noexcept { return variables.size(); }
    Index get_variables_number(VariableRole) const;
    Index get_variables_number(string_view role) const { return get_variables_number(string_to_variable_role(role)); }
    Index get_used_variables_number() const;

    const vector<Variable>& get_variables() const noexcept { return variables; }
    vector<Variable> get_variables(VariableRole) const;
    vector<Variable> get_variables(string_view role) const { return get_variables(string_to_variable_role(role)); }

    Index get_variable_index(const string&) const;
    Index get_variable_index(const Index) const;

    vector<Index> get_variable_indices(VariableRole) const;
    vector<Index> get_variable_indices(string_view role) const { return get_variable_indices(string_to_variable_role(role)); }
    vector<Index> get_used_variables_indices() const;

    vector<string> get_variable_names() const;
    vector<string> get_variable_names(VariableRole) const;
    vector<string> get_variable_names(string_view role) const { return get_variable_names(string_to_variable_role(role)); }

    VariableType get_variable_type(const Index index) const { return variables[index].type; }

    Index get_features_number() const;
    Index get_features_number(VariableRole) const;
    Index get_features_number(string_view role) const { return get_features_number(string_to_variable_role(role)); }

    vector<string> get_feature_names() const;
    vector<string> get_feature_names(VariableRole) const;
    vector<string> get_feature_names(string_view role) const { return get_feature_names(string_to_variable_role(role)); }

    virtual vector<Variable> get_model_input_variables() const
    {
        return get_variables(VariableRole::Input);
    }

    virtual vector<Variable> get_model_target_variables() const
    {
        return get_variables(VariableRole::Target);
    }

    virtual bool sample_order_matters() const noexcept { return false; }

    virtual MatrixR calculate_input_target_correlation_values() const { throw runtime_error("Dataset does not support input-target correlations."); }
    virtual FeatureScaling calculate_used_feature_scaling(VariableRole) const;

    vector<vector<Index>> get_feature_indices() const;
    vector<Index> get_feature_indices(const Index) const;
    vector<Index> get_feature_indices(VariableRole) const;
    vector<Index> get_feature_indices(string_view role) const { return get_feature_indices(string_to_variable_role(role)); }
    vector<Index> get_used_feature_indices() const;

    Shape get_shape(VariableRole) const;
    Shape get_shape(string_view role) const { return get_shape(string_to_variable_role(role)); }

    void get_batches(const vector<Index>&, Index, Shuffle, vector<vector<Index>>&,
                     optional<unsigned> shuffle_seed = nullopt) const;

    const vector<vector<string>>& get_data_file_preview() const noexcept { return data_file_preview; }

    const filesystem::path& get_data_path() const noexcept { return data_path; }

    void set_cache_directory(const filesystem::path& new_cache_directory) { cache_directory = new_cache_directory; }

    StorageMode get_storage_mode() const noexcept { return storage_mode; }
    string get_storage_mode_string() const;

    string get_separator_string() const;
    string get_separator_name() const;

    string get_codification_string() const;

    bool get_display() const noexcept { return display; }

    bool is_empty() const noexcept { return get_samples_number() == 0; }

    Shape get_input_shape() const noexcept { return input_shape; }
    Shape get_target_shape() const noexcept { return target_shape; }
    // Batch::get_inputs places a decoder before the primary input when one is present.
    Index get_input_source_index() const noexcept { return decoder_shape.empty() ? -1 : -2; }

    void record_memory(const string& stage) const;

    const MatrixR& get_data() const noexcept { return data; }
    void set_data(const MatrixR&);
    void set_data(MatrixR&&);
    void set_data_constant(float new_value) { invalidate_data(); data.setConstant(new_value); }

    virtual void enable_device_residency();
    void disable_device_residency()
    {
        data_device.resize_bytes(0, Device::CUDA);
        device_data_columns = 0;
    }
    bool is_device_resident() const noexcept { return data_device.data() != nullptr; }
    bool requests_device_residency() const noexcept
    {
        return storage_mode == StorageMode::GPUPersistantData;
    }
    const float* get_device_data() const { return data_device.as<float>(); }
    Index get_device_data_columns() const noexcept { return device_data_columns; }

    virtual FeatureScaling prepare_training_scaling(
        VariableRole,
        const FeatureScaling&,
        Index);
    // Called once after fitting. Return whether the first layer's result is supplied by the batch.
    virtual bool configure_training_inputs(bool apply_in_batch) { return apply_in_batch; }
    virtual void clear_training_scaling() noexcept {}

    virtual const TextTokenizer* get_training_tokenizer(VariableRole) const { return nullptr; }
    const TextTokenizer* get_training_tokenizer() const { return get_training_tokenizer(VariableRole::Input); }

    void set_sample_roles(SampleRole);
    void set_sample_roles(string_view role) { set_sample_roles(string_to_sample_role(role)); }

    void set_sample_role(Index, SampleRole);
    void set_sample_role(Index index, string_view role) { set_sample_role(index, string_to_sample_role(role)); }

    void set_sample_roles(const vector<string>&);
    void set_sample_roles(const vector<Index>&, SampleRole);
    void set_sample_roles(const vector<Index>& indices, string_view role)
    {
        set_sample_roles(indices, string_to_sample_role(role));
    }

    void set_default_variable_names();
    void set_default_variable_roles();

    void set_variable_roles(const vector<string>&);

    void set_variable_indices(const vector<Index>&, const vector<Index>&);
    void set_input_variables_unused();

    void set_variable_role(Index, VariableRole);
    void set_variable_role(Index index, string_view role) { set_variable_role(index, string_to_variable_role(role)); }
    void set_variable_role(const string&, VariableRole);
    void set_variable_role(const string& name, string_view role)
    {
        set_variable_role(name, string_to_variable_role(role));
    }

    void set_variable_names(const vector<string>&);

    void set_variables_number(const Index new_size) { variables.resize(new_size); }

    void set_variable_roles(VariableRole);
    void set_variable_roles(string_view role) { set_variable_roles(string_to_variable_role(role)); }

    void set_shape(VariableRole, const Shape&);
    void set_shape(string_view role, const Shape& shape) { set_shape(string_to_variable_role(role), shape); }
    virtual void resize_input_shape(Index input_features_count) { set_shape(VariableRole::Input, {input_features_count}); }
    virtual void resize_target_shape(Index target_features_count) { set_shape(VariableRole::Target, {target_features_count}); }
    virtual void set_data_path(const filesystem::path& new_data_path) { data_path = new_data_path; }
    virtual void set_storage_mode(StorageMode);
    virtual void set_storage_mode(const string&);

    void set_has_header(bool new_has_header) { has_header = new_has_header; }
    void set_has_ids(bool new_has_ids) { has_sample_ids = new_has_ids; }

    bool get_header_line() const { return has_header; }
    bool get_has_sample_ids() const { return has_sample_ids; }
    const vector<string>& get_sample_ids() const { return sample_ids; }

    VectorI filter_data(const VectorR&, const VectorR&);

    bool has_categorical_variables() const
    {
        return ranges::any_of(get_variables(),
            [](const Variable& variable) { return variable.type == VariableType::Categorical; });
    }

    void set_separator(const Separator& new_separator) { separator = new_separator; }
    void set_separator_string(const string&);
    void set_separator_name(const string&);

    void set_codification(const Codification& new_codification) { codification = new_codification; }
    void set_codification(const string&);

    void set_display(bool new_display) { display = new_display; }

    bool has_validation() const { return get_samples_number(SampleRole::Validation) != 0; }

    void split_samples(const float training_ratio = 0.6f,
                       float validation_ratio = 0.2f,
                       float testing_ratio = 0.2f,
                       bool shuffle = true);

    void split_samples_sequential(const float training_ratio = 0.6f,
                                  float validation_ratio = 0.2f,
                                  float testing_ratio = 0.2f);

    void split_samples_random(const float training_ratio = 0.6f,
                              float validation_ratio = 0.2f,
                              float testing_ratio = 0.2f);

    virtual void from_JSON(const Json&) = 0;
    virtual void to_JSON(Json&) const {}

    virtual bool has_nan() const { return false; }

    virtual void scrub_missing_values() {}

    virtual VectorI calculate_target_distribution() const { return {}; }

    pair<Index, Index> count_binary_targets(const string& sample_role) const;

    void save(const filesystem::path&) const;
    void load(const filesystem::path&);

    virtual void fill_inputs(const vector<Index>&,
                             const vector<Index>&,
                             float*,
                             FillMode,
                             ColumnContiguity column_contiguity = ColumnContiguity::Unknown) const;

    virtual void fill_decoder(const vector<Index>&,
                              const vector<Index>&,
                              float*,
                              FillMode,
                              ColumnContiguity column_contiguity = ColumnContiguity::Unknown) const;

    virtual void fill_targets(const vector<Index>&,
                              const vector<Index>&,
                              float*,
                              FillMode,
                              ColumnContiguity column_contiguity = ColumnContiguity::Unknown) const;

    // Whether the input values survive rounding to BF16, in which a CUDA batch
    // for a BF16 network stores them. A network that reads an input as exact
    // values, as an Embedding reads token ids, keeps that input FP32 anyway.
    virtual bool supports_bf16_inputs() const { return true; }
    virtual bool supports_byte_inputs() const { return false; }
    virtual optional<ImageTransformBatch> get_gpu_image_transform(Index) const { return nullopt; }
    Index gpu_input_staging_bytes() const
    {
        const auto transform = get_gpu_image_transform(1);
        return transform ? transform->source_bytes() + transform->scratch_bytes() + transform->parameters_bytes()
                         : supports_byte_inputs() ? input_shape.size() : 0;
    }

    FeatureSelection get_feature_selection() const;

    virtual void fill_batch(Batch&,
                            const vector<Index>& sample_indices,
                            const FeatureSelection&,
                            FillMode) const;

    // Whether fill_batch will gather this batch on the device rather than on
    // the host. Residency alone does not decide it, so anything that plans
    // around the device path has to ask this and not is_device_resident().
    bool can_device_gather(const Batch&, const FeatureSelection&) const;

protected:

    Dataset() = default;

    struct AugmentedSamples
    {
        vector<Index> sources;
        vector<Index> copies;
    };

    // Rejects factors outside [1, MAX_AUGMENTATION_FACTOR] and factors larger than
    // the distinct transformations a policy can draw; 0 variants adds no copies.
    static void validate_augmentation_factor(Index factor, double variants);

    // Validates augmented Training indices and splits them into sources and copies.
    AugmentedSamples resolve_augmented_samples(span<const Index>) const;
    uint64_t get_augmentation_seed() const noexcept;

    void fill_matrix(const vector<Index>& samples, const vector<Index>& features,
                     float* output, ColumnContiguity) const;

    void fill_batch_host(Batch&,
                         const vector<Index>& sample_indices,
                         const FeatureSelection&,
                         FillMode) const;

    DeviceGather& start_device_gather(Batch&,
                                      const vector<Index>& sample_indices,
                                      const FeatureSelection&) const;

    void read_data_file_preview(const vector<string_view>&, char, bool has_quotes = false);
    void check_separators(const vector<string_view>&, const filesystem::path&) const;
    void samples_from_JSON(const Json*);
    virtual void resize_data_from_JSON(Index) {}
    virtual void on_used_samples_changed() {}
    virtual void on_sample_roles_changed() noexcept {}

    void require_in_memory_data(string_view what) const
    {
        throw_if(storage_mode == StorageMode::BinaryFile,
                 "{} is not available with BinaryFile storage; it needs the data matrix in memory.",
                 what);
    }

    StorageMode storage_mode = StorageMode::Matrix;

    void upload_device_matrix(const MatrixR&);
    // Stages Input columns followed by Target columns; Decoder inputs are unsupported.
    void upload_device_samples();

    // Call before replacing or editing host data, including reloads and preprocessing.
    void invalidate_data()
    {
        on_sample_roles_changed();
        clear_training_scaling();
        disable_device_residency();
    }

    MatrixR data;

    Buffer data_device{Device::CUDA};
    Index device_data_columns = 0;

    Shape input_shape;
    Shape target_shape;
    Shape decoder_shape;

    vector<SampleRole> sample_roles;
    vector<string> sample_ids;

    optional<vector<SampleRole>> fold_split_roles;
    Index augmentation_epoch = 0;

    const vector<SampleRole>& active_sample_roles() const noexcept
    { return fold_split_roles ? *fold_split_roles : sample_roles; }

    vector<Variable> variables;

    filesystem::path data_path;

    filesystem::path cache_directory;

    Separator separator = Separator::Comma;
    bool has_header = false;
    bool has_sample_ids = false;
    Codification codification = Codification::UTF8;
    vector<vector<string>> data_file_preview;

    bool display = true;

    void variables_to_JSON(Json&) const;
    void samples_to_JSON(Json&) const;
    void preview_data_to_JSON(Json&) const;

    void variables_from_JSON(const Json*);
    void preview_data_from_JSON(const Json*);

    virtual void missing_values_from_JSON(const Json*) {}

    Json& write_dataset_json(Json&, initializer_list<pair<const char*, Json>>) const;

    void read_json_blocks(const Json*);
    // For from_JSON after rescanning the source: false, with a warning, when the
    // sample count changed since saving. The saved roles would then fall on other
    // samples or past the data, so the caller keeps the scan and its split.
    bool saved_samples_match_source(const Json*, string_view type_name) const;

private:
    void prepare_data_update(const MatrixR&);
    void assign_sample_roles(span<const Index>, SampleRole);
};

struct FoldScope
{
    Dataset& dataset;

    FoldScope(Dataset& dataset, const vector<Index>& training, const vector<Index>& validation)
        : dataset(dataset) { dataset.set_fold_split(training, validation); }

    ~FoldScope() { dataset.clear_fold_split(); }

    FoldScope(const FoldScope&) = delete;
    FoldScope& operator=(const FoldScope&) = delete;
};

}
