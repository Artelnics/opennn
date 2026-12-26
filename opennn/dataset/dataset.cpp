// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/dataset/dataset.h"
#include "opennn/core/log.h"
#include "opennn/core/memory_debug.h"

#include <utility>

#include "opennn/core/random_utilities.h"
#include "opennn/core/tensor_types.h"
#include "opennn/dataset/batch.h"

namespace opennn
{

namespace
{

template<typename Item, typename Predicate>
vector<Index> filter_indices(const vector<Item>& items, Index reserve_size, Predicate include)
{
    vector<Index> indices;
    indices.reserve(reserve_size);

    for (Index i = 0; i < ssize(items); ++i)
        if (include(items[i]))
            indices.push_back(i);

    return indices;
}

template<typename Predicate>
vector<Index> collect_feature_indices(const vector<Variable>& variables, Index count, Predicate include)
{
    vector<Index> indices(count);

    Index feature_index = 0;
    Index output_index = 0;

    for (const Variable& variable : variables)
    {
        const Index features = variable.get_feature_count();

        if (!include(variable))
        {
            feature_index += features;
            continue;
        }

        for (Index j = 0; j < features; ++j)
            indices[output_index++] = feature_index++;
    }

    return indices;
}

}

vector<Index> Dataset::get_sample_indices(SampleRole role_type) const
{
    return filter_indices(active_sample_roles(), get_samples_number(role_type),
                          [role_type](SampleRole role) { return role == role_type; });
}

vector<Index> Dataset::get_augmented_sample_indices() const
{
    const vector<Index> training_indices = get_sample_indices(SampleRole::Training);
    const Index samples_number = get_samples_number();
    const Index copies_number = 1 + get_augmentation_factor();

    vector<Index> indices;
    indices.reserve(training_indices.size() * size_t(copies_number));

    for (Index copy = 0; copy < copies_number; ++copy)
        for (const Index sample : training_indices)
            indices.push_back(sample + copy * samples_number);

    return indices;
}

void Dataset::validate_augmentation_factor(Index factor, double variants)
{
    throw_if(factor < 1 || factor > MAX_AUGMENTATION_FACTOR,
             "Augmentation factor must be an integer in [1, {}].", MAX_AUGMENTATION_FACTOR);
    throw_if(variants > 0.0 && variants < double(factor),
             "The augmentation policy can draw only {} distinct transformations; factor {} needs one per copy.",
             variants, factor);
}

Dataset::AugmentedSamples Dataset::resolve_augmented_samples(span<const Index> indices) const
{
    const auto& roles = active_sample_roles();
    const Index samples_number = get_samples_number();
    const Index copies_number = 1 + get_augmentation_factor();

    AugmentedSamples samples{vector<Index>(indices.size()), vector<Index>(indices.size())};

    for (size_t i = 0; i < indices.size(); ++i)
    {
        const Index index = indices[i];
        throw_if(index < 0 || index >= samples_number * copies_number,
                 "Augmentation sample index {} is out of range.", index);

        samples.sources[i] = index % samples_number;
        samples.copies[i] = index / samples_number;

        throw_if(samples.sources[i] >= ssize(roles) || roles[size_t(samples.sources[i])] != SampleRole::Training,
                 "Augmentation requires training samples; sample {} is not in the active training partition.",
                 samples.sources[i]);
    }

    return samples;
}

void Dataset::set_augmentation_epoch(Index epoch)
{
    throw_if(epoch < 0, "Augmentation epoch must be nonnegative.");
    augmentation_epoch = epoch;
}

uint64_t Dataset::get_augmentation_seed() const noexcept
{
    return derive_random_seed(derive_random_seed(get_seed(), 0x4155474D454E54ull),
                              uint64_t(augmentation_epoch));
}

void Dataset::record_memory(const string& stage) const
{
    if (!memory_debug::enabled()) return;

    memory_debug::record("dataset", "data", Index(data.size()) * Index(sizeof(float)),
                         stage + ": " + to_string(data.rows()) + "x" + to_string(data.cols()));

    memory_debug::record("dataset", "sample_roles",
                         Index(sample_roles.capacity() * sizeof(SampleRole)), stage);

    // std::string is 32 bytes here even when empty, so a per-sample vector of
    // them costs 32 bytes a row before holding a single character.
    Index ids_bytes = Index(sample_ids.capacity() * sizeof(string));
    for (const string& id : sample_ids)
        if (id.capacity() >= 16) ids_bytes += Index(id.capacity() + 1);
    memory_debug::record("dataset", "sample_ids", ids_bytes,
                         stage + ": " + to_string(sample_ids.size()) + " entries");

    Index preview_bytes = Index(data_file_preview.capacity() * sizeof(vector<string>));
    for (const vector<string>& row : data_file_preview)
    {
        preview_bytes += Index(row.capacity() * sizeof(string));
        for (const string& cell : row)
            if (cell.capacity() >= 16) preview_bytes += Index(cell.capacity() + 1);
    }
    memory_debug::record("dataset", "data_file_preview", preview_bytes, stage);

    Index variables_bytes = Index(variables.capacity() * sizeof(Variable));
    for (const Variable& variable : variables)
        variables_bytes += Index(variable.categories.capacity() * sizeof(string));
    memory_debug::record("dataset", "variables", variables_bytes,
                         stage + ": " + to_string(variables.size()) + " variables");

}

void Dataset::set_fold_split(const vector<Index>& training, const vector<Index>& validation)
{
    on_sample_roles_changed();
    fold_split_roles = sample_roles;
    vector<SampleRole>& roles = *fold_split_roles;
    for (const Index i : training)   roles[size_t(i)] = SampleRole::Training;
    for (const Index i : validation) roles[size_t(i)] = SampleRole::Validation;
}

vector<Index> Dataset::get_used_sample_indices() const
{
    return filter_indices(active_sample_roles(), get_used_samples_number(),
                          [](SampleRole role) { return role != SampleRole::None; });
}

void Dataset::get_batches(const vector<Index>& sample_indices,
                          Index batch_size,
                          Shuffle shuffle,
                          vector<vector<Index>>& batches,
                          optional<unsigned> shuffle_seed) const
{
    const Index samples_number = sample_indices.size();

    if (samples_number == 0) { batches.clear(); return; }

    if (batch_size <= 0 || batch_size > samples_number)
        batch_size = samples_number;

    const Index batches_number = (samples_number + batch_size - 1) / batch_size;

    if (ssize(batches) != batches_number)
        batches.resize(batches_number);

    vector<Index> shuffled_indices;

    if (shuffle == Shuffle::Yes)
    {
        shuffled_indices = sample_indices;
        if (shuffle_seed) shuffle_vector_seeded(shuffled_indices, *shuffle_seed);
        else              shuffle_vector(shuffled_indices);
    }

    const vector<Index>& indices = shuffle == Shuffle::Yes ? shuffled_indices : sample_indices;

    #pragma omp parallel for if (batches_number > 64)
    for (Index i = 0; i < batches_number; ++i)
    {
        const Index start = i * batch_size;
        const Index end = min(start + batch_size, samples_number);

        batches[i].assign(indices.begin() + start, indices.begin() + end);
    }
}

void Dataset::set_storage_mode(StorageMode new_storage_mode)
{
    disable_device_residency();
    storage_mode = new_storage_mode;

    if (new_storage_mode == StorageMode::BinaryFile)
        data.resize(0, 0);
}

static const EnumMap<Dataset::StorageMode>& storage_mode_map()
{
    static const EnumMap<Dataset::StorageMode> map{
        {Dataset::StorageMode::Matrix,            "Matrix"},
        {Dataset::StorageMode::BinaryFile,        "BinaryFile"},
        {Dataset::StorageMode::GPUPersistantData, "GPUPersistantData"}
    };
    return map;
}

string Dataset::get_storage_mode_string() const
{
    return storage_mode_map().to_string(storage_mode);
}

void Dataset::set_storage_mode(const string& new_storage_mode)
{
    set_storage_mode(storage_mode_map().from_string(new_storage_mode));
}

void Dataset::set_data(const MatrixR& new_data)
{
    throw_if(new_data.rows() != get_samples_number(),
             "Rows number is not equal to samples number");
    throw_if(new_data.cols() != get_features_number(),
             "Columns number is not equal to variables number");

    invalidate_data();
    data = new_data;
    set_storage_mode(StorageMode::Matrix);
}

void Dataset::set_data(MatrixR&& new_data)
{
    throw_if(new_data.rows() != get_samples_number(),
             "Rows number is not equal to samples number");
    throw_if(new_data.cols() != get_features_number(),
             "Columns number is not equal to variables number");

    invalidate_data();
    data = std::move(new_data);
    set_storage_mode(StorageMode::Matrix);
}

void Dataset::enable_device_residency()
{
    if (!device::is_cuda_build()) return;
    if (data.size() == 0) return;
    if (is_device_resident()) return;

    upload_device_matrix(data);
}

void Dataset::upload_device_samples()
{
    if (!device::is_cuda_build() || is_device_resident() || get_samples_number() == 0) return;

    const Index samples_number = get_samples_number();
    const vector<Index> input_indices = get_feature_indices(VariableRole::Input);
    const vector<Index> target_indices = get_feature_indices(VariableRole::Target);
    const Index inputs_number = ssize(input_indices);
    const Index targets_number = ssize(target_indices);

    vector<Index> all_samples(samples_number);
    iota(all_samples.begin(), all_samples.end(), 0);

    MatrixR inputs(samples_number, inputs_number);
    fill_inputs(all_samples, input_indices, inputs.data(), FillMode::Training,
                ColumnContiguity::Contiguous);

    MatrixR targets(samples_number, targets_number);
    fill_targets(all_samples, target_indices, targets.data(), FillMode::Training,
                 ColumnContiguity::Contiguous);

    MatrixR staged(samples_number, inputs_number + targets_number);
    staged.leftCols(inputs_number) = inputs;
    staged.rightCols(targets_number) = targets;

    upload_device_matrix(staged);
}

FeatureScaling Dataset::prepare_training_scaling(
    VariableRole role,
    const FeatureScaling&,
    Index)
{
    throw runtime_error(format(
        "Dataset does not support {} training scaling.",
        variable_role_to_string(role)));
}

FeatureScaling Dataset::calculate_used_feature_scaling(VariableRole role) const
{
    throw runtime_error(format(
        "Dataset does not support {} feature scaling statistics.",
        variable_role_to_string(role)));
}

void Dataset::upload_device_matrix(const MatrixR& matrix)
{
    device_data_columns = matrix.cols();

    const Index bytes = Index(matrix.size()) * Index(sizeof(float));
    data_device.resize_bytes(bytes, Device::CUDA);

    const DeviceStream stream = device::get_compute_stream();
    device::copy_async(data_device.data(), matrix.data(), bytes,
                       device::CopyKind::HostToDevice, stream);
    device::synchronize(stream);
}

void Dataset::set_sample_roles(SampleRole role_type)
{
    on_sample_roles_changed();
    const bool used_samples_changed = ranges::any_of(sample_roles,
        [role_type](SampleRole role)
        {
            return (role == SampleRole::None) != (role_type == SampleRole::None);
        });
    ranges::fill(sample_roles, role_type);
    if (used_samples_changed) on_used_samples_changed();
}

void Dataset::set_sample_role(const Index index, SampleRole new_role)
{
    throw_if(index < 0 || index >= ssize(sample_roles),
             "Dataset::set_sample_role: sample index {} is out of range for {} samples.",
             index, ssize(sample_roles));

    on_sample_roles_changed();
    const bool used_samples_changed = (sample_roles[index] == SampleRole::None)
                                   != (new_role == SampleRole::None);
    sample_roles[index] = new_role;
    if (used_samples_changed) on_used_samples_changed();
}

void Dataset::set_sample_roles(const vector<string>& new_roles)
{
    throw_if(ssize(new_roles) != ssize(sample_roles),
             "Dataset::set_sample_roles: {} roles given for {} samples.",
             ssize(new_roles), ssize(sample_roles));

    on_sample_roles_changed();
    bool used_samples_changed = false;
    for (Index i = 0; i < ssize(new_roles); ++i)
    {
        const SampleRole new_role = string_to_sample_role(new_roles[size_t(i)]);
        used_samples_changed |= (sample_roles[i] == SampleRole::None)
                              != (new_role == SampleRole::None);
        sample_roles[i] = new_role;
    }
    if (used_samples_changed) on_used_samples_changed();
}

void Dataset::set_sample_roles(const vector<Index>& indices, SampleRole role_type)
{
    on_sample_roles_changed();
    bool used_samples_changed = false;
    for (const auto& i : indices)
    {
        throw_if(i < 0 || i >= ssize(sample_roles),
                 "Dataset::set_sample_roles: sample index {} is out of range for {} samples.",
                 i, ssize(sample_roles));

        used_samples_changed |= (sample_roles[i] == SampleRole::None)
                              != (role_type == SampleRole::None);
        sample_roles[i] = role_type;
    }
    if (used_samples_changed) on_used_samples_changed();
}

VectorI Dataset::filter_data(const VectorR& minimums, const VectorR& maximums)
{
    require_in_memory_data("Dataset::filter_data");

    const vector<Index> features = get_used_feature_indices();
    const Index limits = min({ssize(features), minimums.size(), maximums.size()});
    Eigen::Array<bool, Eigen::Dynamic, 1> rejected(data.rows());
    rejected.setConstant(false);

    // Accumulate a row mask a column at a time. Comparisons leave missing
    // values alone; either endpoint's tolerance takes precedence over rejection.
    for (Index feature = 0; feature < limits; ++feature)
    {
        const auto values = data.col(features[size_t(feature)]).array();
        const auto outside = (values < minimums(feature)) || (values > maximums(feature));
        const auto boundary = ((values - minimums(feature)).abs() <= EPSILON)
                            || ((values - maximums(feature)).abs() <= EPSILON);
        rejected = rejected || (outside && !boundary);
    }

    vector<Index> removed;
    ranges::copy_if(get_used_sample_indices(), back_inserter(removed),
                    [&](Index row) { return rejected(row); });
    if (!removed.empty()) set_sample_roles(removed, SampleRole::None);
    return Eigen::Map<const VectorI>(removed.data(), ssize(removed));
}

void Dataset::split_samples(const float training_samples_ratio,
                            float validation_samples_ratio,
                            float testing_samples_ratio,
                            bool shuffle)
{
    const Index used_samples_number = get_used_samples_number();

    if (used_samples_number == 0) return;

    for (const float ratio : {training_samples_ratio, validation_samples_ratio, testing_samples_ratio})
        throw_if(!isfinite(ratio) || ratio < 0.0f,
                 "Dataset::split_samples: ratios must be finite and nonnegative.");

    const float total_ratio = training_samples_ratio + validation_samples_ratio + testing_samples_ratio;
    throw_if(!isfinite(total_ratio) || total_ratio <= 0.0f,
             "Dataset::split_samples: the sum of ratios must be finite and positive.");

    const auto quota = [=](float ratio)
    {
        // Retain FP32 rounding for existing splits; widen only an overflowing product.
        const float count = (ratio * used_samples_number) / total_ratio;
        const double bounded = min(double(used_samples_number), isfinite(count)
            ? double(count) : double(ratio) * double(used_samples_number) / double(total_ratio));
        return Index(bounded);
    };
    const Index validation_count = quota(validation_samples_ratio);
    const Index testing_count = quota(testing_samples_ratio);
    throw_if(validation_count > used_samples_number - testing_count,
             "Dataset::split_samples: rounded quotas exceed the used sample count.");
    const Index training_end = used_samples_number - validation_count - testing_count;
    const Index validation_end = used_samples_number - testing_count;

    vector<Index> indices(get_samples_number());
    iota(indices.begin(), indices.end(), 0);

    if (shuffle)
        shuffle_vector(indices);

    // Compact after shuffling to preserve the seeded order, including unused rows.
    erase_if(indices, [this](Index sample) { return sample_roles[sample] == SampleRole::None; });
    on_sample_roles_changed();
    for (Index position = 0; position < ssize(indices); ++position)
        sample_roles[indices[position]] = position < training_end ? SampleRole::Training
            : position < validation_end ? SampleRole::Validation : SampleRole::Testing;
}

void Dataset::split_samples_random(const float training_ratio,
                                   float validation_ratio,
                                   float testing_ratio)
{
    split_samples(training_ratio, validation_ratio, testing_ratio, true);
}

void Dataset::split_samples_sequential(const float training_ratio,
                                       float validation_ratio,
                                       float testing_ratio)
{
    split_samples(training_ratio, validation_ratio, testing_ratio, false);
}

void Dataset::set_default_variable_roles()
{
    const Index variables_number = variables.size();

    if (variables_number == 0)
        return;

    if (variables_number == 1)
    {
        variables[0].set_role("None");
        return;
    }

    set_variable_roles(VariableRole::Input);

    for (Index i = variables_number - 1; i >= 0; i--)
    {
        Variable& variable = variables[i];

        if (is_one_of(variable.type, VariableType::Constant, VariableType::DateTime))
            variable.set_role("None");
        else
        {
            variable.set_role("Target");
            break;
        }
    }
}

void Dataset::set_default_variable_names()
{
    for (Index i = 0; i < ssize(variables); ++i)
        variables[i].name = format("variable_{}", 1 + i);
}

vector<string> Dataset::get_feature_names() const
{
    return get_variable_feature_names(variables);
}

vector<string> Dataset::get_feature_names(VariableRole variable_role) const
{
    return get_variable_feature_names(get_variables(variable_role));
}

Shape Dataset::get_shape(VariableRole role) const
{
    if (role == VariableRole::Input)   return input_shape;
    if (role == VariableRole::Target)  return target_shape;
    if (role == VariableRole::Decoder) return decoder_shape;

    throw runtime_error(format("Invalid variable role: {}", variable_role_to_string(role)));
}

void Dataset::set_shape(VariableRole role, const Shape& new_shape)
{
    if (role == VariableRole::Input)
        input_shape = new_shape;
    else if (role == VariableRole::Target)
        target_shape = new_shape;
    else if (role == VariableRole::Decoder)
        decoder_shape = new_shape;
    else
        throw runtime_error(format("Invalid variable role: {}", variable_role_to_string(role)));

}

vector<Index> Dataset::get_feature_indices(VariableRole role_type) const
{
    return collect_feature_indices(variables, get_features_number(role_type),
        [role_type](const Variable& variable) { return role_applies_to(variable.role, role_type); });
}

vector<Index> Dataset::get_variable_indices(VariableRole role_type) const
{
    return filter_indices(variables, get_variables_number(role_type),
        [role_type](const Variable& variable) { return role_applies_to(variable.role, role_type); });
}

vector<Index> Dataset::get_used_variables_indices() const
{
    return filter_indices(variables, get_used_variables_number(),
                          [](const Variable& variable) { return variable.is_used(); });
}

vector<string> Dataset::get_variable_names() const
{
    vector<string> variable_names(variables.size());

    ranges::transform(variables, variable_names.begin(),
                      [](const Variable& var) { return var.name; });

    return variable_names;
}

vector<string> Dataset::get_variable_names(VariableRole role_type) const
{
    vector<string> names;
    names.reserve(get_variables_number(role_type));

    ranges::transform(variables | views::filter([role_type](const Variable& variable)
                                                { return role_applies_to(variable.role, role_type); }),
                      back_inserter(names), &Variable::name);

    return names;
}

Index Dataset::get_variables_number(VariableRole role_type) const
{
    return ranges::count_if(variables,
                            [role_type](const Variable& v) { return role_applies_to(v.role, role_type); });
}

Index Dataset::get_used_variables_number() const
{
    return ranges::count_if(variables, [](const Variable& variable) { return variable.is_used(); });
}

vector<Variable> Dataset::get_variables(VariableRole role_type) const
{
    vector<Variable> this_variables;
    this_variables.reserve(get_variables_number(role_type));

    ranges::copy_if(variables, back_inserter(this_variables),
                    [role_type](const Variable& var) { return role_applies_to(var.role, role_type); });

    return this_variables;
}

Index Dataset::get_features_number() const
{
    return accumulate(variables.begin(), variables.end(), Index(0),
                      [](Index sum, const Variable& var) { return sum + var.get_feature_count(); });
}

Index Dataset::get_features_number(VariableRole role_type) const
{
    return transform_reduce(variables.begin(), variables.end(), Index(0), plus<>{},
        [&](const Variable& v) { return role_applies_to(v.role, role_type) ? v.get_feature_count() : Index(0); });
}

vector<Index> Dataset::get_used_feature_indices() const
{
    return collect_feature_indices(variables,
        get_features_number() - get_features_number(VariableRole::None)
                              - get_features_number(VariableRole::Time)
                              - get_features_number(VariableRole::Evaluation),
        [](const Variable& variable) { return variable.is_used(); });
}

void Dataset::set_variable_roles(const vector<string>& new_variables_roles)
{
    const size_t new_variables_roles_size = new_variables_roles.size();

    throw_if(new_variables_roles_size != variables.size(),
             "Size of variables uses ({}) must be equal to variables size ({}).\n",
                    new_variables_roles_size, variables.size());

    for (size_t i = 0; i < new_variables_roles.size(); ++i)
        variables[i].set_role(new_variables_roles[i]);

}

void Dataset::set_variable_indices(const vector<Index>& input_variables,
                                       const vector<Index>& target_variables)
{
    set_variable_roles(VariableRole::None);

    for (const Index index : input_variables)
        set_variable_role(index, VariableRole::Input);

    for (const Index index : target_variables)
        set_variable_role(index, variables[index].role == VariableRole::Input
            ? VariableRole::InputTarget : VariableRole::Target);

    resize_input_shape(get_features_number(VariableRole::Input));
    resize_target_shape(get_features_number(VariableRole::Target));
}

void Dataset::set_input_variables_unused()
{
    for (Index i = 0; i < get_variables_number(); ++i)
        if (variables[i].role == VariableRole::Input)
            set_variable_role(i, VariableRole::None);
}

void Dataset::set_variable_role(const Index index, VariableRole new_role)
{
    throw_if(index < 0 || index >= ssize(variables),
             "Dataset::set_variable_role: index {} out of range [0, {}).",
                    index, variables.size());
    variables[index].role = new_role;
}

void Dataset::set_variable_role(const string& name, VariableRole new_role)
{
    set_variable_role(get_variable_index(name), new_role);
}

void Dataset::set_variable_names(const vector<string>& new_names)
{
    const Index new_names_size = new_names.size();
    const Index variables_number = get_variables_number();

    throw_if(new_names_size != variables_number,
             "Size of names ({}) is not equal to variables number ({}).\n",
                    new_names.size(), variables_number);

    for (Index i = 0; i < variables_number; ++i)
        variables[i].name = trim_view(new_names[i]);
}

void Dataset::set_variable_roles(VariableRole variable_role)
{
    for (Variable& variable : variables)
        variable.role = is_one_of(variable.type, VariableType::Constant, VariableType::DateTime)
                      ? VariableRole::None
                      : variable_role;

}

static const vector<tuple<Dataset::Separator, string, string>> separator_map = {
    {Dataset::Separator::Space,     " ",  "Space"},
    {Dataset::Separator::Tab,       "\t", "Tab"},
    {Dataset::Separator::Comma,     ",",  "Comma"},
    {Dataset::Separator::Semicolon, ";",  "Semicolon"}
};

string Dataset::get_separator_string() const
{
    for (const auto& [sep, str, name] : separator_map)
        if (sep == separator) return str;

    return {};
}

string Dataset::get_separator_name() const
{
    for (const auto& [sep, str, name] : separator_map)
        if (sep == separator) return name;

    return {};
}

static const EnumMap<Dataset::Codification>& codification_map()
{
    static const EnumMap<Dataset::Codification> map{
        {Dataset::Codification::UTF8,      "UTF-8"},
        {Dataset::Codification::SHIFT_JIS, "SHIFT_JIS"}
    };
    return map;
}

string Dataset::get_codification_string() const
{
    return codification_map().to_string(codification);
}

Index Dataset::get_variable_index(const string& variable_name) const
{
    const auto it = ranges::find_if(variables,
                              [&](const Variable& v) { return v.name == variable_name; });

    throw_if(it == variables.end(),
             "Cannot find {}\n", variable_name);

    return distance(variables.begin(), it);
}

Index Dataset::get_variable_index(const Index feature_index) const
{
    Index features_seen = 0;

    for (Index i = 0; i < get_variables_number(); ++i)
    {
        features_seen += variables[i].get_feature_count();

        if (feature_index < features_seen)
            return i;
    }

    throw runtime_error(format("Cannot find variable index: {}.\n", feature_index));
}

vector<vector<Index>> Dataset::get_feature_indices() const
{
    const Index variables_number = get_variables_number();

    vector<vector<Index>> indices(variables_number);

    Index offset = 0;
    for (Index i = 0; i < variables_number; ++i)
    {
        const Index count = variables[i].get_feature_count();
        indices[i].resize(count);
        iota(indices[i].begin(), indices[i].end(), offset);
        offset += count;
    }

    return indices;
}

vector<Index> Dataset::get_feature_indices(const Index variable_index) const
{
    const Index index = transform_reduce(variables.begin(), variables.begin() + variable_index,
        Index(0), plus<>{}, [](const Variable& v) { return v.get_feature_count(); });

    vector<Index> indices(variables[variable_index].get_feature_count());
    iota(indices.begin(), indices.end(), index);

    return indices;
}

void Dataset::set_separator_string(const string& new_separator_string)
{
    for (const auto& [sep, str, name] : separator_map)
        if (str == new_separator_string) { separator = sep; return; }

    throw runtime_error(format("Unknown separator: {}", new_separator_string));
}

void Dataset::set_separator_name(const string& new_separator_name)
{
    for (const auto& [sep, str, name] : separator_map)
        if (name == new_separator_name) { separator = sep; return; }

    throw runtime_error(format("Unknown separator: {}.\n", new_separator_name));
}

void Dataset::set_codification(const string& new_codification_string)
{
    codification = codification_map().from_string(new_codification_string);
}

void Dataset::variables_to_JSON(Json &json) const
{
    const Index variables_number = get_variables_number();

    Json& variables_json = json.append_object("Variables");
    variables_json.set("VariablesNumber", variables_number);

    Json& variable_items = variables_json.append_member("Variable", Json::make_array());
    for (Index i = 0; i < variables_number; ++i)
    {
        Json& item = variable_items.push_back(Json::make_object());
        variables[i].to_JSON(item);
    }
}

void Dataset::samples_to_JSON(Json &json) const
{
    Json& samples_json = json.append_object("Samples");

    samples_json.set("SamplesNumber", get_samples_number());

    // As a list, as the categories are: an id can hold the separator.
    if (has_sample_ids)
        samples_json.set("SamplesId", json_array(sample_ids));

    vector<Index> sample_roles_vector(get_samples_number());
    ranges::transform(sample_roles, sample_roles_vector.begin(),
                      [](SampleRole r) { return static_cast<Index>(r); });

    samples_json.set("SampleRoles", vector_to_string(sample_roles_vector));
}

void Dataset::preview_data_to_JSON(Json &json) const
{
    Json& preview = json.append_object("PreviewData");

    preview.set("PreviewSize", data_file_preview.size());

    const vector<string> vector_data_file_preview = convert_string_vector(data_file_preview, ",");

    Json& rows = preview.append_member("Row", Json::make_array());
    for (Index i = 0; i < ssize(data_file_preview); ++i)
    {
        Json& item = rows.push_back(Json::make_object());
        item.set("Text", vector_data_file_preview[size_t(i)]);
        item.set("Cells", json_array(data_file_preview[size_t(i)]));
    }
}

void Dataset::variables_from_JSON(const Json *variables_element)
{
    throw_if(!variables_element,
             "Variables element is nullptr.\n");

    set_variables_number(read_json_index(variables_element, "VariablesNumber"));

    for_json_items(variables_element, "Variable", variables.size(), [&](Index i, const Json* el)
    {
        Variable& variable = variables[i];

        variable.name = read_json_string(el, "Name");
        variable.set_scaler(read_json_string(el, "Scaler"));
        variable.set_role(read_json_string(el, "Role"));
        variable.set_type(read_json_string(el, "Type"));
        variable.features = el->find("Features") ? read_json_index(el, "Features") : 1;

        if (variable.is_categorical() || variable.is_binary())
        {
            const Json* const categories_element = el->find("Categories");

            if (categories_element)
                // A list is what is written now; the joined string is how models
                // saved before carried it.
                variable.categories = categories_element->is_array()
                    ? read_json_strings(el, "Categories")
                    : get_tokens(read_json_string(el, "Categories"), ";");
            else if (variable.is_binary())
                variable.categories = { "0", "1" };
            else
                throw runtime_error("Categorical Variable Element is nullptr: Categories");
        }
    });
}

void Dataset::preview_data_from_JSON(const Json *preview_data_element)
{
    throw_if(!preview_data_element,
             "Preview data element is nullptr.\n ");

    const Index preview_size = read_json_index(preview_data_element, "PreviewSize");
    if (preview_size <= 0) return;

    data_file_preview.resize(preview_size);

    for_json_items(preview_data_element, "Row", size_t(preview_size), [&](Index i, const Json* row)
    {
        if (row && row->find("Cells"))
        {
            data_file_preview[i] = read_json_strings(row, "Cells");
            return;
        }

        const string text = read_json_string(row, "Text");
        if (!text.empty())
            data_file_preview[i] = get_tokens(text, ",");
    });
}

Json& Dataset::write_dataset_json(Json& parent,
                                  initializer_list<pair<const char*, Json>> data_source_fields) const
{
    Json& dataset = parent.append_object("Dataset");
    dataset.append_object("DataSource").set(data_source_fields);
    variables_to_JSON(dataset);
    samples_to_JSON(dataset);
    return dataset;
}

void Dataset::read_json_blocks(const Json* dataset_element)
{
    invalidate_data();
    if (const Json* variables_element = dataset_element->find("Variables"))
        variables_from_JSON(variables_element);
    if (const Json* samples_element = dataset_element->find("Samples"))
        samples_from_JSON(samples_element);
    if (const Json* missing_values_element = dataset_element->find("MissingValues"))
        missing_values_from_JSON(missing_values_element);
    if (const Json* preview_data_element = dataset_element->find("PreviewData"))
        preview_data_from_JSON(preview_data_element);
}

bool Dataset::saved_samples_match_source(const Json* dataset_element, string_view type_name) const
{
    const Json* samples_element = dataset_element->find("Samples");
    if (!samples_element) return true;

    const Index saved = read_json_index(samples_element, "SamplesNumber");
    if (saved == get_samples_number()) return true;

    logging::warning() << type_name << ": the source now holds " << get_samples_number()
                       << " samples, not the saved " << saved
                       << "; it keeps a new random split instead of the saved sample roles.\n";
    return false;
}

void Dataset::save(const filesystem::path& file_name) const
{
    save_json_file(file_name, *this);
}

void Dataset::load(const filesystem::path& file_name)
{
    from_JSON(Json::load(file_name));
}

void Dataset::read_data_file_preview(const vector<string_view>& all_lines, char file_separator, bool has_quotes)
{
    if (all_lines.empty()) return;

    data_file_preview.clear();

    string scratch;

    const auto append_row = [&](const string_view line)
    {
        const vector<string_view> cells =
            get_token_views_maybe_quoted(line, file_separator, has_quotes, scratch);

        data_file_preview.emplace_back(cells.begin(), cells.end());
    };

    const size_t lines_number = all_lines.size();
    const size_t leading_lines = min(lines_number, size_t(3));

    for (size_t i = 0; i < leading_lines; ++i)
        append_row(all_lines[i]);

    if (lines_number > leading_lines)
        append_row(all_lines.back());
}

// Checked on the first line and on rows spread through the file, not on every
// line. A comma in a text field, "Calle Mayor, 5" in a semicolon file, is no
// wrong separator: Excel quotes only the fields that hold the separator itself.
// Another delimiter on every line checked, the first included, is: "1,5;2,5"
// read with commas.
void Dataset::check_separators(const vector<string_view>& lines, const filesystem::path& path) const
{
    const string separator_string = get_separator_string();
    const char expected_character = separator_string.empty() ? ',' : separator_string.front();

    const auto is_foreign_delimiter = [this](const Separator candidate, const string& text)
    {
        return candidate != separator && candidate != Separator::Space && !text.empty();
    };

    string delimiter_characters;

    for (const auto& [sep, str, name] : separator_map)
        if (is_foreign_delimiter(sep, str))
            delimiter_characters.push_back(str.front());

    constexpr size_t maximum_lines_to_check = 100;
    const size_t lines_number = lines.size();
    const size_t lines_to_check = min(maximum_lines_to_check, lines_number);

    size_t lines_with_conflict = 0;
    char conflicting_character = '\0';

    for (size_t checked = 0; checked < lines_to_check; ++checked)
    {
        const string_view line = lines[checked * lines_number / lines_to_check];

        bool inside_quotes = false;
        bool expected_found = false;
        bool decimal_comma_found = false;
        char conflict = '\0';

        for (size_t i = 0; i < line.size(); ++i)
        {
            const char character = line[i];

            if (character == '"')
            {
                inside_quotes = !inside_quotes;
                continue;
            }

            if (inside_quotes) continue;

            if (character == expected_character)
            {
                expected_found = true;
                continue;
            }

            if (delimiter_characters.find(character) == string::npos) continue;

            const bool between_digits = character == ',' && i > 0 && i + 1 < line.size()
                && isdigit(static_cast<unsigned char>(line[i - 1]))
                && isdigit(static_cast<unsigned char>(line[i + 1]));

            if (between_digits)
                decimal_comma_found = true;
            else if (conflict == '\0')
                conflict = character;
        }

        throw_if(!expected_found && (conflict != '\0' || decimal_comma_found),
                 "Separator '{}' not found in line {}.\n",
                 separator_string, line);

        if (conflict != '\0' && lines_with_conflict++ == 0)
            conflicting_character = conflict;
    }

    if (lines_to_check == 0 || lines_with_conflict < lines_to_check) return;

    string_view conflicting_name;

    for (const auto& [sep, str, name] : separator_map)
        if (is_foreign_delimiter(sep, str) && str.front() == conflicting_character)
            conflicting_name = name;

    throw runtime_error(format("Found {} ('{}') in data file {}, but separator is {} ('{}').",
                               conflicting_name, conflicting_character, path.string(),
                               get_separator_name(), separator_string));
}

void Dataset::fill_inputs(const vector<Index>&, const vector<Index>&, float*, FillMode, ColumnContiguity) const
{
    throw runtime_error("Dataset::fill_inputs must be implemented by a concrete dataset.");
}

void Dataset::fill_decoder(const vector<Index>&, const vector<Index>&, float*, FillMode, ColumnContiguity) const
{
    throw runtime_error("Dataset::fill_decoder must be implemented by a concrete dataset.");
}

void Dataset::fill_targets(const vector<Index>&, const vector<Index>&, float*, FillMode, ColumnContiguity) const
{
    throw runtime_error("Dataset::fill_targets must be implemented by a concrete dataset.");
}

pair<Index, Index> Dataset::count_binary_targets(const string& sample_role) const
{
    vector<Index> sample_indices = get_sample_indices(sample_role);
    if (sample_indices.empty()) sample_indices = get_used_sample_indices();
    if (sample_indices.empty()) return {0, 0};

    vector<float> targets(sample_indices.size());
    fill_targets(sample_indices, get_feature_indices(VariableRole::Target), targets.data(), FillMode::Inference);

    Index negatives = 0;
    Index positives = 0;

    for (const float value : targets | views::filter([](float target) { return !isnan(target); }))
        ++(value >= 0.5f ? positives : negatives);

    return {negatives, positives};
}

FeatureSelection Dataset::get_feature_selection() const
{
    return {get_feature_indices(VariableRole::Input),
            get_feature_indices(VariableRole::Decoder),
            get_feature_indices(VariableRole::Target)};
}

void Dataset::fill_batch(Batch& batch,
                         const vector<Index>& sample_indices,
                         const FeatureSelection& features,
                         FillMode mode) const
{
    if (can_device_gather(batch, features))
    {
        start_device_gather(batch, sample_indices, features);
        return;
    }

    fill_batch_host(batch, sample_indices, features, mode);
}

bool Dataset::can_device_gather(const Batch& batch,
                                const FeatureSelection& features) const
{
    return batch.uses_cuda() && is_device_resident() && batch.decoder.shape.empty()
        && is_contiguous(features.inputs) && is_contiguous(features.targets);
}

DeviceGather& Dataset::start_device_gather(Batch& batch,
                                           const vector<Index>& sample_indices,
                                           const FeatureSelection& features) const
{
    throw_if(ssize(sample_indices) != batch.batch_size, "fill_batch sample count does not match the batch size.");
    DeviceGather& gather = batch.device_gather
        ? *batch.device_gather
        : batch.device_gather.emplace();

    gather.row_indices.resize(sample_indices.size());
    const Index rows = get_samples_number();
    ranges::transform(sample_indices, gather.row_indices.begin(), [rows](Index row)
    {
        throw_if(row < 0 || row >= rows, "Resident batch sample index {} is outside the dataset.", row);
        return int(row);
    });
    gather.input_col_offset = features.inputs.empty() ? 0 : features.inputs.front();
    gather.target_col_offset = features.targets.empty() ? 0 : features.targets.front();

    return gather;
}

void Dataset::fill_batch_host(Batch& batch,
                              const vector<Index>& sample_indices,
                              const FeatureSelection& features,
                              FillMode mode) const
{
    throw_if(ssize(sample_indices) != batch.batch_size, "fill_batch sample count does not match the batch size.");
    const vector<Index>& input_indices = features.inputs;
    const vector<Index>& decoder_indices = features.decoder;
    const vector<Index>& target_indices = features.targets;

    const bool on_gpu = batch.uses_cuda();

    batch.device_gather.reset();

    float* const input_buffer = on_gpu
        ? batch.input.host.as<float>()
        : batch.input.buffer.as<float>();
    float* const decoder_buffer = on_gpu
        ? batch.decoder.host.as<float>()
        : batch.decoder.buffer.as<float>();
    float* const target_buffer = on_gpu
        ? batch.target.host.as<float>()
        : batch.target.buffer.as<float>();

    if (batch.input.column_contiguity == ColumnContiguity::Unknown && !input_indices.empty())
        batch.input.column_contiguity = classify_column_contiguity(input_indices);
    if (batch.decoder.column_contiguity == ColumnContiguity::Unknown && !decoder_indices.empty())
        batch.decoder.column_contiguity = classify_column_contiguity(decoder_indices);
    if (batch.target.column_contiguity == ColumnContiguity::Unknown && !target_indices.empty())
        batch.target.column_contiguity = classify_column_contiguity(target_indices);

    fill_inputs(sample_indices, input_indices, input_buffer, mode, batch.input.column_contiguity);

    if (!batch.decoder.shape.empty())
        fill_decoder(sample_indices, decoder_indices, decoder_buffer, mode, batch.decoder.column_contiguity);

    fill_targets(sample_indices, target_indices, target_buffer, mode, batch.target.column_contiguity);

}

void Dataset::samples_from_JSON(const Json *samples_element)
{
    throw_if(!samples_element,
             "Samples element is nullptr.\n");

    const Index samples_number = read_json_index(samples_element, "SamplesNumber");

    sample_ids.clear();

    if (has_sample_ids)
    {
        const Json* const ids = samples_element->find("SamplesId");

        if (ids && ids->is_array())
        {
            sample_ids = read_json_strings(samples_element, "SamplesId");
            throw_if(ssize(sample_ids) != samples_number,
                     "The dataset holds {} sample ids for {} samples.", ssize(sample_ids), samples_number);
        }
        else
        {
            // Saved before as one string joined with the separator, which an id
            // holding the separator split in two, moving every later id one
            // sample on. Such ids are dropped rather than shown against the
            // wrong samples.
            sample_ids = get_tokens(read_json_string(samples_element, "SamplesId"), get_separator_string());

            if (ssize(sample_ids) != samples_number)
            {
                logging::warning() << "The sample ids saved with this dataset do not match its "
                                   << samples_number << " samples and are not used.\n";
                sample_ids.assign(size_t(samples_number), string());
            }
        }
    }

    on_sample_roles_changed();
    sample_roles.assign(size_t(samples_number), SampleRole::Training);

    if (!variables.empty())
        set_sample_roles(get_tokens(read_json_string(samples_element, "SampleRoles"), " "));

    resize_data_from_JSON(samples_number);
}

}
