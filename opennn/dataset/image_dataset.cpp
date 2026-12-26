// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/dataset/image_dataset.h"
#include "opennn/dataset/batch.h"
#include "opennn/core/log.h"

#include <utility>

#include "opennn/core/device_backend.h"
#include "opennn/core/io_utilities.h"
#include "opennn/core/random_utilities.h"
#include "opennn/core/scaling.h"
#include "opennn/core/string_utilities.h"
#include "opennn/core/tensor_types.h"
#include "opennn/dataset/image_processing.h"

namespace opennn
{

static bool has_configured_augmentation(const ImageAugmentationPolicy& policy)
{
    return policy.reflection_axis_x
        || policy.reflection_axis_y
        || policy.rotation_minimum != 0.0f
        || policy.rotation_maximum != 0.0f
        || policy.horizontal_translation_minimum != 0.0f
        || policy.horizontal_translation_maximum != 0.0f
        || policy.vertical_translation_minimum != 0.0f
        || policy.vertical_translation_maximum != 0.0f;
}

static void validate_augmentation_range(string_view name, float minimum, float maximum,
                                       double exclusive_limit = numeric_limits<double>::infinity())
{
    throw_if(!isfinite(minimum) || !isfinite(maximum),
             "Image augmentation {} bounds must be finite.", name);
    throw_if(minimum > maximum,
             "Image augmentation {} minimum must not exceed maximum.", name);
    throw_if(double(minimum) <= -exclusive_limit || double(maximum) >= exclusive_limit,
             "Image augmentation {} bounds must fit the signed pixel-index range (-{}, {}).",
             name, exclusive_limit, exclusive_limit);
}

static float sample_augmentation_value(RandomStream& random, float minimum, float maximum)
{
    if (minimum == maximum)
        return minimum;

    return float(lerp(double(minimum), double(maximum), double(random.uniform())));
}

static Index sample_augmentation_shift(RandomStream& random, float minimum, float maximum)
{
    return static_cast<Index>(llround(sample_augmentation_value(random, minimum, maximum)));
}

static ImageAffineTransform draw_image_transform(RandomStream& random, const ImageAugmentationPolicy& policy)
{
    ImageAffineTransform transform;
    transform.flip_x = policy.reflection_axis_x && random.uniform() < 0.5f;
    transform.flip_y = policy.reflection_axis_y && random.uniform() < 0.5f;
    if (policy.rotation_minimum != 0.0f || policy.rotation_maximum != 0.0f)
    {
        const float angle = remainder(sample_augmentation_value(random, policy.rotation_minimum,
                                                                policy.rotation_maximum), 360.0f);
        const float radians = -angle * numbers::pi_v<float> / 180.0f;
        transform.cosine = cos(radians);
        transform.sine = sin(radians);
    }
    if (policy.horizontal_translation_minimum != 0.0f || policy.horizontal_translation_maximum != 0.0f)
        transform.shift_x = sample_augmentation_shift(random, policy.horizontal_translation_minimum,
                                                       policy.horizontal_translation_maximum);
    if (policy.vertical_translation_minimum != 0.0f || policy.vertical_translation_maximum != 0.0f)
        transform.shift_y = sample_augmentation_shift(random, policy.vertical_translation_minimum,
                                                       policy.vertical_translation_maximum);
    return transform;
}

// Pixel shifts that the rounded uniform draw reaches with positive probability.
static double count_augmentation_shifts(float minimum, float maximum)
{
    return minimum == maximum
        ? 1.0
        : ceil(double(maximum) + 0.5) - floor(double(minimum) - 0.5) - 1.0;
}

static bool reaches_zero_shift(float minimum, float maximum)
{
    return minimum == maximum
        ? llround(minimum) == 0
        : minimum < 0.5f && maximum > -0.5f;
}

// Distinct non-identity transformations the policy draws; a rotation range is unbounded.
static double count_augmentation_variants(const ImageAugmentationPolicy& policy)
{
    if (policy.rotation_minimum < policy.rotation_maximum)
        return numeric_limits<double>::infinity();

    const bool reaches_identity = remainder(policy.rotation_minimum, 360.0f) == 0.0f
        && reaches_zero_shift(policy.horizontal_translation_minimum, policy.horizontal_translation_maximum)
        && reaches_zero_shift(policy.vertical_translation_minimum, policy.vertical_translation_maximum);

    return (policy.reflection_axis_x ? 2.0 : 1.0)
         * (policy.reflection_axis_y ? 2.0 : 1.0)
         * count_augmentation_shifts(policy.horizontal_translation_minimum, policy.horizontal_translation_maximum)
         * count_augmentation_shifts(policy.vertical_translation_minimum, policy.vertical_translation_maximum)
         - (reaches_identity ? 1.0 : 0.0);
}

// Copy 0 is the original image; later copies draw from the sample's epoch stream
// and repeat neither the original nor each other while the policy allows.
static ImageAffineTransform sample_image_transform(uint64_t seed, Index sample, Index copy,
                                                   const ImageAugmentationPolicy& policy)
{
    RandomStream random(derive_random_seed(seed, uint64_t(sample)));

    return draw_distinct(random, ImageAffineTransform{}, copy, count_augmentation_variants(policy),
                         [&policy](RandomStream& stream) { return draw_image_transform(stream, policy); });
}

static string image_cache_signature(const filesystem::path& root, const Shape& shape,
                                    const vector<filesystem::path>& paths)
{
    const string source = filesystem::canonical(root).generic_string();
    string signature = format("OpenNN image cache v2\n{}x{}x{}\n{}:{}\n",
                              shape[0], shape[1], shape[2], source.size(), source);
    for (const auto& path : paths)
    {
        const string name = path.lexically_relative(root).generic_string();
        format_to(back_inserter(signature), "{}:{} {} {}\n", name.size(), name,
                  filesystem::file_size(path), filesystem::last_write_time(path).time_since_epoch().count());
    }
    return signature;
}

static constexpr Index image_decode_chunk = 256;

// Decodes images on every thread, one chunk at a time, so the progress bar moves and the
// buffers that finish_chunk writes in order stay small. The first error stops the load.
template<typename Decode, typename FinishChunk>
static void decode_images_in_chunks(Index count, Index scratch_size, bool display,
                                    Decode decode, FinishChunk finish_chunk)
{
    string error;

    for (Index begin = 0; begin < count; begin += image_decode_chunk)
    {
        const Index end = min(count, begin + image_decode_chunk);

        #pragma omp parallel
        {
            vector<float> scratch(static_cast<size_t>(scratch_size));

            #pragma omp for schedule(dynamic)
            for (Index i = begin; i < end; ++i)
            {
                try
                {
                    decode(i, scratch.data());
                }
                catch (const exception& e)
                {
                    #pragma omp critical
                    { if (error.empty()) error = e.what(); }
                }
            }
        }

        throw_if(!error.empty(), error);

        finish_chunk(begin, end);

        if (display)
            display_progress_bar(end, count);
    }
}

ImageDataset::ImageDataset(const filesystem::path& new_data_path)
    : ImageDataset(new_data_path, {})
{
}

ImageDataset::ImageDataset(const filesystem::path& new_data_path,
                           const Shape& new_input_shape) : Dataset()
{
    data_path = new_data_path;
    storage_mode = StorageMode::BinaryFile;
    requested_input_shape = new_input_shape;

    read_images();
}

void ImageDataset::set_augmentation_policy(const ImageAugmentationPolicy& new_policy)
{
    validate_augmentation_range("rotation", new_policy.rotation_minimum, new_policy.rotation_maximum);
    const double shift_limit = -double(numeric_limits<Index>::min());
    validate_augmentation_range("horizontal translation", new_policy.horizontal_translation_minimum,
                                new_policy.horizontal_translation_maximum, shift_limit);
    validate_augmentation_range("vertical translation", new_policy.vertical_translation_minimum,
                                new_policy.vertical_translation_maximum, shift_limit);
    validate_augmentation_factor(new_policy.factor, count_augmentation_variants(new_policy));
    if (is_device_resident()) disable_device_residency();

    augmentation_policy = new_policy;
}

Index ImageDataset::get_augmentation_factor() const
{
    return augmentation_policy.enabled && count_augmentation_variants(augmentation_policy) > 0.0
        ? augmentation_policy.factor
        : 0;
}

void ImageDataset::enable_device_residency()
{
    if (!device::is_cuda_build()) return;
    if (augmentation_policy.enabled)
    {
        if (is_device_resident()) disable_device_residency();
        return;
    }
    upload_device_samples();
}

void ImageDataset::set_input_scaling(const vector<Descriptives>& descriptives,
                                     const vector<ScalerMethod>& scalers,
                                     float min_range,
                                     float max_range)
{
    const Index channels = get_channels_number();
    throw_if(ssize(descriptives) != channels || ssize(scalers) != channels,
             "ImageDataset::set_input_scaling: channel count mismatch.");

    validate_scaling_range(min_range, max_range);
    vector<ImageChannelScale> prepared;
    bool extended = false;
    if (!ranges::all_of(scalers, [](auto method) { return method == ScalerMethod::ImageMinMax; }))
    {
        prepared.resize(channels);
        for (Index i = 0; i < channels; ++i)
        {
            const auto f = scaling_factors(false, scalers[i], descriptives[i], min_range, max_range);
            const float slope = f.multiplier / f.divisor;
            const bool log = scalers[i] == ScalerMethod::Logarithm;
            if (log || f.center != 0.0f || (f.divisor != 1.0f && f.multiplier != 1.0f)
                || (f.multiplier != 0.0f && !std::isnormal(slope)))
            {
                prepared[i] = {f.multiplier, f.offset, f.center, f.divisor, log};
                extended = true;
            }
            else prepared[i] = {slope, f.offset};
        }
    }

    disable_device_residency();
    input_channels = std::move(prepared);
    extended_scaling = extended;
}

FeatureScaling ImageDataset::prepare_training_scaling(
    VariableRole role,
    const FeatureScaling& requested,
    Index expected_features)
{
    throw_if(role != VariableRole::Input,
             "ImageDataset supports training scaling only for inputs.");
    throw_if(expected_features != get_channels_number(),
             "ImageDataset training scaling expects {} channels, got {}.",
             get_channels_number(), expected_features);

    set_input_scaling(requested.descriptives,
                      requested.scalers,
                      requested.min_range,
                      requested.max_range);
    return requested;
}

bool ImageDataset::configure_training_inputs(bool apply_in_batch)
{
    if (!apply_in_batch)
    {
        // The network consumes raw pixels, including any branch that reads the external input.
        disable_device_residency();
        input_channels.assign(get_channels_number(), ImageChannelScale{1.0f, 0.0f});
        extended_scaling = false;
    }
    return apply_in_batch;
}

void ImageDataset::clear_training_scaling() noexcept
{
    input_channels.clear();
    extended_scaling = false;

    if (is_device_resident()) disable_device_residency();
}

void ImageDataset::to_JSON(Json& json) const
{
    Json& dataset_json = write_dataset_json(json, {
        {"FileType", "image"},
        {"Path", data_path.string()},
        {"HasSamplesId", has_sample_ids},
        {"Channels", to_string(input_shape[2])},
        {"Width", to_string(input_shape[1])},
        {"Height", to_string(input_shape[0])},
        {"RandomAugmentation", to_string(augmentation_policy.enabled)},
        {"RandomReflectionAxisX", to_string(augmentation_policy.reflection_axis_x)},
        {"RandomReflectionAxisY", to_string(augmentation_policy.reflection_axis_y)},
        {"RandomRotationMinimum", to_string(augmentation_policy.rotation_minimum)},
        {"RandomRotationMaximum", to_string(augmentation_policy.rotation_maximum)},
        {"RandomHorizontalTranslationMinimum", to_string(augmentation_policy.horizontal_translation_minimum)},
        {"RandomHorizontalTranslationMaximum", to_string(augmentation_policy.horizontal_translation_maximum)},
        {"RandomVerticalTranslationMinimum", to_string(augmentation_policy.vertical_translation_minimum)},
        {"RandomVerticalTranslationMaximum", to_string(augmentation_policy.vertical_translation_maximum)},
        {"AugmentationFactor", to_string(augmentation_policy.factor)},
        {"Codification", get_codification_string()},
        {"StorageMode", get_storage_mode_string()}
    });

    dataset_json.set("Display", display);
}

void ImageDataset::augment_inputs(const span<float> input_data, Index batch_size) const
{
    if (!augmentation_policy.enabled || batch_size <= 0) return;

    const Index pixels = Index(pixel_number);

    throw_if(ssize(input_data) < batch_size * pixels,
             "ImageDataset::augment_inputs: buffer holds {} values but {} samples x {} pixels = {} are required.",
             ssize(input_data), batch_size, pixels, batch_size * pixels);

    // Without sample identities, each image takes the first copy of its position.
    AugmentedSamples samples{vector<Index>(size_t(batch_size)), vector<Index>(size_t(batch_size), 1)};
    iota(samples.sources.begin(), samples.sources.end(), Index(0));
    const vector<ImageAffineTransform> transforms = sample_augmentation_transforms(samples);

    #pragma omp parallel
    {
        vector<float> image(static_cast<size_t>(pixels));

        #pragma omp for schedule(static)
        for (Index i = 0; i < batch_size; ++i)
        {
            if (transforms[size_t(i)] == ImageAffineTransform{}) continue;

            float* const sample = input_data.data() + i * pixels;
            copy_n(sample, pixels, image.data());
            transform_image(image.data(), sample, input_shape[0], input_shape[1], input_shape[2], transforms[size_t(i)]);
        }
    }
}

vector<ImageAffineTransform> ImageDataset::sample_augmentation_transforms(const AugmentedSamples& samples) const
{
    const uint64_t seed = get_augmentation_seed();

    vector<ImageAffineTransform> transforms(samples.sources.size());

    for (size_t i = 0; i < transforms.size(); ++i)
        transforms[i] = sample_image_transform(seed, samples.sources[i], samples.copies[i], augmentation_policy);

    return transforms;
}

void ImageDataset::from_JSON(const Json& data_set_document)
{
    const Json* const image_dataset_element = get_json_root(data_set_document, "Dataset");

    const Json* const data_source_element = require_json_field(image_dataset_element, "DataSource");

    // The policy is validated before anything else changes, so a rejected
    // document leaves storage, shape and residency as they were.
    ImageAugmentationPolicy parsed_policy;
    parsed_policy.reflection_axis_x = read_json_bool(data_source_element, "RandomReflectionAxisX");
    parsed_policy.reflection_axis_y = read_json_bool(data_source_element, "RandomReflectionAxisY");
    parsed_policy.rotation_minimum = read_json_float(data_source_element, "RandomRotationMinimum");
    parsed_policy.rotation_maximum = read_json_float(data_source_element, "RandomRotationMaximum");
    parsed_policy.horizontal_translation_minimum = read_json_float(data_source_element, "RandomHorizontalTranslationMinimum");
    parsed_policy.horizontal_translation_maximum = read_json_float(data_source_element, "RandomHorizontalTranslationMaximum");
    parsed_policy.vertical_translation_minimum = read_json_float(data_source_element, "RandomVerticalTranslationMinimum");
    parsed_policy.vertical_translation_maximum = read_json_float(data_source_element, "RandomVerticalTranslationMaximum");
    parsed_policy.factor = read_json_index(data_source_element, "AugmentationFactor", 1);
    parsed_policy.enabled = data_source_element->has("RandomAugmentation")
                          ? read_json_bool(data_source_element, "RandomAugmentation")
                          : has_configured_augmentation(parsed_policy);
    set_augmentation_policy(parsed_policy);

    set_data_path(read_json_string(data_source_element, "Path"));

    set_has_ids(read_json_bool(data_source_element, "HasSamplesId"));

    const Index requested_height = read_json_index(data_source_element, "Height");
    const Index requested_width = read_json_index(data_source_element, "Width");
    const Index requested_channels = read_json_index(data_source_element, "Channels");

    if (max({ requested_height, requested_width, requested_channels }) > 0)
        requested_input_shape = { requested_height, requested_width, requested_channels };
    else
        requested_input_shape.clear();

    if (min({ requested_height, requested_width, requested_channels }) > 0)
        set_shape(VariableRole::Input, requested_input_shape);

    set_codification(read_json_string(data_source_element, "Codification"));
    set_storage_mode(data_source_element->has("StorageMode")
                   ? read_json_string(data_source_element, "StorageMode")
                   : "BinaryFile");

    const auto restore_without_samples = [this, image_dataset_element]()
    {
        read_json_blocks(image_dataset_element);

        sample_roles.clear();
        sample_labels.clear();
        data.resize(0, 0);

        set_shape(VariableRole::Target, { get_features_number(VariableRole::Target) });

        classes_number = 0;
        if (const vector<Variable> targets = get_variables(VariableRole::Target); !targets.empty())
            classes_number = uint32_t(targets.front().get_categories_number());

        pixel_number = 1;
        for (size_t axis = 0; axis < 3; ++axis)
            pixel_number *= uint64_t(input_shape[axis]);
    };

    const bool images_missing = requested_input_shape.get_rank() == 3
        && image_dataset_element->has("Variables")
        && !data_path.empty()
        && !filesystem::exists(data_path);

    if (images_missing)
    {
        logging::warning() << "ImageDataset: image directory \"" << data_path.string()
                           << "\" is missing; loading the dataset without samples for deployment use.\n";
        restore_without_samples();
        return;
    }

    read_images();

    if (saved_samples_match_source(image_dataset_element, "ImageDataset"))
        read_json_blocks(image_dataset_element);
}

VectorI ImageDataset::calculate_target_distribution() const
{
    VectorI distribution = VectorI::Zero(Index(classes_number));

    for (const int32_t label : sample_labels)
        if (label >= 0 && label < distribution.size())
            distribution(label)++;

    return distribution;
}

void ImageDataset::read_images()
{
    invalidate_data();
    const chrono::high_resolution_clock::time_point start_time = chrono::high_resolution_clock::now();

    data.resize(0, 0);
    cache_reader.close();

    if (data_path.empty())
    {
        sample_labels.clear();
        sample_roles.clear();
        return;
    }

    const vector<filesystem::path> candidate_folders =
        list_directories(data_path, [](const filesystem::path& folder)
                         { return !folder.filename().string().starts_with('.'); });

    vector<filesystem::path> directory_path;
    vector<filesystem::path> paths;
    vector<int32_t> labels;
    map<string, size_t> skipped_formats;

    for (const filesystem::path& folder : candidate_folders)
    {
        vector<filesystem::path> folder_files;
        for (const auto& entry : filesystem::directory_iterator(folder))
        {
            if (!entry.is_regular_file()) continue;
            const auto& path = entry.path();
            if (is_supported_image_file(path))
                folder_files.push_back(path);
            else if (!path.filename().string().starts_with('.'))
                ++skipped_formats[ascii_lowercase(path.extension().string())];
        }

        if (folder_files.empty())
            continue;

        ranges::sort(folder_files);
        const int32_t class_index = int32_t(directory_path.size());
        directory_path.push_back(folder);
        for (auto& p : folder_files)
        {
            paths.emplace_back(std::move(p));
            labels.push_back(class_index);
        }
    }

    const Index folders_number = directory_path.size();

    for (const auto& [extension, count] : skipped_formats)
        logging::warning() << "ImageDataset: skipped " << count << " file(s) with "
                           << (extension.empty() ? "no extension" : "extension " + extension)
                           << " in " << data_path.string() << ". Supported formats: BMP, PNG and JPEG.\n";

    throw_if(folders_number < 2,
        "ImageDataset: image classification requires at least two non-empty class folders.");

    const Index samples_number = paths.size();

    throw_if(samples_number == 0, "No images in folder.");

    const Tensor3 first_image = load_image(paths[0]);

    Index height = first_image.dimension(0);
    Index width = first_image.dimension(1);
    Index channels = first_image.dimension(2);

    if (!requested_input_shape.empty())
    {
        throw_if(requested_input_shape.get_rank() != 3,
                 "ImageDataset: requested input shape must be {height, width, channels}.");

        Index* const geometry[] = { &height, &width, &channels };

        for (size_t axis = 0; axis < 3; ++axis)
            if (const Index requested = requested_input_shape[axis]; requested > 0)
                *geometry[axis] = requested;

        throw_if(min({ height, width, channels }) <= 0,
                 "ImageDataset: image dimensions must be positive, got {}x{}x{}.",
                 height, width, channels);
    }

    const Index pixels_number = height * width * channels;

    const Index targets_number = (folders_number == 2) ? 1 : folders_number;

    input_shape  = { height, width, channels };
    target_shape = { targets_number };
    pixel_number = uint64_t(pixels_number);
    classes_number = uint32_t(folders_number);

    variables.assign(2, Variable());

    Variable& image_variable = variables[0];
    image_variable.name = "image";
    image_variable.type = VariableType::Numeric;
    image_variable.role = VariableRole::Input;
    image_variable.features = pixels_number;

    vector<string> categories(folders_number);
    ranges::transform(directory_path, categories.begin(),
                      [](const filesystem::path& p) { return p.filename().string(); });

    const bool binary_target = (targets_number == 1);

    Variable& target_variable = variables[1];
    target_variable.name = binary_target ? categories[0] + "_" + categories[1] : "Class";
    target_variable.role = VariableRole::Target;
    target_variable.type = binary_target ? VariableType::Binary : VariableType::Categorical;
    target_variable.set_categories(categories);
    target_variable.scaler = ScalerMethod::None;

    sample_labels = std::move(labels);

    sample_roles.assign(samples_number, SampleRole::Training);

    string load_kind;

    if (storage_mode == StorageMode::Matrix)
    {
        data.resize(samples_number, pixels_number);

        decode_images_in_chunks(samples_number, 0, display,
                                [&](Index i, float*) { load_image(paths[i], &data(i, 0), height, width, channels); },
                                [](Index, Index) {});

        load_kind = "loaded into memory";
    }
    else
    {
        const filesystem::path cache_folder = cache_directory.empty()
            ? data_path / ".cache"
            : cache_directory / (data_path.filename().string() + ".cache");

        cache_path = cache_folder / "images.bin";

        const string signature = image_cache_signature(data_path, input_shape, paths);
        const uint64_t pixel_bytes = uint64_t(samples_number) * pixel_number;

        const auto open_matching_cache = [&]
        {
            cache_reader.open(cache_path);
            const uint64_t total_bytes = cache_reader.file_size();

            if (total_bytes > pixel_bytes && total_bytes - pixel_bytes == signature.size())
            {
                string trailer(signature.size(), '\0');
                cache_reader.read_at(span(trailer), pixel_bytes);
                if (trailer == signature) return true;
            }
            cache_reader.close();
            return false;
        };

        const bool cache_valid = filesystem::exists(cache_path) && open_matching_cache();
        if (!cache_valid)
        {
            write_image_cache(paths, signature);
            throw_if(!open_matching_cache(), "ImageDataset: cache changed while opening {}.", cache_path.string());
        }

        load_kind = cache_valid ? "loaded from cache" : "cache built";
    }

    split_samples_random();

    if (display)
    {
        const long long total_milliseconds = chrono::duration_cast<chrono::milliseconds>(
            chrono::high_resolution_clock::now() - start_time).count();

        const long long minutes = total_milliseconds / 60000;
        const long long seconds = (total_milliseconds % 60000) / 1000;
        const long long milliseconds = total_milliseconds % 1000;

        logging::info() << "\nImage dataset " << load_kind
             << " in: " << minutes << " minutes, "
             << seconds << " seconds, "
             << milliseconds << " milliseconds.\n";
    }
}

void ImageDataset::write_image_cache(const vector<filesystem::path>& paths, const string& trailer) const
{
    const Index samples_number = ssize(paths);
    const Index height = input_shape[0];
    const Index width = input_shape[1];
    const Index channels = input_shape[2];
    const Index pixels_number = Index(pixel_number);

    FileWriter writer(cache_path);

    vector<uint8_t> pixels(static_cast<size_t>(min(samples_number, image_decode_chunk) * pixels_number));

    decode_images_in_chunks(samples_number, pixels_number, display,
        [&](Index i, float* image)
        {
            load_image(paths[i], image, height, width, channels);

            Map<Array<uint8_t, Dynamic, 1>>(pixels.data() + (i % image_decode_chunk) * pixels_number, pixels_number) =
                (Map<const Array<float, Dynamic, 1>>(image, pixels_number).max(0.0f).min(255.0f) + 0.5f).cast<uint8_t>();
        },
        [&](Index begin, Index end) { writer.write(span(pixels.data(), size_t((end - begin) * pixels_number))); });

    writer.write(span(trailer));

    writer.commit();
}

optional<ImageTransformBatch> ImageDataset::get_gpu_image_transform(Index samples) const
{
    if (!augmentation_policy.enabled) return nullopt;
    ImageTransformBatch transform;
    transform.samples = transform.sources = samples;
    transform.height = transform.output_height = input_shape[0];
    transform.width = transform.output_width = input_shape[1];
    transform.channels = input_shape[2];
    transform.float_input = storage_mode == StorageMode::Matrix;
    transform.extended_scaling = extended_scaling;
    transform.enabled = true;
    return transform;
}

void ImageDataset::fill_augmented_batch(Batch& batch, const vector<Index>& sample_indices,
                                        const FeatureSelection& features) const
{
    throw_if(ssize(sample_indices) != batch.batch_size,
             "fill_batch sample count does not match the batch size.");
    const AugmentedSamples samples = resolve_augmented_samples(sample_indices);
    const vector<ImageAffineTransform> transforms = sample_augmentation_transforms(samples);
    const auto transform = *get_gpu_image_transform(batch.batch_size);
    const auto parameters = batch.prepare_image_transform(transform);
    if (!input_channels.empty())
        ranges::copy(input_channels, batch.image_channel_scales().begin());
    for (Index i = 0; i < batch.batch_size; ++i)
    {
        auto& affine = parameters[size_t(i)].affine;
        affine = transforms[size_t(i)];
        affine.shift_x = clamp(affine.shift_x, -transform.width, transform.width);
        affine.shift_y = clamp(affine.shift_y, -transform.height, transform.height);
        if (!transform.float_input)
            cache_reader.read_at(span(batch.input.host.as<uint8_t>() + size_t(i) * pixel_number,
                                      size_t(pixel_number)), uint64_t(samples.sources[size_t(i)]) * pixel_number);
    }
    if (transform.float_input)
        fill_tensor_data(data, samples.sources, features.inputs,
                          span(batch.input.host.as<float>(), size_t(batch.batch_size * input_shape.size())),
                          classify_column_contiguity(features.inputs));
    fill_targets(sample_indices, features.targets, batch.target.host.as<float>(), FillMode::Training);
}

void ImageDataset::fill_batch(Batch& batch,
                               const vector<Index>& sample_indices,
                               const FeatureSelection& features,
                               FillMode mode) const
{
    batch.image_transform.reset();
    batch.packed_image_input.reset();
    // Resident pixels are in training units. Inference takes the original pixels.
    if (mode == FillMode::Inference && is_device_resident())
        return fill_batch_host(batch, sample_indices, features, mode);
    if (batch.uses_cuda() && mode == FillMode::Training && augmentation_policy.enabled)
        return fill_augmented_batch(batch, sample_indices, features);
    if (!batch.pack_image_input || !batch.uses_cuda() || !supports_byte_inputs()
        || mode == FillMode::Inference || is_device_resident())
        return Dataset::fill_batch(batch, sample_indices, features, mode);

    throw_if(ssize(sample_indices) != batch.batch_size,
             "fill_batch sample count does not match the batch size.");
    batch.device_gather.reset();
    PackedImageInput& packed = batch.packed_image_input.emplace();
    packed.channels = int(get_channels_number());
    if (extended_scaling)
        ranges::copy(input_channels, packed.transforms.emplace().begin());
    else for (int c = 0; c < packed.channels; ++c)
    {
        const auto channel = input_channels.empty() ? ImageChannelScale{} : input_channels[c];
        packed.scale[c] = channel.scale;
        packed.offset[c] = channel.offset;
    }
    for (Index i = 0; i < batch.batch_size; ++i)
    {
        const Index index = sample_indices[size_t(i)];
        throw_if(index < 0 || index >= ssize(sample_labels),
                 "ImageDataset input sample index is out of range.");
        cache_reader.read_at(span(batch.input.host.as<uint8_t>() + size_t(i) * pixel_number,
                                  size_t(pixel_number)), uint64_t(index) * pixel_number);
    }
    fill_targets(sample_indices, features.targets, batch.target.host.as<float>(), mode);
}

void ImageDataset::fill_inputs(const vector<Index>& sample_indices,
                               const vector<Index>& input_indices,
                               float* input_data,
                               FillMode mode,
                               ColumnContiguity column_contiguity) const
{
    const Index batch_size = ssize(sample_indices);
    const Index channels = input_shape[2];
    const Index pixels_per_image = Index(pixel_number);
    const Index pixels_per_channel = pixels_per_image / channels;

    const span<float> input_span(input_data, size_t(batch_size * pixels_per_image));

    const bool apply_scaling = mode != FillMode::Inference;
    const bool apply_augmentation = mode == FillMode::Training && augmentation_policy.enabled;
    const AugmentedSamples samples = apply_augmentation
        ? resolve_augmented_samples(sample_indices)
        : AugmentedSamples{sample_indices, {}};

    const auto scale_sample = [&](float* sample)
    {
        if (!apply_scaling) return;

        if (input_channels.empty())
        {
            Map<Array<float, Dynamic, 1>>(sample, pixels_per_image) *= 1.0f / 255.0f;
            return;
        }

        Map<MatrixR> pixels(sample, pixels_per_channel, channels);
        for (Index c = 0; c < channels; ++c)
        {
            auto values = pixels.col(c).array();
            const auto& channel = input_channels[c];
            if (channel.logarithmic) values = values.max(EPSILON).log();
            else if (channel.scale == 0.0f) values.setConstant(channel.offset);
            else if (!extended_scaling) values = values * channel.scale + channel.offset;
            else values = scaling_detail::Factors{channel.center, channel.divisor, channel.scale, channel.offset}.apply(values);
        }
    };

    const bool scale_in_fill = !apply_augmentation && storage_mode != StorageMode::Matrix;
    const vector<ImageAffineTransform> transforms = apply_augmentation
        ? sample_augmentation_transforms(samples)
        : vector<ImageAffineTransform>();

    // An augmented copy is gathered from its source pixels in one pass.
    const auto place_sample = [&](const auto* source, Index i)
    {
        float* const destination = input_data + i * pixels_per_image;

        if (apply_augmentation && transforms[size_t(i)] != ImageAffineTransform{})
            transform_image(source, destination, input_shape[0], input_shape[1], channels, transforms[size_t(i)]);
        else
            copy_n(source, pixels_per_image, destination);
    };

    if (storage_mode == StorageMode::Matrix && !apply_augmentation)
        fill_tensor_data(data, samples.sources, input_indices, input_span, column_contiguity);
    else if (storage_mode == StorageMode::Matrix)
    {
        #pragma omp parallel for schedule(static)
        for (Index i = 0; i < batch_size; ++i)
            place_sample(&data(samples.sources[size_t(i)], 0), i);
    }
    else
    {
        string omp_error;

        const int workers = max(1, min(omp_get_max_threads(), to_int(batch_size)));

        #pragma omp parallel num_threads(workers)
        {
            vector<uint8_t> buffer(static_cast<size_t>(pixels_per_image));

            #pragma omp for schedule(dynamic)
            for (Index i = 0; i < batch_size; ++i)
            {
                try
                {
                    const Index sample_index = samples.sources[size_t(i)];
                    throw_if(sample_index < 0 || sample_index >= ssize(sample_labels),
                             "ImageDataset input sample index is out of range.");

                    const uint64_t off = uint64_t(sample_index) * pixel_number;
                    cache_reader.read_at(span(buffer), off);

                    place_sample(buffer.data(), i);

                    if (scale_in_fill)
                        scale_sample(input_data + i * pixels_per_image);
                }
                catch (const exception& e)
                {
                    #pragma omp critical
                    { if (omp_error.empty()) omp_error = e.what(); }
                }
            }
        }

        throw_if(!omp_error.empty(),
                 omp_error);
    }

    if (!scale_in_fill)
    {
        #pragma omp parallel for schedule(static)
        for (Index i = 0; i < batch_size; ++i)
            scale_sample(input_data + i * pixels_per_image);
    }
}

void ImageDataset::fill_targets(const vector<Index>& sample_indices,
                                const vector<Index>& target_indices,
                                float* target_data,
                                FillMode mode,
                                ColumnContiguity) const
{
    const Index batch_size = ssize(sample_indices);
    const Index targets_number = ssize(target_indices);

    if (targets_number == 0) return;

    // Augmented copies share the label of their source image.
    const vector<Index> sources = mode == FillMode::Training && augmentation_policy.enabled
        ? resolve_augmented_samples(sample_indices).sources
        : sample_indices;

    for (const Index sample_index : sources)
        throw_if(sample_index < 0 || sample_index >= ssize(sample_labels),
                 "ImageDataset target sample index is out of range.");

    if (targets_number > 1)
        for (const Index sample_index : sources)
        {
            const int32_t label = sample_labels[size_t(sample_index)];
            throw_if(label < 0 || label >= targets_number,
                     "ImageDataset target label is out of range.");
        }

    if (targets_number == 1)
    {
        ranges::transform(sources, target_data,
                          [this](Index sample_index) { return float(sample_labels[size_t(sample_index)]); });
    }
    else
    {
        fill_n(target_data, batch_size * targets_number, 0.0f);

        #pragma omp parallel for
        for (Index i = 0; i < batch_size; ++i)
        {
            const int32_t label = sample_labels[size_t(sources[size_t(i)])];
            target_data[i * targets_number + label] = 1.0f;
        }
    }
}

}
