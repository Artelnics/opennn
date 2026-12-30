// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/dataset/dataset.h"
#include "opennn/core/io_utilities.h"
#include "opennn/core/statistics.h"
#include "opennn/core/variable.h"

namespace opennn
{

struct ImageAugmentationPolicy
{
    bool enabled = false;
    bool reflection_axis_x = false;
    bool reflection_axis_y = false;
    float rotation_minimum = 0.0f;
    float rotation_maximum = 0.0f;
    float horizontal_translation_minimum = 0.0f;
    float horizontal_translation_maximum = 0.0f;
    float vertical_translation_minimum = 0.0f;
    float vertical_translation_maximum = 0.0f;
    // Augmented copies per training image, in [1, Dataset::MAX_AUGMENTATION_FACTOR].
    Index factor = 1;
};

class ImageDataset : public Dataset
{

public:

    ImageDataset() = default;
    ImageDataset(const filesystem::path&);
    ImageDataset(const filesystem::path&, const Shape&);

    Index get_channels_number() const { return input_shape[2]; }

    void set_augmentation_policy(const ImageAugmentationPolicy&);
    Index get_augmentation_factor() const override;
    void set_input_scaling(const vector<Descriptives>&,
                           const vector<ScalerMethod>&,
                           float,
                           float);

    FeatureScaling prepare_training_scaling(
        VariableRole,
        const FeatureScaling&,
        Index) override;
    bool configure_training_inputs(bool apply_in_batch) override;
    void clear_training_scaling() noexcept override;

    VectorI calculate_target_distribution() const override;

    void enable_device_residency() override;

    void read_images();

    void from_JSON(const Json&) override;
    void to_JSON(Json&) const override;

    void fill_inputs(const vector<Index>&,
                     const vector<Index>&,
                     float*,
                     FillMode,
                     ColumnContiguity column_contiguity = ColumnContiguity::Unknown) const override;

    void fill_targets(const vector<Index>&,
                      const vector<Index>&,
                      float*,
                      FillMode,
                      ColumnContiguity column_contiguity = ColumnContiguity::Unknown) const override;

    void fill_batch(Batch&, const vector<Index>&, const FeatureSelection&, FillMode) const override;

    // Augmented training batches take fill_augmented_batch first; validation never augments.
    bool supports_byte_inputs() const override
    {
        return storage_mode == StorageMode::BinaryFile
            && input_shape.get_rank() == 3 && get_channels_number() >= 1 && get_channels_number() <= 4;
    }

    optional<ImageTransformBatch> get_gpu_image_transform(Index) const override;

    void augment_inputs(span<float>, Index) const;

private:

    vector<ImageAffineTransform> sample_augmentation_transforms(const AugmentedSamples&) const;
    void fill_augmented_batch(Batch&, const vector<Index>&, const FeatureSelection&) const;
    void encode_targets(span<const Index> sources, Index targets_number, float*) const;
    void read_image_record(Index, uint8_t*) const;
    void write_image_cache(const vector<filesystem::path>&, const string& trailer) const;

    ImageAugmentationPolicy augmentation_policy;

    vector<ImageChannelScale> input_channels;
    bool extended_scaling = false;

    filesystem::path cache_path;
    mutable FileReader cache_reader;

    Shape requested_input_shape;

    uint64_t pixel_number = 0;
    uint32_t classes_number = 0;
    vector<int32_t> sample_labels;
};

}
