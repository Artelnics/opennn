// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"

#include "opennn/core/json.h"
#include "opennn/models/models.h"
#include "opennn/network/forward_propagation.h"
#include "opennn/network/network.h"
#include "opennn/network/layers/convolutional_layer.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/network/layers/flatten_layer.h"
#include "opennn/network/layers/scaling_layer.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>

using namespace opennn;

namespace
{

// The smallest ResNet: one basic block of 8 filters after an 8-filter stem.
// Layers: scaling, stem_conv, stem_pool, s0b0_conv1, s0b0_conv2 (residual,
// identity skip), global_avg_pool, flatten, classifier.
unique_ptr<ResNet> build_tiny_resnet(Index classes_number)
{
    return make_unique<ResNet>(Shape{16, 16, 3}, vector<Index>{1}, Shape{8},
                               Shape{classes_number}, false);
}

struct WeightTensor
{
    vector<int64_t> shape;
    vector<float> data;
};

// Random tensors under torchvision's names for the tiny ResNet.
map<string, WeightTensor> random_torchvision_tensors(Index classes_number, unsigned seed)
{
    mt19937 generator(seed);
    uniform_real_distribution<float> value(-1.0f, 1.0f);
    uniform_real_distribution<float> variance(0.5f, 1.5f);

    map<string, WeightTensor> tensors;

    auto random_tensor = [&](const string& name, vector<int64_t> shape, auto& distribution)
    {
        WeightTensor tensor;
        tensor.shape = std::move(shape);
        int64_t size = 1;
        for (const int64_t dimension : tensor.shape) size *= dimension;
        tensor.data.resize(size_t(size));
        for (float& element : tensor.data) element = distribution(generator);
        tensors.emplace(name, std::move(tensor));
    };

    auto conv_bn = [&](const string& convolution, const string& normalization,
                       int64_t filters, int64_t channels, int64_t kernel)
    {
        random_tensor(convolution + ".weight", {filters, channels, kernel, kernel}, value);
        random_tensor(normalization + ".weight", {filters}, variance);
        random_tensor(normalization + ".bias", {filters}, value);
        random_tensor(normalization + ".running_mean", {filters}, value);
        random_tensor(normalization + ".running_var", {filters}, variance);
    };

    conv_bn("conv1", "bn1", 8, 3, 7);
    conv_bn("layer1.0.conv1", "layer1.0.bn1", 8, 8, 3);
    conv_bn("layer1.0.conv2", "layer1.0.bn2", 8, 8, 3);
    random_tensor("fc.weight", {classes_number, 8}, value);
    random_tensor("fc.bias", {classes_number}, value);

    return tensors;
}

void write_safetensors(const filesystem::path& path, const map<string, WeightTensor>& tensors)
{
    Json header = Json::make_object();
    int64_t offset = 0;

    for (const auto& [name, tensor] : tensors)
    {
        const int64_t bytes = int64_t(tensor.data.size() * sizeof(float));

        Json shape = Json::make_array();
        for (const int64_t dimension : tensor.shape) shape.push_back(dimension);

        Json offsets = Json::make_array();
        offsets.push_back(offset);
        offsets.push_back(offset + bytes);

        Json entry = Json::make_object();
        entry.set("dtype", "F32");
        entry.set("shape", shape);
        entry.set("data_offsets", offsets);
        header.set(name, entry);

        offset += bytes;
    }

    // torchvision also stores num_batches_tracked as I64; the loader skips it.
    Json tracked = Json::make_object();
    tracked.set("dtype", "I64");
    tracked.set("shape", Json::make_array());
    Json tracked_offsets = Json::make_array();
    tracked_offsets.push_back(offset);
    tracked_offsets.push_back(offset + 8);
    tracked.set("data_offsets", tracked_offsets);
    header.set("bn1.num_batches_tracked", tracked);

    const string text = header.dump(0);
    const uint64_t header_size = text.size();

    ofstream file(path, ios::binary);
    file.write(reinterpret_cast<const char*>(&header_size), sizeof(header_size));
    file.write(text.data(), streamsize(text.size()));

    for (const auto& [name, tensor] : tensors)
        file.write(reinterpret_cast<const char*>(tensor.data.data()),
                   streamsize(tensor.data.size() * sizeof(float)));

    const int64_t batches = 0;
    file.write(reinterpret_cast<const char*>(&batches), sizeof(batches));
}

filesystem::path temporary_safetensors()
{
    return filesystem::temp_directory_path()
        / ("opennn_resnet_" + to_string(random_device{}()) + ".safetensors");
}

}

TEST(ResNetSafetensorsLoader, LoadsConvolutionsWithTheirStatisticsAndTransposesTheClassifier)
{
    const Index classes_number = 5;
    const unique_ptr<ResNet> network = build_tiny_resnet(classes_number);
    const map<string, WeightTensor> tensors = random_torchvision_tensors(classes_number, 3);

    const filesystem::path path = temporary_safetensors();
    write_safetensors(path, tensors);
    const Index loaded = load_resnet_safetensors(*network, path);
    error_code error;
    filesystem::remove(path, error);

    EXPECT_EQ(loaded, 4);   // three convolutions and the classifier

    // Kernels: torchvision OIHW -> OpenNN OHWI.
    const auto* stem = dynamic_cast<const Convolutional*>(network->get_layer("stem_conv").get());
    ASSERT_NE(stem, nullptr);
    const float* kernel = stem->get_parameter_views()[0].as<float>();
    const vector<float>& reference_kernel = tensors.at("conv1.weight").data;

    for (Index o = 0; o < 8; ++o)
        for (Index h = 0; h < 7; ++h)
            for (Index w = 0; w < 7; ++w)
                for (Index i = 0; i < 3; ++i)
                    ASSERT_FLOAT_EQ(kernel[o*7*7*3 + h*7*3 + w*3 + i],
                                    reference_kernel[size_t(o*3*7*7 + i*7*7 + h*7 + w)]);

    // Batch normalization: gamma and beta are parameters, the running
    // statistics are states, in network order: stem, s0b0_conv1, s0b0_conv2.
    const auto* block_conv = dynamic_cast<const Convolutional*>(network->get_layer("s0b0_conv2").get());
    ASSERT_NE(block_conv, nullptr);
    const vector<TensorView>& views = block_conv->get_parameter_views();
    ASSERT_EQ(views.size(), 3u);
    for (Index c = 0; c < 8; ++c)
    {
        EXPECT_FLOAT_EQ(views[1].as<float>()[c], tensors.at("layer1.0.bn2.weight").data[size_t(c)]);
        EXPECT_FLOAT_EQ(views[2].as<float>()[c], tensors.at("layer1.0.bn2.bias").data[size_t(c)]);
    }

    // The running statistics are reached through the folded parameters:
    // bias = beta - mean * gamma / sqrt(variance + epsilon).
    vector<float> folded_kernel, folded_bias;
    block_conv->get_folded_parameters(folded_kernel, folded_bias);
    ASSERT_EQ(folded_bias.size(), 8u);
    for (Index c = 0; c < 8; ++c)
    {
        const float gamma = tensors.at("layer1.0.bn2.weight").data[size_t(c)];
        const float beta = tensors.at("layer1.0.bn2.bias").data[size_t(c)];
        const float mean = tensors.at("layer1.0.bn2.running_mean").data[size_t(c)];
        const float variance = tensors.at("layer1.0.bn2.running_var").data[size_t(c)];
        EXPECT_NEAR(folded_bias[size_t(c)], beta - mean * gamma / sqrt(variance + 1e-5f), 1e-5f);
    }

    // Classifier: fc.weight [classes][features] -> Dense [features][classes].
    const auto* classifier = dynamic_cast<const opennn::Dense*>(network->get_layer("classifier").get());
    ASSERT_NE(classifier, nullptr);
    const vector<TensorView>& dense_views = classifier->get_parameter_views();
    ASSERT_EQ(dense_views.size(), 2u);
    const vector<float>& fc_weight = tensors.at("fc.weight").data;
    for (Index output = 0; output < classes_number; ++output)
    {
        EXPECT_FLOAT_EQ(dense_views[0].as<float>()[output], tensors.at("fc.bias").data[size_t(output)]);
        for (Index input = 0; input < 8; ++input)
            EXPECT_FLOAT_EQ(dense_views[1].as<float>()[input * classes_number + output],
                            fc_weight[size_t(output * 8 + input)]);
    }

    Tensor4 images(2, 16, 16, 3);
    images.setRandom();
    const MatrixR outputs = network->calculate_outputs(images);
    EXPECT_TRUE(outputs.allFinite());
}

TEST(ResNetSafetensorsLoader, KeepsTheClassifierWhenTheClassesDiffer)
{
    const unique_ptr<ResNet> network = build_tiny_resnet(3);

    const auto* classifier = dynamic_cast<const opennn::Dense*>(network->get_layer("classifier").get());
    ASSERT_NE(classifier, nullptr);
    const TensorView& weights = classifier->get_parameter_views()[1];
    const vector<float> before(weights.as<float>(), weights.as<float>() + weights.size());

    const filesystem::path path = temporary_safetensors();
    write_safetensors(path, random_torchvision_tensors(1000, 5));
    const Index loaded = load_resnet_safetensors(*network, path);
    error_code error;
    filesystem::remove(path, error);

    EXPECT_EQ(loaded, 3);

    for (Index i = 0; i < weights.size(); ++i)
        EXPECT_FLOAT_EQ(weights.as<float>()[i], before[size_t(i)]);
}

TEST(ResNetSafetensorsLoader, RejectsAMissingFileAndAMismatchedArchitecture)
{
    const unique_ptr<ResNet> network = build_tiny_resnet(3);

    EXPECT_THROW(load_resnet_safetensors(*network, filesystem::temp_directory_path() / "opennn_missing_resnet.safetensors"),
                 runtime_error);

    // A file for a 16-filter stem does not fit an 8-filter network.
    map<string, WeightTensor> tensors = random_torchvision_tensors(3, 7);
    WeightTensor& stem = tensors.at("conv1.weight");
    stem.shape[0] = 16;
    stem.data.resize(stem.data.size() * 2);

    const filesystem::path path = temporary_safetensors();
    write_safetensors(path, tensors);
    EXPECT_THROW(load_resnet_safetensors(*network, path), runtime_error);
    error_code error;
    filesystem::remove(path, error);
}

TEST(ResNetSafetensorsLoader, BinaryResNetEndsInASigmoid)
{
    const unique_ptr<ResNet> binary = build_tiny_resnet(1);
    EXPECT_EQ(binary->get_layer("classifier")->get_output_activation(), ActivationFunction::Sigmoid);

    const unique_ptr<ResNet> multiclass = build_tiny_resnet(4);
    EXPECT_EQ(multiclass->get_layer("classifier")->get_output_activation(), ActivationFunction::Softmax);
}

// Transfer learning freezes the backbone and trains the head. The frozen
// convolutions must keep their pretrained running statistics: a training pass
// that re-estimated them from the user's small batches would drift the
// backbone away from what its weights expect.
TEST(ResNetSafetensorsLoader, FrozenBackboneKeepsItsBatchNormalizationStatistics)
{
    const unique_ptr<ResNet> network = build_tiny_resnet(3);

    const filesystem::path path = temporary_safetensors();
    write_safetensors(path, random_torchvision_tensors(3, 11));
    load_resnet_safetensors(*network, path);
    error_code error;
    filesystem::remove(path, error);

    for (const unique_ptr<Layer>& layer : network->get_layers())
        if (layer->get_label() != "classifier") layer->set_is_trainable(false);

    const Index states_size = network->get_states_buffer_size();
    const vector<float> pretrained(network->get_states_data(), network->get_states_data() + states_size);

    const Index batch_size = 4;
    // An aligned tensor, not a vector<float>: the layers map their input with
    // Eigen's aligned maps, and a vector's 16-byte allocation faulted the AVX
    // load in scaling whenever the heap did not happen to place it 32-aligned.
    Tensor4 images(batch_size, 16, 16, 3);
    mt19937 generator(13);
    uniform_real_distribution<float> pixel(0.0f, 255.0f);
    for (Index i = 0; i < images.size(); ++i) images.data()[i] = pixel(generator);
    const TensorView batch(images.data(), {batch_size, 16, 16, 3}, Type::FP32);

    ForwardPropagation forward_propagation(batch_size, network.get());
    network->forward_propagate({batch}, forward_propagation, ForwardPropagationMode::Training);

    for (Index i = 0; i < states_size; ++i)
        ASSERT_FLOAT_EQ(network->get_states_data()[i], pretrained[size_t(i)]) << "state " << i;

    // Fine-tuning trains the whole network and the statistics follow the data again.
    for (const unique_ptr<Layer>& layer : network->get_layers())
        if (dynamic_cast<Convolutional*>(layer.get())) layer->set_is_trainable(true);

    // The frozen backbone had no training buffers. Rebuild them before fine-tuning.
    EXPECT_THROW(network->forward_propagate({batch}, forward_propagation, ForwardPropagationMode::Training),
                 runtime_error);
    forward_propagation.set(batch_size, network.get());
    network->forward_propagate({batch}, forward_propagation, ForwardPropagationMode::Training);

    Index changed = 0;
    for (Index i = 0; i < states_size; ++i)
        if (network->get_states_data()[i] != pretrained[size_t(i)]) ++changed;
    EXPECT_GT(changed, 0);
}
