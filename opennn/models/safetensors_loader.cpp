// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González
//
// ResNet weight loader for the safetensors format with torchvision names.
// A safetensors file is an 8-byte little-endian header length, a JSON header
// mapping each tensor name to {dtype, shape, data_offsets} and the raw data.

#include "opennn/models/models.h"
#include "opennn/core/json.h"
#include "opennn/core/log.h"
#include "opennn/network/layers/convolutional_layer.h"
#include "opennn/network/layers/dense_layer.h"

#include <cstdint>
#include <fstream>
#include <map>

namespace opennn
{

namespace
{

struct SafeTensor
{
    vector<int64_t> shape;
    vector<float> data;
};

map<string, SafeTensor> read_safetensors(const filesystem::path& path)
{
    ifstream file(path, ios::binary);
    throw_if(!file, "load_resnet_safetensors: cannot open {}", path.string());

    uint64_t header_size = 0;
    file.read(reinterpret_cast<char*>(&header_size), sizeof(header_size));
    throw_if(!file || header_size == 0 || header_size > (1u << 26),
             "load_resnet_safetensors: {} is not a safetensors file", path.string());

    string header(size_t(header_size), '\0');
    file.read(header.data(), streamsize(header_size));
    const streamoff data_start = streamoff(sizeof(header_size)) + streamoff(header_size);

    const Json root = Json::parse(header);
    map<string, SafeTensor> tensors;

    for (const auto& [name, entry] : root.as_object())
    {
        if (name == "__metadata__") continue;
        if (entry.at("dtype").as_string() != "F32") continue;   // num_batches_tracked

        SafeTensor tensor;
        for (const Json& dimension : entry.at("shape").as_array())
            tensor.shape.push_back(dimension.as_long());

        const Json::Array& offsets = entry.at("data_offsets").as_array();
        const int64_t begin = offsets[0].as_long();
        const int64_t end = offsets[1].as_long();
        throw_if(end < begin || (end - begin) % 4 != 0,
                 "load_resnet_safetensors: invalid offsets for {}", name);

        tensor.data.resize(size_t((end - begin) / 4));
        file.seekg(data_start + begin);
        file.read(reinterpret_cast<char*>(tensor.data.data()), end - begin);
        throw_if(!file, "load_resnet_safetensors: cannot read {}", name);

        tensors.emplace(name, std::move(tensor));
    }

    return tensors;
}

const SafeTensor* find_tensor(const map<string, SafeTensor>& tensors, const string& name)
{
    const auto it = tensors.find(name);
    return it == tensors.end() ? nullptr : &it->second;
}

// Maps an OpenNN ResNet layer label to the torchvision module prefixes of its
// convolution and batch normalization: "stem_conv" -> conv1/bn1,
// "s1b0_conv2" -> layer2.0.conv2/layer2.0.bn2, "s1b0_skip" -> layer2.0.downsample.0/1.
bool torchvision_names(const string& label, string& convolution, string& normalization)
{
    if (label == "stem_conv")
    {
        convolution = "conv1";
        normalization = "bn1";
        return true;
    }

    if (label.size() < 6 || label[0] != 's' || label[2] != 'b' || label[4] != '_')
        return false;

    const string block = format("layer{}.{}.", label[1] - '0' + 1, label[3]);
    const string part = label.substr(5);

    if (part == "skip")
    {
        convolution = block + "downsample.0";
        normalization = block + "downsample.1";
        return true;
    }

    if (part.size() == 5 && part.starts_with("conv"))
    {
        convolution = block + part;
        normalization = block + "bn" + part.substr(4);
        return true;
    }

    return false;
}

void load_convolution(Convolutional& convolutional,
                      const map<string, SafeTensor>& tensors,
                      const filesystem::path& path)
{
    const string& label = convolutional.get_label();

    string convolution, normalization;
    throw_if(!torchvision_names(label, convolution, normalization),
             "load_resnet_safetensors: layer '{}' has no torchvision counterpart", label);

    const SafeTensor* kernel = find_tensor(tensors, convolution + ".weight");
    const SafeTensor* gamma = find_tensor(tensors, normalization + ".weight");
    const SafeTensor* beta = find_tensor(tensors, normalization + ".bias");
    const SafeTensor* mean = find_tensor(tensors, normalization + ".running_mean");
    const SafeTensor* variance = find_tensor(tensors, normalization + ".running_var");

    throw_if(!kernel || !gamma || !beta || !mean || !variance,
             "load_resnet_safetensors: {} has no tensors for layer '{}' ({})",
             path.filename().string(), label, convolution);

    const Index kernels = convolutional.get_kernels_number();
    const Index channels = convolutional.get_kernel_channels();
    const Index kernel_area = convolutional.get_kernel_height() * convolutional.get_kernel_width();
    const Index kernel_size = kernels * channels * kernel_area;

    // Grayscale images meet a stem trained on RGB: summing the three
    // channel kernels gives the response the network would produce on
    // the gray level repeated in every channel.
    vector<float> summed_kernel;

    if (label == "stem_conv" && channels == 1 && Index(kernel->data.size()) == 3 * kernel_size)
    {
        summed_kernel.assign(size_t(kernel_size), 0.0f);

        for (Index o = 0; o < kernels; ++o)
            for (Index c = 0; c < 3; ++c)
                for (Index k = 0; k < kernel_area; ++k)
                    summed_kernel[size_t(o * kernel_area + k)]
                        += kernel->data[size_t((o * 3 + c) * kernel_area + k)];
    }

    const float* const kernel_data = summed_kernel.empty() ? kernel->data.data() : summed_kernel.data();
    const Index kernel_count = summed_kernel.empty() ? Index(kernel->data.size()) : kernel_size;

    throw_if(kernel_count != kernel_size || Index(gamma->data.size()) != kernels,
             "load_resnet_safetensors: '{}' expects {} kernel weights and {} channels, "
             "{} holds {} and {}",
             label, kernel_size, kernels, convolution, kernel->data.size(), gamma->data.size());

    convolutional.load_conv_batch_normalization(kernel_data,
                                                gamma->data.data(),
                                                beta->data.data(),
                                                mean->data.data(),
                                                variance->data.data());
}

// Returns false when the file has no classifier or its classes differ from the
// network's; the classifier then keeps its random initialization.
bool load_classifier(Dense& dense, const map<string, SafeTensor>& tensors)
{
    const SafeTensor* weight = find_tensor(tensors, "fc.weight");
    const SafeTensor* bias = find_tensor(tensors, "fc.bias");

    if (!weight || !bias || weight->shape.size() != 2) return false;

    // torchvision stores fc.weight as [outputs][inputs]; Dense keeps [inputs][outputs].
    vector<TensorView>& views = dense.get_parameter_views();
    const Index outputs = weight->shape[0];
    const Index inputs = weight->shape[1];

    if (views.size() != 2 || views[0].size() != outputs || views[1].size() != outputs * inputs)
    {
        logging::info() << "load_resnet_safetensors: classifier kept random ("
                        << dense.get_output_shape()[0] << " classes in the network, "
                        << outputs << " in the file)\n";
        return false;
    }

    copy(bias->data.begin(), bias->data.end(), views[0].as<float>());

    float* const weights = views[1].as<float>();

    for (Index output = 0; output < outputs; ++output)
        for (Index input = 0; input < inputs; ++input)
            weights[input * outputs + output] = weight->data[size_t(output * inputs + input)];

    return true;
}

}

Index load_resnet_safetensors(Network& network, const filesystem::path& path)
{
    const map<string, SafeTensor> tensors = read_safetensors(path);

    Index loaded = 0;

    for (const unique_ptr<Layer>& layer : network.get_layers())
    {
        if (auto* const convolutional = dynamic_cast<Convolutional*>(layer.get()))
        {
            load_convolution(*convolutional, tensors, path);
            ++loaded;
        }
        else if (layer->get_label() == "classifier")
        {
            auto* const dense = dynamic_cast<Dense*>(layer.get());
            if (dense && load_classifier(*dense, tensors)) ++loaded;
        }
    }

    logging::info() << "load_resnet_safetensors: loaded " << loaded << " layers from "
                    << path.string() << "\n";

    return loaded;
}

}
