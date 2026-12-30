// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/network/layers/layer_registry.h"

#include <algorithm>
#include <array>
#include <string_view>

#include "opennn/network/layers/activation_layer.h"
#include "opennn/network/layers/addition_layer.h"
#include "opennn/network/layers/clamping_layer.h"
#include "opennn/network/layers/c2psa_layer.h"
#include "opennn/network/layers/concatenation_layer.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/network/layers/lstm_layer.h"
#include "opennn/network/layers/non_max_suppression_layer.h"
#include "opennn/network/layers/recurrent_layer.h"
#include "opennn/network/layers/scaling_layer.h"
#include "opennn/network/layers/tokenizer_layer.h"
#include "opennn/network/layers/upsampling_layer.h"
#ifndef OPENNN_NO_VISION
#include "opennn/network/layers/convolutional_layer.h"
#include "opennn/network/layers/detection_layer.h"
#include "opennn/network/layers/detection_v8_layer.h"
#include "opennn/network/layers/embedding_layer.h"
#include "opennn/network/layers/flatten_layer.h"
#include "opennn/network/layers/grouped_query_attention_layer.h"
#include "opennn/network/layers/multihead_attention_layer.h"
#include "opennn/network/layers/normalization_layer_3d.h"
#include "opennn/network/layers/pooling_layer.h"
#include "opennn/network/layers/pooling_layer_3d.h"
#endif

namespace opennn
{

namespace
{

using LayerFactory = unique_ptr<Layer>(*)();

struct LayerRegistration
{
    LayerType type;
    string_view name;
    LayerFactory factory;
};

template<typename Class>
unique_ptr<Layer> construct_layer()
{
    return make_unique<Class>();
}

unique_ptr<Layer> construct_unscaling()
{
    return make_unique<Scaling>(Scaling::Direction::Inverse);
}

#ifndef OPENNN_NO_VISION

unique_ptr<Layer> construct_rms_normalization()
{
    return make_unique<Normalization3d>(
        Shape({0,0}), NormalizationMethod::RMS);
}

#define OPENNN_VISION_FACTORY(factory) factory

#else

#define OPENNN_VISION_FACTORY(factory) nullptr

#endif

constexpr size_t layer_types_number = static_cast<size_t>(LayerType::Count);

constexpr std::array<LayerRegistration, layer_types_number> layer_registrations = {{
    {LayerType::Activation,             "Activation",             construct_layer<Activation>},
    {LayerType::Addition,               "Addition",               construct_layer<Addition>},
    {LayerType::Clamping,               "Clamping",               construct_layer<Clamping>},
    {LayerType::Concatenation,          "Concatenation",          construct_layer<Concatenation>},
    {LayerType::Convolutional,          "Convolutional",
     OPENNN_VISION_FACTORY(construct_layer<Convolutional>)},
    {LayerType::Dense,                  "Dense",                  construct_layer<Dense>},
    {LayerType::Detection,              "Detection",
     OPENNN_VISION_FACTORY(construct_layer<Detection>)},
    {LayerType::DetectionV8,            "DetectionV8",
     OPENNN_VISION_FACTORY(construct_layer<DetectionV8>)},
    {LayerType::Embedding,              "Embedding",
     OPENNN_VISION_FACTORY(construct_layer<Embedding>)},
    {LayerType::Flatten,                "Flatten",
     OPENNN_VISION_FACTORY(construct_layer<Flatten>)},
    {LayerType::LSTM,    "LSTM",    construct_layer<LSTM>},
    {LayerType::MultiHeadAttention,     "MultiHeadAttention",
     OPENNN_VISION_FACTORY(construct_layer<MultiHeadAttention>)},
    {LayerType::Normalization3d,        "Normalization3d",
     OPENNN_VISION_FACTORY(construct_layer<Normalization3d>)},
    {LayerType::GroupedQueryAttention,  "GroupedQueryAttention",
     OPENNN_VISION_FACTORY(construct_layer<GroupedQueryAttention>)},
    {LayerType::NonMaxSuppression,      "NonMaxSuppression",      construct_layer<NonMaxSuppression>},
    {LayerType::Pooling,                "Pooling",
     OPENNN_VISION_FACTORY(construct_layer<Pooling>)},
    {LayerType::Pooling3d,              "Pooling3d",
     OPENNN_VISION_FACTORY(construct_layer<Pooling3d>)},
    {LayerType::Recurrent,              "Recurrent",              construct_layer<Recurrent>},
    {LayerType::Scaling,                "Scaling",                construct_layer<Scaling>},
    {LayerType::Tokenizer,              "Tokenizer",              construct_layer<Tokenizer>},
    {LayerType::Unscaling,              "Unscaling",              construct_unscaling},
    {LayerType::Upsampling,             "Upsampling",             construct_layer<Upsampling>},
    {LayerType::C2PSA,                  "C2PSA",                  construct_layer<C2PSA>}
}};

constexpr std::array<LayerRegistration, 3> layer_aliases = {{
    {LayerType::Clamping,       "Bounding",           construct_layer<Clamping>},
    {LayerType::Concatenation,   "Concatenate",        construct_layer<Concatenation>},
    {LayerType::Normalization3d, "RMSNormalization3d",
     OPENNN_VISION_FACTORY(construct_rms_normalization)}
}};

#undef OPENNN_VISION_FACTORY

constexpr bool valid_layer_registrations()
{
    for (size_t i = 0; i < layer_registrations.size(); ++i)
    {
        if (layer_registrations[i].type != static_cast<LayerType>(i)
            || layer_registrations[i].name.empty())
            return false;

        for (size_t j = 0; j < i; ++j)
            if (layer_registrations[i].name == layer_registrations[j].name)
                return false;
    }

    for (size_t i = 0; i < layer_aliases.size(); ++i)
    {
        const LayerRegistration& alias = layer_aliases[i];
        if (alias.name.empty() || static_cast<size_t>(alias.type) >= layer_types_number)
            return false;

        for (const LayerRegistration& registration : layer_registrations)
            if (alias.name == registration.name) return false;

        for (size_t j = 0; j < i; ++j)
            if (alias.name == layer_aliases[j].name) return false;
    }

    return true;
}

static_assert(valid_layer_registrations(),
              "Layer registrations must cover LayerType once, in enum order, with unique names and aliases.");

const LayerRegistration* find_layer_registration(const string_view name)
{
    const auto registration = ranges::find(layer_registrations, name,
                                           &LayerRegistration::name);
    if (registration != layer_registrations.end()) return &*registration;

    const auto alias = ranges::find(layer_aliases, name, &LayerRegistration::name);
    if (alias == layer_aliases.end()) return nullptr;

    return &*alias;
}

}

const EnumMap<LayerType>& layer_type_map()
{
    static const EnumMap<LayerType> map{[]
    {
        vector<EnumMap<LayerType>::Entry> result;
        result.reserve(layer_registrations.size());

        for (const LayerRegistration& registration : layer_registrations)
            result.emplace_back(registration.type, string(registration.name));

        return result;
    }()};
    return map;
}

const string& layer_type_to_string(LayerType type)
{
    return layer_type_map().to_string(type);
}

LayerType string_to_layer_type(const string& name)
{
    const LayerRegistration* registration = find_layer_registration(name);
    throw_if(!registration, "Unknown layer type: {}", name);
    return registration->type;
}

const string& Layer::get_name() const
{
    return layer_type_to_string(layer_type);
}

unique_ptr<Layer> create_layer(const string& name)
{
    const LayerRegistration* registration = find_layer_registration(name);

    throw_if(!registration, "Component not found: {}", name);
    throw_if(!registration->factory,
             "Layer {} is not available: OpenNN was built with OpenNN_BUILD_VISION=OFF.", name);

    unique_ptr<Layer> layer = registration->factory();
    throw_if(layer->get_type() != registration->type,
             "Layer factory for {} produced {} instead of {}.",
             registration->name, layer->get_name(), layer_type_to_string(registration->type));
    return layer;
}

}
