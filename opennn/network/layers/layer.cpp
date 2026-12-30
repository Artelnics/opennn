// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/network/layers/layer.h"

#include "opennn/core/json.h"
#include "opennn/core/device_backend.h"
#include "opennn/network/network.h"
#include "opennn/network/layers/layer_registry.h"

namespace opennn
{

void Layer::set_is_trainable(bool trainable) noexcept
{
    if (is_trainable == trainable) return;
    is_trainable = trainable;
    if (owning_network && has_backward) owning_network->invalidate_trainability();
}

void Layer::mark_parameter_layout_changed() const noexcept
{
    if (owning_network) owning_network->invalidate_parameter_layout();
}

// The layer's own tag, or the single tag of a document saved under one of its aliases.
static const Json* get_layer_json_root(const Json& document, const Layer& layer)
{
    const Json* root = document.find(layer.get_name());

    if (!root && document.is_object() && document.as_object().size() == 1)
    {
        const auto& [serialized_name, value] = document.as_object().front();
        if (string_to_layer_type(serialized_name) == layer.get_type())
            root = &value;
    }

    throw_if(!root, "JSON: missing root tag '{}'", layer.get_name());
    return root;
}

vector<TensorSpec> Layer::get_parameter_specs() const
{
    vector<TensorSpec> specs;
    for (const auto& slot : declared_slots())
        if (slot.present) specs.push_back(slot.spec);
    return specs;
}

vector<SlotQuantization> Layer::get_parameter_quantization() const
{
    vector<SlotQuantization> quantization;
    for (const auto& slot : declared_slots())
        if (slot.present) quantization.push_back(slot.quantization);
    return quantization;
}

Index Layer::get_parameters_number() const
{
    Index count = 0;
    for (const auto& slot : declared_slots())
        if (slot.present) count += slot.spec.shape.size();
    return count;
}

Index Layer::get_linked_parameters_size() const
{
    return detail::checked_index_sum(parameters,
        [](const TensorView& view) { return get_aligned_size(view.size()); },
        "Layer::get_linked_parameters_size");
}

static void bind_views(span<const ParameterSlot> slots, span<const TensorView> values,
                       span<const TensorView> scales)
{
    size_t index = 0;
    for (const auto& slot : slots)
    {
        if (slot.parameter) *slot.parameter = slot.present ? values[index] : TensorView{};
        if (slot.scale) *slot.scale = slot.present && !scales.empty() ? scales[index] : TensorView{};
        if (slot.present) ++index;
    }
}

void Layer::link_parameters(span<const TensorView> views)
{
    const auto slots = parameter_slots();
    if (ssize(views) < ranges::count(slots, true, &ParameterSlot::present)) return;
    bind_views(slots, views, {});
    on_parameters_linked();
}

void Layer::bind_parameters(span<const ParameterSlot> slots)
{
    throw_if(ssize(parameters) != ranges::count(slots, true, &ParameterSlot::present)
             || parameter_scales.size() != parameters.size(),
             "Layer::bind_parameters: unexpected view count for {}.", get_name());
    bind_views(slots, parameters, parameter_scales);
    on_parameters_linked();
}

static TensorView next_view(float*& pointer, const Shape& shape, Device device)
{
    if (shape.empty()) return {};
    throw_if(!is_aligned(pointer), "Layer: unaligned state or gradient storage.");
    TensorView view(pointer, shape, Type::FP32, device);
    pointer += get_aligned_size(shape.size());
    return view;
}

float* Layer::link_states(float* pointer, Device device)
{
    states.clear();
    for (const auto& spec : get_state_specs())
        states.push_back(next_view(pointer, spec.shape, device));
    link_states(states);
    return pointer;
}

bool Layer::refresh_feature_storage(Buffer& storage, bool& dirty, Device device,
                                    Index features, Index columns,
                                    const function<void(float*)>& fill)
{
    const Index bytes = columns * features * Index(sizeof(float));
    if (!dirty && storage.byte_size() == bytes && storage.get_device() == device)
        return false;

    storage.resize_bytes(bytes, device);
    dirty = false;

    if (features == 0) return true;

    vector<float> staging(size_t(columns * features));
    fill(staging.data());

    if (device == Device::CUDA)
        opennn::device::copy_async(storage.data(), staging.data(), bytes,
                                   opennn::device::CopyKind::HostToDevice);
    else
        memcpy(storage.data(), staging.data(), size_t(bytes));

    return true;
}

// A null pointer links an empty gradient view to every parameter and returns null.
float* Layer::link_gradients(float* pointer, Device device)
{
    for (const auto& slot : parameter_slots())
    {
        const auto view = pointer && slot.present ? next_view(pointer, slot.spec.shape, device) : TensorView{};
        if (slot.gradient) *slot.gradient = view;
    }
    return pointer;
}

void Layer::from_JSON(const Json& document)
{
    const Json* root = get_layer_json_root(document, *this);

    const string json_label = read_json_string(root, "Label");

    set_input_shape(string_to_shape(read_json_string(root, "InputDimensions")));
    set_output_shape(string_to_shape(read_json_string(root, "OutputDimensions")));
    set_label(json_label);
    set_is_trainable(read_json_bool(root, "Trainable", is_trainable));

    read_JSON_body(root);
}

void Layer::load_state_from_JSON(const Json& document)
{
    const Json* root = get_layer_json_root(document, *this);
    read_state(root);
}

void Layer::to_JSON(Json& json) const
{
    Json& settings = json.append_object(get_name());

    settings.set("Label", label);
    settings.set("InputDimensions", shape_to_string(get_input_shape()));
    settings.set("OutputDimensions", shape_to_string(get_output_shape()));
    settings.set("Trainable", get_is_trainable());

    write_JSON_body(settings);
}

}
