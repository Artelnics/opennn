// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/network/network.h"
#include "opennn/network/network_internal.h"

#include <algorithm>
#include <cmath>
#include <utility>

#include "opennn/core/cuda/kernel_cast.cuh"
#include "opennn/core/cuda/kernel_tensor.cuh"
#include "opennn/core/memory_debug.h"
#include "opennn/core/profiler.h"
#include "opennn/core/string_utilities.h"
#include "opennn/core/tensor_types.h"
#include "opennn/core/variable.h"
#include "opennn/network/back_propagation.h"
#include "opennn/network/detection_head.h"
#include "opennn/network/forward_propagation.h"
#include "opennn/network/layers/concatenation_layer.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/network/layers/scaling_layer.h"
#include "opennn/network/layers/tokenizer_layer.h"
#include "opennn/network/layers/upsampling_layer.h"
#ifndef OPENNN_NO_VISION
#include "opennn/network/layers/convolutional_layer.h"
#include "opennn/network/layers/embedding_layer.h"
#include "opennn/network/layers/multihead_attention_layer.h"
#endif
#include "opennn/network/model_expression.h"
#include "opennn/network/layers/linear_projection.h"
#include "opennn/network/layers/layer_registry.h"

namespace opennn
{

bool network_detail::computes_through(const Layer& producer, const Layer& next)
{
    if (const auto* head = dynamic_cast<const Dense*>(&next))
    {
        const auto* hidden = dynamic_cast<const Dense*>(&producer);
        return hidden && head->relu_link_holds(*hidden);
    }

    if (dynamic_cast<const Concatenation*>(&next))
        return dynamic_cast<const Upsampling*>(&producer) != nullptr;

#ifndef OPENNN_NO_VISION
    if (const auto* convolution = dynamic_cast<const Convolutional*>(&next))
    {
        const auto* scaling = dynamic_cast<const Scaling*>(&producer);
        return scaling && !scaling->is_passthrough() && convolution->widens_input();
    }
#endif

    return false;
}

Index network_detail::computed_through_output_bytes(const Layer& producer, const Layer& next,
                                                    size_t producer_layer, const TensorSpec& producer_output)
{
    // The Concatenation writes the upsampled values into its own output and
    // finds that input by its address, which the smallest room keeps distinct.
    if (dynamic_cast<const Concatenation*>(&next)) return 1;

    const auto* head = dynamic_cast<const Dense*>(&next);
    const auto* hidden = dynamic_cast<const Dense*>(&producer);
    return head && hidden ? head->producer_output_bytes(*hidden, producer_layer, producer_output) : 0;
}

using network_detail::validate_source_indices;
using network_detail::validate_source_arity;

#ifdef OPENNN_HAS_CUDA
using network_detail::quantization_channel;
using network_detail::finalize_int8_scales;
using network_detail::quantize_int8_host;
#endif

template<typename NetworkType>
static auto& get_tokenizer_layer(NetworkType& network, const string& label,
                                 const source_location location = source_location::current())
{
    using TokenizerType = conditional_t<is_const_v<NetworkType>, const Tokenizer, Tokenizer>;
    TokenizerType* tokenizer = nullptr;
    for (const auto& layer : network.get_layers())
        if (layer->get_label() == label)
        {
            tokenizer = dynamic_cast<TokenizerType*>(layer.get());
            break;
        }
    throw_if(!tokenizer,
             "{}: network has no '{}' layer. Rebuild the network or "
             "re-save the model with a tokenizer.", location.function_name(), label);
    return *tokenizer;
}

// The layer that computes the output of `layer`, or external input k, as
// -k - 1, when that output is, or may become, a view of it. A layer without
// forward specs outputs a view of its first input, as ForwardPropagation plans
// it, and a Scaling may: a pass over pre-scaled inputs skips the first layer
// when it is a direct Scaling, and None scalers, which can be set after
// compile(), make any Scaling a view.
static Index find_output_producer(const vector<unique_ptr<Layer>>& layers,
                                  const vector<vector<Index>>& source_layers, Index layer)
{
    while (layer >= 0)
    {
        const Layer& candidate = *layers[size_t(layer)];
        if (!dynamic_cast<const Scaling*>(&candidate) && !candidate.get_forward_specs(1).empty()) return layer;
        const vector<Index>& sources = source_layers[size_t(layer)];
        layer = sources.empty() ? Index(-1) : sources.front();
    }
    return layer;
}

void Network::add_consumer_edges(size_t consumer)
{
    const auto& sources = source_layers[consumer];
    const bool bf16_inputs = is_gpu() && precision.activations == Type::BF16;
    for (size_t slot = 0; slot < sources.size(); ++slot)
    {
        const Index source = sources[slot];
        if (source >= 0) consumer_edges[size_t(source)].emplace_back(consumer, slot);
        if (!bf16_inputs) continue;

        // One exact reader keeps the input in FP32 for every consumer, also one
        // that reads it through a view or a Scaling (find_output_producer). The
        // count is of the direct readers.
        const Index input = find_output_producer(layers, source_layers, source);
        if (input >= 0) continue;
        Index& readers = bf16_input_readers[size_t(-(input + 1))];
        if (readers >= 0)
            readers = layers[consumer]->allows_bf16_input_cast(slot) ? readers + Index(source < 0) : -1;
    }
}

void Network::rebuild_consumer_edges()
{
    consumer_edges.assign(layers.size(), {});
    bf16_input_readers.clear();
    for (size_t i = 0; i < layers.size(); ++i) add_consumer_edges(i);
}

bool Network::accepts_bf16_input(Index source) const
{
    return source < 0 && is_gpu() && precision.activations == Type::BF16
        && !vetoes_bf16_input(size_t(-(source + 1)));
}

EffectiveConfig Network::get_batch_config(Index input_source) const
{
    EffectiveConfig batch_config = config;
    if (!accepts_bf16_input(input_source)) batch_config.training_type = Type::FP32;
    return batch_config;
}

static void wire_relu_fusions(vector<unique_ptr<Layer>>& layers,
                              const vector<vector<Index>>& source_layers,
                              const vector<vector<pair<size_t, size_t>>>& consumer_edges,
                              Device device,
                              Type training_type)
{
    for (auto& layer : layers)
        if (auto* dense = dynamic_cast<Dense*>(layer.get()))
            dense->reset_relu_fusions();

    if (device != Device::CUDA || !is_one_of(training_type, Type::FP32, Type::BF16))
        return;

    // A layer's own ReLU bitmask first: the one-output fusion wired below
    // takes the derivative instead and clears it.
    for (auto& layer : layers)
        if (auto* dense = dynamic_cast<Dense*>(layer.get()))
            dense->try_own_relu_mask(training_type);

    for (size_t i = 0; i < source_layers.size(); ++i)
    {
        const auto& sources = source_layers[i];
        if (sources.size() != 1 || sources[0] < 0) continue;
        if (consumer_edges[size_t(sources[0])].size() != 1) continue;

        auto* consumer = dynamic_cast<Dense*>(layers[i].get());
        auto* producer = dynamic_cast<Dense*>(layers[size_t(sources[0])].get());

        if (!consumer || !producer) continue;

        consumer->try_wire_single_output_relu_fusion(*producer, sources[0]);
    }
}

// Layer i and the next as one inference step, when the next can compute
// through layer i's output without storing it.
static bool forward_propagate_with_next(const vector<unique_ptr<Layer>>& layers,
                                        ForwardPropagation& forward_propagation, size_t i)
{
    Layer& producer = *layers[i];
    Layer& next = *layers[i + 1];
    if (!network_detail::computes_through(producer, next)) return false;

    PROFILE_SCOPE("fwd:" + producer.get_name() + "+" + next.get_name());

    if (auto* head = dynamic_cast<Dense*>(&next))
        return head->forward_propagate_with_producer(forward_propagation, i + 1,
                                                     static_cast<Dense&>(producer), i);

    if (const auto* concatenation = dynamic_cast<const Concatenation*>(&next))
        return concatenation->forward_propagate_with_upsampling(forward_propagation, i + 1,
                                                                static_cast<const Upsampling&>(producer), i);

#ifndef OPENNN_NO_VISION
    const auto& scaling = static_cast<const Scaling&>(producer);
    return static_cast<Convolutional&>(next).forward_propagate_widened(forward_propagation, i + 1,
        [&](TensorView& widened, const SpaceToDepth* space_to_depth) {
            return scaling.scale_widened(forward_propagation, i, widened, space_to_depth);
        });
#else
    return false;
#endif
}

Network::Network()
    : Network(NetworkTask::Generic)
{
}

Network::Network(NetworkTask new_task)
    : task(new_task)
{
    clear();
}

Network::Network(const filesystem::path& file_name)
    : Network(file_name, NetworkTask::Generic)
{
}

Network::Network(const filesystem::path& file_name, NetworkTask new_task)
    : Network(new_task)
{
    load(file_name);
}

Index Network::add_layer(unique_ptr<Layer> layer, const vector<Index>& sources)
{
    throw_if(!layer, "Network: cannot add a null layer.");

    const Index old_layers_number = get_layers_number() - 1;

    if (!layers.empty())
        throw_if(!layers.back()->allows_successors(),
                 "No layers can be added after a {} layer.\n",
                 layers.back()->get_name());

    const vector<Index> resolved_sources = sources.empty()
        ? vector<Index>{old_layers_number}
        : sources;

    validate_source_indices(resolved_sources, ssize(layers), ssize(layers));
    validate_source_arity(*layer, resolved_sources, ssize(layers));

    invalidate_trainability();
    invalidate_parameter_layout();
    layer->owning_network = this;
    layers.push_back(std::move(layer));

    source_layers.push_back(resolved_sources);

    consumer_edges.resize(layers.size());
    add_consumer_edges(layers.size() - 1);

    linked_gradients = nullptr;

    return ssize(layers) - 1;
}

void Network::compile()
{
    if (get_layers_number() == 0) return;
    compile(Configuration::instance().resolve());
}

void Network::compile(const Device device)
{
    if (get_layers_number() == 0) return;
    compile(Configuration::instance().resolve_for(device));
}

void Network::finalize_build()
{
    compile();
    set_parameters_glorot();
}

void Network::extend_from(Network& backbone, Index last_layer, const function<void()>& build_head)
{
    throw_if(!layers.empty() || last_layer < 0 || last_layer >= backbone.get_layers_number()
             || backbone.fp32_master_released()
             || backbone.get_parameters_buffer_size() != get_aligned_size(backbone.get_parameter_specs())
             || backbone.get_states_buffer_size() != backbone.get_states_size(),
             "Extending a network requires a compiled backbone with its full parameters.");
    if (backbone.get_parameters_device() == Device::CUDA) backbone.copy_parameters_host();
    if (backbone.states.get_device() == Device::CUDA) backbone.copy_states_host();

    take_layers(backbone);
    layers.resize(size_t(last_layer + 1));
    source_layers.resize(layers.size());
    rebuild_consumer_edges();
    input_variables = std::move(backbone.input_variables);
    const Index weights_count = get_aligned_size(get_parameter_specs());
    const Index states_count = get_states_size();
    build_head();

    const HostAccess parameters_guard(*this);
    const auto states_guard = HostAccess::for_states(*this);
    if (weights_count) get_parameters_map().head(weights_count) = backbone.parameter_store.master.as_vector().head(weights_count);
    if (states_count) states.as_vector().head(states_count) = backbone.states.as_vector().head(states_count);
}

void Network::configure_layers(const function<void(Layer&)>& apply)
{
    const auto forward_before = get_forward_specs(1);
    const auto backward_before = get_backward_specs(1);
    for (const auto& layer : layers)
        if (layer) apply(*layer);
    if (forward_before == get_forward_specs(1) && backward_before == get_backward_specs(1))
        return;

    const HostAccess parameters_guard(*this);
    const auto states_guard = HostAccess::for_states(*this);
    const VectorR saved_parameters = parameter_store.master.as_vector();
    const VectorR saved_states = states.as_vector();
    compile(config);
    if (saved_parameters.size() > 0) set_parameters(saved_parameters);
    if (saved_states.size() > 0) set_states(saved_states);
}

void Network::set_attention_and_dense_dropout(float rate, initializer_list<string_view> dense_prefixes)
{
    configure_layers([&](Layer& layer)
    {
#ifndef OPENNN_NO_VISION
        if (auto* attention = dynamic_cast<MultiHeadAttention*>(&layer))
        {
            attention->set_dropout_rate(rate);
            return;
        }
#endif
        if (starts_with_any(layer.get_label(), dense_prefixes))
            if (auto* dense = dynamic_cast<Dense*>(&layer)) dense->set_dropout_rate(rate);
    });
}

void Network::set_attention_sdpa_auto([[maybe_unused]] bool enabled)
{
#ifndef OPENNN_NO_VISION
    configure_layers([&](Layer& layer)
    {
        if (auto* attention = dynamic_cast<MultiHeadAttention*>(&layer)) attention->set_sdpa_auto(enabled);
    });
#endif
}

void Network::set_attention_sdpa_min_sequence_length([[maybe_unused]] Index threshold)
{
#ifndef OPENNN_NO_VISION
    configure_layers([&](Layer& layer)
    {
        if (auto* attention = dynamic_cast<MultiHeadAttention*>(&layer)) attention->set_sdpa_min_sequence_length(threshold);
    });
#endif
}

// Every id the tokenizer emits needs a row in the embedding tables it feeds.
static void check_tokenizer_fits_embeddings(const Network& network, const Tokenizer& tokenizer,
                                            Index vocabulary_size)
{
#ifndef OPENNN_NO_VISION
    const auto& layers = network.get_layers();
    const auto& sources = network.get_source_layers();

    for (size_t i = 0; i < layers.size(); ++i)
        if (const auto* embedding = dynamic_cast<const Embedding*>(layers[i].get()))
            for (const Index source : sources[i])
                throw_if(source >= 0 && layers[size_t(source)].get() == &tokenizer
                         && embedding->get_vocabulary_size() > 0
                         && vocabulary_size > embedding->get_vocabulary_size(),
                         "Network: {} tokens for the '{}' tokenizer are more than the {} rows of the '{}' embedding.",
                         vocabulary_size, tokenizer.get_label(),
                         embedding->get_vocabulary_size(), embedding->get_label());
#else
    (void)network;
    (void)tokenizer;
    (void)vocabulary_size;
#endif
}

void Network::set_tokenizer(unique_ptr<TextTokenizer> tokenizer, const string& label)
{
    Tokenizer& layer = get_tokenizer_layer(*this, label);
    if (tokenizer) check_tokenizer_fits_embeddings(*this, layer, tokenizer->get_vocabulary_size());
    layer.set_tokenizer(std::move(tokenizer));
}

const TextTokenizer* Network::get_tokenizer(const string& label) const
{
    return get_tokenizer_layer(*this, label).get_tokenizer();
}

void Network::set_vocabulary(const vector<string>& vocabulary, const string& label)
{
    Tokenizer& layer = get_tokenizer_layer(*this, label);
    check_tokenizer_fits_embeddings(*this, layer, ssize(vocabulary));
    layer.set_vocabulary(vocabulary);
}

const vector<string>& Network::get_vocabulary(const string& label) const
{
    return get_tokenizer_layer(*this, label).get_vocabulary();
}

MatrixR Network::calculate_text_outputs(const Tensor<string, 1>& documents)
{
    const Tokenizer& layer = get_tokenizer_layer(*this, "tokenizer");
    const TextTokenizer* tokenizer = layer.get_tokenizer();
    throw_if(!tokenizer || tokenizer->get_vocabulary_size() == 0,
             "Network::calculate_text_outputs: the tokenizer has no vocabulary; "
             "call set_tokenizer() first.");

    const Index sequence_length = layer.get_output_shape()[0];
    MatrixR inputs = MatrixR::Zero(documents.size(), sequence_length);
    for (Index i = 0; i < documents.size(); ++i)
    {
        const vector<Index> ids = tokenizer->encode_sequence(documents.data()[i], sequence_length);
        for (Index j = 0; j < min(ssize(ids), sequence_length); ++j)
            inputs(i, j) = float(ids[size_t(j)]);
    }
    return calculate_outputs(inputs);
}

void Network::compile(EffectiveConfig new_config, const bool allocate_parameter_master)
{
    // A setter can change a layer's source count after add_layer checked it.
    for (size_t i = 0; i < layers.size(); ++i)
        validate_source_arity(*layers[i], source_layers[i], Index(i));

    invalidate_parameter_layout();
    mark_parameters_changed();

    config = new_config;
    precision = make_precision_plan(config.training_type);

    stale_configuration_warned = false;

    for (auto& layer : layers)
    {
        layer->owning_network = this;
        layer->set_compute_device(get_device());
        layer->set_compute_dtype(get_training_type());
    }

    rebuild_consumer_edges();

    // Direct loading skips the FP32 allocation and binds the compact weights once.
    const Index count = allocate_parameter_master ? for_each_parameter_slot().master : 0;
    parameter_store.master.resize_bytes(detail::checked_index_multiply(count, sizeof(float), "FP32 parameters"),
                                        Device::CPU);
    clear_low_precision_parameter_storage();
    if (allocate_parameter_master)
    {
        parameter_store.master.setZero();
        bind_parameters();
    }

    states.resize_bytes(get_states_size() * Index(sizeof(float)), Device::CPU);
    states.setZero();

    link_states();

    for (auto& layer : layers)
        layer->initialize_states();

    wire_relu_fusions(layers, source_layers, consumer_edges,
                      get_device(), get_training_type());
}

void Network::clear_low_precision_parameter_storage()
{
    const bool deployed = parameter_store.bf16_compact;
    parameter_store.clear_derived();
    for (const auto& layer : layers)
    {
        if (deployed)
            for (auto* projection : layer->get_projections())
                projection->transposed_inference_active = false;
        layer->on_inference_deployment(false);
    }
}

void Network::warn_if_stale_configuration() const
{
    if (stale_configuration_warned
        || config.generation == Configuration::instance().get_generation())
        return;

    stale_configuration_warned = true;

    logging::warning() << "Warning: Configuration::set() was called after this network was compiled, "
            "so it has no effect on it. The network keeps the settings resolved at "
            "compile() time; call Configuration::set() before constructing the network.\n";
}

bool Network::has(const string& name) const
{
    return has(string_to_layer_type(name));
}

bool Network::has(LayerType type) const
{
    return ranges::any_of(layers,
                          [type](const unique_ptr<Layer>& layer) {return layer->get_type() == type;});
}

bool Network::has_recurrent_layers() const
{
    return ranges::any_of(layers, [](const unique_ptr<Layer>& layer)
    {
        return layer->is_recurrent();
    });
}

const unique_ptr<Layer>& Network::get_layer(const string& label) const
{
    auto it = ranges::find_if(layers,
                              [&label](const unique_ptr<Layer>& layer) { return layer->get_label() == label; });

    if (it != layers.end())
        return *it;

    throw runtime_error("Layer not found in neural network");
}

Index Network::get_layer_index(const string& new_label) const
{
    if (contains({"Dataset", "decoder"}, new_label))
        return -1;

    if (new_label == "input")
        return -2;

    auto it = ranges::find_if(layers,
                              [&new_label](const unique_ptr<Layer>& layer) { return layer->get_label() == new_label; });

    if (it != layers.end())
        return distance(layers.begin(), it);

    throw runtime_error(format("Layer not found: {}", new_label));
}

const Layer* Network::get_first(const string& name) const
{
    return get_first(string_to_layer_type(name));
}

const Layer* Network::get_first(LayerType type) const
{
    auto it = ranges::find_if(layers,
                              [type](const unique_ptr<Layer>& layer) { return layer->get_type() == type; });

    return it != layers.end() ? it->get() : nullptr;
}

Layer* Network::get_first(const string& name)
{
    return get_first(string_to_layer_type(name));
}

Layer* Network::get_first(LayerType type)
{
    return const_cast<Layer*>(static_cast<const Network*>(this)->get_first(type));
}

static void define_variables_from_names(vector<Variable>& variables,
                                        const vector<string>& names,
                                        VariableRole role)
{
    // Built aside and moved in, so an allocation failure leaves the caller's
    // list as it was. Every field not set here keeps the Variable() default.
    vector<Variable> defined;
    defined.reserve(names.size());

    for (const string& name : names)
    {
        Variable& variable = defined.emplace_back();
        variable.name = name;
        variable.role = role;
        variable.type = VariableType::Numeric;
    }

    variables = std::move(defined);
}

static void set_variable_names(vector<Variable>& variables, const vector<string>& new_names)
{

    if (ranges::any_of(variables,
                       [](const Variable& v) { return !v.is_categorical() && v.features > 1; }))
        return define_variables_from_names(variables, new_names,
                                           variables.empty() ? VariableRole::None : variables[0].role);

    const size_t total = new_names.size();
    size_t name_index = 0;
    for (size_t i = 0; i < variables.size(); ++i)
    {
        if (variables[i].is_categorical())
        {
            const size_t num_cats = variables[i].get_categories_number();
            throw_if(name_index + num_cats > total,
                     "set_variable_names: not enough names for categorical variable {} (need {}, have {}).",
                            i, num_cats, total - name_index);
            variables[i].categories.assign(new_names.begin() + name_index,
                                           new_names.begin() + name_index + num_cats);
            name_index += num_cats;
        }
        else
        {
            throw_if(name_index >= total,
                     "set_variable_names: not enough names for scalar variable {}.", i);
            variables[i].name = new_names[name_index];
            ++name_index;
        }
    }

    throw_if(name_index != total,
             "set_variable_names: received {} names but variables expected {}.",
                    total, name_index);
}

void Network::set_input_names(const vector<string>& new_input_names)
{
    // A network built by a standard constructor plus steal_from() has no
    // variables yet, so the first names define them instead of renaming.
    if (!new_input_names.empty() && input_variables.empty())
    {
        define_variables_from_names(input_variables, new_input_names, VariableRole::Input);
        return;
    }

    set_variable_names(input_variables, new_input_names);
}

void Network::set_output_names(const vector<string>& new_output_names)
{
    if (!new_output_names.empty() && output_variables.empty())
    {
        define_variables_from_names(output_variables, new_output_names, VariableRole::Target);
        return;
    }

    set_variable_names(output_variables, new_output_names);
}

void Network::set_input_shape(const Shape& new_input_shape)
{
    constexpr Index primary_external_source = -1;

    if (get_features_number(input_variables) != new_input_shape.size())
    {
        input_variables.assign(1, Variable());
        input_variables[0].name = "input";
        input_variables[0].role = VariableRole::Input;
        input_variables[0].type = VariableType::Numeric;
        input_variables[0].features = new_input_shape.size();
    }

    const Index layers_number = get_layers_number();
    for (Index i = 0; i < layers_number; ++i)
    {
        const vector<Index>& sources = source_layers[i];
        if (sources.size() != 1) continue;

        const Index source = sources[0];
        if (source == primary_external_source)
            layers[i]->set_input_shape(new_input_shape);
        else if (source >= 0)
            layers[i]->set_input_shape(layers[source]->get_output_shape());
    }
}

void Network::clear()
{
    mark_parameters_changed();
    mark_states_changed();

    invalidate_trainability();
    invalidate_parameter_layout();
    layers.clear();
    source_layers.clear();
    consumer_edges.clear();
    bf16_input_readers.clear();
    input_variables.clear();
    output_variables.clear();

    parameter_store = detail::ParameterStore{};
    states = Buffer();

    linked_gradients = nullptr;
    linked_states = nullptr;
    linked_states_device = Device::CPU;
}

void Network::take_layers(Network& source)
{
    invalidate_trainability();
    source.invalidate_trainability();
    layers = std::move(source.layers);
    for (auto& layer : layers) layer->owning_network = this;
    source_layers = std::move(source.source_layers);
    consumer_edges = std::move(source.consumer_edges);
    bf16_input_readers = std::move(source.bf16_input_readers);
}

// Buffer moves swap, so the moved parameter and state storage keeps its
// addresses and the stolen layers' views into it stay valid.
void Network::steal_from(Network& src)
{
    if (&src == this) return;

    clear();

    task             = src.task;
    take_layers(src);
    input_variables  = std::move(src.input_variables);
    output_variables = std::move(src.output_variables);
    parameter_store  = std::move(src.parameter_store);
    states           = std::move(src.states);
    config           = src.config;
    precision        = src.precision;
    training_activation_recomputation = src.training_activation_recomputation;
    stale_configuration_warned = false;

    // A cache built from either network's parameters or states must not match
    // the new versions.
    parameters_version = max(parameters_version, src.parameters_version) + 1;
    states_version = max(states_version, src.states_version) + 1;

    src.clear();
}

Shape Network::get_input_shape() const
{
    if (layers.empty())
        return {};

    return layers[0]->get_input_shape();
}

Shape Network::get_output_shape() const
{
    if (layers.empty())
        return {};

    return layers.back()->get_output_shape();
}

ActivationFunction Network::get_output_activation() const
{
    const Index last_index = get_last_trainable_layer_index();
    if (last_index < 0 || static_cast<size_t>(last_index) >= layers.size())
        return ActivationFunction::Identity;

    return layers[last_index]->get_output_activation();
}

Index Network::get_parameters_number() const
{
    return transform_reduce(layers.begin(), layers.end(), Index(0), plus<>{},
        [](const unique_ptr<Layer>& layer) { return layer->get_parameters_number(); });
}

vector<Network::ParameterRange> Network::get_parameter_ranges(const function<bool(Index)>& selected) const
{
    vector<ParameterRange> extents;
    Index offset = 0;

    for (Index i = 0; i < get_layers_number(); ++i)
    {
        const Layer& layer = *layers[size_t(i)];
        const Index extent = parameter_store.master.empty()
            ? get_aligned_size(layer.get_parameter_specs())
            : layer.get_linked_parameters_size();

        if (extent > 0 && selected(i))
        {
            if (!extents.empty() && extents.back().offset + extents.back().size == offset)
                extents.back().size += extent;
            else
                extents.push_back({offset, extent});
        }

        offset += extent;
    }

    return extents;
}

vector<vector<TensorSpec>> Network::get_backward_specs(Index batch_size) const
{
    vector<vector<TensorSpec>> specs(layers.size());

    const auto trainable_range = get_trainable_range();
    const Index first = trainable_range.first, last = trainable_range.second;

    // A frozen layer whose every input comes from outside the trainable range
    // would back-propagate a delta that no layer reads, a recurrent layer all
    // through time, and its parameters take no gradient: it runs no backward.
    // A frozen layer without parameters keeps its specs, as its backward reads
    // its slots unchecked, and computes nothing when its input delta is empty.
    const auto reads_only_outside = [&](Index layer)
    {
        return ranges::all_of(source_layers[size_t(layer)], [first](Index source) { return source < first; });
    };

    for (Index i = max(first, Index(0)); i <= last; ++i)
    {
        const Layer& layer = *layers[size_t(i)];
        if (!layer.get_is_trainable() && !layer.get_parameter_views().empty() && reads_only_outside(i))
            continue;
        specs[size_t(i)] = layer.get_backward_specs(batch_size);
    }

    if (!is_gpu()) force_specs_to_fp32(specs);
    return specs;
}

void Network::invalidate_trainability() noexcept
{
    ++trainability_version;
    first_trainable.store(UNKNOWN_LAYER, memory_order_relaxed);
}

void Network::invalidate_parameter_layout() noexcept
{
    parameter_layout_dirty.store(true, memory_order_relaxed);
    // Binding views can move the start of backward without freezing any layers.
    first_trainable.store(UNKNOWN_LAYER, memory_order_relaxed);
}

pair<Index, Index> Network::get_trainable_range() const
{
    // Concurrent readers can compute the same range. Publish the end first.
    const Index cached = first_trainable.load(memory_order_acquire);
    if (cached != UNKNOWN_LAYER) return {cached, last_trainable.load(memory_order_relaxed)};

    Index last = get_layers_number() - 1;
    while (last >= 0 && !layers[last]->get_is_trainable()) --last;

    // Parameterless prefixes run in inference mode, except YOLO detection heads.
    Index first = last;
    for (Index i = 0; i < last; ++i)
    {
        const Layer& layer = *layers[i];
        if (layer.get_is_trainable()
            && (!layer.get_parameter_views().empty() || dynamic_cast<const DetectionHeadEndpoint*>(&layer)))
        {
            first = i;
            break;
        }
    }

    last_trainable.store(last, memory_order_relaxed);
    first_trainable.store(first, memory_order_release);
    return {first, last};
}

Index Network::get_layers_number(const string& name) const
{
    return get_layers_number(string_to_layer_type(name));
}

Index Network::get_layers_number(LayerType type) const
{
    return ranges::count_if(layers,
                            [type](const unique_ptr<Layer>& layer) {return layer->get_type() == type;});
}

static bool upload_host_vector(Buffer& buffer, const VectorR& values)
{
    const Index byte_count = values.size() * Index(sizeof(float));

    if (buffer.get_device() == Device::CUDA)
    {
        buffer.resize_bytes(byte_count, Device::CUDA);
        if (byte_count > 0)
        {
            DeviceStream stream = device::get_compute_stream();
            device::copy_async(buffer.data(), values.data(), byte_count,
                               device::CopyKind::HostToDevice,
                               stream);
            device::synchronize(stream);
        }
        return true;
    }

    buffer.resize_bytes(byte_count, Device::CPU);
    if (byte_count > 0)
        memcpy(buffer.data(), values.data(), static_cast<size_t>(byte_count));
    return false;
}

void Network::set_parameters(const VectorR& new_parameters)
{
    if (!parameter_store.master.empty()) check_parameter_layout();
    mark_parameters_changed();

    throw_if(fp32_master_released(),
             "Network::set_parameters: the fp32 parameter master was released for "
             "quantized inference; reload the model before replacing parameters.");

    throw_if(new_parameters.size() == 0,
             "Network::set_parameters: refusing to apply an empty parameter vector.");

    const Index expected_size = for_each_parameter_slot().master;
    throw_if(new_parameters.size() != expected_size,
             "Network::set_parameters: size mismatch (got {}, expected {}). Make sure the network is compiled with the same architecture as the one that produced this snapshot.", new_parameters.size(), expected_size);

    parameter_store.fp32_inference.resize_bytes(0, Device::CUDA);

    // Before compile() the checked vector supplies the first parameter layout.
    if (upload_host_vector(parameter_store.master, new_parameters))
        cast_parameters_to_bf16();
    bind_parameters();
}

void Network::set_states(const VectorR& new_states)
{
    const Index expected_size = get_states_buffer_size();

    if (expected_size == 0)
    {
        throw_if(new_states.size() != 0, "Network::set_states: network has no state buffer.");
        return;
    }

    throw_if(new_states.size() != expected_size,
             "Network::set_states: size mismatch (got {}, expected {}).", new_states.size(), expected_size);

    upload_host_vector(states, new_states);

    link_states();
}

void Network::initialize_parameters(void (Layer::*initializer)())
{
    mark_parameters_changed();
    // Batch normalization resets its running statistics with its parameters.
    mark_states_changed();

    const HostAccess guard(*this);
    const auto states_guard = HostAccess::for_states(*this);

    for (const auto& layer : layers)
        (layer.get()->*initializer)();
}

void Network::calculate_outputs(const MatrixR& inputs, MatrixR& outputs)
{
    // Extra columns would shift the start of every row after the first.
    const Index width = get_inputs_number();
    throw_if(!is_empty() && inputs.cols() != width,
             "Network::calculate_outputs: the inputs have {} columns and the network expects {}.",
             inputs.cols(), width);
    const TensorView view(const_cast<float*>(inputs.data()), {inputs.rows(), inputs.cols()});
    calculate_outputs(vector<TensorView>{view}, outputs);
}

// All host outputs are copied directly from the propagation's last view.
// A matrix flattens each sample, while Tensor3 keeps the sequence dimensions.
template<class Output>
static void calculate_host_outputs(Network& network, const vector<TensorView>& inputs,
                                   ForwardPropagation& forward, Output& outputs,
                                   Index start = 0, Index total_rows = 0)
{
    if (!start) network.warn_if_stale_configuration();
    const TensorView output = network.calculate_outputs_resident(inputs, forward, false);
    const Shape& shape = output.get_shape();
    Index offset = 0;
    if constexpr (is_same_v<Output, Tensor3>)
    {
        throw_if(output.get_rank() != 3, "calculate_outputs(Tensor3, Tensor3): expected rank-3 output, got rank {}",
                 output.get_rank());
        outputs.resize(shape[0], shape[1], shape[2]);
    }
    else
    {
        throw_if(output.get_rank() < 2, "Network::calculate_outputs requires rank >= 2.");
        const Index rows = total_rows ? forward.batch_size : shape[0];
        if (!start) outputs.resize(total_rows ? total_rows : rows, rows ? output.size() / rows : 0);
        throw_if(output.size() != rows * outputs.cols(), "Inconsistent output size across inference tiles.");
        offset = start * outputs.cols();
    }

    if (!output.size()) return;
    float* destination = outputs.data() + offset;
    if (output.is_cuda())
        copy_device_to_host_float(output.get_data(), output.get_type(), output.size(), destination,
                                  device::get_compute_stream(), forward.host_bf16_output_scratch);
    else
        memcpy(destination, output.as_vector().data(), size_t(output.size()) * sizeof(float));
}

Tensor3 Network::calculate_outputs(const Tensor3& first, const Tensor3& second)
{
    Tensor3 outputs;
    calculate_outputs(first, second, outputs);
    return outputs;
}

void Network::calculate_outputs(const Tensor3& first, const Tensor3& second, Tensor3& outputs)
{
    if (is_empty()) return outputs.resize(0, 0, 0);

    throw_if(first.dimension(0) != second.dimension(0), "Network inputs must have the same batch size.");
    ForwardPropagation forward(first.dimension(0), this, ForwardPropagationMode::Inference);
    calculate_host_outputs(*this, {tensor_input(first), tensor_input(second)}, forward, outputs);
}

// Large FP32 host batches run in tiles of about 1 GiB of activations.
static Index inference_tile_rows(const Network& network, const vector<TensorView>& inputs, Index rows)
{
    if (network.is_gpu() || rows <= 16) return rows;
    constexpr Index budget = Index(1) << 30;
    const Index bytes = max<Index>(1, get_aligned_bytes(network.get_forward_specs(1)));
    const Index limit = clamp<Index>((budget / bytes) & ~Index(15), 16, 65536);
    if (rows <= limit) return rows;

    for (const auto& input : inputs)
        if (input.get_rank() < 2 || input.get_shape()[0] != rows || !input.is_fp32() || input.is_cuda())
            return rows;
    return limit;
}

void Network::calculate_outputs(const vector<TensorView>& inputs, MatrixR& outputs)
{
    if (is_empty() || inputs.empty()) return outputs.resize(0, 0);

    const Index rows = inputs.front().get_shape()[0];
    const Index limit = inference_tile_rows(*this, inputs, rows);
    if (limit == rows)
    {
        ForwardPropagation forward(rows, this, ForwardPropagationMode::Inference);
        return calculate_host_outputs(*this, inputs, forward, outputs);
    }

    vector<TensorView> tile(inputs.size());
    // Reuse the arena for equal tiles, then release it before the smaller tail.
    for (Index start = 0; start < rows;)
    {
        const Index count = min(limit, rows - start);
        ForwardPropagation forward(count, this, ForwardPropagationMode::Inference);
        do
        {
            for (size_t i = 0; i < inputs.size(); ++i)
            {
                Shape shape = inputs[i].get_shape();
                shape.set_dimension(0, count);
                tile[i] = TensorView(inputs[i].as<float>() + start * (inputs[i].size() / rows), shape);
            }
            calculate_host_outputs(*this, tile, forward, outputs, start, rows);
            start += count;
        }
        while (rows - start >= count);
    }
}

void Network::calculate_outputs(const vector<TensorView>& inputs, ForwardPropagation& forward, MatrixR& outputs)
{
    throw_if(inputs.empty(), "Network::calculate_outputs: no inputs.");
    calculate_host_outputs(*this, inputs, forward, outputs);
}

#ifdef OPENNN_HAS_CUDA

// Uploads external input `index` scaled into the output of the direct Scaling that opens the
// pass and is the input's only reader, so that the pass starts after that layer. That is the
// input training scales on the host (prepare_training_data), in FP32 before rounding to BF16:
// rounding first would move a raw 2017 to 2016. Training rounds the other inputs raw, and so
// does the caller when this returns false, staging nothing.
static bool upload_host_scaled_input(const Network& network, ForwardPropagation& forward_propagation,
                                     size_t index, const TensorView& source, DeviceStream stream)
{
    const Index start = forward_propagation.get_execution_start_layer();
    const Index external_source = -Index(index) - 1;
    const vector<vector<Index>>& source_layers = network.get_source_layers();

    if (start < 0 || start >= forward_propagation.get_execution_end_layer()
        || source_layers[size_t(start)].size() != 1 || source_layers[size_t(start)].front() != external_source)
        return false;

    const auto* scaling = dynamic_cast<const Scaling*>(network.get_layer(start).get());
    const vector<TensorView>& slots = forward_propagation.slots[size_t(start)];
    if (!scaling || scaling->is_inverse() || slots.size() < 2 || forward_propagation.output_holds_only_scratch(start)
        || !slots.back().is_cuda() || !slots.back().is_bf16() || slots.back().size() != source.size())
        return false;

    vector<uint16_t>& bf16 = forward_propagation.host_bf16_input_scratch[index];
    bf16.resize(size_t(source.size()));
    scaling->scale_to_bf16(source.as<float>(), source.size(), bf16.data());
    device::copy_async(slots.back().get_data(), bf16.data(), source.size() * Index(sizeof(uint16_t)),
                       device::CopyKind::HostToDevice, stream);
    return true;
}

Index Network::stage_host_inputs(const vector<TensorView>& inputs, ForwardPropagation& forward,
                                 DeviceStream stream) const
{
    forward.staged_inputs = inputs;
    forward.staged_input_storage.resize(inputs.size());
    if (!bf16_input_readers.empty()) forward.host_bf16_input_scratch.resize(inputs.size());

    Index start = forward.get_execution_start_layer();
    for (size_t i = 0; i < inputs.size(); ++i)
    {
        const auto& source = inputs[i];
        if (source.empty() || source.is_cuda()) continue;
        throw_if(source.get_device() == Device::Auto,
                 "Network::forward_propagate: input device must be CPU or CUDA.");

        const auto found = bf16_input_readers.find(i);
        const Index readers = found != bf16_input_readers.end() && source.is_fp32() ? found->second : 0;
        if (readers == 1 && upload_host_scaled_input(*this, forward, i, source, stream))
        {
            ++start;
            continue;
        }

        const void* data = source.get_data();
        Index bytes = source.byte_size();
        if (readers > 0)
        {
            auto& scratch = forward.host_bf16_input_scratch[i];
            scratch.resize(size_t(source.size()));
            float_2_bfloat16_host(source.size(), source.as<float>(), scratch.data());
            data = scratch.data();
            bytes = source.size() * Index(sizeof(uint16_t));
        }
        auto& buffer = forward.staged_input_storage[i];
        if (buffer.get_device() == Device::CUDA) buffer.grow_to(bytes);
        else buffer.resize_bytes(bytes, Device::CUDA);
        device::copy_async(buffer.data(), data, bytes, device::CopyKind::HostToDevice, stream);
        forward.staged_inputs[i] = TensorView(buffer.data(), source.get_shape(),
                                              readers > 0 ? Type::BF16 : source.get_type(), Device::CUDA);
    }
    return start;
}

#endif

// Setters can change the declared shapes without changing the aligned buffer
// size. Compare them with the linked views directly, without rebuilding specs.
static bool parameters_match(const Network& network)
{
    Index total = 0;
    for (const auto& layer : network.get_layers())
    {
        const auto& views = as_const(*layer).get_parameter_views();
        size_t index = 0;
        for (const auto& slot : layer->parameter_slots())
        {
            if (!slot.present) continue;
            if (index >= views.size()) return false;
            const auto& shape = slot.spec.shape;
            if (shape != views[index].get_shape())
            {
                // A tied projection can use the transpose of the source table.
                const auto tie = layer->get_tied_weight();
                if (!tie.source || index != tie.spec_index || shape.size() != views[index].size()) return false;
            }
            total = detail::checked_index_add(total, get_aligned_size(shape.size()), "Network parameters");
            ++index;
        }
        if (index != views.size()) return false;
    }
    return total == network.get_parameters_buffer_size();
}

void Network::check_parameter_layout() const
{
    if (!parameter_layout_dirty.load(memory_order_relaxed)) return;
    throw_if(!parameters_match(*this),
             "Network shapes changed since compile(); call compile() again.");
    parameter_layout_dirty.store(false, memory_order_relaxed);
}

void Network::forward_propagate(const vector<TensorView>& inputs, ForwardPropagation& forward,
                                ForwardPropagationMode pass) const
{
    check_parameter_layout();

    const Index end = forward.get_execution_end_layer();
#ifdef OPENNN_HAS_CUDA
    if (is_gpu())
    {
        auto& self = *const_cast<Network*>(this);
        if (get_parameters_device() != Device::CUDA || (!parameter_store.master.empty() && !low_precision_storage_ready()))
            self.copy_parameters_device();
        self.copy_states_device();

        const auto stream = device::get_compute_stream();
        if (forward.needs_position_staging()) forward.stage_position(stream);
        if (ranges::any_of(inputs, [](const auto& input) { return !input.empty() && !input.is_cuda(); }))
        {
            const Index start = stage_host_inputs(inputs, forward, stream);
            forward_propagate(forward.staged_inputs, forward, pass, start, end);
            device::synchronize(stream);
            return;
        }
    }
#endif
    forward_propagate(inputs, forward, pass, forward.get_execution_start_layer(), end);
}

void Network::forward_propagate(const vector<TensorView>& input_view, ForwardPropagation& forward_propagation,
                                ForwardPropagationMode pass, Index first_layer_index, Index last_layer_index) const
{
    throw_if(pass == ForwardPropagationMode::Training
             && forward_propagation.mode != ForwardPropagationMode::Training,
             "Network::forward_propagate: an inference ForwardPropagation "
             "cannot be used for training.");

    // A training pass updates the running statistics of batch normalization.
    if (is_training(pass)) ++states_version;

    // When the only layer is skipped, its input is also the network output.
    const Index first_input = min(first_layer_index, last_layer_index);
    for (const auto& [layer, slot, external] : forward_propagation.external_inputs)
    {
        if (Index(layer) < first_input || Index(layer) > last_layer_index) continue;
        throw_if(external >= input_view.size(),
                 "Network::forward_propagate: input index {} out of range (have {} inputs). Network wiring expects more inputs than were provided.",
                 external, input_view.size());
        // A layer that takes exact values, as an Embedding takes token ids,
        // reads its input as FP32: BF16 holds integers exactly only up to 256.
        throw_if(input_view[external].is_bf16() && vetoes_bf16_input(external),
                 "Network::forward_propagate: input {} is BF16, but a layer takes it as exact values, "
                 "as an Embedding takes token ids. Build its batches with Network::get_batch_config.", external);
        forward_propagation.inputs[layer][slot] = input_view[external];
    }
    if (first_layer_index > last_layer_index) return;

    // Layers ahead of the first trainable layer with parameters run in inference
    // mode, so batch normalization keeps its running statistics. Frozen layers
    // inside the trainable range run in training mode: they pass the delta back
    // and keep their parameters.
    const Index first_trainable_layer_index = is_training(pass)
        ? get_first_trainable_layer_index() : 0;
    throw_if(is_training(pass)
             && max(first_trainable_layer_index, Index(0)) < forward_propagation.get_first_trainable_layer(),
             "Network::forward_propagate: a layer frozen when this ForwardPropagation was set "
             "is trainable now and has no training slots; set it again.");

    if (forward_propagation.unwritten_outputs.empty() && !forward_propagation.output_window
        && !profiler::is_enabled())
    {
        Index i = first_layer_index;
        for (; i < first_trainable_layer_index && i <= last_layer_index; ++i)
            layers[i]->forward_propagate(forward_propagation, i, ForwardPropagationMode::Inference);
        for (; i <= last_layer_index; ++i)
            layers[i]->forward_propagate(forward_propagation, i, pass);
        return;
    }

    for (Index i = first_layer_index; i <= last_layer_index; ++i)
    {
        if (i == forward_propagation.get_final_output_layer())
            forward_propagation.gather_output_window();

        if (forward_propagation.output_may_stay_unwritten(i))
        {
            if (i < last_layer_index && forward_propagate_with_next(layers, forward_propagation, size_t(i)))
            {
                ++i;
                continue;
            }
            if (forward_propagation.output_holds_only_scratch(i))
                forward_propagation.restore_full_output(size_t(i));
        }
        PROFILE_SCOPE("fwd:" + layers[i]->get_name());
        const auto layer_pass = i < first_trainable_layer_index ? ForwardPropagationMode::Inference : pass;
        layers[i]->forward_propagate(forward_propagation, i, layer_pass);
    }
}

void Network::forward_propagate(const vector<TensorView>& inputs, const VectorR& candidate,
                                ForwardPropagation& forward)
{
    throw_if(fp32_master_released(), "Candidate parameters require the FP32 parameter master.");
    const Device original = get_parameters_device();
    VectorR saved(get_parameters_buffer_size());
    if (original == Device::CUDA)
        copy_device_to_host_float(parameter_store.master.data(), Type::FP32, saved.size(),
                                  saved.data(), device::get_compute_stream());
    else
        saved = as_const(*this).get_parameters_map();

    const auto restore = [&]
    {
        set_parameters(saved);
        if (get_parameters_device() == original) return;
        if (original == Device::CPU) copy_parameters_host();
        else copy_parameters_device();
    };
    set_parameters(candidate);
    ScopeExit rollback(restore);
    forward_propagate(inputs, forward, ForwardPropagationMode::Training);
    rollback.release();
    restore();
}

template<class Visit>
void Network::ParameterOffsets::walk(const Layer& layer, span<const ParameterSlot> slots, Visit&& visit)
{
    const auto tie = layer.get_tied_weight();
    size_t index = 0;
    for (const auto& slot : slots)
    {
        if (!slot.present) continue;
        const bool tied = tie.source && index == tie.spec_index;
        ++index;

        const auto& [shape, dtype] = slot.spec;
        const auto channels = slot.quantization.channels;
        if (!tied && !shape.empty() && dtype == Type::INT8)
            throw_if(channels <= 0 || shape.size() % channels != 0,
                     "Network: invalid INT8 quantization metadata in layer \"{}\".", layer.get_label());

        visit(slot, *this, tied);
        if (shape.empty()) continue;

        const Index aligned = get_aligned_size(shape.size());
        master = detail::checked_index_add(master, aligned, "FP32 parameter layout");
        if (tied) continue;
        if (dtype == Type::INT8)
        {
            int8 += aligned;
            fp32 += get_aligned_size(channels);
        }
        else if (dtype == Type::BF16) bf16 += aligned;
        else fp32 += aligned;
    }
}

Network::ParameterOffsets Network::for_each_parameter_slot(
    const function<void(const ParameterSlot&, const ParameterOffsets&, bool)>& visit) const
{
    ParameterOffsets offsets;
    for (const auto& layer : layers)
        offsets.walk(*layer, layer->parameter_slots(), [&](const auto& slot, const auto& position, bool tied)
        {
            if (visit) visit(slot, position, tied);
        });
    return offsets;
}

void Network::allocate_compact_parameter_storage(const ParameterOffsets& totals)
{
    parameter_store.bf16.resize_bytes(detail::checked_index_multiply(totals.bf16, sizeof(bfloat16), "BF16 parameters"), Device::CUDA);
    parameter_store.fp32_inference.resize_bytes(detail::checked_index_multiply(totals.fp32, sizeof(float), "FP32 parameters"), Device::CUDA);
    parameter_store.int8.resize_bytes(totals.int8, Device::CUDA);
    parameter_store.bf16_compact = true;
}

#ifdef OPENNN_HAS_CUDA

void Network::use_compact_parameter_storage(Index master_elements)
{
    void* compact_storage = parameter_store.bf16.data();
    if (!compact_storage) compact_storage = parameter_store.int8.data();
    if (!compact_storage) compact_storage = parameter_store.fp32_inference.data();

    throw_if(!compact_storage,
             "Network: compact inference parameter storage is empty.");

    // The logical FP32 size includes ties and padding, even when loading directly.
    const Index master_bytes = detail::checked_index_multiply(master_elements, sizeof(float), "FP32 parameter layout");
    parameter_store.master.resize_bytes(0, Device::CPU);
    parameter_store.master.set_view(compact_storage, master_bytes, Device::CUDA);
    parameter_store.validate(config.training_type);
    bind_parameters();
    activate_transposed_inference_weights();
    // What was derived from the parameters before, a captured graph included,
    // read the storage this one replaces.
    mark_parameters_changed();

    // Both callers have just written this storage, so a layer rewrites values
    // it has never rewritten before. The statistics go to the device first:
    // a convolution folds its batch normalization from them.
    copy_states_device();
    for (const auto& layer : layers)
        layer->on_inference_deployment(true);
    device::synchronize(device::get_compute_stream());
}

#endif

vector<string> Network::get_layer_labels() const
{
    vector<string> layer_labels(layers.size());
    ranges::transform(layers, layer_labels.begin(),
                      [](const unique_ptr<Layer>& layer) { return layer->get_label(); });
    return layer_labels;
}

static void link_tied_weight(const Layer::TiedWeight& tie, const Shape& shape, Type type,
                             TensorView& value, TensorView& scale)
{
    const auto& source = tie.source->get_parameter_views();
    const auto& scales = tie.source->get_parameter_scales();
    const size_t index = tie.source_spec_index;
    throw_if(index >= source.size() || source[index].empty(),
             "Network::link_parameters: tied weight source is not linked.");
    throw_if(source[index].size() != shape.size(), "Network::link_parameters: tied weight sizes do not match.");
    throw_if(source[index].get_type() != type, "Network::link_parameters: tied weight dtype mismatch.");
    value = source[index];
    if (index < scales.size()) scale = scales[index];
}

void Network::link_parameters()
{
    check_parameter_layout();
    bind_parameters();
}

void Network::bind_parameters()
{
    invalidate_parameter_layout();
    linked_gradients = nullptr;

    const Device device = get_parameters_device();
    const bool compact = fp32_master_released();
    // In compact storage the master is only a logical view. Never index it.
    auto* fp32 = (compact ? parameter_store.fp32_inference : parameter_store.master).as<float>();
    auto* bf16 = device == Device::CUDA ? parameter_store.bf16.as<bfloat16>() : nullptr;
    auto* int8 = device == Device::CUDA ? parameter_store.int8.as<int8_t>() : nullptr;

    ParameterOffsets offsets;
    for (auto& layer : layers)
    {
        const auto slots = layer->parameter_slots();
        auto& values = layer->parameters;
        auto& scales = layer->get_parameter_scales();
        values.clear();
        scales.clear();
        values.reserve(slots.size());
        scales.reserve(slots.size());

        offsets.walk(*layer, slots, [&](const ParameterSlot& slot, const ParameterOffsets& pos, bool tied)
        {
            auto& value = values.emplace_back();
            auto& scale = scales.emplace_back();
            const auto& [shape, dtype] = slot.spec;
            if (shape.empty()) return;

            const Type type = dtype == Type::INT8 && int8 ? Type::INT8
                            : dtype == Type::BF16 && bf16 ? Type::BF16 : Type::FP32;
            if (tied) return link_tied_weight(layer->get_tied_weight(), shape, type, value, scale);

            if (type == Type::INT8)
            {
                throw_if(!compact || !fp32, "Network::link_parameters: missing INT8 scales.");
                value = TensorView(int8 + pos.int8, shape, type, device);
                scale = TensorView(fp32 + pos.fp32, {slot.quantization.channels}, Type::FP32, device);
            }
            else if (type == Type::BF16)
                value = TensorView(bf16 + (parameter_store.bf16_compact ? pos.bf16 : pos.master), shape, type, device);
            else
            {
                throw_if(!fp32, "Network::link_parameters: missing FP32 parameters.");
                float* const data = fp32 + (compact ? pos.fp32 : pos.master);
                throw_if(!is_aligned(data), "Network::link_parameters: unaligned parameter memory.");
                value = TensorView(data, shape, type, device);
            }
        });
        layer->bind_parameters(slots);
    }
    parameter_layout_dirty.store(false, memory_order_relaxed);
}

void Network::link_states()
{
    const Device state_device = states.empty()
        ? parameter_store.master.get_device()
        : states.get_device();

    link_states(state_device);
}

void Network::link_states(Device device)
{
    float* state_pointer = states.as<float>();

    for (auto& layer : layers)
        state_pointer = layer->link_states(state_pointer, device);

    linked_states = states.data();
    linked_states_device = device;
    mark_states_changed();
}

#ifdef OPENNN_HAS_CUDA

void Network::copy_parameters_device()
{
    check_parameter_layout();
    throw_if(config.device != Device::CUDA,
             "Network::copy_parameters_device: the network is compiled for the CPU.");

    if (parameter_store.master.empty())
        return clear_low_precision_parameter_storage();

    if (fp32_master_released())
    {
        const bool bf16_released = config.training_type == Type::BF16 && !parameter_store.bf16.empty();
        const bool int8_released = config.training_type == Type::INT8 && !parameter_store.int8.empty();
        const bool fp32_released = config.training_type == Type::FP32 && !parameter_store.fp32_inference.empty();
        throw_if(!bf16_released && !int8_released && !fp32_released,
                 "Network::copy_parameters_device: parameters are a non-owning view.");
        // The compact buffers are already linked and cannot be refreshed from a master.
        return;
    }

    if (config.training_type == Type::INT8)
    {
        throw_if(parameter_store.master.get_device() != Device::CPU || !parameter_store.master.owns_memory(),
                 "Network::copy_parameters_device: INT8 inference requires "
                 "a host FP32 master to quantize.");
        return upload_compact_parameters();
    }

    DeviceStream stream = device::get_compute_stream();
    parameter_store.master.migrate_to(Device::CUDA, stream);

    if (config.training_type == Type::BF16)
    {
        parameter_store.bf16.resize_bytes(parameter_store.master.size_in_floats() * Index(sizeof(bfloat16)), Device::CUDA);
        parameter_store.bf16_compact = false;
        parameter_store.fp32_inference.resize_bytes(0, Device::CUDA);
        parameter_store.int8.resize_bytes(0, Device::CUDA);
        cast_parameters_to_bf16();
    }
    else
        clear_low_precision_parameter_storage();

    bind_parameters();
    parameter_store.validate(config.training_type);
}

void Network::cast_parameters_to_bf16()
{
    if (parameter_store.bf16.empty() || parameter_store.master.empty() || !parameter_store.master.owns_memory()) return;

    cast_fp32_to_bf16(parameter_store.master.size_in_floats(),
                           parameter_store.master.as<float>(),
                           parameter_store.bf16.as<bfloat16>());
}

void Network::release_bf16_fp32_parameter_master_for_inference()
{
    const bool can_release_parameter_master =
        config.training_type == Type::BF16
        && parameter_store.master.get_device() == Device::CUDA
        && !parameter_store.master.empty()
        && !parameter_store.bf16.empty()
        && parameter_store.master.owns_memory();

    if (!can_release_parameter_master) return;

    check_parameter_layout();
    const auto totals = for_each_parameter_slot();
    throw_if(totals.master != get_parameters_buffer_size(),
             "Network shapes changed since compile(); call compile() again.");
    parameter_store.fp32_inference.resize_bytes(
        totals.fp32 * Index(sizeof(float)), Device::CUDA);
    if (totals.fp32 > 0)
    {
        DeviceStream stream = device::get_compute_stream();
        float* const source_base = parameter_store.master.as<float>();
        float* const destination_base = parameter_store.fp32_inference.as<float>();

        for_each_parameter_slot([&](const ParameterSlot& slot, const ParameterOffsets& pos, bool tied)
        {
            if (slot.spec.shape.empty() || tied || slot.spec.dtype == Type::BF16) return;
            device::copy_async(destination_base + pos.fp32,
                               source_base + pos.master,
                               get_aligned_size(slot.spec.shape.size()) * Index(sizeof(float)),
                               device::CopyKind::DeviceToDevice, stream);
        });

        device::synchronize(stream);
        memory_debug::record("parameters",
                             "fp32_compact_inference",
                             parameter_store.fp32_inference.byte_size(),
                             "bf16_release");
    }

    const Index master_bytes = parameter_store.master.byte_size();
    parameter_store.master.resize_bytes(0, Device::CUDA);
    parameter_store.master.set_view(parameter_store.bf16.data(), master_bytes, Device::CUDA);
    parameter_store.validate(config.training_type);
    bind_parameters();
    mark_parameters_changed();
}

void Network::upload_parameters_for_inference()
{
    // fp32 is deployed to compact storage too where inference holds its
    // weights transposed (fp32_inference_weights_transposed): the layout is
    // rewritten in place, so the master is released as for bf16.
    const bool compact_fp32 = config.training_type == Type::FP32 && fp32_inference_weights_transposed();
    if (config.device != Device::CUDA || parameter_store.master.empty()
        || get_parameters_device() != Device::CPU || !parameter_store.master.owns_memory()
        || !(is_one_of(config.training_type, Type::BF16, Type::INT8) || compact_fp32))
        return copy_parameters_device();

    upload_compact_parameters();
}

void Network::upload_compact_parameters()
{
    check_parameter_layout();
    DeviceStream stream = device::get_compute_stream();
    const float* const host_fp32 = parameter_store.master.as<float>();

    const auto totals = for_each_parameter_slot();
    throw_if(totals.master != get_parameters_buffer_size(),
             "Network shapes changed since compile(); call compile() again.");
    allocate_compact_parameter_storage(totals);
    uint16_t* const mirror = parameter_store.bf16.as<uint16_t>();
    float* const fp32_compact = parameter_store.fp32_inference.as<float>();
    int8_t* const int8_storage = parameter_store.int8.as<int8_t>();

    vector<uint16_t> host_bf16;
    vector<int8_t> host_int8;
    vector<float> host_scales;

    for_each_parameter_slot([&](const ParameterSlot& slot, const ParameterOffsets& pos, bool tied)
    {
        if (slot.spec.shape.empty() || tied) return;

        const Index size = slot.spec.shape.size();
        const float* const source = host_fp32 + pos.master;

        if (slot.spec.dtype == Type::INT8 && int8_storage)
        {
            const Index channels = slot.quantization.channels;
            const Index row_length = size / channels;

            host_scales.assign(size_t(channels), 0.0f);
            for (Index i = 0; i < size; ++i)
            {
                const Index channel = quantization_channel(i, row_length, channels, slot.quantization.axis);
                host_scales[size_t(channel)] = max(host_scales[size_t(channel)], abs(source[i]));
            }
            finalize_int8_scales(host_scales);

            host_int8.resize(size_t(size));
            quantize_int8_host(source, size, 0, row_length, channels, slot.quantization.axis,
                               host_scales.data(), host_int8.data());

            device::copy_async(int8_storage + pos.int8, host_int8.data(),
                               size, device::CopyKind::HostToDevice, stream);
            device::copy_async(fp32_compact + pos.fp32, host_scales.data(),
                               channels * Index(sizeof(float)), device::CopyKind::HostToDevice, stream);
            device::synchronize(stream);
        }
        else if (slot.spec.dtype == Type::BF16 && mirror)
        {
            host_bf16.resize(static_cast<size_t>(size));
            ranges::transform(span<const float>(source, static_cast<size_t>(size)),
                              host_bf16.begin(), float_to_bfloat16_host);
            device::copy_async(mirror + pos.bf16, host_bf16.data(),
                               size * Index(sizeof(uint16_t)), device::CopyKind::HostToDevice, stream);
            device::synchronize(stream);
        }
        else if (fp32_compact)
            device::copy_async(fp32_compact + pos.fp32, source,
                               size * Index(sizeof(float)), device::CopyKind::HostToDevice, stream);
    });
    device::synchronize(stream);

    use_compact_parameter_storage(totals.master);
}

// Whether inference holds this combination's weights transposed, by its
// layer's rules (Dense::holds_transposed_for_inference), for weights on the
// device that no other layer shares and that are not transposed yet.
static bool transposes_for_inference(const LinearProjection& combination, const Layer& layer,
                                     bool head_producer)
{
    const TensorView& weight = combination.weights;
    if (layer.get_tied_weight().source || combination.transposed_inference_active
        || combination.tied_transposed || !weight.is_cuda() || weight.get_rank() != 2)
        return false;

    const auto* dense = dynamic_cast<const Dense*>(&layer);
    return dense && dense->holds_transposed_for_inference(combination, head_producer);
}

void Network::activate_transposed_inference_weights()
{
    PROFILE_SCOPE_HOST("load:transpose_inference_weights");

    // The hidden layers fused with a one-output layer after them stay as they
    // are unless the fused kernels read them transposed.
    vector<const LinearProjection*> head_producers;
    for (const auto& layer : layers)
        if (const auto* head = dynamic_cast<const Dense*>(layer.get()))
            if (const Dense* producer = head->relu_link_producer(layers))
                head_producers.push_back(&producer->get_projection());

    // The weights are chosen before anything is enqueued so that one scratch,
    // sized for the largest of them, serves every transpose.
    vector<LinearProjection*> pending;
    Index scratch_bytes = 0;

    for (const auto& layer : layers)
        for (LinearProjection* combination : layer->get_projections())
        {
            const bool head_producer = ranges::find(head_producers, combination) != head_producers.end();
            if (!transposes_for_inference(*combination, *layer, head_producer)) continue;

            pending.push_back(combination);
            scratch_bytes = max(scratch_bytes, combination->weights.byte_size());
        }

    if (pending.empty()) return;

    DeviceStream stream = device::get_compute_stream();

    Buffer scratch{Device::CUDA};
    scratch.resize_bytes(scratch_bytes, Device::CUDA);

    // The stream orders each transpose after the copy that drained the scratch
    // for the previous weight, so one wait at the end replaces the one per
    // weight that put 36 host round trips into a Qwen3 load. The wait also
    // runs on the way out of an exception: the scratch must not be released
    // with a kernel still reading it.
    try
    {
        for (LinearProjection* combination : pending)
        {
            const TensorView& weight = combination->weights;
            const Shape& shape = weight.get_shape();
            visit_type<Type::FP32, Type::BF16, Type::INT8>(weight.get_type(), [&]<typename T>()
            {
                transpose_2d_cuda<T>(shape[0], shape[1], weight.as<T>(), scratch.as<T>());
            });
            device::copy_async(weight.get_data(), scratch.data(), weight.byte_size(),
                               device::CopyKind::DeviceToDevice, stream);
            combination->transposed_inference_active = true;
        }
    }
    catch (...)
    {
        device::synchronize(stream);
        throw;
    }

    device::synchronize(stream);
}

void Network::copy_parameters_host()
{
    check_parameter_layout();
    mark_parameters_changed();

    if (parameter_store.master.empty())
        return clear_low_precision_parameter_storage();

    throw_if(fp32_master_released(),
             "Network::copy_parameters_host: the fp32 CUDA parameter master "
             "was released for quantized inference and cannot be copied back.");

    if (parameter_store.master.get_device() == Device::CUDA)
        parameter_store.master.migrate_to(Device::CPU, device::get_compute_stream());
    clear_low_precision_parameter_storage();

    bind_parameters();
}

void Network::copy_states_device()
{
    if (!states.empty())
        states.migrate_to(Device::CUDA, device::get_compute_stream());

    // Every GPU pass gets here, so the layers' views are relinked only after
    // the states moved: a relink makes a convolution fold its batch
    // normalization again.
    if (states.data() != linked_states || linked_states_device != Device::CUDA)
        link_states(Device::CUDA);
}

void Network::copy_states_host()
{
    if (!states.empty())
        states.migrate_to(Device::CPU, device::get_compute_stream());

    link_states(Device::CPU);
}

#else

void Network::copy_parameters_device() OPENNN_CUDA_STUB_BODY(Network::copy_parameters_device)

void Network::cast_parameters_to_bf16() OPENNN_CUDA_STUB_BODY(Network::cast_parameters_to_bf16)

void Network::release_bf16_fp32_parameter_master_for_inference()
{
}

void Network::upload_parameters_for_inference()
{
}

void Network::copy_parameters_host()
{
    link_parameters();
}

void Network::copy_states_device() OPENNN_CUDA_STUB_BODY(Network::copy_states_device)

void Network::copy_states_host()
{
    link_states(Device::CPU);
}

#endif

TensorView Network::calculate_outputs_resident(const vector<TensorView>& inputs,
                                               ForwardPropagation& forward,
                                               bool upload_parameters)
{
    throw_if(forward.network != this,
             "Network::calculate_outputs_resident: propagation belongs to a different network.");

#ifdef OPENNN_HAS_CUDA
    if (is_gpu())
    {
        // Upload and eager execution check the layout themselves. Replay bypasses both.
        if (!upload_parameters && forward.get_cuda_graph()) check_parameter_layout();
        if (upload_parameters)
        {
            const auto addresses = [this]
            {
                return array<void*, 5>{parameter_store.master.data(), parameter_store.bf16.data(),
                                       parameter_store.fp32_inference.data(), parameter_store.int8.data(),
                                       states.data()};
            };
            const auto before = addresses();
            copy_parameters_device();
            copy_states_device();
            if (addresses() != before) forward.reset_cuda_graph();
        }

        forward.run_resident(inputs);
        return forward.get_outputs();
    }
#else
    (void)upload_parameters;
#endif

    forward_propagate(inputs, forward, ForwardPropagationMode::Inference);
    return forward.get_outputs();
}

}
