// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"

#include "opennn/core/json.h"
#include "opennn/network/network.h"
#include "opennn/models/models.h"
#include "opennn/network/layers/convolutional_layer.h"
#include "opennn/network/layers/addition_layer.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/network/layers/embedding_layer.h"
#include "opennn/network/layers/layer.h"
#include "opennn/network/layers/lstm_layer.h"
#include "opennn/network/layers/multihead_attention_layer.h"
#include "opennn/network/layers/recurrent_layer.h"
#include "opennn/network/layers/scaling_layer.h"
#include "opennn/network/layers/tokenizer_layer.h"
#include "opennn/network/layers/clamping_layer.h"
#include "opennn/network/layers/concatenation_layer.h"
#include "opennn/network/layers/flatten_layer.h"
#include "opennn/network/layers/normalization_layer_3d.h"
#include "opennn/network/forward_propagation.h"
#include "opennn/dataset/dataset.h"
#include "tests/common/test_helpers.h"

using namespace opennn;

namespace
{

vector<char> read_snapshot_bytes(const filesystem::path& path)
{
    ifstream input(path, ios::binary | ios::ate);
    throw_if(!input.is_open(), "Cannot open test snapshot: {}", path.string());

    const streamoff file_size = input.tellg();
    throw_if(file_size < 0, "Cannot determine test snapshot size: {}", path.string());
    input.seekg(0);

    vector<char> bytes(static_cast<size_t>(file_size));
    input.read(bytes.data(), file_size);
    throw_if(!input, "Cannot read test snapshot: {}", path.string());
    return bytes;
}

void write_snapshot_bytes(const filesystem::path& path, const vector<char>& bytes)
{
    ofstream output(path, ios::binary | ios::trunc);
    throw_if(!output.is_open(), "Cannot open test snapshot: {}", path.string());
    output.write(bytes.data(), streamsize(bytes.size()));
    throw_if(!output, "Cannot write test snapshot: {}", path.string());
}

enum class SnapshotKind { Parameters, States };

void configure_snapshot_network(Network& network, const Shape& input_shape,
                                const Shape& output_shape, SnapshotKind kind)
{
    network.add_layer(make_unique<opennn::Dense>(
        input_shape, output_shape, "Identity",
        kind == SnapshotKind::States ? BatchNormalization::Yes : BatchNormalization::No));
    network.compile();
}

Index snapshot_size(const Network& network, SnapshotKind kind)
{
    return kind == SnapshotKind::Parameters
         ? network.get_parameters_buffer_size()
         : network.get_states_buffer_size();
}

const float* snapshot_data(const Network& network, SnapshotKind kind)
{
    return kind == SnapshotKind::Parameters
         ? network.get_parameters_data()
         : network.get_states_data();
}

void set_snapshot(Network& network, SnapshotKind kind, const VectorR& values)
{
    if (kind == SnapshotKind::Parameters) network.set_parameters(values);
    else                                  network.set_states(values);
}

void save_snapshot(const Network& network, SnapshotKind kind,
                   const filesystem::path& path)
{
    if (kind == SnapshotKind::Parameters) network.save_parameters_binary(path);
    else                                  network.save_states_binary(path);
}

void load_snapshot(Network& network, SnapshotKind kind,
                   const filesystem::path& path)
{
    if (kind == SnapshotKind::Parameters) network.load_parameters_binary(path);
    else                                  network.load_states_binary(path);
}

void expect_snapshot_values(const Network& network, SnapshotKind kind,
                            const VectorR& expected)
{
    const float* actual = snapshot_data(network, kind);
    for (Index i = 0; i < expected.size(); ++i)
        EXPECT_FLOAT_EQ(actual[i], expected(i));
}

class ReconfigurableNetwork : public Network
{
public:
    void set_dense_dropout(float rate)
    {
        configure_layers([rate](Layer& layer)
        {
            if (auto* dense = dynamic_cast<opennn::Dense*>(&layer))
                dense->set_dropout_rate(rate);
        });
    }
};

void expect_reconfiguration_preserves_model(Device device)
{
    Configuration::instance().set(device, Type::FP32);
    const ScopeExit restore_configuration([]
    {
        Configuration::instance().set(Device::CPU, Type::FP32);
    });
    ReconfigurableNetwork network;
    configure_snapshot_network(network, Shape{3}, Shape{2}, SnapshotKind::States);
    const VectorR parameters = VectorR::LinSpaced(network.get_parameters_buffer_size(), 0.01f, 0.4f);
    const VectorR states = VectorR::LinSpaced(network.get_states_buffer_size(), 0.5f, 1.5f);
    ASSERT_GT(states.size(), 0);
    network.set_parameters(parameters);
    network.set_states(states);
    MatrixR inputs(2, 3);
    inputs << -1.0f, 0.5f, 2.0f, 1.5f, -0.25f, 0.75f;
    const MatrixR expected_outputs = network.calculate_outputs(inputs);
    ASSERT_TRUE(expected_outputs.allFinite());
    ASSERT_FALSE(expected_outputs.isZero());
    const EffectiveConfig frozen = network.get_config();

    // A layer setting must retain the compiled model's configuration, even
    // after another model changes the global defaults (and generation).
    Configuration::instance().set(Device::CPU, Type::FP32);
    ASSERT_NE(Configuration::instance().get_generation(), frozen.generation);
    for (float rate : {0.25f, 0.5f, 0.0f})
    {
        SCOPED_TRACE(rate);
        const auto previous_specs = network.get_forward_specs(2);
        const uint64_t previous_version = network.get_parameters_version();
        network.set_dense_dropout(rate);
        EXPECT_EQ(network.get_config().device, frozen.device);
        EXPECT_EQ(network.get_config().training_type, frozen.training_type);
        EXPECT_EQ(network.get_config().generation, frozen.generation);
        if (network.get_forward_specs(2) == previous_specs)
            EXPECT_EQ(network.get_parameters_version(), previous_version);
        else
            EXPECT_GT(network.get_parameters_version(), previous_version);

        if (device == Device::CUDA)
        {
            network.copy_parameters_host();
            network.copy_states_host();
        }
        expect_snapshot_values(network, SnapshotKind::Parameters, parameters);
        expect_snapshot_values(network, SnapshotKind::States, states);
        EXPECT_TRUE(network.calculate_outputs(inputs).isApprox(expected_outputs, 1.0e-5f));
    }
}

template<typename Model>
void expect_model_dropout_policy(Model& network, initializer_list<string_view> selected_dense_labels)
{
    const VectorR parameters = VectorR::Constant(network.get_parameters_buffer_size(), 0.125f);
    network.set_parameters(parameters);
    for (float rate : {0.25f, 0.5f, 0.0f})
    {
        SCOPED_TRACE(rate);
        network.set_dropout_rate(rate);
        size_t selected_dense_count = 0;
        size_t attention_count = 0;
        for (const auto& layer : network.get_layers())
        {
            SCOPED_TRACE(layer->get_label());
            const auto check_dropout = [](const auto& current, float expected_rate)
            {
                EXPECT_FLOAT_EQ(current.get_dropout_rate(), expected_rate);
                EXPECT_EQ(current.has_active_dropout(), expected_rate > 0.0f);
                const auto specs = current.get_forward_specs(2);
                ASSERT_GT(current.dropout_mask_slot, 0u);
                const size_t mask_index = current.dropout_mask_slot - 1;
                ASSERT_LT(mask_index, specs.size());
                EXPECT_EQ(specs[mask_index].shape.empty(), expected_rate == 0.0f);
            };
            if (const auto* attention = dynamic_cast<const MultiHeadAttention*>(layer.get()))
            {
                ++attention_count;
                check_dropout(*attention, rate);
            }
            else if (const auto* dense = dynamic_cast<const opennn::Dense*>(layer.get()))
            {
                const bool selected = ranges::find(selected_dense_labels, dense->get_label())
                    != selected_dense_labels.end();
                selected_dense_count += selected;
                check_dropout(*dense, selected ? rate : 0.0f);
            }
            else if (const auto* embedding = dynamic_cast<const Embedding*>(layer.get()))
                check_dropout(*embedding, 0.0f);
        }
        EXPECT_EQ(selected_dense_count, selected_dense_labels.size());
        EXPECT_GT(attention_count, 0);
        expect_snapshot_values(network, SnapshotKind::Parameters, parameters);
    }
}

void validate_snapshot_format(SnapshotKind kind, string_view file_stem,
                              float scale, float offset, float sentinel_value)
{
    const filesystem::path directory = filesystem::temp_directory_path();
    const string stem(file_stem);
    const filesystem::path versioned_path = directory / (stem + ".bin");
    const filesystem::path corrupted_path = directory / (stem + "_corrupted.bin");
    const filesystem::path future_path = directory / (stem + "_future.bin");
    const filesystem::path legacy_path = directory / (stem + "_legacy.bin");
    const initializer_list<filesystem::path> paths = {
        versioned_path, corrupted_path, future_path, legacy_path};

    error_code error;
    for (const filesystem::path& path : paths) filesystem::remove(path, error);

    Network source;
    configure_snapshot_network(source, Shape{2}, Shape{3}, kind);

    VectorR expected(snapshot_size(source, kind));
    for (Index i = 0; i < expected.size(); ++i)
        expected(i) = scale * float(i + 1) + offset;
    set_snapshot(source, kind, expected);
    save_snapshot(source, kind, versioned_path);

    Network compatible;
    configure_snapshot_network(compatible, Shape{2}, Shape{3}, kind);
    load_snapshot(compatible, kind, versioned_path);
    expect_snapshot_values(compatible, kind, expected);

    Network different_layout;
    configure_snapshot_network(different_layout, Shape{3}, Shape{2}, kind);
    ASSERT_EQ(snapshot_size(different_layout, kind), expected.size());
    EXPECT_THROW(load_snapshot(different_layout, kind, versioned_path), runtime_error);

    const vector<char> file_bytes = read_snapshot_bytes(versioned_path);
    ASSERT_GT(file_bytes.size(), expected.size() * sizeof(float));

    vector<char> corrupted_bytes = file_bytes;
    corrupted_bytes.back() ^= char(0x01);
    write_snapshot_bytes(corrupted_path, corrupted_bytes);

    const VectorR sentinel = VectorR::Constant(expected.size(), sentinel_value);
    set_snapshot(compatible, kind, sentinel);
    EXPECT_THROW(load_snapshot(compatible, kind, corrupted_path), runtime_error);
    expect_snapshot_values(compatible, kind, sentinel);

    vector<char> future_bytes = file_bytes;
    ASSERT_GT(future_bytes.size(), size_t(8));
    future_bytes[8] = char(2);
    future_bytes[9] = future_bytes[10] = future_bytes[11] = 0;
    write_snapshot_bytes(future_path, future_bytes);
    EXPECT_THROW(load_snapshot(compatible, kind, future_path), runtime_error);

    ofstream legacy(legacy_path, ios::binary | ios::trunc);
    ASSERT_TRUE(legacy.is_open());
    legacy.write(reinterpret_cast<const char*>(expected.data()),
                 streamsize(expected.size() * Index(sizeof(float))));
    ASSERT_TRUE(legacy.good());
    legacy.close();

    load_snapshot(compatible, kind, legacy_path);
    expect_snapshot_values(compatible, kind, expected);

    for (const filesystem::path& path : paths) filesystem::remove(path, error);
}

#ifdef OPENNN_HAS_CUDA
void validate_cuda_snapshot_roundtrip(SnapshotKind kind, string_view file_name,
                                      float scale, float offset, float sentinel_value)
{
    const filesystem::path path = filesystem::temp_directory_path() / file_name;
    error_code error;
    filesystem::remove(path, error);

    Network network;
    configure_snapshot_network(network, Shape{2}, Shape{3}, kind);

    VectorR expected(snapshot_size(network, kind));
    for (Index i = 0; i < expected.size(); ++i)
        expected(i) = scale * float(i + 1) + offset;
    set_snapshot(network, kind, expected);

    if (kind == SnapshotKind::Parameters) network.copy_parameters_device();
    else                                  network.copy_states_device();

    save_snapshot(network, kind, path);
    set_snapshot(network, kind, VectorR::Constant(expected.size(), sentinel_value));
    load_snapshot(network, kind, path);

    if (kind == SnapshotKind::Parameters) network.copy_parameters_host();
    else                                  network.copy_states_host();

    expect_snapshot_values(network, kind, expected);
    filesystem::remove(path, error);
}
#endif

}

TEST(NetworkTest, DefaultConstructor)
{
    Network network;

    EXPECT_EQ(network.is_empty(), true);
    EXPECT_EQ(network.get_layers_number(), 0);
    EXPECT_EQ(network.get_task(), NetworkTask::Generic);
}

TEST(NetworkTest, LayerReconfigurationPreservesParametersStatesAndConfiguration)
{
    expect_reconfiguration_preserves_model(Device::CPU);
}

#ifdef OPENNN_HAS_CUDA
TEST(NetworkTest, LayerReconfigurationPreservesParametersStatesAndConfigurationCuda)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    expect_reconfiguration_preserves_model(Device::CUDA);
}
#endif

TEST(NetworkTest, LanguageModelsRetainTheirDropoutPolicies)
{
    Configuration::instance().set(Device::CPU, Type::FP32);
    Transformer transformer(3, 2, 6, 7, 4, 2, 8, 1);
    expect_model_dropout_policy(transformer,
        {"encoder_internal_dense_1", "encoder_external_dense_1",
         "decoder_internal_dense_1", "decoder_external_dense_1"});
    TextGenerationNetwork generation(3, 6, 4, 2, 8, 1);
    expect_model_dropout_policy(generation, {"internal_dense_1", "external_dense_1"});
    auto bert = Bert::for_sequence_classification(3, 6, 4, 2, 8, 1, 2);
    expect_model_dropout_policy(bert, {"feed_forward_output_1", "pooler"});
}

TEST(NetworkTest, LoadedTransformerExposesNamedTokenizersAndAttentionSettings)
{
    Configuration::instance().set(Device::CPU, Type::FP32);
    const opennn_test::TempDir directory("opennn_named_tokenizers");
    const filesystem::path model_path = directory.path / "transformer.json";
    const vector<string> input_vocabulary = {"[PAD]", "[UNK]", "[START]", "[END]", "alpha", "beta"};
    const vector<string> target_vocabulary = {"[PAD]", "[UNK]", "uno", "dos"};
    Transformer transformer(3, 2, 6, 4, 4, 2, 8, 1);
    transformer.set_input_vocabulary(input_vocabulary);
    Network& base = transformer;
    base.set_tokenizer(make_unique<WordLevelTokenizer>(vector<string>{"[PAD]", "[UNK]"}),
                       "decoder_tokenizer");
    base.set_vocabulary(target_vocabulary, "decoder_tokenizer");
    EXPECT_EQ(base.get_tokenizer("encoder_tokenizer"), transformer.get_input_tokenizer());
    EXPECT_EQ(base.get_tokenizer("decoder_tokenizer"), transformer.get_target_tokenizer());
    EXPECT_EQ(transformer.get_target_vocabulary(), target_vocabulary);
    base.set_attention_sdpa_auto(false);
    base.set_attention_sdpa_min_sequence_length(1);
    transformer.save(model_path);

    Network restored(model_path);
    EXPECT_EQ(restored.get_vocabulary("encoder_tokenizer"), input_vocabulary);
    EXPECT_EQ(restored.get_vocabulary("decoder_tokenizer"), target_vocabulary);
    ASSERT_NE(restored.get_tokenizer("encoder_tokenizer"), nullptr);
    ASSERT_NE(restored.get_tokenizer("decoder_tokenizer"), nullptr);
    EXPECT_EQ(restored.get_tokenizer("encoder_tokenizer")->encode("alpha"), (vector<Index>{4}));
    EXPECT_EQ(restored.get_tokenizer("decoder_tokenizer")->encode_sequence("dos", 2), (vector<Index>{3}));
    EXPECT_THROW(restored.get_tokenizer(), runtime_error);
    EXPECT_THROW(restored.get_tokenizer("output_projection"), runtime_error);
    const auto* decoder = dynamic_cast<const Tokenizer*>(restored.get_layer("decoder_tokenizer").get());
    ASSERT_NE(decoder, nullptr);
    EXPECT_EQ(decoder->get_variable_role(), VariableRole::Decoder);
    EXPECT_EQ(restored.get_source_layers()[size_t(restored.get_layer_index("decoder_tokenizer"))],
              (vector<Index>{-1}));
    EXPECT_EQ(restored.get_source_layers()[size_t(restored.get_layer_index("encoder_tokenizer"))],
              (vector<Index>{-2}));

    size_t attention_count = 0;
    for (const auto& layer : restored.get_layers())
        if (const auto* attention = dynamic_cast<const MultiHeadAttention*>(layer.get()))
        {
            ++attention_count;
            Json writer;
            Json& attention_json = writer.append_object("Attention");
            attention->write_JSON_body(attention_json);
            const Json settings = writer.at("Attention");
            EXPECT_FALSE(settings.at("SdpaAuto").as_bool());
            EXPECT_EQ(settings.at("SdpaMinSequenceLength").as_long(), 1);
        }
    EXPECT_EQ(attention_count, 3);
}

// A tokenizer whose ids run past the table of the embedding it feeds is
// refused, through either setter, and the tokenizer keeps what it had.
TEST(NetworkTest, TokenizerVocabularyMustFitItsEmbedding)
{
    Configuration::instance().set(Device::CPU, Type::FP32);
    Transformer transformer(3, 2, 6, 4, 4, 2, 8, 1);
    Network& base = transformer;

    const vector<string> fitting = {"[PAD]", "[UNK]", "[START]", "[END]", "alpha", "beta"};
    base.set_vocabulary(fitting, "encoder_tokenizer");

    vector<string> too_large = fitting;
    too_large.push_back("gamma");
    EXPECT_THROW(base.set_vocabulary(too_large, "encoder_tokenizer"), runtime_error);
    EXPECT_EQ(base.get_vocabulary("encoder_tokenizer"), fitting);

    auto word_level = make_unique<WordLevelTokenizer>(vector<string>{"[PAD]", "[UNK]"});
    word_level->set_vocabulary(too_large);
    EXPECT_THROW(base.set_tokenizer(std::move(word_level), "encoder_tokenizer"), runtime_error);
    EXPECT_EQ(base.get_vocabulary("encoder_tokenizer"), fitting);
}

// Caches derived from the weights -- cuDNN's packed RNN weight space, folded
// batch norm, quantized copies -- are only safe if every way of changing the
// parameters moves the version they compare against. A path that mutates
// without bumping is not a slow cache, it is a cache that serves stale weights,
// so each of them is pinned here rather than left to inspection.
TEST(NetworkTest, ParametersVersionMovesOnEveryMutation)
{
    Network network;
    network.add_layer(make_unique<opennn::Dense>(Shape{4}, Shape{2}, "Identity"), {-1});
    network.compile();

    const uint64_t after_compile = network.get_parameters_version();

    network.set_parameters_random();
    const uint64_t after_random = network.get_parameters_version();
    EXPECT_NE(after_random, after_compile);

    network.set_parameters_glorot();
    const uint64_t after_glorot = network.get_parameters_version();
    EXPECT_NE(after_glorot, after_random);

    VectorR replacement = VectorR::Zero(network.get_parameters_buffer_size());
    network.set_parameters(replacement);
    const uint64_t after_set = network.get_parameters_version();
    EXPECT_NE(after_set, after_glorot);

    // Handing out a mutable view counts as a change: the optimizers write
    // straight through this and cannot be observed doing it.
    (void)network.get_parameters_map();
    const uint64_t after_handle = network.get_parameters_version();
    EXPECT_NE(after_handle, after_set);

    // Reading through the const overload is not a change.
    const Network& readable = network;
    (void)readable.get_parameters_map();
    EXPECT_EQ(network.get_parameters_version(), after_handle);
}

TEST(NetworkTest, RejectsWrongSourceCount)
{
    Network network;

    EXPECT_THROW(network.add_layer(
                     make_unique<opennn::Dense>(Shape{2}, Shape{2}, "Identity"),
                     {-1, -2}),
                 runtime_error);

    EXPECT_THROW(network.add_layer(nullptr), runtime_error);
}

TEST(NetworkTest, DetectsRecurrentLayersByCapability)
{
    const auto has_recurrent_layer = [](unique_ptr<Layer> layer)
    {
        Network network;
        network.add_layer(std::move(layer));
        return network.has_recurrent_layers();
    };

    EXPECT_FALSE(has_recurrent_layer(
        make_unique<opennn::Dense>(Shape{3}, Shape{2}, "Identity")));
    EXPECT_TRUE(has_recurrent_layer(
        make_unique<Recurrent>(Shape{4, 3}, Shape{2})));
    EXPECT_TRUE(has_recurrent_layer(
        make_unique<LSTM>(Shape{4, 3}, Shape{2})));
}

TEST(NetworkTest, InputCountIsTheExternalShapeSize)
{
    const auto inputs_number = [](unique_ptr<Layer> layer)
    {
        Network network;
        network.add_layer(std::move(layer));
        return network.get_inputs_number();
    };

    EXPECT_EQ(inputs_number(
        make_unique<opennn::Dense>(Shape{5}, Shape{2}, "Identity")), 5);
    EXPECT_EQ(inputs_number(
        make_unique<Recurrent>(Shape{4, 3}, Shape{2})), 12);
    EXPECT_EQ(inputs_number(
        make_unique<LSTM>(Shape{4, 3}, Shape{2})), 12);
    EXPECT_EQ(inputs_number(
        make_unique<Scaling>(Shape{2, 3, 4})), 24);
    EXPECT_EQ(inputs_number(
        make_unique<Embedding>(Shape{100, 7}, 8)), 7);
}

TEST(NetworkTest, DiscreteInputLayersRejectBf16InputCasts)
{
    const opennn::Dense dense(Shape{1}, Shape{1}, "Identity");
    const Embedding embedding(Shape{512, 1}, 2);
    const Tokenizer tokenizer(Shape{1});

    EXPECT_TRUE(dense.allows_bf16_input_cast(0));
    EXPECT_FALSE(embedding.allows_bf16_input_cast(0));
    EXPECT_FALSE(tokenizer.allows_bf16_input_cast(0));
}

TEST(NetworkTest, SetInputShapePropagatesFromTheFirstExternalInput)
{
    Network scaled;
    scaled.add_layer(make_unique<Scaling>(Shape{2}));
    scaled.add_layer(make_unique<opennn::Dense>(Shape{2}, Shape{3}, "Identity"));
    scaled.add_layer(make_unique<opennn::Dense>(Shape{3}, Shape{1}, "Identity"));

    scaled.set_input_shape(Shape{5});

    EXPECT_EQ(scaled.get_layer(0)->get_input_shape(), Shape{5});
    EXPECT_EQ(scaled.get_layer(1)->get_input_shape(), Shape{5});
    EXPECT_EQ(scaled.get_layer(2)->get_input_shape(), Shape{3});

    Network unscaled;
    unscaled.add_layer(make_unique<opennn::Dense>(Shape{2}, Shape{3}, "Identity"));
    unscaled.add_layer(make_unique<opennn::Dense>(Shape{3}, Shape{1}, "Identity"));

    unscaled.set_input_shape(Shape{7});

    EXPECT_EQ(unscaled.get_layer(0)->get_input_shape(), Shape{7});
    EXPECT_EQ(unscaled.get_layer(1)->get_input_shape(), Shape{3});
}

TEST(NetworkTest, SetInputShapeDoesNotRequireTrainableLayers)
{
    Network empty;
    EXPECT_NO_THROW(empty.set_input_shape(Shape{4}));

    Network preprocessing_only;
    preprocessing_only.add_layer(make_unique<Scaling>(Shape{2}));

    EXPECT_NO_THROW(preprocessing_only.set_input_shape(Shape{6}));
    EXPECT_EQ(preprocessing_only.get_input_shape(), Shape{6});
}

TEST(NetworkTest, SetInputShapeLeavesOtherExternalInputsUnchanged)
{
    Network network;
    network.add_layer(
        make_unique<opennn::Dense>(Shape{2}, Shape{3}, "Identity"), {-1});
    network.add_layer(
        make_unique<opennn::Dense>(Shape{4}, Shape{3}, "Identity"), {-2});

    network.set_input_shape(Shape{5});

    EXPECT_EQ(network.get_layer(0)->get_input_shape(), Shape{5});
    EXPECT_EQ(network.get_layer(1)->get_input_shape(), Shape{4});
}

TEST(NetworkTest, PreScaledInputBoundaryIsPlannedOnce)
{
    Network network;
    network.add_layer(make_unique<Scaling>(Shape{1}));
    network.add_layer(make_unique<opennn::Dense>(Shape{1}, Shape{1}, "Identity"));
    network.compile();

    ForwardPropagation raw_training(
        2, &network, ForwardPropagationMode::Training, {}, false);
    ForwardPropagation preprocessed_inference(
        2, &network, ForwardPropagationMode::Inference, {}, true);

    EXPECT_EQ(raw_training.get_execution_start_layer(), 0);
    EXPECT_EQ(preprocessed_inference.get_execution_start_layer(), 1);
    EXPECT_FALSE(raw_training.slots[0].back().empty());
    EXPECT_TRUE(preprocessed_inference.slots[0].back().empty());

    Tensor2 inputs(2, 1);
    inputs.setValues({{2.0f}, {3.0f}});
    const vector<TensorView> input_views = {
        TensorView(inputs.data(), {2, 1})};

    network.forward_propagate(input_views, raw_training, ForwardPropagationMode::Training);
    network.forward_propagate(input_views, preprocessed_inference, ForwardPropagationMode::Inference);

    EXPECT_NE(raw_training.inputs[1][0].get_data(), inputs.data());
    EXPECT_EQ(preprocessed_inference.inputs[1][0].get_data(), inputs.data());
}

TEST(NetworkTest, PreScaledInputSkipsOnlyTheFirstDirectScaling)
{
    Network network;
    network.add_layer(make_unique<Scaling>(Shape{1}, ScalerMethod::ImageMinMax));
    auto second = make_unique<Scaling>(Shape{1}, ScalerMethod::MeanStandardDeviation);
    second->set_descriptives({Descriptives(0, 1, 0.5f, 0.25f)});
    network.add_layer(std::move(second));
    network.compile();
    for (bool prepared : {false, true})
    {
        MatrixR x(1, 1);
        x(0, 0) = prepared ? 1.0f : 255.0f;
        ForwardPropagation forward(1, &network, ForwardPropagationMode::Inference, {}, prepared);
        EXPECT_EQ(forward.get_execution_start_layer(), prepared ? 1 : 0);
        network.forward_propagate({TensorView(x.data(), {1, 1})}, forward, ForwardPropagationMode::Inference);
        EXPECT_FLOAT_EQ(forward.get_outputs().as<float>()[0], 2.0f);
    }
    EXPECT_FALSE(Scaling(Scaling::Direction::Inverse, {1}).skip_for_pre_scaled_input());
}

TEST(NetworkTest, PreScaledInputFeedsTheSecondSlotOfAMerge)
{
    Network network;
    network.add_layer(make_unique<Scaling>(Shape{1, 1}, ScalerMethod::ImageMinMax));
    auto second = make_unique<Scaling>(Shape{1, 1}, ScalerMethod::MeanStandardDeviation);
    second->set_descriptives({Descriptives(0, 1, 0.5f, 0.25f)});
    network.add_layer(std::move(second));
    network.add_layer(make_unique<Addition>(Shape{1, 1}), {1, 0});
    network.compile(Device::CPU);
    MatrixR prepared = MatrixR::Ones(1, 1);
    ForwardPropagation forward(1, &network, ForwardPropagationMode::Inference, {}, true);
    network.forward_propagate({TensorView(prepared.data(), {1, 1, 1})}, forward, ForwardPropagationMode::Inference);
    EXPECT_FLOAT_EQ(forward.get_outputs().as<float>()[0], 3.0f);
}

TEST(NetworkTest, PreScaledBoundaryLeavesTextInputPipelineActive)
{
    TextClassificationNetwork network(Shape{16, 4, 8}, Shape{2}, Shape{2});

    ASSERT_FALSE(network.get_layer(0)->skip_for_pre_scaled_input());

    ForwardPropagation propagation(
        3, &network, ForwardPropagationMode::Training, {}, true);

    EXPECT_EQ(propagation.get_execution_start_layer(), 0);
}

TEST(NetworkTest, PreScaledInputIsOutputWhenEveryLayerIsSkipped)
{
    Network network;
    network.add_layer(make_unique<Scaling>(Shape{1}));
    network.compile();

    ForwardPropagation propagation(
        2, &network, ForwardPropagationMode::Inference, {}, true);

    Tensor2 inputs(2, 1);
    inputs.setValues({{2.0f}, {3.0f}});
    const vector<TensorView> input_views = {
        TensorView(inputs.data(), {2, 1})};

    network.forward_propagate(input_views, propagation, ForwardPropagationMode::Inference);

    const TensorView outputs = propagation.get_outputs();
    ASSERT_EQ(outputs.get_data(), inputs.data());
    EXPECT_EQ(outputs.get_shape(), (Shape{2, 1}));
}

#ifdef OPENNN_HAS_CUDA
// The host scales only the input that training scales on the host. The others go up rounded and
// the device reads them: an input another layer reads too, a second input with its own Scaling, a
// pass of pre-scaled inputs and a Scaling planned without slots. The inputs and every value after
// them are exact in BF16, so the CUDA BF16 outputs are those of the network in CPU FP32.
TEST(NetworkTest, Bf16InferenceRoundsTheInputsTheHostDoesNotScale)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    if (device::cuda_compute_capability() < 80) GTEST_SKIP() << "bf16 needs compute capability 8.0.";

    const ScopeExit restore_configuration([]
    {
        Configuration::instance().set(Device::CPU, Type::FP32);
    });

    constexpr Index rows = 4;
    constexpr Index features = 4;

    // Over [0, 8] the integers below scale to multiples of 1/4.
    const auto add_scaling = [](Network& network, ScalerMethod method, Index source)
    {
        auto scaling = make_unique<Scaling>(Shape{features}, method);
        scaling->set_descriptives(vector<Descriptives>(size_t(features), Descriptives(0.0f, 8.0f, 4.0f, 2.0f)));
        network.add_layer(std::move(scaling), {source});
    };
    const auto add_identity = [](Network& network)
    {
        auto dense = make_unique<opennn::Dense>(Shape{features}, Shape{features}, "Identity");
        dense->set_use_bias(false);
        network.add_layer(std::move(dense));
    };

    struct Case
    {
        string name;
        function<void(Network&)> build;
        size_t inputs = 1;
        bool pre_scaled = false;
    };

    const vector<Case> cases = {
        {"another reader", [&](Network& network)
         {
             add_scaling(network, ScalerMethod::MinimumMaximum, -1);
             network.add_layer(make_unique<Addition>(Shape{features}), {0, -1});
         }},
        {"second input", [&](Network& network)
         {
             add_scaling(network, ScalerMethod::MinimumMaximum, -1);
             add_scaling(network, ScalerMethod::MinimumMaximum, -2);
             network.add_layer(make_unique<Addition>(Shape{features}), {0, 1});
         }, 2},
        {"pre-scaled", [&](Network& network)
         {
             add_scaling(network, ScalerMethod::MinimumMaximum, -1);
             add_identity(network);
         }, 1, true},
        {"no scaling", [&](Network& network)
         {
             add_scaling(network, ScalerMethod::None, -1);
             add_identity(network);
         }}};

    vector<MatrixR> inputs(2, MatrixR(rows, features));
    for (size_t k = 0; k < inputs.size(); ++k)
        for (Index i = 0; i < rows; ++i)
            for (Index j = 0; j < features; ++j)
                inputs[k](i, j) = float((i * features + j + 3 * Index(k)) % 9);

    for (const Case& c : cases)
    {
        SCOPED_TRACE(c.name);
        vector<TensorView> views;
        for (size_t k = 0; k < c.inputs; ++k)
            views.emplace_back(inputs[k].data(), Shape{rows, features});

        const auto outputs_on = [&](Device device, Type type)
        {
            Configuration::instance().set(device, type);
            Network network;
            c.build(network);
            network.compile();

            // Identity weights pass their BF16 input through exactly.
            if (const Index size = network.get_parameters_buffer_size(); size > 0)
            {
                VectorR parameters = VectorR::Zero(size);
                for (Index j = 0; j < features; ++j)
                    parameters(j * features + j) = 1.0f;
                network.set_parameters(parameters);
            }

            ForwardPropagation forward(rows, &network, ForwardPropagationMode::Inference, {}, c.pre_scaled);
            MatrixR outputs;
            network.calculate_outputs(views, forward, outputs);
            return outputs;
        };

        const MatrixR expected = outputs_on(Device::CPU, Type::FP32);
        const MatrixR inferred = outputs_on(Device::CUDA, Type::BF16);
        ASSERT_EQ(inferred.rows(), expected.rows());
        ASSERT_EQ(inferred.cols(), expected.cols());
        EXPECT_EQ(inferred, expected);
    }
}
#endif

// Changing a layer's parameter shapes or removing its bias requires recompilation.
TEST(NetworkTest, ForwardRejectsParameterChangesSinceCompile)
{
    Network network;
    network.add_layer(make_unique<opennn::Dense>(Shape{2}, Shape{3}, "Identity"));
    network.compile(Device::CPU);
    MatrixR inputs = MatrixR::Ones(1, 2), outputs;
    const vector<TensorView> views{TensorView(inputs.data(), {1, 2})};
    ForwardPropagation forward(1, &network, ForwardPropagationMode::Inference);
    network.calculate_outputs(views, forward, outputs);

    auto& dense = static_cast<opennn::Dense&>(*network.get_layer(0));
    // Both output widths fit the same aligned allocation.
    dense.set_output_shape({4});
    ASSERT_EQ(network.get_parameters_buffer_size(), get_aligned_size(network.get_parameter_specs()));
    EXPECT_THROW(network.calculate_outputs(views, forward, outputs), runtime_error);

    network.compile(Device::CPU);
    forward.set(1, &network, nullptr, ForwardPropagationMode::Inference);
    network.set_parameters(VectorR::Ones(network.get_parameters_buffer_size()));
    network.calculate_outputs(views, forward, outputs);
    EXPECT_EQ(outputs, MatrixR::Constant(1, 4, 3.0f));

    dense.set_use_bias(false);
    EXPECT_THROW(network.calculate_outputs(views, forward, outputs), runtime_error);

    try
    {
        network.calculate_outputs(inputs);
        FAIL() << "A pass ran on the parameters laid out before the change.";
    }
    catch (const runtime_error& error)
    {
        EXPECT_NE(string(error.what()).find("call compile() again"), string::npos) << error.what();
    }
}

TEST(NetworkTest, CandidateForwardRestoresParametersWhenAnInputIsMissing)
{
    Network network;
    network.add_layer(make_unique<opennn::Dense>(Shape{2}, Shape{3}, "Identity"));
    network.add_layer(make_unique<Addition>(Shape{3}), {0, -2});
    network.compile(Device::CPU);
    const VectorR original = VectorR::LinSpaced(network.get_parameters_buffer_size(), -1.0f, 1.0f);
    network.set_parameters(original);

    ForwardPropagation forward(1, &network, ForwardPropagationMode::Training);
    MatrixR inputs = MatrixR::Ones(1, 2);
    const vector<TensorView> views{TensorView(inputs.data(), {1, 2})};
    const VectorR candidate = VectorR::Zero(original.size());
    EXPECT_THROW(network.forward_propagate(views, candidate, forward), runtime_error);
    EXPECT_EQ(network.get_parameters_map(), original);
}

#ifdef OPENNN_HAS_CUDA
// Training scales its inputs in FP32 and rounds them to BF16 afterwards; BF16 inference of raw
// inputs matches it. Rounding first would read 2017 as 2016, a multiple of 8.
TEST(NetworkTest, Bf16InferenceScalesRawInputsBeforeRounding)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    if (device::cuda_compute_capability() < 80) GTEST_SKIP() << "bf16 needs compute capability 8.0.";

    Configuration::instance().set(Device::CUDA, Type::BF16);
    const ScopeExit restore_configuration([]
    {
        Configuration::instance().set(Device::CPU, Type::FP32);
    });

    constexpr Index rows = 8;
    constexpr Index features = 8;

    Network network;
    auto scaling = make_unique<Scaling>(Shape{features}, ScalerMethod::MinimumMaximum);
    scaling->set_descriptives(vector<Descriptives>(size_t(features), Descriptives(2000.0f, 2030.0f, 2015.0f, 10.0f)));
    network.add_layer(std::move(scaling));
    auto dense = make_unique<opennn::Dense>(Shape{features}, Shape{features}, "Identity");
    dense->set_use_bias(false);
    network.add_layer(std::move(dense));
    network.compile();

    // Identity weights pass the BF16 input through exactly.
    VectorR parameters = VectorR::Zero(network.get_parameters_buffer_size());
    for (Index j = 0; j < features; ++j)
        parameters(j * features + j) = 1.0f;
    network.set_parameters(parameters);

    const std::array<float, 8> years = {2015.0f, 2016.5f, 2017.0f, 2019.0f, 2021.0f, 2023.0f, 2027.25f, 2029.5f};
    MatrixR raw(rows, features);
    for (Index i = 0; i < rows; ++i)
        for (Index j = 0; j < features; ++j)
            raw(i, j) = years[size_t((i + j) % 8)];

    MatrixR scaled(rows, features);
    TensorView scaled_view(scaled.data(), {rows, features});
    static_cast<const Scaling*>(network.get_layer(0).get())->apply(TensorView(raw.data(), {rows, features}),
                                                                   scaled_view);

    const MatrixR inferred = network.calculate_outputs(raw);

    ForwardPropagation training(rows, &network, ForwardPropagationMode::Training, {}, true);
    network.forward_propagate({TensorView(scaled.data(), {rows, features})}, training,
                              ForwardPropagationMode::Training);
    const TensorView trained_view = training.get_outputs();
    MatrixR trained(rows, features);
    copy_device_to_host_float(trained_view.get_data(), trained_view.get_type(), trained_view.size(),
                              trained.data(), device::get_compute_stream());

    ASSERT_EQ(inferred.rows(), rows);
    ASSERT_EQ(inferred.cols(), features);
    for (Index i = 0; i < rows; ++i)
        for (Index j = 0; j < features; ++j)
        {
            EXPECT_NEAR(inferred(i, j), scaled(i, j), abs(scaled(i, j)) / 256.0f + 1.0e-6f) << raw(i, j);
            EXPECT_EQ(inferred(i, j), trained(i, j)) << raw(i, j);
        }
}
#endif

TEST(NetworkTest, SerializesNetworkTask)
{
    Network network;
    network.set_task(NetworkTask::TextClassification);

    Json document;
    network.to_JSON(document);
    ASSERT_TRUE(document.has("Network"));
    EXPECT_FALSE(document.has("NeuralNetwork"));

    Network loaded;
    loaded.add_layer(make_unique<opennn::Dense>(Shape{3}, Shape{2}, "Identity"));
    ASSERT_EQ(loaded.get_last_trainable_layer_index(), 0);
    loaded.from_JSON(document);

    EXPECT_EQ(loaded.get_last_trainable_layer_index(), -1);
    EXPECT_EQ(loaded.get_task(), NetworkTask::TextClassification);

    // The former root is intentionally unsupported; migrate earlier 9.0 JSON.
    const Json previous_document =
        Json::wrap("NeuralNetwork", document.at("Network"));
    EXPECT_THROW(loaded.from_JSON(previous_document), runtime_error);
}

TEST(NetworkTest, SerializesTiedWeightRelationships)
{
    Network network;

    auto embedding = make_unique<Embedding>(Shape{11, 4}, 6, "embedding");
    Layer* embedding_source = embedding.get();
    network.add_layer(std::move(embedding));

    auto output = make_unique<opennn::Dense>(Shape{4, 6}, Shape{11}, "Identity", BatchNormalization::No, "output");
    output->set_use_bias(false);
    output->set_tied_weight_source(embedding_source);
    network.add_layer(std::move(output));
    network.compile();

    Json document;
    network.to_JSON(document);

    Network restored;
    restored.from_JSON(Json::parse(document.dump()));

    ASSERT_EQ(restored.get_layers_number(), 2);
    const Layer::TiedWeight tied_weight = restored.get_layer(1)->get_tied_weight();
    EXPECT_EQ(tied_weight.source, restored.get_layer(0).get());
    EXPECT_EQ(tied_weight.spec_index, 0);
    EXPECT_EQ(tied_weight.source_spec_index, 0);

    Json restored_writer;
    restored.to_JSON(restored_writer);
    EXPECT_EQ(restored_writer.dump(), document.dump());
}

TEST(NetworkTest, SavedCustomTokenizerPreservesTiedLanguageModelPredictions)
{
    Configuration::instance().set(Device::CPU, Type::FP32);
    constexpr Index sequence_length = 4;
    constexpr Index vocabulary_size = 5;
    constexpr Index embedding_dimension = 2;
    const filesystem::path model_path = filesystem::temp_directory_path()
        / ("opennn_custom_tokenizer_" + to_string(::getpid()) + ".json");
    filesystem::path parameter_path = model_path;
    parameter_path.replace_extension(".bin");
    const ScopeExit cleanup([&]
    {
        error_code error;
        filesystem::remove(model_path, error);
        filesystem::remove(parameter_path, error);
    });

    Network original;
    original.set_task(NetworkTask::LanguageModeling);
    auto tokenizer = make_unique<Tokenizer>(Shape{sequence_length});
    auto word_level = make_unique<WordLevelTokenizer>(vector<string>{"[PAD]", "[UNK]"});
    word_level->set_vocabulary({"[PAD]", "[UNK]", "alpha", "beta", "gamma"});
    original.add_layer(std::move(tokenizer));
    original.set_tokenizer(std::move(word_level));
    auto embedding = make_unique<Embedding>(Shape{vocabulary_size, sequence_length}, embedding_dimension);
    embedding->set_learned_positional(true);
    Layer* const tied_source = embedding.get();
    original.add_layer(std::move(embedding));
    auto projection = make_unique<opennn::Dense>(Shape{sequence_length, embedding_dimension},
        Shape{vocabulary_size}, "Identity");
    projection->set_use_bias(false);
    projection->set_tied_weight_source(tied_source);
    original.add_layer(std::move(projection));
    original.compile();

    auto& embedding_parameters = original.get_layer(1)->get_parameter_views();
    ASSERT_EQ(embedding_parameters.size(), 2);
    embedding_parameters[0].as_matrix() << 0.0f, 0.0f, 0.25f, 0.5f, 1.0f, 0.0f,
                                          0.0f, 1.0f, 1.0f, 1.0f;
    embedding_parameters[1].as_matrix() << 0.125f, 0.25f, 0.375f, 0.5f,
                                          0.625f, 0.75f, 0.875f, 1.0f;
    const VectorR saved_parameters = original.get_parameters_map();
    original.set_parameters(saved_parameters);

    const auto encode_prompts = [=](const Network& network)
    {
        const TextTokenizer* tokenizer = network.get_tokenizer();
        throw_if(!tokenizer, "The restored network lost its tokenizer.");
        MatrixR inputs = MatrixR::Zero(2, sequence_length);
        const vector<string> prompts = {"alpha beta", "unknown gamma"};
        for (size_t sample = 0; sample < prompts.size(); ++sample)
        {
            const auto ids = tokenizer->encode_sequence(prompts[sample], sequence_length);
            for (size_t position = 0; position < ids.size(); ++position)
                inputs(Index(sample), Index(position)) = float(ids[position]);
        }
        return inputs;
    };
    const MatrixR original_inputs = encode_prompts(original);
    MatrixR expected_inputs(2, sequence_length);
    expected_inputs << 2.0f, 3.0f, 0.0f, 0.0f, 1.0f, 4.0f, 0.0f, 0.0f;
    ASSERT_TRUE(original_inputs.isApprox(expected_inputs, 0.0f));
    const MatrixR expected_outputs = original.calculate_outputs(original_inputs);
    ASSERT_EQ(expected_outputs.cols(), sequence_length * vocabulary_size);
    EXPECT_FLOAT_EQ(expected_outputs(0, 2), 1.125f);
    EXPECT_FLOAT_EQ(expected_outputs(0, vocabulary_size + 3), 1.5f);
    EXPECT_FLOAT_EQ(expected_outputs(1, vocabulary_size + 4), 2.875f);
    EXPECT_TRUE(expected_outputs.rightCols(2 * vocabulary_size).isZero());
    Tensor<string, 1> documents(2);
    documents(0) = "alpha beta";
    documents(1) = "unknown gamma";
    EXPECT_TRUE(original.calculate_text_outputs(documents).isApprox(expected_outputs, 1.0e-6f));

    original.save(model_path);
    // The reload must get the saved weights, not a live alias to the original.
    original.set_parameters(VectorR::Zero(saved_parameters.size()));
    Network restored;
    restored.load(model_path);
    ASSERT_EQ(restored.get_layers_number(), 3);
    EXPECT_EQ(restored.get_task(), NetworkTask::LanguageModeling);
    EXPECT_EQ(restored.get_layer(2)->get_tied_weight().source, restored.get_layer(1).get());
    EXPECT_TRUE(restored.get_parameters_map().isApprox(saved_parameters, 0.0f));
    const auto* restored_embedding = dynamic_cast<const Embedding*>(restored.get_layer(1).get());
    ASSERT_NE(restored_embedding, nullptr);
    EXPECT_TRUE(restored_embedding->get_learned_positional());

    const MatrixR restored_inputs = encode_prompts(restored);
    EXPECT_TRUE(restored_inputs.isApprox(expected_inputs, 0.0f));
    const MatrixR actual_outputs = restored.calculate_text_outputs(documents);
    ASSERT_EQ(actual_outputs.rows(), expected_outputs.rows());
    ASSERT_EQ(actual_outputs.cols(), expected_outputs.cols());
    EXPECT_TRUE(actual_outputs.isApprox(expected_outputs, 1.0e-6f));
}

TEST(NetworkTest, CompleteSaveLoadPreservesModelOwnedState)
{
    const filesystem::path directory = filesystem::temp_directory_path();
    const filesystem::path model_path = directory / "opennn_complete_persistence_test.json";
    filesystem::path parameters_path = model_path;
    parameters_path.replace_extension(".bin");
    const filesystem::path states_path = directory / "opennn_complete_persistence_test.states.bin";

    error_code error;
    filesystem::remove(model_path, error);
    filesystem::remove(parameters_path, error);
    filesystem::remove(states_path, error);

    Network network;
    network.set_task(NetworkTask::Classification);
    network.set_training_activation_recomputation(true);

    auto scaling = make_unique<Scaling>(Shape{3});
    scaling->set_descriptives({
        Descriptives(-3.14159274f, 7.12345695f, 0.123456791f, 1.23456788f),
        Descriptives(-2.71828175f, 9.87654305f, -0.987654328f, 2.34567881f),
        Descriptives(-1.41421354f, 6.78901243f, 0.333333343f, 3.45678902f)
    });
    scaling->set_scalers({"MeanStandardDeviation", "MinimumMaximum", "StandardDeviation"});
    network.add_layer(std::move(scaling));

    auto dense = make_unique<opennn::Dense>(Shape{3}, Shape{2}, "ReLU", BatchNormalization::Yes, "output");
    dense->set_momentum(0.234567895f);
    network.add_layer(std::move(dense));

    Variable count("count", "Decoder", VariableType::Integer, "Logarithm");
    Variable category("category", "Input", VariableType::Categorical, "None", {"red", "green"});
    Variable target("scores", "InputTarget", VariableType::Numeric, "StandardDeviation");
    target.features = 2;
    network.set_input_variables({count, category});
    network.set_output_variables({target});

    network.compile();

    VectorR parameters(network.get_parameters_buffer_size());
    for (Index i = 0; i < parameters.size(); ++i)
        parameters(i) = 0.013579246f * float(i + 1) - 0.246813580f;
    network.set_parameters(parameters);

    VectorR states = VectorR::Zero(network.get_states_buffer_size());
    ASSERT_GT(states.size(), get_aligned_size(2) + 1);
    states(0) = 0.123456791f;
    states(1) = -0.987654328f;
    states(get_aligned_size(2)) = 1.23456788f;
    states(get_aligned_size(2) + 1) = 2.34567881f;
    network.set_states(states);

    MatrixR inputs(2, 3);
    inputs << -1.25f, 0.5f, 2.75f,
               3.5f, -0.75f, 1.125f;
    const MatrixR expected_outputs = network.calculate_outputs(inputs);

    network.save(model_path);
    network.save_states_binary(states_path);

    ASSERT_TRUE(filesystem::exists(model_path));
    ASSERT_GT(filesystem::file_size(parameters_path),
              uintmax_t(parameters.size() * Index(sizeof(float))));
    ASSERT_GT(filesystem::file_size(states_path),
              uintmax_t(states.size() * Index(sizeof(float))));

    const Json saved_document = Json::load(model_path);
    const Json* saved_root = get_json_root(saved_document, "Network");
    ASSERT_NE(saved_root, nullptr);
    EXPECT_TRUE(read_json_bool(saved_root, "TrainingActivationRecomputation"));
    EXPECT_FALSE(saved_root->has("Device"));
    EXPECT_FALSE(saved_root->has("TrainingType"));

    Network restored;
    restored.load(model_path);

    EXPECT_EQ(restored.get_task(), NetworkTask::Classification);
    EXPECT_TRUE(restored.get_training_activation_recomputation());
    EXPECT_EQ(restored.get_device(), Device::CPU);
    EXPECT_EQ(restored.get_training_type(), Type::FP32);

    ASSERT_EQ(restored.get_input_variables().size(), 2);
    const Variable& restored_count = restored.get_input_variables()[0];
    EXPECT_EQ(restored_count.name, "count");
    EXPECT_EQ(restored_count.role, VariableRole::Decoder);
    EXPECT_EQ(restored_count.type, VariableType::Integer);
    EXPECT_EQ(restored_count.scaler, ScalerMethod::Logarithm);

    const Variable& restored_category = restored.get_input_variables()[1];
    EXPECT_EQ(restored_category.role, VariableRole::Input);
    EXPECT_EQ(restored_category.type, VariableType::Categorical);
    EXPECT_EQ(restored_category.scaler, ScalerMethod::None);
    EXPECT_EQ(restored_category.categories, vector<string>({"red", "green"}));

    ASSERT_EQ(restored.get_output_variables().size(), 1);
    const Variable& restored_target = restored.get_output_variables()[0];
    EXPECT_EQ(restored_target.role, VariableRole::InputTarget);
    EXPECT_EQ(restored_target.type, VariableType::Numeric);
    EXPECT_EQ(restored_target.scaler, ScalerMethod::StandardDeviation);
    EXPECT_EQ(restored_target.features, 2);

    ASSERT_EQ(restored.get_parameters_buffer_size(), parameters.size());
    ASSERT_EQ(restored.get_states_buffer_size(), states.size());
    for (Index i = 0; i < parameters.size(); ++i)
        EXPECT_FLOAT_EQ(restored.get_parameters_data()[i], parameters(i));
    for (Index i = 0; i < states.size(); ++i)
        EXPECT_FLOAT_EQ(restored.get_states_data()[i], states(i));

    Json original_writer;
    Json restored_writer;
    network.to_JSON(original_writer);
    restored.to_JSON(restored_writer);
    EXPECT_EQ(restored_writer.dump(), original_writer.dump());

    const MatrixR actual_outputs = restored.calculate_outputs(inputs);
    ASSERT_EQ(actual_outputs.rows(), expected_outputs.rows());
    ASSERT_EQ(actual_outputs.cols(), expected_outputs.cols());
    for (Index i = 0; i < actual_outputs.size(); ++i)
        EXPECT_FLOAT_EQ(actual_outputs(i), expected_outputs(i));

    restored.set_states(VectorR::Zero(states.size()));
    restored.load_states_binary(states_path);
    for (Index i = 0; i < states.size(); ++i)
        EXPECT_FLOAT_EQ(restored.get_states_data()[i], states(i));

    EXPECT_THROW(network.save(directory), runtime_error);

    filesystem::remove(model_path, error);
    filesystem::remove(parameters_path, error);
    filesystem::remove(states_path, error);
}

TEST(NetworkTest, ModelLoadRejectsMissingWeightsAndPreservesExistingNetwork)
{
    Configuration::instance().set(Device::CPU, Type::FP32);
    const filesystem::path path = filesystem::temp_directory_path()
                                / "opennn_missing_model_weights_test.json";
    filesystem::path binary_path = path;
    binary_path.replace_extension(".bin");

    Network network;
    network.add_layer(make_unique<opennn::Dense>(Shape{1}, Shape{1}, "Identity"));
    network.compile();
    network.set_parameters(VectorR::Ones(network.get_parameters_buffer_size()));
    const MatrixR inputs = MatrixR::Ones(1, 1);
    ASSERT_FLOAT_EQ(network.calculate_outputs(inputs)(0, 0), 2.0f);

    network.save(path);
    ASSERT_TRUE(filesystem::remove(binary_path));
    const float* parameter_storage = network.get_parameters_data();

    try
    {
        network.load(path);
        FAIL() << "A complete model must not load without its weights.";
    }
    catch (const runtime_error& error)
    {
        EXPECT_NE(string(error.what()).find("missing parameter file"), string::npos);
        EXPECT_NE(string(error.what()).find(binary_path.string()), string::npos);
    }
    EXPECT_EQ(network.get_parameters_data(), parameter_storage);
    EXPECT_FLOAT_EQ(network.calculate_outputs(inputs)(0, 0), 2.0f);
    EXPECT_THROW(Network{path}, runtime_error);

    // Architecture-only loading remains an explicit operation on a new network.
    Network architecture;
    architecture.from_JSON(Json::load(path));
    EXPECT_EQ(architecture.get_layers_number(), 1);
    EXPECT_EQ(architecture.get_input_shape(), Shape({1}));
    EXPECT_EQ(architecture.get_output_shape(), Shape({1}));

    // An empty legacy Parameters element is not a replacement for the binary.
    Json document = Json::load(path);
    document["Network"]["Parameters"]["Values"] = Json("");
    document.save(path);
    EXPECT_THROW(network.load(path), runtime_error);
    EXPECT_EQ(network.get_parameters_data(), parameter_storage);
    EXPECT_FLOAT_EQ(network.calculate_outputs(inputs)(0, 0), 2.0f);

    filesystem::remove(path);
}

TEST(NetworkTest, ModelLoadRetainsEmbeddedJsonWeights)
{
    Configuration::instance().set(Device::CPU, Type::FP32);
    const filesystem::path path = filesystem::temp_directory_path()
                                / "opennn_embedded_model_weights_test.json";
    filesystem::path binary_path = path;
    binary_path.replace_extension(".bin");

    Network original;
    original.add_layer(make_unique<opennn::Dense>(Shape{1}, Shape{1}, "Identity"));
    original.compile();
    original.set_parameters(VectorR::Ones(original.get_parameters_buffer_size()));
    original.save(path);
    ASSERT_TRUE(filesystem::remove(binary_path));

    string values;
    for (Index i = 0; i < original.get_parameters_buffer_size(); ++i)
        values += "1 ";
    Json document = Json::load(path);
    document["Network"]["Parameters"]["Values"] = Json(values);
    document.save(path);

    Network restored(path);
    EXPECT_EQ(restored.get_parameters_buffer_size(), original.get_parameters_buffer_size());
    EXPECT_FLOAT_EQ(restored.calculate_outputs(MatrixR::Ones(1, 1))(0, 0), 2.0f);
    filesystem::remove(path);
}

namespace
{

void validate_embedded_parameter_counts(Device device)
{
    Configuration::instance().set(device, Type::FP32);
    const filesystem::path path = filesystem::temp_directory_path()
        / (device == Device::CPU ? "opennn_parameter_count_cpu.json"
                                 : "opennn_parameter_count_cuda.json");
    filesystem::path binary_path = path;
    binary_path.replace_extension(".bin");
    filesystem::remove(binary_path);

    Network original;
    original.add_layer(make_unique<opennn::Dense>(Shape{1}, Shape{1}, "Identity"));
    original.compile();
    const Index expected_count = original.get_parameters_buffer_size();
    ASSERT_GT(expected_count, 1);
    save_json_file(path, original);
    Json document = Json::load(path);

    for (const Index count : {expected_count - 1, expected_count + 1, Index(0)})
    {
        SCOPED_TRACE(count);
        string values = " \t\r\n";
        for (Index i = 0; i < count; ++i) values += "1 ";
        document["Network"]["Parameters"]["Values"] = Json(values);

        Network direct;
        try
        {
            direct.from_JSON(document);
            ADD_FAILURE() << "Wrong embedded parameter count was accepted: " << count;
        }
        catch (const runtime_error& error)
        {
            EXPECT_NE(string(error.what()).find(
                format("got {}, expected {}", count, expected_count)), string::npos);
        }
        // Rejection must happen before even a prefix of the supplied ones is applied.
        ASSERT_EQ(direct.get_parameters_buffer_size(), expected_count);
        EXPECT_EQ(direct.get_device(), device);
        direct.copy_parameters_host();
        for (Index i = 0; i < expected_count; ++i)
            EXPECT_FLOAT_EQ(direct.get_parameters_data()[i], 0.0f);

        document.save(path);
        Network loaded;
        EXPECT_THROW(loaded.load(path), runtime_error);
    }

    string values;
    for (Index i = 0; i < expected_count; ++i) values += "1 ";
    document["Network"]["Parameters"]["Values"] = Json(values);
    const MatrixR inputs = MatrixR::Ones(1, 1);
    Network direct;
    direct.from_JSON(document);
    EXPECT_EQ(direct.get_device(), device);
    EXPECT_FLOAT_EQ(direct.calculate_outputs(inputs)(0, 0), 2.0f);
    document.save(path);
    Network loaded(path);
    EXPECT_EQ(loaded.get_device(), device);
    EXPECT_FLOAT_EQ(loaded.calculate_outputs(inputs)(0, 0), 2.0f);
    filesystem::remove(path);
}

}

TEST(NetworkTest, EmbeddedParameterCountsAreExact)
{
    validate_embedded_parameter_counts(Device::CPU);
}

namespace
{

void validate_finite_embedded_parameters(Device device)
{
    Configuration::instance().set(device, Type::FP32);
    const filesystem::path path = filesystem::temp_directory_path()
        / (device == Device::CPU ? "opennn_finite_parameters_cpu.json"
                                 : "opennn_finite_parameters_cuda.json");
    filesystem::path binary_path = path;
    binary_path.replace_extension(".bin");
    filesystem::remove(binary_path);

    Network original;
    original.add_layer(make_unique<opennn::Dense>(Shape{1}, Shape{1}, "Identity"));
    original.compile();
    const Index count = original.get_parameters_buffer_size();
    ASSERT_GT(count, 1);
    save_json_file(path, original);
    Json document = Json::load(path);

    for (const string token : {"nan", "inf", "-inf"})
    for (const Index invalid_index : {Index(0), count - 1})
    {
        SCOPED_TRACE(token);
        SCOPED_TRACE(invalid_index);
        string values;
        for (Index i = 0; i < count; ++i)
            values += (i == invalid_index ? token : "1") + " ";
        document["Network"]["Parameters"]["Values"] = Json(values);
        document.save(path);

        for (const bool from_file : {false, true})
        {
            SCOPED_TRACE(from_file);
            Network loaded;
            try
            {
                if (from_file) loaded.load(path);
                else loaded.from_JSON(document);
                ADD_FAILURE() << "Non-finite embedded parameter was accepted";
            }
            catch (const runtime_error& error)
            {
                EXPECT_NE(string(error.what()).find(
                    format("non-finite embedded parameter at index {}", invalid_index)), string::npos);
            }
            ASSERT_EQ(loaded.get_parameters_buffer_size(), count);
            EXPECT_EQ(loaded.get_device(), device);
            loaded.copy_parameters_host();
            // Even a non-finite last entry must be rejected before copying a prefix.
            for (Index i = 0; i < count; ++i)
                EXPECT_FLOAT_EQ(loaded.get_parameters_data()[i], 0.0f);
        }
    }

    // Extreme finite values remain valid weights, as do signed zero and tiny values.
    for (const auto& [token, expected] : vector<pair<string, float>>{
             {"-0", -0.0f},
             {"1.17549435e-38", numeric_limits<float>::min()},
             {"3.402823466e+38", numeric_limits<float>::max()},
             {"-3.402823466e+38", numeric_limits<float>::lowest()}})
    {
        SCOPED_TRACE(token);
        string values = token + " ";
        for (Index i = 1; i < count; ++i) values += "0 ";
        document["Network"]["Parameters"]["Values"] = Json(values);
        document.save(path);
        for (const bool from_file : {false, true})
        {
            Network loaded;
            if (from_file) loaded.load(path);
            else loaded.from_JSON(document);
            loaded.copy_parameters_host();
            EXPECT_FLOAT_EQ(loaded.get_parameters_data()[0], expected);
        }
    }
    filesystem::remove(path);
}

}

TEST(NetworkTest, EmbeddedParametersMustBeFinite)
{
    validate_finite_embedded_parameters(Device::CPU);
}

#ifdef OPENNN_HAS_CUDA
TEST(NetworkTest, EmbeddedParametersMustBeFiniteOnCuda)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    validate_finite_embedded_parameters(Device::CUDA);
}

TEST(NetworkTest, EmbeddedParameterCountsAreExactOnCuda)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    validate_embedded_parameter_counts(Device::CUDA);
}
#endif

TEST(NetworkTest, ModelSaveCommitsOrRecoversJsonAndParametersTogether)
{
    const filesystem::path directory = filesystem::temp_directory_path();
    const filesystem::path model_path = directory / "opennn_atomic_model_save_test.json";
    const filesystem::path candidate_path =
        directory / "opennn_atomic_model_save_candidate.json";
    filesystem::path parameter_path = model_path;
    parameter_path.replace_extension(".bin");
    filesystem::path candidate_parameter_path = candidate_path;
    candidate_parameter_path.replace_extension(".bin");

    const auto suffixed = [](filesystem::path path, string_view suffix)
    {
        path += suffix;
        return path;
    };
    const filesystem::path model_backup = suffixed(model_path, ".bak");
    const filesystem::path parameter_backup = suffixed(parameter_path, ".bak");
    const filesystem::path marker_path = suffixed(model_path, ".save-transaction");

    const vector<filesystem::path> artifacts = {
        model_path,
        parameter_path,
        suffixed(model_path, ".tmp"),
        suffixed(parameter_path, ".tmp"),
        model_backup,
        parameter_backup,
        marker_path,
        suffixed(marker_path, ".tmp"),
        candidate_path,
        candidate_parameter_path,
        suffixed(candidate_path, ".tmp"),
        suffixed(candidate_parameter_path, ".tmp"),
        suffixed(candidate_path, ".bak"),
        suffixed(candidate_parameter_path, ".bak"),
        suffixed(candidate_path, ".save-transaction"),
        suffixed(suffixed(candidate_path, ".save-transaction"), ".tmp")
    };

    error_code error;
    for (const filesystem::path& path : artifacts) filesystem::remove(path, error);

    Network original;
    original.set_task(NetworkTask::Classification);
    original.add_layer(make_unique<opennn::Dense>(Shape{2}, Shape{3}, "Identity"));
    original.compile();
    const VectorR original_parameters =
        VectorR::LinSpaced(original.get_parameters_buffer_size(), -0.75f, 0.25f);
    original.set_parameters(original_parameters);

    Network replacement;
    replacement.set_task(NetworkTask::Forecasting);
    replacement.add_layer(make_unique<opennn::Dense>(Shape{2}, Shape{3}, "Identity"));
    replacement.compile();
    const VectorR replacement_parameters =
        VectorR::LinSpaced(replacement.get_parameters_buffer_size(), 1.25f, 2.25f);
    replacement.set_parameters(replacement_parameters);

    original.save(model_path);
    replacement.save(model_path);

    Network committed;
    committed.load(model_path);
    EXPECT_EQ(committed.get_task(), NetworkTask::Forecasting);
    for (Index i = 0; i < replacement_parameters.size(); ++i)
        EXPECT_FLOAT_EQ(committed.get_parameters_data()[i], replacement_parameters(i));
    EXPECT_FALSE(filesystem::exists(suffixed(model_path, ".tmp")));
    EXPECT_FALSE(filesystem::exists(suffixed(parameter_path, ".tmp")));
    EXPECT_FALSE(filesystem::exists(model_backup));
    EXPECT_FALSE(filesystem::exists(parameter_backup));
    EXPECT_FALSE(filesystem::exists(marker_path));

    original.save(model_path);
    replacement.save(candidate_path);

    // Simulate interruption after both replacements but before the marker is
    // removed. The next load must roll the pair back to the old generation.
    filesystem::rename(model_path, model_backup);
    filesystem::rename(parameter_path, parameter_backup);
    filesystem::rename(candidate_path, model_path);
    filesystem::rename(candidate_parameter_path, parameter_path);
    ofstream marker(marker_path, ios::trunc);
    ASSERT_TRUE(marker.is_open());
    marker << "OPENNN_SAVE_TRANSACTION_V1\n1 1\n";
    marker.close();
    ASSERT_TRUE(marker.good());

    Network recovered;
    recovered.load(model_path);
    EXPECT_EQ(recovered.get_task(), NetworkTask::Classification);
    for (Index i = 0; i < original_parameters.size(); ++i)
        EXPECT_FLOAT_EQ(recovered.get_parameters_data()[i], original_parameters(i));

    EXPECT_FALSE(filesystem::exists(suffixed(model_path, ".tmp")));
    EXPECT_FALSE(filesystem::exists(suffixed(parameter_path, ".tmp")));
    EXPECT_FALSE(filesystem::exists(model_backup));
    EXPECT_FALSE(filesystem::exists(parameter_backup));
    EXPECT_FALSE(filesystem::exists(marker_path));

    for (const filesystem::path& path : artifacts) filesystem::remove(path, error);
}

TEST(NetworkTest, ParameterSnapshotsValidateVersionIntegrityAndLayout)
{
    validate_snapshot_format(SnapshotKind::Parameters,
                             "opennn_parameter_format_test",
                             0.017f, -0.31f, 42.0f);
}

TEST(NetworkTest, StateSnapshotsValidateVersionIntegrityAndLayout)
{
    validate_snapshot_format(SnapshotKind::States,
                             "opennn_state_format_test",
                             0.021f, 0.19f, 23.0f);
}

#ifdef OPENNN_HAS_CUDA
TEST(NetworkTest, VersionedParameterSnapshotRoundTripsCudaStorage)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    Configuration::instance().set(Device::CUDA, Type::FP32);
    validate_cuda_snapshot_roundtrip(
        SnapshotKind::Parameters, "opennn_parameter_format_cuda.bin",
        0.029f, -0.43f, 17.0f);
}

TEST(NetworkTest, VersionedStateSnapshotRoundTripsCudaStorage)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    Configuration::instance().set(Device::CUDA, Type::FP32);
    validate_cuda_snapshot_roundtrip(
        SnapshotKind::States, "opennn_state_format_cuda.bin",
        0.031f, 0.27f, 29.0f);
}
#endif

TEST(NetworkTest, ApproximationConstructor)
{
    ApproximationNetwork network({ 1 }, { 4 }, { 2 });

    EXPECT_EQ(network.get_layers_number(), 5);
    EXPECT_EQ(network.get_layer(0)->get_name(), "Scaling");
    EXPECT_EQ(network.get_layer(1)->get_name(), "Dense");
    EXPECT_EQ(network.get_layer(2)->get_name(), "Dense");
    EXPECT_EQ(network.get_layer(3)->get_name(), "Unscaling");
    EXPECT_EQ(network.get_layer(4)->get_name(), "Clamping");
    EXPECT_EQ(network.get_task(), NetworkTask::Approximation);
}

TEST(NetworkTest, ClassificationConstructor)
{
    ClassificationNetwork network({ 1 }, { 4 }, { 2 });

    EXPECT_EQ(network.get_layers_number(), 3);
    EXPECT_EQ(network.get_layer(0)->get_name(), "Scaling");
    EXPECT_EQ(network.get_layer(1)->get_name(), "Dense");
    EXPECT_EQ(network.get_layer(2)->get_name(), "Dense");
    EXPECT_EQ(network.get_task(), NetworkTask::Classification);
}

TEST(NetworkTest, AproximationConstructor)
{
    ApproximationNetwork network({ 1 }, { 4 }, { 2 });

    EXPECT_EQ(network.get_layers_number(), 5);
    EXPECT_EQ(network.get_layer(0)->get_name(), "Scaling");
    EXPECT_EQ(network.get_layer(1)->get_name(), "Dense");
    EXPECT_EQ(network.get_layer(2)->get_name(), "Dense");
    EXPECT_EQ(network.get_layer(3)->get_name(), "Unscaling");
    EXPECT_EQ(network.get_layer(4)->get_name(), "Clamping");
}

TEST(NetworkTest, ForecastingConstructor)
{
    ForecastingNetwork network({ 1,1 }, { 4 }, { 2 });

    EXPECT_EQ(network.get_layers_number(), 5);
    EXPECT_EQ(network.get_layer(0)->get_name(), "Scaling");
    EXPECT_EQ(network.get_layer(1)->get_name(), "Recurrent");
    EXPECT_EQ(network.get_layer(2)->get_name(), "Dense");
    EXPECT_EQ(network.get_layer(3)->get_name(), "Unscaling");
    EXPECT_EQ(network.get_layer(4)->get_name(), "Clamping");
    EXPECT_EQ(network.get_task(), NetworkTask::Forecasting);
}

TEST(NetworkTest, ForecastingLstmCellConstructor)
{
    ForecastingNetwork network({4, 2}, {6, 3}, {1}, ForecastingNetwork::Cell::LSTM);

    ASSERT_EQ(network.get_layers_number(), 6);
    EXPECT_EQ(network.get_task(), NetworkTask::Forecasting);
    EXPECT_EQ(network.get_layer(1)->get_name(), "LSTM");
    EXPECT_EQ(network.get_layer(1)->get_label(), "lstm_layer_1");
    EXPECT_EQ(network.get_layer(1)->get_output_shape(), Shape({4, 6}));
    EXPECT_EQ(network.get_layer(2)->get_name(), "LSTM");
    EXPECT_EQ(network.get_layer(2)->get_label(), "lstm_layer");
    EXPECT_EQ(network.get_layer(2)->get_output_shape(), Shape({3}));
}

TEST(NetworkTest, AnomalyDetectionSymmetricEncoderConstructor)
{
    Autoencoder network({140}, {32, 16, 8}, "ReLU", "Sigmoid");

    ASSERT_EQ(network.get_layers_number(), 8);
    EXPECT_EQ(network.get_input_shape(), Shape({140}));
    EXPECT_EQ(network.get_output_shape(), Shape({140}));

    const vector<Shape> expected_shapes = {
        {140}, {32}, {16}, {8}, {16}, {32}, {140}, {140}
    };

    for (Index i = 0; i < network.get_layers_number(); ++i)
        EXPECT_EQ(network.get_layer(i)->get_output_shape(), expected_shapes[size_t(i)]);

    EXPECT_EQ(network.get_layer(1)->get_name(), "Dense");
    EXPECT_EQ(network.get_layer(3)->get_label(), "bottleneck_layer");

    for (Index i = 1; i <= 5; ++i)
    {
        const opennn::Dense* dense =
            dynamic_cast<const opennn::Dense*>(network.get_layer(i).get());
        ASSERT_NE(dense, nullptr);
        EXPECT_EQ(dense->get_activation_function(), ActivationFunction::ReLU);
        EXPECT_TRUE(dense->get_use_bias());
    }

    const opennn::Dense* output =
        dynamic_cast<const opennn::Dense*>(network.get_layer(6).get());
    ASSERT_NE(output, nullptr);
    EXPECT_EQ(output->get_activation_function(), ActivationFunction::Sigmoid);
    EXPECT_TRUE(output->get_use_bias());
}

TEST(NetworkTest, AnomalyDetectionSymmetricEncoderRejectsEmptyEncoder)
{
    EXPECT_THROW(Autoencoder({140}, {}, "ReLU", "Sigmoid"), runtime_error);
}

TEST(NetworkTest, ImageClassificationConstructor)
{
    const Index height = 3;
    const Index width = 3;
    const Index channels = 1;

    const Index complexity = 1;

    const Index outputs_number = 1;

    ImageClassificationNetwork network({height, width, channels}, { complexity }, { outputs_number });

    EXPECT_EQ(network.get_layers_number(), 6);
    EXPECT_EQ(network.get_layer(0)->get_name(), "Scaling");
    EXPECT_EQ(network.get_layer(1)->get_name(), "Convolutional");
    EXPECT_EQ(network.get_layer(2)->get_name(), "Pooling");
    EXPECT_EQ(network.get_layer(3)->get_name(), "Flatten");
    EXPECT_EQ(network.get_layer(4)->get_name(), "Dense");
    EXPECT_EQ(network.get_layer(4)->get_label(), "dense_2d_layer_1");
    EXPECT_EQ(network.get_layer(5)->get_name(), "Dense");
    EXPECT_EQ(network.get_layer(5)->get_label(), "classification_layer");
    EXPECT_EQ(network.get_task(), NetworkTask::ImageClassification);
}

TEST(NetworkTest, ResNet50Constructor)
{
    ResNet network(ResNet::Depth::D50);

    EXPECT_EQ(network.get_task(), NetworkTask::ImageClassification);
    EXPECT_EQ(network.get_input_shape(), Shape({224, 224, 3}));
    EXPECT_EQ(network.get_output_shape(), Shape({1000}));

    // Scaling, stem convolution and pooling, 16 bottleneck blocks of three
    // convolutions, one projection skip per stage, average pool, flatten and
    // classifier.
    EXPECT_EQ(network.get_layers_number(), 58);

    // The trainable parameter count of torchvision.models.resnet50.
    EXPECT_EQ(network.get_parameters_number(), 25557032);

    EXPECT_EQ(network.get_layer("stem_conv")->get_output_shape(), Shape({112, 112, 64}));
    EXPECT_EQ(network.get_layer("stem_pool")->get_output_shape(), Shape({56, 56, 64}));
    EXPECT_EQ(network.get_layer("s0b2_conv3")->get_output_shape(), Shape({56, 56, 256}));
    EXPECT_EQ(network.get_layer("s1b3_conv3")->get_output_shape(), Shape({28, 28, 512}));
    EXPECT_EQ(network.get_layer("s2b5_conv3")->get_output_shape(), Shape({14, 14, 1024}));
    EXPECT_EQ(network.get_layer("s3b2_conv3")->get_output_shape(), Shape({7, 7, 2048}));
    EXPECT_EQ(network.get_layer("global_avg_pool")->get_output_shape(), Shape({1, 1, 2048}));

    // v1.5: a downsampling block strides its 3x3 convolution, not the 1x1
    // reduction before it.
    for (const string prefix : {"s1b0", "s2b0", "s3b0"})
    {
        const auto* reduction =
            dynamic_cast<const Convolutional*>(network.get_layer(prefix + "_conv1").get());
        const auto* spatial =
            dynamic_cast<const Convolutional*>(network.get_layer(prefix + "_conv2").get());

        ASSERT_NE(reduction, nullptr);
        ASSERT_NE(spatial, nullptr);
        EXPECT_EQ(reduction->get_kernel_height(), 1);
        EXPECT_EQ(reduction->get_row_stride(), 1);
        EXPECT_EQ(spatial->get_kernel_height(), 3);
        EXPECT_EQ(spatial->get_row_stride(), 2);
        EXPECT_EQ(spatial->get_column_stride(), 2);
    }
}

TEST(NetworkTest, ResNet50ClassifiesOtherShapes)
{
    const Index classes_number = 10;

    ResNet network(ResNet::Depth::D50, {32, 32, 3}, {classes_number});

    EXPECT_EQ(network.get_output_shape(), Shape({classes_number}));
    EXPECT_EQ(network.get_parameters_number(), 25557032 - (1000 - classes_number) * (2048 + 1));

    Tensor4 images(2, 32, 32, 3);
    images.setRandom();

    const MatrixR outputs = network.calculate_outputs(images);

    ASSERT_EQ(outputs.rows(), 2);
    ASSERT_EQ(outputs.cols(), classes_number);
    EXPECT_TRUE(outputs.allFinite());

    for (Index i = 0; i < outputs.rows(); ++i)
        EXPECT_NEAR(outputs.row(i).sum(), 1.0f, 1.0e-4f);
}

TEST(NetworkTest, ForwardPropagate)
{
    const Index samples_number = 5;
    const Index inputs_number = 2;
    const Index outputs_number = 1;
    const Index neurons_number = 1;

    ApproximationNetwork network_aproximation({inputs_number}, {neurons_number}, {outputs_number});
    network_aproximation.set_parameters_random();

    MatrixR input_data(samples_number, inputs_number);
    input_data << 0, 0,
                  1, 1,
                  2, 2,
                  3, 3,
                  4, 4;

    MatrixR result = network_aproximation.calculate_outputs(input_data);

    EXPECT_EQ(result.rows(), samples_number);
    EXPECT_EQ(result.cols(), outputs_number);

    ClassificationNetwork network_classification({inputs_number}, {neurons_number}, {outputs_number});

    MatrixR result_classification = network_classification.calculate_outputs(input_data);

    EXPECT_EQ(result_classification.rows(), samples_number);
    EXPECT_EQ(result_classification.cols(), outputs_number);
}

TEST(NetworkTest, CalculateOutputsEmpty)
{
    Network network;

    MatrixR inputs;

    const MatrixR outputs = network.calculate_outputs(inputs);

    EXPECT_EQ(outputs.size(), 0);
}

// Fine-tuning can freeze and unfreeze layers after the range was queried.
TEST(NetworkTest, TrainableRangeFollowsFreezingAfterItHasBeenQueried)
{
    Network network;
    network.add_layer(make_unique<opennn::Dense>(Shape{4}, Shape{8}, "ReLU"));
    network.add_layer(make_unique<opennn::Dense>(Shape{8}, Shape{8}, "ReLU"));
    network.add_layer(make_unique<opennn::Dense>(Shape{8}, Shape{2}, "ReLU"));
    // Before binding the first parameters only the last layer is needed.
    ASSERT_EQ(network.get_first_trainable_layer_index(), 2);
    network.compile();

    ASSERT_EQ(network.get_layers_number(), 3);

    ASSERT_EQ(network.get_first_trainable_layer_index(), 0);
    ASSERT_EQ(network.get_last_trainable_layer_index(), 2);

    network.get_layer(Index(0))->set_is_trainable(false);
    EXPECT_EQ(network.get_first_trainable_layer_index(), 1)
        << "freezing the first layer left the trainable range where it was";

    network.get_layer(Index(2))->set_is_trainable(false);
    EXPECT_EQ(network.get_last_trainable_layer_index(), 1)
        << "freezing the last layer left the trainable range where it was";

    network.get_layer(Index(0))->set_is_trainable(true);
    EXPECT_EQ(network.get_first_trainable_layer_index(), 0)
        << "unfreezing the first layer left the trainable range where it was";

    network.get_layer(0)->set_is_trainable(false);
    network.get_layer(1)->set_is_trainable(false);
    EXPECT_EQ(network.get_trainable_range(), (pair<Index, Index>{-1, -1}));
    network.get_layer(1)->set_is_trainable(true);
    EXPECT_EQ(network.get_trainable_range(), (pair<Index, Index>{1, 1}));
}

// A small model whose outputs depend on its parameters and its batch-norm states.
static void build_small_batch_norm_model(Network& network)
{
    network.add_layer(make_unique<opennn::Dense>(Shape{3}, Shape{5}, "Tanh", BatchNormalization::Yes));
    network.add_layer(make_unique<opennn::Dense>(Shape{5}, Shape{2}, "Identity"));
    network.compile();
    network.set_parameters(VectorR::LinSpaced(network.get_parameters_buffer_size(), -0.4f, 0.6f));
    network.set_states(VectorR::LinSpaced(network.get_states_buffer_size(), 0.5f, 1.5f));
}

static MatrixR small_model_inputs()
{
    MatrixR inputs(3, 3);
    inputs << -1.0f,  0.5f,  2.0f,
               1.5f, -0.25f, 0.75f,
               0.1f,  0.2f, -0.3f;
    return inputs;
}

static void expect_steal_from_takes_the_compiled_model(Device device)
{
    Configuration::instance().set(device, Type::FP32);
    const ScopeExit restore_configuration([]
    {
        Configuration::instance().set(Device::CPU, Type::FP32);
    });

    Network source;
    build_small_batch_norm_model(source);
    const MatrixR inputs = small_model_inputs();
    const MatrixR expected = source.calculate_outputs(inputs);
    const Index parameters_size = source.get_parameters_buffer_size();
    const Index states_size = source.get_states_buffer_size();
    ASSERT_GT(states_size, 0);

    // The target held a smaller compiled model, whose storage must not survive.
    Network target;
    target.add_layer(make_unique<opennn::Dense>(Shape{3}, Shape{1}, "Identity"));
    target.compile();
    ASSERT_LT(target.get_parameters_buffer_size(), parameters_size);
    const uint64_t version = target.get_parameters_version();
    Layer& head = *source.get_layer(1);

    ASSERT_EQ(target.get_last_trainable_layer_index(), 0);
    ASSERT_EQ(source.get_last_trainable_layer_index(), 1);
    target.steal_from(source);

    EXPECT_EQ(target.get_parameters_buffer_size(), parameters_size);
    EXPECT_EQ(target.get_states_buffer_size(), states_size);
    EXPECT_EQ(target.get_device(), device);
    EXPECT_GT(target.get_parameters_version(), version);
    EXPECT_TRUE(target.calculate_outputs(inputs).isApprox(expected, 1.0e-5f));

    EXPECT_TRUE(source.is_empty());
    EXPECT_EQ(source.get_parameters_buffer_size(), 0);
    EXPECT_EQ(source.get_states_buffer_size(), 0);

    const filesystem::path path = filesystem::temp_directory_path()
                                / "opennn_steal_from_test.json";
    filesystem::path binary_path = path;
    binary_path.replace_extension(".bin");

    target.save(path);
    Network restored(path);
    EXPECT_TRUE(restored.calculate_outputs(inputs).isApprox(expected, 1.0e-5f));

    error_code error;
    filesystem::remove(path, error);
    filesystem::remove(binary_path, error);

    // A reference obtained before the transfer must invalidate the new owner.
    ASSERT_EQ(target.get_last_trainable_layer_index(), 1);
    head.set_is_trainable(false);
    EXPECT_EQ(target.get_last_trainable_layer_index(), 0);
    EXPECT_EQ(source.get_last_trainable_layer_index(), -1);
    head.set_is_trainable(true);
    EXPECT_EQ(target.get_last_trainable_layer_index(), 1);
    ASSERT_TRUE(target.calculate_outputs(inputs).isApprox(expected, 1.0e-5f));
    head.set_output_shape({3});
    EXPECT_THROW(target.calculate_outputs(inputs), runtime_error);
}

TEST(NetworkTest, StealFromTakesTheCompiledParametersAndStates)
{
    expect_steal_from_takes_the_compiled_model(Device::CPU);
}

#ifdef OPENNN_HAS_CUDA
TEST(NetworkTest, StealFromTakesTheCompiledParametersAndStatesOnCuda)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    expect_steal_from_takes_the_compiled_model(Device::CUDA);
}
#endif

// Neural Designer recompiles and reinitializes right after steal_from; that
// sequence must keep working now that steal_from takes the storage too.
TEST(NetworkTest, StealFromFollowedByCompileAndInitializeStillWorks)
{
    Configuration::instance().set(Device::CPU, Type::FP32);

    Network source;
    build_small_batch_norm_model(source);

    Network target;
    target.steal_from(source);
    target.compile();
    target.set_parameters_glorot();

    EXPECT_EQ(target.get_parameters_buffer_size(), get_aligned_size(target.get_parameter_specs()));
    EXPECT_EQ(target.get_states_buffer_size(), target.get_states_size());
    EXPECT_TRUE(target.calculate_outputs(small_model_inputs()).allFinite());
}

TEST(NetworkTest, ClearReleasesParameterAndStateStorage)
{
    Configuration::instance().set(Device::CPU, Type::FP32);

    Network network;
    build_small_batch_norm_model(network);
    ASSERT_GT(network.get_parameters_buffer_size(), 0);
    ASSERT_GT(network.get_states_buffer_size(), 0);

    network.clear();

    EXPECT_TRUE(network.is_empty());
    EXPECT_EQ(network.get_parameters_buffer_size(), 0);
    EXPECT_EQ(network.get_states_buffer_size(), 0);
}

// Before compile() the parameter buffer is empty, so the size check must come
// from the layers: a short vector would leave their views past its end.
TEST(NetworkTest, SetParametersChecksTheSizeBeforeCompile)
{
    Network network;
    network.add_layer(make_unique<opennn::Dense>(Shape{4}, Shape{2}, "Identity"));
    ASSERT_EQ(network.get_last_trainable_layer_index(), 0);
    network.add_layer(make_unique<opennn::Dense>(Shape{2}, Shape{1}, "Identity"));
    ASSERT_EQ(network.get_first_trainable_layer_index(), 1);
    const Index required = get_aligned_size(network.get_parameter_specs());

    EXPECT_THROW(network.set_parameters(VectorR::Ones(3)), runtime_error);
    EXPECT_EQ(network.get_parameters_buffer_size(), 0);

    network.set_parameters(VectorR::Ones(required));
    EXPECT_EQ(network.get_parameters_buffer_size(), required);
    EXPECT_EQ(network.get_first_trainable_layer_index(), 0);
}

TEST(NetworkTest, CalculateOutputsIntoStorageReusesIt)
{
    Configuration::instance().set(Device::CPU, Type::FP32);

    Network network;
    build_small_batch_norm_model(network);
    const MatrixR inputs = small_model_inputs();
    const MatrixR expected = network.calculate_outputs(inputs);

    MatrixR outputs;
    network.calculate_outputs(inputs, outputs);
    const float* storage = outputs.data();
    network.calculate_outputs(inputs, outputs);

    EXPECT_EQ(outputs.data(), storage);
    EXPECT_TRUE(outputs.isApprox(expected, 1.0e-6f));
}

static void expect_kept_forward_propagation_matches(Device device)
{
    Configuration::instance().set(device, Type::FP32);
    const ScopeExit restore_configuration([]
    {
        Configuration::instance().set(Device::CPU, Type::FP32);
    });

    Network network;
    build_small_batch_norm_model(network);
    const MatrixR inputs = small_model_inputs();
    const MatrixR expected = network.calculate_outputs(inputs);

    ForwardPropagation forward_propagation(inputs.rows(), &network,
                                           ForwardPropagationMode::Inference);
    const vector<TensorView> views = {TensorView(const_cast<float*>(inputs.data()),
                                                 {inputs.rows(), inputs.cols()}, Type::FP32)};

    MatrixR outputs;
    network.calculate_outputs(views, forward_propagation, outputs);
    const float* storage = outputs.data();
    network.calculate_outputs(views, forward_propagation, outputs);

    EXPECT_EQ(outputs.data(), storage);
    EXPECT_TRUE(outputs.isApprox(expected, 1.0e-5f));
}

TEST(NetworkTest, CalculateOutputsOnAKeptForwardPropagationMatches)
{
    expect_kept_forward_propagation_matches(Device::CPU);
}

#ifdef OPENNN_HAS_CUDA
TEST(NetworkTest, CalculateOutputsOnAKeptForwardPropagationMatchesOnCuda)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    expect_kept_forward_propagation_matches(Device::CUDA);
}
#endif

TEST(NetworkTest, TwoTensorInputsReuseStorageAndRequireRankThreeOutputs)
{
    Tensor3 first(2, 2, 3), second(2, 2, 3);
    first.setConstant(1.0f);
    for (Device backend : {Device::CPU, Device::CUDA})
    {
        if (backend == Device::CUDA && !device::has_cuda_device()) continue;
        SCOPED_TRACE(backend == Device::CPU ? "CPU" : "CUDA");
        Network network;
        network.add_layer(make_unique<Addition>(Shape{2, 3}), {-1, -2});
        network.compile(backend);
        second.setConstant(2.0f);
        Tensor3 outputs = network.calculate_outputs(first, second);
        for (Index axis = 0; axis < 3; ++axis)
            ASSERT_EQ(outputs.dimension(axis), first.dimension(axis));
        const float* storage = outputs.data();
        second.setConstant(3.0f);
        network.calculate_outputs(first, second, outputs);
        EXPECT_EQ(outputs.data(), storage);
        for (Index i = 0; i < outputs.size(); ++i)
            EXPECT_FLOAT_EQ(outputs.data()[i], 4.0f);

        network.add_layer(make_unique<Flatten>(Shape{2, 3}));
        network.compile(backend);
        EXPECT_THROW(network.calculate_outputs(first, second, outputs), runtime_error);

        // A singleton channel changes the rank while keeping the same storage size.
        network.add_layer(make_unique<Scaling>(Shape{2, 3, 1}, ScalerMethod::None));
        network.compile(backend);
        EXPECT_THROW(network.calculate_outputs(first, second, outputs), runtime_error);
    }
}

TEST(NetworkTest, TiledHostInferenceMatchesOnePass)
{
    Configuration::instance().set(Device::CPU, Type::FP32);

    Network network;
    network.add_layer(make_unique<opennn::Dense>(Shape{4}, Shape{3}, "Tanh"));
    network.add_layer(make_unique<Addition>(Shape{3}), {0, -2});
    network.compile();
    network.set_parameters(VectorR::LinSpaced(network.get_parameters_buffer_size(), -0.5f, 0.5f));

    // Two full host tiles and a single remaining row, with different input strides.
    constexpr Index rows = 2 * 65536 + 1;
    MatrixR inputs(rows, 4), residual(rows, 3);
    for (Index i = 0; i < inputs.size(); ++i)
        inputs.data()[i] = float(i % 97) / 97.0f - 0.5f;
    for (Index i = 0; i < residual.size(); ++i)
        residual.data()[i] = float(i % 101) / 101.0f;
    const vector<TensorView> views{TensorView(inputs.data(), {rows, 4}), TensorView(residual.data(), {rows, 3})};

    MatrixR tiled;
    network.calculate_outputs(views, tiled);
    const float* storage = tiled.data();
    network.calculate_outputs(views, tiled);
    EXPECT_EQ(tiled.data(), storage);

    ForwardPropagation one_pass(rows, &network, ForwardPropagationMode::Inference);
    MatrixR expected;
    network.calculate_outputs(views, one_pass, expected);

    ASSERT_EQ(tiled.rows(), rows);
    ASSERT_EQ(tiled.cols(), 3);
    EXPECT_TRUE(tiled.isApprox(expected, 1.0e-6f));
}

static uint64_t saved_layout(const filesystem::path& path)
{
    const vector<char> bytes = read_snapshot_bytes(path);
    throw_if(bytes.size() < 48, "Snapshot {} is shorter than its header.", path.string());

    uint64_t layout = 0;
    for (size_t i = 0; i < 8; ++i)
        layout |= uint64_t(static_cast<unsigned char>(bytes[40 + i])) << (8 * i);
    return layout;
}

static void expect_saved_layouts(Network& network, const string& name,
                                 uint64_t parameter_layout, uint64_t state_layout)
{
    SCOPED_TRACE(name);
    network.compile();

    const filesystem::path directory = filesystem::temp_directory_path();
    const filesystem::path parameter_path = directory / ("opennn_layout_" + name + "_parameters.bin");
    const filesystem::path state_path = directory / ("opennn_layout_" + name + "_states.bin");

    network.save_parameters_binary(parameter_path);
    network.save_states_binary(state_path);

    EXPECT_EQ(saved_layout(parameter_path), parameter_layout);
    EXPECT_EQ(saved_layout(state_path), state_layout);

    error_code error;
    filesystem::remove(parameter_path, error);
    filesystem::remove(state_path, error);
}

// Loading checks the layout fingerprint each .bin carries, so these values are
// part of the file format: if one changes, the parameter and state files that
// released versions saved no longer load. A renamed layer type keeps its old
// name in layout_name_overrides (network_io.cpp). The networks include the
// types renamed before (Clamping, Concatenation, Normalization3d).
TEST(NetworkTest, SnapshotLayoutFingerprintsArePinned)
{
    Configuration::instance().set(Device::CPU, Type::FP32);

    Network tabular;
    tabular.add_layer(make_unique<Scaling>(Shape{3}));
    tabular.add_layer(make_unique<opennn::Dense>(Shape{3}, Shape{4}, "Tanh"));
    tabular.add_layer(make_unique<opennn::Dense>(Shape{4}, Shape{2}, "Identity"));
    tabular.add_layer(make_unique<Scaling>(Scaling::Direction::Inverse, Shape{2}));
    tabular.add_layer(make_unique<Clamping>(Shape{2}));
    expect_saved_layouts(tabular, "tabular", 0xFDD4267F686264FFULL, 0x9DE1E27C2A70EBE0ULL);

    Network vision;
    vision.add_layer(make_unique<Convolutional>(Shape{4, 4, 1}, Shape{3, 3, 1, 2}, "ReLU",
                                                Shape{1, 1}, "Same", BatchNormalization::Yes));
    vision.add_layer(make_unique<Convolutional>(Shape{4, 4, 2}, Shape{1, 1, 2, 3}, "Identity",
                                                Shape{1, 1}, "Same"));
    vision.add_layer(make_unique<Concatenation>(Shape{4, 4, 2}, vector<Index>{2, 3}),
                     vector<Index>{0, 1});
    vision.add_layer(make_unique<Flatten>(Shape{4, 4, 5}));
    vision.add_layer(make_unique<opennn::Dense>(Shape{80}, Shape{2}, "Identity"));
    expect_saved_layouts(vision, "vision", 0xAB61D3BE41084AADULL, 0x93CB7036FCC7DCA6ULL);

    Network sequence;
    sequence.add_layer(make_unique<Normalization3d>(Shape{4, 3}));
    expect_saved_layouts(sequence, "sequence", 0x23894393A8FD2B96ULL, 0x5A186877A22EE0E2ULL);
}
