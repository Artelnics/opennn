// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"

#include "opennn/network/chat.h"
#include "opennn/core/configuration.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/network/layers/embedding_layer.h"
#include "opennn/network/forward_propagation.h"
#include "opennn/network/network.h"
#include "opennn/core/random_utilities.h"
#include "opennn/models/models.h"
#include "opennn/core/text_tokenizer.h"
#include "tests/network/llm_test_helpers.h"
#ifdef OPENNN_HAS_CUDA
#include "opennn/core/device_backend.h"
#endif

using namespace opennn;

namespace
{

class TemplateTokenizer final : public TextTokenizer
{
public:
    TemplateTokenizer()
    {
        vector<string> tokens = {
            "[PAD]", "[UNK]",
            "<|im_start|>", "<|im_end|>", "<|endoftext|>",
            "<think>", "</think>",
            string(1, char(0xC3)), string(1, char(0xA9))
        };

        tokens.push_back("\n");
        for (int value = 32; value <= 126; ++value)
        {
            const string token(1, char(value));
            if (ranges::find(tokens, token) == tokens.end())
                tokens.push_back(token);
        }
        set_vocabulary(tokens);
    }

    vector<string> tokenize(string_view text) const override
    {
        static const vector<string> specials = {
            "<|endoftext|>", "<|im_start|>", "<|im_end|>",
            "</think>", "<think>"
        };

        vector<string> tokens;
        size_t position = 0;
        while (position < text.size())
        {
            const string* matched = nullptr;
            for (const string& special : specials)
                if (text.substr(position).starts_with(special))
                {
                    matched = &special;
                    break;
                }

            if (matched)
            {
                tokens.push_back(*matched);
                position += matched->size();
            }
            else
            {
                tokens.emplace_back(1, text[position]);
                ++position;
            }
        }
        return tokens;
    }

    string decode(const vector<Index>& ids) const override
    {
        string result;
        for (const Index id : ids)
            if (id > 0 && id < get_vocabulary_size())
                result += id_to_token(id);
        return result;
    }

    unique_ptr<TextTokenizer> clone() const override
    {
        return make_unique<TemplateTokenizer>(*this);
    }

    string_view get_kind() const override { return "TemplateTest"; }

    Index id(string_view token) const
    {
        const auto iterator = get_vocabulary_map().find(string(token));
        if (iterator == get_vocabulary_map().end())
            throw runtime_error("Missing test token.");
        return iterator->second;
    }
};

ChatTemplate make_plain_template(Index maximum_tokens = 1, optional<Index> stop_token = nullopt)
{
    const auto render = [](const vector<ChatMessage>& messages, ReasoningMode mode, const TextTokenizer&)
    {
        EXPECT_EQ(mode, ReasoningMode::Disabled);
        return vector<Index>(messages.size() + 1, Index(2));
    };
    const auto parser = [stop_token](ReasoningMode mode, const TextTokenizer&)
    {
        EXPECT_EQ(mode, ReasoningMode::Disabled);
        GenerationParserSpec spec;
        if (stop_token) spec.stop_sequences = {{*stop_token, *stop_token}};
        return spec;
    };
    return {render, parser, {.temperature = 0.0f, .maximum_tokens = maximum_tokens}};
}

void make_tiny_decoder(Network& network,
                       Index sequence_length,
                       Index vocabulary_size)
{
    network.add_layer(
        make_unique<Embedding>(
            Shape{vocabulary_size, sequence_length}, 2, "embed_tokens"),
        {-1});
    network.add_layer(
        make_unique<opennn::Dense>(
            Shape{sequence_length, 2},
            Shape{vocabulary_size},
            "Identity",
            BatchNormalization::No,
            "lm_head"),
        {0});
    network.compile();
    network.set_parameters_random();
}

#ifdef OPENNN_HAS_CUDA
// Each message is <|im_start|> followed by its characters, and the prompt ends
// with one more <|im_start|>; no stop sequences, so replies run to their limit.
ChatTemplate make_text_template()
{
    const auto render = [](const vector<ChatMessage>& messages, ReasoningMode, const TextTokenizer& tokenizer)
    {
        vector<Index> ids;
        for (const ChatMessage& message : messages)
        {
            ids.push_back(Index(2));
            ranges::copy(tokenizer.encode(message.content), back_inserter(ids));
        }
        ids.push_back(Index(2));
        return ids;
    };
    const auto parser = [](ReasoningMode, const TextTokenizer&) { return GenerationParserSpec{}; };
    return {render, parser, {.temperature = 0.0f}};
}

Index kv_cache_bytes(const ChatSession& session)
{
    Index bytes = 0;
    const auto& storage = session.get_decode_propagation().layer_session_state_storage;
    if (storage) for (const Buffer& buffer : *storage) bytes += buffer.byte_size();
    return bytes;
}

void prepare_constant_decoder(Network& network,
                              Index sequence_length,
                              Index vocabulary_size,
                              Index preferred_token)
{
    make_tiny_decoder(network, sequence_length, vocabulary_size);

    network.get_parameters_map().setZero();

    vector<TensorView>& dense_parameters =
        network.get_layer(1)->get_parameter_views();
    ASSERT_EQ(dense_parameters.size(), 2);
    VectorMap bias = dense_parameters[0].as_vector();
    bias.setConstant(-8.0f);
    ASSERT_GT(preferred_token, 0);
    ASSERT_LT(preferred_token, bias.size());
    bias(preferred_token) = 8.0f;
    network.upload_parameters_for_inference();
}
#endif

ChatOptions greedy_options(Index maximum_tokens)
{
    ChatOptions options;
    options.reasoning_mode = ReasoningMode::Disabled;
    SamplingConfig sampling;
    sampling.temperature = 0.0f;
    sampling.repetition_penalty = 1.0f;
    sampling.maximum_tokens = maximum_tokens;
    options.sampling = sampling;
    return options;
}

void expect_same_response(const ChatResponse& baseline,
                          const ChatResponse& speculative)
{
    EXPECT_EQ(speculative.reasoning, baseline.reasoning);
    EXPECT_EQ(speculative.content, baseline.content);
    EXPECT_EQ(speculative.finish_reason, baseline.finish_reason);
    EXPECT_EQ(speculative.prompt_tokens, baseline.prompt_tokens);
    EXPECT_EQ(speculative.prefill_tokens, baseline.prefill_tokens);
    EXPECT_EQ(speculative.generated_tokens, baseline.generated_tokens);
    EXPECT_EQ(speculative.reasoning_tokens, baseline.reasoning_tokens);
    EXPECT_EQ(speculative.content_tokens, baseline.content_tokens);
    EXPECT_EQ(speculative.control_tokens, baseline.control_tokens);
}

}

TEST(ChatTemplateTest, Qwen3GoldenPromptsAndModes)
{
    const TemplateTokenizer tokenizer;
    const auto chat_template = ChatTemplate::qwen3();
    const vector<ChatMessage> messages = {
        {ChatRole::System, "Be brief."},
        {ChatRole::User, "Hello"},
        {ChatRole::Assistant, "Hi"},
        {ChatRole::User, "Why?"}
    };

    EXPECT_EQ(chat_template.resolve_reasoning_mode(ReasoningMode::Automatic),
              ReasoningMode::Enabled);
    EXPECT_EQ(chat_template.resolve_reasoning_mode(ReasoningMode::Enabled),
              ReasoningMode::Enabled);
    EXPECT_EQ(chat_template.resolve_reasoning_mode(ReasoningMode::Disabled),
              ReasoningMode::Disabled);

    const string common =
        "<|im_start|>system\nBe brief.<|im_end|>\n"
        "<|im_start|>user\nHello<|im_end|>\n"
        "<|im_start|>assistant\nHi<|im_end|>\n"
        "<|im_start|>user\nWhy?<|im_end|>\n"
        "<|im_start|>assistant\n";

    EXPECT_EQ(tokenizer.decode(chat_template.render(
                  messages, ReasoningMode::Enabled, tokenizer)),
              common + "<think>\n");
    EXPECT_EQ(tokenizer.decode(chat_template.render(
                  messages, ReasoningMode::Automatic, tokenizer)),
              common + "<think>\n");
    EXPECT_EQ(tokenizer.decode(chat_template.render(
                  messages, ReasoningMode::Disabled, tokenizer)),
              common + "<think>\n\n</think>\n\n");
}

TEST(ChatTemplateTest, Qwen3SamplingProfiles)
{
    const auto chat_template = ChatTemplate::qwen3();

    const SamplingConfig thinking =
        chat_template.default_sampling(ReasoningMode::Automatic);
    EXPECT_FLOAT_EQ(thinking.temperature, 0.6f);
    EXPECT_EQ(thinking.top_k, 20);
    EXPECT_FLOAT_EQ(thinking.top_p, 0.95f);

    const SamplingConfig direct =
        chat_template.default_sampling(ReasoningMode::Disabled);
    EXPECT_FLOAT_EQ(direct.temperature, 0.7f);
    EXPECT_EQ(direct.top_k, 20);
    EXPECT_FLOAT_EQ(direct.top_p, 0.8f);
}

TEST(ChatTemplateTest, UnsupportedReasoningFailsBeforeGeneration)
{
    const auto chat_template = make_plain_template();

    EXPECT_EQ(chat_template.resolve_reasoning_mode(ReasoningMode::Automatic),
              ReasoningMode::Disabled);
    EXPECT_EQ(chat_template.resolve_reasoning_mode(ReasoningMode::Disabled),
              ReasoningMode::Disabled);
    EXPECT_THROW(
        chat_template.resolve_reasoning_mode(ReasoningMode::Enabled),
        runtime_error);
}

TEST(ChatTemplateTest, Qwen3ParserUsesTokenizerMarkersInBothModes)
{
    const TemplateTokenizer tokenizer;
    const auto chat_template = ChatTemplate::qwen3();
    for (ReasoningMode mode : {ReasoningMode::Automatic, ReasoningMode::Disabled})
    {
        const auto spec = chat_template.parser_spec(mode, tokenizer);
        const auto channel = mode == ReasoningMode::Automatic ? GenerationChannel::Reasoning : GenerationChannel::Content;
        EXPECT_EQ(spec.initial_channel, channel);
        EXPECT_EQ(spec.reasoning_start, tokenizer.encode("<think>"));
        EXPECT_EQ(spec.reasoning_end, tokenizer.encode("</think>"));
        const vector<vector<Index>> stops{tokenizer.encode("<|im_end|>"), tokenizer.encode("<|endoftext|>")};
        EXPECT_EQ(spec.stop_sequences, stops);
    }
}

TEST(ChatTemplateTest, CustomProfilesMayDefaultToDirectResponses)
{
    const TemplateTokenizer tokenizer;
    const auto render = [](const vector<ChatMessage>&, ReasoningMode mode, const TextTokenizer&)
    {
        return vector<Index>{mode == ReasoningMode::Disabled ? 2 : 3};
    };
    const auto parser = [](ReasoningMode, const TextTokenizer&) { return GenerationParserSpec{}; };
    const ChatTemplate format(render, parser, {.maximum_tokens = 1}, SamplingConfig{.maximum_tokens = 4});
    EXPECT_TRUE(format.supports_reasoning());
    EXPECT_EQ(format.default_sampling(ReasoningMode::Automatic).maximum_tokens, 1);
    EXPECT_EQ(format.default_sampling(ReasoningMode::Enabled).maximum_tokens, 4);
    EXPECT_EQ(format.render({}, ReasoningMode::Automatic, tokenizer), vector<Index>{2});
    EXPECT_THROW(ChatTemplate({}, parser), runtime_error);
    EXPECT_THROW(ChatTemplate(render, {}), runtime_error);
    EXPECT_THROW(ChatTemplate(render, parser, {}, nullopt, ReasoningMode::Enabled), runtime_error);
    EXPECT_THROW(ChatTemplate(render, parser, {}, nullopt, ReasoningMode::Automatic), runtime_error);
}

TEST(GenerationParserTest, SeparatesMultiTokenBoundariesAndStops)
{
    const TemplateTokenizer tokenizer;
    GenerationParserSpec spec;
    spec.initial_channel = GenerationChannel::Reasoning;
    spec.reasoning_start = {tokenizer.id("x"), tokenizer.id("y")};
    spec.reasoning_end = {tokenizer.id("z"), tokenizer.id("w")};
    spec.stop_sequences = {{
        tokenizer.id("!"), tokenizer.id("?")
    }};

    GenerationParser parser(tokenizer, spec);
    EXPECT_FALSE(parser.push(tokenizer.id("A")));
    EXPECT_FALSE(parser.push(tokenizer.id("z")));
    EXPECT_FALSE(parser.push(tokenizer.id("w")));
    EXPECT_FALSE(parser.push(tokenizer.id("B")));
    EXPECT_FALSE(parser.push(tokenizer.id("!")));
    EXPECT_TRUE(parser.push(tokenizer.id("?")));
    parser.finish();

    EXPECT_EQ(parser.get_reasoning(), "A");
    EXPECT_EQ(parser.get_content(), "B");
    EXPECT_EQ(parser.get_control_tokens(), 4);
}

TEST(GenerationParserTest, IncrementalChannelsMatchAccumulatedResponse)
{
    const TemplateTokenizer tokenizer;
    GenerationParserSpec spec;
    spec.initial_channel = GenerationChannel::Content;
    spec.reasoning_start = {tokenizer.id("x"), tokenizer.id("y")};
    spec.reasoning_end = {tokenizer.id("z"), tokenizer.id("w")};
    spec.stop_sequences = {{
        tokenizer.id("!"), tokenizer.id("?")
    }};

    vector<ChatDelta> deltas;
    const ChatCallback callback =
        [&deltas](const ChatDelta& delta) { deltas.push_back(delta); };
    GenerationParser parser(tokenizer, spec);

    const vector<Index> generated = {
        tokenizer.id("A"),
        tokenizer.id("x"), tokenizer.id("y"),
        tokenizer.id("B"),
        tokenizer.id("z"), tokenizer.id("w"),
        tokenizer.id("C"),

        tokenizer.id("z"), tokenizer.id("w"),
        tokenizer.id("!"), tokenizer.id("?")
    };
    for (const Index token : generated)
        if (parser.push(token, callback)) break;
    parser.finish(callback);

    EXPECT_EQ(parser.get_reasoning(), "B");
    EXPECT_EQ(parser.get_content(), "AC");
    EXPECT_EQ(parser.get_reasoning_tokens(), 1);
    EXPECT_EQ(parser.get_content_tokens(), 2);
    EXPECT_EQ(parser.get_control_tokens(), 8);

    string streamed_reasoning;
    string streamed_content;
    for (const ChatDelta& delta : deltas)
        (delta.channel == GenerationChannel::Reasoning
             ? streamed_reasoning
             : streamed_content) += delta.text;
    EXPECT_EQ(streamed_reasoning, parser.get_reasoning());
    EXPECT_EQ(streamed_content, parser.get_content());

    GenerationParser silent_parser(tokenizer, spec);
    for (const Index token : generated)
        if (silent_parser.push(token)) break;
    silent_parser.finish();
    EXPECT_EQ(silent_parser.get_reasoning(), parser.get_reasoning());
    EXPECT_EQ(silent_parser.get_content(), parser.get_content());
}

TEST(GenerationParserTest, StopBeforeReasoningCloseKeepsContentEmpty)
{
    const TemplateTokenizer tokenizer;
    GenerationParserSpec spec;
    spec.initial_channel = GenerationChannel::Reasoning;
    spec.reasoning_end = {tokenizer.id("z"), tokenizer.id("w")};
    spec.stop_sequences = {{
        tokenizer.id("!"), tokenizer.id("?")
    }};

    GenerationParser parser(tokenizer, spec);
    EXPECT_FALSE(parser.push(tokenizer.id("A")));
    EXPECT_FALSE(parser.push(tokenizer.id("!")));
    EXPECT_TRUE(parser.push(tokenizer.id("?")));
    parser.finish();

    EXPECT_EQ(parser.get_reasoning(), "A");
    EXPECT_TRUE(parser.get_content().empty());
}

TEST(GenerationParserTest, HoldsIncompleteUtf8AndMissingClose)
{
    const TemplateTokenizer tokenizer;
    GenerationParserSpec spec;
    spec.initial_channel = GenerationChannel::Reasoning;
    spec.reasoning_end = {tokenizer.id("z"), tokenizer.id("w")};

    vector<ChatDelta> deltas;
    const ChatCallback callback =
        [&deltas](const ChatDelta& delta) { deltas.push_back(delta); };
    GenerationParser parser(tokenizer, spec);

    EXPECT_FALSE(parser.push(tokenizer.id(
        string_view("\xC3", 1)), callback));
    EXPECT_TRUE(deltas.empty());
    EXPECT_FALSE(parser.push(tokenizer.id(
        string_view("\xA9", 1)), callback));
    ASSERT_EQ(deltas.size(), 1);
    EXPECT_EQ(deltas.front().channel, GenerationChannel::Reasoning);
    EXPECT_EQ(deltas.front().text, "é");

    parser.finish(callback);
    EXPECT_EQ(parser.get_reasoning(), "é");
    EXPECT_TRUE(parser.get_content().empty());
}

TEST(ChatSessionTest, StoresOnlyFinalContentAndTrimsTurns)
{
    const TemplateTokenizer tokenizer;
    Network network;
    make_tiny_decoder(network, 8, tokenizer.get_vocabulary_size());
    ChatSession session(
        network, tokenizer, make_plain_template(), 42);

    ChatOptions unsupported;
    unsupported.reasoning_mode = ReasoningMode::Enabled;
    EXPECT_THROW(session.send("not generated", unsupported),
                 runtime_error);
    EXPECT_TRUE(session.get_messages().empty());

    const ChatResponse first = session.send("first");
    EXPECT_TRUE(first.reasoning.empty());
    EXPECT_FALSE(first.content.empty());
    EXPECT_EQ(first.finish_reason, FinishReason::MaximumTokens);
    EXPECT_EQ(first.generated_tokens, 1);
    ASSERT_EQ(session.get_messages().size(), 2);
    EXPECT_EQ(session.get_messages()[1].role, ChatRole::Assistant);
    EXPECT_EQ(session.get_messages()[1].content, first.content);

    session.set_messages({
        {ChatRole::User, "u1"}, {ChatRole::Assistant, "a1"},
        {ChatRole::User, "u2"}, {ChatRole::Assistant, "a2"},
        {ChatRole::User, "u3"}, {ChatRole::Assistant, "a3"},
        {ChatRole::User, "u4"}, {ChatRole::Assistant, "a4"}
    });
    ChatOptions two_tokens;
    two_tokens.sampling =
        session.default_sampling(ReasoningMode::Disabled);
    two_tokens.sampling->maximum_tokens = 2;
    const ChatResponse trimmed =
        session.send("latest", two_tokens);
    EXPECT_EQ(trimmed.prompt_tokens, 8);
    EXPECT_EQ(trimmed.finish_reason, FinishReason::ContextLimit);
    ASSERT_EQ(session.get_messages().size(), 8);
    EXPECT_EQ(session.get_messages().front().content, "u2");
}

TEST(ChatSessionTest, PreservesSystemMessageWhenTrimming)
{
    const TemplateTokenizer tokenizer;
    Network network;
    make_tiny_decoder(network, 8, tokenizer.get_vocabulary_size());
    ChatSession session(
        network, tokenizer, make_plain_template(), 42);

    session.set_messages({
        {ChatRole::System, "system"},
        {ChatRole::User, "u1"}, {ChatRole::Assistant, "a1"},
        {ChatRole::User, "u2"}, {ChatRole::Assistant, "a2"},
        {ChatRole::User, "u3"}, {ChatRole::Assistant, "a3"},
        {ChatRole::User, "u4"}, {ChatRole::Assistant, "a4"}
    });

    const ChatResponse response = session.send("latest");
    EXPECT_LE(response.prompt_tokens, 8);
    ASSERT_FALSE(session.get_messages().empty());
    EXPECT_EQ(session.get_messages().front().role, ChatRole::System);
    EXPECT_EQ(session.get_messages().front().content, "system");
    EXPECT_EQ(session.get_messages()[1].content, "u3");
}

// Without top-k or top-p the draws follow the softmax of the whole row over the
// temperature, and greedy decoding still takes its largest logit. At 0.5,
// dropping the temperature or multiplying by it moves the largest frequency by
// 0.2 or more.
TEST(ChatSessionTest, UnrestrictedSamplingFollowsTheSoftmax)
{
    const TemplateTokenizer tokenizer;
    const Index samples = 2000;
    Network network;
    make_tiny_decoder(network, samples + 8, tokenizer.get_vocabulary_size());
    network.get_parameters_map().setZero();
    VectorMap bias = network.get_layers().back()->get_parameter_views()[0].as_vector();
    bias.setConstant(-30.0f);
    const string letters = "ABC";
    const vector<float> logits = {1.0f, 0.0f, -1.0f};
    for (size_t i = 0; i < letters.size(); ++i)
        bias(tokenizer.id(letters.substr(i, 1))) = logits[i];

    ChatSession session(network, tokenizer, make_plain_template(), 42);
    EXPECT_EQ(session.send("prompt", greedy_options(4)).content, "AAAA");
    session.clear();

    const double temperature = 0.5;
    ChatOptions options = greedy_options(samples);
    options.sampling->temperature = float(temperature);
    options.sampling->top_k = 0;
    options.sampling->top_p = 1.0f;
    const ChatResponse response = session.send("prompt", options);
    ASSERT_EQ(response.generated_tokens, samples);

    double normalizer = 0.0;
    for (const float logit : logits) normalizer += exp(double(logit) / temperature);
    for (size_t i = 0; i < letters.size(); ++i)
    {
        const double frequency = double(ranges::count(response.content, letters[i])) / double(samples);
        EXPECT_NEAR(frequency, exp(double(logits[i]) / temperature) / normalizer, 0.04) << letters[i];
    }
}

#ifdef OPENNN_HAS_CUDA
TEST(ChatSessionTest, ClassicDecoderUsesCommonResponseAndStreaming)
{
    if (!device::has_cuda_device()) GTEST_SKIP();

    Configuration::instance().set(Device::CUDA, Type::FP32);

    TextGenerationNetwork network(6, 10, 8, 2, 16, 1, true);
    network.set_vocabulary({
        "[PAD]", "[UNK]", "[START]", "[END]", "alpha",
        "beta", "gamma", "delta", "epsilon", "zeta"
    });

    ChatSession session(network);
    ChatOptions options;
    options.sampling =
        session.default_sampling(ReasoningMode::Disabled);
    options.sampling->maximum_tokens = 3;

    for (Index turn = 0; turn < 2; ++turn)
    {
        string streamed;
        const ChatResponse response = session.send(
            "alpha", options,
            [&](const ChatDelta& delta)
            {
                EXPECT_EQ(delta.channel, GenerationChannel::Content);
                streamed += delta.text;
            });

        EXPECT_EQ(response.reasoning_tokens, 0);
        EXPECT_EQ(response.generated_tokens, 3);
        EXPECT_EQ(response.finish_reason, FinishReason::MaximumTokens);
        EXPECT_EQ(streamed, response.content);
    }

    ChatOptions unsupported;
    unsupported.reasoning_mode = ReasoningMode::Enabled;
    EXPECT_THROW(session.send("alpha", unsupported), runtime_error);
}

TEST(ChatSessionTest, SequenceToSequenceUsesCommonSendApi)
{
    if (!device::has_cuda_device()) GTEST_SKIP();

    Configuration::instance().set(Device::CUDA, Type::FP32);

    Transformer network(5, 4, 8, 8, 8, 2, 16, 1);
    network.set_input_vocabulary({
        "[PAD]", "[UNK]", "[START]", "[END]",
        "hello", "world", "small", "source"
    });
    network.set_target_vocabulary({
        "[PAD]", "[UNK]", "[START]", "[END]",
        "hola", "mundo", "small", "target"
    });

    ChatSession session(network);
    ChatOptions options;
    options.sampling =
        session.default_sampling(ReasoningMode::Disabled);
    options.sampling->maximum_tokens = 2;

    string streamed;
    const ChatResponse response = session.send(
        "hello world", options,
        [&](const ChatDelta& delta) { streamed += delta.text; });

    EXPECT_EQ(response.prompt_tokens, 4);
    EXPECT_LE(response.generated_tokens, 2);
    EXPECT_EQ(streamed, response.content);
    EXPECT_GE(response.prefill_milliseconds, 0.0);
    EXPECT_GE(response.decode_milliseconds, 0.0);
}

TEST(ChatSessionTest, SequenceToSequenceGreedyMatchesFullForwardReference)
{
    if (!device::has_cuda_device()) GTEST_SKIP();

    set_seed(16);
    Configuration::instance().set(Device::CUDA, Type::FP32);

    const Index input_length = 4;
    const Index decoder_length = 5;

    Transformer network(input_length, decoder_length, 12, 14, 8, 2, 16, 1);
    network.set_input_vocabulary({
        "[PAD]", "[UNK]", "[START]", "[END]",
        "hello", "world", "small", "source",
        "red", "green", "blue", "cyan"
    });
    network.set_target_vocabulary({
        "[PAD]", "[UNK]", "[START]", "[END]",
        "hola", "mundo", "small", "target",
        "rojo", "verde", "azul", "cian", "gris", "negro"
    });
    network.set_parameters_random();

    Tensor3 encoder_inputs(1, input_length, 1);
    encoder_inputs.setZero();
    const vector<Index> source_ids =
        network.get_input_tokenizer()->encode_sequence(
            "hello world", input_length);
    for (Index i = 0; i < ssize(source_ids); ++i)
        encoder_inputs(0, i, 0) = float(source_ids[size_t(i)]);

    Tensor3 decoder_inputs(1, decoder_length, 1);
    decoder_inputs.setZero();
    decoder_inputs(0, 0, 0) = float(TextTokenizer::START_INDEX);

    vector<Index> expected_ids;
    for (Index position = 1; position < decoder_length; ++position)
    {
        const Tensor3 logits =
            network.calculate_outputs(decoder_inputs, encoder_inputs);

        Index best = 0;
        for (Index v = 0; v < logits.dimension(2); ++v)
            if (logits(0, position - 1, v) > logits(0, position - 1, best))
                best = v;

        if (best == TextTokenizer::END_INDEX) break;
        decoder_inputs(0, position, 0) = float(best);
        if (best != 0) expected_ids.push_back(best);
    }

    ASSERT_GE(ssize(expected_ids), 2);

    ChatSession session(network);
    ChatOptions options;
    options.sampling = SamplingConfig{};
    options.sampling->temperature = 0.0f;

    const ChatResponse response = session.send("hello world", options);

    EXPECT_EQ(response.content,
              network.get_target_tokenizer()->decode(expected_ids));
}

static unique_ptr<TextGenerationNetwork> make_classic_decoder()
{
    auto network = make_unique<TextGenerationNetwork>(6, 10, 8, 2, 16, 1, true);
    network->set_vocabulary({
        "[PAD]", "[UNK]", "[START]", "[END]", "alpha",
        "beta", "gamma", "delta", "epsilon", "zeta"
    });
    return network;
}

// With every weight zero the logits of each position are the output bias,
// which this makes favour the padding id.
static void prefer_padding(Network& network)
{
    network.get_parameters_map().setZero();
    VectorMap bias = network.get_layers().back()->get_parameter_views()[0].as_vector();
    ASSERT_EQ(bias.size(), network.get_output_shape().back());
    bias.setConstant(-8.0f);
    bias(0) = 8.0f;
}

// Greedy decoding takes the largest logit of the whole row, padding included,
// as a full forward pass over the same window shows.
TEST(ChatSessionTest, ClassicDecoderGreedyMatchesFullForwardReference)
{
    if (!device::has_cuda_device()) GTEST_SKIP();

    set_seed(16);
    Configuration::instance().set(Device::CUDA, Type::FP32);

    const unique_ptr<TextGenerationNetwork> network = make_classic_decoder();
    network->set_parameters_random();
    const TextTokenizer& tokenizer = *network->get_tokenizer();
    const Index sequence_length = network->get_sequence_length();
    const Index vocabulary = network->get_output_shape().back();
    const Index maximum_tokens = 4;

    vector<Index> context = tokenizer.encode("alpha beta");
    vector<Index> expected_ids;
    for (Index step = 0; step < maximum_tokens; ++step)
    {
        const Index window_length = min(ssize(context), sequence_length);
        MatrixR window = MatrixR::Zero(1, sequence_length);
        for (Index i = 0; i < window_length; ++i)
            window(0, i) = float(context[size_t(ssize(context) - window_length + i)]);

        const MatrixR logits = network->calculate_outputs(window);
        const Index row = (window_length - 1) * vocabulary;
        Index best = 0;
        for (Index v = 1; v < vocabulary; ++v)
            if (logits(0, row + v) > logits(0, row + best)) best = v;

        context.push_back(best);
        if (best != 0) expected_ids.push_back(best);
    }

    ChatSession session(*network);
    const ChatResponse response = session.send("alpha beta", greedy_options(maximum_tokens));

    EXPECT_EQ(response.generated_tokens, maximum_tokens);
    EXPECT_EQ(response.control_tokens, maximum_tokens - ssize(expected_ids));
    EXPECT_EQ(response.content, tokenizer.decode(expected_ids));
}

// Classic sessions may draw the padding id: their loops count it as a control
// token, and the sequence-to-sequence loop feeds it back to the decoder.
TEST(ChatSessionTest, ClassicSessionsMayDrawPadding)
{
    if (!device::has_cuda_device()) GTEST_SKIP();

    set_seed(42);
    Configuration::instance().set(Device::CUDA, Type::FP32);

    const unique_ptr<TextGenerationNetwork> decoder = make_classic_decoder();
    Transformer translator(5, 4, 8, 8, 8, 2, 16, 1);
    translator.set_input_vocabulary({
        "[PAD]", "[UNK]", "[START]", "[END]",
        "hello", "world", "small", "source"
    });
    translator.set_target_vocabulary({
        "[PAD]", "[UNK]", "[START]", "[END]",
        "hola", "mundo", "small", "target"
    });
    prefer_padding(*decoder);
    prefer_padding(translator);

    ChatSession decoder_session(*decoder);
    ChatSession translator_session(translator);

    // Without a repetition penalty a top-k of 8 is one the GPU sampler covers,
    // and it takes padding among the candidates of these sessions.
    ChatOptions sampled = greedy_options(2);
    sampled.sampling->temperature = 1.0f;
    sampled.sampling->top_k = 8;

    const auto expect_only_padding = [&](ChatSession& session, const string& prompt)
    {
        for (const ChatOptions& options : {greedy_options(2), sampled})
        {
            const ChatResponse response = session.send(prompt, options);
            EXPECT_EQ(response.generated_tokens, 2);
            EXPECT_EQ(response.control_tokens, 2);
            EXPECT_TRUE(response.content.empty());
        }
    };
    expect_only_padding(decoder_session, "alpha");
    expect_only_padding(translator_session, "hello world");
}

// Chat-template sessions never draw the padding id, neither on the GPU sampler
// nor on the host one that a repetition penalty selects.
TEST(ChatSessionTest, TemplateSessionsNeverDrawPadding)
{
    if (!device::has_cuda_device()) GTEST_SKIP();

    Configuration::instance().set(Device::CUDA, Type::BF16);
    const TemplateTokenizer tokenizer;
    Network network;
    make_tiny_decoder(network, 16, tokenizer.get_vocabulary_size());
    prefer_padding(network);
    VectorMap bias = network.get_layers().back()->get_parameter_views()[0].as_vector();
    bias(tokenizer.id("A")) = 4.0f;
    network.upload_parameters_for_inference();

    ChatSession session(network, tokenizer, make_plain_template(), 42);
    ChatOptions penalized = greedy_options(3);
    penalized.sampling->repetition_penalty = 1.1f;
    for (const ChatOptions& options : {greedy_options(3), penalized})
        EXPECT_EQ(session.send("prompt", options).content, string(3, 'A'));
}

// A classic session takes its sampler's seed from the global generator when it
// is built, so set_seed reproduces its samples whatever else draws afterwards.
TEST(ChatSessionTest, ClassicSamplingFollowsTheGlobalSeed)
{
    if (!device::has_cuda_device()) GTEST_SKIP();

    set_seed(3);
    Configuration::instance().set(Device::CUDA, Type::FP32);

    const unique_ptr<TextGenerationNetwork> network = make_classic_decoder();
    network->set_parameters_random();

    ChatOptions options = greedy_options(5);
    options.sampling->temperature = 1.5f;
    options.sampling->repetition_penalty = 1.3f;

    const auto generate = [&](bool draw_in_between)
    {
        set_seed(7);
        ChatSession session(*network);
        if (draw_in_between)
            for (int i = 0; i < 16; ++i) random_uniform();
        return session.send("alpha", options);
    };

    const ChatResponse expected = generate(false);
    const ChatResponse actual = generate(true);
    EXPECT_EQ(actual.content, expected.content);
    EXPECT_EQ(actual.generated_tokens, expected.generated_tokens);
    EXPECT_EQ(actual.control_tokens, expected.control_tokens);
}

TEST(ChatSessionTest, ReusesCudaGraphAcrossFiveTurns)
{
    if (!device::has_cuda_device()) GTEST_SKIP();

    set_seed(42);

    Configuration::instance().set(Device::CUDA, Type::BF16);

    // A head size of 64 is one the split decode kernel covers, which a
    // captured decode needs (see DecodesEagerlyWhenAttentionReadsTheHostLength).
    const TemplateTokenizer tokenizer;
    Qwen3 network(
        64,
        tokenizer.get_vocabulary_size() - 1,
        32,
        1,
        4,
        2,
        64,
        64);
    network.set_parameters_random();
    network.upload_parameters_for_inference();

    ChatSession session(
        network, tokenizer, make_plain_template(), 42);

    const ChatOptions options = greedy_options(3);

    void* graph_identity = nullptr;
    for (Index turn = 0; turn < 5; ++turn)
    {
        SCOPED_TRACE("turn " + to_string(turn));
        const ChatResponse response =
            session.send("turn " + to_string(turn), options);
        EXPECT_EQ(response.generated_tokens, 3);
        EXPECT_FALSE(response.content.empty());
        EXPECT_EQ(response.finish_reason,
                  FinishReason::MaximumTokens);

        const ForwardPropagation& decode =
            session.get_decode_propagation();
        ASSERT_TRUE(decode.get_cuda_graph());
        if (!graph_identity)
            graph_identity = decode.get_cuda_graph();
        EXPECT_EQ(decode.get_cuda_graph(), graph_identity);
    }

    ASSERT_EQ(session.get_messages().size(), 10);
    for (size_t i = 1; i < session.get_messages().size(); i += 2)
        EXPECT_EQ(session.get_messages()[i].role,
                  ChatRole::Assistant);
}

// With a head size of 8 the split decode kernel does not apply, and the
// attention that runs instead takes the past length as a launch argument: a
// captured graph would replay the capture's length on every later token.
TEST(ChatSessionTest, DecodesEagerlyWhenAttentionReadsTheHostLength)
{
    if (!device::has_cuda_device()) GTEST_SKIP();

    Configuration::instance().set(Device::CUDA, Type::BF16);
    const TemplateTokenizer tokenizer;
    Qwen3 network(64, tokenizer.get_vocabulary_size() - 1, 32, 1, 4, 2, 8, 64);
    network.set_parameters_random();
    network.upload_parameters_for_inference();

    ChatSession session(network, tokenizer, make_plain_template(), 42);
    const ChatResponse response = session.send("hello", greedy_options(3));

    EXPECT_EQ(response.generated_tokens, 3);
    EXPECT_FALSE(session.get_decode_propagation().get_cuda_graph());
}

TEST(ChatSessionTest, NoCudaBufferGrowthFromFirstSend)
{
    if (!device::has_cuda_device()) GTEST_SKIP();

    Configuration::instance().set(Device::CUDA, Type::BF16);
    const TemplateTokenizer tokenizer;
    // A head size of 64 lets the sends replay the decode graph the warm-up
    // captured (see DecodesEagerlyWhenAttentionReadsTheHostLength).
    Qwen3 network(
        64,
        tokenizer.get_vocabulary_size() - 1,
        32,
        1,
        4,
        2,
        64,
        64);
    network.set_parameters_random();
    network.upload_parameters_for_inference();

    ChatSession session(
        network, tokenizer, make_plain_template(), 42);
    ChatOptions options = greedy_options(3);

    {
        device::CudaAllocationGrowthGuard no_growth(
            true,  false);
        EXPECT_NO_THROW(session.send("first", options));
        EXPECT_NO_THROW(session.send("a longer second turn", options));
    }
    ASSERT_TRUE(session.get_decode_propagation().get_cuda_graph());
}

TEST(ChatSessionTest, SamplerCanSwitchBetweenGpuAndLazyHostStorage)
{
    if (!device::has_cuda_device()) GTEST_SKIP();
    Configuration::instance().set(Device::CUDA, Type::BF16);
    const TemplateTokenizer tokenizer;
    Network network;
    prepare_constant_decoder(network, 64, tokenizer.get_vocabulary_size(), tokenizer.id("A"));
    ChatSession used(network, tokenizer, make_plain_template(), 42);
    ChatSession fresh(network, tokenizer, make_plain_template(), 42);
    const ChatOptions greedy = greedy_options(3);
    expect_same_response(used.send("prompt", greedy), fresh.send("prompt", greedy));
    used.clear();
    fresh.clear();
    ChatOptions penalized = greedy;
    penalized.sampling->repetition_penalty = 1.1f;
    expect_same_response(used.send("prompt", penalized), fresh.send("prompt", penalized));
    used.clear();
    fresh.clear();
    expect_same_response(used.send("prompt", greedy), fresh.send("prompt", greedy));
}

TEST(ChatSessionTest, TrimPreservesConversationAndOtherSession)
{
    if (!device::has_cuda_device()) GTEST_SKIP();
    Configuration::instance().set(Device::CUDA, Type::BF16);
    set_seed(42);
    const TemplateTokenizer tokenizer;
    // A head size of 64 captures the decode graph that trim has to release.
    Qwen3 network(2304, tokenizer.get_vocabulary_size() - 1, 32, 1, 4, 2, 64, 64);
    network.set_parameters_random();
    network.upload_parameters_for_inference();
    ChatSession used(network, tokenizer, ChatTemplate::qwen3(), 42);
    ChatSession reference(network, tokenizer, ChatTemplate::qwen3(), 42);
    const ChatOptions options = greedy_options(3);
    const auto cache_bytes = [](const ChatSession& session)
    {
        Index bytes = 0;
        const auto& storage = session.get_decode_propagation().layer_session_state_storage;
        if (storage) for (const auto& buffer : *storage) bytes += buffer.byte_size();
        return bytes;
    };
    EXPECT_EQ(cache_bytes(used), 2 * 1024 * 128 * Index(sizeof(uint16_t)));
    for (int turn = 0; turn < 5; ++turn)
    {
        const string prompt = turn == 0 ? string(1100, 'a') : "next";
        const ChatResponse actual = used.send(prompt, options);
        const ChatResponse expected = reference.send(prompt, options);
        EXPECT_GT(actual.prompt_tokens, 1024);
        EXPECT_EQ(cache_bytes(used), 2 * 2048 * 128 * Index(sizeof(uint16_t)));
        EXPECT_EQ(actual.content, expected.content);
        EXPECT_EQ(actual.reasoning, expected.reasoning);
        EXPECT_EQ(actual.generated_tokens, expected.generated_tokens);
        EXPECT_EQ(actual.finish_reason, expected.finish_reason);
        // trim intentionally re-prefills the conversation instead of reusing KV.
        EXPECT_GE(actual.prefill_tokens, expected.prefill_tokens);
        const size_t messages = used.get_messages().size();
        const Index reference_bytes = cache_bytes(reference);
        ASSERT_TRUE(used.get_decode_propagation().get_cuda_graph());
        used.trim();
        EXPECT_EQ(used.get_messages().size(), messages);
        EXPECT_EQ(cache_bytes(used), 0);
        EXPECT_EQ(cache_bytes(reference), reference_bytes);
        EXPECT_FALSE(used.get_decode_propagation().get_cuda_graph());
        EXPECT_EQ(used.get_decode_propagation().get_cuda_graph_workspace_bytes(), 0);
        EXPECT_NO_THROW(used.trim());
    }
    used.clear();
    reference.clear();
    const Index retained = cache_bytes(reference);
    EXPECT_GT(retained, 0);
    expect_same_response(used.send("again", options), reference.send("again", options));
}

TEST(ChatSessionTest, TrimRetainsCpuAndGpuSamplerRng)
{
    if (!device::has_cuda_device()) GTEST_SKIP();
    Configuration::instance().set(Device::CUDA, Type::BF16);
    const TemplateTokenizer tokenizer;
    Network network;
    prepare_constant_decoder(network, 64, tokenizer.get_vocabulary_size(), tokenizer.id("A"));
    ChatSession used(network, tokenizer, make_plain_template(), 42);
    ChatSession reference(network, tokenizer, make_plain_template(), 42);
    ChatOptions options = greedy_options(6);
    options.sampling->temperature = 100.0f;
    for (const int top_k : {8, 0, 8, 0})
    {
        options.sampling->top_k = top_k;
        const auto actual = used.send("next", options);
        const auto expected = reference.send("next", options);
        EXPECT_EQ(actual.content, expected.content);
        EXPECT_EQ(actual.generated_tokens, expected.generated_tokens);
        EXPECT_EQ(actual.finish_reason, expected.finish_reason);
        used.trim();
    }
}

TEST(ChatSessionTest, TrimReleasesDraftAndAllowsReattachment)
{
    if (!device::has_cuda_device()) GTEST_SKIP();
    Configuration::instance().set(Device::CUDA, Type::BF16);
    const TemplateTokenizer tokenizer;
    Network network, draft;
    for (Network* model : {&network, &draft})
        prepare_constant_decoder(*model, 32, tokenizer.get_vocabulary_size(), tokenizer.id("A"));
    ChatSession session(network, tokenizer, make_plain_template(), 42);
    session.attach_draft_model(draft, 3);
    EXPECT_EQ(session.send("first", greedy_options(6)).content, string(6, 'A'));
    session.trim();
    EXPECT_EQ(session.send("second", greedy_options(6)).content, string(6, 'A'));
    session.trim();
    EXPECT_NO_THROW(session.attach_draft_model(draft, 3));
    EXPECT_EQ(session.send("third", greedy_options(6)).content, string(6, 'A'));
}

TEST(ChatSessionTest, SpeculativeGreedyFullAcceptanceMatchesBaseline)
{
    if (!device::has_cuda_device()) GTEST_SKIP();

    Configuration::instance().set(Device::CUDA, Type::BF16);

    const TemplateTokenizer tokenizer;
    const Index token_a = tokenizer.id("A");
    const Index vocabulary = tokenizer.get_vocabulary_size();

    Network baseline_network;
    Network speculative_network;
    Network matching_draft;
    prepare_constant_decoder(baseline_network, 16, vocabulary, token_a);
    prepare_constant_decoder(speculative_network, 16, vocabulary, token_a);
    prepare_constant_decoder(matching_draft, 16, vocabulary, token_a);

    ChatSession baseline(
        baseline_network, tokenizer,
        make_plain_template(), 42);
    ChatSession speculative(
        speculative_network, tokenizer,
        make_plain_template(), 42);
    speculative.attach_draft_model(matching_draft, 3);

    string streamed;
    const ChatOptions options = greedy_options(7);
    ChatResponse expected;
    ChatResponse actual;
    {
        device::CudaAllocationGrowthGuard no_growth(
            true,  false);
        expected = baseline.send("prompt", options);
        actual = speculative.send(
            "prompt", options,
            [&](const ChatDelta& delta)
            {
                EXPECT_EQ(delta.channel, GenerationChannel::Content);
                streamed += delta.text;
            });
    }

    expect_same_response(expected, actual);
    EXPECT_EQ(actual.content, string(7, 'A'));
    EXPECT_EQ(streamed, actual.content);
    EXPECT_EQ(actual.finish_reason, FinishReason::MaximumTokens);
}

TEST(ChatSessionTest, SpeculativeGreedyRejectsWrongDraftAndHonorsContext)
{
    if (!device::has_cuda_device()) GTEST_SKIP();

    Configuration::instance().set(Device::CUDA, Type::BF16);

    const TemplateTokenizer tokenizer;
    const Index token_a = tokenizer.id("A");
    const Index token_b = tokenizer.id("B");
    const Index vocabulary = tokenizer.get_vocabulary_size();

    Network baseline_network;
    Network speculative_network;
    Network rejecting_draft;
    prepare_constant_decoder(baseline_network, 6, vocabulary, token_a);
    prepare_constant_decoder(speculative_network, 6, vocabulary, token_a);
    prepare_constant_decoder(rejecting_draft, 6, vocabulary, token_b);

    ChatSession baseline(
        baseline_network, tokenizer,
        make_plain_template(), 42);
    ChatSession speculative(
        speculative_network, tokenizer,
        make_plain_template(), 42);
    speculative.attach_draft_model(rejecting_draft, 3);

    const ChatOptions options = greedy_options(10);
    const ChatResponse expected_first =
        baseline.send("first", options);
    const ChatResponse actual_first =
        speculative.send("first", options);
    expect_same_response(expected_first, actual_first);
    EXPECT_EQ(actual_first.content, string(5, 'A'));
    EXPECT_EQ(actual_first.finish_reason, FinishReason::ContextLimit);

    const ChatResponse expected_second =
        baseline.send("second", options);
    const ChatResponse actual_second =
        speculative.send("second", options);
    expect_same_response(expected_second, actual_second);
    EXPECT_EQ(actual_second.finish_reason, FinishReason::ContextLimit);
}

TEST(ChatSessionTest, SpeculativeStopInsideAcceptedBatchRestartsCleanly)
{
    if (!device::has_cuda_device()) GTEST_SKIP();

    Configuration::instance().set(Device::CUDA, Type::BF16);

    const TemplateTokenizer tokenizer;
    const Index token_a = tokenizer.id("A");
    const Index vocabulary = tokenizer.get_vocabulary_size();

    Network baseline_network;
    Network speculative_network;
    Network matching_draft;
    prepare_constant_decoder(baseline_network, 16, vocabulary, token_a);
    prepare_constant_decoder(speculative_network, 16, vocabulary, token_a);
    prepare_constant_decoder(matching_draft, 16, vocabulary, token_a);

    ChatSession baseline(
        baseline_network, tokenizer,
        make_plain_template(8, token_a), 42);
    ChatSession speculative(
        speculative_network, tokenizer,
        make_plain_template(8, token_a), 42);
    speculative.attach_draft_model(matching_draft, 3);

    const ChatOptions options = greedy_options(8);
    for (const string prompt : {"first", "second"})
    {
        SCOPED_TRACE(prompt);
        const ChatResponse expected = baseline.send(prompt, options);
        const ChatResponse actual = speculative.send(prompt, options);
        expect_same_response(expected, actual);
        EXPECT_EQ(actual.generated_tokens, 2);
        EXPECT_EQ(actual.control_tokens, 2);
        EXPECT_EQ(actual.finish_reason, FinishReason::Stop);
    }
}

TEST(ChatSessionTest, SpeculativeDraftRejectsInvalidConfiguration)
{
    if (!device::has_cuda_device()) GTEST_SKIP();

    Configuration::instance().set(Device::CUDA, Type::BF16);

    const TemplateTokenizer tokenizer;
    const Index token_a = tokenizer.id("A");
    const Index vocabulary = tokenizer.get_vocabulary_size();

    Network main_network;
    Network valid_draft;
    Network short_draft;
    Network wrong_vocabulary_draft;
    prepare_constant_decoder(main_network, 8, vocabulary, token_a);
    prepare_constant_decoder(valid_draft, 8, vocabulary, token_a);
    prepare_constant_decoder(short_draft, 7, vocabulary, token_a);
    prepare_constant_decoder(wrong_vocabulary_draft, 8, vocabulary - 1, Index(2));

    ChatSession session(
        main_network, tokenizer,
        make_plain_template(), 42);

    EXPECT_THROW(session.attach_draft_model(valid_draft, 0),
                 runtime_error);
    EXPECT_THROW(session.attach_draft_model(short_draft, 2),
                 runtime_error);
    EXPECT_THROW(
        session.attach_draft_model(wrong_vocabulary_draft, 2),
        runtime_error);

    session.attach_draft_model(valid_draft, 2);
    const ChatResponse response =
        session.send("valid", greedy_options(3));
    EXPECT_EQ(response.content, string(3, 'A'));
}

// Attaching a draft warms the verification pass up on the target's KV cache.
// It must not overwrite the conversation the next turn reuses.
TEST(ChatSessionTest, DraftAttachedMidConversationKeepsTheCachedPrefix)
{
    if (!device::has_cuda_device()) GTEST_SKIP();
    Configuration::instance().set(Device::CUDA, Type::BF16);
    set_seed(42);
    const TemplateTokenizer tokenizer;
    Qwen3 network(256, tokenizer.get_vocabulary_size() - 1, 32, 1, 4, 2, 8, 64);
    Qwen3 draft(256, tokenizer.get_vocabulary_size() - 1, 32, 1, 4, 2, 8, 64);
    for (Qwen3* model : {&network, &draft})
    {
        model->set_parameters_random();
        model->upload_parameters_for_inference();
    }
    ChatSession used(network, tokenizer, make_text_template(), 42);
    ChatSession reference(network, tokenizer, make_text_template(), 42);

    // A repetition penalty keeps both turns off the speculative path, so both
    // sessions run the same kernels and only the KV cache can tell them apart.
    ChatOptions options = greedy_options(6);
    options.sampling->repetition_penalty = 1.1f;

    expect_same_response(reference.send("first turn", options), used.send("first turn", options));
    used.attach_draft_model(draft, 3);
    const ChatResponse expected = reference.send("second", options);
    const ChatResponse actual = used.send("second", options);
    expect_same_response(expected, actual);
    EXPECT_LT(actual.prefill_tokens, actual.prompt_tokens);
    EXPECT_EQ(opennn_test::logits_row(used.get_decode_propagation(), 0),
              opennn_test::logits_row(reference.get_decode_propagation(), 0));
}

// Speculative decoding grows the target and draft KV caches as the plain path
// does, instead of committing the whole context when the draft is attached.
TEST(ChatSessionTest, SpeculativeSessionGrowsKvCachesOnDemand)
{
    if (!device::has_cuda_device()) GTEST_SKIP();
    Configuration::instance().set(Device::CUDA, Type::BF16);
    set_seed(42);
    const TemplateTokenizer tokenizer;
    Qwen3 network(2304, tokenizer.get_vocabulary_size() - 1, 32, 1, 4, 2, 8, 64);
    Qwen3 draft(2304, tokenizer.get_vocabulary_size() - 1, 32, 1, 4, 2, 8, 64);
    for (Qwen3* model : {&network, &draft})
    {
        model->set_parameters_random();
        model->upload_parameters_for_inference();
    }
    ChatSession session(network, tokenizer, make_text_template(), 42);

    // One layer with 2 KV heads of 8: a token's keys and values take 2 * 16 bf16.
    const Index token_bytes = 2 * 16 * Index(sizeof(uint16_t));
    session.attach_draft_model(draft, 3);
    EXPECT_EQ(kv_cache_bytes(session), 1024 * token_bytes);

    // 760 prompt tokens plus 256 fit the first 1024-token bucket, so the send
    // does not grow it; 300 tokens cross it inside the speculative loop, where
    // the draft would throw if its cache were not grown too.
    const ChatResponse response = session.send(string(758, 'a'), greedy_options(300));
    EXPECT_EQ(response.prompt_tokens, 760);
    EXPECT_EQ(response.generated_tokens, 300);
    EXPECT_EQ(response.finish_reason, FinishReason::MaximumTokens);
    EXPECT_EQ(kv_cache_bytes(session), 2048 * token_bytes);
}
#endif
