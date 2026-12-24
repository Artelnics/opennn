// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/core/opennn_types.h"

namespace opennn
{

class Network;
#ifndef OPENNN_NO_VISION
class TextGenerationNetwork;
#endif
class TokenizerOperator;
#ifndef OPENNN_NO_VISION
class Transformer;
#endif
struct ForwardPropagation;

enum class ReasoningMode
{
    Automatic,
    Enabled,
    Disabled
};

enum class GenerationChannel
{
    Reasoning,
    Content
};

enum class FinishReason
{
    Stop,
    MaximumTokens,
    ContextLimit
};

enum class ChatRole
{
    System,
    User,
    Assistant
};

struct SamplingConfig
{
    float temperature = 1.0f;
    Index top_k = 0;
    float top_p = 1.0f;
    float repetition_penalty = 1.0f;
    Index maximum_tokens = 0;
};

Index sample_token(VectorR& probabilities,
                   const SamplingConfig&,
                   const vector<Index>& history);

struct ChatMessage
{
    ChatRole role = ChatRole::User;
    string content;
};

struct ChatOptions
{
    ReasoningMode reasoning_mode = ReasoningMode::Automatic;
    optional<SamplingConfig> sampling;
};

struct ChatDelta
{
    GenerationChannel channel = GenerationChannel::Content;
    string text;
};

using ChatCallback = function<void(const ChatDelta&)>;

struct ChatResponse
{
    string reasoning;
    string content;

    FinishReason finish_reason = FinishReason::MaximumTokens;

    Index prompt_tokens = 0;
    Index prefill_tokens = 0;
    Index generated_tokens = 0;
    Index reasoning_tokens = 0;
    Index content_tokens = 0;
    Index control_tokens = 0;

    double prefill_milliseconds = 0.0;
    double decode_milliseconds = 0.0;
};

struct GenerationParserSpec
{
    GenerationChannel initial_channel = GenerationChannel::Content;
    vector<Index> reasoning_start;
    vector<Index> reasoning_end;
    vector<vector<Index>> stop_sequences;
};

class ChatTemplate final
{
public:
    using RenderPrompt = function<vector<Index>(const vector<ChatMessage>&, ReasoningMode, const TokenizerOperator&)>;
    using MakeParserSpec = function<GenerationParserSpec(ReasoningMode, const TokenizerOperator&)>;

    // Both callbacks receive a resolved mode. A reasoning profile enables reasoning support.
    ChatTemplate(RenderPrompt, MakeParserSpec, SamplingConfig direct = {},
                 optional<SamplingConfig> reasoning = nullopt,
                 ReasoningMode default_mode = ReasoningMode::Disabled);
    static ChatTemplate qwen3();

    bool supports_reasoning() const noexcept { return reasoning_sampling.has_value(); }
    ReasoningMode default_reasoning_mode() const noexcept { return default_mode; }
    ReasoningMode resolve_reasoning_mode(ReasoningMode) const;
    SamplingConfig default_sampling(ReasoningMode) const;
    vector<Index> render(const vector<ChatMessage>& messages, ReasoningMode mode,
                         const TokenizerOperator& tokenizer) const
    {
        return render_prompt(messages, resolve_reasoning_mode(mode), tokenizer);
    }
    GenerationParserSpec parser_spec(ReasoningMode mode, const TokenizerOperator& tokenizer) const
    {
        return make_parser_spec(resolve_reasoning_mode(mode), tokenizer);
    }

private:
    RenderPrompt render_prompt;
    MakeParserSpec make_parser_spec;
    SamplingConfig direct_sampling;
    optional<SamplingConfig> reasoning_sampling;
    ReasoningMode default_mode;
};

class GenerationParser
{
public:
    GenerationParser(const TokenizerOperator&,
                     const GenerationParserSpec&);

    bool push(Index, const ChatCallback& = {});
    void finish(const ChatCallback& = {});

    const string& get_reasoning() const noexcept { return reasoning_state.text; }
    const string& get_content() const noexcept { return content_state.text; }

    Index get_reasoning_tokens() const noexcept { return reasoning_tokens; }
    Index get_content_tokens() const noexcept { return content_tokens; }
    Index get_control_tokens() const noexcept { return control_tokens; }

private:
    struct ChannelState
    {
        vector<Index> ids;
        string text;
        string tail;
    };

    bool process_pending(const ChatCallback&, bool flush);
    void append_data_token(Index, const ChatCallback&);
    void emit_stable_delta(GenerationChannel, const ChatCallback&);
    ChannelState& channel_state(GenerationChannel) noexcept;

    const TokenizerOperator* tokenizer = nullptr;
    GenerationParserSpec spec;
    GenerationChannel channel = GenerationChannel::Content;
    bool incremental = false;
    vector<Index> pending;
    bool stopped = false;

    ChannelState reasoning_state;
    ChannelState content_state;
    Index reasoning_tokens = 0;
    Index content_tokens = 0;
    Index control_tokens = 0;
};

class ChatSession
{
public:

    static constexpr Index PREFILL_BLOCK_SIZE = 1024;

#ifndef OPENNN_NO_VISION
    explicit ChatSession(Transformer&);
    explicit ChatSession(TextGenerationNetwork&);
#endif

    ChatSession(Network&,
                const TokenizerOperator&,
                ChatTemplate,
                unsigned long long seed = 0);
    ~ChatSession();

    ChatSession(const ChatSession&) = delete;
    ChatSession& operator=(const ChatSession&) = delete;

    ChatResponse send(string_view user_message,
                      const ChatOptions& = {},
                      const ChatCallback& = {});

    void attach_draft_model(Network&, Index draft_tokens = 4);

    void chat(const ChatOptions& = {});

    void set_messages(const vector<ChatMessage>&);
    const vector<ChatMessage>& get_messages() const noexcept;
    void clear();
    // Release GPU execution storage without discarding conversation or RNG.
    // Classic sessions retain their existing allocation policy.
    void trim();

    ReasoningMode resolve_reasoning_mode(ReasoningMode) const;
    SamplingConfig default_sampling(ReasoningMode) const;

    const ForwardPropagation& get_decode_propagation() const;

private:
    struct Impl;
    unique_ptr<Impl> impl;
};

}
