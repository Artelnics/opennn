// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/network/layers/tokenizer_layer.h"

#include "opennn/network/layers/layer_registry.h"
#include "opennn/core/json.h"

namespace opennn
{

Tokenizer::Tokenizer(const Shape& new_input_shape,
                     const string& new_label,
                     const VariableRole new_variable_role)
    : Layer(LayerType::Tokenizer, Trainability::Untrainable)
{
    set_input_shape(new_input_shape);
    set_label(new_label);
    variable_role = new_variable_role;
}

void Tokenizer::set_tokenizer(unique_ptr<TextTokenizer> new_tokenizer)
{
    tokenizer = std::move(new_tokenizer);
}

void Tokenizer::set_vocabulary(const vector<string>& new_vocabulary)
{
    if (!tokenizer) set_tokenizer(make_unique<WordLevelTokenizer>());

    // A word-level tokenizer takes its unknown and framing ids from the
    // positions of its reserved tokens, and id 0 is padding, so the vocabulary
    // must begin with those tokens.
    if (dynamic_cast<const WordLevelTokenizer*>(tokenizer.get()))
    {
        const vector<string>& reserved = tokenizer->get_reserved_tokens();
        const auto mismatch = ranges::mismatch(reserved, new_vocabulary).in1;
        throw_if(mismatch != reserved.end(),
                 "Tokenizer::set_vocabulary: a word-level vocabulary must begin with its reserved tokens; entry {} must be \"{}\".",
                 distance(reserved.begin(), mismatch), *mismatch);
    }

    tokenizer->set_vocabulary(new_vocabulary);
}

const vector<string>& Tokenizer::get_vocabulary() const
{
    static const vector<string> empty_vocabulary;

    return tokenizer ? tokenizer->get_vocabulary() : empty_vocabulary;
}

const TextTokenizer::VocabularyMap& Tokenizer::get_vocabulary_map() const
{
    static const TextTokenizer::VocabularyMap empty_vocabulary_map;

    return tokenizer ? tokenizer->get_vocabulary_map() : empty_vocabulary_map;
}

void Tokenizer::read_JSON_body(const Json* tokenizer_layer_element)
{
    const VariableRole fallback_role = label == "decoder_tokenizer"
                                     ? VariableRole::Decoder
                                     : VariableRole::Input;
    variable_role = string_to_variable_role(
        read_json_string(tokenizer_layer_element, "Role",
                         variable_role_to_string(fallback_role)));

    if (tokenizer_layer_element->has("TokenizerKind"))
        set_tokenizer(make_text_tokenizer(read_json_string(tokenizer_layer_element, "TokenizerKind")));
    if (tokenizer) tokenizer->from_JSON(tokenizer_layer_element);
}

void Tokenizer::write_JSON_body(Json& json) const
{
    json.set("Role", variable_role_to_string(variable_role));

    if (tokenizer)
    {
        json.set("TokenizerKind", tokenizer->get_kind());
        tokenizer->to_JSON(json);
    }
}

}
