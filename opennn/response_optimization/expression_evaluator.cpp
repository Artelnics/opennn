// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/core/pch.h"
#include "opennn/response_optimization/expression_evaluator.h"
#include "opennn/network/network.h"
#include "opennn/network/layers/layer_registry.h"
#include "opennn/network/layers/scaling_layer.h"
#include "opennn/core/string_utilities.h"
#include "opennn/core/variable.h"

#include <cctype>

namespace opennn
{

namespace
{

struct ExpressionNode;
using ExpressionNodePtr = unique_ptr<ExpressionNode>;


constexpr Index max_nesting_depth = 256;

constexpr Index max_operation_depth = 512;

constexpr Index max_logic_nodes = Index(1) << 16;

// What a Logic operation does, held in its index: conjoin two signed values, give the slope of that
// conjunction in its first value, or end a comparison. One more marks the quadratic R-function for the first
// two and a strict inequality for the last.
constexpr int logic_conjunction = 0;
constexpr int logic_slope = 2;
constexpr int logic_comparison = 4;


string abbreviate(const string& expression)
{
    constexpr size_t limit = 80;

    if (expression.size() <= limit) return expression;

    size_t cut = limit;

    while (cut > 0 && (static_cast<unsigned char>(expression[cut]) & 0xC0) == 0x80)
        --cut;

    return expression.substr(0, cut) + "...";
}


bool has_column(const vector<pair<string, Index>>& columns, const string& name)
{
    return ranges::any_of(columns, [&](const auto& column) { return column.first == name; });
}


struct ExpressionNode
{
    ExpressionOp::Kind kind = ExpressionOp::Kind::PushConst;
    float constant = 0.0f;
    Index index = 0;

    vector<ExpressionNodePtr> children;

    Index depth = 1;
};


ExpressionNodePtr make_const(const float value)
{
    auto node = make_unique<ExpressionNode>();
    node->kind = ExpressionOp::Kind::PushConst;
    node->constant = value;

    return node;
}


optional<float> as_constant(const ExpressionNode& node)
{
    if (node.kind == ExpressionOp::Kind::PushConst)
        return node.constant;

    return nullopt;
}


ExpressionNodePtr make_variable(const ExpressionOp::Kind kind, const Index index)
{
    auto node = make_unique<ExpressionNode>();
    node->kind = kind;
    node->index = index;

    return node;
}


void check_operation_depth(const ExpressionNode& node)
{
    throw_if(node.depth > max_operation_depth,
             format("ExpressionParser: the expression chains more than {} operations",
                    max_operation_depth));
}


ExpressionNodePtr make_binary(const ExpressionOp::Kind kind, ExpressionNodePtr left, ExpressionNodePtr right)
{
    auto node = make_unique<ExpressionNode>();
    node->kind = kind;
    node->depth = 1 + max(left->depth, right->depth);
    node->children.reserve(2);
    node->children.push_back(move(left));
    node->children.push_back(move(right));

    return node;
}


ExpressionNodePtr make_call(const ExpressionOp::Kind function, ExpressionNodePtr argument)
{
    auto node = make_unique<ExpressionNode>();
    node->kind = function;
    node->depth = 1 + argument->depth;
    node->children.push_back(move(argument));

    return node;
}


ExpressionNodePtr make_neg(ExpressionNodePtr operand)
{
    if (const optional<float> constant = as_constant(*operand))
        return make_const(-*constant);

    auto node = make_unique<ExpressionNode>();
    node->kind = ExpressionOp::Kind::Neg;
    node->depth = 1 + operand->depth;
    node->children.push_back(move(operand));

    return node;
}


ExpressionNodePtr make_add(ExpressionNodePtr left, ExpressionNodePtr right)
{
    const optional<float> left_constant = as_constant(*left);
    const optional<float> right_constant = as_constant(*right);

    if (left_constant && right_constant) return make_const(*left_constant + *right_constant);
    if (left_constant == 0.0f) return right;
    if (right_constant == 0.0f) return left;

    return make_binary(ExpressionOp::Kind::Add, move(left), move(right));
}


ExpressionNodePtr make_sub(ExpressionNodePtr left, ExpressionNodePtr right)
{
    const optional<float> left_constant = as_constant(*left);
    const optional<float> right_constant = as_constant(*right);

    if (left_constant && right_constant) return make_const(*left_constant - *right_constant);
    if (right_constant == 0.0f) return left;
    if (left_constant == 0.0f) return make_neg(move(right));

    return make_binary(ExpressionOp::Kind::Sub, move(left), move(right));
}


ExpressionNodePtr make_mul(ExpressionNodePtr left, ExpressionNodePtr right)
{
    const optional<float> left_constant = as_constant(*left);
    const optional<float> right_constant = as_constant(*right);

    if (left_constant == 0.0f || right_constant == 0.0f) return make_const(0.0f);
    if (left_constant && right_constant) return make_const(*left_constant * *right_constant);
    if (left_constant == 1.0f) return right;
    if (right_constant == 1.0f) return left;

    return make_binary(ExpressionOp::Kind::Mul, move(left), move(right));
}


ExpressionNodePtr make_div(ExpressionNodePtr left, ExpressionNodePtr right)
{
    const optional<float> left_constant = as_constant(*left);
    const optional<float> right_constant = as_constant(*right);

    if (left_constant == 0.0f) return make_const(0.0f);
    if (right_constant == 1.0f) return left;
    if (left_constant && right_constant && *right_constant != 0.0f)
        return make_const(*left_constant / *right_constant);

    return make_binary(ExpressionOp::Kind::Div, move(left), move(right));
}


ExpressionNodePtr make_pow(ExpressionNodePtr base, ExpressionNodePtr exponent)
{
    const optional<float> base_constant = as_constant(*base);
    const optional<float> exponent_constant = as_constant(*exponent);

    if (exponent_constant == 0.0f) return make_const(1.0f);
    if (exponent_constant == 1.0f) return base;
    if (base_constant && exponent_constant) return make_const(pow(*base_constant, *exponent_constant));

    return make_binary(ExpressionOp::Kind::Pow, move(base), move(exponent));
}


ExpressionNodePtr clone(const ExpressionNode& node)
{
    auto copy = make_unique<ExpressionNode>();
    copy->kind = node.kind;
    copy->constant = node.constant;
    copy->index = node.index;
    copy->depth = node.depth;

    copy->children.reserve(node.children.size());

    for (const ExpressionNodePtr& child : node.children)
        copy->children.push_back(clone(*child));

    return copy;
}


Index count_nodes(const ExpressionNode& node)
{
    Index count = 1;

    for (const ExpressionNodePtr& child : node.children)
        count += count_nodes(*child);

    return count;
}


ExpressionNodePtr make_logic(const int operation, ExpressionNodePtr first, ExpressionNodePtr second = {},
                             const float constant = 0.0f)
{
    ExpressionNodePtr node = second ? make_binary(ExpressionOp::Kind::Logic, move(first), move(second))
                                    : make_call(ExpressionOp::Kind::Logic, move(first));
    node->index = operation;
    node->constant = constant;

    check_operation_depth(*node);

    return node;
}


struct FunctionEntry
{
    string_view name;
    size_t arity;
    ExpressionOp::Kind operation;
};


constexpr FunctionEntry FUNCTIONS[] =
{
    { "sqrt", 1, ExpressionOp::Kind::Sqrt },
    { "exp",  1, ExpressionOp::Kind::Exp  },
    { "log",  1, ExpressionOp::Kind::Log  },
    { "abs",  1, ExpressionOp::Kind::Abs  },
    { "sin",  1, ExpressionOp::Kind::Sin  },
    { "cos",  1, ExpressionOp::Kind::Cos  },
    { "tan",  1, ExpressionOp::Kind::Tan  },
    { "min",  2, ExpressionOp::Kind::Min  },
    { "max",  2, ExpressionOp::Kind::Max  },
    { "pow",  2, ExpressionOp::Kind::Pow  }
};


const FunctionEntry* find_function(const string& name)
{
    for (const FunctionEntry& entry : FUNCTIONS)
        if (entry.name == name) return &entry;

    return nullptr;
}


struct Token
{
    enum class Kind { Number, Identifier, QuotedIdentifier, Operator, LeftParen, RightParen, LeftBracket, RightBracket,
                      Comma, Semicolon, Comparison, Text, End };

    Kind kind = Kind::End;
    string text;
    float number = 0.0f;
    size_t position = 0;
};


struct Lexer
{
    vector<Token> tokens;
    size_t cursor = 0;

    // A logic formula also holds comparisons and, as in Excel, text in double quotes.
    explicit Lexer(const string& source, const bool logic = false)
    {
        tokens.reserve(source.size() / 2 + 1);

        size_t position = 0;

        while (position < source.size())
        {
            const char character = source[position];

            if (isspace(static_cast<unsigned char>(character)))
            {
                ++position;
                continue;
            }

            Token token;
            token.position = position;

            if (character == '`' || (logic && character == '"'))
            {
                token.kind = character == '`' ? Token::Kind::QuotedIdentifier : Token::Kind::Text;
                token.text = read_quoted(source, position);
                throw_if(token.kind == Token::Kind::QuotedIdentifier && token.text.empty(),
                         "ExpressionParser: quoted variable names cannot be empty.");
                tokens.push_back(move(token));
                continue;
            }

            if (logic && string_view("<>=!").find(character) != string_view::npos)
            {
                token.kind = Token::Kind::Comparison;
                token.text = read_comparison(source, position);
                tokens.push_back(move(token));
                continue;
            }

            if (isdigit(static_cast<unsigned char>(character))
            || (character == '.'
            && position + 1 < source.size()
            && isdigit(static_cast<unsigned char>(source[position + 1]))))
            {
                const size_t token_start = position;

                while (position < source.size()
                    && (isdigit(static_cast<unsigned char>(source[position])) || source[position] == '.'))
                    ++position;

                if (position < source.size() && (source[position] == 'e' || source[position] == 'E'))
                {
                    ++position;
                    if (position < source.size() && (source[position] == '+' || source[position] == '-'))
                        ++position;

                    while (position < source.size() && isdigit(static_cast<unsigned char>(source[position])))
                        ++position;
                }

                token.kind = Token::Kind::Number;
                token.text = source.substr(token_start, position - token_start);
                token.number = parse_float(token.text, "ExpressionParser: numeric literal");
                tokens.push_back(move(token));
                continue;
            }

            if (isalpha(static_cast<unsigned char>(character)) || character == '_')
            {
                const size_t token_start = position;

                while (position < source.size()
                    && (isalnum(static_cast<unsigned char>(source[position]))
                     || source[position] == '_'
                     || source[position] == '.'))
                    ++position;

                token.kind = Token::Kind::Identifier;
                token.text = source.substr(token_start, position - token_start);
                tokens.push_back(move(token));
                continue;
            }

            ++position;

            switch (character)
            {
            case '(': token.kind = Token::Kind::LeftParen;  token.text = "("; break;
            case ')': token.kind = Token::Kind::RightParen; token.text = ")"; break;
            case '[': token.kind = Token::Kind::LeftBracket;  token.text = "["; break;
            case ']': token.kind = Token::Kind::RightBracket; token.text = "]"; break;
            case ',': token.kind = Token::Kind::Comma;      token.text = ","; break;
            case ';': token.kind = Token::Kind::Semicolon;  token.text = ";"; break;
            case '+': case '-': case '*': case '/': case '^':
                token.kind = Token::Kind::Operator;
                token.text = string(1, character);
                break;
            default:
                if (static_cast<unsigned char>(character) >= 0x80)
                    throw runtime_error(format("ExpressionParser: unexpected character at position {}: "
                                               "the expression contains a character that is not valid",
                                               position - 1));

                throw runtime_error(format("ExpressionParser: unexpected character '{}' at position {}",
                                           character, position - 1));
            }

            tokens.push_back(move(token));
        }

        Token end_token;
        end_token.kind = Token::Kind::End;
        end_token.position = source.size();
        tokens.push_back(move(end_token));
    }

    // The text between the quote at position and the next one; a doubled quote stands for the quote itself.
    static string read_quoted(const string& source, size_t& position)
    {
        const size_t start = position;
        const char quote = source[position++];
        string text;

        while (position < source.size())
        {
            const char current = source[position++];

            if (current != quote)
                text += current;
            else if (position < source.size() && source[position] == quote)
                text += source[position++];
            else
                return text;
        }

        throw runtime_error(format("ExpressionParser: unclosed {} at position {}",
                                   quote == '`' ? "quoted variable" : "text", start));
    }

    // A comparison symbol, with = read as == and <> as !=.
    static string read_comparison(const string& source, size_t& position)
    {
        const size_t start = position;
        string symbol(1, source[position++]);

        if (position < source.size() && (source[position] == '=' || (symbol == "<" && source[position] == '>')))
            symbol += source[position++];

        throw_if(symbol == "!", format("ExpressionParser: unexpected character '!' at position {}", start));

        return symbol == "=" ? "==" : symbol == "<>" ? "!=" : symbol;
    }

    const Token& peek() const { return tokens[cursor]; }
    const Token& consume() { return tokens[cursor++]; }
};


struct Parser
{
    Lexer& lexer;
    const vector<pair<string, Index>>& input_columns;
    const vector<pair<string, Index>>& output_columns;

    Index nesting = 0;

    struct NestingGuard
    {
        explicit NestingGuard(Index& counter) : level(counter)
        {
            throw_if(level >= max_nesting_depth,
                     format("ExpressionParser: the expression nests more than {} levels deep",
                            max_nesting_depth));

            ++level;
        }

        ~NestingGuard() { --level; }

        Index& level;
    };

    ExpressionNodePtr parse_binary(ExpressionNodePtr (Parser::*parse_operand)(),
                                   string_view operators,
                                   ExpressionOp::Kind first_kind,
                                   ExpressionOp::Kind second_kind)
    {
        ExpressionNodePtr left_node = (this->*parse_operand)();

        while (true)
        {
            const Token& next_token = lexer.peek();

            if (next_token.kind != Token::Kind::Operator) break;
            const size_t operation = operators.find(next_token.text);
            if (operation == string_view::npos) break;

            lexer.consume();
            ExpressionNodePtr right_node = (this->*parse_operand)();

            left_node = make_binary((operation == 0) ? first_kind : second_kind,
                                    move(left_node),
                                    move(right_node));

            check_operation_depth(*left_node);
        }

        return left_node;
    }

    ExpressionNodePtr parse_expression()
    {
        const NestingGuard guard(nesting);

        return parse_binary(&Parser::parse_term, "+-",
                            ExpressionOp::Kind::Add, ExpressionOp::Kind::Sub);
    }

    ExpressionNodePtr parse_term()
    {
        return parse_binary(&Parser::parse_factor, "*/",
                            ExpressionOp::Kind::Mul, ExpressionOp::Kind::Div);
    }

    ExpressionNodePtr parse_factor()
    {
        ExpressionNodePtr left_node = parse_unary();

        const Token& next_token = lexer.peek();

        if (next_token.kind == Token::Kind::Operator && next_token.text == "^")
        {
            lexer.consume();

            const NestingGuard guard(nesting);

            return make_binary(ExpressionOp::Kind::Pow, move(left_node), parse_factor());
        }

        return left_node;
    }

    ExpressionNodePtr parse_unary()
    {
        const Token& next_token = lexer.peek();

        if (next_token.kind == Token::Kind::Operator
         && (next_token.text == "-" || next_token.text == "+"))
        {
            lexer.consume();

            const NestingGuard guard(nesting);

            ExpressionNodePtr operand = parse_unary();

            if (next_token.text == "-")
                return make_neg(move(operand));

            return operand;
        }

        return parse_primary();
    }

    ExpressionNodePtr parse_primary()
    {
        const Token& token = lexer.consume();

        if (token.kind == Token::Kind::Number)
            return make_const(token.number);

        if (token.kind == Token::Kind::LeftParen)
        {
            ExpressionNodePtr inner_node = parse_expression();

            const Token& closing_token = lexer.consume();

            throw_if(closing_token.kind != Token::Kind::RightParen,
                     format("ExpressionParser: expected ')' at position {}", closing_token.position));

            return inner_node;
        }

        if (token.kind == Token::Kind::Identifier || token.kind == Token::Kind::QuotedIdentifier)
        {
            if (token.kind == Token::Kind::Identifier && lexer.peek().kind == Token::Kind::LeftParen)
                return parse_call(token.text);

            const string name = lexer.peek().kind == Token::Kind::LeftBracket ? parse_time_index(token.text) : token.text;

            for (const auto& named_column : input_columns)
                if (named_column.first == name)
                    return make_variable(ExpressionOp::Kind::PushInput, named_column.second);

            for (const auto& named_column : output_columns)
                if (named_column.first == name)
                    return make_variable(ExpressionOp::Kind::PushOutput, named_column.second);

            throw runtime_error(format("ExpressionParser: unknown identifier '{}' "
                                       "(not a registered input, output, or supported function)",
                                       name));
        }

        throw runtime_error(format("ExpressionParser: unexpected token '{}' at position {}",
                                   token.text, token.position));
    }

    // x[t] is the newest step of input x in a forecasting window (x_lag<p-1>) and x[t-k] the one k steps
    // before it; y[t+k] is target y forecast k steps ahead (y_ahead_t<k>).
    string parse_time_index(const string& name)
    {
        lexer.consume();

        const Token& time = lexer.consume();

        throw_if(time.kind != Token::Kind::Identifier || time.text != "t",
                 format("ExpressionParser: the time index of '{}' must start with t, as in {}[t-1]", name, name));

        Index offset = 0;

        if (const Token& sign = lexer.peek(); sign.kind == Token::Kind::Operator && (sign.text == "+" || sign.text == "-"))
        {
            lexer.consume();

            const Token& steps = lexer.consume();

            throw_if(steps.kind != Token::Kind::Number || steps.number < 1.0f || steps.number != floor(steps.number)
                  || steps.number > float(numeric_limits<int>::max()),
                     format("ExpressionParser: the time index of '{}' needs a whole number of steps", name));

            offset = sign.text == "+" ? Index(steps.number) : -Index(steps.number);
        }

        throw_if(lexer.consume().kind != Token::Kind::RightBracket,
                 format("ExpressionParser: expected ']' after the time index of '{}'", name));

        if (offset > 0) return name + "_ahead_t" + to_string(offset);

        Index newest_lag = -1;

        while (has_column(input_columns, name + "_lag" + to_string(newest_lag + 1)))
            newest_lag++;

        throw_if(newest_lag + offset < 0,
                 format("ExpressionParser: '{}[t{}]' is not in the input window", name, offset == 0 ? "" : to_string(offset)));

        return name + "_lag" + to_string(newest_lag + offset);
    }

    ExpressionNodePtr parse_call(const string& name)
    {
        lexer.consume();

        vector<ExpressionNodePtr> arguments;

        if (lexer.peek().kind != Token::Kind::RightParen)
        {
            arguments.push_back(parse_expression());

            while (lexer.peek().kind == Token::Kind::Comma)
            {
                lexer.consume();
                arguments.push_back(parse_expression());
            }
        }

        const Token& closing_token = lexer.consume();

        throw_if(closing_token.kind != Token::Kind::RightParen,
                 format("ExpressionParser: expected ')' in call to '{}'", name));

        const FunctionEntry* entry = find_function(name);

        throw_if(!entry, format("ExpressionParser: unknown function '{}'", name));

        throw_if(arguments.size() != entry->arity,
                 format("ExpressionParser: function '{}' expects {} argument{}, got {}",
                        name, entry->arity, entry->arity == 1 ? "" : "s", arguments.size()));

        if (entry->operation == ExpressionOp::Kind::Pow)
            return make_pow(move(arguments[0]), move(arguments[1]));

        auto call = make_unique<ExpressionNode>();
        call->kind = entry->operation;
        call->children = move(arguments);

        return call;
    }
};


struct LinearForm
{
    bool is_linear = true;
    unordered_map<Index, float> input_terms;
    unordered_map<Index, float> output_terms;
    float constant = 0.0f;

    bool is_constant() const { return input_terms.empty() && output_terms.empty(); }
};


void accumulate_into(unordered_map<Index, float>& destination,
                     const unordered_map<Index, float>& source,
                     const float scaling)
{
    for (const auto& [column, coefficient] : source)
        destination[column] += scaling * coefficient;
}


void scale_terms_in_place(unordered_map<Index, float>& terms, const float scaling)
{
    for (auto& [column, coefficient] : terms)
        coefficient *= scaling;
}

static LinearForm scaled_linear_form(LinearForm form, float scaling)
{
    form.constant *= scaling;
    scale_terms_in_place(form.input_terms, scaling);
    scale_terms_in_place(form.output_terms, scaling);
    return form;
}


LinearForm combine_linear_forms(const ExpressionOp::Kind kind, LinearForm left_form, LinearForm right_form)
{
    using enum ExpressionOp::Kind;

    LinearForm result;

    if (kind == Add || kind == Sub)
    {
        const float sign = (kind == Add) ? 1.0f : -1.0f;
        left_form.constant += sign * right_form.constant;
        accumulate_into(left_form.input_terms, right_form.input_terms, sign);
        accumulate_into(left_form.output_terms, right_form.output_terms, sign);
        return left_form;
    }

    if (kind == Mul)
    {
        if (left_form.is_constant())
            return scaled_linear_form(move(right_form), left_form.constant);

        if (right_form.is_constant())
            return scaled_linear_form(move(left_form), right_form.constant);

        result.is_linear = false;
        return result;
    }

    if (kind == Div)
    {
        if (!right_form.is_constant() || abs(right_form.constant) < EPSILON)
        {
            result.is_linear = false;
            return result;
        }

        return scaled_linear_form(move(left_form), 1.0f / right_form.constant);
    }

    if (left_form.is_constant() && right_form.is_constant())
    {
        result.constant = pow(left_form.constant, right_form.constant);
        return result;
    }

    if (right_form.is_constant() && right_form.constant == 1.0f)
        return left_form;

    if (right_form.is_constant() && right_form.constant == 0.0f)
    {
        result.constant = 1.0f;
        return result;
    }

    result.is_linear = false;
    return result;
}


LinearForm analyze_linear(const ExpressionNode& node)
{
    LinearForm result;

    switch (node.kind)
    {
        using enum ExpressionOp::Kind;
    case PushConst:
        result.constant = node.constant;
        return result;

    case PushInput:
        result.input_terms[node.index] = 1.0f;
        return result;

    case PushOutput:
        result.output_terms[node.index] = 1.0f;
        return result;

    case Neg:
    {
        LinearForm child_form = analyze_linear(*node.children[0]);
        if (!child_form.is_linear) { result.is_linear = false; return result; }
        return scaled_linear_form(move(child_form), -1.0f);
    }

    case Add:
    case Sub:
    case Mul:
    case Div:
    case Pow:
    {
        LinearForm left_form = analyze_linear(*node.children[0]);
        if (!left_form.is_linear) return left_form;
        LinearForm right_form = analyze_linear(*node.children[1]);
        if (!right_form.is_linear) return right_form;

        return combine_linear_forms(node.kind, move(left_form), move(right_form));
    }

    case Sqrt: case Exp: case Log: case Abs:
    case Sin: case Cos: case Tan: case Min: case Max: case Logic:
        result.is_linear = false;
        return result;
    }

    result.is_linear = false;
    return result;
}


void collect_variable_references(const ExpressionNode& node,
                                 set<Index>& input_references,
                                 set<Index>& output_references)
{
    if (node.kind == ExpressionOp::Kind::PushInput)  { input_references.insert(node.index);  return; }
    if (node.kind == ExpressionOp::Kind::PushOutput) { output_references.insert(node.index); return; }

    for (const ExpressionNodePtr& child : node.children)
        collect_variable_references(*child, input_references, output_references);
}


ExpressionNodePtr differentiate_call(const ExpressionNode& node, const Index wrt_index,
                                     const ExpressionOp::Kind variable_kind);

ExpressionNodePtr differentiate_logic(const ExpressionNode& node, const Index wrt_index,
                                      const ExpressionOp::Kind variable_kind);


ExpressionNodePtr differentiate(const ExpressionNode& node, const Index wrt_index,
                                const ExpressionOp::Kind variable_kind)
{
    switch (node.kind)
    {
        using enum ExpressionOp::Kind;
    case PushConst:
        return make_const(0.0f);

    case PushInput:
    case PushOutput:
        return make_const(node.kind == variable_kind && node.index == wrt_index ? 1.0f : 0.0f);

    case Neg:
        return make_neg(differentiate(*node.children[0], wrt_index, variable_kind));

    case Add:
        return make_add(differentiate(*node.children[0], wrt_index, variable_kind),
                        differentiate(*node.children[1], wrt_index, variable_kind));

    case Sub:
        return make_sub(differentiate(*node.children[0], wrt_index, variable_kind),
                        differentiate(*node.children[1], wrt_index, variable_kind));

    case Mul:
    {
        ExpressionNodePtr left_derivative = differentiate(*node.children[0], wrt_index, variable_kind);
        ExpressionNodePtr right_derivative = differentiate(*node.children[1], wrt_index, variable_kind);

        return make_add(make_mul(move(left_derivative), clone(*node.children[1])),
                        make_mul(clone(*node.children[0]), move(right_derivative)));
    }

    case Div:
    {
        ExpressionNodePtr left_derivative = differentiate(*node.children[0], wrt_index, variable_kind);
        ExpressionNodePtr right_derivative = differentiate(*node.children[1], wrt_index, variable_kind);

        ExpressionNodePtr numerator = make_sub(make_mul(move(left_derivative), clone(*node.children[1])),
                                               make_mul(clone(*node.children[0]), move(right_derivative)));

        ExpressionNodePtr denominator = make_mul(clone(*node.children[1]), clone(*node.children[1]));

        return make_div(move(numerator), move(denominator));
    }

    case Pow:
    {
        const ExpressionNode& base = *node.children[0];
        const ExpressionNode& exponent = *node.children[1];

        if (const optional<float> constant_exponent = as_constant(exponent))
        {
            ExpressionNodePtr base_derivative = differentiate(base, wrt_index, variable_kind);

            ExpressionNodePtr power = make_pow(clone(base), make_const(*constant_exponent - 1.0f));

            return make_mul(make_mul(make_const(*constant_exponent), move(power)), move(base_derivative));
        }

        if (const optional<float> constant_base = as_constant(base))
        {
            ExpressionNodePtr exponent_derivative = differentiate(exponent, wrt_index, variable_kind);

            ExpressionNodePtr value = make_pow(make_const(*constant_base), clone(exponent));

            return make_mul(make_mul(move(value), make_const(log(*constant_base))), move(exponent_derivative));
        }

        ExpressionNodePtr base_derivative = differentiate(base, wrt_index, variable_kind);
        ExpressionNodePtr exponent_derivative = differentiate(exponent, wrt_index, variable_kind);

        ExpressionNodePtr from_exponent = make_mul(move(exponent_derivative),
                                                   make_call(ExpressionOp::Kind::Log, clone(base)));

        ExpressionNodePtr from_base = make_div(make_mul(clone(exponent), move(base_derivative)), clone(base));

        return make_mul(make_pow(clone(base), clone(exponent)),
                        make_add(move(from_exponent), move(from_base)));
    }

    case Sqrt: case Exp: case Log: case Abs:
    case Sin: case Cos: case Tan: case Min: case Max:
        return differentiate_call(node, wrt_index, variable_kind);

    case Logic:
        return differentiate_logic(node, wrt_index, variable_kind);
    }

    return make_const(0.0f);
}


ExpressionNodePtr differentiate_call(const ExpressionNode& node, const Index wrt_index,
                                     const ExpressionOp::Kind variable_kind)
{
    const ExpressionNode& argument = *node.children[0];

    ExpressionNodePtr argument_derivative = differentiate(argument, wrt_index, variable_kind);

    switch (node.kind)
    {
        using enum ExpressionOp::Kind;

    case Min:
    case Max:
    {
        const ExpressionNode& second = *node.children[1];

        ExpressionNodePtr second_derivative = differentiate(second, wrt_index, variable_kind);

        const optional<float> first_slope = as_constant(*argument_derivative);
        if (first_slope && isfinite(*first_slope) && as_constant(*second_derivative) == first_slope)
            return make_const(*first_slope);

        ExpressionNodePtr gap = make_sub(clone(argument), clone(second));
        ExpressionNodePtr magnitude = make_call(Abs, clone(*gap));
        ExpressionNodePtr side = make_div(move(gap), move(magnitude));

        ExpressionNodePtr first_weight = make_mul(make_const(0.5f),
            node.kind == Min ? make_sub(make_const(1.0f), move(side))
                             : make_add(make_const(1.0f), move(side)));
        ExpressionNodePtr second_weight = make_sub(make_const(1.0f), clone(*first_weight));

        return make_add(make_mul(move(first_weight), move(argument_derivative)),
                        make_mul(move(second_weight), move(second_derivative)));
    }

    case Sqrt:
        return make_div(move(argument_derivative),
                        make_mul(make_const(2.0f), make_call(Sqrt, clone(argument))));

    case Exp:
        return make_mul(make_call(Exp, clone(argument)), move(argument_derivative));

    case Log:
        return make_div(move(argument_derivative), clone(argument));

    case Abs:
        return make_mul(make_div(clone(argument), make_call(Abs, clone(argument))),
                        move(argument_derivative));

    case Sin:
        return make_mul(make_call(Cos, clone(argument)), move(argument_derivative));

    case Cos:
        return make_neg(make_mul(make_call(Sin, clone(argument)), move(argument_derivative)));

    case Tan:
        return make_div(move(argument_derivative),
                        make_pow(make_call(Cos, clone(argument)), make_const(2.0f)));

    case PushConst: case PushInput: case PushOutput:
    case Add: case Sub: case Mul: case Div: case Pow: case Neg: case Logic:
        break;
    }

    return make_const(numeric_limits<float>::quiet_NaN());
}


// A comparison scales the derivative of its difference. A conjunction f(a, b) has derivative
// f_a(a, b) a' + f_a(b, a) b', since f is symmetric, with slopes built only for values that depend on the
// variable. Slopes are not differentiated again.
ExpressionNodePtr differentiate_logic(const ExpressionNode& node, const Index wrt_index,
                                      const ExpressionOp::Kind variable_kind)
{
    if (node.index >= logic_comparison)
        return make_mul(make_const(node.constant), differentiate(*node.children[0], wrt_index, variable_kind));

    if (node.index >= logic_slope)
        return make_const(numeric_limits<float>::quiet_NaN());

    ExpressionNodePtr derivative = make_const(0.0f);

    for (size_t i = 0; i < 2; i++)
    {
        ExpressionNodePtr value_derivative = differentiate(*node.children[i], wrt_index, variable_kind);

        if (as_constant(*value_derivative) == 0.0f) continue;

        ExpressionNodePtr slope = make_logic(logic_slope + int(node.index), clone(*node.children[i]),
                                             clone(*node.children[1 - i]));

        derivative = make_add(move(derivative), make_mul(move(slope), move(value_derivative)));
    }

    return derivative;
}


void emit_operations(const ExpressionNode& node, ExpressionProgram& program, int& depth)
{
    for (const ExpressionNodePtr& child : node.children)
        emit_operations(*child, program, depth);

    depth += 1 - int(node.children.size());
    program.stack_depth = max(program.stack_depth, depth);

    program.operations.push_back({node.kind, int(node.index), node.constant});
}


ExpressionProgram build_program(const ExpressionNode& node)
{
    ExpressionProgram program;
    int depth = 0;

    emit_operations(node, program, depth);

    return program;
}


// The R-function conjunction of two signed values, negative exactly when both are. The classical one is
// a + b + hypot(a, b); where a + b < 0 it is evaluated as 2ab/(a + b - hypot(a, b)), the same value without
// cancellation, so its sign is exact. The quadratic one multiplies it by hypot(a, b), which makes it
// continuously differentiable. Infinite values are taken at their limits: plus infinity fails the
// conjunction, and minus infinity leaves the other value, multiplied without bound by the quadratic one.
template<typename Scalar>
Scalar conjoin_values(const Scalar a, const Scalar b, const bool quadratic)
{
    constexpr Scalar infinity = numeric_limits<Scalar>::infinity();

    if (isinf(a) || isinf(b))
    {
        if (a == infinity || b == infinity) return infinity;

        const Scalar other = isinf(a) ? b : a;

        return quadratic && other != Scalar(0) ? other*infinity : other;
    }

    const Scalar norm = hypot(a, b);
    const Scalar sum = a + b;
    const Scalar classical = sum >= Scalar(0) ? sum + norm : Scalar(2)*a*(b/(sum - norm));

    return quadratic ? norm*classical : classical;
}


// The slope of the conjunction in its first value, 1 + a/hypot(a, b) for the classical R-function, evaluated
// as b^2/(hypot(a, b)(hypot(a, b) - a)) when a < 0. Where a = b = 0 the classical R-function has no derivative:
// its generalized gradient there is the unit disk centred on (1, 1), and the slope used is that centre, 1.
// The quadratic R-function has zero gradient there.
template<typename Scalar>
Scalar conjunction_slope(const Scalar a, const Scalar b, const bool quadratic)
{
    const Scalar norm = hypot(a, b);

    if (norm == Scalar(0)) return quadratic ? Scalar(0) : Scalar(1);

    const Scalar classical = a >= Scalar(0) ? Scalar(1) + a/norm : (b/norm)*(b/(norm - a));

    return quadratic ? a/norm*conjoin_values(a, b, false) + norm*classical : classical;
}


// As truth values a comparison gives -1 when it holds and 1 when it fails, and a conjunction the larger of
// two, so a formula evaluates to -1 exactly when it is true. A comparison of an undefined value, as
// log(x1) <= 2 at x1 < 0, fails, so IF x1 > 0 THEN log(x1) <= 2 holds there, as in Excel.
template<typename Scalar>
int evaluate_logic(const ExpressionOp& operation, Scalar* const stack, int top, const bool truth)
{
    const bool marked = (operation.index & 1) != 0;

    if (operation.index >= logic_comparison)
    {
        const Scalar difference = stack[top];
        const bool holds = marked ? difference < Scalar(0) : difference <= Scalar(0);

        stack[top] = truth ? Scalar(holds ? -1 : 1)
                   : isnan(difference) ? numeric_limits<Scalar>::infinity()
                                       : difference*Scalar(operation.constant);

        return top;
    }

    --top;

    stack[top] = operation.index >= logic_slope ? conjunction_slope(stack[top], stack[top + 1], marked)
               : truth ? max(stack[top], stack[top + 1])
                       : conjoin_values(stack[top], stack[top + 1], marked);

    return top;
}


template<typename Vector>
typename Vector::Scalar evaluate_program(const ExpressionProgram& program,
                                         const Vector& inputs_row,
                                         const Vector& outputs_row,
                                         const bool truth = false)
{
    using Scalar = typename Vector::Scalar;

    if (program.operations.empty()) return Scalar(0);

    thread_local vector<Scalar> buffer;

    if (int(buffer.size()) < program.stack_depth)
        buffer.resize(size_t(program.stack_depth));

    Scalar* const stack = buffer.data();

    int top = -1;

    for (const ExpressionOp& operation : program.operations)
    {
        switch (operation.kind)
        {
            using enum ExpressionOp::Kind;
        case PushConst:  stack[++top] = Scalar(operation.constant); break;
        case PushInput:  stack[++top] = inputs_row(operation.index); break;
        case PushOutput: stack[++top] = outputs_row(operation.index); break;

        case Neg:  stack[top] = -stack[top]; break;
        case Sqrt: stack[top] = sqrt(stack[top]); break;
        case Exp:  stack[top] = exp(stack[top]); break;
        case Log:  stack[top] = log(stack[top]); break;
        case Abs:  stack[top] = abs(stack[top]); break;
        case Sin:  stack[top] = sin(stack[top]); break;
        case Cos:  stack[top] = cos(stack[top]); break;
        case Tan:  stack[top] = tan(stack[top]); break;

        case Add: --top; stack[top] += stack[top + 1]; break;
        case Sub: --top; stack[top] -= stack[top + 1]; break;
        case Mul: --top; stack[top] *= stack[top + 1]; break;
        case Div: --top; stack[top] /= stack[top + 1]; break;
        case Pow: --top; stack[top] = pow(stack[top], stack[top + 1]); break;
        case Min: --top; stack[top] = min(stack[top], stack[top + 1]); break;
        case Max: --top; stack[top] = max(stack[top], stack[top + 1]); break;

        case Logic: top = evaluate_logic(operation, stack, top, truth); break;
        }
    }

    return stack[top];
}


// A logic formula is below zero only when true and above zero only when false, but zero can be either: a
// comparison met with equality, as x1 <= 10 at x1 = 10, or failed there, as x1 < 10. Such a zero is settled
// by evaluating the formula as truth values, and a false one becomes the smallest positive number, so that a
// logic formula is satisfied exactly when its value is at most zero. A logic program ends with a comparison.
template<typename Vector>
typename Vector::Scalar settle_logic_zero(const ExpressionProgram& program,
                                          const Vector& inputs_row,
                                          const Vector& outputs_row)
{
    using Scalar = typename Vector::Scalar;

    if (program.operations.empty()
     || program.operations.back().kind != ExpressionOp::Kind::Logic
     || program.operations.back().index < logic_comparison
     || evaluate_program(program, inputs_row, outputs_row, true) < Scalar(0))
        return Scalar(0);

    return numeric_limits<Scalar>::min();
}


void collect_significant_terms(const unordered_map<Index, float>& terms,
                               vector<pair<Index, float>>& kept_terms,
                               vector<Index>& columns)
{
    kept_terms.clear();
    kept_terms.reserve(terms.size());
    columns.clear();
    columns.reserve(terms.size());

    for (const auto& [column, coefficient] : terms)
        if (coefficient != 0.0f)
        {
            kept_terms.emplace_back(column, coefficient);
            columns.push_back(column);
        }
}


CompiledExpression compile_ast(const ExpressionNode& ast)
{
    CompiledExpression result;

    set<Index> input_references;
    set<Index> output_references;
    collect_variable_references(ast, input_references, output_references);

    throw_if(input_references.empty() && output_references.empty(),
             "ExpressionParser: expression references no input or output variables");

    const LinearForm linear_form = analyze_linear(ast);

    if (linear_form.is_linear)
    {
        result.linearity = ExpressionLinearity::Linear;
        result.linear_constant = linear_form.constant;

        collect_significant_terms(linear_form.input_terms, result.linear_input_terms, result.input_indices);
        collect_significant_terms(linear_form.output_terms, result.linear_output_terms, result.output_indices);

        throw_if(result.input_indices.empty() && result.output_indices.empty(),
                 "ExpressionParser: expression simplifies to the constant "
                 + to_string(result.linear_constant) + " and constrains no variable");

        return result;
    }

    result.linearity = ExpressionLinearity::Nonlinear;
    result.input_indices.assign(input_references.begin(), input_references.end());
    result.output_indices.assign(output_references.begin(), output_references.end());
    result.program = build_program(ast);

    result.input_gradient.reserve(result.input_indices.size());

    for (const Index input_column : result.input_indices)
        result.input_gradient.emplace_back(input_column,
            build_program(*differentiate(ast, input_column, ExpressionOp::Kind::PushInput)));

    result.output_gradient.reserve(result.output_indices.size());

    for (const Index output_column : result.output_indices)
        result.output_gradient.emplace_back(output_column,
            build_program(*differentiate(ast, output_column, ExpressionOp::Kind::PushOutput)));

    return result;
}


ExpressionNodePtr parse_expression_tree(const string& expression,
                                        const vector<pair<string, Index>>& inputs,
                                        const vector<pair<string, Index>>& outputs)
{
    throw_if(expression.empty(), "ExpressionParser: empty expression");

    Lexer lexer(expression);
    Parser parser{lexer, inputs, outputs};

    ExpressionNodePtr ast = parser.parse_expression();

    throw_if(lexer.peek().kind != Token::Kind::End,
             format("ExpressionParser: trailing tokens after valid expression in '{}'", abbreviate(expression)));

    check_operation_depth(*ast);

    return ast;
}


template<typename Vector>
double evaluate_symmetric_polynomial(const CompiledExpression& expression, const Vector& point)
{
    const size_t order = size_t(expression.symmetric_order);

    thread_local vector<double> table;

    table.assign(order + 1, 0.0);
    table[0] = 1.0;

    size_t reachable = 0;

    for (const auto& [column, inverse_span] : expression.symmetric_terms)
    {
        const double scaled = double(point(column))*inverse_span;

        const double term = scaled*scaled;

        reachable = min(reachable + 1, order);

        for (size_t m = reachable; m >= 1; m--)
            table[m] += term*table[m - 1];
    }

    return table[order];
}


template<typename Vector>
void evaluate_symmetric_gradient(const CompiledExpression& expression, const Vector& point, Vector& gradient)
{
    const size_t order = size_t(expression.symmetric_order);
    const size_t width = order + 1;
    const size_t terms_number = expression.symmetric_terms.size();

    thread_local vector<double> scaled;
    thread_local vector<double> prefix;
    thread_local vector<double> suffix;

    scaled.resize(terms_number);

    for (size_t j = 0; j < terms_number; j++)
    {
        const auto& [column, inverse_span] = expression.symmetric_terms[j];

        scaled[j] = double(point(column))*inverse_span;
    }

    prefix.resize((terms_number + 1)*width);
    suffix.resize((terms_number + 1)*width);
    fill_n(prefix.begin(), width, 0.0);
    fill_n(suffix.begin() + terms_number*width, width, 0.0);

    prefix[0] = 1.0;
    suffix[terms_number*width] = 1.0;

    for (size_t j = 0; j < terms_number; j++)
    {
        const double term = scaled[j]*scaled[j];

        const double* before = &prefix[j*width];
        double* after = &prefix[(j + 1)*width];

        after[0] = 1.0;

        for (size_t m = 1; m < width; m++)
            after[m] = before[m] + term*before[m - 1];
    }

    for (size_t j = terms_number; j-- > 0;)
    {
        const double term = scaled[j]*scaled[j];

        const double* later = &suffix[(j + 1)*width];
        double* here = &suffix[j*width];

        here[0] = 1.0;

        for (size_t m = 1; m < width; m++)
            here[m] = later[m] + term*later[m - 1];
    }

    const double value = prefix[terms_number*width + order];

    if (!(value > 0.0)) return;

    const double chain = expression.symmetric_scale/sqrt(value);

    for (size_t j = 0; j < terms_number; j++)
    {
        double leave_one_out = 0.0;

        for (size_t a = 0; a < order; a++)
            leave_one_out += prefix[j*width + a]*suffix[(j + 1)*width + order - 1 - a];

        const auto& [column, inverse_span] = expression.symmetric_terms[j];

        gradient(column) = typename Vector::Scalar(chain*scaled[j]*inverse_span*leave_one_out);
    }
}


template<typename Vector>
typename Vector::Scalar evaluate_compiled(const CompiledExpression& expression,
                                          const Vector& inputs_row,
                                          const Vector& outputs_row)
{
    using Scalar = typename Vector::Scalar;

    if (expression.symmetric_order > 0)
        return Scalar(expression.symmetric_scale*sqrt(evaluate_symmetric_polynomial(expression, inputs_row)));

    if (expression.linearity == ExpressionLinearity::Nonlinear)
    {
        const Scalar value = evaluate_program(expression.program, inputs_row, outputs_row);

        return value == Scalar(0) ? settle_logic_zero(expression.program, inputs_row, outputs_row) : value;
    }

    Scalar result = Scalar(expression.linear_constant);

    for (const auto& [column, coefficient] : expression.linear_input_terms)
        result += Scalar(coefficient) * inputs_row(column);

    for (const auto& [column, coefficient] : expression.linear_output_terms)
        result += Scalar(coefficient) * outputs_row(column);

    return result;
}

}


float CompiledExpression::evaluate(const VectorR& inputs_row, const VectorR& outputs_row) const
{
    return evaluate_compiled(*this, inputs_row, outputs_row);
}


double CompiledExpression::evaluate_double(const Eigen::VectorXd& inputs_row, const Eigen::VectorXd& outputs_row) const
{
    return evaluate_compiled(*this, inputs_row, outputs_row);
}


CompiledExpression compile_elementary_symmetric(const vector<Index>& variables,
                                                const vector<float>& spans,
                                                const Index order,
                                                const float tolerance)
{
    throw_if(variables.empty() || variables.size() != spans.size(),
             "ExpressionParser: a symmetric polynomial needs one span per variable");

    throw_if(order < 1 || order > Index(variables.size()),
             "ExpressionParser: a symmetric polynomial of order " + to_string(order)
             + " over " + to_string(variables.size()) + " variables is not defined");

    throw_if(!(tolerance > 0.0f), "ExpressionParser: a symmetric polynomial needs a positive tolerance");

    const double variables_number = double(variables.size());

    const double log_combinations = lgamma(variables_number + 1.0) - lgamma(double(order) + 1.0)
                                  - lgamma(variables_number - double(order) + 1.0);

    CompiledExpression result;

    result.text = "sqrt(e_" + to_string(order) + "(u^2)/C(" + to_string(variables.size()) + ", "
                + to_string(order) + "))";

    result.linearity = ExpressionLinearity::Nonlinear;

    result.input_indices = variables;

    ranges::sort(result.input_indices);

    result.symmetric_order = order;

    result.symmetric_scale = exp(-0.5*log_combinations - log(double(tolerance)));

    for (size_t i = 0; i < variables.size(); i++)
        result.symmetric_terms.emplace_back(variables[i], 1.0/max(double(spans[i]), double(EPSILON)));

    return result;
}


namespace
{

ExpressionNodePtr parse_for_network(const string& expression, const Network* network)
{
    throw_if(!network, "The neural network has not been set.");

    return parse_expression_tree(expression,
                                 get_variable_columns(network->get_input_variables()),
                                 get_variable_columns(network->get_output_variables()));
}

}


CompiledExpression compile_integrality(const string& expression, const Network* network)
{
    const float pi = numbers::pi_v<float>;

    return compile_ast(*make_div(make_call(ExpressionOp::Kind::Sin,
                                           make_mul(make_const(pi),
                                                    parse_for_network(expression, network))),
                                 make_const(pi)));
}


CompiledExpression compile_membership(const string& expression,
                                      const Network* network,
                                      const vector<float>& allowed)
{
    const auto [smallest, largest] = ranges::minmax(allowed);

    const float span = max(largest - smallest, EPSILON);

    const ExpressionNodePtr value = parse_for_network(expression, network);

    ExpressionNodePtr product = make_const(span);

    for (const float allowed_value : allowed)
        product = make_mul(move(product),
                           make_div(make_sub(clone(*value), make_const(allowed_value)),
                                    make_const(span)));

    return compile_ast(*product);
}


namespace
{

bool is_keyword(const Token& token, const string_view keyword)
{
    return token.kind == Token::Kind::Identifier
        && ranges::equal(token.text, keyword, [](const char letter, const char upper)
                         { return toupper(static_cast<unsigned char>(letter)) == upper; });
}


bool is_logic_keyword(const Token& token)
{
    static constexpr string_view keywords[] = {"AND", "OR", "XOR", "NOT", "IMPLIES", "IFF",
                                               "IF", "THEN", "ELSE", "TRUE", "FALSE"};

    return ranges::any_of(keywords, [&](const string_view keyword) { return is_keyword(token, keyword); });
}


// TRUE and FALSE are the constants -1 and 1.
ExpressionNodePtr make_truth(const bool value)
{
    return make_const(value ? -1.0f : 1.0f);
}


// One side of a comparison: a value, text in double quotes, or a categorical input named alone.
struct Operand
{
    ExpressionNodePtr value;
    optional<string> text;
    const Variable* categorical = nullptr;
    Index first_column = -1;
};


enum class Relation { Less, LessEqual, Equal };

enum class Connective { And, Or, Xor, Implies, Iff };


// The values of a discrete input that meet a comparison, from low to high, with the values next to them,
// infinite where there are none.
struct Run
{
    double below = -numeric_limits<double>::infinity();
    double low = 0.0;
    double high = 0.0;
    double above = numeric_limits<double>::infinity();
    bool empty = false;
};


// Reads a logic formula, leaving its values to the arithmetic parser, and builds its R-function. Precedence
// rises from IFF through IMPLIES (right associative), OR, XOR and AND to NOT. Excel's AND(...), OR(...),
// XOR(...), NOT(...) and IF(...) are read too, as are IMPLIES(a, b), IFF(a, b) and IF ... THEN ... ELSE ....
// Keywords ignore case; a variable named like one is written in backticks.
struct FormulaParser
{
    Lexer& lexer;
    Parser arithmetic;

    const vector<Variable>& variables;
    vector<pair<Index, vector<float>>> discrete_columns;
    vector<pair<Index, Index>> blocks;

    Eigen::VectorXd input_center;
    Eigen::VectorXd input_span;
    Eigen::VectorXd output_center;
    Eigen::VectorXd output_span;

    bool quadratic = false;
    float numeric_tolerance = 1e-6f;

    struct Group
    {
        bool separated = false;
        bool logical = false;
    };

    bool accept_keyword(const string_view keyword)
    {
        if (!is_keyword(lexer.peek(), keyword)) return false;

        lexer.consume();

        return true;
    }

    const Token& peek_next() const
    {
        return lexer.tokens[min(lexer.cursor + 1, lexer.tokens.size() - 1)];
    }

    ExpressionNodePtr parse_formula()
    {
        const Parser::NestingGuard guard(arithmetic.nesting);

        ExpressionNodePtr formula = parse_implication();

        while (accept_keyword("IFF"))
            formula = combine(Connective::Iff, move(formula), parse_implication());

        return formula;
    }

    ExpressionNodePtr parse_implication()
    {
        ExpressionNodePtr premise = parse_chain(0);

        if (!accept_keyword("IMPLIES")) return premise;

        const Parser::NestingGuard guard(arithmetic.nesting);

        return combine(Connective::Implies, move(premise), parse_implication());
    }

    ExpressionNodePtr parse_chain(const size_t level)
    {
        static constexpr pair<string_view, Connective> levels[] =
            {{"OR", Connective::Or}, {"XOR", Connective::Xor}, {"AND", Connective::And}};

        if (level == size(levels)) return parse_negation();

        ExpressionNodePtr chain = parse_chain(level + 1);

        while (accept_keyword(levels[level].first))
            chain = combine(levels[level].second, move(chain), parse_chain(level + 1));

        return chain;
    }

    ExpressionNodePtr parse_negation()
    {
        if (!accept_keyword("NOT")) return parse_primary();

        const Parser::NestingGuard guard(arithmetic.nesting);

        return negate(parse_negation());
    }

    ExpressionNodePtr parse_primary()
    {
        const Token& token = lexer.peek();

        if (is_keyword(token, "TRUE") || is_keyword(token, "FALSE"))
        {
            lexer.consume();
            return make_truth(is_keyword(token, "TRUE"));
        }

        if (is_keyword(token, "IF")) return parse_if();

        if (peek_next().kind == Token::Kind::LeftParen)
            if (const optional<Connective> connective = find_connective(token))
                return parse_call(*connective);

        if (token.kind != Token::Kind::LeftParen || !scan_group().logical) return parse_comparison();

        lexer.consume();

        ExpressionNodePtr condition = parse_formula();

        throw_if(lexer.consume().kind != Token::Kind::RightParen,
                 format("ExpressionParser: expected ')' to close the condition opened at position {}", token.position));

        return condition;
    }

    static optional<Connective> find_connective(const Token& token)
    {
        static constexpr pair<string_view, Connective> functions[] =
            {{"AND", Connective::And}, {"OR", Connective::Or}, {"XOR", Connective::Xor},
             {"IMPLIES", Connective::Implies}, {"IFF", Connective::Iff}};

        for (const auto& [name, connective] : functions)
            if (is_keyword(token, name)) return connective;

        return nullopt;
    }

    // What the parenthesis at the cursor holds: a comma or semicolon right inside it separates arguments, and
    // a comparison or a logic keyword anywhere inside it makes it a condition rather than a value.
    Group scan_group() const
    {
        Group group;
        Index depth = 0;

        for (size_t i = lexer.cursor; i < lexer.tokens.size(); i++)
        {
            const Token::Kind kind = lexer.tokens[i].kind;

            depth += kind == Token::Kind::LeftParen ? 1 : kind == Token::Kind::RightParen ? -1 : 0;

            if (depth == 0) break;

            group.separated = group.separated
                           || (depth == 1 && (kind == Token::Kind::Comma || kind == Token::Kind::Semicolon));

            group.logical = group.logical || kind == Token::Kind::Comparison || is_logic_keyword(lexer.tokens[i]);
        }

        return group;
    }

    vector<ExpressionNodePtr> parse_arguments(const string& name)
    {
        lexer.consume();

        vector<ExpressionNodePtr> arguments;

        arguments.push_back(parse_formula());

        while (lexer.peek().kind == Token::Kind::Comma || lexer.peek().kind == Token::Kind::Semicolon)
        {
            lexer.consume();
            arguments.push_back(parse_formula());
        }

        throw_if(lexer.consume().kind != Token::Kind::RightParen,
                 format("ExpressionParser: expected ')' in call to '{}'", name));

        return arguments;
    }

    // AND(...), OR(...) and XOR(...) take one or more conditions, IMPLIES(...) and IFF(...) two.
    ExpressionNodePtr parse_call(const Connective connective)
    {
        const string name = lexer.consume().text;

        vector<ExpressionNodePtr> arguments = parse_arguments(name);

        throw_if((connective == Connective::Implies || connective == Connective::Iff) && arguments.size() != 2,
                 format("ExpressionParser: {} takes two conditions", name));

        ExpressionNodePtr result = move(arguments.front());

        for (size_t i = 1; i < arguments.size(); i++)
            result = combine(connective, move(result), move(arguments[i]));

        return result;
    }

    // IF(condition, consequence[, alternative]) as in Excel, or IF condition THEN consequence [ELSE alternative].
    ExpressionNodePtr parse_if()
    {
        lexer.consume();

        if (lexer.peek().kind == Token::Kind::LeftParen && scan_group().separated)
        {
            vector<ExpressionNodePtr> arguments = parse_arguments("IF");

            throw_if(arguments.size() > 3,
                     "ExpressionParser: IF takes a condition, a consequence and an optional alternative");

            return make_if(move(arguments[0]), move(arguments[1]),
                           arguments.size() == 3 ? move(arguments[2]) : ExpressionNodePtr{});
        }

        ExpressionNodePtr condition = parse_formula();

        throw_if(!accept_keyword("THEN"), "ExpressionParser: IF needs THEN, as in IF x1 > 0 THEN y1 <= 5");

        ExpressionNodePtr consequence = parse_formula();

        return make_if(move(condition), move(consequence), accept_keyword("ELSE") ? parse_formula() : ExpressionNodePtr{});
    }

    ExpressionNodePtr parse_comparison()
    {
        Operand left = parse_operand();

        const Token& symbol = lexer.consume();

        throw_if(symbol.kind != Token::Kind::Comparison,
                 format("ExpressionParser: expected a comparison, as in x1 <= 10, at position {}", symbol.position));

        Operand right = parse_operand();

        throw_if(lexer.peek().kind == Token::Kind::Comparison,
                 "ExpressionParser: chained comparisons are not supported. Write 1 < x1 AND x1 < 2 for 1 < x1 < 2.");

        return compare_operands(move(left), symbol.text, move(right));
    }

    Operand parse_operand()
    {
        Operand operand;

        const Token& token = lexer.peek();

        if (token.kind == Token::Kind::Text)
        {
            operand.text = lexer.consume().text;
            return operand;
        }

        // A categorical input has a column per category, none under its own name.
        if ((token.kind == Token::Kind::Identifier || token.kind == Token::Kind::QuotedIdentifier)
         && !has_column(arithmetic.input_columns, token.text))
            tie(operand.categorical, operand.first_column) = find_input([&](const Variable& variable, Index)
                { return variable.is_categorical() && variable.get_feature_count() > 1 && variable.name == token.text; });

        if (operand.categorical)
            lexer.consume();
        else
            operand.value = arithmetic.parse_expression();

        return operand;
    }

    // The input variable that matches, with the column its features start at.
    template<typename Predicate>
    pair<const Variable*, Index> find_input(const Predicate& matches) const
    {
        Index first_column = 0;

        for (const Variable& variable : variables)
        {
            if (matches(variable, first_column)) return {&variable, first_column};

            first_column += variable.get_feature_count();
        }

        return {nullptr, -1};
    }

    // A comparison becomes difference <= 0, < 0 or == 0: x > y is y - x < 0, and x != y is NOT x == y.
    ExpressionNodePtr compare_operands(Operand left, string symbol, Operand right)
    {
        if (symbol == "!=") return negate(compare_operands(move(left), "==", move(right)));

        if (left.text || left.categorical || right.text || right.categorical)
            return compare_category(move(left), symbol, move(right));

        if (symbol[0] == '>')
        {
            swap(left, right);
            symbol[0] = '<';
        }

        const Relation relation = symbol == "<" ? Relation::Less
                                : symbol == "<=" ? Relation::LessEqual
                                : Relation::Equal;

        const float reference = equality_reference(*left.value, *right.value);

        return compare(make_sub(move(left.value), move(right.value)), relation, reference);
    }

    // A categorical input against one of its categories, as in material = "steel", compares the column of that
    // category with 1. A binary input against one of its two categories compares it with 0 or 1, in the order
    // of its categories. Outputs are compared through their values, such as a probability.
    ExpressionNodePtr compare_category(Operand left, const string& symbol, Operand right) const
    {
        if (left.text) swap(left, right);

        throw_if(symbol != "==" || !right.text || left.text,
                 "ExpressionParser: a category is compared with = or <> against its name in double quotes, "
                 "as in material = \"steel\"");

        const Index column = left.categorical ? left.first_column
                           : left.value->kind == ExpressionOp::Kind::PushInput ? left.value->index : -1;

        const Variable* variable = left.categorical
            ? left.categorical
            : find_input([&](const Variable& candidate, const Index first)
                         { return candidate.is_binary() && candidate.get_feature_count() == 1 && first == column; }).first;

        throw_if(!variable, "ExpressionParser: text in double quotes is compared with a categorical or binary input. "
                            "Compare an output through its value, as in a probability >= 0.5");

        const auto found = ranges::find(variable->categories, *right.text);

        throw_if(found == variable->categories.end(),
                 format("ExpressionParser: '{}' has no category \"{}\". Its categories are {}",
                        variable->name, *right.text, join_strings(variable->categories, ", ")));

        const Index category = Index(found - variable->categories.begin());

        if (left.categorical)
            return compare(make_sub(make_variable(ExpressionOp::Kind::PushInput, column + category), make_const(1.0f)),
                           Relation::Equal, 1.0f);

        return compare(make_sub(move(left.value), make_const(float(category))), Relation::Equal, float(category));
    }

    // The value an equality is checked against, which scales its tolerance as in the Equal condition: the
    // constant side, or else the constant left once the variables are moved to one side.
    static float equality_reference(const ExpressionNode& left, const ExpressionNode& right)
    {
        const LinearForm left_form = analyze_linear(left);
        const LinearForm right_form = analyze_linear(right);

        if (right_form.is_linear && right_form.is_constant()) return abs(right_form.constant);

        if (left_form.is_linear && left_form.is_constant()) return abs(left_form.constant);

        return left_form.is_linear && right_form.is_linear ? abs(left_form.constant - right_form.constant) : 0.0f;
    }

    static bool holds(const double difference, const Relation relation, const double tolerance)
    {
        return relation == Relation::Less ? difference < 0.0
             : relation == Relation::LessEqual ? difference <= 0.0
             : abs(difference) <= tolerance;
    }

    // The leaf of difference <= 0, < 0 or == 0, an equality held within the equality tolerance. A comparison of
    // constants folds to TRUE or FALSE. One of a single discrete input is decided on the values that input
    // takes, and one of whole-valued inputs with whole coefficients, being whole itself, half a unit inside,
    // so that both are exact, and never zero, wherever the inputs are discrete.
    ExpressionNodePtr compare(ExpressionNodePtr difference, const Relation relation, const float reference) const
    {
        LinearForm form = analyze_linear(*difference);

        erase_if(form.input_terms, [](const pair<const Index, float>& term) { return term.second == 0.0f; });
        erase_if(form.output_terms, [](const pair<const Index, float>& term) { return term.second == 0.0f; });

        const double tolerance = max(double(EPSILON), double(reference)*double(numeric_tolerance));

        if (form.is_linear && form.is_constant())
            return make_truth(holds(form.constant, relation, tolerance));

        if (form.is_linear && form.output_terms.empty() && form.input_terms.size() == 1)
            if (const optional<vector<float>> lattice = get_lattice(form.input_terms.begin()->first))
                if (ExpressionNodePtr leaf = compare_on_lattice(form, relation, tolerance, *lattice))
                    return leaf;

        if (form.is_linear && is_integral(form))
            return make_leaf(relation == Relation::Equal
                             ? make_sub(make_call(ExpressionOp::Kind::Abs, move(difference)), make_const(0.5f))
                             : make_add(move(difference), make_const(relation == Relation::Less ? 0.5f : -0.5f)),
                             false);

        if (relation == Relation::Equal)
            return make_leaf(make_sub(make_call(ExpressionOp::Kind::Abs, move(difference)), make_const(float(tolerance))),
                             false);

        return make_leaf(move(difference), relation == Relation::Less);
    }

    // The values a discrete input takes: 0 and 1 in a categorical block, the values of an AllowedSet, and any
    // whole number, an empty list, for an Integer constraint. None for a continuous input.
    optional<vector<float>> get_lattice(const Index column) const
    {
        if (ranges::any_of(blocks, [&](const pair<Index, Index>& block)
                           { return column >= block.first && column < block.first + block.second; }))
            return vector<float>{0.0f, 1.0f};

        optional<vector<float>> lattice;

        for (const auto& [discrete_column, values] : discrete_columns)
            if (discrete_column == column && (!lattice || !values.empty()))
                lattice = values;

        return lattice;
    }

    bool is_integral(const LinearForm& form) const
    {
        const auto whole = [](const float value) { return value == round(value); };

        return form.output_terms.empty() && whole(form.constant)
            && ranges::all_of(form.input_terms, [&](const pair<const Index, float>& term)
               {
                   const optional<vector<float>> lattice = get_lattice(term.first);

                   return whole(term.second) && lattice && ranges::all_of(*lattice, whole);
               });
    }

    // The listed values that meet the comparison form one run, since a x + c is monotone in x.
    template<typename Meets>
    static Run find_listed_run(const Meets& meets, const vector<float>& values)
    {
        Run run;
        size_t first = values.size();
        size_t last = 0;

        for (size_t i = 0; i < values.size(); i++)
            if (meets(double(values[i])))
            {
                first = min(first, i);
                last = i;
            }

        if (first == values.size()) return Run{.empty = true};

        run.low = values[first];
        run.high = values[last];

        if (first > 0) run.below = values[first - 1];
        if (last + 1 < values.size()) run.above = values[last + 1];

        return run;
    }

    // The whole numbers that meet the comparison: one at most for an equality, and otherwise every one up to,
    // or from, the threshold -c/a, found next to it. None if rounding hides where the run ends.
    template<typename Meets>
    static optional<Run> find_whole_run(const Meets& meets, const double threshold, const bool increasing,
                                        const Relation relation)
    {
        if (relation == Relation::Equal)
        {
            const double value = round(threshold);

            return meets(value) ? Run{value - 1.0, value, value, value + 1.0} : Run{.empty = true};
        }

        const double outward = increasing ? 1.0 : -1.0;
        double end = increasing ? floor(threshold) : ceil(threshold);

        if (meets(end + outward)) end += outward;
        if (!meets(end)) end -= outward;
        if (!meets(end) || meets(end + outward)) return nullopt;

        Run run;

        (increasing ? run.high : run.low) = end;
        (increasing ? run.above : run.below) = end + outward;

        return run;
    }

    // A comparison a x + c of a single discrete input x compares x with the midpoints between the ends of the
    // run of values that meet it and the values next to them: FALSE without a run, TRUE for a run of them all.
    ExpressionNodePtr compare_on_lattice(const LinearForm& form, const Relation relation, const double tolerance,
                                         const vector<float>& lattice) const
    {
        const Index column = form.input_terms.begin()->first;
        const float coefficient = form.input_terms.begin()->second;

        const auto meets = [&](const double value)
            { return holds(double(coefficient)*value + double(form.constant), relation, tolerance); };

        const optional<Run> run = lattice.empty()
            ? find_whole_run(meets, -double(form.constant)/double(coefficient), coefficient > 0.0f, relation)
            : optional<Run>(find_listed_run(meets, lattice));

        if (!run) return nullptr;

        const bool bounded_below = isfinite(run->below);
        const bool bounded_above = isfinite(run->above);

        if (run->empty || (!bounded_below && !bounded_above)) return make_truth(!run->empty);

        const auto input = [&] { return make_variable(ExpressionOp::Kind::PushInput, column); };

        if (bounded_below && bounded_above && run->low == run->high)
            return make_leaf(make_sub(make_call(ExpressionOp::Kind::Abs, make_sub(input(), make_const(float(run->low)))),
                                      make_const(float(0.5*min(run->low - run->below, run->above - run->high)))),
                             false);

        ExpressionNodePtr lower = bounded_below
            ? make_leaf(make_sub(make_const(float(0.5*(run->below + run->low))), input()), false) : nullptr;

        ExpressionNodePtr upper = bounded_above
            ? make_leaf(make_sub(input(), make_const(float(0.5*(run->high + run->above)))), false) : nullptr;

        if (lower && upper) return conjoin(move(lower), move(upper));

        return lower ? move(lower) : move(upper);
    }

    // A leaf ends a comparison. Its difference is divided by the range it spans over the domain, so that the
    // R-functions combine values of comparable size, and is at most zero, or below zero for a strict
    // comparison, exactly when the comparison holds.
    ExpressionNodePtr make_leaf(ExpressionNodePtr difference, const bool strict) const
    {
        const float inverse_range = float(1.0/calculate_range(*difference));

        return make_logic(logic_comparison + int(strict), move(difference), {},
                          isnormal(inverse_range) ? inverse_range : 1.0f);
    }

    // About how far a difference moves over the domain: the sum of its slopes at the centre of the domain
    // times the spans of their variables, or 1 if that is not a positive number.
    double calculate_range(const ExpressionNode& difference) const
    {
        set<Index> inputs;
        set<Index> outputs;
        collect_variable_references(difference, inputs, outputs);

        double range = 0.0;

        const auto add = [&](const set<Index>& columns, const ExpressionOp::Kind kind, const Eigen::VectorXd& spans)
        {
            for (const Index column : columns)
                range += abs(evaluate_program(build_program(*differentiate(difference, column, kind)),
                                              input_center, output_center))*spans(column);
        };

        add(inputs, ExpressionOp::Kind::PushInput, input_span);
        add(outputs, ExpressionOp::Kind::PushOutput, output_span);

        return isfinite(range) && range > 0.0 ? range : 1.0;
    }

    // NOT changes the sign, two of them cancel, and TRUE and FALSE swap.
    static ExpressionNodePtr negate(ExpressionNodePtr operand)
    {
        if (operand->kind == ExpressionOp::Kind::Neg) return move(operand->children[0]);

        return make_neg(move(operand));
    }

    ExpressionNodePtr conjoin(ExpressionNodePtr first, ExpressionNodePtr second) const
    {
        if (as_constant(*second)) swap(first, second);

        if (const optional<float> constant = as_constant(*first))
            return *constant < 0.0f ? move(second) : move(first);

        return make_logic(logic_conjunction + int(quadratic), move(first), move(second));
    }

    static void check_copies(const Index nodes)
    {
        throw_if(nodes > max_logic_nodes/2,
                 format("ExpressionParser: the formula grows past {} operations once XOR, IFF and IF ... ELSE are "
                        "written with AND, OR and NOT. Split it into several constraints.", max_logic_nodes));
    }

    // OR, IMPLIES and IFF follow from AND and NOT. XOR, which repeats its operands, is
    // (a AND NOT b) OR (NOT a AND b).
    ExpressionNodePtr combine(const Connective connective, ExpressionNodePtr first, ExpressionNodePtr second) const
    {
        switch (connective)
        {
        case Connective::And:     return conjoin(move(first), move(second));
        case Connective::Or:      return negate(conjoin(negate(move(first)), negate(move(second))));
        case Connective::Implies: return combine(Connective::Or, negate(move(first)), move(second));
        case Connective::Iff:     return negate(combine(Connective::Xor, move(first), move(second)));
        case Connective::Xor:     break;
        }

        check_copies(count_nodes(*first) + count_nodes(*second));

        ExpressionNodePtr first_copy = clone(*first);
        ExpressionNodePtr second_copy = clone(*second);

        return combine(Connective::Or,
                       conjoin(move(first), negate(move(second_copy))),
                       conjoin(negate(move(first_copy)), move(second)));
    }

    // IF c THEN t is c => t. With ELSE e it is (c AND t) OR (NOT c AND e), not the equivalent (c => t) AND
    // (c OR e): on the boundary of c that one is zero wherever both branches are false, a valley of zeros at
    // infeasible points where repair stalls, whereas this one stays positive there.
    ExpressionNodePtr make_if(ExpressionNodePtr condition, ExpressionNodePtr consequence,
                              ExpressionNodePtr alternative) const
    {
        if (!alternative) return combine(Connective::Implies, move(condition), move(consequence));

        check_copies(count_nodes(*condition));

        ExpressionNodePtr condition_copy = clone(*condition);

        return combine(Connective::Or, conjoin(move(condition), move(consequence)),
                       conjoin(negate(move(condition_copy)), move(alternative)));
    }
};


// The range of each output from the unscaling layer, or [0, 1], as for probabilities, without one.
pair<Eigen::VectorXd, Eigen::VectorXd> get_output_range(const Network& network)
{
    const Index outputs_number = network.get_outputs_number();

    pair<Eigen::VectorXd, Eigen::VectorXd> range{Eigen::VectorXd::Zero(outputs_number),
                                                 Eigen::VectorXd::Ones(outputs_number)};

    const auto* unscaling = static_cast<const Scaling*>(network.get_first(LayerType::Unscaling));

    if (unscaling && unscaling->get_minimums().size() == outputs_number)
        range = {unscaling->get_minimums().cast<double>(), unscaling->get_maximums().cast<double>()};

    return range;
}


// The formula as a constant, TRUE (-1) or FALSE (1), or as an R-function that ends with a comparison, which
// marks it as a logic formula. An Excel formula may start with =.
ExpressionNodePtr parse_logic(const string& formula,
                              const Network& network,
                              const pair<VectorR, VectorR>& input_domain,
                              vector<pair<Index, vector<float>>> discrete_columns,
                              const LogicFormulation formulation,
                              const float numeric_tolerance)
{
    throw_if(trim_view(formula).empty(), "ExpressionParser: empty formula");

    for (auto& [column, values] : discrete_columns)
    {
        ranges::sort(values);
        values.erase(ranges::unique(values).begin(), values.end());
    }

    const vector<Variable>& input_variables = network.get_input_variables();
    const vector<pair<string, Index>> inputs = get_variable_columns(input_variables);
    const vector<pair<string, Index>> outputs = get_variable_columns(network.get_output_variables());

    const Eigen::VectorXd lower = input_domain.first.cast<double>();
    const Eigen::VectorXd upper = input_domain.second.cast<double>();
    const auto [output_lower, output_upper] = get_output_range(network);

    Lexer lexer(formula, true);

    FormulaParser parser{.lexer = lexer,
                         .arithmetic = {lexer, inputs, outputs},
                         .variables = input_variables,
                         .discrete_columns = move(discrete_columns),
                         .blocks = get_categorical_blocks(input_variables),
                         .input_center = 0.5*(lower + upper),
                         .input_span = upper - lower,
                         .output_center = 0.5*(output_lower + output_upper),
                         .output_span = output_upper - output_lower,
                         .quadratic = formulation == LogicFormulation::Quadratic,
                         .numeric_tolerance = numeric_tolerance};

    if (lexer.peek().kind == Token::Kind::Comparison && lexer.peek().text == "==") lexer.consume();

    ExpressionNodePtr root = parser.parse_formula();

    throw_if(lexer.peek().kind != Token::Kind::End,
             format("ExpressionParser: unexpected '{}' at position {}", lexer.peek().text, lexer.peek().position));

    if (as_constant(*root) || (root->kind == ExpressionOp::Kind::Logic && root->index >= logic_comparison))
        return root;

    return make_logic(logic_comparison, move(root), {}, 1.0f);
}

}


CompiledExpression compile_logic(const string& formula,
                                 const Network* network,
                                 const pair<VectorR, VectorR>& input_domain,
                                 const vector<pair<Index, vector<float>>>& discrete_columns,
                                 const LogicFormulation formulation,
                                 const float numeric_tolerance)
{
    throw_if(!network, "The neural network has not been set.");

    throw_if(input_domain.first.size() != network->get_inputs_number()
          || input_domain.second.size() != input_domain.first.size(),
             "Logic constraint '" + abbreviate(formula) + "' needs an input domain matching the network.");

    throw_if(!isfinite(numeric_tolerance) || !(numeric_tolerance > 0.0f),
             "Logic constraint '" + abbreviate(formula) + "' needs a positive numeric tolerance.");

    ExpressionNodePtr root;

    try
    {
        root = parse_logic(formula, *network, input_domain, discrete_columns, formulation, numeric_tolerance);
    }
    catch (const exception& e)
    {
        throw runtime_error("Logic constraint '" + abbreviate(formula) + "' cannot be read. " + e.what());
    }

    const optional<float> constant = as_constant(*root);

    throw_if(constant > 0.0f, "Logic constraint '" + abbreviate(formula) + "' can never be true.");

    // A formula that is always true compiles to no operations, which evaluate to zero.
    CompiledExpression compiled = constant ? CompiledExpression{} : compile_ast(*root);

    compiled.text = formula;

    return compiled;
}


vector<string> split_expression_list(const string& expression)
{
    const Lexer lexer(expression);
    vector<string> members;
    size_t start = 0;
    for (const Token& token : lexer.tokens)
        if (token.kind == Token::Kind::Semicolon || token.kind == Token::Kind::End)
        {
            members.push_back(expression.substr(start, token.position - start));
            start = token.position + 1;
        }
    return members;
}


// A bare target forecast at several steps (y for y_ahead_t1 ... y_ahead_tf) gives one expression per
// step, y[t+1] ... y[t+f]. Nothing is returned when no such target appears, or when the expression
// cannot be read, which compile_expression then reports.
vector<string> expand_forecast_steps(const string& expression, const Network* network)
{
    throw_if(!network, "The neural network has not been set.");

    vector<Token> tokens;

    try
    {
        tokens = Lexer(expression).tokens;
    }
    catch (const runtime_error&)
    {
        return {};
    }

    const vector<pair<string, Index>> inputs = get_variable_columns(network->get_input_variables());
    const vector<pair<string, Index>> outputs = get_variable_columns(network->get_output_variables());

    vector<size_t> insertions;
    Index steps = 0;

    for (size_t i = 0; i + 1 < tokens.size(); i++)
    {
        const Token& token = tokens[i];
        const Token& next = tokens[i + 1];

        if ((token.kind != Token::Kind::Identifier && token.kind != Token::Kind::QuotedIdentifier)
         || next.kind == Token::Kind::LeftParen || next.kind == Token::Kind::LeftBracket
         || has_column(inputs, token.text) || has_column(outputs, token.text))
            continue;

        Index token_steps = 0;

        while (has_column(outputs, token.text + "_ahead_t" + to_string(token_steps + 1)))
            token_steps++;

        if (token_steps == 0) continue;

        steps = max(steps, token_steps);

        size_t end = next.position;

        while (end > token.position && isspace(static_cast<unsigned char>(expression[end - 1])))
            end--;

        insertions.push_back(end);
    }

    vector<string> expanded;

    for (Index step = 1; step <= steps; step++)
    {
        string text = expression;

        for (const size_t position : views::reverse(insertions))
            text.insert(position, "[t+" + to_string(step) + "]");

        expanded.push_back(move(text));
    }

    return expanded;
}


CompiledExpression compile_expression(const string& expression,
                                      const vector<pair<string, Index>>& inputs,
                                      const vector<pair<string, Index>>& outputs)
{
    CompiledExpression compiled = compile_ast(*parse_expression_tree(expression, inputs, outputs));

    compiled.text = expression;

    return compiled;
}


CompiledExpression compile_expression(const string& expression,
                                      const Network* network,
                                      const string& role)
{
    throw_if(!network, "The neural network has not been set.");

    throw_if(expression.find_first_of("<>=") != string::npos,
             role + " '" + abbreviate(expression) + "' cannot contain comparison symbols. Use a condition instead.");

    try
    {
        return compile_expression(expression,
                                  get_variable_columns(network->get_input_variables()),
                                  get_variable_columns(network->get_output_variables()));
    }
    catch (const exception& e)
    {
        throw runtime_error(role + " '" + abbreviate(expression) + "' cannot be read. " + e.what());
    }
}


bool is_output_coupled(const CompiledExpression& expression)
{
    return !expression.output_indices.empty();
}


bool is_univariate(const CompiledExpression& expression)
{
    return expression.input_indices.size() + expression.output_indices.size() == 1;
}


bool is_bare_variable(const CompiledExpression& expression)
{
    if (expression.linearity != ExpressionLinearity::Linear
     || !is_univariate(expression)
     || expression.linear_constant != 0.0f)
        return false;

    const auto& terms = expression.linear_input_terms.empty() ? expression.linear_output_terms
                                                              : expression.linear_input_terms;

    return terms.front().second == 1.0f;
}


namespace
{

template<typename Vector>
void calculate_input_gradient(const CompiledExpression& expression,
                              const Vector& point,
                              const Vector& output,
                              Vector& gradient)
{
    gradient.setZero(point.size());

    if (expression.symmetric_order > 0)
        evaluate_symmetric_gradient(expression, point, gradient);
    else if (expression.linearity == ExpressionLinearity::Linear)
        for (const auto& [column, coefficient] : expression.linear_input_terms)
            gradient(column) = typename Vector::Scalar(coefficient);
    else
        for (const auto& [column, program] : expression.input_gradient)
            gradient(column) = evaluate_program(program, point, output);
}


template<typename Vector>
void calculate_output_gradient(const CompiledExpression& expression,
                               const Vector& point,
                               const Vector& output,
                               Vector& gradient)
{
    gradient.setZero(output.size());

    if (expression.linearity == ExpressionLinearity::Linear)
        for (const auto& [column, coefficient] : expression.linear_output_terms)
            gradient(column) = typename Vector::Scalar(coefficient);
    else
        for (const auto& [column, program] : expression.output_gradient)
            gradient(column) = evaluate_program(program, point, output);
}

}


void evaluate_input_gradient(const CompiledExpression& expression,
                             const VectorR& point,
                             const VectorR& output,
                             VectorR& gradient)
{
    calculate_input_gradient(expression, point, output, gradient);
}


void evaluate_input_gradient(const CompiledExpression& expression,
                             const Eigen::VectorXd& point,
                             const Eigen::VectorXd& output,
                             Eigen::VectorXd& gradient)
{
    calculate_input_gradient(expression, point, output, gradient);
}


VectorR evaluate_input_gradient(const CompiledExpression& expression, const VectorR& point, const VectorR& output)
{
    VectorR gradient(point.size());

    evaluate_input_gradient(expression, point, output, gradient);

    return gradient;
}


void evaluate_output_gradient(const CompiledExpression& expression,
                              const VectorR& point,
                              const VectorR& output,
                              VectorR& gradient)
{
    calculate_output_gradient(expression, point, output, gradient);
}


void evaluate_output_gradient(const CompiledExpression& expression,
                              const Eigen::VectorXd& point,
                              const Eigen::VectorXd& output,
                              Eigen::VectorXd& gradient)
{
    calculate_output_gradient(expression, point, output, gradient);
}

}
