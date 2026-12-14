// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/core/pch.h"

namespace opennn
{

class Model;
class Network;

enum class ExpressionLinearity { Linear, Nonlinear };

enum class LogicFormulation { Classical, Quadratic };

struct ExpressionOp
{
    enum class Kind : unsigned char
    {
        PushConst, PushInput, PushOutput,
        Add, Sub, Mul, Div, Pow, Neg,
        Sqrt, Exp, Log, Abs, Sin, Cos, Tan, Min, Max,
        Logic
    };

    Kind kind = Kind::PushConst;
    int index = 0;
    float constant = 0.0f;

    bool operator==(const ExpressionOp&) const = default;
};


struct ExpressionProgram
{
    vector<ExpressionOp> operations;

    int stack_depth = 0;
};


struct CompiledExpression
{
    string text;

    ExpressionLinearity linearity = ExpressionLinearity::Nonlinear;

    vector<Index> input_indices;
    vector<Index> output_indices;

    vector<pair<Index, float>> linear_input_terms;
    vector<pair<Index, float>> linear_output_terms;

    float linear_constant = 0.0f;

    ExpressionProgram program;

    vector<pair<Index, ExpressionProgram>> input_gradient;
    vector<pair<Index, ExpressionProgram>> output_gradient;

    Index symmetric_order = 0;

    vector<pair<Index, double>> symmetric_terms;

    double symmetric_scale = 1.0;

    float evaluate(const VectorR&, const VectorR&) const;
    double evaluate_double(const Eigen::VectorXd&, const Eigen::VectorXd&) const;
};


vector<string> split_expression_list(const string&);

vector<string> expand_forecast_steps(const string&, const Network*);
vector<string> expand_forecast_steps(const string&, const Model&);

CompiledExpression compile_expression(const string&,
                                      const vector<pair<string, Index>>&,
                                      const vector<pair<string, Index>>&);

CompiledExpression compile_expression(const string&, const Network*, const string& role = "Expression");
CompiledExpression compile_expression(const string&, const Model&, const string& role = "Expression");

CompiledExpression compile_elementary_symmetric(const vector<Index>& variables,
                                                const vector<float>& spans,
                                                Index order,
                                                float tolerance);

CompiledExpression compile_integrality(const string&, const Network*);

CompiledExpression compile_membership(const string&, const Network*, const vector<float>& allowed);

CompiledExpression compile_logic(const string&,
                                 const Network*,
                                 const pair<VectorR, VectorR>& input_domain,
                                 const vector<pair<Index, vector<float>>>& discrete_columns = {},
                                 LogicFormulation = LogicFormulation::Classical,
                                 float numeric_tolerance = 1e-6f);

CompiledExpression compile_logic(const string&,
                                 const Model&,
                                 const pair<VectorR, VectorR>& input_domain,
                                 const vector<pair<Index, vector<float>>>& discrete_columns = {},
                                 LogicFormulation = LogicFormulation::Classical,
                                 float numeric_tolerance = 1e-6f);

bool is_output_coupled(const CompiledExpression&);

bool is_univariate(const CompiledExpression&);

bool is_bare_variable(const CompiledExpression&);

void evaluate_input_gradient(const CompiledExpression&,
                             const VectorR& point,
                             const VectorR& output,
                             VectorR& gradient);

void evaluate_input_gradient(const CompiledExpression&,
                             const Eigen::VectorXd& point,
                             const Eigen::VectorXd& output,
                             Eigen::VectorXd& gradient);

VectorR evaluate_input_gradient(const CompiledExpression&, const VectorR& point, const VectorR& output);

void evaluate_output_gradient(const CompiledExpression&,
                              const VectorR& point,
                              const VectorR& output,
                              VectorR& gradient);

void evaluate_output_gradient(const CompiledExpression&,
                              const Eigen::VectorXd& point,
                              const Eigen::VectorXd& output,
                              Eigen::VectorXd& gradient);

}
