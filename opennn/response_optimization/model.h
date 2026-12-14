// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/core/pch.h"
#include "opennn/core/tensor_types.h"
#include "opennn/core/variable.h"
#include "opennn/response_optimization/expression_evaluator.h"

namespace opennn
{

class Network;

enum class ModelType { NeuralNetwork, ForecastingNetwork, Algebraic, ODE, PDE, ExternalSoftware };

class Model
{
public:

    enum class Derivatives { Analytical, Numerical };

    using ExternalFunction = function<MatrixR(const MatrixR&)>;

    Model() = default;

    explicit Model(Network*);

    Model(ModelType,
          const vector<Variable>& input_variables,
          const vector<Variable>& output_variables,
          const pair<VectorR, VectorR>& input_bounds);

    bool is_set() const noexcept;

    ModelType get_type() const;

    Network* get_network() const noexcept { return network; }

    const vector<Variable>& get_input_variables() const;
    const vector<Variable>& get_output_variables() const;

    Index get_inputs_number() const;
    Index get_outputs_number() const;

    Shape get_input_shape() const;

    pair<VectorR, VectorR> get_input_bounds() const;
    pair<VectorR, VectorR> get_domain() const;
    pair<VectorR, VectorR> get_output_range() const;

    string get_input_column_name(Index) const;

    vector<pair<Index, Index>> get_categorical_blocks() const;
    vector<Index> get_integer_columns() const;

    const vector<string>& get_expressions() const noexcept { return expressions; }

    Derivatives get_derivatives() const noexcept { return derivatives; }

    void set_expressions(const vector<string>&);
    void set_external_function(ExternalFunction);
    void set_past_inputs(const MatrixR&);
    void set_output_range(const pair<VectorR, VectorR>&);
    void set_derivatives(Derivatives);

    MatrixR calculate_outputs(const MatrixR&) const;
    VectorR calculate_output(const VectorR&) const;

    MatrixR calculate_jacobian(const VectorR& input, const VectorR& output) const;
    MatrixR calculate_numerical_jacobian(const VectorR& input) const;

private:

    ModelType type = ModelType::NeuralNetwork;

    Network* network = nullptr;

    vector<Variable> input_variables;
    vector<Variable> output_variables;

    pair<VectorR, VectorR> input_bounds;
    pair<VectorR, VectorR> output_range;

    VectorR past_inputs;

    vector<string> expressions;
    vector<CompiledExpression> output_expressions;

    ExternalFunction external_function;

    Derivatives derivatives = Derivatives::Analytical;
};

pair<VectorR, VectorR> get_output_range(const Network&);

}
