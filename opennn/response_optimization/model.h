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

    Model(const vector<Variable>& input_variables,
          const vector<Variable>& output_variables,
          const pair<VectorR, VectorR>& input_bounds);

    virtual ~Model() = default;

    virtual unique_ptr<Model> clone() const = 0;

    virtual ModelType get_type() const = 0;

    virtual bool is_set() const noexcept { return true; }

    virtual const vector<Variable>& get_input_variables() const { return input_variables; }
    virtual const vector<Variable>& get_output_variables() const { return output_variables; }

    virtual Index get_inputs_number() const { return get_features_number(input_variables); }
    virtual Index get_outputs_number() const { return get_features_number(output_variables); }

    virtual Shape get_input_shape() const { return {get_inputs_number()}; }

    virtual pair<VectorR, VectorR> get_input_bounds() const { return input_bounds; }
    virtual pair<VectorR, VectorR> get_domain() const;
    virtual pair<VectorR, VectorR> get_output_range() const;

    string get_input_column_name(Index) const;

    vector<pair<Index, Index>> get_categorical_blocks() const;
    vector<Index> get_integer_columns() const;

    Derivatives get_derivatives() const noexcept { return derivatives; }

    virtual void set_past_inputs(const MatrixR&);
    void set_output_range(const pair<VectorR, VectorR>&);
    void set_derivatives(Derivatives);

    virtual MatrixR calculate_outputs(const MatrixR&) const = 0;
    VectorR calculate_output(const VectorR&) const;

    virtual MatrixR calculate_jacobian(const VectorR&, const VectorR&) const { return {}; }
    MatrixR calculate_numerical_jacobian(const VectorR&) const;

protected:

    Model() = default;

    virtual void check_inputs(const MatrixR&) const;

    vector<Variable> input_variables;
    vector<Variable> output_variables;

    pair<VectorR, VectorR> input_bounds;
    pair<VectorR, VectorR> output_range;

    Derivatives derivatives = Derivatives::Numerical;
};


class NetworkModel final : public Model
{
public:

    explicit NetworkModel(Network* = nullptr);

    unique_ptr<Model> clone() const override { return make_unique<NetworkModel>(*this); }

    ModelType get_type() const override;

    bool is_set() const noexcept override { return network != nullptr; }

    Network* get_network() const noexcept { return network; }

    const vector<Variable>& get_input_variables() const override;
    const vector<Variable>& get_output_variables() const override;

    Index get_inputs_number() const override;
    Index get_outputs_number() const override;

    Shape get_input_shape() const override;

    pair<VectorR, VectorR> get_input_bounds() const override;
    pair<VectorR, VectorR> get_domain() const override;
    pair<VectorR, VectorR> get_output_range() const override;

    void set_past_inputs(const MatrixR&) override;

    MatrixR calculate_outputs(const MatrixR&) const override;
    MatrixR calculate_jacobian(const VectorR&, const VectorR&) const override;

private:

    Network* network = nullptr;

    VectorR past_inputs;
};


class AlgebraicModel final : public Model
{
public:

    AlgebraicModel(const vector<Variable>& input_variables,
                   const vector<Variable>& output_variables,
                   const pair<VectorR, VectorR>& input_bounds);

    unique_ptr<Model> clone() const override { return make_unique<AlgebraicModel>(*this); }

    ModelType get_type() const override { return ModelType::Algebraic; }

    const vector<string>& get_expressions() const noexcept { return expressions; }

    void set_expressions(const vector<string>&);

    MatrixR calculate_outputs(const MatrixR&) const override;
    MatrixR calculate_jacobian(const VectorR&, const VectorR&) const override;

private:

    vector<string> expressions;
    vector<CompiledExpression> output_expressions;
};


class ODEModel final : public Model
{
public:

    using Vector = Eigen::VectorXd;
    using Matrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Layout>;

    enum class Method { Automatic, DormandPrince54, RadauIIA5 };

    enum class Status { Success, MaximumSteps, MinimumStep, NonFinite };

    struct Statistics
    {
        Index accepted_steps = 0;
        Index rejected_steps = 0;
        Index stiff_steps = 0;
        Index function_evaluations = 0;
        Index jacobian_evaluations = 0;
        Index factorizations = 0;
        Index newton_iterations = 0;
        Index method_switches = 0;
    };

    struct Solution
    {
        Status status = Status::Success;
        Matrix states;
        double time = 0.0;
        double step = 0.0;
        Method method = Method::DormandPrince54;
        Statistics statistics;
    };

    using Model::Model;

    unique_ptr<Model> clone() const override { return make_unique<ODEModel>(*this); }

    ModelType get_type() const override { return ModelType::ODE; }

    const vector<string>& get_expressions() const noexcept { return expressions; }
    const vector<string>& get_initial_conditions() const noexcept { return initial_conditions; }
    const pair<string, string>& get_time_span() const noexcept { return time_span; }

    Method get_method() const noexcept { return method; }
    double get_relative_tolerance() const noexcept { return relative_tolerance; }
    const Vector& get_absolute_tolerances() const noexcept { return absolute_tolerances; }

    void set_expressions(const vector<string>&);
    void set_initial_conditions(const vector<string>&);
    void set_time_span(const string& initial_time, const string& final_time);

    void set_method(Method);
    void set_tolerances(double relative, double absolute);
    void set_absolute_tolerances(const Vector&);
    void set_initial_step(double);
    void set_maximum_step(double);
    void set_maximum_steps(Index);

    MatrixR calculate_outputs(const MatrixR&) const override;
    MatrixR calculate_trajectory(const VectorR&, Index points_number = 1) const;

    Solution solve(const VectorR&, const vector<double>& times) const;

private:

    void check_inputs(const MatrixR&) const override;

    Vector get_arguments(const VectorR&) const;

    vector<string> expressions;
    vector<CompiledExpression> derivative_expressions;

    vector<string> initial_conditions;
    vector<CompiledExpression> initial_expressions;

    pair<string, string> time_span;
    vector<CompiledExpression> time_expressions;

    Method method = Method::Automatic;

    double relative_tolerance = 1e-8;
    Vector absolute_tolerances = Vector::Constant(1, 1e-10);

    double initial_step = 0.0;
    double maximum_step = 0.0;

    Index maximum_steps = 100000;
};


class PDEModel final : public Model
{
public:

    using Model::Model;

    unique_ptr<Model> clone() const override { return make_unique<PDEModel>(*this); }

    ModelType get_type() const override { return ModelType::PDE; }

    MatrixR calculate_outputs(const MatrixR&) const override;
};


class ExternalModel final : public Model
{
public:

    using Function = function<MatrixR(const MatrixR&)>;

    using Model::Model;

    unique_ptr<Model> clone() const override { return make_unique<ExternalModel>(*this); }

    ModelType get_type() const override { return ModelType::ExternalSoftware; }

    void set_function(Function new_function) { external_function = move(new_function); }

    MatrixR calculate_outputs(const MatrixR&) const override;

private:

    Function external_function;
};

pair<VectorR, VectorR> get_output_range(const Network&);

}
