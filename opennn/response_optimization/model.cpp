// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/response_optimization/model.h"

#include "opennn/network/network.h"
#include "opennn/network/layers/clamping_layer.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/network/layers/layer_registry.h"
#include "opennn/network/layers/scaling_layer.h"
#include "opennn/core/string_utilities.h"

#include <Eigen/Eigenvalues>
#include <Eigen/LU>

namespace opennn
{

static bool calculate_activation_derivatives(const ActivationFunction activation, VectorR& values, VectorR& derivatives)
{
    if (activation == ActivationFunction::Softmax)
    {
        values = (values.array() - values.maxCoeff()).exp();
        values /= values.sum();
        derivatives = values;
        return true;
    }

    derivatives.resize(values.size());
    for (Index i = 0; i < values.size(); i++)
    {
        const float input = values(i);
        if (input == 0.0f && is_one_of(activation, ActivationFunction::ReLU, ActivationFunction::LeakyReLU))
            return false;
        values(i) = activation_forward_value(activation, input);
        if (activation == ActivationFunction::GELU) derivatives(i) = gelu_derivative(input);
        else if (activation == ActivationFunction::GELUTanh) derivatives(i) = gelu_tanh_derivative(input);
        else if (activation == ActivationFunction::SiLU) derivatives(i) = silu_derivative(input);
        else derivatives(i) = activation_derivative_from_output_value(activation, values(i));
    }
    return true;
}


static const CombinationOperator* get_dense_combination(const Dense& dense)
{
    if (dense.get_gated() || dense.get_batch_normalization() || dense.get_tied_weight().source
     || dense.get_operators().empty()) return nullptr;
    const auto* combination = dynamic_cast<const CombinationOperator*>(dense.get_operators().front());
    if (!combination || combination->transposed_inference_active || combination->tied_transposed) return nullptr;
    const TensorView& weights = combination->weights;
    if (!weights.get_data() || !weights.is_fp32() || weights.get_device() != Device::CPU
     || weights.get_shape() != Shape{dense.get_inputs_number(), dense.get_outputs_number()}) return nullptr;
    const TensorView& bias = combination->bias;
    if (combination->use_bias && (!bias.get_data() || !bias.is_fp32() || bias.get_device() != Device::CPU
                              || bias.size() != dense.get_outputs_number())) return nullptr;
    return combination;
}


static bool calculate_scaling_derivatives(const Scaling& layer, VectorR& values, VectorR& derivatives)
{
    const auto& scalers = layer.get_scalers();
    const auto& descriptives = layer.get_descriptives();
    if (Index(scalers.size()) != values.size() || scalers.size() != descriptives.size()
     || layer.get_operators().empty()) return false;
    const auto* operation = dynamic_cast<const ScaleOperator*>(layer.get_operators().front());
    if (!operation) return false;
    derivatives.resize(values.size());
    for (Index i = 0; i < values.size(); i++)
    {
        const ScalerMethod scaler = scalers[size_t(i)];
        if (scaler == ScalerMethod::Logarithm) return false;
        const Descriptives& descriptive = descriptives[size_t(i)];
        derivatives(i) = (layer.is_inverse() ? unscaling_affine : scaling_affine)
            (scaler, descriptive, layer.get_min_range(), layer.get_max_range()).slope;
        if (layer.is_inverse() && scaler == ScalerMethod::StandardDeviation
         && descriptive.standard_deviation <= EPSILON) derivatives(i) = 0.0f;
    }
    TensorView buffer(values.data(), {1, values.size()}, Type::FP32, Device::CPU);
    (layer.is_inverse() ? unscale : scale)(buffer, operation->minimums, operation->maximums,
        operation->means, operation->standard_deviations, operation->scalers,
        operation->min_range, operation->max_range, buffer);
    return true;
}


static bool calculate_clamping_derivatives(const Clamping& layer, VectorR& values, VectorR& derivatives)
{
    derivatives.setOnes(values.size());
    if (layer.get_clamping_method() == Clamping::ClampingMethod::NoClamping) return true;
    const VectorR lower = layer.get_lower_bounds();
    const VectorR upper = layer.get_upper_bounds();
    if (lower.size() != values.size() || upper.size() != values.size() || !lower.allFinite() || !upper.allFinite()
     || (lower.array() > upper.array()).any())
        return false;
    for (Index i = 0; i < values.size(); i++)
    {
        if (lower(i) != upper(i) && (values(i) == lower(i) || values(i) == upper(i))) return false;
        derivatives(i) = values(i) > lower(i) && values(i) < upper(i) ? 1.0f : 0.0f;
    }
    values = values.cwiseMax(lower).cwiseMin(upper);
    return true;
}


static bool is_sequential_cpu_network(const Network& network)
{
    if (network.get_device() != Device::CPU || network.get_activation_type() != Type::FP32) return false;
    const auto& layers = network.get_layers();
    const auto& sources = network.get_source_layers();
    if (layers.empty() || sources.size() != layers.size()) return false;
    Index inputs = network.get_inputs_number();
    for (size_t i = 0; i < layers.size(); i++)
    {
        const Layer& layer = *layers[i];
        if (sources[i].size() != 1 || sources[i][0] != Index(i) - 1
         || layer.get_input_shape().get_rank() != 1 || layer.get_output_shape().get_rank() != 1
         || layer.get_inputs_number() != inputs
         || layer.get_compute_device() != Device::CPU || layer.get_compute_dtype() != Type::FP32) return false;
        inputs = layer.get_outputs_number();
    }
    return true;
}


static MatrixR calculate_network_jacobian(const Network& network, const VectorR& point, const VectorR& output)
{
    if (!is_sequential_cpu_network(network)) return {};
    const auto& layers = network.get_layers();
    vector<VectorR> derivatives(layers.size());
    VectorR values = point;

    for (size_t i = 0; i < layers.size(); i++)
    {
        const Layer& layer = *layers[i];
        const LayerType type = layer.get_type();
        if (is_one_of(type, LayerType::Dense, LayerType::Activation))
        {
            if (type == LayerType::Dense)
            {
                const auto* combination = get_dense_combination(static_cast<const Dense&>(layer));
                if (!combination) return {};
                values = (combination->weights.as_matrix().transpose()*values).eval();
                if (combination->use_bias) values += combination->bias.as_vector();
            }
            if (!calculate_activation_derivatives(layer.get_output_activation(), values, derivatives[i])) return {};
        }
        else if (is_one_of(type, LayerType::Scaling, LayerType::Unscaling))
        {
            if (!calculate_scaling_derivatives(static_cast<const Scaling&>(layer), values, derivatives[i])) return {};
        }
        else if (type == LayerType::Clamping)
        {
            if (!calculate_clamping_derivatives(static_cast<const Clamping&>(layer), values, derivatives[i])) return {};
        }
        else return {};
        if (!values.allFinite() || !derivatives[i].allFinite()) return {};
    }
    if (values.size() != output.size() || !output.allFinite()
     || ((values - output).cwiseAbs().array() > 32.0f*numeric_limits<float>::epsilon()
           *output.cwiseAbs().cwiseMax(1.0f).array()).any()) return {};

    MatrixR jacobian = MatrixR::Identity(output.size(), output.size());
    for (size_t i = layers.size(); i-- > 0;)
    {
        const Layer& layer = *layers[i];
        if (is_one_of(layer.get_type(), LayerType::Dense, LayerType::Activation)
         && layer.get_output_activation() == ActivationFunction::Softmax)
        {
            const VectorR& probabilities = derivatives[i];
            const VectorR weighted = jacobian*probabilities;
            jacobian.array().rowwise() *= probabilities.transpose().array();
            jacobian.noalias() -= weighted*probabilities.transpose();
        }
        else
            jacobian.array().rowwise() *= derivatives[i].transpose().array();
        if (layer.get_type() == LayerType::Dense)
        {
            const auto* combination = static_cast<const CombinationOperator*>(layer.get_operators().front());
            jacobian = (jacobian*combination->weights.as_matrix().transpose()).eval();
        }
    }
    return jacobian.allFinite() ? jacobian : MatrixR{};
}


static pair<VectorR, VectorR> check_domain(pair<VectorR, VectorR> domain, const Index inputs_number)
{
    throw_if(domain.first.size() != inputs_number || domain.first.size() == 0
          || domain.second.size() != domain.first.size(), "The input domain has incompatible dimensions.");
    throw_if(!domain.first.allFinite() || !domain.second.allFinite()
          || !(domain.second - domain.first).allFinite()
          || (domain.first.array() > domain.second.array()).any(), "The input domain must have finite, ordered bounds.");
    return domain;
}


static vector<CompiledExpression> compile_expressions(const vector<string>& texts,
                                                      const vector<pair<string, Index>>& inputs,
                                                      const vector<pair<string, Index>>& outputs,
                                                      const bool numbers_allowed = false)
{
    vector<CompiledExpression> compiled;

    for (const string& text : texts)
    {
        const string_view number_text = trim_view(text);
        const char* const number_end = number_text.data() + number_text.size();
        float number = 0.0f;
        const auto [end, error] = from_chars(number_text.data(), number_end, number);

        if (numbers_allowed && error == errc{} && end == number_end && isfinite(number))
        {
            compiled.push_back({.text = text, .linearity = ExpressionLinearity::Linear, .linear_constant = number});
            continue;
        }

        try
        {
            compiled.push_back(compile_expression(text, inputs, outputs));
        }
        catch (const exception& e)
        {
            throw runtime_error("Model expression '" + text + "' cannot be read. " + e.what());
        }
    }

    return compiled;
}


pair<VectorR, VectorR> get_output_range(const Network& network)
{
    const Index outputs_number = network.get_outputs_number();

    const auto* unscaling = static_cast<const Scaling*>(network.get_first(LayerType::Unscaling));

    if (unscaling && unscaling->get_minimums().size() == outputs_number)
        return {unscaling->get_minimums(), unscaling->get_maximums()};

    return {VectorR::Zero(outputs_number), VectorR::Ones(outputs_number)};
}


Model::Model(const vector<Variable>& new_input_variables,
             const vector<Variable>& new_output_variables,
             const pair<VectorR, VectorR>& new_input_bounds)
    : input_variables(new_input_variables),
      output_variables(new_output_variables),
      input_bounds(new_input_bounds)
{
    throw_if(input_variables.empty() || output_variables.empty(), "A model needs input and output variables.");

    check_domain(input_bounds, get_features_number(input_variables));
}


pair<VectorR, VectorR> Model::get_domain() const
{
    return check_domain(get_input_bounds(), get_inputs_number());
}


pair<VectorR, VectorR> Model::get_output_range() const
{
    const Index outputs_number = get_outputs_number();

    if (output_range.first.size() == outputs_number) return output_range;

    return {VectorR::Zero(outputs_number), VectorR::Ones(outputs_number)};
}


string Model::get_input_column_name(const Index column) const
{
    for (const auto& [name, index] : get_variable_columns(get_input_variables()))
        if (index == column)
            return name;

    return "input column " + to_string(column);
}


vector<pair<Index, Index>> Model::get_categorical_blocks() const
{
    return opennn::get_categorical_blocks(get_input_variables());
}


vector<Index> Model::get_integer_columns() const
{
    vector<Index> columns;
    Index column = 0;

    for (const Variable& variable : get_input_variables())
    {
        if (variable.is_binary() || variable.type == VariableType::Integer) columns.push_back(column);
        column += variable.get_feature_count();
    }

    return columns;
}


void Model::set_past_inputs(const MatrixR&)
{
    throw runtime_error("Past inputs apply to networks that read a window of time steps.");
}


void Model::set_output_range(const pair<VectorR, VectorR>& new_output_range)
{
    throw_if(is_one_of(get_type(), ModelType::NeuralNetwork, ModelType::ForecastingNetwork),
             "A network model takes its output range from its unscaling layer.");

    const Index outputs_number = get_outputs_number();

    throw_if(new_output_range.first.size() != outputs_number || new_output_range.second.size() != outputs_number
          || !new_output_range.first.allFinite() || !new_output_range.second.allFinite()
          || (new_output_range.first.array() > new_output_range.second.array()).any(),
             "The output range needs finite, ordered bounds for each of the " + to_string(outputs_number) + " outputs.");

    output_range = new_output_range;
}


void Model::set_derivatives(const Derivatives new_derivatives)
{
    throw_if(!is_one_of(new_derivatives, Derivatives::Analytical, Derivatives::Numerical), "Invalid derivatives.");

    throw_if(new_derivatives == Derivatives::Analytical
             && !is_one_of(get_type(), ModelType::NeuralNetwork, ModelType::ForecastingNetwork, ModelType::Algebraic),
             "Only network and algebraic models have analytical derivatives.");

    derivatives = new_derivatives;
}


VectorR Model::calculate_output(const VectorR& input) const
{
    return calculate_outputs(input.transpose()).row(0).transpose();
}


MatrixR Model::calculate_numerical_jacobian(const VectorR& input) const
{
    const Index inputs_number = input.size();

    MatrixR probes = input.transpose().replicate(2*inputs_number, 1);

    for (Index j = 0; j < inputs_number; j++)
    {
        const float step = 1e-3f*(1.0f + abs(input(j)));
        probes(2*j, j) += step;
        probes(2*j + 1, j) -= step;
    }

    const MatrixR outputs = calculate_outputs(probes);

    MatrixR jacobian(outputs.cols(), inputs_number);

    for (Index j = 0; j < inputs_number; j++)
        jacobian.col(j) = (outputs.row(2*j) - outputs.row(2*j + 1)).transpose()/(probes(2*j, j) - probes(2*j + 1, j));

    return jacobian;
}


void Model::check_inputs(const MatrixR& inputs) const
{
    throw_if(!is_set(), "The model has not been set.");

    throw_if(inputs.cols() != get_inputs_number(),
             "The model takes " + to_string(get_inputs_number()) + " inputs, not " + to_string(inputs.cols()) + ".");
}


NetworkModel::NetworkModel(Network* new_network)
    : network(new_network)
{
    derivatives = Derivatives::Analytical;
}


ModelType NetworkModel::get_type() const
{
    return network && get_input_shape().get_rank() == 2 ? ModelType::ForecastingNetwork : ModelType::NeuralNetwork;
}


const vector<Variable>& NetworkModel::get_input_variables() const
{
    return network ? network->get_input_variables() : input_variables;
}


const vector<Variable>& NetworkModel::get_output_variables() const
{
    return network ? network->get_output_variables() : output_variables;
}


Index NetworkModel::get_inputs_number() const
{
    return network ? network->get_inputs_number() : 0;
}


Index NetworkModel::get_outputs_number() const
{
    return network ? network->get_outputs_number() : 0;
}


Shape NetworkModel::get_input_shape() const
{
    if (!network) return Model::get_input_shape();

    const Layer* scaling_layer = network->get_first(LayerType::Scaling);

    return scaling_layer ? scaling_layer->get_input_shape() : network->get_input_shape();
}


pair<VectorR, VectorR> NetworkModel::get_input_bounds() const
{
    if (!network) return input_bounds;

    const auto* scaling_layer = static_cast<const Scaling*>(network->get_first(LayerType::Scaling));

    throw_if(!scaling_layer, "The neural network has no scaling layer to take the input domain from.");

    return {scaling_layer->get_minimums(), scaling_layer->get_maximums()};
}


pair<VectorR, VectorR> NetworkModel::get_domain() const
{
    throw_if(!network, "The model has not been set.");

    pair<VectorR, VectorR> domain = get_input_bounds();
    const Shape window = get_input_shape();

    if (window.get_rank() == 2 && window[0] > 1)
    {
        throw_if(past_inputs.size() != (window[0] - 1)*window[1],
                 "The network reads a window of " + to_string(window[0]) + " time steps. Set the "
                 + to_string(window[0] - 1) + " steps before the present with set_past_inputs: "
                 "the optimization changes only the present step.");

        for (VectorR* bound : {&domain.first, &domain.second})
            *bound = (VectorR(past_inputs.size() + bound->size()) << past_inputs, *bound).finished();
    }

    return check_domain(move(domain), get_inputs_number());
}


pair<VectorR, VectorR> NetworkModel::get_output_range() const
{
    return network ? opennn::get_output_range(*network) : Model::get_output_range();
}


void NetworkModel::set_past_inputs(const MatrixR& new_past_inputs)
{
    throw_if(!network, "The model has not been set.");

    const Shape window = get_input_shape();

    throw_if(window.get_rank() != 2, "Past inputs apply to networks that read a window of time steps.");
    throw_if(new_past_inputs.rows() != window[0] - 1 || new_past_inputs.cols() != window[1],
             "The network reads " + to_string(window[0]) + " time steps of " + to_string(window[1])
             + " inputs. The past inputs are the " + to_string(window[0] - 1)
             + " steps before the present, oldest first: one row per step and one column per input.");
    throw_if(!new_past_inputs.allFinite(), "The past inputs must be finite.");

    past_inputs = Eigen::Map<const VectorR>(new_past_inputs.data(), new_past_inputs.size());
}


MatrixR NetworkModel::calculate_outputs(const MatrixR& inputs) const
{
    check_inputs(inputs);

    return network->calculate_outputs(inputs);
}


MatrixR NetworkModel::calculate_jacobian(const VectorR& input, const VectorR& output) const
{
    if (derivatives == Derivatives::Numerical || !network) return {};

    return calculate_network_jacobian(*network, input, output);
}


AlgebraicModel::AlgebraicModel(const vector<Variable>& new_input_variables,
                               const vector<Variable>& new_output_variables,
                               const pair<VectorR, VectorR>& new_input_bounds)
    : Model(new_input_variables, new_output_variables, new_input_bounds)
{
    derivatives = Derivatives::Analytical;
}


void AlgebraicModel::set_expressions(const vector<string>& new_expressions)
{
    throw_if(Index(new_expressions.size()) != get_outputs_number(),
             "An algebraic model gives each of its " + to_string(get_outputs_number())
             + " outputs by one expression of the inputs.");

    output_expressions = compile_expressions(new_expressions, get_variable_columns(input_variables), {});
    expressions = new_expressions;
}


MatrixR AlgebraicModel::calculate_outputs(const MatrixR& inputs) const
{
    check_inputs(inputs);

    throw_if(Index(output_expressions.size()) != get_outputs_number(),
             "Give the algebraic model one expression per output with set_expressions.");

    MatrixR outputs(inputs.rows(), get_outputs_number());
    VectorR input;

    for (Index i = 0; i < inputs.rows(); i++)
    {
        input = inputs.row(i).transpose();

        for (Index j = 0; j < outputs.cols(); j++)
            outputs(i, j) = output_expressions[size_t(j)].evaluate(input, {});
    }

    return outputs;
}


MatrixR AlgebraicModel::calculate_jacobian(const VectorR& input, const VectorR&) const
{
    if (derivatives == Derivatives::Numerical || output_expressions.empty()) return {};

    MatrixR jacobian(Index(output_expressions.size()), input.size());

    const VectorR no_outputs;
    VectorR gradient;

    for (Index i = 0; i < jacobian.rows(); i++)
    {
        evaluate_input_gradient(output_expressions[size_t(i)], input, no_outputs, gradient);
        jacobian.row(i) = gradient.transpose();
    }

    return jacobian.allFinite() ? jacobian : MatrixR{};
}


namespace
{

using Vector = ODEModel::Vector;
using Matrix = ODEModel::Matrix;
using Method = ODEModel::Method;
using Status = ODEModel::Status;
using Statistics = ODEModel::Statistics;
using ComplexVector = Eigen::VectorXcd;
using ComplexMatrix = Eigen::Matrix<complex<double>, Eigen::Dynamic, Eigen::Dynamic, Layout>;

constexpr double ROUNDOFF = numeric_limits<double>::epsilon();

constexpr double SAFETY = 0.9;

constexpr double STIFFNESS_LIMIT = 3.25;
constexpr double STIFFNESS_SCALE = 25.0;
constexpr double DAMPED_RADIUS = 2.9;
constexpr double UNDAMPED_RADIUS = 0.99;
constexpr double DAMPING = 0.18;
constexpr double STABILITY_MARGIN = 0.5;
constexpr Index SWITCH_VOTES = 15;
constexpr Index CALM_STEPS = 6;
constexpr Index EIGENVALUES_SIZE = 64;

constexpr std::array<double, 7> DORMAND_PRINCE_C{0.0, 1.0/5.0, 3.0/10.0, 4.0/5.0, 8.0/9.0, 1.0, 1.0};

const Eigen::Matrix<double, 7, 6, Layout> DORMAND_PRINCE_A{
    {0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
    {1.0/5.0, 0.0, 0.0, 0.0, 0.0, 0.0},
    {3.0/40.0, 9.0/40.0, 0.0, 0.0, 0.0, 0.0},
    {44.0/45.0, -56.0/15.0, 32.0/9.0, 0.0, 0.0, 0.0},
    {19372.0/6561.0, -25360.0/2187.0, 64448.0/6561.0, -212.0/729.0, 0.0, 0.0},
    {9017.0/3168.0, -355.0/33.0, 46732.0/5247.0, 49.0/176.0, -5103.0/18656.0, 0.0},
    {35.0/384.0, 0.0, 500.0/1113.0, 125.0/192.0, -2187.0/6784.0, 11.0/84.0}};

const Eigen::Matrix<double, 7, 1> DORMAND_PRINCE_E{
    {71.0/57600.0, 0.0, -71.0/16695.0, 71.0/1920.0, -17253.0/339200.0, 22.0/525.0, -1.0/40.0}};

constexpr Index NEWTON_ITERATIONS = 7;
constexpr double JACOBIAN_REUSE = 1e-3;
constexpr double KEPT_STEP_RATIO = 1.2;

const double SQRT6 = sqrt(6.0);

const std::array<double, 3> RADAU_C{(4.0 - SQRT6)/10.0, (4.0 + SQRT6)/10.0, 1.0};

const double RADAU_GAMMA = 30.0/(6.0 + cbrt(81.0) - cbrt(9.0));
const complex<double> RADAU_SHIFT = conj(1.0/complex<double>((12.0 - cbrt(81.0) + cbrt(9.0))/60.0,
                                                             (cbrt(81.0) + cbrt(9.0))*sqrt(3.0)/60.0));
const Eigen::Matrix3d RADAU_EIGENVALUES{{RADAU_GAMMA, 0.0, 0.0},
                                        {0.0, RADAU_SHIFT.real(), -RADAU_SHIFT.imag()},
                                        {0.0, RADAU_SHIFT.imag(), RADAU_SHIFT.real()}};

const Eigen::Matrix3d RADAU_T{
    {9.1232394870892942792e-02, -0.14125529502095420843, -3.0029194105147424492e-02},
    {0.24171793270710701896, 0.20412935229379993199, 0.38294211275726193779},
    {0.96604818261509293619, 1.0, 0.0}};

const Eigen::Matrix3d RADAU_TI = RADAU_T.inverse();

const Eigen::Vector3d RADAU_E{-(13.0 + 7.0*SQRT6)/3.0, (-13.0 + 7.0*SQRT6)/3.0, -1.0/3.0};


Vector calculate_scales(const Vector& absolute_tolerances, const double relative_tolerance,
                        const Vector& start, const Vector& end)
{
    return absolute_tolerances + relative_tolerance*start.cwiseAbs().cwiseMax(end.cwiseAbs());
}


double calculate_error_norm(const Vector& error, const Vector& scales)
{
    return sqrt(error.cwiseQuotient(scales).squaredNorm()/double(error.size()));
}


struct Spectrum
{
    double stability_step = numeric_limits<double>::infinity();
    double decay_rate = 0.0;
};


Spectrum analyze_spectrum(const Matrix& jacobian)
{
    const double bound = (jacobian.cwiseAbs()*Vector::Ones(jacobian.cols())).maxCoeff();

    double reach = bound/UNDAMPED_RADIUS;
    double decay_rate = bound;

    if (jacobian.rows() <= EIGENVALUES_SIZE)
    {
        const Eigen::EigenSolver<Eigen::MatrixXd> eigen(Eigen::MatrixXd(jacobian), false);

        if (eigen.info() == Eigen::Success)
        {
            const Eigen::ArrayXd moduli = eigen.eigenvalues().array().abs();
            const Eigen::ArrayXd real = eigen.eigenvalues().array().real();

            reach = (-real >= DAMPING*moduli).select(moduli/DAMPED_RADIUS, moduli/UNDAMPED_RADIUS)
                        .maxCoeff<Eigen::PropagateNumbers>();
            decay_rate = (real < 0.0).select(moduli, 0.0).maxCoeff<Eigen::PropagateNumbers>();
        }
    }

    return {reach > 0.0 ? 1.0/reach : numeric_limits<double>::infinity(), decay_rate};
}


struct Integration
{
    const vector<CompiledExpression>& expressions;
    Vector& arguments;
    Statistics& statistics;
    double relative_tolerance = 0.0;
    Vector absolute_tolerances;
    Method method = Method::Automatic;
    double initial_step = 0.0;
    double maximum_step = 0.0;
    Index maximum_steps = 0;

    bool evaluate(const double time, const Vector& state, Vector& derivatives) const
    {
        arguments(arguments.size() - 1) = time;
        derivatives.resize(state.size());

        for (Index i = 0; i < state.size(); i++)
            derivatives(i) = expressions[size_t(i)].evaluate_double(arguments, state);

        statistics.function_evaluations++;

        return derivatives.allFinite();
    }

    Matrix calculate_jacobian(const double time, const Vector& state, const Vector& derivatives,
                              const double step) const
    {
        const Index size = state.size();
        Matrix jacobian(size, size);
        Vector gradient;

        statistics.jacobian_evaluations++;
        arguments(arguments.size() - 1) = time;

        for (Index i = 0; i < size; i++)
        {
            evaluate_output_gradient(expressions[size_t(i)], arguments, state, gradient);
            jacobian.row(i) = gradient.transpose();
        }

        if (jacobian.allFinite()) return jacobian;

        jacobian.setZero();

        const Vector scales = calculate_scales(absolute_tolerances, relative_tolerance, state, state);
        const double derivative_norm = calculate_error_norm(derivatives, scales);
        const double multiple = derivative_norm > 0.0
            ? 1000.0*abs(step)*ROUNDOFF*double(size)*derivative_norm
            : 1.0;

        Vector probe = state;
        Vector probe_derivatives;

        for (Index j = 0; j < size; j++)
        {
            const double increment = max(sqrt(ROUNDOFF)*abs(state(j)), multiple*scales(j));

            for (const double sign : {1.0, -1.0})
            {
                probe(j) = state(j) + sign*increment;

                if (!evaluate(time, probe, probe_derivatives)) continue;

                jacobian.col(j) = (probe_derivatives - derivatives)/(probe(j) - state(j));
                break;
            }

            probe(j) = state(j);
        }

        return jacobian;
    }
};


class StepController
{
public:

    struct Settings
    {
        double exponent = 0.2;
        double memory = 0.0;
        bool predictive = false;
        double shrink = 0.2;
        double growth = 10.0;
    };

    StepController() = default;

    explicit StepController(const Settings& new_settings) : settings(new_settings) {}

    double propose(const double step, const double error, const double safety, const bool accepted) const
    {
        double factor = safety*pow(error, -settings.exponent);

        if (accepted)
        {
            factor *= pow(last_error, settings.memory);

            if (settings.predictive && accepted_step > 0.0)
                factor = min(factor, SAFETY*(step/accepted_step)*pow(accepted_error/(error*error), settings.exponent));

            if (rejected) factor = min(factor, 1.0);
        }

        return step*clamp(factor, settings.shrink, settings.growth);
    }

    void record(const double step, const double error, const bool accepted)
    {
        rejected = !accepted;

        if (!accepted) return;

        last_error = max(error, 1e-4);
        accepted_error = max(error, 1e-2);
        accepted_step = step;
    }

private:

    Settings settings;

    double last_error = 1e-4;
    double accepted_error = 1.0;
    double accepted_step = 0.0;

    bool rejected = false;
};


class DormandPrince
{
public:

    static constexpr StepController::Settings CONTROL{0.17, 0.04, false, 0.2, 10.0};

    struct Attempt
    {
        bool finite = false;
        double error = 0.0;
        double stiffness = 0.0;
    };

    Attempt try_step(const Integration& integration, const double time, const Vector& start,
                     const Vector& start_derivatives, const double step)
    {
        stages.resize(start.size(), 7);
        stages.col(0) = start_derivatives;

        for (Index i = 1; i < 7; i++)
        {
            state = start + step*(stages.leftCols(i)*DORMAND_PRINCE_A.row(i).head(i).transpose());

            if (i == 5) sixth_state = state;

            if (!integration.evaluate(time + DORMAND_PRINCE_C[i]*step, state, derivatives)) return {};

            stages.col(i) = derivatives;
        }

        const Vector scales = calculate_scales(integration.absolute_tolerances, integration.relative_tolerance,
                                               start, state);
        const double distance = (state - sixth_state).norm();

        return {true,
                calculate_error_norm(step*(stages*DORMAND_PRINCE_E), scales),
                distance > 0.0 ? abs(step)*(stages.col(6) - stages.col(5)).norm()/distance : 0.0};
    }

    const Vector& get_state() const { return state; }
    const Vector& get_derivatives() const { return derivatives; }

private:

    Matrix stages;

    Vector state;
    Vector sixth_state;
    Vector derivatives;
};


class RadauIIA
{
public:

    static constexpr StepController::Settings CONTROL{0.25, 0.0, true, 0.2, 8.0};

    struct Attempt
    {
        bool converged = false;
        double error = 0.0;
        double safety = SAFETY;
        double shrink = 0.5;
    };

    void reset(const Integration& integration, Matrix new_jacobian)
    {
        relative_tolerance = min(0.1*pow(integration.relative_tolerance, 2.0/3.0),
                                 0.5*integration.relative_tolerance);
        absolute_tolerances = integration.absolute_tolerances*(relative_tolerance/integration.relative_tolerance);
        newton_tolerance = max(10.0*ROUNDOFF/relative_tolerance, min(0.03, sqrt(relative_tolerance)));

        jacobian = move(new_jacobian);
        jacobian_current = jacobian.size() != 0;
        refresh_jacobian = !jacobian_current;
        spectrum.reset();
        factored_step = 0.0;
        polynomial_step = 0.0;
        contraction_factor = 1.0;
        rejected = false;
    }

    Attempt try_step(const Integration& integration, const double time, const Vector& state,
                     const Vector& derivatives, const double step)
    {
        if (refresh_jacobian)
        {
            jacobian = integration.calculate_jacobian(time, state, derivatives, step);
            jacobian_current = true;
            refresh_jacobian = false;
            spectrum.reset();
            factored_step = 0.0;
        }

        if (factored_step != step && !factorize(integration.statistics, step)) return {};

        const Vector scales = calculate_scales(absolute_tolerances, relative_tolerance, state, state);

        start_newton(step, state.size());

        Attempt attempt = solve_stages(integration, time, state, step, scales);

        if (attempt.converged)
            attempt.error = estimate_error(integration, time, state, derivatives, step, scales);

        return attempt;
    }

    void accept(const double step)
    {
        polynomial[0] = (z.col(1) - z.col(2))/(RADAU_C[1] - 1.0);
        const Vector divided = (z.col(0) - z.col(1))/(RADAU_C[0] - RADAU_C[1]);
        polynomial[1] = (divided - polynomial[0])/(RADAU_C[0] - 1.0);
        polynomial[2] = polynomial[1] - (divided - z.col(0)/RADAU_C[0])/RADAU_C[1];
        polynomial_step = step;

        refresh_jacobian = contraction > JACOBIAN_REUSE;
        jacobian_current = false;
        rejected = false;
    }

    void reject()
    {
        rejected = true;
        refresh_jacobian = !jacobian_current;
    }

    double keep_step(const double step, const double proposal) const
    {
        const double ratio = proposal/step;

        return contraction <= JACOBIAN_REUSE && ratio >= 1.0 && ratio <= KEPT_STEP_RATIO ? step : proposal;
    }

    const Spectrum& get_spectrum()
    {
        if (!spectrum) spectrum = analyze_spectrum(jacobian);

        return *spectrum;
    }

    bool is_first() const { return polynomial_step == 0.0; }

    Vector get_increment() const { return z.col(2); }

private:

    bool factorize(Statistics& statistics, const double step)
    {
        const auto is_regular = [](const auto& factors)
        {
            return factors.diagonal().allFinite() && factors.diagonal().cwiseAbs().minCoeff() > 0.0;
        };

        Matrix real_matrix = -jacobian;
        real_matrix.diagonal().array() += RADAU_GAMMA/step;

        ComplexMatrix complex_matrix = (-jacobian).cast<complex<double>>();
        complex_matrix.diagonal().array() += RADAU_SHIFT/step;

        real_factors.compute(real_matrix);
        complex_factors.compute(complex_matrix);
        statistics.factorizations++;

        factored_step = is_regular(real_factors.matrixLU()) && is_regular(complex_factors.matrixLU()) ? step : 0.0;

        return factored_step != 0.0;
    }

    void start_newton(const double step, const Index size)
    {
        z.setZero(size, 3);
        w.setZero(size, 3);

        if (polynomial_step == 0.0) return;

        const double ratio = step/polynomial_step;

        for (Index i = 0; i < 3; i++)
        {
            const double s = RADAU_C[i]*ratio;
            z.col(i) = s*(polynomial[0]
                          + (s - RADAU_C[1] + 1.0)*(polynomial[1] + (s - RADAU_C[0] + 1.0)*polynomial[2]));
        }

        w = z*RADAU_TI.transpose();
    }

    Attempt solve_stages(const Integration& integration, const double time, const Vector& state, const double step,
                         const Vector& scales)
    {
        std::array<Vector, 3> stage_derivatives;
        double previous_norm = 0.0;
        double previous_ratio = 0.0;

        contraction_factor = pow(max(contraction_factor, ROUNDOFF), 0.8);
        contraction = JACOBIAN_REUSE;

        for (Index iteration = 1; iteration <= NEWTON_ITERATIONS; iteration++)
        {
            for (size_t i = 0; i < 3; i++)
                if (!integration.evaluate(time + RADAU_C[i]*step, state + z.col(i), stage_derivatives[i])) return {};

            integration.statistics.newton_iterations++;

            const double norm = update_stages(stage_derivatives, step, scales);

            if (!isfinite(norm)) return {};

            if (iteration > 1 && iteration < NEWTON_ITERATIONS)
            {
                const double ratio = norm/previous_norm;
                contraction = iteration == 2 ? ratio : sqrt(ratio*previous_ratio);
                previous_ratio = ratio;

                if (contraction >= 0.99) return {};

                contraction_factor = contraction/(1.0 - contraction);

                const double left = double(NEWTON_ITERATIONS - 1 - iteration);
                const double miss = contraction_factor*norm*pow(contraction, left)/newton_tolerance;

                if (miss >= 1.0)
                    return {false, 0.0, SAFETY, 0.8*pow(clamp(miss, 1e-4, 20.0), -1.0/(4.0 + left))};
            }

            previous_norm = max(norm, ROUNDOFF);

            if (contraction_factor*norm <= newton_tolerance)
                return {true,
                        0.0,
                        SAFETY*double(1 + 2*NEWTON_ITERATIONS)/double(iteration + 2*NEWTON_ITERATIONS),
                        1.0};
        }

        return {};
    }

    double update_stages(const std::array<Vector, 3>& stage_derivatives, const double step, const Vector& scales)
    {
        Matrix right(w.rows(), 3);
        right << stage_derivatives[0], stage_derivatives[1], stage_derivatives[2];
        right = right*RADAU_TI.transpose() - w*(RADAU_EIGENVALUES/step).transpose();

        ComplexVector complex_right(w.rows());
        complex_right.real() = right.col(1);
        complex_right.imag() = right.col(2);

        const ComplexVector complex_change = complex_factors.solve(complex_right);

        Matrix change(w.rows(), 3);
        change << real_factors.solve(right.col(0)), complex_change.real(), complex_change.imag();

        w += change;
        z = w*RADAU_T.transpose();

        return sqrt((change.array().colwise()/scales.array()).square().sum()/double(change.size()));
    }

    double estimate_error(const Integration& integration, const double time, const Vector& state,
                          const Vector& derivatives, const double step, const Vector& scales) const
    {
        const Vector combination = z*RADAU_E/step;

        Vector estimate = real_factors.solve(derivatives + combination);
        const double error = max(calculate_error_norm(estimate, scales), 1e-10);

        if (!(error >= 1.0) || !(is_first() || rejected)) return error;

        Vector refined;

        if (!integration.evaluate(time, state + estimate, refined)) return error;

        estimate = real_factors.solve(refined + combination);

        return max(calculate_error_norm(estimate, scales), 1e-10);
    }

    double relative_tolerance = 0.0;
    Vector absolute_tolerances;
    double newton_tolerance = 0.0;

    Matrix jacobian;
    bool jacobian_current = false;
    bool refresh_jacobian = true;
    optional<Spectrum> spectrum;

    Eigen::PartialPivLU<Matrix> real_factors;
    Eigen::PartialPivLU<ComplexMatrix> complex_factors;
    double factored_step = 0.0;

    Matrix z;
    Matrix w;
    std::array<Vector, 3> polynomial;
    double polynomial_step = 0.0;

    double contraction = JACOBIAN_REUSE;
    double contraction_factor = 1.0;

    bool rejected = false;
};


class Integrator
{
public:

    Integrator(const Integration& new_integration, const double initial_time, const Vector& initial_state,
               const double new_direction)
        : integration(new_integration),
          method(new_integration.method == Method::RadauIIA5 ? Method::RadauIIA5 : Method::DormandPrince54),
          stiffness_limit(min(STIFFNESS_LIMIT, STIFFNESS_SCALE*pow(new_integration.relative_tolerance, 0.2))),
          direction(new_direction),
          time(initial_time),
          state(initial_state)
    {
    }

    bool advance(const double target)
    {
        while (direction*(target - time) > 0.0)
        {
            if (!started && !start()) return false;

            if (attempts >= integration.maximum_steps) return fail(Status::MaximumSteps);

            if (step < 10.0*abs(nextafter(time, direction*numeric_limits<double>::infinity()) - time))
                return fail(Status::MinimumStep);

            attempts++;

            const double remaining = abs(target - time);
            const bool lands = remaining <= 1.01*step;
            const double trial = lands ? remaining : step;
            const double next_time = lands ? target : time + direction*trial;

            const bool going = method == Method::RadauIIA5 ? try_radau(trial, next_time, lands)
                                                           : try_dormand_prince(trial, next_time, lands);
            if (!going) return false;
        }

        return true;
    }

    Status get_status() const { return status; }
    double get_time() const { return time; }
    const Vector& get_state() const { return state; }
    double get_step() const { return step; }
    Method get_method() const { return method; }

private:

    bool start()
    {
        started = true;

        if (!integration.evaluate(time, state, derivatives)) return fail(Status::NonFinite);

        step = min(integration.initial_step > 0.0 ? integration.initial_step : estimate_initial_step(),
                   integration.maximum_step);

        if (integration.method != Method::Automatic)
        {
            set_method(integration.method, {});
            return true;
        }

        Matrix jacobian = integration.calculate_jacobian(time, state, derivatives, step);
        const bool stiff = step*analyze_spectrum(jacobian).decay_rate >= stiffness_limit;

        set_method(stiff ? Method::RadauIIA5 : Method::DormandPrince54, move(jacobian));

        return true;
    }

    double estimate_initial_step() const
    {
        const Vector scales = calculate_scales(integration.absolute_tolerances, integration.relative_tolerance,
                                               state, state);
        const double state_norm = calculate_error_norm(state, scales);
        const double derivative_norm = calculate_error_norm(derivatives, scales);
        const double guess = min(state_norm < 1e-5 || derivative_norm < 1e-5 ? 1e-6 : 0.01*state_norm/derivative_norm,
                                 integration.maximum_step);

        Vector probe;

        if (!integration.evaluate(time + direction*guess, state + (direction*guess)*derivatives, probe)) return guess;

        const double largest = max(derivative_norm, calculate_error_norm(probe - derivatives, scales)/guess);
        const double second = largest <= 1e-15 ? max(1e-6, 1e-3*guess) : pow(0.01/largest, 0.2);

        return min({100.0*guess, second, integration.maximum_step});
    }

    bool try_dormand_prince(const double trial, const double next_time, const bool lands)
    {
        const DormandPrince::Attempt attempt =
            dormand_prince.try_step(integration, time, state, derivatives, direction*trial);

        const bool finite = attempt.finite && isfinite(attempt.error);
        const bool accepted = finite && attempt.error <= 1.0;
        const double proposal = finite ? controller.propose(trial, attempt.error, SAFETY, accepted)
                                       : DormandPrince::CONTROL.shrink*trial;

        controller.record(trial, attempt.error, accepted);

        if (!accepted) return reject(proposal);

        accept(next_time, dormand_prince.get_state(), dormand_prince.get_derivatives(), proposal, lands);

        if (integration.method == Method::Automatic) vote_for_radau(attempt.stiffness, trial);

        return true;
    }

    bool try_radau(const double trial, const double next_time, const bool lands)
    {
        const RadauIIA::Attempt attempt = radau.try_step(integration, time, state, derivatives, direction*trial);

        if (!attempt.converged || !isfinite(attempt.error))
            return reject_radau(attempt.shrink*trial);

        if (attempt.error >= 1.0)
            return reject_radau(radau.is_first() ? 0.1*trial
                                                 : controller.propose(trial, attempt.error, attempt.safety, false));

        const Vector new_state = state + radau.get_increment();
        Vector new_derivatives;

        if (!integration.evaluate(next_time, new_state, new_derivatives)) return reject_radau(0.5*trial);

        const double proposal = controller.propose(trial, attempt.error, attempt.safety, true);

        controller.record(trial, attempt.error, true);
        radau.accept(direction*trial);
        accept(next_time, new_state, new_derivatives, radau.keep_step(trial, proposal), lands);
        integration.statistics.stiff_steps++;

        if (integration.method == Method::Automatic) vote_for_dormand_prince();

        return true;
    }

    void accept(const double new_time, const Vector& new_state, const Vector& new_derivatives,
                const double proposal, const bool lands)
    {
        time = new_time;
        state = new_state;
        derivatives = new_derivatives;
        step = min(lands ? max(proposal, step) : proposal, integration.maximum_step);
        integration.statistics.accepted_steps++;
    }

    bool reject(const double proposal)
    {
        step = proposal;
        integration.statistics.rejected_steps++;

        return true;
    }

    bool reject_radau(const double proposal)
    {
        radau.reject();
        controller.record(0.0, 0.0, false);

        return reject(proposal);
    }

    void vote_for_radau(const double stiffness, const double trial)
    {
        if (stiffness >= stiffness_limit)
        {
            votes++;
            calm_steps = 0;
        }
        else if (++calm_steps >= CALM_STEPS)
            votes = 0;

        if (votes < needed_votes) return;

        votes = 0;

        Matrix jacobian = integration.calculate_jacobian(time, state, derivatives, trial);

        if (trial*analyze_spectrum(jacobian).decay_rate >= STABILITY_MARGIN*stiffness_limit)
            switch_method(move(jacobian));
        else
            needed_votes *= 2;
    }

    void vote_for_dormand_prince()
    {
        const Spectrum& spectrum = radau.get_spectrum();
        const double explicit_step = min(spectrum.stability_step,
                                         spectrum.decay_rate > 0.0 ? stiffness_limit/spectrum.decay_rate
                                                                   : numeric_limits<double>::infinity());

        votes = step <= STABILITY_MARGIN*explicit_step ? votes + 1 : 0;

        if (votes >= SWITCH_VOTES) switch_method({});
    }

    void set_method(const Method new_method, Matrix jacobian)
    {
        method = new_method;
        votes = 0;
        needed_votes = SWITCH_VOTES;
        calm_steps = 0;
        controller = StepController(method == Method::RadauIIA5 ? RadauIIA::CONTROL : DormandPrince::CONTROL);

        if (method == Method::RadauIIA5) radau.reset(integration, move(jacobian));
    }

    void switch_method(Matrix jacobian)
    {
        set_method(method == Method::RadauIIA5 ? Method::DormandPrince54 : Method::RadauIIA5, move(jacobian));
        integration.statistics.method_switches++;
    }

    bool fail(const Status new_status)
    {
        status = new_status;

        return false;
    }

    Integration integration;
    StepController controller;
    DormandPrince dormand_prince;
    RadauIIA radau;

    Method method = Method::DormandPrince54;
    Status status = Status::Success;
    double stiffness_limit = STIFFNESS_LIMIT;

    double direction = 1.0;
    double time = 0.0;
    Vector state;
    Vector derivatives;
    double step = 0.0;

    bool started = false;
    Index attempts = 0;
    Index votes = 0;
    Index needed_votes = SWITCH_VOTES;
    Index calm_steps = 0;
};

}


void ODEModel::set_expressions(const vector<string>& new_expressions)
{
    throw_if(Index(new_expressions.size()) != get_outputs_number(),
             "An ODE model gives the derivative of each of its " + to_string(get_outputs_number())
             + " outputs by a number or an expression of the inputs, the outputs and the time t.");

    vector<pair<string, Index>> inputs = get_variable_columns(input_variables);
    const vector<pair<string, Index>> outputs = get_variable_columns(output_variables);

    vector<string> names{"t"};

    for (const auto& [name, column] : inputs) names.push_back(name);
    for (const auto& [name, column] : outputs) names.push_back(name);

    ranges::sort(names);

    throw_if(ranges::adjacent_find(names) != names.end(),
             "The inputs and outputs of an ODE model need distinct names, and t is its time.");

    inputs.emplace_back("t", get_inputs_number());

    derivative_expressions = compile_expressions(new_expressions, inputs, outputs, true);
    expressions = new_expressions;
}


void ODEModel::set_initial_conditions(const vector<string>& new_initial_conditions)
{
    throw_if(Index(new_initial_conditions.size()) != get_outputs_number(),
             "An ODE model starts each of its " + to_string(get_outputs_number())
             + " outputs from a number or an expression of the inputs.");

    initial_expressions = compile_expressions(new_initial_conditions, get_variable_columns(input_variables), {}, true);
    initial_conditions = new_initial_conditions;
}


void ODEModel::set_time_span(const string& initial_time, const string& final_time)
{
    time_expressions = compile_expressions({initial_time, final_time}, get_variable_columns(input_variables), {}, true);
    time_span = {initial_time, final_time};
}


void ODEModel::set_method(const Method new_method)
{
    throw_if(!is_one_of(new_method, Method::Automatic, Method::DormandPrince54, Method::RadauIIA5),
             "Invalid ODE method.");

    method = new_method;
}


void ODEModel::set_tolerances(const double relative, const double absolute)
{
    throw_if(!(relative > 10.0*ROUNDOFF && relative < 1.0),
             "The relative tolerance of an ODE must lie above ten machine epsilons and below 1.");

    set_absolute_tolerances(Vector::Constant(1, absolute));

    relative_tolerance = relative;
}


void ODEModel::set_absolute_tolerances(const Vector& absolute)
{
    throw_if(absolute.size() != 1 && absolute.size() != get_outputs_number(),
             "Give the ODE model one absolute tolerance, or one for each of its "
             + to_string(get_outputs_number()) + " outputs.");
    throw_if(!absolute.allFinite() || (absolute.array() <= 0.0).any(),
             "The absolute tolerances of an ODE must be positive and finite.");

    absolute_tolerances = absolute;
}


void ODEModel::set_initial_step(const double step)
{
    throw_if(!isfinite(step) || step < 0.0, "The initial step of an ODE must be positive, or 0 to estimate it.");

    initial_step = step;
}


void ODEModel::set_maximum_step(const double step)
{
    throw_if(!isfinite(step) || step < 0.0, "The maximum step of an ODE must be positive, or 0 for the whole span.");

    maximum_step = step;
}


void ODEModel::set_maximum_steps(const Index steps)
{
    throw_if(steps < 1, "An ODE solution needs at least one step.");

    maximum_steps = steps;
}


MatrixR ODEModel::calculate_outputs(const MatrixR& inputs) const
{
    check_inputs(inputs);

    const Index outputs_number = get_outputs_number();

    MatrixR outputs(inputs.rows(), outputs_number);

    #pragma omp parallel for schedule(dynamic) if(inputs.rows() > 1)
    for (Index i = 0; i < inputs.rows(); i++)
    {
        try
        {
            const VectorR input = inputs.row(i).transpose();
            const double final_time = time_expressions[1].evaluate_double(get_arguments(input), {});
            outputs.row(i) = solve(input, {final_time}).states.cast<float>();
        }
        catch (...)
        {
            outputs.row(i).setConstant(numeric_limits<float>::quiet_NaN());
        }
    }

    return outputs;
}


MatrixR ODEModel::calculate_trajectory(const VectorR& input, const Index points_number) const
{
    throw_if(points_number < 1, "A trajectory needs at least one point.");

    const Vector arguments = get_arguments(input);
    const Vector no_outputs;
    const double initial_time = time_expressions[0].evaluate_double(arguments, no_outputs);
    const double final_time = time_expressions[1].evaluate_double(arguments, no_outputs);
    const Vector times = Vector::LinSpaced(points_number, initial_time, final_time);

    MatrixR trajectory = MatrixR::Constant(points_number, get_outputs_number() + 1,
                                           numeric_limits<float>::quiet_NaN());
    trajectory.col(0) = times.cast<float>();

    if (isfinite(initial_time) && isfinite(final_time))
        trajectory.rightCols(get_outputs_number()) =
            solve(input, vector<double>(times.begin(), times.end())).states.cast<float>();

    return trajectory;
}


ODEModel::Solution ODEModel::solve(const VectorR& input, const vector<double>& times) const
{
    Vector arguments = get_arguments(input);

    throw_if(times.empty(), "Give the ODE model the times to reach.");

    const Vector no_outputs;
    const double initial_time = time_expressions[0].evaluate_double(arguments, no_outputs);
    Vector initial_state(get_outputs_number());

    for (Index i = 0; i < initial_state.size(); i++)
        initial_state(i) = initial_expressions[size_t(i)].evaluate_double(arguments, no_outputs);

    Solution solution;
    solution.states.setConstant(Index(times.size()), initial_state.size(), numeric_limits<double>::quiet_NaN());

    if (!isfinite(initial_time) || !initial_state.allFinite())
    {
        solution.status = Status::NonFinite;
        return solution;
    }

    const double direction = times.back() < initial_time ? -1.0 : 1.0;

    for (size_t i = 0; i < times.size(); i++)
        throw_if(!isfinite(times[i]) || direction*(times[i] - (i == 0 ? initial_time : times[i - 1])) < 0.0,
                 "The times of an ODE solution must be finite and ordered away from the initial time.");

    const Integration integration{derivative_expressions,
                                  arguments,
                                  solution.statistics,
                                  relative_tolerance,
                                  absolute_tolerances.size() == 1
                                      ? Vector(Vector::Constant(initial_state.size(), absolute_tolerances(0)))
                                      : absolute_tolerances,
                                  method,
                                  initial_step,
                                  maximum_step > 0.0 ? maximum_step : abs(times.back() - initial_time),
                                  maximum_steps};

    Integrator integrator(integration, initial_time, initial_state, direction);

    for (size_t i = 0; i < times.size() && integrator.advance(times[i]); i++)
        solution.states.row(Index(i)) = integrator.get_state().transpose();

    solution.status = integrator.get_status();
    solution.time = integrator.get_time();
    solution.step = integrator.get_step();
    solution.method = integrator.get_method();

    return solution;
}


void ODEModel::check_inputs(const MatrixR& inputs) const
{
    Model::check_inputs(inputs);

    const Index outputs_number = get_outputs_number();

    throw_if(Index(derivative_expressions.size()) != outputs_number,
             "Give the ODE model the derivative of each output with set_expressions.");
    throw_if(Index(initial_expressions.size()) != outputs_number,
             "Give the ODE model the initial value of each output with set_initial_conditions.");
    throw_if(time_expressions.size() != 2, "Give the ODE model its time span with set_time_span.");
}


ODEModel::Vector ODEModel::get_arguments(const VectorR& input) const
{
    check_inputs(input.transpose());

    Vector arguments = Vector::Zero(input.size() + 1);
    arguments.head(input.size()) = input.cast<double>();

    return arguments;
}


MatrixR PDEModel::calculate_outputs(const MatrixR& inputs) const
{
    check_inputs(inputs);

    throw runtime_error("PDE models have no solver yet.");
}


MatrixR ExternalModel::calculate_outputs(const MatrixR& inputs) const
{
    check_inputs(inputs);

    throw_if(!external_function, "Set the function that runs the external software with set_function.");

    MatrixR outputs = external_function(inputs);

    throw_if(outputs.rows() != inputs.rows() || outputs.cols() != get_outputs_number(),
             "The external software must return one row of " + to_string(get_outputs_number())
             + " outputs for each row of inputs.");

    return outputs;
}

}
