// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/response_optimization/model.h"

#include "opennn/network/network.h"
#include "opennn/network/layers/clamping_layer.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/network/layers/layer_registry.h"
#include "opennn/network/layers/scaling_layer.h"

namespace opennn
{

static bool is_network_type(const ModelType type)
{
    return is_one_of(type, ModelType::NeuralNetwork, ModelType::ForecastingNetwork);
}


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


pair<VectorR, VectorR> get_output_range(const Network& network)
{
    const Index outputs_number = network.get_outputs_number();

    const auto* unscaling = static_cast<const Scaling*>(network.get_first(LayerType::Unscaling));

    if (unscaling && unscaling->get_minimums().size() == outputs_number)
        return {unscaling->get_minimums(), unscaling->get_maximums()};

    return {VectorR::Zero(outputs_number), VectorR::Ones(outputs_number)};
}


Model::Model(Network* new_network)
    : network(new_network)
{
}


Model::Model(const ModelType new_type,
             const vector<Variable>& new_input_variables,
             const vector<Variable>& new_output_variables,
             const pair<VectorR, VectorR>& new_input_bounds)
    : type(new_type),
      input_variables(new_input_variables),
      output_variables(new_output_variables),
      input_bounds(new_input_bounds),
      derivatives(new_type == ModelType::Algebraic ? Derivatives::Analytical : Derivatives::Numerical)
{
    throw_if(is_network_type(type), "A network model is made from its network.");
    throw_if(!is_one_of(type, ModelType::Algebraic, ModelType::ODE, ModelType::PDE, ModelType::ExternalSoftware),
             "Invalid model type.");
    throw_if(input_variables.empty() || output_variables.empty(), "A model needs input and output variables.");

    get_domain();
}


bool Model::is_set() const noexcept
{
    return network || !is_network_type(type);
}


ModelType Model::get_type() const
{
    if (!network) return type;

    return get_input_shape().get_rank() == 2 ? ModelType::ForecastingNetwork : ModelType::NeuralNetwork;
}


const vector<Variable>& Model::get_input_variables() const
{
    return network ? network->get_input_variables() : input_variables;
}


const vector<Variable>& Model::get_output_variables() const
{
    return network ? network->get_output_variables() : output_variables;
}


Index Model::get_inputs_number() const
{
    return network ? network->get_inputs_number() : get_features_number(input_variables);
}


Index Model::get_outputs_number() const
{
    return network ? network->get_outputs_number() : get_features_number(output_variables);
}


Shape Model::get_input_shape() const
{
    if (!network) return {get_inputs_number()};

    const Layer* scaling_layer = network->get_first(LayerType::Scaling);

    return scaling_layer ? scaling_layer->get_input_shape() : network->get_input_shape();
}


pair<VectorR, VectorR> Model::get_input_bounds() const
{
    if (!network) return input_bounds;

    const auto* scaling_layer = static_cast<const Scaling*>(network->get_first(LayerType::Scaling));

    throw_if(!scaling_layer, "The neural network has no scaling layer to take the input domain from.");

    return {scaling_layer->get_minimums(), scaling_layer->get_maximums()};
}


pair<VectorR, VectorR> Model::get_domain() const
{
    throw_if(!is_set(), "The model has not been set.");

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

    throw_if(domain.first.size() != get_inputs_number() || domain.first.size() == 0
          || domain.second.size() != domain.first.size(), "The input domain has incompatible dimensions.");
    throw_if(!domain.first.allFinite() || !domain.second.allFinite()
          || !(domain.second - domain.first).allFinite()
          || (domain.first.array() > domain.second.array()).any(), "The input domain must have finite, ordered bounds.");
    return domain;
}


string Model::get_input_column_name(const Index column) const
{
    for (const auto& [name, index] : get_variable_columns(get_input_variables()))
        if (index == column)
            return name;

    return "input column " + to_string(column);
}


pair<VectorR, VectorR> Model::get_output_range() const
{
    if (network) return opennn::get_output_range(*network);

    const Index outputs_number = get_outputs_number();

    if (output_range.first.size() == outputs_number) return output_range;

    return {VectorR::Zero(outputs_number), VectorR::Ones(outputs_number)};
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


void Model::set_expressions(const vector<string>& new_expressions)
{
    throw_if(!is_one_of(get_type(), ModelType::Algebraic, ModelType::ODE, ModelType::PDE),
             "Only algebraic, ODE and PDE models are written as expressions.");

    vector<CompiledExpression> compiled;

    if (type == ModelType::Algebraic)
    {
        throw_if(Index(new_expressions.size()) != get_outputs_number(),
                 "An algebraic model gives each of its " + to_string(get_outputs_number())
                 + " outputs by one expression of the inputs.");

        const vector<pair<string, Index>> inputs = get_variable_columns(input_variables);

        for (const string& expression : new_expressions)
        {
            try
            {
                compiled.push_back(compile_expression(expression, inputs, {}));
            }
            catch (const exception& e)
            {
                throw runtime_error("Model expression '" + expression + "' cannot be read. " + e.what());
            }
        }
    }

    expressions = new_expressions;
    output_expressions = move(compiled);
}


void Model::set_external_function(ExternalFunction new_function)
{
    throw_if(get_type() != ModelType::ExternalSoftware, "Only external software models run a function.");

    external_function = move(new_function);
}


void Model::set_past_inputs(const MatrixR& new_past_inputs)
{
    throw_if(!is_set(), "The model has not been set.");

    const Shape window = get_input_shape();

    throw_if(window.get_rank() != 2, "Past inputs apply to networks that read a window of time steps.");
    throw_if(new_past_inputs.rows() != window[0] - 1 || new_past_inputs.cols() != window[1],
             "The network reads " + to_string(window[0]) + " time steps of " + to_string(window[1])
             + " inputs. The past inputs are the " + to_string(window[0] - 1)
             + " steps before the present, oldest first: one row per step and one column per input.");
    throw_if(!new_past_inputs.allFinite(), "The past inputs must be finite.");

    past_inputs = Eigen::Map<const VectorR>(new_past_inputs.data(), new_past_inputs.size());
}


void Model::set_output_range(const pair<VectorR, VectorR>& new_output_range)
{
    throw_if(network, "A network model takes its output range from its unscaling layer.");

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


MatrixR Model::calculate_outputs(const MatrixR& inputs) const
{
    throw_if(!is_set(), "The model has not been set.");

    throw_if(inputs.cols() != get_inputs_number(),
             "The model takes " + to_string(get_inputs_number()) + " inputs, not " + to_string(inputs.cols()) + ".");

    if (network) return network->calculate_outputs(inputs);

    if (type == ModelType::Algebraic)
    {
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

    throw_if(type != ModelType::ExternalSoftware, "ODE and PDE models have no solver yet.");

    throw_if(!external_function, "Set the function that runs the external software with set_external_function.");

    MatrixR outputs = external_function(inputs);

    throw_if(outputs.rows() != inputs.rows() || outputs.cols() != get_outputs_number(),
             "The external software must return one row of " + to_string(get_outputs_number())
             + " outputs for each row of inputs.");

    return outputs;
}


VectorR Model::calculate_output(const VectorR& input) const
{
    return calculate_outputs(input.transpose()).row(0).transpose();
}


MatrixR Model::calculate_jacobian(const VectorR& input, const VectorR& output) const
{
    if (derivatives == Derivatives::Numerical) return {};

    if (network) return calculate_network_jacobian(*network, input, output);

    if (type != ModelType::Algebraic || output_expressions.empty()) return {};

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

}
