// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/training/quasi_newton.h"
#include "opennn/training/quasi_newton_update.h"

#include "opennn/dataset/batch.h"
#include "opennn/dataset/dataset.h"
#include "opennn/network/back_propagation.h"
#include "opennn/network/forward_propagation.h"
#include "opennn/training/loss.h"

namespace opennn
{

QuasiNewton::QuasiNewton(Loss* new_loss)
    : Optimizer(new_loss)
{
    name = "QuasiNewton";
    maximum_validation_failures = 1000;
    maximum_epochs = 1000;
    maximum_time = 3600.0f;
}

void QuasiNewton::update_full_batch_parameters(Index epoch, const Batch& batch,
                                                ForwardPropagation& forward_propagation,
                                                BackPropagation& back_propagation,
                                                OptimizerData& optimization_data, EpochReport& report)
{
    Network* network = loss->get_network();

    VectorMap parameters = network->get_parameters_map();
    VectorMap gradient = back_propagation.gradient.as_vector();

    VectorMap old_parameters = optimization_data.views[OldParameters].as_vector();
    VectorMap parameter_differences = optimization_data.views[ParameterDifferences].as_vector();
    VectorMap parameter_updates = optimization_data.views[ParameterUpdates].as_vector();

    VectorMap old_gradient = optimization_data.views[OldGradient].as_vector();
    VectorMap gradient_difference = optimization_data.views[GradientDifference].as_vector();

    VectorR& training_direction = line_search.direction;
    MatrixMap inverse_hessian = optimization_data.views[InverseHessian].as_matrix();

    if (epoch > 0)
    {
        parameter_differences = parameters - old_parameters;
        gradient_difference = gradient - old_gradient;
    }

    // With an identity inverse Hessian the direction is simply -gradient.
    if (epoch == 0 || parameter_differences.isZero() || gradient_difference.isZero())
    {
        inverse_hessian.setIdentity();
        training_direction = -gradient;
    }
    else
    {
        detail::bfgs_inverse_update(inverse_hessian, parameter_differences, gradient_difference,
                                    optimization_data.views[BfgsWork].as_vector());
        training_direction.noalias() = -(inverse_hessian.selfadjointView<Lower>() * gradient);
    }
    old_parameters = parameters;

    line_search.slope = gradient.dot(training_direction);

    const bool is_gradient_direction = line_search.slope >= 0.0f;
    const auto search_direction = [&](bool use_gradient_direction)
    {
        if (use_gradient_direction)
        {
            training_direction = -gradient;
            line_search.slope = gradient.dot(training_direction);
            line_search.initial = line_search.old_learning_rate > 0.0f
                ? line_search.old_learning_rate : first_learning_rate;
        }
        else
            line_search.initial = 1.0f;

        line_search.learning_rate = backtrack_along_direction(batch, forward_propagation, report);
    };
    search_direction(is_gradient_direction);

    if (line_search.learning_rate == 0.0f && !is_gradient_direction)
    {
        inverse_hessian.setIdentity();
        search_direction(true);
    }

    if (abs(line_search.learning_rate) > 0.0f)
        parameter_updates = training_direction * line_search.learning_rate;
    else
    {
        parameter_updates = (gradient.array().abs() >= EPSILON)
                                .select(-gradient.array().sign() * EPSILON, 0.0f);
    }
    parameters += parameter_updates;

    old_gradient = gradient;

    if (line_search.learning_rate > 0.0f)
        line_search.old_learning_rate = line_search.learning_rate;
}

TrainingResult QuasiNewton::train()
{
    Network* network = loss->get_network();
    network->warn_if_stale_configuration();

    throw_if(network->is_gpu(),
             "QuasiNewton does not support GPU training: "
             "its update path maps device pointers as host memory. "
             "Use Adam or SGD on GPU.");

    FullBatchContext context;
    prepare_full_batch_training(context, "Starting quasi-Newton (BFGS) training");

    BackPropagation backward(context.forward.batch_size, *loss);
    const Index n = network->get_parameters_buffer_size();
    OptimizerData data;
    EpochReport report;
    report.minimum_loss_decrease = minimum_loss_decrease;
    report.progress_label = "Learning rate: ";

    vector<Shape> slots(InverseHessian + 1, Shape{n});
    slots[InverseHessian] = Shape{n, n};
    data.set(slots);
    line_search.reset(n);

    const auto train = [&](Index index, EpochReport& epoch)
    {
        const Batch& batch = *context.training_batch;
        network->forward_propagate(batch.get_inputs(), context.forward, ForwardPropagationMode::Training);
        epoch.training = loss->back_propagate(batch, context.forward, backward);
        const float initial_error = epoch.training.error;
        epoch.loss = loss->regularized_loss(initial_error);
        update_full_batch_parameters(index, batch, context.forward, backward, data, epoch);
        epoch.progress_value = line_search.learning_rate;
        return initial_error;
    };
    const auto validation_error = [&](const Batch& batch, const ForwardPropagation& forward)
    {
        return loss->evaluate(batch, forward).error;
    };

    return train_full_batch(context, report, train, validation_error);
}

void QuasiNewton::to_JSON(Json& json) const
{
    Json& settings = json.append_object("QuasiNewton");

    settings.set("MinimumLossDecrease", minimum_loss_decrease);
    write_common_json(settings);
}

void QuasiNewton::from_JSON(const Json& document)
{
    const Json* root_element = get_json_root(document, "QuasiNewton");

    set_minimum_loss_decrease(read_json_float(root_element, "MinimumLossDecrease", minimum_loss_decrease));
    read_common_json(root_element);
}

float QuasiNewton::backtrack_along_direction(const Batch& batch, ForwardPropagation& forward_propagation,
                                             EpochReport& report)
{
    Network* network = loss->get_network();

    float alpha = (line_search.initial > 0.0f)
        ? line_search.initial
        : 1.0f;
    const float rho = 0.5f;
    const float armijo_constant = 1e-4f;

    const VectorMap parameters = network->get_parameters_map();
    const VectorR& training_direction = line_search.direction;
    VectorR& potential_parameters = line_search.potential;

    // Backtracking with the Armijo condition. Each candidate lives only in the
    // scratch buffer; the explicit-parameter forward pass restores the network.

    constexpr Index maximum_trials = 20;

    const vector<TensorView>& inputs = batch.get_inputs();
    const float slope = line_search.slope;

    for (Index trial = 0; trial < maximum_trials; ++trial, alpha *= rho)
    {
        potential_parameters.noalias() = parameters + alpha * training_direction;

        network->forward_propagate(inputs, potential_parameters, forward_propagation);

        const auto candidate = loss->evaluate(batch, forward_propagation);
        const float objective = candidate.error + loss->calculate_regularization(potential_parameters);
        if (objective <= report.loss + (armijo_constant * alpha) * slope)
        {
            report.training = candidate;
            report.loss = objective;
            return alpha;
        }
    }

    return 0.0f;
}

}
