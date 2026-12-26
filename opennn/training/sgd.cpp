// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/training/sgd.h"

#include "opennn/core/device_backend.h"
#include "opennn/core/profiler.h"
#include "opennn/network/back_propagation.h"
#include "opennn/network/network.h"
#include "opennn/training/kernel_optimizers.cuh"
#include "opennn/training/loss.h"

namespace opennn
{

SGD::SGD(Loss* new_loss)
    : Optimizer(new_loss)
{
    name = "SGD";
    maximum_time = 3600.0f;
    maximum_epochs = 1000;
    display_period = 100;
}

void SGD::update_parameters(BackPropagation& back_propagation,
                                                  OptimizerData& optimizer_data,
                                                  UpdateMode mode)
{
    Network* network = loss->get_network();
    const vector<BackPropagation::GradientSlice>& gradient_slices =
        back_propagation.get_gradient_slices();

#ifdef OPENNN_HAS_CUDA
    const auto update_gpu = [&](bool capturable)
    {
        float* const velocity_ptr = momentum > 0.0f
            ? optimizer_data.views[Velocity].as<float>()
            : nullptr;
        float* const parameters = network->get_parameters_data();
        bfloat16* const mirror = network->get_parameters_bf16_mirror_data();
        const DeviceStream stream = capturable ? device::get_compute_stream() : nullptr;

        PROFILE_SCOPE(capturable ? "" : "optim:sgd_update_cuda");

        for (const BackPropagation::GradientSlice& slice : gradient_slices)
        {
            const Index offset = slice.parameter_offset;
            float* const velocity = velocity_ptr ? velocity_ptr + offset : nullptr;
            bfloat16* const slice_mirror = mirror ? mirror + offset : nullptr;
            if (capturable)
                sgd_update_capturable_cuda(
                    slice.values.size(), parameters + offset, velocity, slice.values.as<float>(),
                    optimizer_data.views[GraphLearningRate].as<float>(),
                    momentum, nesterov, slice_mirror, stream);
            else
                sgd_update_cuda(
                    slice.values.size(), parameters + offset, velocity, slice.values.as<float>(),
                    current_learning_rate, momentum, nesterov, slice_mirror);
        }
    };
#endif

    if (mode == UpdateMode::Capturable)
    {
#ifdef OPENNN_HAS_CUDA
        clip_gradient_norm(back_propagation, gradient_clip_norm);
        update_gpu(true);
        return;
#else
        throw runtime_error("Capturable SGD parameter updates require CUDA support.");
#endif
    }

    if (current_learning_rate == 0.0f)
        return;

    throw_if(momentum > 0.0f && optimizer_data.views.empty(),
             "SGD::update_parameters: velocity buffer is not initialized.");

    clip_gradient_norm(back_propagation, gradient_clip_norm);

    if (network->is_gpu())
    {
#ifdef OPENNN_HAS_CUDA
        update_gpu(false);
        return;
#else
        throw runtime_error("SGD parameter updates on GPU require CUDA support.");
#endif
    }

    VectorMap parameters = network->get_parameters_map();

    float* const velocity = momentum > 0.0f
        ? optimizer_data.views[Velocity].as<float>()
        : nullptr;

    for (const BackPropagation::GradientSlice& slice : gradient_slices)
    {
        const Index offset = slice.parameter_offset;
        const VectorMap gradient = slice.values.as_vector();
        const Index range_size = gradient.size();

        if (momentum <= 0.0f)
        {
            #pragma omp parallel for if(range_size > 65536)
            for (Index i = 0; i < range_size; ++i)
                parameters(offset + i) -= current_learning_rate * gradient(i);
        }
        else
        {
            #pragma omp parallel for if(range_size > 65536)
            for (Index i = 0; i < range_size; ++i)
            {
                const Index parameter = offset + i;
                const float learning_rate_gradient =
                    current_learning_rate * gradient(i);
                const float new_velocity =
                    momentum * velocity[parameter] - learning_rate_gradient;
                velocity[parameter] = new_velocity;
                parameters(parameter) += nesterov
                    ? momentum * new_velocity - learning_rate_gradient
                    : new_velocity;
            }
        }
    }
}

void SGD::setup_optimizer_data(OptimizerData& optimizer_data,
                                                     Index parameters_number,
                                                     Device device)
{
    const bool use_graph = can_use_cuda_graph();
    if (momentum > 0.0f || use_graph)
        optimizer_data.set({momentum > 0.0f ? Shape{parameters_number} : Shape{},
                            use_graph ? Shape{1} : Shape{}}, device);

    current_learning_rate = initial_learning_rate;

}

void SGD::on_epoch_begin(Index epoch, OptimizerData& optimizer_data)
{
    current_learning_rate = initial_learning_rate / (1.0f + float(epoch) * initial_decay);

#ifdef OPENNN_HAS_CUDA
    if (can_use_cuda_graph())
        set_scalar_device_cuda(optimizer_data.views[GraphLearningRate].as<float>(),
                               current_learning_rate,
                               device::get_compute_stream());
#endif
}

void SGD::to_JSON(Json& json) const
{
    Json& settings = json.append_object("SGD");

    settings.set({
        {"BatchSize", batch_size},
        {"InitialLearningRate", initial_learning_rate},
        {"InitialDecay", initial_decay},
        {"Momentum", momentum},
        {"Nesterov", nesterov},
        {"ApplyMomentum", momentum > 0.0f}
    });
    write_common_json(settings);
}

void SGD::from_JSON(const Json& document)
{
    const Json* root_element = get_json_root(document, "SGD");

    set_batch_size(read_json_index(root_element, "BatchSize", batch_size));

    set_initial_learning_rate(read_json_float(root_element, "InitialLearningRate", initial_learning_rate));
    set_initial_decay(read_json_float(root_element, "InitialDecay", initial_decay));
    set_nesterov(read_json_bool(root_element, "Nesterov", nesterov));

    // Files that predate the Momentum key carry only the ApplyMomentum flag.
    const float legacy_momentum = root_element->has("ApplyMomentum")
        ? (read_json_bool(root_element, "ApplyMomentum") ? 0.9f : 0.0f)
        : momentum;
    set_momentum(read_json_float(root_element, "Momentum", legacy_momentum));

    read_common_json(root_element);
}

}
