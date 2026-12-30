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
    supports_gradient_padding = true;
    maximum_time = 3600.0f;
    maximum_epochs = 1000;
    display_period = 100;
}

void SGD::update_parameters(BackPropagation& backward, OptimizerData& data, UpdateMode mode)
{
    // A replay must read the learning rate of its epoch, even if it was zero at capture.
    const bool capturable = mode == UpdateMode::Capturable;
    if (!capturable && current_learning_rate == 0.0f) return;
    throw_if(momentum > 0.0f && (data.views.empty() || data.views[Velocity].empty()),
             "SGD::update_parameters: velocity buffer is not initialized.");

    [[maybe_unused]] const float* device_rate = prepare_update(backward, data, mode, GraphLearningRate, 1);
    float* velocity = momentum > 0.0f ? data.views[Velocity].as<float>() : nullptr;
#ifdef OPENNN_HAS_CUDA
    if (loss->get_network()->is_gpu())
    {
        PROFILE_SCOPE(capturable ? "" : "optim:sgd_update_cuda");
        return update_slices<Device::CUDA>(backward,
            [&](Index n, Index offset, float* parameters, const float* gradient, bfloat16* mirror, GradientPadding padding)
            {
                sgd_update_cuda(n, parameters, velocity ? velocity + offset : nullptr, gradient, mirror,
                                current_learning_rate, capturable ? device_rate : nullptr, momentum, nesterov, padding);
            });
    }
#endif

    update_slices<Device::CPU>(backward, [&](Index n, Index offset, float* parameters, const float* gradient)
    {
        if (!velocity)
        {
            #pragma omp parallel for if(n > 65536)
            for (Index i = 0; i < n; ++i)
                parameters[i] -= current_learning_rate * gradient[i];
            return;
        }

        float* v = velocity + offset;
        #pragma omp parallel for if(n > 65536)
        for (Index i = 0; i < n; ++i)
        {
            const float step = current_learning_rate * gradient[i];
            v[i] = momentum * v[i] - step;
            parameters[i] += nesterov ? momentum * v[i] - step : v[i];
        }
    });
}

void SGD::setup_optimizer_data(OptimizerData& data, Index parameters_number, Device device)
{
    const bool use_graph = device == Device::CUDA && can_use_cuda_graph();
    if (momentum > 0.0f || use_graph)
        data.set({momentum > 0.0f ? Shape{parameters_number} : Shape{}, use_graph ? Shape{1} : Shape{}}, device);
    current_learning_rate = initial_learning_rate;
}

void SGD::on_epoch_begin(Index epoch, OptimizerData& data)
{
    current_learning_rate = initial_learning_rate / (1.0f + float(epoch) * initial_decay);
#ifdef OPENNN_HAS_CUDA
    if (float* rate = data.device_scalars(GraphLearningRate, 1))
        set_scalar_device_cuda(rate, current_learning_rate, device::get_compute_stream());
#else
    (void)data;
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
