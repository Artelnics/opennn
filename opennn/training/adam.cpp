// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/training/adam.h"

#include "opennn/core/device_backend.h"
#include "opennn/core/profiler.h"
#include "opennn/network/back_propagation.h"
#include "opennn/network/network.h"
#include "opennn/core/string_utilities.h"
#include "opennn/training/kernel_optimizers.cuh"
#include "opennn/training/loss.h"

namespace opennn
{

static bool bf16_first_moment_default()
{
    static const bool enabled = env_flag_enabled("OPENNN_ADAM_BF16_MOMENT", true);
    return enabled;
}

#ifdef OPENNN_HAS_CUDA
// Read the gradient, read and write both moments and the master parameter,
// and write the optional BF16 mirror. Count traffic only when profiling.
static double adam_bytes(const BackPropagation& backward, bool mirror, bool bf16_moment)
{
    const double bytes = 5 * sizeof(float) + 2 * (bf16_moment ? sizeof(bfloat16) : sizeof(float))
                       + (mirror ? sizeof(bfloat16) : 0);
    Index parameters = 0;
    for (const auto& slice : backward.get_gradient_slices()) parameters += slice.values.size();
    return bytes * double(parameters);
}

// The first-moment slot is FP32 or BF16, so a per-slice offset has to be taken in
// the element type the slot was allocated with rather than always in floats.
static void* get_moment_slice(const TensorView& first_moment, const Index offset)
{
    return first_moment.is_bf16()
        ? static_cast<void*>(first_moment.as<bfloat16>() + offset)
        : static_cast<void*>(first_moment.as<float>() + offset);
}
#endif

Adam::Adam(Loss* new_loss)
    : Optimizer(new_loss)
{
    display_period = 100;
    name = "Adam";
    supports_gradient_padding = true;

    // Only the first moment. At beta_1 = 0.9 its per-step increment is 0.1
    // relative, well above BF16's 3.9e-3 half-ULP; at beta_2 = 0.999 the second
    // moment's is ~1e-3, below it, so a BF16 v would stop integrating under
    // round-to-nearest. Set OPENNN_ADAM_BF16_MOMENT=0 to get the FP32 slot back.
    bf16_first_moment = bf16_first_moment_default();
}

void Adam::set_beta_1(const float new_beta_1)
{
    throw_if(new_beta_1 < 0.0f || new_beta_1 >= 1.0f,
             "Adam::set_beta_1: beta_1 must be in [0, 1).");

    beta_1 = new_beta_1;
}

void Adam::set_beta_2(const float new_beta_2)
{
    throw_if(new_beta_2 < 0.0f || new_beta_2 >= 1.0f,
             "Adam::set_beta_2: beta_2 must be in [0, 1).");

    beta_2 = new_beta_2;
}

void Adam::set_epsilon(const float new_epsilon)
{
    throw_if(!std::isfinite(new_epsilon) || new_epsilon <= 0.0f,
             "Adam::set_epsilon: epsilon must be finite and positive.");

    epsilon = new_epsilon;
}

void Adam::configure_for_task(NetworkTask task)
{
    static constexpr float language_model_learning_rate = 0.0001f;

    Optimizer::configure_for_task(task);

    if (task == NetworkTask::LanguageModeling)
        learning_rate = language_model_learning_rate;
}

void Adam::setup_optimizer_data(OptimizerData& data, Index parameters_number, Device device)
{
    const bool use_graph = device == Device::CUDA && can_use_cuda_graph();
    const Type first_moment_type = bf16_first_moment && device == Device::CUDA
                                 ? Type::BF16
                                 : Type::FP32;

    data.set({Shape{parameters_number}, Shape{parameters_number}, use_graph ? Shape{4} : Shape{}},
             {first_moment_type, Type::FP32, Type::FP32}, device);
    update_step = 0;
    on_epoch_begin(0, data);
}

void Adam::on_epoch_begin(Index, OptimizerData& data)
{
#ifdef OPENNN_HAS_CUDA
    if (float* scalars = data.device_scalars(GraphScalars, 4))
        set_scalar_device_cuda(scalars + 3, learning_rate, device::get_compute_stream());
#else
    (void)data;
#endif
}

void Adam::update_parameters(BackPropagation& backward, OptimizerData& data, UpdateMode mode)
{
    // One bias correction per batch. A tail, callback or failed capture must
    // advance the same step counter as the replayed batches.
    float* scalars = prepare_update(backward, data, mode, GraphScalars, 4);
    float rate = 0.0f;
    float eps = 0.0f;
    if (scalars)
    {
#ifdef OPENNN_HAS_CUDA
        adam_prepare_capturable_cuda(beta_1, beta_2, scalars + 3, epsilon,
                                     reinterpret_cast<int*>(scalars), scalars + 1, scalars + 2,
                                     device::get_compute_stream());
#endif
    }
    else
    {
        const float step = static_cast<float>(++update_step);
        const float correction_1 = 1.0f - pow(beta_1, step);
        const float sqrt_correction_2 = sqrt(1.0f - pow(beta_2, step));
        rate = learning_rate * sqrt_correction_2 / correction_1;
        eps = epsilon * sqrt_correction_2;
    }

    const TensorView& first = data.views[GradientMoment];
    float* second = data.views[SquareGradientMoment].as<float>();
#ifdef OPENNN_HAS_CUDA
    if (loss->get_network()->is_gpu())
    {
        PROFILE_SCOPE_NAMED(timer, scalars ? "optim:adam_update_capturable_cuda" : "optim:adam_update_cuda");
        if (profiler::is_enabled())
            timer.set_bytes(adam_bytes(backward, loss->get_network()->get_parameters_bf16_mirror_data() != nullptr,
                                       first.is_bf16()));
        return update_slices<Device::CUDA>(backward,
            [&](Index n, Index offset, float* parameters, const float* gradient, bfloat16* mirror, GradientPadding padding)
            {
                adam_update_cuda(n, parameters, get_moment_slice(first, offset), first.is_bf16(), second + offset,
                                 gradient, mirror, beta_1, beta_2, rate, eps, scalars ? scalars + 1 : nullptr, padding);
            });
    }
#endif
    const float one_minus_beta_1 = 1.0f - beta_1;
    const float one_minus_beta_2 = 1.0f - beta_2;
    update_slices<Device::CPU>(backward, [&](Index n, Index offset, float* parameters, const float* gradient)
    {
        PROFILE_SCOPE_HOST("optim:adam_update_cpu");
        float* m = first.as<float>() + offset;
        float* v = second + offset;
        #pragma omp parallel for if(n > 65536)
        for (Index i = 0; i < n; ++i)
        {
            const float g = gradient[i];
            m[i] = beta_1 * m[i] + one_minus_beta_1 * g;
            v[i] = beta_2 * v[i] + one_minus_beta_2 * g * g;
            parameters[i] -= rate * m[i] / (sqrt(v[i]) + eps);
        }
    });
}

void Adam::to_JSON(Json& json) const
{
    Json& settings = json.append_object("Adam");

    settings.set("BatchSize", batch_size);
    settings.set("LearningRate", learning_rate);
    settings.set("Beta1", beta_1);
    settings.set("Beta2", beta_2);
    settings.set("Epsilon", epsilon);
    settings.set("BF16FirstMoment", bf16_first_moment);
    write_common_json(settings);
}

void Adam::from_JSON(const Json& document)
{
    const Json* root_element = get_json_root(document, "Adam");

    set_batch_size(read_json_index(root_element, "BatchSize", batch_size));
    set_learning_rate(read_json_float(root_element, "LearningRate", learning_rate));
    set_beta_1(read_json_float(root_element, "Beta1", beta_1));
    set_beta_2(read_json_float(root_element, "Beta2", beta_2));
    set_epsilon(read_json_float(root_element, "Epsilon", epsilon));
    set_bf16_first_moment(read_json_bool(root_element, "BF16FirstMoment", bf16_first_moment));
    read_common_json(root_element);
}

}
