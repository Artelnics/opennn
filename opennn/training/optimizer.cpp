// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/training/optimizer.h"

#include <chrono>
#include <cstdlib>
#include <utility>

#include "opennn/core/device_backend.h"
#include "opennn/core/io_utilities.h"
#include "opennn/core/profiler.h"
#include "opennn/core/string_utilities.h"
#include "opennn/core/variable.h"
#include "opennn/dataset/batch.h"
#include "opennn/dataset/dataset.h"
#include "opennn/network/back_propagation.h"
#include "opennn/network/forward_propagation.h"
#include "opennn/network/network.h"
#include "opennn/training/adam.h"
#include "opennn/training/kernel_optimizers.cuh"
#include "opennn/training/levenberg_marquardt.h"
#include "opennn/training/loss.h"
#include "opennn/training/quasi_newton.h"
#include "opennn/training/sgd.h"

namespace opennn
{

#ifdef OPENNN_HAS_CUDA

// A single slice, the contiguous gradient without a joint arena, writes its dot
// product straight into the norm: one dot and one scale, as a whole-buffer clip.
static void clip_gradient_slices_device(
    const span<const BackPropagation::GradientSlice> slices,
    Buffer& workspace,
    const float max_norm)
{
    const bool single_slice = slices.size() == 1;
    float* const partials = workspace.ensure<float>(single_slice ? Index(1) : Index(slices.size() + 1));
    float* const squared_norm = single_slice ? partials : partials + slices.size();

    BlasHandle handle = device::get_cublas_handle();
    {
        device::CublasPointerModeGuard pointer_mode(handle, CUBLAS_POINTER_MODE_DEVICE);
        for(size_t i = 0; i < slices.size(); ++i)
        {
            const TensorView& values = slices[i].values;
            CHECK_CUBLAS(cublasSdot(handle, to_int(values.size()),
                                    values.as<float>(), 1,
                                    values.as<float>(), 1, partials + i));
        }
    }

    if (!single_slice)
        sum_squared_norms_cuda(Index(slices.size()), partials, squared_norm);
    for(const auto& slice : slices)
        clip_gradient_norm_cuda(slice.values.size(), slice.values.as<float>(),
                                squared_norm, max_norm, GRADIENT_NORM_EPS);
}

#else

static void clip_gradient_slices_device(
    span<const BackPropagation::GradientSlice>, Buffer&, float)
    OPENNN_CUDA_STUB_BODY(clip_gradient_slices_device)

#endif

InferenceShapePolicy Optimizer::loss_inference_policy(const Loss& loss)
{
    InferenceShapePolicy policy;
    policy.retained_output_layers = loss.get_output_delta_layer_indices();
    policy.capture_binary_logits = loss.wants_binary_logits();
    return policy;
}

Optimizer::Optimizer(Loss* new_loss)
{
    set(new_loss);
}

Optimizer::~Optimizer() = default;

void Optimizer::configure_for_task(NetworkTask task)
{
    static constexpr Index classification_epochs = 100;

    if(task == NetworkTask::LanguageModeling)
        joint_gradient_arena = true;

    if (is_one_of(task,
                  NetworkTask::ImageClassification,
                  NetworkTask::ObjectDetection,
                  NetworkTask::TextClassification))
        maximum_epochs = classification_epochs;
}

bool Optimizer::uses_joint_gradient_arena() const noexcept
{
    const Network* const network =
        loss ? loss->get_network() : nullptr;

    return joint_gradient_arena
        && network
        && network->is_gpu();
}

void Optimizer::to_JSON(Json& json) const
{
    Json& optimizer_json = json.append_object("Optimizer");

    optimizer_json.set("Display", display);
}

void Optimizer::from_JSON(const Json& document)
{
    const Json* root_element = get_json_root(document, "Optimizer");

    set_display(read_json_bool(root_element, "Display"));
}

void Optimizer::save(const filesystem::path& file_name) const
{
    save_json_file(file_name, *this);
}

void Optimizer::load(const filesystem::path& file_name)
{
    from_JSON(Json::load(file_name));
}

const int Optimizer::workers_number =
    int(max(1LL, env_int_or("OPENNN_BATCH_WORKERS", 2)));

int Optimizer::get_batch_pool_size(const Network& network) const
{
    // CUDA needs one pinned batch per worker plus one in transfer.
    return network.is_gpu() ? workers_number + 1 : 1;
}

Index Optimizer::get_maximum_batch_size() const
{
    throw_if(!loss,
             "Optimizer::get_maximum_batch_size: loss is not set.");

    const Dataset* dataset = loss->get_dataset();
    const Network* network = loss->get_network();

    throw_if(!dataset,
             "Optimizer::get_maximum_batch_size: dataset is not set.");
    throw_if(!network,
             "Optimizer::get_maximum_batch_size: neural network is not set.");

    if(dataset->get_augmented_samples_number() <= 0) return 0;

    return fit_batch_size(network->is_gpu()
        ? Index(device::available_memory())
        : Index(available_host_memory()));
}

Index Optimizer::fit_batch_size(const Index available_bytes) const
{
    const Dataset* dataset = loss->get_dataset();
    const Network* network = loss->get_network();

    const Index training = dataset->get_augmented_samples_number();
    if (training <= 0) return 0;

    const Index validation = dataset->get_samples_number(SampleRole::Validation);
    const bool gpu = network->is_gpu();
    const bool graph = gpu && can_use_cuda_graph();
    const Index pool = get_batch_pool_size(*network);
    const Type type = network->get_training_type() == Type::BF16 ? Type::BF16 : Type::FP32;
    const Type input_type = Batch::get_input_type(*dataset,
                                                  network->get_batch_config(dataset->get_input_source_index()));

    // Master weights, gradients and up to two FP32 moments share the same
    // offsets, including alignment between tensors.
    const Index parameters = get_aligned_size(network->get_parameter_specs());
    const Index fixed = (network->get_states_size() + 4 * parameters) * type_bytes(Type::FP32)
                      + (type == Type::BF16 ? parameters * type_bytes(Type::BF16) : 0);
    const Index budget = Index(double(available_bytes) * (network->has_recurrent_layers() ? 0.6 : 0.8));

    throw_if(fixed >= budget,
             "Fixed memory ({} MiB) exceeds memory budget ({} MiB).",
             fixed >> 20, budget >> 20);

    const Index sample_bytes = dataset->get_shape(VariableRole::Input).size() * type_bytes(input_type)
        + (dataset->get_shape(VariableRole::Target).size() + dataset->get_shape(VariableRole::Decoder).size())
          * type_bytes(Type::FP32)
        + (gpu ? dataset->gpu_input_staging_bytes() : 0);
    const Index outputs = network->get_output_shape().size();
    const auto propagation_bytes = [&](Index batch)
    {
        return get_aligned_bytes(network->get_forward_specs(batch))
             + get_aligned_bytes(network->get_backward_specs(batch))
             + get_aligned_bytes(batch * outputs, type);
    };

    // A partial batch keeps its own storage. For [first,last], the smallest
    // possible remainder is at last unless the number of full batches changes.
    // In that case zero is a safe lower bound. A single size gives the exact tail.
    const auto minimum_bytes = [&](Index first, Index last)
    {
        const auto tail = [&](Index rows)
        {
            return rows / first == rows / last ? rows % last : 0;
        };
        const Index slots = graph ? graph_pipelines * graph_group_size(first)
                                  : gpu ? device_batch_pool_size : pool;
        Index rows = min(training, slots * first + tail(training));
        if (graph && training < graph_pipelines * first)
            rows = training + (graph_pipelines - 1) * first; // One slot per pipeline.

        // A smaller validation set uses a single batch and its own propagation.
        Index bytes = propagation_bytes(first) + rows * sample_bytes;
        if (validation && validation < first)
            return bytes + validation * sample_bytes + propagation_bytes(validation);
        return bytes + tail(validation) * sample_bytes;
    };

    const Index available = budget - fixed;
    const Index minimum = minimum_bytes(1, 1);
    throw_if(minimum > available,
             "Not enough memory for batch_size=1: need {} MiB, have {} MiB.",
             minimum >> 20, available >> 20);

    // A larger batch can cost less when it divides the dataset exactly.
    // Search larger sizes first and skip ranges that cannot fit even without tails.
    const auto largest = [&](const auto& self, Index first, Index last) -> Index
    {
        if (minimum_bytes(first, last) > available) return 0;
        if (first == last) return first;
        const Index middle = first + (last - first) / 2;
        const Index upper = self(self, middle + 1, last);
        return upper ? upper : self(self, first, middle);
    };
    return largest(largest, 1, training);
}

void Optimizer::copy_model_to_host_async(const Network& network, float* parameters, float* states, DeviceStream stream)
{
    const auto kind = device::copy_kind(network.get_device(), Device::CPU);
    device::copy_async(parameters, network.get_parameters_data(),
                       network.get_parameters_buffer_size() * Index(sizeof(float)), kind, stream);
    device::copy_async(states, network.get_states_data(),
                       network.get_states_buffer_size() * Index(sizeof(float)), kind, stream);
}

bool Optimizer::finish_epoch(TrainingResult& results, Index epoch, EpochReport& report,
                             bool has_validation, bool fresh)
{
    report.seconds = get_elapsed_time(report.start);
    display_epoch_results(epoch, report, has_validation, fresh);
    if (!report.full_batch && post_epoch_callback)
        post_epoch_callback(epoch, report.training.error, report.validation.error, loss->get_network());

    // Test convergence against the previous objective before replacing it.
    const float previous_loss = std::exchange(results.loss, report.loss);
    if (results.training_error_history(epoch) < training_loss_goal)
        results.stopping_condition = StoppingCondition::LossGoal;
    else if (report.full_batch && epoch > 0 && previous_loss - report.loss < report.minimum_loss_decrease)
        results.stopping_condition = StoppingCondition::MinimumLossDecrease;
    else if (maximum_validation_failures > 0 && report.best.failures >= maximum_validation_failures)
        results.stopping_condition = StoppingCondition::MaximumValidationErrorIncreases;
    else if (report.seconds >= maximum_time)
        results.stopping_condition = StoppingCondition::MaximumTime;
    else if (epoch + 1 >= min(get_epoch_budget(), results.get_epochs_number()))
        results.stopping_condition = StoppingCondition::MaximumEpochsNumber;
    else return false;

    results.finish(epoch + 1, has_validation, report.seconds);
    return true;
}

void Optimizer::display_epoch_results(Index epoch, const EpochReport& report,
                                      bool has_validation, bool validation_fresh) const
{
    if (!should_display(epoch)) return;

    const auto& training = report.training;
    const bool is_token_cross_entropy = !report.full_batch && loss->get_error() == Loss::Error::CrossEntropy3d;
    logging::info() << "Training error: " << training.error << "\n";
    if (is_token_cross_entropy) {
        logging::info() << "Training perplexity: " << exp(training.error) << "\n";
        logging::info() << "Training accuracy: " << training.accuracy << "\n";
    }
    if (has_validation) {
        if (validation_fresh)
        {
            logging::info() << "Validation error: " << report.validation.error << "\n";
            if (is_token_cross_entropy) {
                logging::info() << "Validation perplexity: " << exp(report.validation.error) << "\n";
                logging::info() << "Validation accuracy: " << report.validation.accuracy << "\n";
            }
        }
        else
            logging::info() << "Validation error: ---\n";
    }
    if (!report.progress_label.empty())
        logging::info() << report.progress_label << report.progress_value << "\n";
    logging::info() << "Training time: " << get_time(report.seconds) << "\n";
}

bool Optimizer::network_has_active_dropout() const
{
    const Network* network = loss ? loss->get_network() : nullptr;
    if (!network) return false;

    return ranges::any_of(network->get_layers(), &Layer::has_active_dropout);
}

void Optimizer::record_validation(TrainingResult& results, Index epoch, EpochReport& report)
{
    constexpr float MIN_DELTA = 1e-7f;
    const float error = report.validation.error;
    results.validation_error_history(epoch) = error;
    if (std::isnan(error)) return;

    auto& best = report.best;
    if (error >= best.validation_error - MIN_DELTA)
    {
        ++best.failures;
        return;
    }

    best.validation_error = error;
    best.epoch = epoch;
    best.failures = 0;
    const bool notify = bool(post_best_callback);
    if (notify) post_best_callback(epoch, error);

    // A callback may disable restoration after a previous improvement.
    Network* network = loss->get_network();
    best.parameters.resize(restore_best ? network->get_parameters_buffer_size() : 0);
    best.states.resize(restore_best ? network->get_states_buffer_size() : 0);
    const auto stream = network->is_gpu() ? device::get_compute_stream() : nullptr;
    if (restore_best) copy_model_to_host_async(*network, best.parameters.data(), best.states.data(), stream);
    if (network->is_gpu() && (restore_best || notify)) device::synchronize(stream);
}

void Optimizer::finish_training(TrainingResult& results, const BestModelSnapshot& best) const
{
    Network* network = loss->get_network();
    if (restore_best && best.parameters.size() && best.parameters.size() == network->get_parameters_buffer_size())
    {
        if (display)
            logging::info() << "Restoring best parameters and states from epoch " << best.epoch
                            << " (validation error " << best.validation_error << ")\n";

        network->set_parameters(best.parameters);
        if (best.states.size()) network->set_states(best.states);
        results.restored_epoch = best.epoch;
    }
    if (display) results.print();
}

void Optimizer::write_common_json(Json& json) const
{
    json.set({
        {"LossGoal", training_loss_goal},
        {"MaximumValidationFailures", maximum_validation_failures},
        {"MaximumEpochsNumber", maximum_epochs},
        {"MaximumTime", maximum_time},
        {"GradientClipNorm", gradient_clip_norm},
        {"JointGradientArena", joint_gradient_arena},
        {"DisplayPeriod", display_period},
        {"ValidationPeriod", validation_period},
        {"RestoreBest", restore_best},
        {"RefitScaling", refit_scaling},
        {"Shuffle", shuffle_samples}
    });
}

void Optimizer::read_common_json(const Json* root_element)
{
    set_loss_goal(read_json_float(root_element, "LossGoal", training_loss_goal));
    set_maximum_validation_failures(read_json_index(root_element,
        root_element->has("MaximumValidationFailures") ? "MaximumValidationFailures" : "MaximumSelectionFailures",
        maximum_validation_failures));
    set_maximum_epochs(read_json_index(root_element, "MaximumEpochsNumber", maximum_epochs));
    set_maximum_time(read_json_float(root_element, "MaximumTime", maximum_time));

    set_gradient_clip_norm(read_json_float(root_element, "GradientClipNorm", gradient_clip_norm));
    set_joint_gradient_arena(read_json_bool(root_element, "JointGradientArena",
                                            joint_gradient_arena));

    set_display_period(Index(read_json_index(root_element, "DisplayPeriod", display_period)));

    // Files written before these settings were saved keep the current values.
    set_validation_period(Index(read_json_index(root_element, "ValidationPeriod", validation_period)));
    set_restore_best(read_json_bool(root_element, "RestoreBest", restore_best));
    set_refit_scaling(read_json_bool(root_element, "RefitScaling", refit_scaling));
    set_shuffle(read_json_bool(root_element, "Shuffle", shuffle_samples));
}

void Optimizer::setup_device_training()
{
    Network* network = loss->get_network();
    if (!network->is_gpu()) return;

    network->copy_parameters_device();
    network->copy_states_device();
}

void Optimizer::teardown_device_training()
{
    Network* network = loss->get_network();
    if (!network->is_gpu()) return;

    device::synchronize(device::get_compute_stream());

    network->copy_parameters_host();
    network->copy_states_host();
}

float* Optimizer::prepare_update(BackPropagation& backward, const OptimizerData& data,
                                 UpdateMode mode, size_t slot, Index count) const
{
    float* scalars = data.device_scalars(slot, count);
    throw_if(mode == UpdateMode::Capturable && !scalars, "Missing CUDA state for a captured update.");
    if (gradient_clip_norm > 0.0f)
    {
        PROFILE_SCOPE("optim:clip_gradient_norm");
        clip_gradient_norm(backward, gradient_clip_norm);
    }
    return scalars;
}

void Optimizer::clip_gradient_norm(BackPropagation& back_propagation,
                                   float max_norm)
{
    if(max_norm <= 0.0f) return;

    const auto& slices = back_propagation.get_gradient_slices();
    if(slices.empty()) return;

    if(slices.front().values.get_device() == Device::CUDA)
        clip_gradient_slices_device(slices, back_propagation.execution_workspace, max_norm);
    else
    {
        float squared_norm = 0.0f;
        for(const auto& slice : slices)
            squared_norm += slice.values.as_vector().squaredNorm();
        const float gradient_norm = sqrt(squared_norm);
        if (gradient_norm > max_norm)
        {
            const float scale = max_norm / (gradient_norm + GRADIENT_NORM_EPS);
            for(const auto& slice : slices) slice.values.as_vector() *= scale;
        }
    }
}

unique_ptr<Optimizer> create_optimizer(const string& name)
{
    if (name == "Adam") return make_unique<Adam>();
    if (name == "LevenbergMarquardt") return make_unique<LevenbergMarquardt>();
    if (name == "QuasiNewton") return make_unique<QuasiNewton>();
    if (name == "SGD") return make_unique<SGD>();

    throw runtime_error(format("Component not found: {}", name));
}

}
