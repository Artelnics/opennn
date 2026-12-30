// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/training/loss.h"

#include <Eigen/LU>
#include <array>

#include "opennn/core/memory_debug.h"
#include "opennn/core/profiler.h"
#include "opennn/core/statistics.h"
#include "opennn/core/tensor_types.h"
#include "opennn/dataset/batch.h"
#include "opennn/dataset/dataset.h"
#include "opennn/network/back_propagation.h"
#include "opennn/network/detection_head.h"
#include "opennn/network/forward_propagation.h"
#include "opennn/network/network.h"
#include "opennn/training/error_functions.h"
#include "opennn/training/kernel_losses.cuh"

namespace opennn
{

#ifndef OPENNN_NO_VISION

// The YOLO losses index cells as row * grid + column and normalize both centre offsets by
// the one grid size.
static void check_square_grid(Index rows, Index columns)
{
    throw_if(rows != columns, "YOLO loss requires square detection grids (height == width).");
}

static DetectionHeadMetadata get_detection_head_metadata(const Network& network,
                                                         Index layer_index)
{
    const auto* const head = dynamic_cast<const DetectionHeadEndpoint*>(
        network.get_layer(layer_index).get());
    throw_if(!head, "YOLO loss requires detection-head endpoints.");

    const Shape shape = network.get_layer(layer_index)->get_output_shape();
    if (shape.get_rank() == 3) check_square_grid(shape[0], shape[1]);

    const DetectionHeadMetadata metadata = head->get_detection_head_metadata();
    throw_if(metadata.classes_number <= 0,
             "YOLO detection head must declare at least one class.");
    throw_if(metadata.boxes_per_cell <= 0,
             "YOLO detection head must declare at least one box per cell.");
    throw_if(metadata.regression_bins <= 0,
             "YOLO detection head must declare at least one regression bin.");
    return metadata;
}

static DetectionHeadMetadata get_loss_head_metadata(const Network& network,
                                                    const vector<Index>& detection_indices)
{
    throw_if(detection_indices.empty(),
             "YOLO loss requires at least one detection-head endpoint.");

    const DetectionHeadMetadata first =
        get_detection_head_metadata(network, detection_indices.front());

    for (size_t i = 1; i < detection_indices.size(); ++i)
    {
        const DetectionHeadMetadata current =
            get_detection_head_metadata(network, detection_indices[i]);
        throw_if(current.kind != first.kind
                 || current.classes_number != first.classes_number,
                 "YOLO detection heads must use the same kind and class count.");
        throw_if(first.kind == DetectionHeadKind::AnchorBased
                 && (current.boxes_per_cell != first.boxes_per_cell
                     || current.class_activation != first.class_activation),
                 "Anchor-based YOLO heads must use the same box count and class activation.");
    }

    return first;
}

float yolo_error_kernel(const TensorView& output,
                        const TensorView& target,
                        Index boxes_per_cell,
                        Index classes_number,
                        bool sigmoid_classes,
                        YoloLambdas lam)
{
    const Index values_per_box = 5 + classes_number;
    const Index batch_size = output.get_shape()[0];
    const Index grid_size  = output.get_shape()[1];
    const Index grid_width = output.get_shape()[2];
    const Index channels   = output.get_shape()[3];
    const float cells = float(grid_size);
    check_square_grid(grid_size, grid_width);

    const float* out = output.as<float>();
    const float* tgt = target.as<float>();

    float coordinate_loss = 0.0f;
    float object_loss = 0.0f;
    float noobject_loss = 0.0f, noobject_comp = 0.0f;
    float class_loss = 0.0f;

    for (Index n = 0; n < batch_size; ++n)
        for (Index row = 0; row < grid_size; ++row)
            for (Index col = 0; col < grid_width; ++col)
            {
                const Index cell = ((n * grid_size + row) * grid_width + col) * channels;

                for (Index box = 0; box < boxes_per_cell; ++box)
                {
                    const float* slot_output = out + cell + box * values_per_box;
                    const float* slot_target = tgt + cell + box * values_per_box;

                    if (slot_target[4] >= 0.5f)
                    {
                        const YoloObjectLoss loss = yolo_object_slot_loss(
                            slot_output, slot_target, float(col), float(row), cells,
                            int(classes_number), sigmoid_classes, lam.focal_gamma);

                        coordinate_loss += loss.box;
                        object_loss += loss.objectness;
                        class_loss += loss.classes;
                    }
                    else if (slot_target[4] > -0.5f)
                    {
                        const float term = -yolo_background_log_likelihood(slot_output[4], lam.obj_focal_gamma, 1.0f);

                        // Kahan compensated summation: thousands of small
                        // background terms would otherwise lose float precision.
                        const float corrected_term = term - noobject_comp;
                        const float running_sum = noobject_loss + corrected_term;
                        noobject_comp = (running_sum - noobject_loss) - corrected_term;
                        noobject_loss = running_sum;
                    }
                }
            }

    return lam.giou * coordinate_loss
         + object_loss
         + lam.noobj * noobject_loss
         + lam.cls * class_loss;
}

#ifdef _MSC_VER
#pragma optimize("", off)
#endif
void yolo_gradient_kernel(const TensorView& output,
                          const TensorView& target,
                          const TensorView& output_delta,
                          Index boxes_per_cell,
                          Index classes_number,
                          bool sigmoid_classes,
                          float inv_batch,
                          YoloLambdas lam)
{
    const Index values_per_box = 5 + classes_number;
    const Index batch_size = output.get_shape()[0];
    const Index grid_size  = output.get_shape()[1];
    const Index grid_width = output.get_shape()[2];
    const Index channels   = output.get_shape()[3];
    const float cells = float(grid_size);
    check_square_grid(grid_size, grid_width);

    const float* out = output.as<float>();
    const float* tgt = target.as<float>();
    float* delta = output_delta.as<float>();

    fill_n(delta, output_delta.size(), 0.0f);

    for (Index n = 0; n < batch_size; ++n)
        for (Index row = 0; row < grid_size; ++row)
            for (Index col = 0; col < grid_width; ++col)
            {
                const Index cell = ((n * grid_size + row) * grid_width + col) * channels;

                for (Index box = 0; box < boxes_per_cell; ++box)
                {
                    const Index base = cell + box * values_per_box;

                    if (tgt[base + 4] >= 0.5f)
                        yolo_object_slot_gradient(out + base, tgt + base, float(col), float(row), cells,
                                                  int(classes_number), sigmoid_classes, inv_batch, lam,
                                                  delta + base);
                    else if (tgt[base + 4] > -0.5f)
                        delta[base + 4] = yolo_background_slot_gradient(out[base + 4], inv_batch, lam);
                }
            }
}
#ifdef _MSC_VER
#pragma optimize("", on)
#endif

#endif

Loss::Loss(Network* new_network, Dataset* new_dataset)
{
    set(new_network, new_dataset);
}

void Loss::set(Network* new_network, Dataset* new_dataset)
{
    network = new_network;
    dataset = new_dataset;
    weighted_samples_number = 0;
    set_error(Error::MeanSquaredError);
}

vector<Index> Loss::get_output_delta_layer_indices() const
{
    if (!network || network->get_layers_number() == 0)
        return {};

    const auto& layers = network->get_layers();

    if (error == Error::Yolo)
    {
        vector<Index> anchor_free_heads;
        vector<Index> anchor_based_heads;
        for (size_t i = 0; i < layers.size(); ++i)
        {
            const auto* const head = layers[i]
                ? dynamic_cast<const DetectionHeadEndpoint*>(layers[i].get())
                : nullptr;
            if (!head) continue;

            if (head->get_detection_head_metadata().is_anchor_free())
                anchor_free_heads.push_back(Index(i));
            else
                anchor_based_heads.push_back(Index(i));
        }

        if (!anchor_free_heads.empty())
            return anchor_free_heads;
        if (!anchor_based_heads.empty())
            return anchor_based_heads;
    }

    return {network->get_last_trainable_layer_index()};
}

Index Loss::get_last_read_layer_index() const
{
    const vector<Index> layers = get_output_delta_layer_indices();
    return layers.empty() ? -1 : max(network->get_last_trainable_layer_index(), ranges::max(layers));
}

// Balanced weights N / (K n_k), as in the weighted squared error: every class present in
// training carries the same total weight and the mean weight per training sample is one.
static VectorR calculate_class_weights(const Dataset& dataset)
{
    const vector<Index> training_indices = dataset.get_sample_indices(SampleRole::Training);
    const vector<Index> target_indices = dataset.get_feature_indices(VariableRole::Target);

    MatrixR targets(ssize(training_indices), ssize(target_indices));
    dataset.fill_targets(training_indices, target_indices, targets.data(), FillMode::Validation);

    const VectorR counts = targets.colwise().sum().transpose();
    const auto present = counts.array() > 0.0f;

    return present.select(float(training_indices.size()) / (float(present.count()) * counts.array()), 1.0f).matrix();
}

static const Layer* last_trainable_layer(const Network* network)
{
    const Index index = network ? network->get_last_trainable_layer_index() : -1;
    return index >= 0 ? network->get_layer(index).get() : nullptr;
}

void Loss::set_normalization_coefficient()
{
    normalization_coefficient = 1.0f;
    positives_weight = 1.0f;
    negatives_weight = 1.0f;
    weighted_samples_number = 0;
    class_weights.resize(0);
    class_weights_device.resize_bytes(0, Device::CUDA);

    if (!dataset || dataset->get_samples_number() == 0)
        return;

    if (error == Error::NormalizedSquaredError)
    {
        const vector<Index> training_indices = dataset->get_sample_indices(SampleRole::Training);
        const Shape target_shape = dataset->get_shape(VariableRole::Target);

        if (training_indices.empty() || target_shape.empty()) return;

        weighted_samples_number = ssize(training_indices);
        MatrixR targets(weighted_samples_number, target_shape.size());
        dataset->fill_targets(training_indices,
                              dataset->get_feature_indices(VariableRole::Target),
                              targets.data(),
                              FillMode::Validation);

        const VectorR targets_mean = mean(targets);
        const float coefficient = (targets.rowwise() - targets_mean.transpose()).squaredNorm();

        normalization_coefficient = (coefficient < EPSILON) ? 1.0f : coefficient;
        return;
    }

    if (error == Error::WeightedSquaredError)
    {
        const auto [negatives, positives] = dataset->get_features_number(VariableRole::Target) == 1
            ? dataset->count_binary_targets("Training") : pair<Index, Index>{};

        if (positives == 0 || negatives == 0)
        {
            weighted_samples_number = dataset->get_samples_number(SampleRole::Training);
            return;
        }

        weighted_samples_number = positives + negatives;
        const float total = float(weighted_samples_number);
        positives_weight = total / (2.0f * float(positives));
        negatives_weight = total / (2.0f * float(negatives));

        // Error of the constant model predicting the prior pi = P/T:
        // (1/2) sum w(y)(y - pi)^2 = (P^2 + N^2)/(4T) = T/4 * (pi^2 + (1 - pi)^2).
        const float positive_prior = float(positives) / total;
        const float negative_prior = float(negatives) / total;
        const float baseline_error = 0.25f * total
                                   * (positive_prior * positive_prior + negative_prior * negative_prior);

        normalization_coefficient = (baseline_error < EPSILON) ? 1.0f : baseline_error;
    }

    if (!is_one_of(error, Error::CrossEntropy, Error::WeightedCrossEntropy)) return;

    const Layer* output = last_trainable_layer(network);
    const Index targets = dataset->get_features_number(VariableRole::Target);
    if (error == Error::CrossEntropy)
    {
        if (!output || targets <= 1) return;
        const auto activation = output->get_output_activation();
        throw_if(activation != ActivationFunction::Softmax && activation != ActivationFunction::Sigmoid,
                 "Cross-entropy error with multiple target features requires a softmax or sigmoid output layer.");
    }
    else
    {
        throw_if(targets < 2 || (output && output->get_output_activation() != ActivationFunction::Softmax),
                 "Weighted cross-entropy error requires one-hot targets and a softmax output layer; "
                 "use the weighted squared error for a single binary target.");
        class_weights = calculate_class_weights(*dataset);
    }
}

float Loss::get_batch_scale(const Batch& batch) const
{
    const Index total = weighted_samples_number > 0 ? weighted_samples_number
                      : dataset                     ? dataset->get_samples_number(SampleRole::Training)
                                                    : batch.get_batch_size();
    const Index samples = batch.get_batch_size();

    return samples > 0 ? float(total) / float(samples) : 1.0f;
}

#ifndef OPENNN_NO_VISION

static_assert(YOLO_V8_LOG_EPSILON == EPSILON, "The YOLOv8 logarithms take the library's epsilon.");

// One image of one head: the boxes of the cells inside a target box, the only ones read, the
// task-aligned assignment, then every cell's terms in cell order, summed in double.
static double yolo_v8_image(const YoloV8Head& head, const float* output, const float* targets, float* delta,
                            const YoloLambdas& lambdas, float inv_batch, unsigned char* candidate, DflBox* boxes,
                            unsigned long long* owners)
{
    const int cells = head.cells();
    const Index channels = head.channels();

    for (int slot = 0; slot < head.slots; ++slot)
        yolo_tal_candidates(head, targets + slot * 5, [&](int cell) { candidate[cell] = 1; });

    for (int cell = 0; cell < cells; ++cell)
        if (candidate[cell])
            boxes[cell] = dfl_cell_box(output + cell * channels, head.bins, cell % head.grid, cell / head.grid,
                                       head.grid);

    // The slots go in order; the packed keys make the owner the maximum.
    for (int slot = 0; slot < head.slots; ++slot)
    {
        const YoloTalTop top = yolo_tal_top(head, boxes, targets + slot * 5);
        for (int k = 0; k < top.count; ++k)
        {
            unsigned long long& owner = owners[yolo_tal_key_index(top.key[k])];
            owner = max(owner, yolo_tal_key(yolo_tal_key_iou(top.key[k]), slot));
        }
    }

    double error = 0.0;
    for (int cell = 0; cell < cells; ++cell)
        error += yolo_v8_cell_loss(head, output + cell * channels, boxes[cell], targets, owners[cell], cell, lambdas,
                                   inv_batch, delta ? delta + cell * channels : nullptr);
    return error;
}

// One parallel region for the batch, with one task per image of each head: a region ends in a
// barrier that waits for every thread of the team, and a thread that another program keeps off
// its core holds the barrier for a time slice. The tasks' errors add in order, so the error is
// the same for any number of threads. yolo_v8_loss_cuda runs the same functions.
float yolo_v8_kernel(const YoloV8Head* heads, const float* const* outputs, float* const* deltas, int count,
                     const float* targets, const YoloLambdas& lambdas)
{
    const int images = heads[0].batch;
    const float inv_batch = 1.0f / float(images);
    vector<Index> first_cell(size_t(count) + 1, 0);
    for (int h = 0; h < count; ++h)
        first_cell[size_t(h) + 1] = first_cell[size_t(h)] + Index(images) * heads[h].cells();
    const Index cells = first_cell.back();
    const int tasks = count * images;

    vector<unsigned char> candidate(size_t(cells), 0);
    vector<DflBox> boxes(static_cast<size_t>(cells));
    vector<unsigned long long> owners(size_t(cells), 0);
    vector<double> errors(size_t(tasks), 0.0);

    // A single task, or at most 256 cells, runs on the calling thread, where a team would cost
    // more than its terms.
#pragma omp parallel for schedule(dynamic, 1) if (tasks > 1 && cells > 256)
    for (int task = 0; task < tasks; ++task)
    {
        const int h = task / images;
        const int image = task % images;
        const YoloV8Head& head = heads[h];
        const Index cell = first_cell[size_t(h)] + Index(image) * head.cells();
        const Index offset = Index(image) * head.cells() * head.channels();
        float* const delta = deltas && deltas[h] ? deltas[h] + offset : nullptr;
        errors[size_t(task)] = yolo_v8_image(head, outputs[h] + offset, targets + Index(image) * head.slots * 5,
                                             delta, lambdas, inv_batch, candidate.data() + cell,
                                             boxes.data() + cell, owners.data() + cell);
    }

    double error = 0.0;
    for (const double task_error : errors) error += task_error;
    return float(error);
}

// The anchor-free heads the loss reads, for the batch and target slots of target.
static vector<YoloV8Head> get_v8_heads(const Network& network, const vector<Index>& detection_indices,
                                       const TensorView& target, Index classes_number)
{
    constexpr Index values_per_box = 5;
    const Index batch_size = target.get_shape()[0];
    throw_if(batch_size <= 0 || target.size() % (batch_size * values_per_box) != 0,
             "YOLO v8 targets must contain five values per ground-truth box.");
    const Index slots = target.size() / (batch_size * values_per_box);
    throw_if(slots <= 0, "YOLO v8 targets must reserve at least one ground-truth box.");

    vector<YoloV8Head> heads;
    heads.reserve(detection_indices.size());
    for (const Index detection_idx : detection_indices)
        heads.push_back({to_int(batch_size), to_int(network.get_layer(detection_idx)->get_output_shape()[0]),
                         to_int(get_detection_head_metadata(network, detection_idx).regression_bins),
                         to_int(classes_number), to_int(slots)});
    return heads;
}

// The error of the anchor-free heads and, given back_propagation, the deltas of those with a
// delta buffer. On CUDA the heads run on the device and the host reads the error alone.
static Loss::EvaluationResult yolo_v8_loss(const ForwardPropagation& forward_propagation,
                                           const TensorView& target,
                                           BackPropagation* back_propagation,
                                           const Network& network,
                                           const vector<Index>& detection_indices,
                                           Index classes_number,
                                           const YoloLambdas& lambdas)
{
    const vector<YoloV8Head> heads = get_v8_heads(network, detection_indices, target, classes_number);
    const bool on_gpu = target.is_cuda();
    const auto check = [on_gpu](const TensorView& view, Index values)
    {
        throw_if(!view.is_fp32() || view.is_cuda() != on_gpu || view.size() != values,
                 "YOLO v8 loss needs FP32 targets, and head outputs and deltas of square grids, on one device.");
    };
    check(target, target.size());

    vector<const float*> outputs(heads.size());
    vector<float*> deltas(heads.size(), nullptr);
    for (size_t h = 0; h < heads.size(); ++h)
    {
        const size_t layer = size_t(detection_indices[h]);
        const Index values = Index(heads[h].batch) * heads[h].cells() * heads[h].channels();
        const TensorView& output = forward_propagation.slots[layer].back();
        check(output, values);
        outputs[h] = output.as<float>();
        if (!back_propagation || back_propagation->output_deltas[layer].empty()) continue;
        check(back_propagation->output_deltas[layer], values);
        deltas[h] = back_propagation->output_deltas[layer].as<float>();
    }

#ifdef OPENNN_HAS_CUDA
    if (on_gpu)
    {
        Buffer& workspace = forward_propagation.loss_workspace;
        workspace.grow_to(yolo_v8_workspace_bytes(heads.data(), int(heads.size())));
        yolo_v8_loss_cuda(heads.data(), outputs.data(), deltas.data(), int(heads.size()), target.as<float>(),
                          workspace.data(), lambdas, workspace.as<float>());

        float error = 0.0f;
        device::copy_async(&error, workspace.as<float>(), Index(sizeof(float)), device::CopyKind::DeviceToHost,
                           device::get_compute_stream());
        device::synchronize(device::get_compute_stream());
        return {.error = error};
    }
#endif

    const float error = yolo_v8_kernel(heads.data(), outputs.data(), deltas.data(), int(heads.size()),
                                       target.as<float>(), lambdas);
    return {.error = error / float(heads.front().batch)};
}

// Multiple anchor heads share one sample-major target tensor. Pack a head
// once and use it for both kernels before reusing the storage.
static float* yolo_head_target(const TensorView& target, Index stride, Index offset, Index size,
                               vector<float>& packed, Buffer* device_workspace)
{
    const Index batch = target.get_shape()[0];
    float* data = target.as<float>();
#ifdef OPENNN_HAS_CUDA
    if (target.is_cuda())
    {
        throw_if(!device_workspace, "YOLO loss requires CUDA outputs for CUDA targets.");
        if (stride == size) return data;
        float* head = device_workspace->ensure<float>(batch * size);
        yolo_assemble_head_target_cuda(data, head, batch, stride, offset, size);
        return head;
    }
#endif

    if (size != stride)
    {
        packed.resize(size_t(batch * size));
        for (Index n = 0; n < batch; ++n)
            copy_n(data + n * stride + offset, size, packed.data() + n * size);
        data = packed.data();
    }
    if (!device_workspace) return data;

    float* head = device_workspace->ensure<float>(batch * size);
    device::copy_async(head, data, batch * size * Index(sizeof(float)),
                       device::CopyKind::HostToDevice, device::get_compute_stream());
    return head;
}

// The error of the detection heads and, given back_propagation, their deltas.
Loss::EvaluationResult Loss::calculate_yolo(const ForwardPropagation& forward_propagation,
                                            const TensorView& target,
                                            BackPropagation* back_propagation) const
{
    const YoloLambdas lam{yolo_lambda_giou, yolo_lambda_dfl, yolo_lambda_noobj,
                          yolo_lambda_class, yolo_focal_gamma, yolo_obj_focal_gamma};
    const vector<Index> detection_indices = get_output_delta_layer_indices();
    const DetectionHeadMetadata head =
        get_loss_head_metadata(*network, detection_indices);

    if (head.is_anchor_free())
        return yolo_v8_loss(forward_propagation, target, back_propagation, *network,
                            detection_indices, head.classes_number, lam);

    const Index batch = target.get_shape()[0];
    const float inv_batch = 1.0f / float(batch);
    const bool sigmoid = head.uses_sigmoid_classes();
    Index stride = 0;
    for (const Index layer : detection_indices)
        stride += network->get_layer(layer)->get_output_shape().size();

    float total_error = 0.0f;
    vector<float> packed;
    Buffer* device_target = runs_on_gpu() ? &forward_propagation.loss_target_workspace : nullptr;
#ifdef OPENNN_HAS_CUDA
    float* device_error = nullptr;
    if (device_target)
    {
        device_error = forward_propagation.loss_workspace.ensure<float>(1);
        device::set_zero_async(device_error, sizeof(float), device::get_compute_stream());
    }
#endif

    Index offset = 0;
    for (const Index layer : detection_indices)
    {
        const TensorView& output = forward_propagation.slots[size_t(layer)].back();
        const TensorView* delta = back_propagation ? &back_propagation->output_deltas[size_t(layer)] : nullptr;
        if (delta && delta->empty()) delta = nullptr;
        const Index size = network->get_layer(layer)->get_output_shape().size();
        float* data = yolo_head_target(target, stride, offset, size, packed, device_target);
        offset += size;

#ifdef OPENNN_HAS_CUDA
        if (device_error)
        {
            const int grid = to_int(output.get_shape()[1]);
            const int boxes = to_int(head.boxes_per_cell);
            const int classes = to_int(head.classes_number);
            yolo_error_cuda(output.as<float>(), data, device_error, to_int(batch), grid,
                            boxes, 5 + classes, classes, sigmoid, lam);
            if (delta)
                yolo_gradient_cuda(output.as<float>(), data, delta->as<float>(), to_int(batch), grid,
                                   boxes, 5 + classes, classes, sigmoid, inv_batch, lam);
            continue;
        }
#endif
        const TensorView head_target(data, output.get_shape(), Type::FP32);
        total_error += yolo_error_kernel(output, head_target, head.boxes_per_cell, head.classes_number, sigmoid, lam);
        if (delta)
            yolo_gradient_kernel(output, head_target, *delta, head.boxes_per_cell, head.classes_number,
                                 sigmoid, inv_batch, lam);
    }

#ifdef OPENNN_HAS_CUDA
    if (device_error)
    {
        const auto stream = device::get_compute_stream();
        device::copy_async(&total_error, device_error, sizeof(float), device::CopyKind::DeviceToHost, stream);
        device::synchronize(stream);
    }
#endif
    return {.error = total_error / float(batch)};
}

#endif

bool Loss::uses_binary_cross_entropy(const TensorView& input) const
{
    if (input.get_shape().back() == 1)
        return true;

    const Layer* output = last_trainable_layer(network);
    return output && output->get_output_activation() == ActivationFunction::Sigmoid;
}

TensorView Loss::get_class_weights(const TensorView& input) const
{
    const Index classes_number = input.get_shape().back();

    throw_if(class_weights.size() != classes_number,
             "Weighted cross-entropy error has {} class weights for {} outputs: "
             "call set_normalization_coefficient() first.",
             class_weights.size(), classes_number);

    if (!input.is_cuda())
        return TensorView(const_cast<float*>(class_weights.data()), {classes_number});

    // Uploaded on first use, which is an eager warmup step before any CUDA graph capture.
    if (class_weights_device.empty())
    {
        const Index bytes = classes_number * Index(sizeof(float));
        class_weights_device.resize_bytes(bytes, Device::CUDA);
        device::copy_async(class_weights_device.data(), class_weights.data(), bytes,
                           device::CopyKind::HostToDevice, device::get_compute_stream());
    }

    return TensorView(class_weights_device.data(), {classes_number}, Type::FP32, Device::CUDA);
}

float* Loss::ensure_error_workspace(Buffer& storage, const TensorView& input,
                                    const TensorView* delta, const float* error_sum) const
{
    if (!runs_on_gpu() || error == Error::Yolo) return nullptr;
    if (error == Error::MeanSquaredError && delta && error_sum) return nullptr;

    // The token kernel reduces directly into loss, active count and correct count.
    // Other kernels may need one reduction result after the per-element terms.
    const Index floats = error == Error::CrossEntropy3d ? 3 : input.size() + Index(error_sum != nullptr);
    const Index bytes = floats * Index(sizeof(float));
    storage.grow_to(bytes);
    if (memory_debug::enabled())
        memory_debug::record("loss", "ForwardPropagation::loss_workspace", bytes, format("batch={}", input.get_shape()[0]));
    return storage.as<float>();
}

Loss::EvaluationResult Loss::evaluate(const Batch& batch, const ForwardPropagation& forward) const
{
    EvaluationResult result;
    evaluate(batch, forward, result);
    return result;
}

Loss::EvaluationResult Loss::back_propagate(const Batch& batch, ForwardPropagation& forward,
                                           BackPropagation& backward) const
{
    EvaluationResult result;
    if (!batch.is_empty()) evaluate_gradient(batch, forward, backward, result);
    return result;
}

bool Loss::supports_device_epoch_metrics() const
{
    return error != Error::Yolo && runs_on_gpu();
}

bool Loss::accumulate_device_metrics(const Batch& batch, ForwardPropagation& forward, BackPropagation* backward,
                                     float* error_sum, float* accuracy_sum, double* token_sums) const
{
    if (token_sums ? (error != Error::CrossEntropy3d || error_sum || accuracy_sum) : !error_sum) return false;
    EvaluationResult result;
    return backward
        ? evaluate_gradient(batch, forward, *backward, result, error_sum, accuracy_sum, token_sums)
        : evaluate(batch, forward, result, nullptr, error_sum, accuracy_sum, token_sums);
}

bool Loss::evaluate(const Batch& batch, const ForwardPropagation& forward, EvaluationResult& result,
                    BackPropagation* backward, float* error_sum, float* accuracy_sum, double* token_sums) const
{
    PROFILE_SCOPE("loss:calculate_error");
    const bool device_metrics = error_sum || token_sums;
    if (device_metrics && !supports_device_epoch_metrics()) return false;

    const TensorView input = forward.get_last_trainable_layer_outputs();
    const TensorView target = batch.get_targets();
    if (device_metrics && (input.empty() || target.empty())) return false;

    TensorView* delta = nullptr;
    if (backward && error != Error::Yolo)
    {
        delta = &backward->get_output_delta();
        if (output_delta_overwrites_outputs()) *delta = input;
        if (device_metrics && delta->empty()) return false;
    }

    float* workspace = ensure_error_workspace(forward.loss_workspace, input, delta, error_sum);
    using enum Error;
    switch (error)
    {
    case MeanSquaredError:
        result.error = mean_squared_error_batch(input, target, delta, workspace, error_sum);
        break;
    case MeanAbsoluteError:
        result.error = mean_absolute_error_batch(input, target, delta, workspace, error_sum);
        break;
    case NormalizedSquaredError:
        result.error = normalized_squared_error_batch(input, target, normalization_coefficient,
                                                       get_batch_scale(batch), delta, workspace, error_sum);
        break;
    case WeightedSquaredError:
        result.error = weighted_squared_error_batch(input, target, positives_weight, negatives_weight,
            get_batch_scale(batch) / (normalization_coefficient + EPSILON), delta, workspace, error_sum);
        break;
    case CrossEntropy:
        if (!forward.binary_logits.empty())
            result.error = binary_cross_entropy_logits_batch(forward.binary_logits, target, delta, workspace, error_sum);
        else
            result.error = cross_entropy_batch(input, target, uses_binary_cross_entropy(input), {},
                                               delta, workspace, error_sum);
        break;
    case WeightedCrossEntropy:
        result.error = cross_entropy_batch(input, target, false, get_class_weights(input), delta, workspace, error_sum);
        break;
    case CrossEntropy3d:
#ifdef OPENNN_HAS_CUDA
        if (token_sums)
            cross_entropy_3d_device(input, target, delta, workspace, nullptr, nullptr, token_sums);
        else
#endif
            result.error = cross_entropy_3d_batch(input, target, result.active_tokens_count, result.accuracy,
                                                  delta, workspace, error_sum, accuracy_sum);
        break;
    case MinkowskiError:
        result.error = minkowski_error_batch(input, target, minkowski_parameter, delta, workspace, error_sum);
        break;
    case Yolo:
#ifndef OPENNN_NO_VISION
        // Detection heads share the same assignment for the error and all deltas.
        result = calculate_yolo(forward, target, backward);
#else
        throw runtime_error("YOLO loss not available: opennn was built with OpenNN_BUILD_VISION=OFF.");
#endif
        break;
    }
    return true;
}

bool Loss::output_delta_overwrites_outputs() const
{
    // Token gradients can overwrite logits row by row only if the head's
    // backward pass never reads the forward outputs (including gates and batch norm).
    if (error != Error::CrossEntropy3d || !runs_on_gpu()) return false;
    const Layer* output = last_trainable_layer(network);
    return output && !output->backward_uses_forward_output();
}

// Whether the loss writes the deltas of its output layers with respect to their logits:
// cross-entropy into a softmax or, from the captured logits, a sigmoid head, and YOLO for
// the objectness and class logits of its heads. The other errors differentiate the outputs,
// the binary cross-entropy of the probabilities and the 3-D cross-entropy among them: the
// latter applies a softmax of its own to the outputs.
static bool writes_logit_deltas(Loss::Error error, const Layer& output_layer,
                                const ForwardPropagation& forward_propagation)
{
    using enum Loss::Error;
    return error == Yolo
        || (error == CrossEntropy && !forward_propagation.binary_logits.empty())
        || (is_one_of(error, CrossEntropy, WeightedCrossEntropy)
            && output_layer.get_output_activation() == ActivationFunction::Softmax);
}

bool Loss::evaluate_gradient(const Batch& batch, ForwardPropagation& forward, BackPropagation& backward,
                             EvaluationResult& result, float* error_sum, float* accuracy_sum, double* token_sums) const
{
    check_network();
    backward.link_parameter_gradients();
    if (!evaluate(batch, forward, result, &backward, error_sum, accuracy_sum, token_sums)) return false;

    const auto& layers = network->get_layers();
    const auto [first, last] = network->get_trainable_range();
    const bool logits = last >= 0 && writes_logit_deltas(error, *layers[size_t(last)], forward);

    for (Index i = last; i >= 0 && i >= first; --i)
    {
        const size_t index = size_t(i);
        if (i != last)
        {
            PROFILE_SCOPE("bwd:accumulate_output_deltas");
            backward.accumulate_output_deltas(index);
        }
        const auto& layer = layers[index];
        PROFILE_SCOPE("bwd:" + layer->get_name());
        // YOLO writes a delta for each detection head. Other losses write just the last one.
        backward.logit_output_delta = logits && (error == Error::Yolo
            ? dynamic_cast<const DetectionHeadEndpoint*>(layer.get()) != nullptr : i == last);
        layer->back_propagate(forward, backward, index);
        if (backward.layer_gradient_ready) backward.layer_gradient_ready(index);
    }

    backward.logit_output_delta = false;
    if (backward.gradient_ready) backward.gradient_ready();
    backward.clear_inactive_gradients();
    add_regularization_gradient(backward);
    return true;
}

// The common case uses the whole buffer without allocating a list of ranges.
static void for_each_trainable_range(const Network* network, const TensorView& values,
                                     string_view caller, const auto& apply)
{
    if (!network || ranges::none_of(network->get_layers(), [](const auto& layer)
        { return !layer->get_is_trainable() && layer->get_parameters_number() > 0; }))
        return apply(values, Index(0));

    throw_if(values.size() != network->get_parameters_buffer_size(),
             "{}: a network with frozen layers needs the whole {}-element parameter buffer, got {}.",
             caller, network->get_parameters_buffer_size(), values.size());

    const auto trainable = network->get_parameter_ranges([&](Index layer)
        { return network->get_layers()[size_t(layer)]->get_is_trainable(); });
    for (const auto& range : trainable)
        apply(TensorView(values.as<float>() + range.offset, {range.size}, Type::FP32, values.get_device()),
              range.offset);
}

float Loss::regularized_loss(float batch_error) const
{
    if (!has_regularization()) return batch_error;
    check_network();
    const TensorView parameters(network->get_parameters_data(), {network->get_parameters_buffer_size()},
                                Type::FP32, network->get_device());
    return batch_error + calculate_regularization(parameters);
}

float Loss::calculate_regularization(const VectorR& parameters_vec) const
{
    const TensorView parameters(const_cast<float*>(parameters_vec.data()), { ssize(parameters_vec) });
    return calculate_regularization(parameters);
}

float Loss::calculate_regularization(const TensorView& parameters) const
{
    if (!has_regularization()) return 0.0f;

    float penalty = 0.0f;
    for_each_trainable_range(network, parameters, "Loss::calculate_regularization",
        [&](const TensorView& values, Index)
        {
            float term = 0.0f;
            if (regularization_method == Regularization::L1)
                l1_regularization(values, regularization_weight, term);
            else
                l2_regularization(values, regularization_weight, term);
            penalty += term;
        });
    return penalty;
}

static const EnumMap<Loss::Error> error_map{
    {Loss::Error::MeanSquaredError,       "MeanSquaredError"},
    {Loss::Error::MeanAbsoluteError,      "MeanAbsoluteError"},
    {Loss::Error::NormalizedSquaredError, "NormalizedSquaredError"},
    {Loss::Error::WeightedSquaredError,   "WeightedSquaredError"},
    {Loss::Error::CrossEntropy,           "CrossEntropy"},
    {Loss::Error::WeightedCrossEntropy,   "WeightedCrossEntropy"},
    {Loss::Error::CrossEntropy3d,         "CrossEntropyError3d"},
    {Loss::Error::MinkowskiError,         "MinkowskiError"},
    {Loss::Error::Yolo,                   "Yolo"},
    {Loss::Error::Yolo,                   "YoloError"}
};

void Loss::set_error(const Error& new_error)
{
    if (error != new_error) weighted_samples_number = 0;
    error = new_error;
    name = error_map.to_string(new_error);
}

void Loss::set_error(const string& new_name)
{
    set_error(error_map.from_string(new_name));
}

void Loss::add_regularization_gradient(const TensorView& gradient) const
{
    if (!has_regularization()) return;

    check_network();

    for_each_trainable_range(network, gradient, "Loss::add_regularization_gradient",
        [&](const TensorView& values, Index offset) { add_regularization_gradient(values, offset); });
}

void Loss::add_regularization_gradient(BackPropagation& back_propagation) const
{
    if (!has_regularization()) return;
    check_network();

    for (const auto& slice : back_propagation.get_gradient_slices())
        add_regularization_gradient(slice.values, slice.parameter_offset);
}

void Loss::add_regularization_gradient(const TensorView& gradient, Index parameter_offset) const
{
    const Device gradient_device = gradient.get_device();

    if (gradient_device == Device::CUDA && network->get_parameters_device() != Device::CUDA)
        network->copy_parameters_device();
    else if (gradient_device == Device::CPU && network->get_parameters_device() == Device::CUDA)
        network->copy_parameters_host();

    const Index capacity = network->get_parameters_buffer_size();
    throw_if(parameter_offset < 0 || parameter_offset > capacity - gradient.size(),
             "Loss::add_regularization_gradient: parameter range [{}, {}) exceeds the {}-element parameter buffer.",
             parameter_offset, parameter_offset + gradient.size(), capacity);

    const TensorView parameters(network->get_parameters_data() + parameter_offset,
                                {gradient.size()}, Type::FP32, gradient_device);
    if (regularization_method == Regularization::L1)
        l1_regularization_gradient(parameters, regularization_weight, gradient);
    else
        l2_regularization_gradient(parameters, regularization_weight, gradient);
}

void Loss::regularization_from_JSON(const Json& document)
{
    const Json* root_element = get_json_root(document, "Regularization");

    set_regularization(read_json_string(root_element, "Type"));

    set_regularization_weight(read_json_float(root_element, "RegularizationWeight", regularization_weight));
}

void Loss::regularization_to_JSON(Json& json) const
{
    Json& settings = json.append_object("Regularization");
    settings.set({
        {"Type", regularization_to_string(regularization_method)},
        {"RegularizationWeight", regularization_weight}
    });
}

void Loss::to_JSON(Json& json) const
{

    Json& settings = json.append_object(get_name());
    settings.set({
        {"Method", get_name()},
        {"Regularization", regularization_to_string(regularization_method)},
        {"RegularizationWeight", regularization_weight}
    });

    if (error == Error::NormalizedSquaredError)
        settings.set("NormalizationCoefficient", normalization_coefficient);

    if (error == Error::WeightedSquaredError)
        settings.set({
            {"PositivesWeight", positives_weight},
            {"NegativesWeight", negatives_weight}
        });

    if (error == Error::WeightedCrossEntropy)
        settings.set("ClassWeights", vector_to_string(class_weights));

    if (error == Error::MinkowskiError)
        settings.set("MinkowskiParameter", minkowski_parameter);
}

void Loss::from_JSON(const Json& document)
{

    const Json* root = document.find(get_name());
    if (!root)
        root = document.find("Loss");

    throw_if(!root, "Loss::from_JSON error: missing Loss element.");

    set_error(read_json_string(root, "Method"));

    set_regularization(read_json_string(root, "Regularization"));
    regularization_weight = read_json_float(root, "RegularizationWeight");

    if (root->find("NormalizationCoefficient"))
        normalization_coefficient = read_json_float(root, "NormalizationCoefficient");

    if (root->find("PositivesWeight")) {
        positives_weight = read_json_float(root, "PositivesWeight");
        negatives_weight = read_json_float(root, "NegativesWeight");
    }

    if (root->find("ClassWeights"))
    {
        string_to_vector(read_json_string(root, "ClassWeights"), class_weights);
        class_weights_device.resize_bytes(0, Device::CUDA);
    }

    if (root->find("MinkowskiParameter"))
        minkowski_parameter = read_json_float(root, "MinkowskiParameter");
}

}
