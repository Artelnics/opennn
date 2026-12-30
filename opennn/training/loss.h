// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/core/device_backend.h"
#include "opennn/network/network.h"
#include "opennn/network/back_propagation.h"

#ifndef OPENNN_NO_VISION
#include "opennn/training/yolo_loss_math.h"
#endif

namespace opennn
{

class Dataset;

struct Batch;
struct ForwardPropagation;

class Loss
{

public:

    enum class Error{MeanSquaredError,
                     MeanAbsoluteError,
                     NormalizedSquaredError,
                     WeightedSquaredError,
                     CrossEntropy,
                     CrossEntropy3d,
                     MinkowskiError,
                     Yolo,
                     WeightedCrossEntropy};

    enum class Regularization{L1, L2, NoRegularization};

    static const EnumMap<Regularization>& regularization_map()
    {
        static const EnumMap<Regularization> map{
            {Regularization::NoRegularization, "None"},
            {Regularization::L1,               "L1"},
            {Regularization::L2,               "L2"}
        };
        return map;
    }

    static const string& regularization_to_string(Regularization regularization)
    {
        return regularization_map().to_string(regularization);
    }

    static Regularization string_to_regularization(const string& name)
    {
        if (name == "NoRegularization") return Regularization::NoRegularization;
        return regularization_map().from_string(name);
    }

    explicit Loss(Network* = nullptr, Dataset* = nullptr);

    virtual ~Loss() = default;

    const Network* get_network() const noexcept
    {
        return network;
    }

    Network* get_network()
    {
        return network;
    }

    const Dataset* get_dataset() const noexcept
    {
        return dataset;
    }

    Dataset* get_dataset()
    {
        return dataset;
    }

    void set(Network* = nullptr, Dataset* = nullptr);

    void set_network(Network* new_network) { network = new_network; }

    virtual void set_dataset(Dataset* new_dataset)
    {
        if (dataset != new_dataset) weighted_samples_number = 0;
        dataset = new_dataset;
    }

    string get_regularization_method() const { return regularization_to_string(regularization_method); }
    void set_regularization(const string& new_regularization_method) { regularization_method = string_to_regularization(new_regularization_method); }
    void set_regularization(Regularization new_regularization) { regularization_method = new_regularization; }
    void set_regularization_weight(const float new_regularization_weight) { regularization_weight = new_regularization_weight; }
    void set_minkowski_parameter(const float new_minkowski_parameter) { minkowski_parameter = new_minkowski_parameter; }

    void set_normalization_coefficient();

    struct EvaluationResult
    {
        float error = 0.0f;
        float accuracy = 0.0f;
        Index active_tokens_count = 0;
    };

    // Both passes return the batch error. Only back_propagate writes gradients.
    EvaluationResult evaluate(const Batch&, const ForwardPropagation&) const;
    EvaluationResult back_propagate(const Batch&, ForwardPropagation&, BackPropagation&) const;

    void set_error(const Error&);
    void set_error(const string&);

    Error get_error() const noexcept { return error; }

    // The binary cross-entropy is computed from the sigmoid head's logits.
    bool wants_binary_logits() const noexcept { return error == Error::CrossEntropy; }

    vector<Index> get_output_delta_layer_indices() const;

    // The last layer a pass computing this loss runs: neither the loss nor the
    // backward of a trainable layer reads any layer after it. -1 without one.
    Index get_last_read_layer_index() const;

    bool output_delta_overwrites_outputs() const;

    bool supports_device_epoch_metrics() const;
    // A null backward selects validation. Accumulate batch means, or raw
    // CrossEntropy3d totals (loss, active tokens, hits) for the whole epoch.
    bool accumulate_device_metrics(const Batch&, ForwardPropagation&, BackPropagation*,
                                   float* error_sum, float* accuracy_sum = nullptr, double* token_sums = nullptr) const;

    // Penalties and their gradients cover only the parameters of trainable layers.
    float regularized_loss(float error) const;
    float calculate_regularization(const VectorR&) const;
    float calculate_regularization(const TensorView&) const;

    void add_regularization_gradient(BackPropagation&) const;
    void add_regularization_gradient(const TensorView&) const;

    void from_JSON(const Json&);

    void to_JSON(Json&) const;

    void regularization_from_JSON(const Json&);
    void regularization_to_JSON(Json&) const;

    const string& get_name() const noexcept { return name; }

    void set_yolo_lambda_noobj(float v)     { yolo_lambda_noobj     = v; }
    void set_yolo_lambda_class(float v)     { yolo_lambda_class     = v; }
    void set_yolo_lambda_giou(float v)      { yolo_lambda_giou      = v; }
    void set_yolo_lambda_dfl(float v)       { yolo_lambda_dfl       = v; }
    void set_yolo_focal_gamma(float v)      { yolo_focal_gamma      = v; }
    void set_yolo_obj_focal_gamma(float v)  { yolo_obj_focal_gamma  = v; }
    bool has_regularization() const noexcept
    {
        return regularization_method != Regularization::NoRegularization
            && regularization_weight != 0.0f;
    }

protected:

    Error error = Error::MeanSquaredError;

    float normalization_coefficient = 1.0f;
    // Derived data, like normalization_coefficient: set_normalization_coefficient()
    // recomputes both weights from the training targets at every train(), so values
    // read from JSON only last until the next training.
    float positives_weight = 1.0f;
    float negatives_weight = 1.0f;
    // Number of training samples represented by the normalization coefficient.
    Index weighted_samples_number = 0;
    VectorR class_weights;
    mutable Buffer class_weights_device{Device::CUDA};
    float minkowski_parameter = 1.5f;

    float yolo_lambda_giou     = 5.0f;
    float yolo_lambda_dfl      = 1.5f;
    float yolo_lambda_noobj    = 0.5f;
    float yolo_lambda_class    = 1.0f;
    float yolo_focal_gamma     = 0.0f;
    float yolo_obj_focal_gamma = 0.0f;

    Regularization regularization_method = Regularization::NoRegularization;
    float regularization_weight = 0.001f;

    Network* network = nullptr;
    Dataset* dataset = nullptr;

    string name = "Loss";

private:

    void add_regularization_gradient(const TensorView&,
                                     Index parameter_offset) const;

    void check_network() const
    {
        throw_if(!network, "Loss error: neural network is not set.");
    }

    bool runs_on_gpu() const noexcept
    {
        return device::is_cuda_build() && network && network->is_gpu();
    }

    bool uses_binary_cross_entropy(const TensorView&) const;
    TensorView get_class_weights(const TensorView&) const;
    float* ensure_error_workspace(Buffer&, const TensorView& input, const TensorView* delta,
                                  const float* error_sum) const;
    float get_batch_scale(const Batch&) const;

    // Only training requests output deltas. The token accumulator holds loss, count and hits.
    bool evaluate(const Batch&, const ForwardPropagation&, EvaluationResult&, BackPropagation* = nullptr,
                  float* error_sum = nullptr, float* accuracy_sum = nullptr, double* token_sums = nullptr) const;
    bool evaluate_gradient(const Batch&, ForwardPropagation&, BackPropagation&, EvaluationResult&,
                           float* error_sum = nullptr, float* accuracy_sum = nullptr, double* token_sums = nullptr) const;

#ifndef OPENNN_NO_VISION
    EvaluationResult calculate_yolo(const ForwardPropagation&,
                                    const TensorView& target,
                                    BackPropagation*) const;
#endif
};

#ifndef OPENNN_NO_VISION

float yolo_error_kernel(const TensorView& output,
                        const TensorView& target,
                        Index boxes_per_cell,
                        Index classes_number,
                        bool sigmoid_classes,
                        YoloLambdas lam);

void yolo_gradient_kernel(const TensorView& output,
                          const TensorView& target,
                          const TensorView& output_delta,
                          Index boxes_per_cell,
                          Index classes_number,
                          bool sigmoid_classes,
                          float inv_batch,
                          YoloLambdas lam);

// The YOLOv8 loss on the CPU of anchor-free heads that read the same targets, lambda-weighted
// and not divided by the batch. With deltas[h], the gradient of every channel of head h; deltas
// may be null.
float yolo_v8_kernel(const YoloV8Head* heads, const float* const* outputs, float* const* deltas, int count,
                     const float* targets, const YoloLambdas& lambdas);

#endif

}
