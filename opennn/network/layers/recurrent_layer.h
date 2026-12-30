// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/network/layers/layer.h"
#include "opennn/network/layers/cudnn_rnn.h"

namespace opennn
{

class Recurrent final : public Layer
{
public:

    Recurrent(const Shape& = {0, 0},
              const Shape& = {0},
              const string& = "Tanh",
              const string& = "recurrent_layer");

    Shape get_output_shape() const override
    {
        return return_sequences ? Shape{input_shape[0], output_features}
                                : Shape{output_features};
    }

    void set_return_sequences(bool value) { return_sequences = value; }

    string get_activation_function() const { return activation_function_to_string(activation); }
    ActivationFunction get_output_activation() const override { return activation; }

    vector<TensorSpec> get_forward_specs(Index) const override;
    vector<TensorSpec> get_backward_specs(Index) const override;

    void set(const Shape& = {},
             const Shape& = {},
             const string& = "Tanh",
             const string& = "recurrent_layer");

    bool accepts_input_rank(Index rank) const override { return is_one_of(rank, 2); }
    bool is_recurrent() const noexcept override { return true; }

    void set_output_shape(const Shape&) override;

    void set_activation_function(const string&);

    void read_JSON_body(const Json*) override;
    void write_JSON_body(Json&) const override;

    string write_expression(const vector<string>&,
                            const vector<string>&) const override;

    vector<ParameterSlot> parameter_slots() override;

    void set_parameters_random() override;
    void set_parameters_glorot() override;
    void set_parameters_pytorch() override;

    void forward_propagate(ForwardPropagation&, size_t, ForwardPropagationMode) override;
    void back_propagate(ForwardPropagation&, BackPropagation&, size_t) const override;

private:

    enum Forward
    {
        Input,
        HiddenStates,
        CudnnInputSequence,
        CudnnOutputSequence,
        Output
    };

    enum Backward
    {
        OutputDelta,
        InputDelta,
        SequenceDelta,
        CudnnInputDelta
    };

    Index output_features = 0;
    ActivationFunction activation = ActivationFunction::Tanh;

    bool return_sequences = false;

    TensorView bias;
    TensorView input_weights;
    TensorView recurrent_weights;

    TensorView bias_gradient;
    TensorView input_weight_gradient;
    TensorView recurrent_weight_gradient;

    // cuDNN runs the Tanh and ReLU cells on CUDA, in BF16 only where the
    // linked runtime has BF16 recurrent support; the rest run the layer's own
    // kernels. Each path plans only the slots it reads.
    bool runs_on_cudnn() const;

#ifdef OPENNN_HAS_CUDA
    CudnnRnnState cudnn;
#endif
    void apply_cpu(const TensorView&, vector<TensorView>&) const;
    void apply_gpu(const TensorView&, vector<TensorView>&, Buffer&, bool is_training,
                   uint64_t parameters_version) const;

    void apply_delta_cpu(const TensorView&, const TensorView&, const vector<TensorView>&,
                         vector<TensorView>&, Buffer&) const;
    // The CPU backward's bias and weight gradients once every needed delta is
    // in, run by each member of its team: rows [row, row + count) of the batch
    // into the member's partials, the members having split `shares` items, or
    // without partials a slice of each gradient over the whole batch.
    void parameter_gradients_cpu(const float* input, const float* hidden, float* sequence_delta, Index batch_size,
                                 Index row, Index count, Index shares, float* partials) const;
    void apply_delta_gpu(const TensorView&, const TensorView&, const vector<TensorView>&,
                         vector<TensorView>&, const Buffer&, Buffer&) const;
};

}
