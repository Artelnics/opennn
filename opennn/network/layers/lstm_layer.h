// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/network/layers/layer.h"
#include "opennn/network/layers/cudnn_rnn.h"

namespace opennn
{

class LSTM final : public Layer
{
public:

    // The four gates are always taken in this order, and every site that
    // touches them -- specs, linking, initialization, the oneDNN and cuDNN
    // packs -- loops over these arrays instead of spelling the quartet out.
    enum Gate { ForgetGate, InputGate, CandidateGate, OutputGate, GateCount };
    using Gates = array<TensorView, GateCount>;

    // oneDNN and cuDNN put the input gate before the forget gate.
    static constexpr array<Gate, GateCount> native_gate_order{InputGate, ForgetGate, CandidateGate, OutputGate};

    LSTM(const Shape& = {},
         const Shape& = {},
         const string& = "Tanh",
         const string& = "Sigmoid",
         const string& = "lstm_layer");

    Shape get_output_shape() const override
    {
        return return_sequences ? Shape{get_time_steps(), output_features}
                                : Shape{output_features};
    }

    Index get_time_steps()      const noexcept { return input_shape.get_rank() == 2 ? input_shape[0] : Index(0); }
    Index get_input_features()  const noexcept { return input_shape.get_rank() == 2 ? input_shape[1] : Index(0); }
    Index get_output_features() const noexcept { return output_features; }

    bool get_return_sequences() const noexcept { return return_sequences; }
    void set_return_sequences(bool value) { return_sequences = value; }

    const TensorView& get_forget_bias() const noexcept { return biases[ForgetGate]; }

    // The output o * act(c) is no activation of a combination of the inputs,
    // so the layer keeps the base class's Identity output activation.
    const ActivationFunction& get_activation_function() const noexcept { return activation_function; }
    const ActivationFunction& get_recurrent_activation_function() const noexcept { return recurrent_activation_function; }

    vector<TensorSpec> get_forward_specs(Index)  const override;
    vector<TensorSpec> get_backward_specs(Index) const override;

    // No backward pass reads the output: the CPU ones read the hidden states
    // in their own slot, oneDNN runs each slice forward again, and cuDNN reads
    // its own time-major copies of both sequences, the input only for its shape.
    bool backward_uses_forward_output() const noexcept override { return false; }
    bool backward_uses_input(size_t) const noexcept override { return get_compute_device() != Device::CUDA; }

    void set(const Shape& = {},
             const Shape& = {},
             const string& = "Tanh",
             const string& = "Sigmoid",
             const string& = "lstm_layer");

    bool accepts_input_rank(Index rank) const override { return is_one_of(rank, 2); }
    bool is_recurrent() const noexcept override { return true; }

    void set_output_shape(const Shape&) override;

    void set_activation_function(const string&);
    void set_recurrent_activation_function(const string&);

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

    // Every step's gates, cell and hidden states and cell activations, and
    // cuDNN's time-major sequence copies.
    enum Forward
    {
        Input,
        ForgetGates,
        InputGates,
        CandidateGates,
        OutputGates,
        CellStates,
        HiddenStates,
        CellActivations,
        CudnnInputSequence,
        CudnnOutputSequence,
        Output
    };

    // One step's hidden, cell and gate deltas, and the deltas of cuDNN's
    // sequence copies.
    enum Backward
    {
        OutputDelta,
        InputDelta,
        HiddenDeltaScratch,
        CellDeltaScratch,
        ForgetGateDeltaScratch,
        InputGateDeltaScratch,
        CandidateGateDeltaScratch,
        OutputGateDeltaScratch,
        CudnnOutputSequenceDelta,
        CudnnInputSequenceDelta
    };

    Index output_features = 0;

    bool return_sequences = false;

    ActivationFunction activation_function = ActivationFunction::Tanh;
    ActivationFunction recurrent_activation_function = ActivationFunction::Sigmoid;

    Gates biases;
    Gates weights;
    Gates recurrent_weights;

    Gates bias_gradients;
    Gates weight_gradients;
    Gates recurrent_weight_gradients;

    // The Tanh cell with Sigmoid gates: the one oneDNN and cuDNN implement and
    // the CPU kernels vectorise.
    bool standard_activations() const noexcept
    {
        return activation_function == ActivationFunction::Tanh
            && recurrent_activation_function == ActivationFunction::Sigmoid;
    }

#ifdef OPENNN_HAS_CUDA
    CudnnRnnState cudnn;
    CudnnRnnState::CudnnRnnDims cudnn_dims() const;
#endif
    void apply_cpu(const TensorView&, vector<TensorView>&, bool training) const;
    void apply_delta_cpu(const TensorView&, const TensorView&, const vector<TensorView>&,
                         vector<TensorView>&) const;

    bool uses_onednn(const TensorView&, const vector<TensorView>&) const;
    void apply_onednn(const TensorView&, TensorView&, Buffer&, bool training, uint64_t parameters_version) const;
    void apply_delta_onednn(const TensorView&, const TensorView&, TensorView&, const Buffer&, Buffer&) const;
};

}
