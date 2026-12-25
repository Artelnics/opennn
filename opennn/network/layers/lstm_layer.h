// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/network/layers/layer.h"
#include "opennn/network/operators/operator.h"
#include "opennn/network/operators/activation_operator.h"
#include "opennn/network/operators/cudnn_rnn.h"

namespace opennn
{

class LSTMOperator : public Operator
{
public:
    enum ForwardSlot
    {
        InputSlot = 0,
        ForgetGateSlot,
        InputGateSlot,
        CandidateGateSlot,
        OutputGateSlot,
        CellStateSlot,
        HiddenStateSlot,
        CellActivationSlot,
        CudnnInputSequenceSlot,
        CudnnOutputSequenceSlot,
        OutputSlot
    };

    enum BackwardSlot
    {
        OutputDeltaSlot = 0,
        InputDeltaSlot,
        HiddenDeltaScratchSlot,
        CellDeltaScratchSlot,
        ForgetDeltaScratchSlot,
        InputDeltaScratchSlot,
        CandidateDeltaScratchSlot,
        OutputDeltaScratchSlot,
        CudnnOutputDeltaScratchSlot,
        CudnnInputDeltaScratchSlot
    };

    Index input_features  = 0;
    Index output_features = 0;
    Index time_steps      = 0;

    bool return_sequences = false;

    ActivationFunction activation_function = ActivationFunction::Tanh;
    ActivationFunction recurrent_activation_function = ActivationFunction::Sigmoid;

    // The four gates are always taken in this order, and every site that
    // touches them -- specs, linking, initialization, the oneDNN and cuDNN
    // packs -- loops over these arrays instead of spelling the quartet out.
    enum Gate { Forget, Input, Candidate, Output, GateCount };
    using Gates = array<TensorView, GateCount>;

    // oneDNN and cuDNN put the input gate before the forget gate.
    static constexpr array<Gate, GateCount> native_gate_order{Input, Forget, Candidate, Output};

    Gates biases;
    Gates weights;
    Gates recurrent_weights;

    Gates bias_gradients;
    Gates weight_gradients;
    Gates recurrent_weight_gradients;

    void set(Index,
             Index,
             Index,
             ActivationFunction new_activation_function = ActivationFunction::Tanh,
             ActivationFunction new_recurrent_activation_function = ActivationFunction::Sigmoid,
             Type new_compute_dtype = Type::FP32);

    vector<ParameterSlot> parameter_slots() override;

    void set_parameters_random() override;
    void set_parameters_glorot() override;
    void set_parameters_pytorch() override;

    void forward_propagate(ForwardPropagation&, size_t, ForwardPropagationMode) override;
    void back_propagate(ForwardPropagation&, BackPropagation&, size_t) const override;

    // On CPU this layer runs on oneDNN's LSTM primitive, which keeps its gates
    // in the layer state: the scalar fallback's slots are then not planned.
    bool runs_on_onednn() const;

private:
#ifdef OPENNN_HAS_CUDA
    CudnnRnnState cudnn;
#endif
    void apply(const TensorView&,
               TensorView&,
               TensorView&,
               TensorView&,
               TensorView&,
               TensorView&,
               TensorView&,
               TensorView&,
               TensorView&,
               bool training) const;

    void apply_delta(const TensorView&,
                     const TensorView&,
                     TensorView&,
                     TensorView&,
                     TensorView&,
                     TensorView&,
                     TensorView&,
                     TensorView&,
                     TensorView&,
                     const TensorView&,
                     const TensorView&,
                     const TensorView&,
                     const TensorView&,
                     const TensorView&,
                     const TensorView&,
                     const TensorView&) const;

    bool apply_onednn(const TensorView&,
                      TensorView&,
                      TensorView&,
                      Buffer&,
                      bool is_training,
                      uint64_t parameters_version) const;

    bool apply_delta_onednn(const TensorView&,
                            const TensorView&,
                            TensorView&,
                            const Buffer&,
                            Buffer&,
                            bool return_seq) const;

    void apply_gpu(const TensorView&,
                   TensorView&,
                   TensorView&,
                   TensorView&,
                   TensorView&,
                   Buffer&,
                   bool return_seq,
                   bool is_training,
                   uint64_t parameters_version) const;

    void apply_delta_gpu(const TensorView&,
                         const TensorView&,
                         const TensorView&,
                         const TensorView&,
                         const TensorView&,
                         TensorView&,
                         TensorView&,
                         TensorView&,
                         const Buffer&,
                         Buffer&,
                         bool return_seq) const;

    CudnnRnnConfig cudnn_config_() const;

};

class LSTM final : public Layer
{
public:

    LSTM(const Shape& = {},
                        const Shape& = {},
                        const string& = "Tanh",
                        const string& = "Sigmoid",
                        const string& = "lstm_layer");

    Shape get_input_shape()  const noexcept override { return input_shape; }
    Shape get_output_shape() const override
    {
        return return_sequences ? Shape{get_time_steps(), output_features}
                                : Shape{output_features};
    }

    Index get_time_steps()      const noexcept { return input_shape.get_rank() == 2 ? input_shape[0] : Index(0); }
    Index get_input_features()  const noexcept { return input_shape.get_rank() == 2 ? input_shape[1] : Index(0); }
    Index get_output_features() const noexcept { return output_features; }

    bool get_return_sequences() const noexcept { return return_sequences; }
    void set_return_sequences(bool value);

    const TensorView& get_forget_bias()    const noexcept { return lstm_op.biases[LSTMOperator::Forget]; }

    const ActivationFunction& get_activation_function() const noexcept { return lstm_op.activation_function; }
    const ActivationFunction& get_recurrent_activation_function() const noexcept { return lstm_op.recurrent_activation_function; }
    ActivationFunction get_output_activation() const noexcept override { return lstm_op.activation_function; }

    vector<TensorSpec> get_forward_specs(Index)  const override;
    vector<TensorSpec> get_backward_specs(Index) const override;

    void set(const Shape& = {},
             const Shape& = {},
             const string& = "Tanh",
             const string& = "Sigmoid",
             const string& = "lstm_layer");

    bool accepts_input_rank(Index rank) const override { return is_one_of(rank, 2); }
    bool is_recurrent() const noexcept override { return true; }

    void apply_input_shape(const Shape&) override;
    void set_output_shape(const Shape&) override;
    void on_compute_dtype_changed() override { configure_operators(); }

    void set_activation_function(const string&);
    void set_recurrent_activation_function(const string&);

    void read_JSON_body(const Json*) override;
    void write_JSON_body(Json&) const override;

    string write_expression(const vector<string>&,
                            const vector<string>&) const override;

private:

    Index output_features = 0;
    bool  return_sequences = false;

    LSTMOperator lstm_op;

    void configure_operators();
};

}
