// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/core/opennn_types.h"
#include "opennn/core/tensor_types.h"
#include "opennn/core/enum_map.h"
#include "opennn/core/activation_math.h"

namespace opennn
{

const EnumMap<ActivationFunction>& activation_function_map();
const string& activation_function_to_string(ActivationFunction);
ActivationFunction activation_function_from_string(const string&);

bool activation_needs_input(ActivationFunction function);

// Whether this build has the MKL CPU kernels at all. `Configuration::set_blas`
// accepts `Blas::Mkl` either way; this is how a caller finds out whether that
// request has anywhere to go.
bool blas_mkl_available();

inline float activation_forward_value(ActivationFunction function, float x)
{
    throw_if(function == ActivationFunction::Softmax,
             "activation_forward_value: Softmax must be handled separately.");
    return activation_value(function, x);
}

// The derivative from the output y. GELU, GELUTanh and SiLU take theirs at the input.
inline float activation_derivative_from_output_value(ActivationFunction function, float y)
{
    using enum ActivationFunction;
    throw_if(is_one_of(function, Softmax, GELU, GELUTanh, SiLU),
             "activation_derivative_from_output_value: Softmax/GELU/GELUTanh/SiLU must be handled separately.");
    return activation_gradient(function, y, 1.0f);
}

void copy(const TensorView&, TensorView&);

void add(const TensorView&, const TensorView&, TensorView&);

enum class Transpose { No, Yes };

void multiply(const TensorView&, Transpose, const TensorView&, Transpose, TensorView&,
              float alpha = 1.0f, float beta = 0.0f);

void softmax(TensorView&);
void softmax_backward(const TensorView&, TensorView&, float alpha = 1.0f);

void activation_forward(TensorView&, ActivationFunction);
// Reads the input directly. Input and output may be the same view.
void activation_forward(const TensorView& input, TensorView& output, ActivationFunction);
// Use the saved input when activation_needs_input, otherwise the output.
// Softmax applies its Jacobian along the last dimension.
void activation_backward(const TensorView& outputs, TensorView& delta, ActivationFunction);
// The two deltas may share storage.
void activation_backward(const TensorView& outputs, const TensorView& output_delta,
                         TensorView& input_delta, ActivationFunction);

// Apply ReLU backward in place and overwrite the bias gradient in one CUDA pass.
// BF16 can read a bit per output from the mask, falling back to the outputs.
// Returns false without writing for CPU or when there is no bias gradient.
bool relu_backward_bias_gradient(const TensorView& outputs, TensorView& delta,
                                 const TensorView& bias_gradient, const TensorView* mask = nullptr);

// Whether a CUDA linear of this shape and type writes its ReLU bitmask as
// part of the output write (the small-K kernel), with no cuBLASLt epilogue.
bool linear_writes_free_relu_mask(Index inputs, Index outputs, Type);

// output = input x weights, then the epilogue. Bias, ReluBias, ReluAuxBias and
// GeluAuxBias read the bias; Default and Relu take none, so a call without a
// bias passes LinearEpilogue::Default, or Relu for a ReLU. The auxiliary
// epilogues run on CUDA only. BiasGradient is a backward epilogue and throws.
void linear_forward(const TensorView&, const TensorView&, const TensorView&,
                    TensorView&, LinearEpilogue epilogue = LinearEpilogue::Bias,
                    TensorView* pre_activation = nullptr,
                    const TensorView& weight_scale = {},
                    ActivationFunction fused_activation = ActivationFunction::Identity);

// input x weights[i] + biases[i] into outputs[i] for every i, in one launch,
// when the weights, the biases and the outputs each sit one distance apart --
// attention's query, key and value projections. false leaves the outputs
// unwritten: the caller then runs linear_forward once per map.
bool linear_forward_batched(const TensorView& input,
                            span<const TensorView> weights,
                            span<const TensorView> biases,
                            span<const TensorView> outputs);

// A ReLU layer and the one-output layer after it in one pass over the input,
// output = activation(relu(input * weights + bias) * head_weights + head_bias),
// the hidden layer never written: scratch holds the per-row partial sums, one
// float per 128 hidden units, which the hidden layer's own output has room for.
// Whether one kernel beats the two layers in turn, which run_in_turn runs, is
// timed once per shape and process, and remembered for later processes. false
// leaves the output to run_in_turn. An empty run_in_turn says the hidden layer
// has room only for the partials: the fused kernel then runs if it can.
// weights_transposed says the hidden layer's weights are held [hidden, inputs]
// (fp32_inference_weights_transposed).
bool relu_head_forward(const TensorView& input, const TensorView& weights, const TensorView& bias,
                       const TensorView& head_weights, const TensorView& head_bias,
                       ActivationFunction head_activation, TensorView& scratch, TensorView& output,
                       const function<void()>& run_in_turn, bool weights_transposed);

// The name relu_head_forward keeps its verdict for these shapes under, with
// device::remember_choice: the fused variant, or -1 for the two layers in turn.
string relu_head_choice_name(Index rows, Index inputs, Index hidden, Type type, bool weights_transposed);

// The bytes relu_head_forward's partials take, when an earlier timing found
// the fused kernel faster for these shapes; 0 when none did.
Index relu_head_remembered_scratch_bytes(Index rows, Index inputs, Index hidden, Type type,
                                         bool weights_transposed);

// Whether inference holds fp32 weights transposed, [outputs, inputs]: on TF32
// from compute capability 9.0, whose warpgroup MMA reads both operands
// K-major, so the library's [inputs, outputs] weights cost cuBLASLt a slower
// kernel. Training keeps the stored layout.
bool fp32_inference_weights_transposed();

// Whether a fused ReLU head can read its hidden layer's weights transposed.
bool relu_head_reads_transposed_weights(Type type);

struct LinearBackwardOptions
{
    const TensorView* addend = nullptr;

    bool* fused_input_relu = nullptr;

    // With fused_input_relu: the ReLU layer's bias gradient, filled from the
    // input delta by the same pass when *fused_input_relu comes back true.
    const TensorView* input_bias_gradient = nullptr;
};

// Frozen projections pass empty weight and bias gradients and only propagate the input delta.
void linear_backward(const TensorView& output_delta, const TensorView& input, const TensorView& weights,
                     const TensorView& weight_gradient, const TensorView& bias_gradient,
                     TensorView& input_delta, bool accumulate_input_delta = false,
                     const LinearBackwardOptions& options = {});

// output = input * embed_weight^T, the weights held [outputs, inputs]. A bias
// and a ReLU epilogue are those of linear_forward; INT8 weights take neither.
void linear_forward_transposed(const TensorView& input, const TensorView& embed_weight, TensorView& output,
                          const TensorView& weight_scale = {}, const TensorView& bias = {},
                          LinearEpilogue epilogue = LinearEpilogue::Default);

#ifdef OPENNN_HAS_CUDA
// INT8 weights as BF16, in the thread's dequantization workspace: `rows` rows,
// scaled by row (one scale per row) or by column. The view has the weights'
// shape and holds until the next dequantization on this thread.
TensorView dequantize_int8_weights(const TensorView& weights, const TensorView& scale,
                                   Index rows, bool scale_by_row);
#endif

MatrixR append_rows(const MatrixR&, const MatrixR&);
MatrixR append_columns(const MatrixR&, const MatrixR&);
pair<MatrixR, MatrixR> append_rows(const pair<MatrixR, MatrixR>&, const pair<MatrixR, MatrixR>&);
MatrixR append_columns(const pair<MatrixR, MatrixR>&);

VectorR slice_rows(const VectorR&, const vector<Index>&);
MatrixR slice_rows(const MatrixR&, const vector<Index>&);
pair<MatrixR, MatrixR> slice_rows(const pair<MatrixR, MatrixR>&, const vector<Index>&);

MatrixR calculate_distances(const MatrixR&);
VectorI get_nearest_points(const MatrixR&, const VectorR&, Index = 1);

bool row_dominates(const MatrixR&, Index, Index);

}
