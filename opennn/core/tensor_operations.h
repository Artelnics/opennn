// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/core/opennn_types.h"
#include "opennn/core/tensor_types.h"
#include "opennn/core/enum_map.h"

namespace opennn
{

inline constexpr float INV_SQRT_2      = 0.70710678118654752440f;
inline constexpr float INV_SQRT_2_PI   = 0.39894228040143267794f;
inline constexpr float SQRT_2_OVER_PI  = 0.7978845608028654f;
inline constexpr float GELU_TANH_CUBIC = 0.044715f;

inline float gelu_value(float x)
{
    return 0.5f * x * (1.0f + erff(x * INV_SQRT_2));
}

inline float gelu_tanh_value(float x)
{
    return 0.5f * x * (1.0f + tanhf(SQRT_2_OVER_PI * (x + GELU_TANH_CUBIC * x * x * x)));
}

inline float silu_value(float x)
{
    return x / (1.0f + exp(-x));
}

inline float gelu_derivative(float x)
{
    const float cdf = 0.5f * (1.0f + erff(x * INV_SQRT_2));
    const float pdf = INV_SQRT_2_PI * expf(-0.5f * x * x);
    return cdf + x * pdf;
}

inline float gelu_tanh_derivative(float x)
{
    const float x2 = x * x;
    const float u = SQRT_2_OVER_PI * (x + GELU_TANH_CUBIC * x * x2);
    const float t = tanhf(u);
    const float du = SQRT_2_OVER_PI * (1.0f + 3.0f * GELU_TANH_CUBIC * x2);
    return 0.5f * (1.0f + t) + 0.5f * x * (1.0f - t * t) * du;
}

inline float silu_derivative(float x)
{
    const float s = 1.0f / (1.0f + expf(-x));
    return s * (1.0f + x * (1.0f - s));
}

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
    using enum ActivationFunction;
    switch (function)
    {
    case Identity:  return x;
    case Sigmoid:   return 1.0f / (1.0f + exp(-x));
    case Tanh:      return tanh(x);
    case ReLU:      return max(0.0f, x);
    case LeakyReLU: return x >= 0.0f ? x : x * LEAKY_RELU_SLOPE;
    case GELU:      return gelu_value(x);
    case GELUTanh:  return gelu_tanh_value(x);
    case SiLU:      return silu_value(x);
    case Softmax:   break;
    }

    throw runtime_error("activation_forward_value: Softmax must be handled separately.");
}

inline float activation_derivative_from_output_value(ActivationFunction function, float y)
{
    using enum ActivationFunction;
    switch (function)
    {
    case Identity:  return 1.0f;
    case Sigmoid:   return y * (1.0f - y);
    case Tanh:      return 1.0f - y * y;
    case ReLU:      return y > 0.0f ? 1.0f : 0.0f;
    case LeakyReLU: return y >= 0.0f ? 1.0f : LEAKY_RELU_SLOPE;
    case Softmax:   break;
    case GELU:
    case GELUTanh:
    case SiLU:      break;
    }

    throw runtime_error("activation_derivative_from_output_value: Softmax/GELU/GELUTanh/SiLU must be handled separately.");
}

void copy(const TensorView&, TensorView&);

void add(const TensorView&, const TensorView&, TensorView&);

enum class Transpose { No, Yes };

void multiply(const TensorView&, Transpose, const TensorView&, Transpose, TensorView&,
              float alpha = 1.0f, float beta = 0.0f);

void softmax(TensorView&);
void softmax_backward(const TensorView&, TensorView&, float alpha = 1.0f);

void activation_forward(TensorView&, ActivationFunction);
// output = activation(input); one pass on CUDA, a copy and the in-place form otherwise.
void activation_forward(const TensorView& input, TensorView& output, ActivationFunction);
void activation_backward(const TensorView&, TensorView&, ActivationFunction);

// A ReLU layer's backward and its bias gradient in one pass over the delta, on
// CUDA: delta (in place) and bias_gradient (overwritten) as activation_backward
// followed by a column sum would leave them. False, with nothing written, when
// the delta is not on the GPU or there is no bias gradient.
bool relu_backward_bias_gradient(const TensorView& outputs, TensorView& delta,
                                 const TensorView& bias_gradient);

// The same with the layer's ReLU bitmask (int8, rows x features / 8) in place
// of its outputs: a sixteenth of the bytes to read. BF16 deltas only.
bool relu_mask_backward_bias_gradient(const TensorView& mask, TensorView& delta,
                                      const TensorView& bias_gradient);

// Whether a CUDA linear of this shape and type writes its ReLU bitmask as
// part of the output write (the small-K kernel), with no cuBLASLt epilogue.
bool linear_writes_free_relu_mask(Index inputs, Index outputs, Type);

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
// OPENNN_RELU_HEAD_FUSION=0 turns it off. weights_transposed says the hidden
// layer's weights are held [hidden, inputs] (fp32_inference_weights_transposed).
bool relu_head_forward(const TensorView& input, const TensorView& weights, const TensorView& bias,
                       const TensorView& head_weights, const TensorView& head_bias,
                       ActivationFunction head_activation, TensorView& scratch, TensorView& output,
                       const function<void()>& run_in_turn, bool weights_transposed = false);

// The name relu_head_forward keeps its verdict for these shapes under, with
// device::remember_choice: the fused variant, or -1 for the two layers in turn.
string relu_head_choice_name(Index rows, Index inputs, Index hidden, Type type, bool weights_transposed = false);

// The bytes relu_head_forward's partials take, when an earlier timing found
// the fused kernel faster for these shapes; 0 when none did.
Index relu_head_remembered_scratch_bytes(Index rows, Index inputs, Index hidden, Type type,
                                         bool weights_transposed = false);

// Whether inference holds fp32 weights transposed, [outputs, inputs]: on TF32
// from compute capability 9.0, whose warpgroup MMA reads both operands
// K-major, so the library's [inputs, outputs] weights cost cuBLASLt a slower
// kernel. Training keeps the stored layout.
bool fp32_inference_weights_transposed();

// Whether a fused ReLU head can read its hidden layer's weights transposed.
bool relu_head_reads_transposed_weights(Type type);

struct LinearBackwardOptions
{
    const TensorView* drelu_mask = nullptr;

    const TensorView* addend = nullptr;

    bool* fused_input_relu = nullptr;

    // With fused_input_relu: the ReLU layer's bias gradient, filled from the
    // input delta by the same pass when *fused_input_relu comes back true.
    const TensorView* input_bias_gradient = nullptr;
};

void linear_backward(const TensorView&, const TensorView&, const TensorView&,
                     const TensorView&, const TensorView&,
                     TensorView&, bool accumulate_input_delta = false,
                     const LinearBackwardOptions& options = {});

// output = input * embed_weight^T, the weights held [outputs, inputs]. A bias
// and a ReLU epilogue are those of linear_forward; INT8 weights take neither.
void linear_forward_transposed(const TensorView& input, const TensorView& embed_weight, TensorView& output,
                          const TensorView& weight_scale = {}, const TensorView& bias = {},
                          LinearEpilogue epilogue = LinearEpilogue::Default);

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
