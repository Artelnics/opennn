// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

// The GPU's own linear forward kernels: the fp32 one on CUTLASS's TF32 tiles,
// which linear_forward times against cuBLASLt; a ReLU layer with the
// one-output layer after it, which relu_head_forward times against the two
// layers in turn; and linear_forward_batched, attention's value, key and query
// projections in one strided-batched cuBLASLt launch with a bias epilogue.
// Each must agree with the host and decline, writing nothing, what it cannot
// load or walk.
//
// linear_forward from bf16 device views runs here too: the small-K kernel
// (small_k_linear_test.cpp covers its tiling through a Dense layer) with the
// fp32 bias a Dense layer never hands it, and the ReLU bitmask the layer's
// backward reads, which must match cuBLASLt's RELU_AUX layout, its other writer:
// the mask cases run the kernel at 28 features and cuBLASLt at 64.
//
// Last, the bias reduction Dense, Recurrent and the convolution share, which
// adds its row chunks by atomics and, in deterministic mode, stores them and
// adds them in order: two runs must then agree bit for bit.

#include "tests/common/pch.h"
#include "tests/common/device_test_helpers.h"
#include "tests/common/test_helpers.h"

#include "opennn/core/device_backend.h"
#include "opennn/core/tensor_operations.h"
#include "opennn/core/tensor_types.h"
#include "opennn/core/cuda/cutlass_linear.cuh"
#ifdef OPENNN_HAS_CUDA
#include <cstring>

#include "opennn/core/cuda/kernel_linear.cuh"
#include "opennn/core/cuda/kernel_tensor.cuh"
#endif

using namespace opennn;

#ifdef OPENNN_HAS_CUDA

using opennn_test::DeviceBlock;

namespace
{

float rounded(float value, Type type)
{
    return type == Type::BF16 ? bfloat16_to_float_host(float_to_bfloat16_host(value)) : value;
}

// Up to five elements of a rows x columns result where |got - expected| is
// above tolerance x max(1, |expected|).
template<typename Got, typename Expected>
void expect_close(Index rows, Index columns, float tolerance, const Got& got, const Expected& expected,
                  const string& what)
{
    Index failures = 0;
    for (Index row = 0; row < rows && failures < 5; ++row)
        for (Index column = 0; column < columns && failures < 5; ++column)
        {
            const float value = got(row, column), reference = expected(row, column);
            if (fabs(value - reference) <= tolerance * max(1.0f, fabs(reference))) continue;
            ++failures;
            ADD_FAILURE() << what << ", row " << row << ", column " << column << ": " << value
                          << " instead of " << reference;
        }
}

// The bias is held as bias_type, by default the type of the other operands.
struct HostLinear
{
    int rows, inputs, outputs;
    Type type, bias_type;
    vector<float> input, weights, bias;

    HostLinear(int new_rows, int new_inputs, int new_outputs, Type new_type, Type new_bias_type = Type::Auto)
        : rows(new_rows), inputs(new_inputs), outputs(new_outputs), type(new_type),
          bias_type(new_bias_type == Type::Auto ? new_type : new_bias_type),
          input(size_t(new_rows) * size_t(new_inputs)),
          weights(size_t(new_inputs) * size_t(new_outputs)),
          bias(size_t(new_outputs))
    {
        for (size_t i = 0; i < input.size(); ++i) input[i] = 0.01f * float((i * 7) % 101) - 0.5f;
        for (size_t i = 0; i < weights.size(); ++i)
            weights[i] = (0.0625f * float((i * 5) % 17) - 0.5f) / float(new_inputs) * 8.0f;
        for (size_t i = 0; i < bias.size(); ++i) bias[i] = 0.125f * float((i * 11) % 13) - 0.75f;
    }

    // From the operands as the device reads them.
    float expected(Index row, Index column, bool with_bias, bool relu) const
    {
        double sum = with_bias ? double(rounded(bias[size_t(column)], bias_type)) : 0.0;
        for (int feature = 0; feature < inputs; ++feature)
            sum += double(rounded(input[size_t(row) * size_t(inputs) + size_t(feature)], type))
                 * double(rounded(weights[size_t(feature) * size_t(outputs) + size_t(column)], type));
        return relu ? float(max(sum, 0.0)) : float(sum);
    }
};

// TF32 keeps 10 mantissa bits of each operand.
void check_linear(int rows, int inputs, int outputs)
{
    const HostLinear product(rows, inputs, outputs, Type::FP32);
    const DeviceBlock input(product.input), weights(product.weights), bias(product.bias);

    for (int variant = 0; variant < cutlass_linear_variant_count(); ++variant)
        for (const bool with_bias : {false, true})
            for (const bool relu : {false, true})
            {
                const DeviceBlock output(Index(rows) * outputs, Type::FP32, 7.0f);
                ASSERT_TRUE(cutlass_linear_forward(variant, rows, inputs, outputs, input.as<const float>(),
                                                   weights.as<const float>(),
                                                   with_bias ? bias.as<const float>() : nullptr,
                                                   output.as<float>(), relu, device::get_compute_stream()))
                    << "variant " << variant << " declined " << rows << "x" << inputs << "x" << outputs;

                const vector<float> got = output.download();
                expect_close(rows, outputs, 5.0e-3f,
                             [&](Index row, Index column) { return got[size_t(row * outputs + column)]; },
                             [&](Index row, Index column) { return product.expected(row, column, with_bias, relu); },
                             format("variant {}{}{}", variant, with_bias ? ", bias" : "", relu ? ", relu" : ""));
            }
}

// The ReLU head's partials, summed on the host, against relu(input x weights +
// bias) x head, the hidden values rounded as a stored layer would hold them.
// weights_transposed hands the kernels the weights as [hidden, inputs].
void check_relu_head(Type type, int rows, int inputs, int hidden, bool weights_transposed = false)
{
    const bool bf16 = type == Type::BF16;
    const HostLinear product(rows, inputs, hidden, type);
    vector<float> head(size_t(hidden), 0.0f);
    for (size_t i = 0; i < head.size(); ++i) head[i] = 0.125f * float((i * 3) % 11) - 0.6f;

    vector<float> stored_weights = product.weights;
    if (weights_transposed)
        for (int feature = 0; feature < inputs; ++feature)
            for (int unit = 0; unit < hidden; ++unit)
                stored_weights[size_t(unit) * size_t(inputs) + size_t(feature)] =
                    product.weights[size_t(feature) * size_t(hidden) + size_t(unit)];

    const DeviceBlock input(product.input, type), weights(stored_weights, type),
                      bias(product.bias, type), head_weights(head, type);
    const long long partial_floats = cutlass_relu_head_partial_floats(rows, hidden);
    const float tolerance = bf16 ? 1.6e-2f : 5.0e-3f;

    for (int variant = 0; variant < cutlass_relu_head_variant_count(bf16, weights_transposed); ++variant)
        for (const bool with_bias : {false, true})
        {
            const DeviceBlock partials(Index(partial_floats), Type::FP32, 7.0f);
            const ReluHeadPartials sums = cutlass_relu_head_forward(variant, bf16, weights_transposed, rows,
                                                                    inputs, hidden, input.data, weights.data,
                                                                    with_bias ? bias.data : nullptr,
                                                                    head_weights.data, partials.as<float>(),
                                                                    device::get_compute_stream());
            ASSERT_GT(sums.tiles, 0) << "variant " << variant << " declined " << rows << "x" << inputs << "x"
                                     << hidden;
            ASSERT_LT((long long)(sums.tiles - 1) * sums.tile_stride + (long long)(rows - 1) * sums.row_stride,
                      partial_floats);

            const vector<float> got = partials.download();
            Index failures = 0;
            for (int row = 0; row < rows && failures < 5; ++row)
            {
                double expected = 0.0, magnitude = 0.0;
                for (int unit = 0; unit < hidden; ++unit)
                {
                    const double term = double(rounded(product.expected(row, unit, with_bias, true), type))
                                      * double(rounded(head[size_t(unit)], type));
                    expected += term;
                    magnitude += fabs(term);
                }

                double sum = 0.0;
                for (int tile = 0; tile < sums.tiles; ++tile)
                    sum += got[size_t(row) * size_t(sums.row_stride) + size_t(tile) * size_t(sums.tile_stride)];
                if (fabs(sum - expected) <= tolerance * max(1.0, magnitude)) continue;
                ++failures;
                ADD_FAILURE() << (bf16 ? "bf16" : "fp32") << (weights_transposed ? " transposed" : "")
                              << " head variant " << variant
                              << (with_bias ? ", bias" : "") << ", row " << row << ": " << sum
                              << " instead of " << expected;
            }
        }
}

// Each operand sits `padding` elements past the end of the previous one, so
// the strides are not the operand sizes.
constexpr Index padding = 64;

struct BatchedOperands
{
    Index count, rows, features, outputs;
    Index weight_stride, bias_stride, output_stride;
    vector<float> input, weights, biases;

    BatchedOperands(Index new_count, Index new_rows, Index new_features, Index new_outputs, Type type)
        : count(new_count), rows(new_rows), features(new_features), outputs(new_outputs),
          weight_stride(new_features * new_outputs + padding),
          bias_stride(new_outputs + padding),
          output_stride(new_rows * new_outputs + padding),
          input(size_t(new_rows * new_features)),
          weights(size_t(new_count * weight_stride)),
          biases(size_t(new_count * bias_stride))
    {
        for (size_t i = 0; i < input.size(); ++i)
            input[i] = rounded(0.01f * float((i * 7) % 101) - 0.5f, type);
        for (size_t i = 0; i < weights.size(); ++i)
            weights[i] = rounded(0.0625f * float((i * 5) % 17) - 0.5f, type) / float(new_features) * 8.0f;
        for (size_t i = 0; i < biases.size(); ++i)
            biases[i] = rounded(0.125f * float((i * 11) % 13) - 0.75f, type);
    }

    float expected(Index map, Index row, Index column) const
    {
        double sum = biases[size_t(map * bias_stride + column)];
        for (Index feature = 0; feature < features; ++feature)
            sum += double(input[size_t(row * features + feature)])
                 * double(weights[size_t(map * weight_stride + feature * outputs + column)]);
        return float(sum);
    }
};

void check_batched(Type type, Index count, Index rows, Index features, Index outputs)
{
    const BatchedOperands operands(count, rows, features, outputs, type);

    const DeviceBlock input(operands.input, type);
    const DeviceBlock weights(operands.weights, type);
    const DeviceBlock biases(operands.biases, type);
    const DeviceBlock output(count * operands.output_stride, type, 7.0f);

    vector<TensorView> weight_views, bias_views, output_views;
    for (Index map = 0; map < count; ++map)
    {
        weight_views.push_back(weights.view({features, outputs}, map * operands.weight_stride));
        bias_views.push_back(biases.view({outputs}, map * operands.bias_stride));
        output_views.push_back(output.view({rows, outputs}, map * operands.output_stride));
    }

    const TensorView input_view = input.view({rows, features});
    ASSERT_TRUE(linear_forward_batched(input_view, weight_views, bias_views, output_views));
    const vector<float> tuned = output.download();

    // The cached plan must read the new bias pointer even when all strides match.
    const DeviceBlock new_biases(operands.biases, type);
    biases.view({biases.size()}).setZero();
    for (Index map = 0; map < count; ++map)
    {
        bias_views[size_t(map)] = new_biases.view({outputs}, map * operands.bias_stride);
        output_views[size_t(map)].setZero();
    }
    ASSERT_TRUE(linear_forward_batched(input_view, weight_views, bias_views, output_views));
    EXPECT_EQ(output.download(), tuned);

    // TF32 keeps 10 mantissa bits and bf16 stores 8.
    const float tolerance = type == Type::BF16 ? 1.0e-2f : 5.0e-3f;
    for (Index map = 0; map < count; ++map)
    {
        expect_close(rows, outputs, tolerance,
                     [&](Index row, Index column) { return tuned[size_t(map * operands.output_stride + row * outputs + column)]; },
                     [&](Index row, Index column) { return operands.expected(map, row, column); },
                     format("map {}", map));

        // The padding between outputs is not written.
        for (Index pad = 0; pad < padding; ++pad)
            EXPECT_EQ(tuned[size_t(map * operands.output_stride + rows * outputs + pad)], 7.0f);
    }
}

// linear_forward straight from device views: bf16 input, weights and output,
// with a bf16 bias as a Dense layer holds it under bf16 compute or an fp32
// one, which the kernel reads without the cast launch the cuBLASLt path needs.
// With ReluAuxBias, bit c % 8 of byte c / 8 of a row of the mask is set where
// the output is positive. A sum that lands on zero is a tie: cuBLASLt sets its
// bit, the kernel (like the unfused ReLU backward) does not, and either
// derivative is valid.
void check_direct_forward(int rows, int features, int outputs, Type bias_type, LinearEpilogue epilogue)
{
    constexpr float tolerance = 1.0e-2f;
    const HostLinear product(rows, features, outputs, Type::BF16, bias_type);

    const DeviceBlock input(product.input, Type::BF16);
    const DeviceBlock weights(product.weights, Type::BF16);
    const DeviceBlock bias(product.bias, bias_type);
    const DeviceBlock output(Index(rows) * outputs, Type::BF16, 0.0f);

    // A bitmask of rows x outputs / 8 bytes, allocated as bf16 pairs.
    const bool emits_mask = epilogue == LinearEpilogue::ReluAuxBias;
    const DeviceBlock mask(emits_mask ? Index(rows) * outputs / 16 : 1, Type::BF16, 0.0f);
    TensorView mask_view(mask.data, Shape{rows, outputs / 8}, Type::INT8, Device::CUDA);

    TensorView output_view = output.view({rows, outputs});
    linear_forward(input.view({rows, features}), weights.view({features, outputs}), bias.view({outputs}),
                   output_view, epilogue, emits_mask ? &mask_view : nullptr);

    const vector<float> measured = output.download();
    vector<uint8_t> bits(emits_mask ? size_t(rows) * size_t(outputs) / 8 : 0);
    if (emits_mask)
    {
        device::copy_async(bits.data(), mask.data, Index(bits.size()), device::CopyKind::DeviceToHost);
        device::synchronize();
    }

    const bool relu = epilogue == LinearEpilogue::ReluBias || emits_mask;
    const string shape = format("{}x{}x{}, {} bias", rows, features, outputs, bias_type == Type::BF16 ? "bf16" : "fp32");

    if (emits_mask)
    {
        Index mismatches = 0;
        Index set = 0;
        for (int row = 0; row < rows; ++row)
            for (int column = 0; column < outputs; ++column)
            {
                const uint8_t byte = bits[size_t(row) * size_t(outputs / 8) + size_t(column / 8)];
                const bool bit = (byte >> (column % 8)) & 1;
                const float value = measured[size_t(row) * size_t(outputs) + size_t(column)];
                set += bit;
                if (bit == (value > 0.0f)) continue;

                const float expected = product.expected(row, column, true, false);
                const bool tie = value == 0.0f && fabs(expected) < tolerance;
                if (!tie && mismatches++ < 5)
                    ADD_FAILURE() << "row " << row << ", column " << column << ": bit " << bit
                                  << ", output " << value << ", reference " << expected;
            }
        EXPECT_EQ(mismatches, 0) << shape;
        EXPECT_GT(set, 0);
        EXPECT_LT(set, Index(rows) * outputs);
    }

    expect_close(rows, outputs, tolerance,
                 [&](Index row, Index column) { return measured[size_t(row * outputs + column)]; },
                 [&](Index row, Index column) { return product.expected(row, column, true, relu); },
                 shape);
}

}

TEST(CutlassLinearTest, VariantsMatchHostProducts)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "CUDA device unavailable.";
    if (cutlass_linear_variant_count() == 0) GTEST_SKIP() << "Built without CUTLASS.";

    // Partial tiles in both directions, a narrow first layer and a wide one.
    check_linear(77, 64, 96);
    check_linear(9, 32, 1024);
    check_linear(300, 96, 264);
}

// Outputs, then inputs, that are not a multiple of four floats, an input one
// value past a 16-byte boundary, and a variant past the last.
TEST(CutlassLinearTest, DeclinesWhatItsAccessesCannotLoad)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "CUDA device unavailable.";
    if (cutlass_linear_variant_count() == 0) GTEST_SKIP() << "Built without CUTLASS.";

    const HostLinear product(16, 32, 32, Type::FP32);
    const DeviceBlock input(product.input), weights(product.weights);
    const DeviceBlock output(16 * 32, Type::FP32, 7.0f);
    const auto* const in = input.as<const float>();
    const auto* const w = weights.as<const float>();
    auto* const out = output.as<float>();
    const cudaStream_t stream = device::get_compute_stream();

    for (int variant = 0; variant < cutlass_linear_variant_count(); ++variant)
    {
        EXPECT_FALSE(cutlass_linear_forward(variant, 16, 32, 30, in, w, nullptr, out, false, stream));
        EXPECT_FALSE(cutlass_linear_forward(variant, 16, 30, 32, in, w, nullptr, out, false, stream));
        EXPECT_FALSE(cutlass_linear_forward(variant, 15, 32, 32, in + 1, w, nullptr, out, false, stream));
    }
    EXPECT_FALSE(cutlass_linear_forward(cutlass_linear_variant_count(), 16, 32, 32, in, w, nullptr, out,
                                        false, stream));

    for (const float value : output.download()) ASSERT_EQ(value, 7.0f);
}

TEST(CutlassReluHeadTest, VariantsMatchHostSums)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "CUDA device unavailable.";
    if (cutlass_relu_head_variant_count(true) == 0) GTEST_SKIP() << "Built without CUTLASS.";

    // Hopper's TF32 tiles read the weights transposed; no other variant does,
    // so elsewhere the transposed cases have nothing to run.
    EXPECT_EQ(cutlass_relu_head_variant_count(true, true), 0);
    if (cutlass_relu_head_variant_count(false, true) == 0)
        cout << "No transposed ReLU head variant on compute capability "
             << device::cuda_compute_capability() << "; those cases run on Hopper only.\n";

    // Partial row and unit blocks, a single block, and the benchmark's width.
    for (const bool transposed : {false, true})
        for (const Type type : {Type::FP32, Type::BF16})
        {
            if (transposed && type == Type::BF16) continue;
            check_relu_head(type, 77, 64, 264, transposed);
            check_relu_head(type, 9, 32, 128, transposed);
            check_relu_head(type, 300, 96, 1024, transposed);
        }
}

// Inputs that are not a multiple of the vector width, an input one value past
// a 16-byte boundary, a missing head and a variant past the last, with the
// weights in either layout: the bf16 transposed layout has no variant at all.
TEST(CutlassReluHeadTest, DeclinesWhatItsAccessesCannotLoad)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "CUDA device unavailable.";
    if (cutlass_relu_head_variant_count(true) == 0) GTEST_SKIP() << "Built without CUTLASS.";

    for (const bool transposed : {false, true})
        for (const Type type : {Type::FP32, Type::BF16})
        {
            const bool bf16 = type == Type::BF16;
            const int odd = bf16 ? 28 : 30;
            const int variants = cutlass_relu_head_variant_count(bf16, transposed);
            const HostLinear product(16, 32, 256, type);
            const DeviceBlock input(product.input, type), weights(product.weights, type),
                              head(product.bias, type);
            const DeviceBlock partials(16 * 2, Type::FP32, 7.0f);
            float* const sums = partials.as<float>();
            const cudaStream_t stream = device::get_compute_stream();

            for (int variant = 0; variant < variants; ++variant)
            {
                EXPECT_EQ(cutlass_relu_head_forward(variant, bf16, transposed, 16, odd, 256, input.data,
                                                    weights.data, nullptr, head.data, sums, stream).tiles, 0);
                EXPECT_EQ(cutlass_relu_head_forward(variant, bf16, transposed, 15, 32, 256, input.at(1),
                                                    weights.data, nullptr, head.data, sums, stream).tiles, 0);
                EXPECT_EQ(cutlass_relu_head_forward(variant, bf16, transposed, 16, 32, 256, input.data,
                                                    weights.data, nullptr, nullptr, sums, stream).tiles, 0);
            }
            EXPECT_EQ(cutlass_relu_head_forward(variants, bf16, transposed, 16, 32, 256, input.data,
                                                weights.data, nullptr, head.data, sums, stream).tiles, 0);

            for (const float value : partials.download()) ASSERT_EQ(value, 7.0f);
        }
}

TEST(BatchedLinearTest, ProjectionsMatchHostProducts)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "CUDA device unavailable.";

    check_batched(Type::FP32, 3, 260, 512, 512);
    check_batched(Type::BF16, 3, 260, 512, 512);
    check_batched(Type::FP32, 2, 77, 64, 96);
    check_batched(Type::BF16, 2, 77, 64, 96);
}

TEST(BatchedLinearTest, DeclinesWhatOneStrideCannotWalk)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "CUDA device unavailable.";

    constexpr Index rows = 32, features = 64, outputs = 64;
    const BatchedOperands operands(3, rows, features, outputs, Type::FP32);

    const DeviceBlock input(operands.input);
    const DeviceBlock weights(operands.weights);
    const DeviceBlock biases(operands.biases);
    const DeviceBlock bf16_biases(operands.biases, Type::BF16);
    const DeviceBlock output(3 * operands.output_stride, Type::FP32, 7.0f);

    const TensorView input_view = input.view({rows, features});
    const auto views = [&](const DeviceBlock& bias_block, Index last_weight_offset)
    {
        return std::array<vector<TensorView>, 3>{
            vector<TensorView>{weights.view({features, outputs}),
                               weights.view({features, outputs}, operands.weight_stride),
                               weights.view({features, outputs}, last_weight_offset)},
            vector<TensorView>{bias_block.view({outputs}),
                               bias_block.view({outputs}, operands.bias_stride),
                               bias_block.view({outputs}, 2 * operands.bias_stride)},
            vector<TensorView>{output.view({rows, outputs}),
                               output.view({rows, outputs}, operands.output_stride),
                               output.view({rows, outputs}, 2 * operands.output_stride)}};
    };

    // The third weights are not one stride past the second.
    const auto uneven = views(biases, 2 * operands.weight_stride - 4);
    EXPECT_FALSE(linear_forward_batched(input_view, uneven[0], uneven[1], uneven[2]));

    // A bias of another dtype than the output.
    const auto mixed = views(bf16_biases, 2 * operands.weight_stride);
    EXPECT_FALSE(linear_forward_batched(input_view, mixed[0], mixed[1], mixed[2]));

    // One map is not a batch.
    const auto single = views(biases, 2 * operands.weight_stride);
    EXPECT_FALSE(linear_forward_batched(input_view,
                                        span<const TensorView>(single[0].data(), 1),
                                        span<const TensorView>(single[1].data(), 1),
                                        span<const TensorView>(single[2].data(), 1)));

    for (const float value : output.download()) ASSERT_EQ(value, 7.0f);
}

// The small-K kernel with an fp32 bias and a bf16 one, and the ReLU mask from
// the kernel over a ragged last tile and from cuBLASLt's RELU_AUX epilogue at
// 64 features, whose layout the kernel's must match.
TEST(DeviceViewLinearTest, Bf16ForwardAndReluMaskMatchHost)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";

    struct Case { int rows, features, outputs; Type bias_type; LinearEpilogue epilogue; };
    const vector<Case> cases = {
        {1000, 28, 1024, Type::FP32, LinearEpilogue::ReluBias},
        {1000, 28, 1024, Type::FP32, LinearEpilogue::Bias},
        {1000, 28, 1024, Type::BF16, LinearEpilogue::ReluBias},
        {200, 32, 64, Type::BF16, LinearEpilogue::Bias},
        {1000, 28, 1024, Type::BF16, LinearEpilogue::ReluAuxBias},
        {1000, 28, 256, Type::FP32, LinearEpilogue::ReluAuxBias},
        {1000, 64, 1024, Type::BF16, LinearEpilogue::ReluAuxBias},
    };

    const bool masks = device::cuda_compute_capability() >= 80;
    if (!masks) cout << "The ReLU mask cases need compute capability 8.0 for bf16; skipped.\n";

    for (const Case& c : cases)
    {
        if (c.epilogue == LinearEpilogue::ReluAuxBias && !masks) continue;
        SCOPED_TRACE(format("{}x{}x{}, epilogue {}", c.rows, c.features, c.outputs, int(c.epilogue)));
        check_direct_forward(c.rows, c.features, c.outputs, c.bias_type, c.epilogue);
    }
}

// The bias reduction, plain and with the ReLU backward fused, over 6400 rows,
// many row chunks on any card, at 8 columns (16-byte loads), 18 (one value a
// load) and 264 (several column blocks), against a double sum of the values
// the device holds; with `bitwise`, three runs bit for bit. What went wrong,
// or nothing.
static string check_bias_reductions(const bool bitwise)
{
    constexpr Index rows = 6400;
    for (const Type type : {Type::FP32, Type::BF16})
    {
        if (type == Type::BF16 && device::cuda_compute_capability() < 80) continue;
        for (const Index features : {Index(8), Index(18), Index(264)})
            for (const bool relu : {false, true})
            {
                const string what = format("{} x {} {}{}", rows, features, type == Type::BF16 ? "bf16" : "fp32",
                                           relu ? " with ReLU" : "");
                vector<float> delta(size_t(rows * features)), output(delta.size());
                vector<double> expected(size_t(features), 0.0), magnitude(size_t(features), 0.0);
                for (size_t i = 0; i < delta.size(); ++i)
                {
                    delta[i] = float(sin(0.37 * double(i))) + 0.25f;
                    output[i] = float(cos(0.11 * double(i)));
                    const double value = relu && rounded(output[i], type) <= 0.0f ? 0.0 : rounded(delta[i], type);
                    expected[i % size_t(features)] += value;
                    magnitude[i % size_t(features)] += fabs(value);
                }

                const DeviceBlock device_output(output, type);
                const DeviceBlock bias_gradient(features, Type::FP32, 0.0f);
                vector<float> first;
                for (int run = 0; run < (bitwise ? 3 : 1); ++run)
                {
                    // The ReLU pass masks the delta in place, so every run has its own.
                    const DeviceBlock device_delta(delta, type);
                    TensorView delta_view = device_delta.view({rows, features});
                    if (relu)
                    {
                        if (!relu_backward_bias_gradient(device_output.view({rows, features}), delta_view,
                                                         bias_gradient.view({features})))
                            return what + ": the fused pass declined a CUDA delta.";
                    }
                    else
                    {
                        zero_floats_cuda(features, bias_gradient.as<float>());
                        visit_type<Type::FP32, Type::BF16>(type, [&]<typename T>()
                        {
                            bias_grad_sum_cuda<T>(rows, features, device_delta.as<T>(), bias_gradient.as<float>());
                        });
                    }

                    const vector<float> sums = bias_gradient.download();
                    for (Index feature = 0; feature < features; ++feature)
                    {
                        const double reference = expected[size_t(feature)];
                        if (fabs(sums[size_t(feature)] - reference) > 1.0e-5 * max(magnitude[size_t(feature)], 1.0))
                            return format("{}: column {} sums to {}, not {}.", what, feature, sums[size_t(feature)],
                                          reference);
                    }
                    if (run == 0) first = sums;
                    else if (memcmp(first.data(), sums.data(), first.size() * sizeof(float)) != 0)
                        return format("{}: run {} differs from run 0 in its bits.", what, run);
                }
            }
    }
    return {};
}

TEST(LinearBiasGradientTest, ChunkedReductionsMatchHostSums)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    EXPECT_EQ(check_bias_reductions(false), "");
}

TEST(LinearBiasGradientTest, UnalignedBf16DeltaFallsBackFromMaskToOutputs)
{
    if (!device::has_cuda_device() || device::cuda_compute_capability() < 80) GTEST_SKIP() << "BF16 unavailable.";

    // The mask and outputs deliberately disagree so we can tell which one was read.
    const DeviceBlock outputs(16, Type::BF16, 1.0f), bits(2, Type::INT8, 0.0f);
    const TensorView mask = bits.view({2, 1});
    for (const Index offset : {0, 1})
    {
        const DeviceBlock values(16 + offset, Type::BF16, 1.0f), db(8, Type::FP32, 99.0f);
        TensorView delta = values.view({2, 8}, offset);
        ASSERT_TRUE(relu_backward_bias_gradient(outputs.view({2, 8}), delta, db.view({8}), &mask));
        EXPECT_EQ(db.download(), vector<float>(8, offset ? 2.0f : 0.0f));
        EXPECT_EQ(values.download(), vector<float>(16 + offset, offset ? 1.0f : 0.0f));
    }
}

// Deterministic mode is read once per process, so its runs are a child's.
[[noreturn]] static void run_deterministic_bias_child()
{
    const opennn_test::ScopedEnvironmentVariable deterministic("OPENNN_DETERMINISTIC", "1");
    const string error = device::deterministic_algorithms() ? check_bias_reductions(true)
                                                            : "OPENNN_DETERMINISTIC=1 was not read.";
    if (!error.empty()) std::cerr << "deterministic bias reduction: " << error << '\n';
    std::exit(error.empty() ? EXIT_SUCCESS : EXIT_FAILURE);
}

TEST(LinearBiasGradientDeathTest, DeterministicRunsRepeatBitForBit)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(run_deterministic_bias_child(), ::testing::ExitedWithCode(EXIT_SUCCESS), "");
}

#endif
