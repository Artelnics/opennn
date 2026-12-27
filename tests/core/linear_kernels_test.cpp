// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

// The GPU's own linear forward kernels: the fp32 one on CUTLASS's TF32 tiles,
// which linear_forward times against cuBLASLt; a ReLU layer with the
// one-output layer after it, which relu_head_forward times against the two
// layers in turn; and linear_forward_batched, attention's value, key and query
// projections in one strided-batched cuBLASLt launch with a bias epilogue.
// Each must agree with the host and decline, writing nothing, what it cannot
// load or walk.

#include "tests/common/pch.h"

#include "opennn/core/device_backend.h"
#include "opennn/core/tensor_operations.h"
#include "opennn/core/tensor_types.h"
#include "opennn/core/cuda/cutlass_linear.cuh"

using namespace opennn;

#ifdef OPENNN_HAS_CUDA

namespace
{

float rounded(float value, Type type)
{
    return type == Type::BF16 ? bfloat16_to_float_host(float_to_bfloat16_host(value)) : value;
}

// One device allocation with an fp32 or bf16 copy of a host vector.
struct DeviceBlock
{
    void* data = nullptr;
    Index bytes = 0;
    Type type = Type::FP32;

    DeviceBlock(const vector<float>& host, Type new_type) : type(new_type)
    {
        bytes = Index(host.size()) * Index(type_bytes(type));
        data = device::allocate(Device::CUDA, bytes);

        if (type == Type::BF16)
        {
            vector<uint16_t> staged(host.size());
            for (size_t i = 0; i < host.size(); ++i) staged[i] = float_to_bfloat16_host(host[i]);
            device::copy_async(data, staged.data(), bytes, device::CopyKind::HostToDevice);
        }
        else
            device::copy_async(data, host.data(), bytes, device::CopyKind::HostToDevice);

        device::synchronize();
    }

    ~DeviceBlock() { device::deallocate(Device::CUDA, data, bytes); }

    DeviceBlock(const DeviceBlock&) = delete;
    DeviceBlock& operator=(const DeviceBlock&) = delete;

    void* at(Index offset) const
    {
        return static_cast<uint8_t*>(data) + offset * Index(type_bytes(type));
    }

    TensorView view(Index offset, const Shape& shape) const
    {
        return TensorView(at(offset), shape, type, Device::CUDA);
    }

    vector<float> download() const
    {
        vector<float> host(size_t(bytes / Index(type_bytes(type))), 0.0f);
        copy_device_to_host_float(data, type, Index(host.size()), host.data(),
                                  device::get_compute_stream());
        device::synchronize(device::get_compute_stream());
        return host;
    }
};

struct HostLinear
{
    int rows, inputs, outputs;
    Type type;
    vector<float> input, weights, bias;

    HostLinear(int new_rows, int new_inputs, int new_outputs, Type new_type)
        : rows(new_rows), inputs(new_inputs), outputs(new_outputs), type(new_type),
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
    float expected(int row, int column, bool with_bias, bool relu) const
    {
        double sum = with_bias ? double(rounded(bias[size_t(column)], type)) : 0.0;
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
    const DeviceBlock input(product.input, Type::FP32), weights(product.weights, Type::FP32),
                      bias(product.bias, Type::FP32);

    for (int variant = 0; variant < cutlass_linear_variant_count(); ++variant)
        for (const bool with_bias : {false, true})
            for (const bool relu : {false, true})
            {
                const DeviceBlock output(vector<float>(size_t(rows) * size_t(outputs), 7.0f), Type::FP32);
                ASSERT_TRUE(cutlass_linear_forward(variant, rows, inputs, outputs,
                                                   static_cast<const float*>(input.data),
                                                   static_cast<const float*>(weights.data),
                                                   with_bias ? static_cast<const float*>(bias.data) : nullptr,
                                                   static_cast<float*>(output.data), relu,
                                                   device::get_compute_stream()))
                    << "variant " << variant << " declined " << rows << "x" << inputs << "x" << outputs;

                const vector<float> got = output.download();
                Index failures = 0;
                for (int row = 0; row < rows && failures < 5; ++row)
                    for (int column = 0; column < outputs && failures < 5; ++column)
                    {
                        const float expected = product.expected(row, column, with_bias, relu);
                        const float value = got[size_t(row) * size_t(outputs) + size_t(column)];
                        if (fabs(value - expected) <= 5.0e-3f * max(1.0f, fabs(expected))) continue;
                        ++failures;
                        ADD_FAILURE() << "variant " << variant << (with_bias ? ", bias" : "")
                                      << (relu ? ", relu" : "") << ", row " << row << ", column "
                                      << column << ": " << value << " instead of " << expected;
                    }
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
            const DeviceBlock partials(vector<float>(size_t(partial_floats), 7.0f), Type::FP32);
            const ReluHeadPartials sums = cutlass_relu_head_forward(variant, bf16, weights_transposed, rows,
                                                                    inputs, hidden, input.data, weights.data,
                                                                    with_bias ? bias.data : nullptr,
                                                                    head_weights.data,
                                                                    static_cast<float*>(partials.data),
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
    const DeviceBlock output(vector<float>(size_t(count * operands.output_stride), 7.0f), type);

    vector<TensorView> weight_views, bias_views, output_views;
    for (Index map = 0; map < count; ++map)
    {
        weight_views.push_back(weights.view(map * operands.weight_stride, {features, outputs}));
        bias_views.push_back(biases.view(map * operands.bias_stride, {outputs}));
        output_views.push_back(output.view(map * operands.output_stride, {rows, outputs}));
    }

    const TensorView input_view = input.view(0, {rows, features});
    ASSERT_TRUE(linear_forward_batched(input_view, weight_views, bias_views, output_views));
    const vector<float> tuned = output.download();

    ASSERT_TRUE(linear_forward_batched(input_view, weight_views, bias_views, output_views));
    EXPECT_EQ(output.download(), tuned);

    // TF32 keeps 10 mantissa bits and bf16 stores 8.
    const float tolerance = type == Type::BF16 ? 1.0e-2f : 5.0e-3f;
    Index failures = 0;
    for (Index map = 0; map < count && failures < 5; ++map)
    {
        for (Index row = 0; row < rows && failures < 5; ++row)
            for (Index column = 0; column < outputs; ++column)
            {
                const float expected = operands.expected(map, row, column);
                const float got = tuned[size_t(map * operands.output_stride + row * outputs + column)];
                if (fabs(got - expected) <= tolerance * max(1.0f, fabs(expected))) continue;
                ++failures;
                ADD_FAILURE() << "map " << map << ", row " << row << ", column " << column
                              << ": " << got << " instead of " << expected;
                break;
            }

        // The padding between outputs is not written.
        for (Index pad = 0; pad < padding; ++pad)
            EXPECT_EQ(tuned[size_t(map * operands.output_stride + rows * outputs + pad)], 7.0f);
    }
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
    const DeviceBlock input(product.input, Type::FP32), weights(product.weights, Type::FP32);
    const DeviceBlock output(vector<float>(16 * 32, 7.0f), Type::FP32);
    const auto* const in = static_cast<const float*>(input.data);
    const auto* const w = static_cast<const float*>(weights.data);
    auto* const out = static_cast<float*>(output.data);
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

    // Partial row and unit blocks, a single block, and the benchmark's width.
    for (const Type type : {Type::FP32, Type::BF16})
    {
        check_relu_head(type, 77, 64, 264);
        check_relu_head(type, 9, 32, 128);
        check_relu_head(type, 300, 96, 1024);
    }

    // Hopper's TF32 tiles read the weights transposed; no other variant does.
    EXPECT_EQ(cutlass_relu_head_variant_count(true, true), 0);
    check_relu_head(Type::FP32, 77, 64, 264, true);
    check_relu_head(Type::FP32, 9, 32, 128, true);
    check_relu_head(Type::FP32, 300, 96, 1024, true);
}

TEST(CutlassReluHeadTest, DeclinesWhatItsAccessesCannotLoad)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "CUDA device unavailable.";
    if (cutlass_relu_head_variant_count(true) == 0) GTEST_SKIP() << "Built without CUTLASS.";

    for (const Type type : {Type::FP32, Type::BF16})
    {
        const bool bf16 = type == Type::BF16;
        const int odd = bf16 ? 28 : 30;
        const HostLinear product(16, 32, 256, type);
        const DeviceBlock input(product.input, type), weights(product.weights, type),
                          head(product.bias, type);
        const DeviceBlock partials(vector<float>(16 * 2, 7.0f), Type::FP32);
        float* const sums = static_cast<float*>(partials.data);
        const cudaStream_t stream = device::get_compute_stream();

        for (int variant = 0; variant < cutlass_relu_head_variant_count(bf16); ++variant)
        {
            EXPECT_EQ(cutlass_relu_head_forward(variant, bf16, false, 16, odd, 256, input.data, weights.data,
                                                nullptr, head.data, sums, stream).tiles, 0);
            EXPECT_EQ(cutlass_relu_head_forward(variant, bf16, false, 15, 32, 256, input.at(1), weights.data,
                                                nullptr, head.data, sums, stream).tiles, 0);
            EXPECT_EQ(cutlass_relu_head_forward(variant, bf16, false, 16, 32, 256, input.data, weights.data,
                                                nullptr, nullptr, sums, stream).tiles, 0);
        }
        EXPECT_EQ(cutlass_relu_head_forward(cutlass_relu_head_variant_count(bf16), bf16, false, 16, 32, 256,
                                            input.data, weights.data, nullptr, head.data, sums, stream).tiles, 0);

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

    const DeviceBlock input(operands.input, Type::FP32);
    const DeviceBlock weights(operands.weights, Type::FP32);
    const DeviceBlock biases(operands.biases, Type::FP32);
    const DeviceBlock bf16_biases(operands.biases, Type::BF16);
    const DeviceBlock output(vector<float>(size_t(3 * operands.output_stride), 7.0f), Type::FP32);

    const TensorView input_view = input.view(0, {rows, features});
    const auto views = [&](const DeviceBlock& bias_block, Index last_weight_offset)
    {
        return std::array<vector<TensorView>, 3>{
            vector<TensorView>{weights.view(0, {features, outputs}),
                               weights.view(operands.weight_stride, {features, outputs}),
                               weights.view(last_weight_offset, {features, outputs})},
            vector<TensorView>{bias_block.view(0, {outputs}),
                               bias_block.view(operands.bias_stride, {outputs}),
                               bias_block.view(2 * operands.bias_stride, {outputs})},
            vector<TensorView>{output.view(0, {rows, outputs}),
                               output.view(operands.output_stride, {rows, outputs}),
                               output.view(2 * operands.output_stride, {rows, outputs})}};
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

#endif
