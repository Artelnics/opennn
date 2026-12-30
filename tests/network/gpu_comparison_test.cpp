// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"
#include "tests/common/numerical_derivatives.h"
#include "tests/common/test_helpers.h"
#include "tests/common/device_test_helpers.h"

#include <barrier>
#include <chrono>
#include <future>
#include <utility>

#ifdef OPENNN_HAS_CUDA

#include "opennn/core/configuration.h"
#include "opennn/core/profiler.h"
#include "opennn/core/tensor_types.h"
#include "opennn/dataset/dataset.h"
#include "opennn/dataset/tabular_dataset.h"
#include "opennn/dataset/text_dataset.h"
#include "opennn/network/layers/cudnn_rnn.h"
#include "opennn/network/layers/convolution_kernel.h"
#include "opennn/network/layers/convolutional_layer.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/network/layers/embedding_layer.h"
#include "opennn/network/layers/flatten_layer.h"
#include "opennn/network/layers/linear_projection.h"
#include "opennn/network/layers/lstm_layer.h"
#include "opennn/network/layers/multihead_attention_layer.h"
#include "opennn/network/layers/normalization_layer_3d.h"
#include "opennn/network/layers/pooling_layer_3d.h"
#include "opennn/network/layers/recurrent_layer.h"
#include "opennn/network/network.h"
#include "opennn/models/models.h"
#include "opennn/training/loss.h"
#include "opennn/training/training.h"
#include "opennn/training/adam.h"
#include "opennn/network/forward_propagation.h"
#include "opennn/network/back_propagation.h"
#include "opennn/dataset/batch.h"
#include "opennn/core/device_backend.h"
#include "opennn/core/tensor_operations.h"
#include "opennn/core/cuda/cutlass_conv.cuh"
#include "opennn/core/cuda/flash_attention.cuh"
#include "opennn/core/cuda/kernel_prelude.cuh"
#include "opennn/core/cuda/kernel_normalization.cuh"
#include "opennn/core/cuda/kernel_tensor.cuh"
#include "opennn/network/layers/kernel_scaling.cuh"
#include "opennn/core/random_utilities.h"
#include "opennn/network/layers/layer_registry.h"

using namespace opennn;
using opennn_test::DeviceBlock;

namespace
{

VectorR read_host_parameters(const Network& network)
{
    return network.get_parameters_map();
}

float relative_difference(const VectorR& reference, const VectorR& other)
{
    const float max_abs_diff = (reference - other).array().abs().maxCoeff();
    const float scale = max(1.0f, reference.array().abs().maxCoeff());
    return max_abs_diff / scale;
}

float relative_difference(const MatrixR& reference, const MatrixR& other)
{
    const float max_abs_diff = (reference - other).array().abs().maxCoeff();
    const float scale = max(1.0f, reference.array().abs().maxCoeff());
    return max_abs_diff / scale;
}

template<typename Tensor, typename BuildNetwork>
void expect_concurrent_gpu_outputs(const Tensor& first_inputs,
                                   const Tensor& second_inputs,
                                   BuildNetwork&& build_network,
                                   float tolerance = 1.0e-3f)
{
    Configuration::instance().set(Device::CPU, Type::FP32);
    Network cpu_network;
    build_network(cpu_network);
    cpu_network.set_parameters_random();
    const VectorR parameters = read_host_parameters(cpu_network);
    const MatrixR first_reference = cpu_network.calculate_outputs(first_inputs);
    const MatrixR second_reference = cpu_network.calculate_outputs(second_inputs);

    Configuration::instance().set(Device::CUDA, Type::FP32);
    Network gpu_network;
    build_network(gpu_network);
    if (parameters.size() > 0)
        gpu_network.set_parameters(parameters);
    gpu_network.copy_parameters_device();

    barrier start(2);
    const auto calculate = [&](const Tensor& inputs)
    {
        start.arrive_and_wait();
        return gpu_network.calculate_outputs(inputs);
    };

    future<MatrixR> first = async(launch::async, calculate, cref(first_inputs));
    future<MatrixR> second = async(launch::async, calculate, cref(second_inputs));

    const MatrixR first_outputs = first.get();
    const MatrixR second_outputs = second.get();

    EXPECT_LT(relative_difference(first_reference, first_outputs), tolerance);
    EXPECT_LT(relative_difference(second_reference, second_outputs), tolerance);
}

class ExactInputProbe final : public Layer
{
public:
    ExactInputProbe()
        : Layer(LayerType::Activation, Trainability::Frozen)
    {
        input_shape = {1};
    }

    bool accepts_input_rank(Index rank) const override { return rank == 1; }
    bool allows_bf16_input_cast(size_t) const noexcept override
    {
        ++cast_checks;
        return false;
    }
    Shape get_output_shape() const override { return input_shape; }
    vector<TensorSpec> get_forward_specs(Index) const override { return {}; }

    void forward_propagate(ForwardPropagation& propagation, size_t layer, ForwardPropagationMode) override
    {
        called = true;
        observed_input = propagation.inputs[layer].front();
    }

    mutable int cast_checks = 0;
    bool called = false;
    TensorView observed_input;
};

}

// Every value of a device tensor as fp32, once the device has finished.
static vector<float> to_host(const TensorView& view)
{
    vector<float> host(size_t(view.size()));
    device::synchronize();
    copy_device_to_host_float(view.get_data(), view.get_type(), view.size(), host.data(),
                              device::get_compute_stream());
    return host;
}

// Dense layers of the given widths, `hidden` on all but the last, compiled.
static void add_dense_layers(Network& network, const vector<Index>& widths, const string& last,
                             const string& hidden = "ReLU")
{
    for (size_t i = 0; i + 1 < widths.size(); ++i)
        network.add_layer(make_unique<opennn::Dense>(Shape{widths[i]}, Shape{widths[i + 1]},
                                                     i + 2 == widths.size() ? last : hidden));
    network.compile();
}

// How far the MSE gradient on gpu_type is from the CPU's, relative to the
// latter, for Dense layers of the given widths with an identity output, on
// random data. inspect sees the GPU network before its gradient is taken.
static float dense_gradient_difference(Index samples, const vector<Index>& widths, Type gpu_type,
                                       const string& hidden = "ReLU",
                                       const function<void(Network&)>& inspect = {})
{
    Configuration::instance().set(Device::CPU, Type::FP32);
    TabularDataset dataset(samples, {widths.front()}, {widths.back()});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    Network cpu_network;
    add_dense_layers(cpu_network, widths, "Identity", hidden);
    cpu_network.set_parameters_random();
    const VectorR parameters = read_host_parameters(cpu_network);

    Loss cpu_loss(&cpu_network, &dataset);
    const VectorR cpu_gradient = calculate_gradient(cpu_loss);

    Configuration::instance().set(Device::CUDA, gpu_type);
    Network gpu_network;
    add_dense_layers(gpu_network, widths, "Identity", hidden);
    gpu_network.set_parameters(parameters);
    if (inspect) inspect(gpu_network);
    if (::testing::Test::HasFatalFailure()) return numeric_limits<float>::infinity();

    Loss gpu_loss(&gpu_network, &dataset);
    const VectorR gpu_gradient = calculate_gradient(gpu_loss);

    return cpu_gradient.size() == gpu_gradient.size() ? relative_difference(cpu_gradient, gpu_gradient)
                                                      : numeric_limits<float>::infinity();
}

// Pixel values, each image brighter than the one before: the scaling layer
// divides by 255, and the global average pooling makes images of identically
// distributed pixels all look alike to the classifier.
static Tensor4 brightening_images(Index samples, const Shape& image_shape)
{
    Tensor4 images(samples, image_shape[0], image_shape[1], image_shape[2]);
    const Index pixels = images.size() / samples;
    for (Index sample = 0; sample < samples; ++sample)
        set_random_uniform(VectorMap(images.data() + sample * pixels, pixels),
                           0.0f, 255.0f * float(sample + 1) / float(samples));
    return images;
}

// Running means in [-0.1, 0.1] and variances in [0.5, 1.5]: away from their
// initial zero and one, so that a fold has a scale and a shift to carry, but
// not so far that the ReLUs zero every activation and hide any error in it.
// Each batch normalization keeps its means, then its variances.
static VectorR random_batch_norm_states(const Network& network)
{
    VectorR states = VectorR::Zero(network.get_states_buffer_size());
    Index offset = 0;
    for (const auto& layer : network.get_layers())
    {
        const vector<TensorSpec> specs = layer->get_state_specs();
        for (size_t i = 0; i < specs.size(); ++i)
        {
            const Index size = specs[i].shape.size();
            set_random_uniform(VectorMap(states.data() + offset, size),
                               i % 2 == 0 ? -0.1f : 0.5f, i % 2 == 0 ? 0.1f : 1.5f);
            offset += get_aligned_size(size);
        }
    }
    return states;
}

// act(scale[k] * conv(input, weights) + shift[k] (+ residual)) in double, on
// NHWC activations and KRSC weights, each operand as the device holds it.
static vector<double> convolution_reference(const CutlassConvolutionShape& d,
                                            const vector<float>& input, const vector<float>& weights,
                                            const vector<float>& scale, const vector<float>& shift,
                                            const vector<float>* residual, bool relu,
                                            Type held = Type::FP32)
{
    const auto operand = [held](float value) {
        return double(held == Type::BF16 ? bfloat16_to_float_host(float_to_bfloat16_host(value)) : value);
    };

    vector<double> reference(size_t(d.batch) * d.output_height * d.output_width * d.kernels);
    for (int n = 0; n < d.batch; ++n)
        for (int p = 0; p < d.output_height; ++p)
            for (int q = 0; q < d.output_width; ++q)
                for (int k = 0; k < d.kernels; ++k)
                {
                    double sum = 0.0;
                    for (int r = 0; r < d.kernel_height; ++r)
                        for (int s = 0; s < d.kernel_width; ++s)
                        {
                            const int h = p * d.row_stride - d.padding_height + r;
                            const int w = q * d.column_stride - d.padding_width + s;
                            if (h < 0 || h >= d.height || w < 0 || w >= d.width) continue;
                            for (int c = 0; c < d.channels; ++c)
                                sum += operand(input[((size_t(n) * d.height + h) * d.width + w) * d.channels + c])
                                     * operand(weights[((size_t(k) * d.kernel_height + r) * d.kernel_width + s) * d.channels + c]);
                        }
                    const size_t index = ((size_t(n) * d.output_height + p) * d.output_width + q) * d.kernels + k;
                    double value = double(scale[size_t(k)]) * sum + double(shift[size_t(k)]);
                    if (residual) value += double((*residual)[size_t(index)]);
                    reference[index] = relu ? max(value, 0.0) : value;
                }
    return reference;
}

// The largest difference from the reference as a fraction of its largest
// magnitude; infinite when an output was left unwritten, as its NaN poison.
static double relative_error(const vector<float>& observed, const vector<double>& reference)
{
    double worst = 0.0, largest = 0.0;
    for (size_t i = 0; i < reference.size(); ++i)
    {
        if (!isfinite(observed[i])) return numeric_limits<double>::infinity();
        worst = max(worst, abs(double(observed[i]) - reference[i]));
        largest = max(largest, abs(reference[i]));
    }
    return worst / largest;
}

class GpuComparison : public ::testing::Test
{
};

TEST_F(GpuComparison, LayerContractPreservesExactExternalInput)
{
    Configuration::instance().set(Device::CUDA, Type::BF16);

    auto probe = make_unique<ExactInputProbe>();
    ExactInputProbe* const probe_ptr = probe.get();

    Network network;
    network.add_layer(std::move(probe));
    network.add_layer(make_unique<Flatten>(Shape{1}), {-1});
    network.add_layer(make_unique<Flatten>(Shape{1}), {-3});
    network.compile();
    ASSERT_EQ(probe_ptr->cast_checks, 1);

    Tensor2 input(1, 1);
    input(0, 0) = 257.0f; // BF16 rounds this identifier to 256.

    const TensorView view(input.data(), {1, 1});
    const vector<TensorView> inputs{view, {}, view}; // The middle input is unused.
    const auto check_inputs = [&](Network& model)
    {
        ForwardPropagation propagation(1, &model, ForwardPropagationMode::Inference);
        model.forward_propagate(inputs, propagation, ForwardPropagationMode::Inference);
        ASSERT_TRUE(probe_ptr->called);
        ASSERT_EQ(probe_ptr->observed_input.get_device(), Device::CUDA);
        EXPECT_EQ(probe_ptr->observed_input.get_type(), Type::FP32);
        EXPECT_EQ(propagation.inputs[1][0].get_data(), probe_ptr->observed_input.get_data());
        EXPECT_EQ(to_host(probe_ptr->observed_input), vector<float>{257.0f});
        EXPECT_EQ(propagation.inputs[2][0].get_type(), Type::BF16);
        EXPECT_EQ(to_host(propagation.inputs[2][0]), vector<float>{256.0f});
    };
    check_inputs(network);
    check_inputs(network);
    Network moved;
    moved.steal_from(network);
    check_inputs(moved);
    EXPECT_EQ(probe_ptr->cast_checks, 1);

    // Recompiling with an exact reader of the third input must preserve it too.
    moved.add_layer(make_unique<ExactInputProbe>(), {-3});
    moved.compile();
    EXPECT_EQ(probe_ptr->cast_checks, 2);
    ForwardPropagation propagation(1, &moved, ForwardPropagationMode::Inference);
    moved.forward_propagate(inputs, propagation, ForwardPropagationMode::Inference);
    EXPECT_EQ(propagation.inputs[2][0].get_type(), Type::FP32);
    EXPECT_EQ(to_host(propagation.inputs[2][0]), vector<float>{257.0f});
}

TEST_F(GpuComparison, ApproximationForward)
{
    const Index samples_number = 5;
    const Index inputs_number = 4;
    const Index outputs_number = 3;

    MatrixR inputs(samples_number, inputs_number);
    inputs.setRandom();

    Configuration::instance().set(Device::CPU, Type::FP32);
    ApproximationNetwork cpu_network({inputs_number}, {6, 5}, {outputs_number});
    cpu_network.set_parameters_random();
    const VectorR parameters = read_host_parameters(cpu_network);
    const MatrixR cpu_outputs = cpu_network.calculate_outputs(inputs);

    Configuration::instance().set(Device::CUDA, Type::FP32);
    ApproximationNetwork gpu_network({inputs_number}, {6, 5}, {outputs_number});
    gpu_network.set_parameters(parameters);
    const MatrixR gpu_outputs = gpu_network.calculate_outputs(inputs);

    ASSERT_EQ(cpu_outputs.rows(), gpu_outputs.rows());
    ASSERT_EQ(cpu_outputs.cols(), gpu_outputs.cols());
    EXPECT_LT(relative_difference(cpu_outputs, gpu_outputs), 1.0e-3f);
}

TEST_F(GpuComparison, ApproximationGradient)
{
    const Index samples_number = 6;
    const Index inputs_number = 4;
    const Index outputs_number = 2;

    Configuration::instance().set(Device::CPU, Type::FP32);
    TabularDataset dataset(samples_number, {inputs_number}, {outputs_number});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    ApproximationNetwork cpu_network({inputs_number}, {6, 5}, {outputs_number});
    cpu_network.set_parameters_random();
    const VectorR parameters = read_host_parameters(cpu_network);

    Loss cpu_loss(&cpu_network, &dataset);
    const VectorR cpu_gradient = calculate_gradient(cpu_loss);

    Configuration::instance().set(Device::CUDA, Type::FP32);
    ApproximationNetwork gpu_network({inputs_number}, {6, 5}, {outputs_number});
    gpu_network.set_parameters(parameters);

    Loss gpu_loss(&gpu_network, &dataset);
    const VectorR gpu_gradient = calculate_gradient(gpu_loss);

    ASSERT_EQ(cpu_gradient.size(), gpu_gradient.size());
    EXPECT_LT(relative_difference(cpu_gradient, gpu_gradient), 1.0e-3f);
}

TEST_F(GpuComparison, DenseGeluTanhFusedForward)
{
    const Index samples_number = 5;
    const Index inputs_number = 4;
    const Index hidden_number = 16;
    const Index outputs_number = 3;

    MatrixR inputs(samples_number, inputs_number);
    inputs.setRandom();

    Configuration::instance().set(Device::CPU, Type::FP32);
    Network cpu_network;
    add_dense_layers(cpu_network, {inputs_number, hidden_number, outputs_number}, "Identity", "GELUTanh");
    cpu_network.set_parameters_random();
    const VectorR parameters = read_host_parameters(cpu_network);
    const MatrixR cpu_outputs = cpu_network.calculate_outputs(inputs);

    Configuration::instance().set(Device::CUDA, Type::FP32);
    Network gpu_network;
    add_dense_layers(gpu_network, {inputs_number, hidden_number, outputs_number}, "Identity", "GELUTanh");
    gpu_network.set_parameters(parameters);
    const MatrixR gpu_outputs = gpu_network.calculate_outputs(inputs);

    ASSERT_EQ(cpu_outputs.rows(), gpu_outputs.rows());
    ASSERT_EQ(cpu_outputs.cols(), gpu_outputs.cols());
    EXPECT_LT(relative_difference(cpu_outputs, gpu_outputs), 1.0e-3f);
}

TEST_F(GpuComparison, DenseGeluTanhFusedGradient)
{
    EXPECT_LT(dense_gradient_difference(6, {4, 16, 2}, Type::FP32, "GELUTanh"), 1.0e-3f);

    // This shape also fits the BF16 small-K kernel, which cannot save the GELU input.
    if (device::cuda_compute_capability() >= 80)
        EXPECT_LT(dense_gradient_difference(64, {28, 256, 2}, Type::BF16, "GELUTanh"), 2.0e-2f);
}

// Each ReLU layer reduces its own bias gradient: the first in the pass that
// applies its derivative, the second inside the one-output head's backward
// kernel. Both reductions against the CPU.
TEST_F(GpuComparison, DenseFusedBiasReductionGradient)
{
    const auto output_absorbs_relu = [](Network& network)
    {
        const auto* output_layer = dynamic_cast<const opennn::Dense*>(network.get_layers()[2].get());
        ASSERT_NE(output_layer, nullptr);
        EXPECT_TRUE(output_layer->single_output_relu_fusion_wired());
    };

    EXPECT_LT(dense_gradient_difference(37, {4, 128, 128, 1}, Type::FP32, "ReLU", output_absorbs_relu), 1.0e-3f);
}

// A first layer over 28 features, rows that are not 16-byte multiples, and a
// long batch: its BF16 weight gradient may run split along the rows, the
// slices' FP32 products added in order. Whichever form the timing keeps, the
// gradient matches the CPU's.
TEST_F(GpuComparison, NarrowInputBf16WeightGradientMatchesCpu)
{
    if (device::cuda_compute_capability() < 80)
        GTEST_SKIP() << "BF16 training needs compute capability 8.0.";

    EXPECT_LT(dense_gradient_difference(4096, {28, 256, 1}, Type::BF16), 2.0e-2f);
}

// The same narrow first layer feeding a second ReLU layer: the small-K kernel
// also writes the first layer's ReLU bitmask, and its backward reads the bits
// instead of its output. The mask agrees with the output and the gradient
// with the CPU's.
TEST_F(GpuComparison, NarrowInputBf16ReluMaskMatchesCpu)
{
    if (device::cuda_compute_capability() < 80)
        GTEST_SKIP() << "BF16 training needs compute capability 8.0.";

    const Index samples_number = 1000;
    const Index inputs_number = 28;
    const Index hidden_number = 256;

    const auto mask_matches_output = [&](Network& gpu_network)
    {
        MatrixR inputs(samples_number, inputs_number);
        inputs.setRandom();
        ForwardPropagation forward(samples_number, &gpu_network);
        gpu_network.forward_propagate({TensorView(inputs.data(), {samples_number, inputs_number})},
                                      forward, ForwardPropagationMode::Training);
        ASSERT_EQ(forward.relu_backward_by_layer[0], opennn::ReluBackward::OwnMask);

        const auto mask = ranges::find_if(forward.slots[0],
            [](const TensorView& slot) { return slot.is_int8() && !slot.empty(); });
        ASSERT_NE(mask, forward.slots[0].end());
        const TensorView& hidden = forward.slots[0].back();
        ASSERT_EQ(hidden.size(), samples_number * hidden_number);

        const vector<float> hidden_host = to_host(hidden);
        vector<uint8_t> bits(static_cast<size_t>(mask->size()));
        device::copy_async(bits.data(), mask->get_data(), Index(bits.size()), device::CopyKind::DeviceToHost);
        device::synchronize(device::get_compute_stream());

        Index mismatches = 0;
        for (Index row = 0; row < samples_number; ++row)
            for (Index feature = 0; feature < hidden_number; ++feature)
            {
                const uint8_t byte = bits[static_cast<size_t>(row * (hidden_number / 8) + feature / 8)];
                mismatches += bool((byte >> (feature % 8)) & 1)
                              != (hidden_host[static_cast<size_t>(row * hidden_number + feature)] > 0.0f);
            }
        EXPECT_EQ(mismatches, 0);
    };

    EXPECT_LT(dense_gradient_difference(samples_number, {inputs_number, hidden_number, hidden_number, 1},
                                        Type::BF16, "ReLU", mask_matches_output),
              2.0e-2f);
}

// Inference with weights held transposed: a layer that asks for it, with its
// bias and ReLU, and in fp32 every layer where the device prefers that layout
// (fp32_inference_weights_transposed), the ReLU layer before the one-output
// layer included when the fused kernel reads it. The outputs match the CPU's.
TEST_F(GpuComparison, TransposedInferenceWeightsMatchCpu)
{
    const Index samples_number = 300;
    const Index inputs_number = 32;
    const Index hidden_number = 128;

    const auto build = [&](Network& network)
    {
        add_dense_layers(network, {inputs_number, hidden_number, hidden_number, 1}, "Sigmoid");
        static_cast<opennn::Dense*>(network.get_layer(0).get())->set_transposed_inference(true);
    };

    const auto transposed = [](Network& network, Index layer)
    {
        const auto& dense = dynamic_cast<const opennn::Dense&>(*network.get_layer(layer));
        return dense.get_projection().transposed_inference_active;
    };

    MatrixR inputs(samples_number, inputs_number);
    inputs.setRandom();

    Network cpu_network;
    build(cpu_network);
    cpu_network.set_parameters_random();
    const VectorR parameters = read_host_parameters(cpu_network);
    const MatrixR expected = cpu_network.calculate_outputs(inputs);

    vector<Type> types = {Type::FP32};
    if (device::cuda_compute_capability() >= 80) types.push_back(Type::BF16);

    for (const Type type : types)
    {
        SCOPED_TRACE(type == Type::BF16 ? "bf16" : "fp32");
        Configuration::instance().set(Device::CUDA, type);
        Network network;
        build(network);
        network.set_parameters(parameters);

        const DeviceBlock device_inputs(inputs.data(), inputs.size());
        const TensorView input_view = device_inputs.view({samples_number, inputs_number});

        ForwardPropagation forward_propagation(samples_number, &network, ForwardPropagationMode::Inference);
        network.upload_parameters_for_inference();

        // fp32 is deployed to compact storage only where it is transposed.
        const bool deployed = type == Type::BF16 || fp32_inference_weights_transposed();
        EXPECT_EQ(transposed(network, 0), deployed);
        if (type == Type::FP32 && deployed)
            EXPECT_EQ(transposed(network, 1), relu_head_reads_transposed_weights(Type::FP32));
        EXPECT_FALSE(transposed(network, 2));

        // The first pass may time the fused head against the two layers in turn.
        for (int pass = 0; pass < 2; ++pass)
        {
            const vector<float> host =
                to_host(network.calculate_outputs_resident({input_view}, forward_propagation, true));

            ASSERT_EQ(Index(host.size()), samples_number);
            const float tolerance = type == Type::BF16 ? 3.0e-2f : 1.0e-2f;
            for (Index row = 0; row < samples_number; ++row)
                ASSERT_NEAR(host[size_t(row)], expected(row, 0), tolerance) << "pass " << pass << ", row " << row;
        }
    }
}

TEST_F(GpuComparison, ClassificationForward)
{
    const Index samples_number = 5;
    const Index inputs_number = 4;
    const Index classes_number = 3;

    MatrixR inputs(samples_number, inputs_number);
    inputs.setRandom();

    Configuration::instance().set(Device::CPU, Type::FP32);
    ClassificationNetwork cpu_network({inputs_number}, {6}, {classes_number});
    cpu_network.set_parameters_random();
    const VectorR parameters = read_host_parameters(cpu_network);
    const MatrixR cpu_outputs = cpu_network.calculate_outputs(inputs);

    Configuration::instance().set(Device::CUDA, Type::FP32);
    ClassificationNetwork gpu_network({inputs_number}, {6}, {classes_number});
    gpu_network.set_parameters(parameters);
    const MatrixR gpu_outputs = gpu_network.calculate_outputs(inputs);

    ASSERT_EQ(cpu_outputs.rows(), gpu_outputs.rows());
    ASSERT_EQ(cpu_outputs.cols(), gpu_outputs.cols());
    EXPECT_LT(relative_difference(cpu_outputs, gpu_outputs), 1.0e-3f);
}

TEST_F(GpuComparison, ClassificationGradient)
{
    const Index samples_number = 6;
    const Index inputs_number = 4;
    const Index classes_number = 3;

    Configuration::instance().set(Device::CPU, Type::FP32);
    TabularDataset dataset(samples_number, {inputs_number}, {classes_number});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    ClassificationNetwork cpu_network({inputs_number}, {6}, {classes_number});
    cpu_network.set_parameters_random();
    const VectorR parameters = read_host_parameters(cpu_network);

    Loss cpu_loss(&cpu_network, &dataset);
    cpu_loss.set_error(Loss::Error::CrossEntropy);
    const VectorR cpu_gradient = calculate_gradient(cpu_loss);

    Configuration::instance().set(Device::CUDA, Type::FP32);
    ClassificationNetwork gpu_network({inputs_number}, {6}, {classes_number});
    gpu_network.set_parameters(parameters);

    Loss gpu_loss(&gpu_network, &dataset);
    gpu_loss.set_error(Loss::Error::CrossEntropy);
    const VectorR gpu_gradient = calculate_gradient(gpu_loss);

    ASSERT_EQ(cpu_gradient.size(), gpu_gradient.size());
    EXPECT_LT(relative_difference(cpu_gradient, gpu_gradient), 1.0e-3f);
}

TEST_F(GpuComparison, ImageClassificationForward)
{
    const Index samples_number = 3;
    const Index height = 12;
    const Index width = 12;
    const Index channels = 3;
    const Index classes_number = 4;

    Tensor4 inputs(samples_number, height, width, channels);
    inputs.setRandom();

    Configuration::instance().set(Device::CPU, Type::FP32);
    ImageClassificationNetwork cpu_network({height, width, channels}, {4, 8}, {classes_number});
    cpu_network.set_parameters_random();
    const VectorR parameters = read_host_parameters(cpu_network);
    const MatrixR cpu_outputs = cpu_network.calculate_outputs(inputs);

    Configuration::instance().set(Device::CUDA, Type::FP32);
    ImageClassificationNetwork gpu_network({height, width, channels}, {4, 8}, {classes_number});
    gpu_network.set_parameters(parameters);
    const MatrixR gpu_outputs = gpu_network.calculate_outputs(inputs);

    ASSERT_EQ(cpu_outputs.rows(), gpu_outputs.rows());
    ASSERT_EQ(cpu_outputs.cols(), gpu_outputs.cols());
    EXPECT_LT(relative_difference(cpu_outputs, gpu_outputs), 1.0e-3f);
}

// Every CUTLASS tile the folded fp32 convolution may pick, on shapes that
// reach their edges: odd extents that leave partial tiles, stride 2, padding,
// the residual and the activation, each against a double-precision reference.
// TF32 keeps ten mantissa bits of each operand, so the bound is relative to the
// largest output and sized for that rounding, an order above what it measures.
TEST_F(GpuComparison, CutlassFoldedConvolutionMatchesReference)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "CUDA device unavailable.";
    if (cutlass_convolution_variant_count() == 0) GTEST_SKIP() << "Built without CUTLASS.";

    struct Case { CutlassConvolutionShape shape; bool residual; bool relu; };
    const auto make = [](int batch, int height, int width, int channels, int kernels,
                         int kernel_size, int stride, int padding, bool residual, bool relu)
    {
        CutlassConvolutionShape shape;
        shape.batch = batch;
        shape.height = height;
        shape.width = width;
        shape.channels = channels;
        shape.kernels = kernels;
        shape.kernel_height = shape.kernel_width = kernel_size;
        shape.padding_height = shape.padding_width = padding;
        shape.row_stride = shape.column_stride = stride;
        shape.output_height = (height + 2 * padding - kernel_size) / stride + 1;
        shape.output_width = (width + 2 * padding - kernel_size) / stride + 1;
        return Case{shape, residual, relu};
    };

    // The last is a stem whose image channels were widened to four.
    const vector<Case> cases = {
        make(3, 5, 5, 16, 32, 1, 1, 0, false, true),
        make(2, 7, 6, 8, 12, 3, 1, 1, true, true),
        make(2, 9, 8, 12, 8, 3, 2, 1, false, false),
        make(1, 8, 8, 16, 20, 1, 2, 0, false, false),
        make(4, 14, 14, 64, 132, 3, 1, 1, true, false),
        make(2, 17, 15, 4, 64, 7, 2, 3, false, true),
    };

    mt19937 generator(11);
    uniform_real_distribution<float> uniform(-1.0f, 1.0f);

    for (const Case& test_case : cases)
    {
        const CutlassConvolutionShape& d = test_case.shape;
        const size_t input_size = size_t(d.batch) * d.height * d.width * d.channels;
        const size_t weight_size = size_t(d.kernels) * d.kernel_height * d.kernel_width * d.channels;
        const size_t output_size = size_t(d.batch) * d.output_height * d.output_width * d.kernels;

        vector<float> input(input_size), weights(weight_size), residual(output_size),
                      scale(size_t(d.kernels)), shift(size_t(d.kernels)), pairs;
        for (float& value : input) value = uniform(generator);
        for (float& value : weights) value = 0.2f * uniform(generator);
        for (float& value : residual) value = uniform(generator);
        for (size_t k = 0; k < scale.size(); ++k)
        {
            scale[k] = 1.0f + 0.5f * uniform(generator);
            shift[k] = 0.25f * uniform(generator);
            pairs.insert(pairs.end(), {scale[k], shift[k]});
        }

        const vector<double> reference = convolution_reference(d, input, weights, scale, shift,
                                                                test_case.residual ? &residual : nullptr,
                                                                test_case.relu);

        const DeviceBlock device_input(input), device_weights(weights), device_residual(residual),
                          device_pairs(pairs);

        for (int variant = 0; variant < cutlass_convolution_variant_count(); ++variant)
        {
            const DeviceBlock output(Index(output_size), Type::FP32, numeric_limits<float>::quiet_NaN());
            ASSERT_TRUE(cutlass_convolution_forward(variant, d, device_input.as<float>(), device_weights.as<float>(),
                                                    device_pairs.as<float>(),
                                                    test_case.residual ? device_residual.as<float>() : nullptr,
                                                    output.as<float>(), test_case.relu, nullptr))
                << "variant " << variant;
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

            EXPECT_LT(relative_error(output.download(), reference), 5.0e-3)
                << "variant " << variant << ", case " << d.height << "x" << d.width << "x" << d.channels
                << " k" << d.kernel_height << "x" << d.kernels << " s" << d.row_stride;
        }
    }

    // Channels the tiles cannot load or store four at a time are declined by
    // every tile, without a launch.
    CutlassConvolutionShape six_channels = cases[0].shape, six_kernels = cases[0].shape;
    six_channels.channels = 6;
    six_kernels.kernels = 6;
    for (int variant = 0; variant < cutlass_convolution_variant_count(); ++variant)
        for (const CutlassConvolutionShape& declined : {six_channels, six_kernels})
            EXPECT_FALSE(cutlass_convolution_forward(variant, declined, nullptr, nullptr, nullptr, nullptr,
                                                     nullptr, true, nullptr));
}

TEST_F(GpuComparison, ConvolutionGraphCacheSupportsConcurrentFirstUse)
{
    const Shape input_shape{12, 12, 3};

    Tensor4 first_inputs(2, 12, 12, 3);
    Tensor4 second_inputs(5, 12, 12, 3);
    first_inputs.setRandom();
    second_inputs.setRandom();

    const auto build_network = [&](Network& network)
    {
        network.add_layer(make_unique<Convolutional>(
                              input_shape, Shape{3, 3, 3, 8}, "ReLU",
                              Shape{1, 1}, "Same", BatchNormalization::No, "conv"),
                          {-1});
        network.compile();
    };

    expect_concurrent_gpu_outputs(first_inputs, second_inputs, build_network);
}

TEST_F(GpuComparison, PoolingDescriptorSupportsConcurrentFirstUse)
{
    struct RestoreRung
    {
        ~RestoreRung() { device::set_rung(device::MaxPoolingRung::Auto); }
    } restore;
    device::set_rung(device::MaxPoolingRung::Cudnn);

    const Shape input_shape{12, 12, 3};
    Tensor4 first_inputs(2, 12, 12, 3);
    Tensor4 second_inputs(5, 12, 12, 3);
    first_inputs.setRandom();
    second_inputs.setRandom();

    const auto build_network = [&](Network& network)
    {
        network.add_layer(make_unique<Pooling>(
                              input_shape, Shape{3, 3}, Shape{2, 2}, Shape{1, 1},
                              PoolingMethod::MaxPooling, "pool"),
                          {-1});
        network.compile();
    };

    expect_concurrent_gpu_outputs(first_inputs, second_inputs, build_network);
}

TEST_F(GpuComparison, ImageClassificationForwardUnderWorkspaceCap)
{
    // Autotune now runs *within* the workspace cap: over-budget plans are barred
    // and left unbuilt, and the tuner only measures the survivors. The access
    // violation this combination used to fault with (sm_120, ResNet-50 batch 512,
    // 512 MiB cap) was Graph::get_autotune_workspace_size() dereferencing the
    // barred nullptr slots; cudnn_frontend_utilities::autotune_workspace_bytes
    // sizes the tuning scratch through the null-safe per-index query instead.
    // A 16 MiB cap on these shapes does remove plans, so this asserts the tuned-
    // under-cap path runs and still agrees with the CPU reference.
    struct RestoreConvolutionSettings
    {
        bool autotune;
        ~RestoreConvolutionSettings()
        {
            device::set_conv_workspace_cap(-1);
            device::set_conv_autotune(autotune);
        }
    } restore{device::conv_autotune_enabled()};

    const Index samples_number = 3;
    const Index height = 12;
    const Index width = 12;
    const Index channels = 3;
    const Index classes_number = 4;

    Tensor4 inputs(samples_number, height, width, channels);
    inputs.setRandom();

    Configuration::instance().set(Device::CPU, Type::FP32);
    ImageClassificationNetwork cpu_network({height, width, channels}, {4, 8}, {classes_number});
    cpu_network.set_parameters_random();
    const VectorR parameters = read_host_parameters(cpu_network);
    const MatrixR cpu_outputs = cpu_network.calculate_outputs(inputs);

    device::set_conv_workspace_cap(int64_t(16) * 1024 * 1024);
    device::set_conv_autotune(true);
    ASSERT_EQ(device::conv_workspace_limit_bytes(), int64_t(16) * 1024 * 1024);

    Configuration::instance().set(Device::CUDA, Type::FP32);
    ImageClassificationNetwork gpu_network({height, width, channels}, {4, 8}, {classes_number});
    gpu_network.set_parameters(parameters);
    const MatrixR gpu_outputs = gpu_network.calculate_outputs(inputs);

    ASSERT_EQ(cpu_outputs.rows(), gpu_outputs.rows());
    ASSERT_EQ(cpu_outputs.cols(), gpu_outputs.cols());
    EXPECT_LT(relative_difference(cpu_outputs, gpu_outputs), 1.0e-3f);
}

TEST_F(GpuComparison, ImageClassificationGradient)
{
    const Index samples_number = 4;
    const Index height = 12;
    const Index width = 12;
    const Index channels = 3;
    const Index classes_number = 4;

    Configuration::instance().set(Device::CPU, Type::FP32);
    TabularDataset dataset(samples_number, {height, width, channels}, {classes_number});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    ImageClassificationNetwork cpu_network({height, width, channels}, {4, 8}, {classes_number});
    cpu_network.set_parameters_random();
    const VectorR parameters = read_host_parameters(cpu_network);

    Loss cpu_loss(&cpu_network, &dataset);
    cpu_loss.set_error(Loss::Error::CrossEntropy);
    const VectorR cpu_gradient = calculate_gradient(cpu_loss);

    Configuration::instance().set(Device::CUDA, Type::FP32);
    ImageClassificationNetwork gpu_network({height, width, channels}, {4, 8}, {classes_number});
    gpu_network.set_parameters(parameters);

    Loss gpu_loss(&gpu_network, &dataset);
    gpu_loss.set_error(Loss::Error::CrossEntropy);
    const VectorR gpu_gradient = calculate_gradient(gpu_loss);

    ASSERT_EQ(cpu_gradient.size(), gpu_gradient.size());
    EXPECT_LT(relative_difference(cpu_gradient, gpu_gradient), 5.0e-3f);
}

TEST_F(GpuComparison, ProjectionResidualGradient)
{
    // The comparison is CPU fp32 against GPU fp32 at a tolerance TF32's 10-bit
    // mantissa cannot meet, so the GPU runs IEEE fp32 for this test.
    struct Fp32Guard
    {
        Fp32Guard()  { opennn::device::set_allow_tf32(false); }
        ~Fp32Guard() { opennn::device::set_allow_tf32(true); }
    } fp32_guard;
    // Batch 4 over a 2x2 extent normalizes each channel over only 16 values, and the
    // three-term batch-norm backward cancels badly at that N in fp32 - both devices then
    // sit ~1.5% from the true gradient, so their mutual difference exceeds any sane
    // tolerance without either being wrong. At batch 16 (N = 64) the stem's gradient
    // still measured 0.38% (CPU) and 0.32% (GPU) from finite differences, on opposite
    // sides, so 0.65% apart while every other layer agreed to 1e-4; batch 64 (N = 256)
    // conditions the stem's statistics well enough for the 5e-3 tolerance to test the
    // kernels rather than the cancellation.
    constexpr Index samples_number = 64;
    const Shape input_shape{2, 2, 8};

    TabularDataset dataset(samples_number, input_shape, Shape{1});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    const auto build_network = [&](Network& network)
    {
        network.add_layer(make_unique<Convolutional>(
                              input_shape, Shape{1, 1, 8, 64}, "ReLU",
                              Shape{1, 1}, "Same", BatchNormalization::Yes, "stem"),
                          {-1});
        network.add_layer(make_unique<Convolutional>(
                              Shape{2, 2, 64}, Shape{1, 1, 64, 64}, "ReLU",
                              Shape{1, 1}, "Same", BatchNormalization::Yes, "main"),
                          {0});
        network.add_layer(make_unique<Convolutional>(
                              Shape{2, 2, 64}, Shape{1, 1, 64, 64}, "Identity",
                              Shape{1, 1}, "Same", BatchNormalization::Yes, "projection"),
                          {0});

        auto residual = make_unique<Convolutional>(
            Shape{2, 2, 64}, Shape{1, 1, 64, 64}, "ReLU",
            Shape{1, 1}, "Same", BatchNormalization::Yes, "residual");
        residual->set_residual(true);
        network.add_layer(std::move(residual), {1, 2});

        network.add_layer(make_unique<Convolutional>(
                              Shape{2, 2, 64}, Shape{1, 1, 64, 8}, "ReLU",
                              Shape{1, 1}, "Same", BatchNormalization::Yes, "later"),
                          {3});
        network.add_layer(make_unique<Flatten>(Shape{2, 2, 8}), {4});
        network.add_layer(make_unique<opennn::Dense>(
                              Shape{32}, Shape{1}, "Identity"),
                          {5});
        network.compile();
        network.set_training_activation_recomputation(true);
    };

    Configuration::instance().set(Device::CPU, Type::FP32);
    Network cpu_network;
    build_network(cpu_network);
    cpu_network.set_parameters_random();
    const VectorR parameters = read_host_parameters(cpu_network);

    Loss cpu_loss(&cpu_network, &dataset);
    const VectorR cpu_gradient = calculate_gradient(cpu_loss);

    Configuration::instance().set(Device::CUDA, Type::FP32);
    Network gpu_network;
    build_network(gpu_network);
    gpu_network.set_parameters(parameters);

    Loss gpu_loss(&gpu_network, &dataset);
    const VectorR gpu_gradient = calculate_gradient(gpu_loss);

    ASSERT_EQ(cpu_gradient.size(), gpu_gradient.size());

    // Which layer carries the difference, so a failure names its source.
    {
        Index offset = 0;
        const float scale = max(1.0f, cpu_gradient.array().abs().maxCoeff());
        for (const auto& layer : gpu_network.get_layers())
        {
            const Index count = layer->get_parameters_number();
            if (count > 0)
            {
                const float worst = (cpu_gradient.segment(offset, count)
                                     - gpu_gradient.segment(offset, count)).array().abs().maxCoeff() / scale;
                cout << "  " << layer->get_label() << ": " << count << " parameters, worst relative "
                     << worst << "\n";
            }
            offset += count;
        }
    }

    EXPECT_LT(relative_difference(cpu_gradient, gpu_gradient), 5.0e-3f);
}

// The bf16 batch-norm backward has three rungs (fused native, plain native,
// FP32-staged); which one a shape takes depends on the cuDNN build, and a
// residual block on this GPU takes the plain one - the very configuration an
// in-source note once measured as producing wrong gradients. This pins each
// rung in turn on a ResNet-style residual block and checks the whole-network
// gradient against the CPU fp32 reference, in fp32 and in bf16, so "wrong"
// versus "bf16-rounded" is a number, not an opinion.
// A ResNet-style residual block, batch-normalized throughout: stem, 3x3 main
// path, and a 1x1 residual convolution whose BN adds the stem output before
// its ReLU - the wiring the fused BN forward/backward paths are built for.
static void build_residual_block(Network& network, const Shape& input_shape)
{
    network.add_layer(make_unique<Convolutional>(
                          input_shape, Shape{1, 1, input_shape[2], 64}, "ReLU",
                          Shape{1, 1}, "Same", BatchNormalization::Yes, "stem"),
                      {-1});
    network.add_layer(make_unique<Convolutional>(
                          Shape{4, 4, 64}, Shape{3, 3, 64, 64}, "ReLU",
                          Shape{1, 1}, "Same", BatchNormalization::Yes, "main"),
                      {0});
    auto residual = make_unique<Convolutional>(
        Shape{4, 4, 64}, Shape{1, 1, 64, 64}, "ReLU",
        Shape{1, 1}, "Same", BatchNormalization::Yes, "residual");
    residual->set_residual(true);
    network.add_layer(std::move(residual), {1, 0});
    network.add_layer(make_unique<Flatten>(Shape{4, 4, 64}), {2});
    network.add_layer(make_unique<opennn::Dense>(
                          Shape{1024}, Shape{1}, "Identity"),
                      {3});
    network.compile();
}

// The CPU-vs-GPU tests above assert only that the two devices agree, with no ground
// truth - so when they disagree, nothing says which side is wrong. This anchors the
// CUDA side of the convolution + batch-norm + residual topology to a numerical
// reference, which is the check that was missing when three of those tests failed
// for reasons that turned out to be conditioning rather than a defect.
TEST_F(GpuComparison, ResidualNetworkGradientMatchesNumericalOnGpu)
{
    constexpr Index samples_number = 16;
    const Shape input_shape{2, 2, 8};

    TabularDataset dataset(samples_number, input_shape, Shape{1});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    const auto build_network = [&](Network& network)
    {
        network.add_layer(make_unique<Convolutional>(
                              input_shape, Shape{1, 1, 8, 64}, "ReLU",
                              Shape{1, 1}, "Same", BatchNormalization::Yes, "stem"),
                          {-1});
        network.add_layer(make_unique<Convolutional>(
                              Shape{2, 2, 64}, Shape{1, 1, 64, 64}, "ReLU",
                              Shape{1, 1}, "Same", BatchNormalization::Yes, "main"),
                          {0});
        network.add_layer(make_unique<Convolutional>(
                              Shape{2, 2, 64}, Shape{1, 1, 64, 64}, "Identity",
                              Shape{1, 1}, "Same", BatchNormalization::Yes, "projection"),
                          {0});
        auto residual = make_unique<Convolutional>(
            Shape{2, 2, 64}, Shape{1, 1, 64, 64}, "ReLU",
            Shape{1, 1}, "Same", BatchNormalization::Yes, "residual");
        residual->set_residual(true);
        network.add_layer(std::move(residual), {1, 2});
        network.add_layer(make_unique<Convolutional>(
                              Shape{2, 2, 64}, Shape{1, 1, 64, 8}, "ReLU",
                              Shape{1, 1}, "Same", BatchNormalization::Yes, "later"),
                          {3});
        network.add_layer(make_unique<Flatten>(Shape{2, 2, 8}), {4});
        network.add_layer(make_unique<opennn::Dense>(
                              Shape{32}, Shape{1}, "Identity"),
                          {5});
        network.compile();
        network.set_training_activation_recomputation(true);
    };

    // The numerical reference is a CPU finite difference, so the network is built on
    // the CPU first and its parameters copied to the GPU network verbatim.
    Configuration::instance().set(Device::CPU, Type::FP32);
    Network cpu_network;
    build_network(cpu_network);
    cpu_network.set_parameters_random();
    const VectorR parameters = read_host_parameters(cpu_network);

    Loss cpu_loss(&cpu_network, &dataset);
    const VectorR numerical_gradient = calculate_numerical_gradient(cpu_loss);

    Configuration::instance().set(Device::CUDA, Type::FP32);
    Network gpu_network;
    build_network(gpu_network);
    gpu_network.set_parameters(parameters);

    Loss gpu_loss(&gpu_network, &dataset);
    const VectorR gpu_gradient = calculate_gradient(gpu_loss);

    ASSERT_EQ(gpu_gradient.size(), numerical_gradient.size());

    // Five stacked batch-norm layers in fp32 leave the analytic and finite-difference
    // gradients about half a percent apart even at this batch size; the tolerance
    // tracks that floor, not the accuracy of any one kernel.
    EXPECT_LT(relative_difference(gpu_gradient, numerical_gradient), 2.0e-2f);
}

TEST_F(GpuComparison, ResidualBlockGradientBf16PerBackwardRung)
{
    // See ProjectionResidualGradient: too small a batch makes the batch-norm backward
    // ill-conditioned in fp32, and a CPU-vs-GPU tolerance then measures cancellation
    // noise rather than correctness.
    constexpr Index samples_number = 32;
    const Shape input_shape{4, 4, 16};

    TabularDataset dataset(samples_number, input_shape, Shape{1});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    const auto build_network = [&](Network& network) { build_residual_block(network, input_shape); };

    Configuration::instance().set(Device::CPU, Type::FP32);
    Network cpu_network;
    build_network(cpu_network);
    cpu_network.set_parameters_random();
    const VectorR parameters = read_host_parameters(cpu_network);

    Loss cpu_loss(&cpu_network, &dataset);
    const VectorR cpu_gradient = calculate_gradient(cpu_loss);

    struct RestoreRung
    {
        ~RestoreRung() { device::set_rung(device::BatchNormBackwardRung::Auto); }
    } restore;

    const auto gpu_gradient_on = [&](Type type, device::BatchNormBackwardRung rung)
    {
        device::set_rung(rung);
        Configuration::instance().set(Device::CUDA, type);
        Network gpu_network;
        build_network(gpu_network);
        gpu_network.set_parameters(parameters);
        Loss gpu_loss(&gpu_network, &dataset);
        return calculate_gradient(gpu_loss);
    };

    // fp32 on the GPU first: this is the engine-correctness bar, free of any
    // precision question, and every rung must clear it.
    const VectorR fp32_auto  = gpu_gradient_on(Type::FP32, device::BatchNormBackwardRung::Auto);
    const VectorR fp32_plain = gpu_gradient_on(Type::FP32, device::BatchNormBackwardRung::PlainNative);
    const VectorR fp32_own   = gpu_gradient_on(Type::FP32, device::BatchNormBackwardRung::OwnKernel);

    const VectorR staged = gpu_gradient_on(Type::BF16, device::BatchNormBackwardRung::StagedFp32);
    const VectorR plain  = gpu_gradient_on(Type::BF16, device::BatchNormBackwardRung::PlainNative);
    const VectorR own    = gpu_gradient_on(Type::BF16, device::BatchNormBackwardRung::OwnKernel);
    const VectorR autor  = gpu_gradient_on(Type::BF16, device::BatchNormBackwardRung::Auto);

    for (const VectorR* gradient : {&fp32_auto, &fp32_plain, &fp32_own, &staged, &plain, &own, &autor})
        ASSERT_EQ(cpu_gradient.size(), gradient->size());

    const float fp32_auto_error  = relative_difference(cpu_gradient, fp32_auto);
    const float fp32_plain_error = relative_difference(cpu_gradient, fp32_plain);
    const float fp32_own_error   = relative_difference(cpu_gradient, fp32_own);
    const float staged_error     = relative_difference(cpu_gradient, staged);
    const float plain_error      = relative_difference(cpu_gradient, plain);
    const float own_error        = relative_difference(cpu_gradient, own);
    const float auto_error       = relative_difference(cpu_gradient, autor);
    const float plain_vs_staged  = relative_difference(staged, plain);
    const float own_vs_staged    = relative_difference(staged, own);

    cout << "residual-block gradient vs fp32 reference - fp32 GPU: auto " << fp32_auto_error
         << ", plain " << fp32_plain_error << ", own " << fp32_own_error
         << "; bf16 GPU: staged " << staged_error << ", plain " << plain_error
         << ", own " << own_error << ", auto " << auto_error
         << "; bf16 plain vs staged " << plain_vs_staged
         << ", own vs staged " << own_vs_staged << "\n";

    // fp32: the engines must reproduce the reference (measured ~1e-3).
    // Loose for the same reason as ResidualBlockBatchNormForwardRungParity: the CPU
    // reference and the GPU are each ~2% from the true gradient at this batch size.
    // The rung-vs-rung bounds are the tight ones, and they are what this test is for.
    EXPECT_LT(fp32_auto_error, 5.0e-2f);
    EXPECT_LT(fp32_plain_error, 5.0e-2f);
    EXPECT_LT(fp32_own_error, 5.0e-2f);

    // bf16: the rungs compute the same thing and must agree with each other
    // (measured 1.6e-8 - identical). Against the fp32 reference they carry the
    // network's bf16 rounding (activations, deltas and weights at 8 mantissa
    // bits through a 3x3 conv, batch norm and a residual add: measured ~9%),
    // which is precision, not a fault; a broken engine is far above the bound.
    EXPECT_LT(plain_vs_staged, 1.0e-2f);
    EXPECT_LT(own_vs_staged, 1.0e-2f);
    EXPECT_LT(staged_error, 2.0e-1f);
    EXPECT_LT(plain_error, 2.0e-1f);
    EXPECT_LT(own_error, 2.0e-1f);
    EXPECT_LT(auto_error, 2.0e-1f);
}

// Batch-normalization statistics written after an inference reach the next
// one: the scale and shift folded into the convolution are rebuilt from them.
TEST_F(GpuComparison, FoldedConvolutionFollowsNewStates)
{
    const Shape input_shape{4, 4, 8};
    Tensor4 inputs(3, 4, 4, 8);
    inputs.setRandom();

    const auto build_network = [&](Network& network)
    {
        network.add_layer(make_unique<Convolutional>(input_shape, Shape{1, 1, 8, 8}, "ReLU",
                                                     Shape{1, 1}, "Same", BatchNormalization::Yes),
                          {-1});
        network.add_layer(make_unique<Flatten>(input_shape), {0});
        network.compile();
    };

    Configuration::instance().set(Device::CPU, Type::FP32);
    Network cpu_network;
    build_network(cpu_network);
    cpu_network.set_parameters_random();
    const VectorR parameters = read_host_parameters(cpu_network);
    const VectorR first_states = random_batch_norm_states(cpu_network);
    const VectorR second_states = random_batch_norm_states(cpu_network);
    cpu_network.set_states(second_states);
    const MatrixR expected = cpu_network.calculate_outputs(inputs);

    Configuration::instance().set(Device::CUDA, Type::FP32);
    Network gpu_network;
    build_network(gpu_network);
    gpu_network.set_parameters(parameters);
    gpu_network.set_states(first_states);
    gpu_network.calculate_outputs(inputs);
    gpu_network.set_states(second_states);
    const MatrixR outputs = gpu_network.calculate_outputs(inputs);

    EXPECT_LT(relative_difference(expected, outputs), 1.0e-2f);
}

// With the stem frozen, the residual layer's shortcut comes from a layer that
// gets no gradient, so its backward writes no residual delta. Its ReLU then
// still gates by the output, which includes the residual the forward added:
// both in a backward first planned that way and in one whose plan, cached by
// an earlier unfrozen pass, wrote the residual delta. The frozen stem runs on
// its running statistics, which that unfrozen pass moves: they are set back
// before the comparison, and its folded inference has to follow them.
TEST_F(GpuComparison, ResidualBlockGradientWithFrozenShortcutSource)
{
    constexpr Index samples_number = 32;
    const Shape input_shape{4, 4, 16};

    TabularDataset dataset(samples_number, input_shape, Shape{1});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    Configuration::instance().set(Device::CPU, Type::FP32);
    Network cpu_network;
    build_residual_block(cpu_network, input_shape);
    cpu_network.set_parameters_random();
    const VectorR parameters = read_host_parameters(cpu_network);
    const VectorR states = random_batch_norm_states(cpu_network);
    cpu_network.set_states(states);
    cpu_network.get_layer(Index(0))->set_is_trainable(false);

    Loss cpu_loss(&cpu_network, &dataset);
    const VectorR cpu_gradient = calculate_gradient(cpu_loss);

    // The frozen stem's gradient is not computed, so only the rest is compared.
    const Index trainable = cpu_gradient.size() - cpu_network.get_layer(Index(0))->get_parameters_number();
    const VectorR cpu_trainable = cpu_gradient.tail(trainable);

    Configuration::instance().set(Device::CUDA, Type::FP32);

    Network first_frozen;
    build_residual_block(first_frozen, input_shape);
    first_frozen.set_parameters(parameters);
    first_frozen.set_states(states);
    first_frozen.get_layer(Index(0))->set_is_trainable(false);
    Loss first_frozen_loss(&first_frozen, &dataset);
    const VectorR first_frozen_gradient = calculate_gradient(first_frozen_loss);

    Network frozen_later;
    build_residual_block(frozen_later, input_shape);
    frozen_later.set_parameters(parameters);
    Loss frozen_later_loss(&frozen_later, &dataset);
    calculate_gradient(frozen_later_loss);
    frozen_later.set_states(states);
    frozen_later.get_layer(Index(0))->set_is_trainable(false);
    const VectorR frozen_later_gradient = calculate_gradient(frozen_later_loss);

    ASSERT_EQ(first_frozen_gradient.size(), cpu_gradient.size());
    ASSERT_EQ(frozen_later_gradient.size(), cpu_gradient.size());

    // As loose as ResidualBlockGradientBf16PerBackwardRung's fp32 bound, for the same reason.
    EXPECT_LT(relative_difference(cpu_trainable, VectorR(first_frozen_gradient.tail(trainable))), 5.0e-2f);
    EXPECT_LT(relative_difference(cpu_trainable, VectorR(frozen_later_gradient.tail(trainable))), 5.0e-2f);
}

// The library's own batch-norm training forward (BatchNormForwardRung::
// OwnKernel: batch statistics, running-statistics update, scale/shift with the
// residual add and ReLU, and the packed ReLU mask) against cuDNN's fused graph
// on the residual block, in fp32 and bf16. Two things are compared per rung:
// the whole-network gradient with the backward pinned to the library kernel -
// which gates dY by the mask when the forward left one and by Y otherwise, so
// the two paths meet here - and the inference output after that one training
// forward, which is where the running statistics show.
TEST_F(GpuComparison, ResidualBlockBatchNormForwardRungParity)
{
    // See ProjectionResidualGradient: too small a batch makes the batch-norm backward
    // ill-conditioned in fp32, and a CPU-vs-GPU tolerance then measures cancellation
    // noise rather than correctness.
    constexpr Index samples_number = 32;
    const Shape input_shape{4, 4, 16};

    TabularDataset dataset(samples_number, input_shape, Shape{1});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    Tensor4 inputs(samples_number, input_shape[0], input_shape[1], input_shape[2]);
    inputs.setRandom();

    Configuration::instance().set(Device::CPU, Type::FP32);
    Network cpu_network;
    build_residual_block(cpu_network, input_shape);
    cpu_network.set_parameters_random();
    const VectorR parameters = read_host_parameters(cpu_network);

    Loss cpu_loss(&cpu_network, &dataset);
    const VectorR cpu_gradient = calculate_gradient(cpu_loss);
    const MatrixR cpu_outputs = cpu_network.calculate_outputs(inputs);

    struct RestoreRungs
    {
        ~RestoreRungs()
        {
            device::set_rung(device::BatchNormForwardRung::Auto);
            device::set_rung(device::BatchNormBackwardRung::Auto);
        }
    } restore;
    device::set_rung(device::BatchNormBackwardRung::OwnKernel);

    struct Run { VectorR gradient; MatrixR outputs; };
    const auto gpu_run = [&](Type type, device::BatchNormForwardRung rung)
    {
        device::set_rung(rung);
        Configuration::instance().set(Device::CUDA, type);
        Network gpu_network;
        build_residual_block(gpu_network, input_shape);
        gpu_network.set_parameters(parameters);
        Loss gpu_loss(&gpu_network, &dataset);
        Run run;
        run.gradient = calculate_gradient(gpu_loss);
        run.outputs = gpu_network.calculate_outputs(inputs);
        return run;
    };

    const Run fp32_cudnn = gpu_run(Type::FP32, device::BatchNormForwardRung::CudnnGraph);
    const Run fp32_own   = gpu_run(Type::FP32, device::BatchNormForwardRung::OwnKernel);
    const Run bf16_cudnn = gpu_run(Type::BF16, device::BatchNormForwardRung::CudnnGraph);
    const Run bf16_own   = gpu_run(Type::BF16, device::BatchNormForwardRung::OwnKernel);

    for (const Run* run : {&fp32_cudnn, &fp32_own, &bf16_cudnn, &bf16_own})
    {
        ASSERT_EQ(cpu_gradient.size(), run->gradient.size());
        ASSERT_EQ(cpu_outputs.rows(), run->outputs.rows());
        ASSERT_EQ(cpu_outputs.cols(), run->outputs.cols());
    }

    const float fp32_cudnn_error   = relative_difference(cpu_gradient, fp32_cudnn.gradient);
    const float fp32_own_error     = relative_difference(cpu_gradient, fp32_own.gradient);
    const float fp32_own_vs_cudnn  = relative_difference(fp32_cudnn.gradient, fp32_own.gradient);
    const float bf16_own_vs_cudnn  = relative_difference(bf16_cudnn.gradient, bf16_own.gradient);
    const float fp32_cudnn_outputs = relative_difference(cpu_outputs, fp32_cudnn.outputs);
    const float fp32_own_outputs   = relative_difference(cpu_outputs, fp32_own.outputs);
    const float bf16_own_outputs   = relative_difference(bf16_cudnn.outputs, bf16_own.outputs);

    cout << "batch-norm forward rung parity - fp32 gradient vs reference: cuDNN " << fp32_cudnn_error
         << ", own " << fp32_own_error << ", own vs cuDNN " << fp32_own_vs_cudnn
         << "; bf16 gradient own vs cuDNN " << bf16_own_vs_cudnn
         << "; inference after one step, fp32 vs reference: cuDNN " << fp32_cudnn_outputs
         << ", own " << fp32_own_outputs << "; bf16 own vs cuDNN " << bf16_own_outputs << "\n";

    // fp32: both forwards reproduce the reference gradient, and each other.
    // The CPU anchor is deliberately loose. Three stacked batch-norm backwards leave
    // BOTH devices about 7% from a numerical reference at batch 8 and 2% at batch 32,
    // erring in opposite directions - so a tight CPU-vs-GPU bound here would measure
    // fp32 cancellation, not correctness. Ground truth for this topology lives in
    // ResidualNetworkGradientMatchesNumericalOnGpu; what this test exists to pin is
    // that the rungs agree with EACH OTHER, and those bounds below stay tight.
    EXPECT_LT(fp32_cudnn_error, 5.0e-2f);
    EXPECT_LT(fp32_own_error, 5.0e-2f);
    EXPECT_LT(fp32_own_vs_cudnn, 1.0e-3f);

    // bf16: same computation, same rounding points; must agree with cuDNN's.
    EXPECT_LT(bf16_own_vs_cudnn, 1.0e-2f);

    // Running statistics: inference after the one training forward matches the
    // reference in fp32 (measured ~1e-5; the running variance keeps cuDNN's
    // sample-variance convention, a factor rows/(rows-1) inside the momentum
    // term, and the reference the population one).
    EXPECT_LT(fp32_cudnn_outputs, 1.0e-3f);
    EXPECT_LT(fp32_own_outputs, 1.0e-3f);
    EXPECT_LT(bf16_own_outputs, 2.0e-2f);
}

// The autotune times each candidate plan by running its graph again and again.
// A tensor written over memory the graph also reads -- the running statistics
// the batch-norm forward updates in place -- must be timed on a throwaway copy,
// or every timing run applies the update once more and the inference after the
// step drifts; every other tensor is timed in its own memory. A workspace cap
// that no earlier run used keys the plans afresh, so the autotune runs even
// when the plan cache is warm.
TEST_F(GpuComparison, AutotuneLeavesInPlaceStatisticsIntact)
{
    constexpr Index samples_number = 32;
    const Shape input_shape{4, 4, 16};

    TabularDataset dataset(samples_number, input_shape, Shape{1});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    Tensor4 inputs(samples_number, input_shape[0], input_shape[1], input_shape[2]);
    inputs.setRandom();

    Configuration::instance().set(Device::CPU, Type::FP32);
    Network cpu_network;
    build_residual_block(cpu_network, input_shape);
    cpu_network.set_parameters_random();
    const VectorR parameters = read_host_parameters(cpu_network);

    struct RestoreSettings
    {
        bool autotune = device::conv_autotune_enabled();
        ~RestoreSettings()
        {
            device::set_conv_autotune(autotune);
            device::set_conv_workspace_cap(-1);
            device::set_allow_tf32(true);
            device::set_rung(device::BatchNormForwardRung::Auto);
            device::set_rung(device::BatchNormBackwardRung::Auto);
        }
    } restore;

    // IEEE fp32 and the cuDNN batch-norm graphs, so the two runs differ only
    // in the plans and a repeated statistics update cannot hide in TF32 noise.
    device::set_allow_tf32(false);
    device::set_rung(device::BatchNormForwardRung::CudnnGraph);
    device::set_rung(device::BatchNormBackwardRung::PlainNative);

    struct Run { VectorR gradient; MatrixR outputs; };
    const auto gpu_run = [&]
    {
        Configuration::instance().set(Device::CUDA, Type::FP32);
        Network gpu_network;
        build_residual_block(gpu_network, input_shape);
        gpu_network.set_parameters(parameters);
        Loss gpu_loss(&gpu_network, &dataset);
        Run run;
        run.gradient = calculate_gradient(gpu_loss);
        run.outputs = gpu_network.calculate_outputs(inputs);
        return run;
    };

    device::set_conv_autotune(false);
    const Run heuristic = gpu_run();

    const int64_t fresh_cap = (int64_t(64) << 20)
        + int64_t(chrono::steady_clock::now().time_since_epoch().count() % 4096) * 256;
    device::set_conv_workspace_cap(fresh_cap);
    device::set_conv_autotune(true);
    const Run tuned = gpu_run();

    ASSERT_EQ(heuristic.gradient.size(), tuned.gradient.size());
    ASSERT_EQ(heuristic.outputs.rows(), tuned.outputs.rows());
    EXPECT_LT(relative_difference(heuristic.gradient, tuned.gradient), 1.0e-3f);
    EXPECT_LT(relative_difference(heuristic.outputs, tuned.outputs), 1.0e-3f);
}

// Max pooling on CUDA has two rungs: cuDNN's pooling, and the library's own
// forward that saves a one-byte argmax per output for a gather backward
// (MaxPoolingRung). A conv + ReLU feeding a 3x3 / stride 2 / pad 1 max pool -
// overlapping windows and padding, as in the ResNet stem - checks both rungs'
// gradients against the CPU reference in fp32, their agreement in bf16, and
// the own forward's outputs.
TEST_F(GpuComparison, MaxPoolingGradientPerRung)
{
    constexpr Index samples_number = 8;
    const Shape input_shape{4, 4, 16};

    TabularDataset dataset(samples_number, input_shape, Shape{1});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    Tensor4 inputs(samples_number, 4, 4, 16);
    inputs.setRandom();

    const auto build_network = [&](Network& network)
    {
        network.add_layer(make_unique<Convolutional>(
                              input_shape, Shape{3, 3, 16, 32}, "ReLU",
                              Shape{1, 1}, "Same", BatchNormalization::No, "conv"),
                          {-1});
        network.add_layer(make_unique<Pooling>(Shape{4, 4, 32}, Shape{3, 3}, Shape{2, 2}, Shape{1, 1},
                                               PoolingMethod::MaxPooling, "pool"),
                          {0});
        network.add_layer(make_unique<Flatten>(Shape{2, 2, 32}), {1});
        network.add_layer(make_unique<opennn::Dense>(Shape{128}, Shape{1}, "Identity"), {2});
        network.compile();
    };

    Configuration::instance().set(Device::CPU, Type::FP32);
    Network cpu_network;
    build_network(cpu_network);
    cpu_network.set_parameters_random();
    const VectorR parameters = read_host_parameters(cpu_network);

    Loss cpu_loss(&cpu_network, &dataset);
    const VectorR cpu_gradient = calculate_gradient(cpu_loss);
    const MatrixR cpu_outputs = cpu_network.calculate_outputs(inputs);

    struct RestoreRung
    {
        ~RestoreRung() { device::set_rung(device::MaxPoolingRung::Auto); }
    } restore;

    struct Run { VectorR gradient; MatrixR outputs; };
    const auto gpu_run = [&](Type type, device::MaxPoolingRung rung)
    {
        device::set_rung(rung);
        Configuration::instance().set(Device::CUDA, type);
        Network gpu_network;
        build_network(gpu_network);
        gpu_network.set_parameters(parameters);
        Loss gpu_loss(&gpu_network, &dataset);
        Run run;
        run.gradient = calculate_gradient(gpu_loss);
        run.outputs = gpu_network.calculate_outputs(inputs);
        return run;
    };

    const Run fp32_cudnn = gpu_run(Type::FP32, device::MaxPoolingRung::Cudnn);
    const Run fp32_own   = gpu_run(Type::FP32, device::MaxPoolingRung::OwnKernel);
    const Run bf16_cudnn = gpu_run(Type::BF16, device::MaxPoolingRung::Cudnn);
    const Run bf16_own   = gpu_run(Type::BF16, device::MaxPoolingRung::OwnKernel);

    for (const Run* run : {&fp32_cudnn, &fp32_own, &bf16_cudnn, &bf16_own})
    {
        ASSERT_EQ(cpu_gradient.size(), run->gradient.size());
        ASSERT_EQ(cpu_outputs.rows(), run->outputs.rows());
    }

    const float fp32_cudnn_error  = relative_difference(cpu_gradient, fp32_cudnn.gradient);
    const float fp32_own_error    = relative_difference(cpu_gradient, fp32_own.gradient);
    const float bf16_own_vs_cudnn = relative_difference(bf16_cudnn.gradient, bf16_own.gradient);
    const float fp32_own_outputs  = relative_difference(cpu_outputs, fp32_own.outputs);
    const float bf16_own_outputs  = relative_difference(bf16_cudnn.outputs, bf16_own.outputs);

    cout << "max-pooling rungs - fp32 gradient vs reference: cuDNN " << fp32_cudnn_error
         << ", own " << fp32_own_error << "; bf16 gradient own vs cuDNN " << bf16_own_vs_cudnn
         << "; outputs: fp32 own vs reference " << fp32_own_outputs
         << ", bf16 own vs cuDNN " << bf16_own_outputs << "\n";

    EXPECT_LT(fp32_cudnn_error, 5.0e-3f);
    EXPECT_LT(fp32_own_error, 5.0e-3f);
    EXPECT_LT(bf16_own_vs_cudnn, 1.0e-2f);
    EXPECT_LT(fp32_own_outputs, 1.0e-3f);
    EXPECT_LT(bf16_own_outputs, 1.0e-2f);
}

// The real ResNet builder, small: a stem, a projection-skip bottleneck block and
// an identity bottleneck block per stage, two stages, so every block wiring the
// residual-join fusion (BackPropagation::plan_delta_addends -> conv dgrad + ADD)
// meets in ResNet-50 is present. Whole-network gradient, GPU vs CPU reference,
// in fp32 (exactness) and bf16 (precision band).
TEST_F(GpuComparison, ResNetBottleneckGradient)
{
    constexpr Index samples_number = 8;
    const Shape input_shape{16, 16, 3};
    const Index classes_number = 4;

    TabularDataset dataset(samples_number, input_shape, Shape{classes_number});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    const auto build = [&]() -> unique_ptr<Network>
    {
        return make_unique<ResNet>(input_shape, vector<Index>{2, 2}, Shape{8, 16},
                                   Shape{classes_number}, true);
    };

    Configuration::instance().set(Device::CPU, Type::FP32);
    unique_ptr<Network> cpu_network = build();
    cpu_network->set_parameters_random();
    const VectorR parameters = read_host_parameters(*cpu_network);

    Loss cpu_loss(cpu_network.get(), &dataset);
    cpu_loss.set_error(Loss::Error::CrossEntropy);
    const VectorR cpu_gradient = calculate_gradient(cpu_loss);

    const auto gpu_gradient_in = [&](Type type)
    {
        Configuration::instance().set(Device::CUDA, type);
        unique_ptr<Network> gpu_network = build();
        gpu_network->set_parameters(parameters);
        Loss gpu_loss(gpu_network.get(), &dataset);
        gpu_loss.set_error(Loss::Error::CrossEntropy);
        return calculate_gradient(gpu_loss);
    };

    const VectorR fp32 = gpu_gradient_in(Type::FP32);
    const VectorR bf16 = gpu_gradient_in(Type::BF16);

    ASSERT_EQ(cpu_gradient.size(), fp32.size());
    ASSERT_EQ(cpu_gradient.size(), bf16.size());

    const float fp32_error = relative_difference(cpu_gradient, fp32);
    const float bf16_error = relative_difference(cpu_gradient, bf16);

    // The fp32 bound cannot be a fixed constant. OpenNN's GPU fp32 convolutions
    // run on tensor cores at TF32, whose 10-bit mantissa is ~1e-3 relative, and
    // an untrained bottleneck ResNet amplifies that hard: perturbing the CPU
    // parameters by a relative 1e-3 and re-running entirely on the CPU moves
    // this gradient by 0.16, while the CPU/GPU split is 0.13 (RTX 5070 Ti,
    // sm_120). A fixed 5e-3 bar passed only where cuDNN happened to pick
    // true-fp32 engines for these shapes; it fails on hardware that picks
    // TF32 ones, without anything being wrong.
    //
    // So calibrate against the network instead: rerun the CPU gradient with the
    // parameters rounded to TF32 resolution, and require the GPU to be no
    // further from the CPU than that. A genuinely wrong kernel lands far
    // outside this envelope -- with the residual-join fold disabled, or any
    // batch-norm rung forced, the split stays at 0.13, i.e. inside it.
    unique_ptr<Network> tf32_network = build();
    VectorR tf32_parameters = parameters;
    for (Index i = 0; i < tf32_parameters.size(); ++i)
    {
        uint32_t bits;
        memcpy(&bits, &tf32_parameters[i], sizeof(bits));
        bits &= 0xffffe000u;                       // keep TF32's 10 mantissa bits
        memcpy(&tf32_parameters[i], &bits, sizeof(bits));
    }
    Configuration::instance().set(Device::CPU, Type::FP32);
    tf32_network->set_parameters(tf32_parameters);
    Loss tf32_loss(tf32_network.get(), &dataset);
    tf32_loss.set_error(Loss::Error::CrossEntropy);
    const float tf32_envelope =
        relative_difference(cpu_gradient, calculate_gradient(tf32_loss));

    const float fp32_bound = max(5.0e-3f, 2.0f * tf32_envelope);

    cout << "ResNet bottleneck gradient vs fp32 reference: fp32 GPU " << fp32_error
         << ", bf16 GPU " << bf16_error << ", TF32 envelope " << tf32_envelope
         << ", fp32 bound " << fp32_bound << "\n";

    // bf16 carries this small random network's end-to-end rounding (measured
    // 0.16-0.38 depending on the draw and on GPU reduction order), so its bound
    // is a sanity check, not a precision claim.
    EXPECT_LT(fp32_error, fp32_bound);
    EXPECT_LT(bf16_error, 5.0e-1f);
}

TEST_F(GpuComparison, ResidentInferenceGraphReplay)
{
    const Index samples_number = 4;
    const Index height = 32;
    const Index width = 32;
    const Index channels = 3;
    const Index classes_number = 5;

    Tensor4 inputs(samples_number, height, width, channels);
    inputs.setRandom();

    Configuration::instance().set(Device::CUDA, Type::FP32);
    ResNet network({height, width, channels}, {1, 1, 1, 1}, Shape{8, 16, 32, 64},
                   Shape{classes_number}, true);
    network.set_parameters_random();

    const DeviceBlock device_inputs(inputs.data(), inputs.size());
    const TensorView input_view = device_inputs.view({samples_number, height, width, channels});

    ForwardPropagation forward_propagation(samples_number, &network);

    network.calculate_outputs_resident({input_view}, forward_propagation, true);
    const vector<float> reference =
        to_host(network.calculate_outputs_resident({input_view}, forward_propagation, false));

    forward_propagation.set_cuda_graph(true);
    network.calculate_outputs_resident({input_view}, forward_propagation, true);
    network.calculate_outputs_resident({input_view}, forward_propagation, false);
    ASSERT_TRUE(forward_propagation.get_cuda_graph());

    for (Index i = 0; i < 3; ++i)
    {
        const vector<float> replayed =
            to_host(network.calculate_outputs_resident({input_view}, forward_propagation, false));

        ASSERT_EQ(reference.size(), replayed.size());
        for (size_t j = 0; j < reference.size(); ++j)
            ASSERT_NEAR(reference[j], replayed[j], 1.0e-6f);
    }

}

TEST_F(GpuComparison, ResidentInferenceKeepsTheGraphWhenParametersDidNotMove)
{
    const Index samples_number = 4;
    const Index height = 32;
    const Index width = 32;
    const Index channels = 3;
    const Index classes_number = 5;

    Tensor4 inputs(samples_number, height, width, channels);
    inputs.setRandom();

    Configuration::instance().set(Device::CUDA, Type::FP32);
    ResNet network({height, width, channels}, {1, 1, 1, 1}, Shape{8, 16, 32, 64},
                   Shape{classes_number}, true);
    network.set_parameters_random();

    const DeviceBlock device_inputs(inputs.data(), inputs.size());
    const TensorView input_view = device_inputs.view({samples_number, height, width, channels});

    ForwardPropagation forward_propagation(samples_number, &network);
    forward_propagation.set_cuda_graph(true);

    network.calculate_outputs_resident({input_view}, forward_propagation, true);
    network.calculate_outputs_resident({input_view}, forward_propagation, false);
    ASSERT_TRUE(forward_propagation.get_cuda_graph());

    const vector<float> reference =
        to_host(network.calculate_outputs_resident({input_view}, forward_propagation, false));

    // upload_parameters = true re-uploads into the buffers the graph already
    // captured, so the addresses do not move and the graph stays valid. It used
    // to be reset unconditionally here, which discarded the graph on every call
    // and left the argument's default -- true -- as the slow path.
    const vector<float> uploaded =
        to_host(network.calculate_outputs_resident({input_view}, forward_propagation, true));

    EXPECT_TRUE(forward_propagation.get_cuda_graph())
        << "re-uploading unchanged parameters discarded the captured CUDA graph";

    ASSERT_EQ(reference.size(), uploaded.size());
    for (size_t i = 0; i < reference.size(); ++i)
        EXPECT_NEAR(reference[i], uploaded[i], 1.0e-6f);
}

TEST_F(GpuComparison, ResidentInferenceReusesGraphAfterTemporaryInputChange)
{
    Configuration::instance().set(Device::CUDA, Type::FP32);
    Network network;
    add_dense_layers(network, {1, 1}, "Identity");
    network.set_parameters(VectorR::Ones(network.get_parameters_buffer_size())); // y = x + 1

    const DeviceBlock original(1, Type::FP32, 2.0f), temporary(1, Type::FP32, 5.0f);
    ForwardPropagation fp(1, &network);
    fp.set_cuda_graph(true);
    const auto run = [&](const DeviceBlock& input, bool upload = false)
    {
        return to_host(network.calculate_outputs_resident({input.view({1, 1})}, fp, upload));
    };

    // Host inputs run directly and leave capture available for resident inputs.
    MatrixR host = MatrixR::Constant(1, 1, 4.0f), output;
    const vector<TensorView> views{TensorView(host.data(), {1, 1})};
    network.calculate_outputs(views, fp, output);
    network.calculate_outputs(views, fp, output);
    EXPECT_FLOAT_EQ(output(0, 0), 5.0f);
    EXPECT_STREQ(fp.get_cuda_graph_status(), "warming");
    run(original, true);
    EXPECT_FALSE(fp.get_cuda_graph());
    ASSERT_EQ(run(original), vector<float>{3.0f});
    EXPECT_STREQ(fp.get_cuda_graph_status(), "captured");
    const auto graph = fp.get_cuda_graph();
    ASSERT_NE(graph, nullptr);

    network.calculate_outputs(views, fp, output);
    EXPECT_FLOAT_EQ(output(0, 0), 5.0f);
    network.calculate_outputs({original.view({1, 1})}, fp, output);
    EXPECT_FLOAT_EQ(output(0, 0), 3.0f);
    EXPECT_EQ(run(temporary), vector<float>{6.0f});
    EXPECT_EQ(fp.get_cuda_graph(), graph);
    // A replay would silently skip the layer's shape validation at this address.
    const TensorView reshaped = original.view({1, 1, 1});
    EXPECT_THROW(network.calculate_outputs_resident({reshaped}, fp, false), runtime_error);
    EXPECT_EQ(fp.get_cuda_graph(), graph);
    EXPECT_EQ(run(original), vector<float>{3.0f});
    EXPECT_EQ(fp.get_cuda_graph(), graph);

    Network other;
    EXPECT_THROW(other.calculate_outputs_resident({original.view({1, 1})}, fp, false), runtime_error);

    fp.set_cuda_graph(false);
    EXPECT_STREQ(fp.get_cuda_graph_status(), "off");
    EXPECT_FALSE(fp.get_cuda_graph());
    EXPECT_EQ(run(temporary), vector<float>{6.0f});
    fp.set_cuda_graph(true);
    run(original);
    EXPECT_FALSE(fp.get_cuda_graph());
    EXPECT_EQ(run(original), vector<float>{3.0f});
    EXPECT_TRUE(fp.get_cuda_graph());

    // Reject incompatible changes before replay or an upload can rebind the views.
    network.get_layer(0)->set_output_shape({2});
    EXPECT_THROW(run(original), runtime_error);
    EXPECT_THROW(run(original, true), runtime_error);
}

TEST_F(GpuComparison, ResidentInferenceGraphInvalidation)
{
    const Index samples_number = 4;
    const Index height = 32;
    const Index width = 32;
    const Index channels = 3;
    const Index classes_number = 5;

    Tensor4 inputs(samples_number, height, width, channels);
    inputs.setRandom();

    Configuration::instance().set(Device::CUDA, Type::FP32);
    ResNet network({height, width, channels}, {1, 1, 1, 1}, Shape{8, 16, 32, 64},
                   Shape{classes_number}, true);
    network.set_parameters_random();
    VectorR shifted_parameters = read_host_parameters(network);
    shifted_parameters.array() += 0.25f;

    const DeviceBlock device_inputs(inputs.data(), inputs.size());
    const TensorView input_view = device_inputs.view({samples_number, height, width, channels});

    ForwardPropagation forward_propagation(samples_number, &network);

    forward_propagation.set_cuda_graph(true);
    network.calculate_outputs_resident({input_view}, forward_propagation, true);
    const vector<float> first_outputs =
        to_host(network.calculate_outputs_resident({input_view}, forward_propagation, false));
    ASSERT_TRUE(forward_propagation.get_cuda_graph());

    network.set_parameters(shifted_parameters);

    // set_parameters moves the parameters version, so the next call drops the
    // graph and captures it again, and its replays read the new values.
    // Uploading parameters that did not change moves no version and keeps the
    // graph.
    network.calculate_outputs_resident({input_view}, forward_propagation, true);
    ASSERT_TRUE(forward_propagation.get_cuda_graph());
    EXPECT_EQ(forward_propagation.get_cuda_graph_versions(),
              (std::array<uint64_t, 2>{network.get_parameters_version(), network.get_states_version()}));

    // The reference comes from a propagation of its own with no graph, so it is
    // independent of whatever the graph under test does.
    ForwardPropagation eager_propagation(samples_number, &network);
    const vector<float> second_reference =
        to_host(network.calculate_outputs_resident({input_view}, eager_propagation, true));

    const vector<float> replayed =
        to_host(network.calculate_outputs_resident({input_view}, forward_propagation, false));

    ASSERT_TRUE(forward_propagation.get_cuda_graph());

    float max_change = 0.0f;
    for (size_t j = 0; j < first_outputs.size(); ++j)
        max_change = max(max_change, abs(first_outputs[j] - second_reference[j]));
    EXPECT_GT(max_change, 1.0e-4f);

    // The point of the test: after the parameter change, the graph captured
    // again gives the values that change implies, not the ones the first graph
    // was captured with.
    for (size_t j = 0; j < second_reference.size(); ++j)
        ASSERT_NEAR(second_reference[j], replayed[j], 1.0e-6f);

}

// Deploying a batch-normalized network for bf16 inference folds each batch
// normalization's scale into its convolution's weights, in place. The outputs
// must agree with the same network served from its bf16 mirror, where the
// graph applies the scale; must not move when the parameters are uploaded
// again, which relinks the weights without rewriting them; and a network
// recompiled afterwards must not inherit the fold.
TEST_F(GpuComparison, Bf16InferenceDeploymentFoldsBatchNormalizationIntoWeights)
{
    if (device::cuda_compute_capability() < 80)
        GTEST_SKIP() << "bf16 convolutions need compute capability 8.0.";

    const Index samples_number = 4;
    const Shape input_shape{32, 32, 3};

    set_seed(23);

    Tensor4 inputs = brightening_images(samples_number, input_shape);

    Configuration::instance().set(Device::CUDA, Type::BF16);
    // Glorot, not set_parameters_random: weights in [-1, 1] grow the
    // activations layer after layer until the outputs no longer depend on the
    // input, and a wrong fold would go unseen.
    ResNet mirrored_network(input_shape, {1, 1, 1, 1}, Shape{8, 16, 32, 64}, Shape{5}, true);
    mirrored_network.set_parameters_glorot();
    const VectorR parameters = read_host_parameters(mirrored_network);

    const VectorR states = random_batch_norm_states(mirrored_network);
    mirrored_network.set_states(states);

    const DeviceBlock device_inputs(inputs.data(), inputs.size());
    const TensorView input_view =
        device_inputs.view({samples_number, input_shape[0], input_shape[1], input_shape[2]});

    // The features the classifier reads, not its probabilities: a softmax over
    // five nearly equal logits squeezes any difference into the last bf16 step.
    const auto features_of = [&](Network& served)
    {
        ForwardPropagation forward_propagation(samples_number, &served);
        served.calculate_outputs_resident({input_view}, forward_propagation, true);
        const vector<float> host = to_host(forward_propagation.inputs[served.get_layers().size() - 1][0]);
        return VectorR(Map<const VectorR>(host.data(), Index(host.size())));
    };

    const VectorR mirrored = features_of(mirrored_network);

    // The input reaches the features: the darkest and brightest images differ.
    const Index features_number = mirrored.size() / samples_number;
    ASSERT_GT((mirrored.head(features_number) - mirrored.tail(features_number)).cwiseAbs().maxCoeff(),
              1.0e-1f);

    // Deployment needs the fp32 master still on the host, as a network has it
    // before its first pass on the device.
    ResNet network(input_shape, {1, 1, 1, 1}, Shape{8, 16, 32, 64}, Shape{5}, true);
    network.set_parameters(parameters);
    network.set_states(states);
    network.upload_parameters_for_inference();
    const VectorR deployed = features_of(network);
    const VectorR uploaded_again = features_of(network);

    // The weights took the scale: only the folded pass may read them now.
    ForwardPropagation training_propagation(samples_number, &network);
    try
    {
        network.forward_propagate({input_view}, training_propagation, ForwardPropagationMode::Training);
        ADD_FAILURE() << "a training pass ran on weights that carry the batch normalization scale";
    }
    catch (const exception& error)
    {
        EXPECT_NE(string(error.what()).find("folded in"), string::npos) << error.what();
    }

    // Differences as a fraction of the largest feature.
    const float largest = mirrored.cwiseAbs().maxCoeff();
    const auto difference = [&](const VectorR& other)
    {
        return (mirrored - other).cwiseAbs().maxCoeff() / largest;
    };

    const float deployment_error = difference(deployed);
    cout << "bf16 deployment with batch normalization in the weights vs bf16 mirror: "
         << deployment_error << " of the largest feature\n";

    // Rounding the scaled weights to bf16 again and adding the shift in bf16
    // move the features by about one bf16 step, 6e-3 of the largest; a scale
    // left out of the weights, or applied twice, moves them by the scale
    // itself, between 0.8 and 1.4 here.
    EXPECT_LT(deployment_error, 3.0e-2f);
    EXPECT_EQ((deployed - uploaded_again).cwiseAbs().maxCoeff(), 0.0f);

    network.compile();
    network.set_parameters(parameters);
    network.set_states(states);
    EXPECT_LT(difference(features_of(network)), 3.0e-2f);
}

TEST_F(GpuComparison, ForecastingRecurrentForward)
{
    const Index samples_number = 7;
    const Index past = 5;
    const Index features = 3;

    Tensor3 inputs(samples_number, past, features);
    inputs.setRandom();

    Configuration::instance().set(Device::CPU, Type::FP32);
    ForecastingNetwork cpu_network({past, features}, {6, 5}, {1});
    cpu_network.set_parameters_random();
    const VectorR parameters = read_host_parameters(cpu_network);
    const MatrixR cpu_outputs = cpu_network.calculate_outputs(inputs);

    Configuration::instance().set(Device::CUDA, Type::FP32);
    ForecastingNetwork gpu_network({past, features}, {6, 5}, {1});
    gpu_network.set_parameters(parameters);
    const MatrixR gpu_outputs = gpu_network.calculate_outputs(inputs);

    ASSERT_EQ(cpu_outputs.rows(), gpu_outputs.rows());
    ASSERT_EQ(cpu_outputs.cols(), gpu_outputs.cols());
    EXPECT_LT(relative_difference(cpu_outputs, gpu_outputs), 1.0e-3f);
}

TEST_F(GpuComparison, RecurrentExecutionStateIsPropagationOwned)
{
    Configuration::instance().set(Device::CUDA, Type::FP32);

    Network network;
    network.add_layer(make_unique<Recurrent>(Shape{4, 3}, Shape{5}, "Tanh"));
    network.compile();
    network.set_parameters_random();

    Tensor3 inputs(2, 4, 3);
    inputs.setRandom();
    const vector<TensorView> input_views = {
        TensorView(inputs.data(), {2, 4, 3})
    };

    ForwardPropagation first(2, &network);
    ForwardPropagation second(2, &network);

    network.forward_propagate(input_views, first, ForwardPropagationMode::Training);
    network.forward_propagate(input_views, second, ForwardPropagationMode::Training);

    ASSERT_EQ(first.layer_state_storage.size(), 1);
    ASSERT_EQ(second.layer_state_storage.size(), 1);
    EXPECT_FALSE(first.layer_state_storage[0].empty());
    EXPECT_FALSE(second.layer_state_storage[0].empty());
    EXPECT_EQ(first.layer_state_storage[0].get_device(), Device::CUDA);
    EXPECT_NE(first.layer_state_storage[0].data(),
              second.layer_state_storage[0].data());
}

TEST_F(GpuComparison, RnnDescriptorCacheSupportsConcurrentMixedBatches)
{
    constexpr Index time_steps = 4;
    constexpr Index input_features = 3;
    constexpr Index output_features = 5;

    Tensor3 first_inputs(2, time_steps, input_features);
    Tensor3 second_inputs(5, time_steps, input_features);
    first_inputs.setRandom();
    second_inputs.setRandom();

    {
        SCOPED_TRACE("Recurrent");
        const auto build_network = [&](Network& network)
        {
            network.add_layer(make_unique<Recurrent>(
                                  Shape{time_steps, input_features},
                                  Shape{output_features}, "Tanh"),
                              {-1});
            network.compile();
        };
        expect_concurrent_gpu_outputs(first_inputs, second_inputs, build_network);
    }

    {
        SCOPED_TRACE("LSTM");
        const auto build_network = [&](Network& network)
        {
            network.add_layer(make_unique<LSTM>(
                                  Shape{time_steps, input_features},
                                  Shape{output_features}, "Tanh", "Sigmoid"),
                              {-1});
            network.compile();
        };
        expect_concurrent_gpu_outputs(first_inputs, second_inputs, build_network);
    }
}

// Long inference sequences run in spans that carry the LSTM state from one to
// the next (inference_span_steps in cudnn_rnn.cpp). A 1 MiB budget cuts this
// sequence into spans of two steps; the outputs must still be the CPU's.
// Batch 512 keeps cuDNN off its persistent algorithm, which never spans.
TEST_F(GpuComparison, LstmInferenceSpansMatchCpu)
{
    const Index samples_number = 512;
    const Index time_steps = 32;
    const Index input_features = 4;
    const Index neurons = 64;

    Tensor3 inputs(samples_number, time_steps, input_features);
    inputs.setRandom();

    const opennn_test::ScopedEnvironmentVariable span_budget("OPENNN_RNN_SPAN_MB", "1");
    const opennn_test::ScopedProfiler profiling;

    for (const bool return_sequences : {false, true})
    {
        SCOPED_TRACE(return_sequences ? "sequences" : "last step");
        const auto build = [&](Network& network)
        {
            auto layer = make_unique<LSTM>(Shape{time_steps, input_features}, Shape{neurons});
            layer->set_return_sequences(return_sequences);
            network.add_layer(std::move(layer));
            network.compile();
        };

        Configuration::instance().set(Device::CPU, Type::FP32);
        Network cpu_network;
        build(cpu_network);
        cpu_network.set_parameters_random();
        const VectorR parameters = read_host_parameters(cpu_network);
        const MatrixR cpu_outputs = cpu_network.calculate_outputs(inputs);

        Configuration::instance().set(Device::CUDA, Type::FP32);
        Network gpu_network;
        build(gpu_network);
        gpu_network.set_parameters(parameters);
        const long spans = profiler::stats().call_count("rnn:inference_spans");
        const MatrixR gpu_outputs = gpu_network.calculate_outputs(inputs);

        EXPECT_GT(profiler::stats().call_count("rnn:inference_spans"), spans);
        ASSERT_EQ(cpu_outputs.rows(), gpu_outputs.rows());
        ASSERT_EQ(cpu_outputs.cols(), gpu_outputs.cols());
        EXPECT_LT(relative_difference(cpu_outputs, gpu_outputs), 1.0e-3f);
    }
}

TEST_F(GpuComparison, ForecastingLstmForward)
{
    const Index samples_number = 7;
    const Index past = 5;
    const Index features = 3;

    Tensor3 inputs(samples_number, past, features);
    inputs.setRandom();

    Configuration::instance().set(Device::CPU, Type::FP32);
    ForecastingNetwork cpu_network({past, features}, {6, 5}, {1}, ForecastingNetwork::Cell::LSTM);
    cpu_network.set_parameters_random();
    const VectorR parameters = read_host_parameters(cpu_network);
    const MatrixR cpu_outputs = cpu_network.calculate_outputs(inputs);

    Configuration::instance().set(Device::CUDA, Type::FP32);
    ForecastingNetwork gpu_network({past, features}, {6, 5}, {1}, ForecastingNetwork::Cell::LSTM);
    gpu_network.set_parameters(parameters);
    const MatrixR gpu_outputs = gpu_network.calculate_outputs(inputs);

    ASSERT_EQ(cpu_outputs.rows(), gpu_outputs.rows());
    ASSERT_EQ(cpu_outputs.cols(), gpu_outputs.cols());
    EXPECT_LT(relative_difference(cpu_outputs, gpu_outputs), 1.0e-3f);
}

TEST_F(GpuComparison, ForecastingRecurrentAndLstmBf16Forward)
{
    // cuDNN took BFLOAT16 in its RNN API later than elsewhere; on a runtime
    // without it every math type and precision is rejected, and there is no
    // FP32 fallback inside the driver to degrade to.
    if (!cudnn_rnn_supports_bf16())
        GTEST_SKIP() << "cuDNN " << cudnnGetVersion()
                     << " has no BFLOAT16 recurrent support";

    constexpr Index samples_number = 7;
    constexpr Index past = 5;
    constexpr Index features = 3;

    Tensor3 inputs(samples_number, past, features);
    inputs.setRandom();

    const auto compare = [&](ForecastingNetwork::Cell cell)
    {
        Configuration::instance().set(Device::CPU, Type::FP32);
        ForecastingNetwork cpu({past, features}, {6, 5}, {1}, cell);
        cpu.set_parameters_random();
        const VectorR parameters = read_host_parameters(cpu);
        const MatrixR reference = cpu.calculate_outputs(inputs);

        Configuration::instance().set(Device::CUDA, Type::BF16);
        ForecastingNetwork gpu({past, features}, {6, 5}, {1}, cell);
        gpu.set_parameters(parameters);
        const MatrixR actual = gpu.calculate_outputs(inputs);

        EXPECT_LT(relative_difference(reference, actual), 5.0e-2f);
    };

    compare(ForecastingNetwork::Cell::Recurrent);
    compare(ForecastingNetwork::Cell::LSTM);
}

// The cuDNN RNN keeps a descriptor, a weight space and three shape slots alive
// across calls and rebuilds parts of them when the shape changes. Every other
// RNN test drives one configuration once, so nothing covered the transitions:
// this cycles one network through batch sizes that straddle the boundaries the
// setup keys on, returning to sizes already seen so cached slots are reused
// rather than only created, and checks every call against the CPU.
//
// What it does NOT catch, and this was measured rather than assumed: the stale
// recurrent-bias holes fixed in ebc6cb14e. Reintroduce that bug and this test
// still passes, because it needs a pooled buffer that is both already large
// enough to skip the growth path and dirty, and a growing shape cycle supplies
// neither. That class is caught by OPENNN_DEVICE_POISON=1, not by a functional
// test -- which is the argument for putting the poison mode in CI.
TEST_F(GpuComparison, RnnStateSurvivesRepeatedShapeChanges)
{
    constexpr Index past = 5;
    constexpr Index features = 3;

    // An LSTM descriptor keeps the bias mode and math type of the batch it was
    // built for, and is rebuilt when a batch cannot use its algorithm. At
    // width 6 the persistent algorithm serves the batches below 512 until 600
    // rebuilds the descriptor on the standard one, which then serves the
    // rest. At width 136, too wide for the persistent one, a first batch of 2
    // builds double biases and default math for every batch, a first batch of
    // 70 single biases and tensor-op math. Each cycle returns to sizes already
    // seen so cached slots are reused, not just created.
    const vector<Index> batch_cycle = {2, 70, 5, 2, 96, 600, 70, 2};
    const vector<Index> mid_batch_first_cycle = {70, 2, 5, 96, 600, 70, 2};

    const auto check = [&](ForecastingNetwork::Cell cell, const Shape& widths,
                           const vector<Index>& cycle, float tolerance)
    {
        SCOPED_TRACE(cell == ForecastingNetwork::Cell::LSTM ? "LSTM" : "Recurrent");
        SCOPED_TRACE("first width " + to_string(widths[0]));

        Configuration::instance().set(Device::CPU, Type::FP32);
        ForecastingNetwork cpu({past, features}, widths, {1}, cell);
        cpu.set_parameters_random();
        const VectorR parameters = read_host_parameters(cpu);

        Configuration::instance().set(Device::CUDA, Type::FP32);
        ForecastingNetwork gpu({past, features}, widths, {1}, cell);
        gpu.set_parameters(parameters);
        gpu.copy_parameters_device();

        for (size_t step = 0; step < cycle.size(); ++step)
        {
            const Index batch_size = cycle[step];

            SCOPED_TRACE("step " + to_string(step) + ", batch " + to_string(batch_size));

            Tensor3 inputs(batch_size, past, features);
            inputs.setRandom();

            // No Configuration::set here: each network resolved its device at
            // compile() and setting it again only warns.
            const MatrixR reference = cpu.calculate_outputs(inputs);
            const MatrixR actual = gpu.calculate_outputs(inputs);

            EXPECT_LT(relative_difference(reference, actual), tolerance);
        }
    };

    check(ForecastingNetwork::Cell::Recurrent, {6, 5}, batch_cycle, 1.0e-3f);
    check(ForecastingNetwork::Cell::LSTM, {6, 5}, batch_cycle, 1.0e-3f);
    // Tensor-op math may convert FP32 operands to a narrower format.
    check(ForecastingNetwork::Cell::LSTM, {136, 5}, batch_cycle, 5.0e-3f);
    check(ForecastingNetwork::Cell::LSTM, {136, 5}, mid_batch_first_cycle, 5.0e-3f);
}


TEST_F(GpuComparison, ForecastingRecurrentGradient)
{
    set_seed(7);
    TabularDataset dataset(30, {2}, {1});
    dataset.set_data_random();
    dataset.configure_forecasting(5);
    dataset.set_sample_roles("Training");

    ForecastingNetwork cpu_network(dataset.get_input_shape(), {6, 5}, dataset.get_target_shape());
    cpu_network.set_parameters_random();
    const VectorR parameters = read_host_parameters(cpu_network);

    Loss cpu_loss(&cpu_network, &dataset);
    const VectorR cpu_gradient = calculate_gradient(cpu_loss);

    Configuration::instance().set(Device::CUDA, Type::FP32);
    ForecastingNetwork gpu_network(dataset.get_input_shape(), {6, 5}, dataset.get_target_shape());
    gpu_network.set_parameters(parameters);

    Loss gpu_loss(&gpu_network, &dataset);
    const VectorR gpu_gradient = calculate_gradient(gpu_loss);

    ASSERT_EQ(cpu_gradient.size(), gpu_gradient.size());
    EXPECT_LT(relative_difference(cpu_gradient, gpu_gradient), 1.0e-3f);
}

TEST_F(GpuComparison, ForecastingLstmGradient)
{
    set_seed(7);
    TabularDataset dataset(30, {2}, {1});
    dataset.set_data_random();
    dataset.configure_forecasting(5);
    dataset.set_sample_roles("Training");

    ForecastingNetwork cpu_network(dataset.get_input_shape(), {6, 5}, dataset.get_target_shape(), ForecastingNetwork::Cell::LSTM);
    cpu_network.set_parameters_random();
    const VectorR parameters = read_host_parameters(cpu_network);

    Loss cpu_loss(&cpu_network, &dataset);
    const VectorR cpu_gradient = calculate_gradient(cpu_loss);

    Configuration::instance().set(Device::CUDA, Type::FP32);
    ForecastingNetwork gpu_network(dataset.get_input_shape(), {6, 5}, dataset.get_target_shape(), ForecastingNetwork::Cell::LSTM);
    gpu_network.set_parameters(parameters);

    Loss gpu_loss(&gpu_network, &dataset);
    const VectorR gpu_gradient = calculate_gradient(gpu_loss);

    ASSERT_EQ(cpu_gradient.size(), gpu_gradient.size());
    EXPECT_LT(relative_difference(cpu_gradient, gpu_gradient), 1.0e-3f);
}

TEST_F(GpuComparison, StackedLstmGradientMatchesNumerical)
{
    // On CUDA neither LSTM's backward reads its input or its output, so the
    // scaled input and the first LSTM's output are released once read forward.
    // The numerical reference is a CPU finite difference, so the network is
    // built on the CPU first and its parameters copied to the GPU one verbatim.
    set_seed(7);
    TabularDataset dataset(30, {2}, {1});
    dataset.set_data_random();
    dataset.configure_forecasting(5);
    dataset.set_sample_roles("Training");

    Configuration::instance().set(Device::CPU, Type::FP32);
    ForecastingNetwork cpu_network(dataset.get_input_shape(), {6, 5}, dataset.get_target_shape(), ForecastingNetwork::Cell::LSTM);
    cpu_network.set_parameters_random();
    const VectorR parameters = read_host_parameters(cpu_network);

    Loss cpu_loss(&cpu_network, &dataset);
    const VectorR numerical_gradient = calculate_numerical_gradient(cpu_loss);

    Configuration::instance().set(Device::CUDA, Type::FP32);
    ForecastingNetwork gpu_network(dataset.get_input_shape(), {6, 5}, dataset.get_target_shape(), ForecastingNetwork::Cell::LSTM);
    gpu_network.set_parameters(parameters);

    Loss gpu_loss(&gpu_network, &dataset);
    const VectorR gpu_gradient = calculate_gradient(gpu_loss);

    ASSERT_EQ(gpu_gradient.size(), numerical_gradient.size());
    EXPECT_LT(relative_difference(numerical_gradient, gpu_gradient), 2.0e-3f);
}

TEST_F(GpuComparison, ForecastingRecurrentAndLstmBf16Gradient)
{
    // cuDNN took BFLOAT16 in its RNN API later than elsewhere; on a runtime
    // without it every math type and precision is rejected, and there is no
    // FP32 fallback inside the driver to degrade to.
    if (!cudnn_rnn_supports_bf16())
        GTEST_SKIP() << "cuDNN " << cudnnGetVersion()
                     << " has no BFLOAT16 recurrent support";

    set_seed(17);
    TabularDataset dataset(30, {2}, {1});
    dataset.set_data_random();
    dataset.configure_forecasting(5);
    dataset.set_sample_roles("Training");

    const auto compare = [&](ForecastingNetwork::Cell cell)
    {
        Configuration::instance().set(Device::CPU, Type::FP32);
        ForecastingNetwork cpu(dataset.get_input_shape(), {6, 5}, dataset.get_target_shape(), cell);
        cpu.set_parameters_random();
        const VectorR parameters = read_host_parameters(cpu);
        Loss cpu_loss(&cpu, &dataset);
        const VectorR reference = calculate_gradient(cpu_loss);

        Configuration::instance().set(Device::CUDA, Type::BF16);
        ForecastingNetwork gpu(dataset.get_input_shape(), {6, 5}, dataset.get_target_shape(), cell);
        gpu.set_parameters(parameters);
        Loss gpu_loss(&gpu, &dataset);
        const VectorR actual = calculate_gradient(gpu_loss);

        ASSERT_EQ(reference.size(), actual.size());
        EXPECT_LT(relative_difference(reference, actual), 1.0e-1f);
    };

    compare(ForecastingNetwork::Cell::Recurrent);
    compare(ForecastingNetwork::Cell::LSTM);
}

TEST_F(GpuComparison, ForecastingLstmFusedGradient)
{
    set_seed(11);
    TabularDataset dataset(40, {2}, {1});
    dataset.set_data_random();
    dataset.configure_forecasting(6);
    dataset.set_sample_roles("Training");

    ForecastingNetwork cpu_network(dataset.get_input_shape(), {64}, dataset.get_target_shape(), ForecastingNetwork::Cell::LSTM);
    cpu_network.set_parameters_random();
    const VectorR parameters = read_host_parameters(cpu_network);

    Loss cpu_loss(&cpu_network, &dataset);
    const VectorR cpu_gradient = calculate_gradient(cpu_loss);

    Configuration::instance().set(Device::CUDA, Type::FP32);
    ForecastingNetwork gpu_network(dataset.get_input_shape(), {64}, dataset.get_target_shape(), ForecastingNetwork::Cell::LSTM);
    gpu_network.set_parameters(parameters);

    Loss gpu_loss(&gpu_network, &dataset);
    const VectorR gpu_gradient = calculate_gradient(gpu_loss);

    ASSERT_EQ(cpu_gradient.size(), gpu_gradient.size());
    EXPECT_LT(relative_difference(cpu_gradient, gpu_gradient), 1.0e-3f);
}

TEST_F(GpuComparison, ForecastingRecurrentWideGradient)
{
    set_seed(11);
    TabularDataset dataset(40, {2}, {1});
    dataset.set_data_random();
    dataset.configure_forecasting(6);
    dataset.set_sample_roles("Training");

    ForecastingNetwork cpu_network(dataset.get_input_shape(), {64}, dataset.get_target_shape());
    cpu_network.set_parameters_random();
    const VectorR parameters = read_host_parameters(cpu_network);

    Loss cpu_loss(&cpu_network, &dataset);
    const VectorR cpu_gradient = calculate_gradient(cpu_loss);

    Configuration::instance().set(Device::CUDA, Type::FP32);
    ForecastingNetwork gpu_network(dataset.get_input_shape(), {64}, dataset.get_target_shape());
    gpu_network.set_parameters(parameters);

    Loss gpu_loss(&gpu_network, &dataset);
    const VectorR gpu_gradient = calculate_gradient(gpu_loss);

    ASSERT_EQ(cpu_gradient.size(), gpu_gradient.size());
    EXPECT_LT(relative_difference(cpu_gradient, gpu_gradient), 1.0e-3f);
}

// The whole encoder-decoder training gradient: CPU against the numerical
// gradient, and GPU against CPU (the residual fan-outs fold one consumer's
// delta into the other's GEMM on both devices, the GPU through cuBLASLt's C).
static void write_transformer_gradient_corpus(const string& file_path)
{
    string content;
    for (Index sample = 0; sample < 4; ++sample)
    {
        for (Index token = 0; token < 4; ++token)
            content += "w" + to_string((sample * 3 + token * 5) % 9) + (token + 1 < 4 ? " " : "");
        content += "\t";
        for (Index token = 0; token < 3; ++token)
            content += "t" + to_string((sample * 2 + token * 3) % 7) + (token + 1 < 3 ? " " : "");
        content += "\n";
    }
    ofstream out(file_path);
    out << content;
}

static VectorR transformer_training_gradient(Device device, const string& corpus,
                                             const VectorR* parameters, VectorR* parameters_out,
                                             VectorR* numerical_out, Index layers_number = 1,
                                             Index width = 8, Index heads = 2, Index ff = 16)
{
    Configuration::instance().set(device, Type::FP32);
    set_seed(7);
    TextDataset dataset({.task = TextDataset::Task::SequenceToSequence});
    dataset.read_txt(corpus);
    dataset.set_display(false);
    dataset.split_samples(1.0f, 0.0f, 0.0f);

    Transformer transformer(dataset.get_shape("Input")[0], dataset.get_shape("Decoder")[0],
                            dataset.get_vocabulary_size(), dataset.get_vocabulary_size(VariableRole::Target),
                            width, heads, ff, layers_number);
    transformer.set_dropout_rate(0.0f);
    transformer.set_attention_sdpa_min_sequence_length(1 << 20);   // unfused attention on both devices
    if (parameters) transformer.set_parameters(*parameters);
    else            transformer.set_parameters_random();
    if (parameters_out) *parameters_out = read_host_parameters(transformer);

    Loss loss(&transformer, &dataset);
    loss.set_error(Loss::Error::CrossEntropy3d);

    if (numerical_out) *numerical_out = calculate_numerical_gradient(loss);
    return calculate_gradient(loss);
}

TEST_F(GpuComparison, TransformerTrainingGradient)
{
    const string corpus = (filesystem::temp_directory_path() / "opennn_gpu_transformer_gradient.txt").string();
    write_transformer_gradient_corpus(corpus);

    VectorR parameters, numerical;
    const VectorR cpu_gradient = transformer_training_gradient(Device::CPU, corpus, nullptr, &parameters, &numerical);
    EXPECT_LT((cpu_gradient - numerical).array().abs().maxCoeff(), 2.0e-3f)
        << "CPU transformer gradient differs from the numerical one";

    const VectorR gpu_gradient = transformer_training_gradient(Device::CUDA, corpus, &parameters, nullptr, nullptr);
    ASSERT_EQ(gpu_gradient.size(), cpu_gradient.size());
    EXPECT_LT(relative_difference(cpu_gradient, gpu_gradient), 1.0e-3f);

    filesystem::remove(corpus);
}

TEST_F(GpuComparison, DeepTransformerTrainingGradientMatchesCpu)
{
    const string corpus = (filesystem::temp_directory_path()
        / "opennn_gpu_deep_transformer_gradient.txt").string();
    write_transformer_gradient_corpus(corpus);

    VectorR parameters;
    const VectorR cpu_gradient = transformer_training_gradient(
        Device::CPU, corpus, nullptr, &parameters, nullptr, 6);
    const VectorR gpu_gradient = transformer_training_gradient(
        Device::CUDA, corpus, &parameters, nullptr, nullptr, 6);
    ASSERT_EQ(gpu_gradient.size(), cpu_gradient.size());
    EXPECT_LT(relative_difference(cpu_gradient, gpu_gradient), 1.0e-3f);

    filesystem::remove(corpus);
}

static void write_long_ragged_transformer_corpus(const string& corpus)
{
    ofstream out(corpus);
    for (Index sample = 0; sample < 4; ++sample)
    {
        const Index source_length = sample == 0 ? 130 : sample == 1 ? 127 : sample == 2 ? 65 : 3;
        const Index target_length = sample == 0 ? 129 : sample == 1 ? 70 : sample == 2 ? 5 : 128;
        for (Index token = 0; token < source_length; ++token)
            out << "w" << (sample * 3 + token * 5) % 13
                << (token + 1 < source_length ? " " : "");
        out << '\t';
        for (Index token = 0; token < target_length; ++token)
            out << "t" << (sample * 2 + token * 3) % 11
                << (token + 1 < target_length ? " " : "");
        out << '\n';
    }
    out.close();
}

TEST_F(GpuComparison, DeepPaddedTransformerTrainingGradientMatchesCpu)
{
    const string corpus = (filesystem::temp_directory_path()
        / "opennn_gpu_deep_padded_transformer_gradient.txt").string();
    write_long_ragged_transformer_corpus(corpus);

    VectorR parameters;
    const VectorR cpu_gradient = transformer_training_gradient(
        Device::CPU, corpus, nullptr, &parameters, nullptr, 6);
    const VectorR gpu_gradient = transformer_training_gradient(
        Device::CUDA, corpus, &parameters, nullptr, nullptr, 6);
    ASSERT_EQ(gpu_gradient.size(), cpu_gradient.size());
    EXPECT_LT(relative_difference(cpu_gradient, gpu_gradient), 1.0e-3f);

    filesystem::remove(corpus);
}

TEST_F(GpuComparison, WidePaddedTransformerTrainingGradientMatchesCpu)
{
    const string corpus = (filesystem::temp_directory_path()
        / "opennn_gpu_wide_padded_transformer_gradient.txt").string();
    write_long_ragged_transformer_corpus(corpus);

    VectorR parameters;
    const VectorR cpu_gradient = transformer_training_gradient(
        Device::CPU, corpus, nullptr, &parameters, nullptr, 1, 128, 8, 256);
    const VectorR gpu_gradient = transformer_training_gradient(
        Device::CUDA, corpus, &parameters, nullptr, nullptr, 1, 128, 8, 256);
    ASSERT_EQ(gpu_gradient.size(), cpu_gradient.size());
    EXPECT_LT(relative_difference(cpu_gradient, gpu_gradient), 5.0e-3f);

    filesystem::remove(corpus);
}

static VectorR train_long_ragged_transformer(Device device, const string& corpus,
                                             const VectorR* parameters, VectorR* initial_parameters)
{
    Configuration::instance().set(device, Type::FP32);
    set_seed(7);
    TextDataset dataset({.task = TextDataset::Task::SequenceToSequence});
    dataset.read_txt(corpus);
    dataset.set_display(false);
    dataset.split_samples(1.0f, 0.0f, 0.0f);

    Transformer transformer(dataset.get_shape("Input")[0], dataset.get_shape("Decoder")[0],
                            dataset.get_vocabulary_size(), dataset.get_vocabulary_size(VariableRole::Target),
                            8, 2, 16, 6);
    transformer.set_dropout_rate(0.0f);
    transformer.set_attention_sdpa_min_sequence_length(1 << 20);
    if (parameters) transformer.set_parameters(*parameters);
    else transformer.set_parameters_random();
    if (initial_parameters) *initial_parameters = read_host_parameters(transformer);

    Training training(&transformer, &dataset);
    training.set_loss("CrossEntropyError3d");
    training.get_loss()->set_regularization("NoRegularization");
    training.set_optimization_algorithm("Adam");
    auto* optimizer = dynamic_cast<Adam*>(training.get_optimization_algorithm());
    optimizer->set_learning_rate(1.0e-4f);
    optimizer->set_beta_1(0.9f);
    optimizer->set_beta_2(0.999f);
    optimizer->set_bf16_first_moment(false);
    optimizer->set_batch_size(4);
    optimizer->set_maximum_epochs(10);
    optimizer->set_maximum_time(numeric_limits<float>::max());
    optimizer->set_loss_goal(-numeric_limits<float>::max());
    optimizer->set_restore_best(false);
    optimizer->set_gradient_clip_norm(0.0f);
    optimizer->set_shuffle(false);
    optimizer->set_cuda_graph(false);
    optimizer->set_display(false);
    Index completed = 0;
    optimizer->post_epoch_callback = [&](Index, float, float, Network*) { ++completed; };
    training.train();
    if (completed != 10) throw runtime_error("Padded Transformer Adam stopped before ten epochs");
    return read_host_parameters(transformer);
}

TEST_F(GpuComparison, DeepPaddedTransformerAdamMatchesCpu)
{
    const string corpus = (filesystem::temp_directory_path()
        / "opennn_gpu_deep_padded_transformer_adam.txt").string();
    write_long_ragged_transformer_corpus(corpus);

    VectorR parameters;
    const VectorR cpu_result = train_long_ragged_transformer(
        Device::CPU, corpus, nullptr, &parameters);
    const VectorR gpu_result = train_long_ragged_transformer(
        Device::CUDA, corpus, &parameters, nullptr);
    ASSERT_EQ(gpu_result.size(), cpu_result.size());
    ASSERT_TRUE(cpu_result.allFinite());
    ASSERT_TRUE(gpu_result.allFinite());
    EXPECT_GT(relative_difference(parameters, cpu_result), 1.0e-5f);
    EXPECT_LT(relative_difference(cpu_result, gpu_result), 1.0e-2f);

    filesystem::remove(corpus);
}

// FlashAttention-2 against cuDNN's fused attention, over a transformer whose
// samples are of different lengths: every encoder self-attention and every
// cross-attention in it runs the FA2 rung over a padded batch, and every
// decoder self-attention stays on cuDNN, because a causal mask and a padded
// batch are the one combination FA2 anchors differently (see
// core/cuda/flash_attention.cuh). Two bf16 attention kernels do not agree to
// the last bit, so what this checks is a gradient of the same shape and size,
// which a mask read the wrong way, a stride crossed or a log-sum-exp the
// backward could not use would all miss by far more.
static void write_ragged_transformer_corpus(const string& file_path)
{
    ofstream out(file_path);
    for (Index sample = 0; sample < 4; ++sample)
    {
        const Index input_tokens = 4 - sample % 3;      // 4, 3, 2, 4
        const Index target_tokens = 3 - sample % 2;     // 3, 2, 3, 2

        for (Index token = 0; token < input_tokens; ++token)
            out << "w" << (sample * 3 + token * 5) % 9 << (token + 1 < input_tokens ? " " : "");
        out << "\t";
        for (Index token = 0; token < target_tokens; ++token)
            out << "t" << (sample * 2 + token * 3) % 7 << (token + 1 < target_tokens ? " " : "");
        out << "\n";
    }
}

static VectorR fused_transformer_gradient(const string& corpus, device::AttentionRung rung,
                                          const VectorR* parameters, VectorR* parameters_out)
{
    Configuration::instance().set(Device::CUDA, Type::FP32);
    set_seed(7);
    TextDataset dataset({.task = TextDataset::Task::SequenceToSequence});
    dataset.read_txt(corpus);
    dataset.set_display(false);
    dataset.split_samples(1.0f, 0.0f, 0.0f);

    // Head dimension 32 is one FA2 ships a kernel for; 64 over two heads is how
    // this transformer gets there.
    Transformer transformer(dataset.get_shape("Input")[0], dataset.get_shape("Decoder")[0],
                            dataset.get_vocabulary_size(), dataset.get_vocabulary_size(VariableRole::Target),
                            64, 2, 16, 1);
    transformer.set_dropout_rate(0.0f);
    transformer.set_attention_sdpa_min_sequence_length(1);   // fused attention on both rungs

    if (parameters) transformer.set_parameters(*parameters);
    else            transformer.set_parameters_random();
    if (parameters_out) *parameters_out = read_host_parameters(transformer);

    Loss loss(&transformer, &dataset);
    loss.set_error(Loss::Error::CrossEntropy3d);

    // Restored however this leaves, so a failure here does not pin the rung for
    // every test that runs after it.
    struct RestoreRung
    {
        device::AttentionRung previous = device::rung<device::AttentionRung>();
        ~RestoreRung() { device::set_rung(previous); }
    } restore;

    device::set_rung(rung);

    return calculate_gradient(loss);
}

TEST_F(GpuComparison, FlashAttentionRungMatchesCudnnAttention)
{
    // Whether this build has a kernel here at all: what applies() reads of a
    // problem this small is the head dimension, the device and the mask.
    const flash_attention::Problem probe{
        .batch = 1, .heads = 1,
        .query_sequence_length = 1, .source_sequence_length = 1,
        .head_dimension = 32,
        .causal = false, .scale = 1.0f
    };

    if (!flash_attention::applies(probe))
        GTEST_SKIP() << "this build has no FlashAttention-2 kernel for this device";

    const string corpus = (filesystem::temp_directory_path() / "opennn_flash_attention_rung.txt").string();
    write_ragged_transformer_corpus(corpus);

    VectorR parameters;
    const Index before = flash_attention::call_count();
    const VectorR flash_gradient = fused_transformer_gradient(corpus, device::AttentionRung::Auto,
                                                              nullptr, &parameters);
    EXPECT_GT(flash_attention::call_count(), before)
        << "the FlashAttention rung never ran, so this test compared cuDNN with itself";

    const VectorR cudnn_gradient = fused_transformer_gradient(corpus, device::AttentionRung::CudnnGraph,
                                                              &parameters, nullptr);

    ASSERT_EQ(flash_gradient.size(), cudnn_gradient.size());
    EXPECT_LT(relative_difference(cudnn_gradient, flash_gradient), 5.0e-2f);

    filesystem::remove(corpus);
}

// The dense single-output backward does the input delta, the weight gradient
// and the producing ReLU's derivative in one pass. Correctness is covered by the
// gradient tests; what this one guards is that the fast path is still taken -
// dropping it costs 5-9% on the HIGGS benchmark and changes no result, so
// nothing else would notice.
TEST_F(GpuComparison, DenseSingleOutputBackwardFoldsProducerRelu)
{
    const Index samples_number = 16;
    const Index inputs_number = 28;
    const Index hidden_number = 1024;   // 32 lanes x whole 16-byte vectors

    Configuration::instance().set(Device::CUDA, Type::FP32);

    TabularDataset dataset(samples_number, {inputs_number}, {1});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    Network network;
    network.add_layer(make_unique<opennn::Dense>(Shape{inputs_number}, Shape{hidden_number}, "ReLU"));
    network.add_layer(make_unique<opennn::Dense>(Shape{hidden_number}, Shape{1}, "Sigmoid"));
    network.compile();
    network.set_parameters_random();

    const auto* output_layer = dynamic_cast<const opennn::Dense*>(network.get_layers()[1].get());
    ASSERT_NE(output_layer, nullptr);
    EXPECT_TRUE(output_layer->single_output_relu_fusion_wired())
        << "the single-output layer no longer absorbs the ReLU backward of its producer";

    Loss loss(&network, &dataset);

    Batch batch(samples_number, &dataset, network.get_config());
    batch.fill(dataset.get_sample_indices("Training"), dataset.get_feature_selection());
    batch.upload_to_device_batch_async(batch, device::get_transfer_stream());
    batch.wait_h2d_complete();

    ForwardPropagation forward_propagation(samples_number, &network);
    BackPropagation back_propagation(samples_number, loss);

    network.forward_propagate(batch.get_inputs(), forward_propagation, ForwardPropagationMode::Training);
    loss.back_propagate(batch, forward_propagation, back_propagation);

    // The consumer reports the fold through the producer's per-layer ReLU
    // flag, which the producer's activation backward reads to stay out.
    EXPECT_NE(forward_propagation.relu_backward_by_layer[0], opennn::ReluBackward::Pending)
        << "the one-pass backward ran but did not report the fold, so the ReLU "
           "backward of layer 0 ran a second time over the same tensor";

    // A layer with more than one output keeps the general path.
    Network wide;
    wide.add_layer(make_unique<opennn::Dense>(Shape{inputs_number}, Shape{hidden_number}, "ReLU"));
    wide.add_layer(make_unique<opennn::Dense>(Shape{hidden_number}, Shape{2}, "Sigmoid"));
    wide.compile();
    const auto* wide_output = dynamic_cast<const opennn::Dense*>(wide.get_layers()[1].get());
    ASSERT_NE(wide_output, nullptr);
    EXPECT_FALSE(wide_output->single_output_relu_fusion_wired());
}

// In inference the one-output layer may compute through its ReLU producer as
// one kernel, the hidden layer never stored, when the timing keeps that kernel.
// Once a timing has kept it, a later plan leaves the hidden layer room only for
// the partial sums. Where the kernel then declines, here for 250 hidden inputs
// its accesses cannot load, the hidden layer gets its full room back and the
// two layers run in turn. Either way the outputs match the CPU's.
TEST_F(GpuComparison, DenseReluHeadInferenceMatchesCpu)
{
    // 264 and 392 hidden units: two or three 128-unit blocks and part of another.
    struct Case { Index samples, inputs, first, hidden; bool kept; };
    const vector<Case> cases = {{1000, 32, 256, 264, false}, {384, 48, 256, 392, true}, {384, 48, 250, 392, true}};

    for (const Case& c : cases)
        for (const Type type : {Type::FP32, Type::BF16})
        {
            // remember_choice keeps nothing in deterministic mode, so there a
            // kept case is only compared with the CPU, as the others are.
            const bool kept = c.kept && !device::deterministic_algorithms();
            SCOPED_TRACE(format("{} hidden inputs, {}{}", c.first, type == Type::BF16 ? "bf16" : "fp32",
                                kept ? ", one kernel kept" : ""));

            MatrixR inputs(c.samples, c.inputs);
            inputs.setRandom();
            const TensorView input_view(inputs.data(), Shape{c.samples, c.inputs}, Type::FP32);

            Configuration::instance().set(Device::CPU, Type::FP32);
            Network cpu_network;
            add_dense_layers(cpu_network, {c.inputs, c.first, c.hidden, 1}, "Sigmoid");
            cpu_network.set_parameters_random();
            const MatrixR reference = cpu_network.calculate_outputs(inputs);

            Configuration::instance().set(Device::CUDA, type);
            Network gpu_network;
            add_dense_layers(gpu_network, {c.inputs, c.first, c.hidden, 1}, "Sigmoid");
            gpu_network.set_parameters(read_host_parameters(cpu_network));
            gpu_network.copy_parameters_device();

            if (kept)
            {
                // As though an earlier process had timed the one kernel faster.
                // On Hopper an fp32 network infers with its hidden weights
                // transposed, and the timing it reuses is the one for that layout.
                const bool transposed = type == Type::FP32 && fp32_inference_weights_transposed()
                                        && relu_head_reads_transposed_weights(Type::FP32);
                device::remember_choice(relu_head_choice_name(c.samples, c.first, c.hidden, type, transposed), 0);
                if (relu_head_remembered_scratch_bytes(c.samples, c.first, c.hidden, type, transposed) == 0)
                    continue;   // Without CUTLASS, TF32 or the plan cache, no plan is made smaller.
            }

            ForwardPropagation inference(c.samples, &gpu_network, ForwardPropagationMode::Inference);
            EXPECT_TRUE(inference.output_may_stay_unwritten(1));
            EXPECT_FALSE(inference.output_may_stay_unwritten(2));
            if (kept)
            {
                ASSERT_TRUE(inference.output_holds_only_scratch(1));
                EXPECT_FALSE(inference.output_holds_only_scratch(0));
            }

            const auto run = [&]
            {
                gpu_network.forward_propagate({input_view}, inference, ForwardPropagationMode::Inference);
                const vector<float> host = to_host(inference.get_outputs());
                return MatrixR(Map<const MatrixR>(host.data(), c.samples, 1));
            };

            // The first run times the two ways, unless an earlier run kept the
            // verdict, and the second runs the one kept.
            const float tolerance = type == Type::BF16 ? 2.0e-2f : 2.0e-3f;
            EXPECT_LT(relative_difference(reference, run()), tolerance);
            if (kept) EXPECT_EQ(inference.output_holds_only_scratch(1), c.first == 256);
            EXPECT_LT(relative_difference(reference, run()), tolerance);
        }
}

// An image's three channels are widened to four with zeros for the folded
// convolution on the GPU, and its weights with them, in fp32 and bf16.
TEST_F(GpuComparison, WidenedImageChannelsInferenceMatchesCpu)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "CUDA device unavailable.";

    const Index samples_number = 5;
    const Shape input_shape{32, 32, 3};

    set_seed(29);

    Tensor4 inputs = brightening_images(samples_number, input_shape);

    ResNet cpu_network(input_shape, {1}, Shape{8}, Shape{5}, true);
    cpu_network.set_parameters_glorot();
    const VectorR states = random_batch_norm_states(cpu_network);
    cpu_network.set_states(states);
    const MatrixR reference = cpu_network.calculate_outputs(inputs);
    ASSERT_GT((reference.row(0) - reference.row(samples_number - 1)).cwiseAbs().maxCoeff(), 1.0e-3f);

    for (const Type type : {Type::FP32, Type::BF16})
    {
        if (type == Type::BF16 && device::cuda_compute_capability() < 80) continue;

        Configuration::instance().set(Device::CUDA, type);
        ResNet gpu_network(input_shape, {1}, Shape{8}, Shape{5}, true);
        gpu_network.set_parameters(read_host_parameters(cpu_network));
        gpu_network.set_states(states);

        // The first call times the convolutions, the second runs the ones kept.
        // From host inputs the scaling layer writes the first convolution's widened
        // input in FP32; in BF16 the host scales the inputs and the convolution widens
        // them. From device inputs it writes the widened input in both.
        const float tolerance = type == Type::BF16 ? 3.0e-2f : 2.0e-3f;
        EXPECT_LT(relative_difference(reference, gpu_network.calculate_outputs(inputs)), tolerance);
        EXPECT_LT(relative_difference(reference, gpu_network.calculate_outputs(inputs)), tolerance);

        const DeviceBlock device_inputs(inputs.data(), inputs.size());
        ForwardPropagation resident(samples_number, &gpu_network, ForwardPropagationMode::Inference);
        MatrixR outputs;
        gpu_network.calculate_outputs(
            {device_inputs.view({samples_number, input_shape[0], input_shape[1], input_shape[2]})}, resident, outputs);
        EXPECT_LT(relative_difference(reference, outputs), tolerance);
    }
}

// A stride-2 convolution is a stride-1 one over its input in space-to-depth
// layout, with half the kernel and the weights rearranged alike: the first
// convolution of an image network may run so on the GPU. Odd extents, padding
// on either axis, uneven kernels and every channel count the layout takes are
// checked against a double-precision reference, with the batch normalization
// scale applied by the graph and, in bf16, carried by the weights; and the
// scaling layer's kernel must write the layout the copy writes.
TEST_F(GpuComparison, SpaceToDepthConvolutionMatchesReference)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "CUDA device unavailable.";

    struct Case { int batch, height, width, channels, kernel_height, kernel_width, padding_height, padding_width, blocked_channels; };
    const vector<Case> cases = {
        {2, 13, 11, 3, 7, 7, 3, 3, 12},
        {2, 13, 11, 3, 7, 7, 3, 3, 16},
        {1, 10, 9, 1, 3, 3, 1, 1, 4},
        {2, 9, 12, 2, 4, 5, 0, 2, 8},
        {1, 8, 8, 3, 2, 2, 0, 0, 12},
    };
    constexpr int kernels = 8;
    constexpr float unwritten = numeric_limits<float>::quiet_NaN();

    mt19937 generator(13);
    uniform_real_distribution<float> uniform(-1.0f, 1.0f);

    for (const Case& c : cases)
    {
        const int output_height = (c.height + 2 * c.padding_height - c.kernel_height) / 2 + 1;
        const int output_width = (c.width + 2 * c.padding_width - c.kernel_width) / 2 + 1;
        const int blocked_kernel_height = (c.kernel_height + 1) / 2;
        const int blocked_kernel_width = (c.kernel_width + 1) / 2;
        const int blocked_height = output_height + blocked_kernel_height - 1;
        const int blocked_width = output_width + blocked_kernel_width - 1;

        const size_t input_size = size_t(c.batch) * c.height * c.width * c.channels;
        const size_t output_size = size_t(c.batch) * output_height * output_width * kernels;
        const size_t blocked_size = size_t(c.batch) * blocked_height * blocked_width * c.blocked_channels;
        const size_t blocked_weight_size = size_t(kernels) * blocked_kernel_height * blocked_kernel_width * c.blocked_channels;

        vector<float> input(input_size), weights(size_t(kernels) * c.kernel_height * c.kernel_width * c.channels),
                      scale(kernels), shift(kernels);
        for (float& value : input) value = uniform(generator);
        for (float& value : weights) value = 0.2f * uniform(generator);
        for (int k = 0; k < kernels; ++k)
        {
            scale[size_t(k)] = 1.0f + 0.5f * uniform(generator);
            shift[size_t(k)] = 0.25f * uniform(generator);
        }

        const CutlassConvolutionShape shape{
            .batch = c.batch, .height = c.height, .width = c.width, .channels = c.channels, .kernels = kernels,
            .kernel_height = c.kernel_height, .kernel_width = c.kernel_width,
            .padding_height = c.padding_height, .padding_width = c.padding_width,
            .row_stride = 2, .column_stride = 2, .output_height = output_height, .output_width = output_width};

        const string name = format("{}x{}x{} k{}x{} pad {},{} into {} channels", c.height, c.width, c.channels,
                                   c.kernel_height, c.kernel_width, c.padding_height, c.padding_width,
                                   c.blocked_channels);

        for (const Type type : {Type::FP32, Type::BF16})
        {
            if (type == Type::BF16 && device::cuda_compute_capability() < 80) continue;

            const vector<double> reference = convolution_reference(shape, input, weights, scale, shift,
                                                                    nullptr, true, type);

            const DeviceBlock device_input(input, type), device_weights(weights, type), device_scale(scale),
                              device_shift(shift), device_shift_bf16(shift, Type::BF16);
            const DeviceBlock blocked(Index(blocked_size), type, unwritten),
                              blocked_weights(Index(blocked_weight_size), type, unwritten);

            const TensorView input_view = device_input.view(Shape{c.batch, c.height, c.width, c.channels});
            input_view.dispatch([&]<typename T>() {
                space_to_depth_cuda<T>(c.batch, c.height, c.width, c.channels, c.padding_height, c.padding_width,
                                       blocked_height, blocked_width, c.blocked_channels,
                                       device_input.as<T>(), blocked.as<T>());
                space_to_depth_cuda<T>(kernels, c.kernel_height, c.kernel_width, c.channels, 0, 0,
                                       blocked_kernel_height, blocked_kernel_width, c.blocked_channels,
                                       device_weights.as<T>(), blocked_weights.as<T>());
            });

            for (const bool scale_in_weights : {false, true})
            {
                if (scale_in_weights && type != Type::BF16) continue;

                // The weights' last use, so they take the scale in place.
                if (scale_in_weights)
                    batchnorm_scale_weights_cuda(kernels, Index(blocked_weight_size) / kernels,
                                                 device_scale.as<float>(), blocked_weights.as<__nv_bfloat16>());

                ConvolutionKernel convolution;
                convolution.input_height = blocked_height;
                convolution.input_width = blocked_width;
                convolution.kernels_number = kernels;
                convolution.kernel_height = blocked_kernel_height;
                convolution.kernel_width = blocked_kernel_width;
                convolution.kernel_channels = c.blocked_channels;
                convolution.row_stride = convolution.column_stride = 1;
                convolution.padding_height = convolution.padding_width = 0;
                convolution.use_bias = false;
                convolution.compute_dtype = type;
                convolution.weights = blocked_weights.view(
                    Shape{kernels, blocked_kernel_height, blocked_kernel_width, c.blocked_channels});

                const TensorView blocked_view =
                    blocked.view(Shape{c.batch, blocked_height, blocked_width, c.blocked_channels});
                const TensorView scale_view = device_scale.view(Shape{kernels});
                const TensorView shift_view = (scale_in_weights ? device_shift_bf16 : device_shift).view(Shape{kernels});
                const DeviceBlock output(Index(output_size), type, unwritten);
                TensorView output_view = output.view(Shape{c.batch, output_height, output_width, kernels});

                convolution.apply_gpu_folded(blocked_view, scale_in_weights ? nullptr : &scale_view, shift_view,
                                             true, output_view);
                ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

                EXPECT_LT(relative_error(output.download(), reference), type == Type::BF16 ? 3.0e-2 : 5.0e-3)
                    << name << (type == Type::BF16 ? ", bf16" : ", fp32")
                    << (scale_in_weights ? ", scale in the weights" : "");
            }

            // The scaling layer's kernel against scaling then rearranging:
            // the stored values, scaled back by a mean and deviation per channel.
            vector<float> raw(input_size), means(size_t(c.channels)), deviations(size_t(c.channels)),
                          minimums(size_t(c.channels), 0.0f), maximums(size_t(c.channels), 1.0f),
                          scalers(size_t(c.channels), float(int(ScalerMethod::MeanStandardDeviation)));
            for (int channel = 0; channel < c.channels; ++channel)
            {
                means[size_t(channel)] = 100.0f * float(channel + 1);
                deviations[size_t(channel)] = 20.0f + 5.0f * float(channel);
            }
            for (size_t i = 0; i < input_size; ++i)
                raw[i] = means[i % size_t(c.channels)] + deviations[i % size_t(c.channels)] * input[i];

            const DeviceBlock device_raw(raw), device_means(means), device_deviations(deviations),
                              device_minimums(minimums), device_maximums(maximums), device_scalers(scalers);
            const DeviceBlock scaled(Index(input_size), type, unwritten),
                              via_copy(Index(blocked_size), type, unwritten),
                              direct(Index(blocked_size), type, unwritten);

            const FeatureScalers feature_scalers{
                .minimums = device_minimums.as<float>(), .maximums = device_maximums.as<float>(),
                .means = device_means.as<float>(), .standard_deviations = device_deviations.as<float>(),
                .scalers = device_scalers.as<float>()};

            input_view.dispatch([&]<typename T>() {
                scale_cuda<float, T>(Index(input_size), c.channels, device_raw.as<float>(),
                                     feature_scalers, scaled.as<T>());
                space_to_depth_cuda<T>(c.batch, c.height, c.width, c.channels, c.padding_height, c.padding_width,
                                       blocked_height, blocked_width, c.blocked_channels,
                                       scaled.as<T>(), via_copy.as<T>());
                scale_space_to_depth_cuda<float, T>(c.batch, c.height, c.width, c.channels,
                                                    c.padding_height, c.padding_width,
                                                    blocked_height, blocked_width, c.blocked_channels,
                                                    device_raw.as<float>(), feature_scalers, direct.as<T>());
            });
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            EXPECT_EQ(via_copy.download(), direct.download()) << name << (type == Type::BF16 ? ", bf16" : ", fp32");
        }
    }
}

static float transformer_forward_difference(Index batch_size, Type gpu_type)
{
    const Index input_sequence_length = 4;
    const Index decoder_sequence_length = 3;
    const Index input_vocabulary_size = 12;
    const Index output_vocabulary_size = 14;
    const Index embedding_dimension = 8;
    const Index heads_number = 2;
    const Index feed_forward_dimension = 16;
    const Index layers_number = 1;

    Tensor3 decoder_inputs(batch_size, decoder_sequence_length, 1);
    Tensor3 encoder_inputs(batch_size, input_sequence_length, 1);

    for (Index i = 0; i < batch_size; ++i)
    {
        for (Index j = 0; j < decoder_sequence_length; ++j)
            decoder_inputs(i, j, 0) = float(1 + (i + j) % (output_vocabulary_size - 1));
        for (Index j = 0; j < input_sequence_length; ++j)
            encoder_inputs(i, j, 0) = float(1 + (i * 2 + j) % (input_vocabulary_size - 1));
    }

    Configuration::instance().set(Device::CPU, Type::FP32);
    Transformer cpu_network(input_sequence_length, decoder_sequence_length,
                            input_vocabulary_size, output_vocabulary_size,
                            embedding_dimension, heads_number,
                            feed_forward_dimension, layers_number);
    cpu_network.set_dropout_rate(0.0f);
    cpu_network.set_parameters_random();
    const VectorR parameters = read_host_parameters(cpu_network);
    const Tensor3 cpu_outputs = cpu_network.calculate_outputs(decoder_inputs, encoder_inputs);

    Configuration::instance().set(Device::CUDA, gpu_type);
    Transformer gpu_network(input_sequence_length, decoder_sequence_length,
                            input_vocabulary_size, output_vocabulary_size,
                            embedding_dimension, heads_number,
                            feed_forward_dimension, layers_number);
    gpu_network.set_dropout_rate(0.0f);
    gpu_network.set_parameters(parameters);
    const Tensor3 gpu_outputs = gpu_network.calculate_outputs(decoder_inputs, encoder_inputs);

    if (cpu_outputs.size() != gpu_outputs.size()) return numeric_limits<float>::infinity();
    const VectorR cpu_flat = Map<const VectorR>(cpu_outputs.data(), cpu_outputs.size());
    const VectorR gpu_flat = Map<const VectorR>(gpu_outputs.data(), gpu_outputs.size());
    return relative_difference(cpu_flat, gpu_flat);
}

// Inference of one sample on the GPU keeps the heads interleaved and runs each
// attention product once over all the heads; more samples permute the heads.
TEST_F(GpuComparison, TransformerForward)
{
    for (const Index batch_size : {1, 2})
        EXPECT_LT(transformer_forward_difference(batch_size, Type::FP32), 1.0e-3f) << batch_size;
    EXPECT_LT(transformer_forward_difference(5, Type::BF16), 3.0e-2f);
}

TEST_F(GpuComparison, WideEmbeddingForwardMatchesCpu)
{
    constexpr Index batch = 2, sequence = 130, vocabulary = 64;
    const char* width_env = std::getenv("OPENNN_TEST_WIDE_OPERATOR_WIDTH");
    const Index width = width_env ? stoll(width_env) : 128;
    MatrixR tokens(batch, sequence);
    tokens.setZero();
    for (Index sample = 0; sample < batch; ++sample)
        for (Index position = 0; position < (sample == 0 ? sequence : 70); ++position)
            tokens(sample, position) = float(4 + (sample * 13 + position * 17) % (vocabulary - 4));

    const auto make_network = [&]
    {
        auto network = make_unique<Network>();
        auto embedding = make_unique<Embedding>(Shape{vocabulary, sequence}, width, "embedding");
        embedding->set_scale_embedding(true);
        embedding->set_add_positional_encoding(true);
        network->add_layer(std::move(embedding));
        network->compile();
        return network;
    };

    Configuration::instance().set(Device::CPU, Type::FP32);
    auto cpu = make_network();
    cpu->set_parameters_random();
    const VectorR parameters = read_host_parameters(*cpu);
    const MatrixR cpu_outputs = cpu->calculate_outputs(tokens);

    Configuration::instance().set(Device::CUDA, Type::FP32);
    auto gpu = make_network();
    gpu->set_parameters(parameters);
    const MatrixR gpu_outputs = gpu->calculate_outputs(tokens);

    ASSERT_EQ(cpu_outputs.size(), gpu_outputs.size());
    const VectorR cpu_flat = Map<const VectorR>(cpu_outputs.data(), cpu_outputs.size());
    const VectorR gpu_flat = Map<const VectorR>(gpu_outputs.data(), gpu_outputs.size());
    EXPECT_LT(relative_difference(cpu_flat, gpu_flat), 1.0e-3f);
}

TEST_F(GpuComparison, WideAttentionForwardMatchesCpu)
{
    constexpr Index batch = 2, sequence = 130;
    const char* width_env = std::getenv("OPENNN_TEST_WIDE_OPERATOR_WIDTH");
    const Index width = width_env ? stoll(width_env) : 128;
    const char* scale_env = std::getenv("OPENNN_TEST_ATTENTION_INPUT_SCALE");
    const float input_scale = scale_env ? stof(scale_env) : 1.0f;
    const bool quality_init = std::getenv("OPENNN_TEST_QUALITY_INITIALIZATION") != nullptr;
    Tensor3 inputs(batch, sequence, width);
    inputs.setZero();
    for (Index sample = 0; sample < batch; ++sample)
        for (Index position = 0; position < (sample == 0 ? sequence : 70); ++position)
            for (Index feature = 0; feature < width; ++feature)
                inputs(sample, position, feature) =
                    input_scale * sin(float(sample * 13 + position * 17 + feature * 3) * 0.01f);

    const auto make_network = [&]
    {
        auto network = make_unique<Network>();
        auto attention = make_unique<MultiHeadAttention>(Shape{sequence, width}, 8, "attention");
        attention->set_dropout_rate(0.0f);
        attention->set_sdpa_auto(false);
        network->add_layer(std::move(attention));
        network->compile();
        return network;
    };

    Configuration::instance().set(Device::CPU, Type::FP32);
    auto cpu = make_network();
    if (quality_init) cpu->set_parameters_pytorch();
    else cpu->set_parameters_random();
    const VectorR parameters = read_host_parameters(*cpu);
    const MatrixR cpu_outputs = cpu->calculate_outputs(inputs);

    Configuration::instance().set(Device::CUDA, Type::FP32);
    auto gpu = make_network();
    gpu->set_parameters(parameters);
    const MatrixR gpu_outputs = gpu->calculate_outputs(inputs);

    ASSERT_EQ(cpu_outputs.size(), gpu_outputs.size());
    const VectorR cpu_flat = Map<const VectorR>(cpu_outputs.data(), cpu_outputs.size());
    const VectorR gpu_flat = Map<const VectorR>(gpu_outputs.data(), gpu_outputs.size());
    EXPECT_LT(relative_difference(cpu_flat, gpu_flat), 1.0e-3f)
        << "width=" << width << " input_scale=" << input_scale
        << " quality_init=" << quality_init;
}

// A sample of padding tokens alone exports length 0, and attends to nothing on
// either device. A normalization with a nonzero shift makes the padded rows
// nonzero, so the exported length is the only thing that marks them as padding.
TEST_F(GpuComparison, EmptySequenceAttentionForwardMatchesCpu)
{
    constexpr Index sequence = 16, width = 32, vocabulary = 24;
    const std::array<Index, 3> lengths{sequence, 5, 0};

    MatrixR tokens(Index(lengths.size()), sequence);
    tokens.setZero();
    for (Index sample = 0; sample < tokens.rows(); ++sample)
        for (Index position = 0; position < lengths[size_t(sample)]; ++position)
            tokens(sample, position) = float(1 + (sample * 7 + position * 5) % (vocabulary - 1));

    const auto make_network = [&]
    {
        auto network = make_unique<Network>();
        auto embedding = make_unique<Embedding>(Shape{vocabulary, sequence}, width, "embedding");
        embedding->set_add_positional_encoding(true);
        network->add_layer(std::move(embedding));
        network->add_layer(make_unique<Normalization3d>(Shape{sequence, width}, "normalization"));

        auto attention = make_unique<MultiHeadAttention>(Shape{sequence, width}, 2, "attention");
        attention->set_dropout_rate(0.0f);
        attention->set_sdpa_auto(false);
        network->add_layer(std::move(attention));
        network->compile();
        return network;
    };

    Configuration::instance().set(Device::CPU, Type::FP32);
    auto cpu = make_network();
    cpu->set_parameters_random();
    cpu->get_layer(1)->get_parameter_views()[1].as_vector().setConstant(0.25f);
    const VectorR parameters = read_host_parameters(*cpu);
    const MatrixR cpu_outputs = cpu->calculate_outputs(tokens);

    Configuration::instance().set(Device::CUDA, Type::FP32);
    auto gpu = make_network();
    gpu->set_parameters(parameters);
    const MatrixR gpu_outputs = gpu->calculate_outputs(tokens);

    ASSERT_EQ(cpu_outputs.size(), gpu_outputs.size());
    const VectorR cpu_flat = Map<const VectorR>(cpu_outputs.data(), cpu_outputs.size());
    const VectorR gpu_flat = Map<const VectorR>(gpu_outputs.data(), gpu_outputs.size());
    EXPECT_LT(relative_difference(cpu_flat, gpu_flat), 1.0e-3f);
}

// The CUDA side of MultiHeadAttentionTest.EmptySampleAttendsToNothing, on both
// paths: the unfused kernels mask every source position of an empty sample, and
// cuDNN's fused attention, which needs a length of at least one, has the output
// and gradients of that sample zeroed afterwards. Either way the gradient is the
// CPU one, which reaches the output projection's bias and nothing else.
TEST_F(GpuComparison, EmptySampleAttentionGradientMatchesCpu)
{
    constexpr Index sequence = 16, width = 32, heads = 2, vocabulary = 24;
    const std::array<Index, 3> lengths{sequence, 5, 0};

    Configuration::instance().set(Device::CPU, Type::FP32);

    TabularDataset dataset(Index(lengths.size()), Shape{sequence}, Shape{sequence * width});
    set_seed(17);
    dataset.set_data_random();
    dataset.set_sample_roles("Training");
    MatrixR data = dataset.get_data();
    for (Index sample = 0; sample < Index(lengths.size()); ++sample)
        for (Index position = 0; position < sequence; ++position)
            data(sample, position) = position < lengths[size_t(sample)]
                ? float(1 + (sample * 7 + position * 5) % (vocabulary - 1))
                : 0.0f;
    dataset.set_data(std::move(data));

    const auto build = [&](const bool fused)
    {
        auto network = make_unique<Network>();
        auto embedding = make_unique<Embedding>(Shape{vocabulary, sequence}, width, "embedding");
        embedding->set_add_positional_encoding(true);
        network->add_layer(std::move(embedding));

        auto attention = make_unique<MultiHeadAttention>(Shape{sequence, width}, heads, "attention");
        attention->set_dropout_rate(0.0f);
        attention->set_sdpa_min_sequence_length(1);
        attention->set_sdpa_auto(fused);
        network->add_layer(std::move(attention));
        network->add_layer(make_unique<Flatten>(network->get_output_shape()));
        network->compile();
        return network;
    };

    const auto gradient_of = [&](Network& network)
    {
        Loss loss(&network, &dataset);
        return calculate_gradient(loss);
    };

    const auto cpu_network = build(false);
    cpu_network->set_parameters_random();
    const VectorR parameters = read_host_parameters(*cpu_network);
    const VectorR cpu_gradient = gradient_of(*cpu_network);

    Configuration::instance().set(Device::CUDA, Type::FP32);

    const auto unfused_network = build(false);
    unfused_network->set_parameters(parameters);
    EXPECT_LT(relative_difference(cpu_gradient, gradient_of(*unfused_network)), 1.0e-3f);

    if (!MultiHeadAttention::sdpa_supported(Type::FP32, Device::CUDA))
        GTEST_SKIP() << "SDPA is not available in this build.";

    const auto fused_network = build(true);
    fused_network->set_parameters(parameters);
    ASSERT_TRUE(static_cast<MultiHeadAttention*>(fused_network->get_layer(1).get())->should_use_sdpa());

    // The tolerance of the other fused tests: cuDNN computes an FP32 network in BF16.
    EXPECT_LT(relative_difference(cpu_gradient, gradient_of(*fused_network)), 2.0e-2f);
}

TEST_F(GpuComparison, WideNormalizationForwardMatchesCpu)
{
    constexpr Index batch = 2, sequence = 130;
    const char* width_env = std::getenv("OPENNN_TEST_WIDE_OPERATOR_WIDTH");
    const Index width = width_env ? stoll(width_env) : 128;
    Tensor3 inputs(batch, sequence, width), residual(batch, sequence, width);
    for (Index i = 0; i < inputs.size(); ++i)
    {
        inputs.data()[i] = sin(float(i) * 0.01f);
        residual.data()[i] = cos(float(i) * 0.013f);
    }
    const bool fused_add = std::getenv("OPENNN_TEST_NORM_FUSED_ADD") != nullptr;

    const auto make_network = [&]
    {
        auto network = make_unique<Network>();
        auto norm = make_unique<Normalization3d>(Shape{sequence, width}, "normalization");
        norm->set_fuse_add(fused_add);
        network->add_layer(std::move(norm), fused_add ? vector<Index>{-1, -2} : vector<Index>{-1});
        network->compile();
        return network;
    };
    const auto outputs_for = [&](Network& network)
    {
        if (fused_add)
        {
            const Tensor3 output = network.calculate_outputs(inputs, residual);
            return VectorR(Map<const VectorR>(output.data(), output.size()));
        }
        const MatrixR output = network.calculate_outputs(inputs);
        return VectorR(Map<const VectorR>(output.data(), output.size()));
    };

    Configuration::instance().set(Device::CPU, Type::FP32);
    auto cpu = make_network();
    cpu->set_parameters_random();
    const VectorR parameters = read_host_parameters(*cpu);
    const VectorR cpu_outputs = outputs_for(*cpu);

    Configuration::instance().set(Device::CUDA, Type::FP32);
    auto gpu = make_network();
    gpu->set_parameters(parameters);
    const VectorR gpu_outputs = outputs_for(*gpu);

    ASSERT_EQ(cpu_outputs.size(), gpu_outputs.size());
    EXPECT_LT(relative_difference(cpu_outputs, gpu_outputs), 1.0e-3f)
        << "fused_add=" << fused_add;
}

static void initialize_transformer_quality_weights(Network& network,
                                                   initializer_list<const char*> embeddings)
{
    network.set_parameters_pytorch();
    network.mark_parameters_changed();
    const Network::HostParametersGuard guard(network);
    for (const char* label : embeddings)
    {
        auto* embedding = dynamic_cast<Embedding*>(network.get_layer(label).get());
        if (!embedding) throw runtime_error("Transformer quality embedding layer missing");
        embedding->set_parameters_random();
    }
}

TEST_F(GpuComparison, WideEncoderBlockForwardMatchesCpu)
{
    constexpr Index batch = 2, sequence = 130, vocabulary = 64, width = 512, ff = 2048;
    const char* stage_env = std::getenv("OPENNN_TEST_ENCODER_STAGE");
    const Index stage = stage_env ? stoll(stage_env) : 4;
    const bool no_padding = std::getenv("OPENNN_TEST_ENCODER_NO_PADDING") != nullptr;
    const bool quality_init = std::getenv("OPENNN_TEST_GENERIC_INITIALIZATION") == nullptr;
    MatrixR tokens(batch, sequence);
    tokens.setZero();
    for (Index sample = 0; sample < batch; ++sample)
        for (Index position = 0; position < (no_padding || sample == 0 ? sequence : 70); ++position)
            tokens(sample, position) = float(4 + (sample * 13 + position * 17) % (vocabulary - 4));

    const auto make_network = [&]
    {
        auto network = make_unique<Network>();
        auto embedding = make_unique<Embedding>(Shape{vocabulary, sequence}, width, "embedding");
        embedding->set_scale_embedding(true);
        embedding->set_add_positional_encoding(true);
        const Index embed_index = network->add_layer(std::move(embedding), {-1});
        if (stage >= 2)
        {
            auto attention = make_unique<MultiHeadAttention>(Shape{sequence, width}, 8, "attention");
            attention->set_dropout_rate(0.0f);
            attention->set_sdpa_auto(false);
            const Index attention_index = network->add_layer(std::move(attention), {embed_index});
            if (stage >= 3)
            {
                auto norm = make_unique<Normalization3d>(Shape{sequence, width}, "attention_norm");
                norm->set_fuse_add(true);
                const Index norm_index = network->add_layer(std::move(norm),
                                                            {embed_index, attention_index});
                if (stage >= 4)
                {
                    const Index internal = network->add_layer(make_unique<opennn::Dense>(
                        Shape{sequence, width}, Shape{ff}, "ReLU", BatchNormalization::No, "internal"),
                        {norm_index});
                    const Index external = network->add_layer(make_unique<opennn::Dense>(
                        Shape{sequence, ff}, Shape{width}, "Identity", BatchNormalization::No, "external"),
                        {internal});
                    auto dense_norm = make_unique<Normalization3d>(Shape{sequence, width}, "dense_norm");
                    dense_norm->set_fuse_add(true);
                    network->add_layer(std::move(dense_norm), {norm_index, external});
                }
            }
        }
        network->compile();
        return network;
    };

    Configuration::instance().set(Device::CPU, Type::FP32);
    auto cpu = make_network();
    if (quality_init) initialize_transformer_quality_weights(*cpu, {"embedding"});
    else cpu->set_parameters_random();
    const VectorR parameters = read_host_parameters(*cpu);
    const MatrixR cpu_outputs = cpu->calculate_outputs(tokens);

    Configuration::instance().set(Device::CUDA, Type::FP32);
    auto gpu = make_network();
    gpu->set_parameters(parameters);
    const MatrixR gpu_outputs = gpu->calculate_outputs(tokens);

    ASSERT_EQ(cpu_outputs.size(), gpu_outputs.size());
    const VectorR cpu_flat = Map<const VectorR>(cpu_outputs.data(), cpu_outputs.size());
    const VectorR gpu_flat = Map<const VectorR>(gpu_outputs.data(), gpu_outputs.size());
    EXPECT_LT(relative_difference(cpu_flat, gpu_flat), 1.0e-2f)
        << "encoder stage=" << stage << " no_padding=" << no_padding
        << " quality_init=" << quality_init;
}

TEST_F(GpuComparison, FullSizePaddedTransformerForwardMatchesCpu)
{
    constexpr Index batch = 2, sequence = 130, vocabulary = 20000;
    constexpr Index width = 512, heads = 8, ff = 2048, layers = 6;
    Tensor3 decoder(batch, sequence, 1), source(batch, sequence, 1);
    decoder.setZero();
    source.setZero();
    for (Index sample = 0; sample < batch; ++sample)
    {
        const Index source_length = sample == 0 ? sequence : 70;
        const Index decoder_length = sample == 0 ? 100 : 33;
        for (Index position = 0; position < source_length; ++position)
            source(sample, position, 0) = float(4 + (sample * 13 + position * 17) % 500);
        decoder(sample, 0, 0) = 2.0f;
        for (Index position = 1; position < decoder_length; ++position)
            decoder(sample, position, 0) = float(4 + (sample * 7 + position * 11) % 500);
    }

    Configuration::instance().set(Device::CPU, Type::FP32);
    set_seed(42);
    Transformer cpu(sequence, sequence, vocabulary, vocabulary, width, heads, ff, layers);
    cpu.set_dropout_rate(0.0f);
    initialize_transformer_quality_weights(cpu, {"encoder_embedding", "decoder_embedding"});
    const VectorR parameters = read_host_parameters(cpu);
    const Tensor3 cpu_outputs = cpu.calculate_outputs(decoder, source);

    Configuration::instance().set(Device::CUDA, Type::FP32);
    Transformer gpu(sequence, sequence, vocabulary, vocabulary, width, heads, ff, layers);
    gpu.set_dropout_rate(0.0f);
    gpu.set_parameters(parameters);
    const Tensor3 gpu_outputs = gpu.calculate_outputs(decoder, source);

    ASSERT_EQ(cpu_outputs.size(), gpu_outputs.size());
    const VectorR cpu_flat = Map<const VectorR>(cpu_outputs.data(), cpu_outputs.size());
    const VectorR gpu_flat = Map<const VectorR>(gpu_outputs.data(), gpu_outputs.size());
    EXPECT_LT(relative_difference(cpu_flat, gpu_flat), 1.0e-2f);
}

TEST_F(GpuComparison, SdpaAttentionRefreshesPaddingBetweenBatches)
{
    if (!MultiHeadAttention::sdpa_supported(Type::FP32, Device::CUDA))
        GTEST_SKIP() << "SDPA is not available in this build.";

    const Index batch_size = 2;
    const Index vocabulary = 32;
    const Index sequence_length = 64;
    const Index embedding_dimension = 64;
    const Index heads_number = 4;

    const auto build = [&]
    {
        auto network = make_unique<Network>();
        network->add_layer(make_unique<Embedding>(Shape{vocabulary, sequence_length}, embedding_dimension,
                                                  "embedding"));
        auto attention = make_unique<MultiHeadAttention>(
            Shape{sequence_length, embedding_dimension}, heads_number, "attention");
        attention->set_dropout_rate(0.0f);
        attention->set_sdpa_min_sequence_length(1);
        network->add_layer(std::move(attention));
        network->compile();
        return network;
    };

    // Token ids up to each sample's length and the padding id 0 after it, so
    // that the embedding exports the lengths the attention masks by.
    const auto make_batch = [&](const std::array<Index, 2>& valid_lengths)
    {
        MatrixR ids = MatrixR::Zero(batch_size, sequence_length);
        for (Index sample = 0; sample < batch_size; ++sample)
            for (Index position = 0; position < valid_lengths[size_t(sample)]; ++position)
                ids(sample, position) = float(1 + (sample * 7 + position * 13) % (vocabulary - 1));
        return ids;
    };

    MatrixR batch_short = make_batch({24, 40});
    MatrixR batch_long  = make_batch({64, 56});

    Configuration::instance().set(Device::CPU, Type::FP32);
    set_seed(7);
    const auto cpu_network = build();
    cpu_network->set_parameters_random();
    const MatrixR cpu_short = cpu_network->calculate_outputs(batch_short);
    const MatrixR cpu_long = cpu_network->calculate_outputs(batch_long);

    Configuration::instance().set(Device::CUDA, Type::FP32);
    const auto network = build();
    network->set_parameters(read_host_parameters(*cpu_network));

    ASSERT_TRUE(static_cast<MultiHeadAttention*>(network->get_layer(1).get())->should_use_sdpa());

    const auto forward_outputs = [&](ForwardPropagation& forward_propagation, MatrixR& batch)
    {
        vector<TensorView> inputs = {TensorView(batch.data(), {batch_size, sequence_length})};
        network->forward_propagate(inputs, forward_propagation, ForwardPropagationMode::Training);

        const vector<float> host = to_host(forward_propagation.get_outputs());
        return VectorR(Map<const VectorR>(host.data(), Index(host.size())));
    };

    ForwardPropagation reused_propagation(batch_size, network.get());
    const VectorR outputs_short = forward_outputs(reused_propagation, batch_short);
    const VectorR outputs_after_reuse = forward_outputs(reused_propagation, batch_long);

    ForwardPropagation fresh_propagation(batch_size, network.get());
    const VectorR outputs_fresh = forward_outputs(fresh_propagation, batch_long);

    ASSERT_EQ(outputs_after_reuse.size(), outputs_fresh.size());
    EXPECT_LT(relative_difference(outputs_fresh, outputs_after_reuse), 1.0e-5f);

    // The CPU masks each sample's padded keys, so the GPU matches it only by
    // reading the lengths of the batch it runs; cuDNN computes an FP32 network
    // in BF16.
    const auto flat = [](const MatrixR& outputs)
    {
        return VectorR(Map<const VectorR>(outputs.data(), outputs.size()));
    };
    EXPECT_LT(relative_difference(flat(cpu_short), outputs_short), 2.0e-2f);
    EXPECT_LT(relative_difference(flat(cpu_long), outputs_after_reuse), 2.0e-2f);
}

TEST_F(GpuComparison, SdpaAttentionBackwardGradient)
{
    if (!MultiHeadAttention::sdpa_supported(Type::FP32, Device::CUDA))
        GTEST_SKIP() << "SDPA is not available in this build.";

    const Index samples_number = 4;
    const Index sequence_length = 64;
    const Index heads_number = 2;
    const Index embedding_dimension = 32;

    const Shape input_shape{sequence_length, embedding_dimension};

    Configuration::instance().set(Device::CPU, Type::FP32);
    set_seed(11);

    TabularDataset dataset(samples_number, input_shape, {sequence_length * embedding_dimension});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    Network cpu_network;
    cpu_network.add_layer(make_unique<MultiHeadAttention>(input_shape, heads_number));
    cpu_network.add_layer(make_unique<Flatten>(cpu_network.get_output_shape()));
    cpu_network.compile();
    cpu_network.set_parameters_random();
    const VectorR parameters = read_host_parameters(cpu_network);

    Loss cpu_loss(&cpu_network, &dataset);
    const VectorR cpu_gradient = calculate_gradient(cpu_loss);

    Configuration::instance().set(Device::CUDA, Type::FP32);
    Network gpu_network;
    auto gpu_attention = make_unique<MultiHeadAttention>(input_shape, heads_number);
    gpu_attention->set_sdpa_min_sequence_length(1);
    gpu_network.add_layer(std::move(gpu_attention));
    gpu_network.add_layer(make_unique<Flatten>(gpu_network.get_output_shape()));
    gpu_network.compile();
    gpu_network.set_parameters(parameters);

    ASSERT_TRUE(static_cast<MultiHeadAttention*>(gpu_network.get_layer(0).get())->should_use_sdpa());

    Loss gpu_loss(&gpu_network, &dataset);
    const VectorR gpu_gradient = calculate_gradient(gpu_loss);

    ASSERT_EQ(cpu_gradient.size(), gpu_gradient.size());
    EXPECT_LT(relative_difference(cpu_gradient, gpu_gradient), 2.0e-2f);
}

TEST_F(GpuComparison, SdpaDropoutBackwardUsesForwardState)
{
    if (!MultiHeadAttention::sdpa_supported(Type::FP32, Device::CUDA))
        GTEST_SKIP() << "SDPA is not available in this build.";

    constexpr Index samples_number = 4;
    constexpr Index sequence_length = 64;
    constexpr Index embedding_dimension = 32;
    constexpr Index heads_number = 2;

    Configuration::instance().set(Device::CUDA, Type::FP32);

    TabularDataset dataset(samples_number,
                           Shape{sequence_length, embedding_dimension},
                           Shape{sequence_length * embedding_dimension});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    auto attention = make_unique<MultiHeadAttention>(
        Shape{sequence_length, embedding_dimension}, heads_number);
    attention->set_sdpa_min_sequence_length(1);
    attention->set_dropout_rate(0.25f);

    Network network;
    network.add_layer(std::move(attention));
    network.add_layer(make_unique<Flatten>(network.get_output_shape()));
    network.compile();
    network.set_parameters_random();

    ASSERT_TRUE(static_cast<MultiHeadAttention*>(network.get_layer(0).get())
                    ->should_use_sdpa());

    Loss loss(&network, &dataset);
    const opennn_test::ScopedProfiler profiling;
    const long forward_builds = profiler::stats().call_count("cudnn:build sdpa fwd");
    const long backward_builds = profiler::stats().call_count("cudnn:build sdpa bwd");

    // Dropout changes its mask each step while reusing both cuDNN plans.
    for (int step = 0; step < 2; ++step)
    {
        const VectorR gradient = calculate_gradient(loss);
        EXPECT_TRUE(gradient.allFinite());
        EXPECT_GT(gradient.squaredNorm(), 0.0f);
    }

    EXPECT_EQ(profiler::stats().call_count("cudnn:build sdpa fwd"), forward_builds + 1);
    EXPECT_EQ(profiler::stats().call_count("cudnn:build sdpa bwd"), backward_builds + 1);
}

// The padding an activation scan cannot see. An Embedding zeroes the row of a
// padding token, which is what lets the scan behind the fused path recover the
// sequence lengths -- but only for an attention layer reading the Embedding
// directly. BERT normalizes first, and a normalization turns a zero row into its
// own bias, so from the first encoder block onwards the only surviving record of
// where a sequence ends is the length the Embedding exports. The normalization
// here puts the attention layer in that position. Masking with those exported
// lengths must land on the same numbers as the hand-written mask that consumes
// them today, in the gradients as well as the outputs, because the backward
// graph masks with the same two tensors the forward filled.
TEST_F(GpuComparison, SdpaAttentionMatchesUnfusedOnExportedValidLengths)
{
    if (!MultiHeadAttention::sdpa_supported(Type::FP32, Device::CUDA))
        GTEST_SKIP() << "SDPA is not available in this build.";

    const Index samples_number = 4;
    const Index sequence_length = 16;
    const Index embedding_dimension = 32;
    const Index heads_number = 2;
    const Index vocabulary_size = 24;

    Configuration::instance().set(Device::CPU, Type::FP32);

    TabularDataset dataset(samples_number, Shape{sequence_length},
                           {sequence_length * embedding_dimension});
    set_seed(13);
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    // Token id 0 is padding, so a shorter prefix of nonzero ids is a shorter
    // sequence. One full row keeps an unpadded sample in the batch and one row
    // of length 1 exercises the shortest sequence the mask has to survive.
    const std::array<Index, 4> valid_lengths{sequence_length, 11, 5, 1};
    MatrixR data = dataset.get_data();
    for (Index sample = 0; sample < samples_number; ++sample)
        for (Index position = 0; position < sequence_length; ++position)
            data(sample, position) = position < valid_lengths[size_t(sample)]
                ? float(1 + (sample * sequence_length + position) % (vocabulary_size - 1))
                : 0.0f;
    dataset.set_data(std::move(data));

    const auto build = [&](const bool fused)
    {
        auto network = make_unique<Network>();

        auto embedding = make_unique<Embedding>(Shape{vocabulary_size, sequence_length},
                                                embedding_dimension, "embedding");
        embedding->set_add_positional_encoding(true);
        network->add_layer(std::move(embedding), {-1});

        network->add_layer(make_unique<Normalization3d>(
                               Shape{sequence_length, embedding_dimension}, "normalization"),
                           {0});

        auto attention = make_unique<MultiHeadAttention>(
            Shape{sequence_length, embedding_dimension}, heads_number);
        attention->set_sdpa_min_sequence_length(1);
        attention->set_sdpa_auto(fused);
        network->add_layer(std::move(attention), {1});

        network->add_layer(make_unique<Flatten>(network->get_output_shape()));
        network->compile();
        return network;
    };

    const auto gradient_of = [&](Network& network)
    {
        Loss loss(&network, &dataset);
        return calculate_gradient(loss);
    };

    const auto cpu_network = build(false);
    cpu_network->set_parameters_random();

    // A normalization starts at gamma = 1, beta = 0, which maps a zero row to
    // zero and so leaves the padding visible to the scan after all. Training
    // moves the shift off zero, and that is the state this test needs: with a
    // nonzero beta the padded rows are ordinary values and the exported lengths
    // are the only thing that still knows they are padding.
    cpu_network->get_layer(1)->get_parameter_views()[1].as_vector().setConstant(0.25f);

    const VectorR parameters = read_host_parameters(*cpu_network);
    const VectorR cpu_gradient = gradient_of(*cpu_network);

    Configuration::instance().set(Device::CUDA, Type::FP32);

    const auto unfused_network = build(false);
    unfused_network->set_parameters(parameters);
    ASSERT_FALSE(static_cast<MultiHeadAttention*>(unfused_network->get_layer(2).get())->should_use_sdpa());

    const auto fused_network = build(true);
    fused_network->set_parameters(parameters);
    ASSERT_TRUE(static_cast<MultiHeadAttention*>(fused_network->get_layer(2).get())->should_use_sdpa());

    const VectorR unfused_gradient = gradient_of(*unfused_network);
    const VectorR fused_gradient   = gradient_of(*fused_network);

    ASSERT_EQ(cpu_gradient.size(), fused_gradient.size());

    // Both GPU paths are held to the tolerance SdpaAttentionBackwardGradient
    // already uses, which is set by the BF16 cast cuDNN's fused attention forces
    // on an FP32 network, not by the mask. Ignoring the exported lengths would
    // leave the fused path attending over the padding -- and the positional
    // encoding makes those rows nonzero, so nothing else would mask them -- for
    // a disagreement of order one rather than of order the tolerance.
    EXPECT_LT(relative_difference(cpu_gradient, unfused_gradient), 2.0e-2f);
    EXPECT_LT(relative_difference(cpu_gradient, fused_gradient), 2.0e-2f);
}

// zero_padded_queries asks attention for exactly-zero output rows at padded
// query positions, and vetoes fused attention to get them, because cuDNN does
// not document what it writes outside the valid region. The only reason anyone
// wanted those zeros was that average pooling used to recover the sequence
// length by looking for zero rows. It reads the exported lengths now, so the
// padded rows are read by nobody and what cuDNN leaves in them stops being a
// question that has to be answered.
//
// This is the network that made the demand -- an Embedding, attention, and an
// averaging pool -- with the demand withdrawn. Fused and unfused have to reach
// the same gradient through it. Note what is NOT claimed: that the two agree
// row by row inside attention. They do not, and need not. Even unfused, a
// padded query row is a weighted average of the valid values rather than zero,
// because zeroing it is exactly the thing this network no longer asks for.
TEST_F(GpuComparison, SdpaMatchesUnfusedThroughAveragePoolingOnPaddedBatches)
{
    if (!MultiHeadAttention::sdpa_supported(Type::FP32, Device::CUDA))
        GTEST_SKIP() << "SDPA is not available in this build.";

    const Index samples_number = 4;
    const Index sequence_length = 16;
    const Index embedding_dimension = 32;
    const Index heads_number = 2;
    const Index vocabulary_size = 24;
    const Index targets_number = 2;

    Configuration::instance().set(Device::CPU, Type::FP32);

    TabularDataset dataset(samples_number, Shape{sequence_length}, Shape{targets_number});
    set_seed(29);
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    const std::array<Index, 4> valid_lengths{sequence_length, 11, 5, 1};
    MatrixR data = dataset.get_data();
    for (Index sample = 0; sample < samples_number; ++sample)
        for (Index position = 0; position < sequence_length; ++position)
            data(sample, position) = position < valid_lengths[size_t(sample)]
                ? float(1 + (sample * sequence_length + position) % (vocabulary_size - 1))
                : 0.0f;
    dataset.set_data(std::move(data));

    const auto build = [&](const bool fused)
    {
        auto network = make_unique<Network>();

        auto embedding = make_unique<Embedding>(Shape{vocabulary_size, sequence_length},
                                                embedding_dimension, "embedding");
        embedding->set_add_positional_encoding(true);
        network->add_layer(std::move(embedding), {-1});

        auto attention = make_unique<MultiHeadAttention>(
            Shape{sequence_length, embedding_dimension}, heads_number);
        attention->set_sdpa_min_sequence_length(1);
        attention->set_sdpa_auto(fused);
        network->add_layer(std::move(attention), {0});

        network->add_layer(make_unique<Pooling3d>(Shape{sequence_length, embedding_dimension},
                                                  PoolingMethod::AveragePooling, "pool"), {1});

        network->add_layer(make_unique<opennn::Dense>(network->get_layer(2)->get_output_shape(),
                                                      dataset.get_target_shape()), {2});
        network->compile();
        return network;
    };

    const auto gradient_of = [&](Network& network)
    {
        Loss loss(&network, &dataset);
        return calculate_gradient(loss);
    };

    const auto cpu_network = build(false);
    cpu_network->set_parameters_random();

    const VectorR parameters = read_host_parameters(*cpu_network);
    const VectorR cpu_gradient = gradient_of(*cpu_network);

    Configuration::instance().set(Device::CUDA, Type::FP32);

    const auto unfused_network = build(false);
    unfused_network->set_parameters(parameters);
    ASSERT_FALSE(static_cast<MultiHeadAttention*>(unfused_network->get_layer(1).get())->should_use_sdpa());

    const auto fused_network = build(true);
    fused_network->set_parameters(parameters);

    // The veto is what this test is about: with no zero_padded_queries asked
    // for, a padded batch is allowed to reach cuDNN's fused attention at all.
    ASSERT_TRUE(static_cast<MultiHeadAttention*>(fused_network->get_layer(1).get())->should_use_sdpa());

    const VectorR unfused_gradient = gradient_of(*unfused_network);
    const VectorR fused_gradient   = gradient_of(*fused_network);

    ASSERT_EQ(cpu_gradient.size(), fused_gradient.size());

    EXPECT_LT(relative_difference(cpu_gradient, unfused_gradient), 2.0e-2f);
    EXPECT_LT(relative_difference(cpu_gradient, fused_gradient), 2.0e-2f);
}

#endif
