// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"
#include "tests/common/numerical_derivatives.h"
#include "tests/common/test_helpers.h"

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
#include "opennn/network/operators/cudnn_rnn.h"
#include "opennn/network/layers/convolutional_layer.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/network/layers/embedding_layer.h"
#include "opennn/network/layers/flatten_layer.h"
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
    bool allows_bf16_input_cast(size_t) const noexcept override { return false; }
    Shape get_output_shape() const override { return input_shape; }
    vector<TensorSpec> get_forward_specs(Index) const override { return {}; }

    void forward_propagate(ForwardPropagation& propagation, size_t layer, ForwardPropagationMode) override
    {
        called = true;
        observed_input = propagation.inputs[layer].front();
    }

    bool called = false;
    TensorView observed_input;
};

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
    network.compile();

    Tensor2 input(1, 1);
    input(0, 0) = 257.0f; // BF16 rounds this identifier to 256.

    ForwardPropagation propagation(1, &network, ForwardPropagationMode::Inference);
    network.forward_propagate({TensorView(input.data(), {1, 1})}, propagation,
                              ForwardPropagationMode::Inference);

    ASSERT_TRUE(probe_ptr->called);
    ASSERT_EQ(probe_ptr->observed_input.get_type(), Type::FP32);
    ASSERT_EQ(probe_ptr->observed_input.get_device(), Device::CUDA);

    float observed = 0.0f;
    device::copy_async(&observed, probe_ptr->observed_input.get_data(), sizeof(float),
                       device::CopyKind::DeviceToHost);
    device::synchronize();
    EXPECT_EQ(observed, 257.0f);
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
    cpu_loss.set_error(Loss::Error::MeanSquaredError);
    const VectorR cpu_gradient = calculate_gradient(cpu_loss);

    Configuration::instance().set(Device::CUDA, Type::FP32);
    ApproximationNetwork gpu_network({inputs_number}, {6, 5}, {outputs_number});
    gpu_network.set_parameters(parameters);

    Loss gpu_loss(&gpu_network, &dataset);
    gpu_loss.set_error(Loss::Error::MeanSquaredError);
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
    cpu_network.add_layer(make_unique<opennn::Dense>(Shape{inputs_number}, Shape{hidden_number}, "GELUTanh"));
    cpu_network.add_layer(make_unique<opennn::Dense>(Shape{hidden_number}, Shape{outputs_number}, "Identity"));
    cpu_network.compile();
    cpu_network.set_parameters_random();
    const VectorR parameters = read_host_parameters(cpu_network);
    const MatrixR cpu_outputs = cpu_network.calculate_outputs(inputs);

    Configuration::instance().set(Device::CUDA, Type::FP32);
    Network gpu_network;
    gpu_network.add_layer(make_unique<opennn::Dense>(Shape{inputs_number}, Shape{hidden_number}, "GELUTanh"));
    gpu_network.add_layer(make_unique<opennn::Dense>(Shape{hidden_number}, Shape{outputs_number}, "Identity"));
    gpu_network.compile();
    gpu_network.set_parameters(parameters);
    const MatrixR gpu_outputs = gpu_network.calculate_outputs(inputs);

    ASSERT_EQ(cpu_outputs.rows(), gpu_outputs.rows());
    ASSERT_EQ(cpu_outputs.cols(), gpu_outputs.cols());
    EXPECT_LT(relative_difference(cpu_outputs, gpu_outputs), 1.0e-3f);
}

TEST_F(GpuComparison, DenseGeluTanhFusedGradient)
{
    const Index samples_number = 6;
    const Index inputs_number = 4;
    const Index hidden_number = 16;
    const Index outputs_number = 2;

    Configuration::instance().set(Device::CPU, Type::FP32);
    TabularDataset dataset(samples_number, {inputs_number}, {outputs_number});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    Network cpu_network;
    cpu_network.add_layer(make_unique<opennn::Dense>(Shape{inputs_number}, Shape{hidden_number}, "GELUTanh"));
    cpu_network.add_layer(make_unique<opennn::Dense>(Shape{hidden_number}, Shape{outputs_number}, "Identity"));
    cpu_network.compile();
    cpu_network.set_parameters_random();
    const VectorR parameters = read_host_parameters(cpu_network);

    Loss cpu_loss(&cpu_network, &dataset);
    cpu_loss.set_error(Loss::Error::MeanSquaredError);
    const VectorR cpu_gradient = calculate_gradient(cpu_loss);

    Configuration::instance().set(Device::CUDA, Type::FP32);
    Network gpu_network;
    gpu_network.add_layer(make_unique<opennn::Dense>(Shape{inputs_number}, Shape{hidden_number}, "GELUTanh"));
    gpu_network.add_layer(make_unique<opennn::Dense>(Shape{hidden_number}, Shape{outputs_number}, "Identity"));
    gpu_network.compile();
    gpu_network.set_parameters(parameters);

    Loss gpu_loss(&gpu_network, &dataset);
    gpu_loss.set_error(Loss::Error::MeanSquaredError);
    const VectorR gpu_gradient = calculate_gradient(gpu_loss);

    ASSERT_EQ(cpu_gradient.size(), gpu_gradient.size());
    EXPECT_LT(relative_difference(cpu_gradient, gpu_gradient), 1.0e-3f);
}

#ifdef _WIN32
#define setenv(name, value, overwrite) _putenv_s(name, value)
#define unsetenv(name) _putenv_s(name, "")
#endif

namespace
{
struct ScopedDreluFusionEnv
{
    ScopedDreluFusionEnv()  { setenv("OPENNN_DRELU_FUSION", "1", 1); }
    ~ScopedDreluFusionEnv() { unsetenv("OPENNN_DRELU_FUSION"); }
};
}

TEST_F(GpuComparison, DenseDreluFusedGradient)
{
    const ScopedDreluFusionEnv fusion_env;

    const Index samples_number = 6;
    const Index inputs_number = 4;
    const Index hidden_number = 128;
    const Index outputs_number = 2;

    Configuration::instance().set(Device::CPU, Type::FP32);
    TabularDataset dataset(samples_number, {inputs_number}, {outputs_number});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    Network cpu_network;
    cpu_network.add_layer(make_unique<opennn::Dense>(Shape{inputs_number}, Shape{hidden_number}, "ReLU"));
    cpu_network.add_layer(make_unique<opennn::Dense>(Shape{hidden_number}, Shape{hidden_number}, "ReLU"));
    cpu_network.add_layer(make_unique<opennn::Dense>(Shape{hidden_number}, Shape{outputs_number}, "Identity"));
    cpu_network.compile();
    cpu_network.set_parameters_random();
    const VectorR parameters = read_host_parameters(cpu_network);

    Loss cpu_loss(&cpu_network, &dataset);
    cpu_loss.set_error(Loss::Error::MeanSquaredError);
    const VectorR cpu_gradient = calculate_gradient(cpu_loss);

    Configuration::instance().set(Device::CUDA, Type::FP32);
    Network gpu_network;
    gpu_network.add_layer(make_unique<opennn::Dense>(Shape{inputs_number}, Shape{hidden_number}, "ReLU"));
    gpu_network.add_layer(make_unique<opennn::Dense>(Shape{hidden_number}, Shape{hidden_number}, "ReLU"));
    gpu_network.add_layer(make_unique<opennn::Dense>(Shape{hidden_number}, Shape{outputs_number}, "Identity"));
    gpu_network.compile();
    gpu_network.set_parameters(parameters);

    const auto* hidden_2 = dynamic_cast<const opennn::Dense*>(gpu_network.get_layers()[1].get());
    const auto* output_layer = dynamic_cast<const opennn::Dense*>(gpu_network.get_layers()[2].get());
    ASSERT_NE(hidden_2, nullptr);
    ASSERT_NE(output_layer, nullptr);
    EXPECT_TRUE(hidden_2->drelu_fusion_wired());
    EXPECT_TRUE(output_layer->drelu_fusion_wired());

    MatrixR fusion_inputs(samples_number, inputs_number);
    fusion_inputs.setRandom();
    const vector<TensorView> fusion_input_views = {
        TensorView(fusion_inputs.data(), {samples_number, inputs_number})
    };
    ForwardPropagation first_forward(samples_number, &gpu_network);
    ForwardPropagation second_forward(samples_number, &gpu_network);
    gpu_network.forward_propagate(fusion_input_views, first_forward, ForwardPropagationMode::Training);
    gpu_network.forward_propagate(fusion_input_views, second_forward, ForwardPropagationMode::Training);

    ASSERT_EQ(first_forward.drelu_fused_by_layer[0], 1);
    ASSERT_EQ(first_forward.drelu_fused_by_layer[1], 1);
    ASSERT_EQ(second_forward.drelu_fused_by_layer[0], 1);

    const auto first_mask = ranges::find_if(
        first_forward.slots[0],
        [](const TensorView& slot) { return slot.is_int8() && !slot.empty(); });
    const auto second_mask = ranges::find_if(
        second_forward.slots[0],
        [](const TensorView& slot) { return slot.is_int8() && !slot.empty(); });
    ASSERT_NE(first_mask, first_forward.slots[0].end());
    ASSERT_NE(second_mask, second_forward.slots[0].end());
    EXPECT_NE(first_mask->get_data(), second_mask->get_data());

    Loss gpu_loss(&gpu_network, &dataset);
    gpu_loss.set_error(Loss::Error::MeanSquaredError);
    const VectorR gpu_gradient = calculate_gradient(gpu_loss);

    ASSERT_EQ(cpu_gradient.size(), gpu_gradient.size());
    EXPECT_LT(relative_difference(cpu_gradient, gpu_gradient), 1.0e-3f);
}

// Without the DReLU epilogue each ReLU layer reduces its own bias gradient:
// the first in the pass that applies its derivative, the second inside the
// one-output head's backward kernel. Both reductions against the CPU.
TEST_F(GpuComparison, DenseFusedBiasReductionGradient)
{
    const Index samples_number = 37;
    const Index inputs_number = 4;
    const Index hidden_number = 128;

    Configuration::instance().set(Device::CPU, Type::FP32);
    TabularDataset dataset(samples_number, {inputs_number}, {1});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    const auto build = [&](Network& network)
    {
        network.add_layer(make_unique<opennn::Dense>(Shape{inputs_number}, Shape{hidden_number}, "ReLU"));
        network.add_layer(make_unique<opennn::Dense>(Shape{hidden_number}, Shape{hidden_number}, "ReLU"));
        network.add_layer(make_unique<opennn::Dense>(Shape{hidden_number}, Shape{1}, "Identity"));
        network.compile();
    };

    Network cpu_network;
    build(cpu_network);
    cpu_network.set_parameters_random();
    const VectorR parameters = read_host_parameters(cpu_network);

    Loss cpu_loss(&cpu_network, &dataset);
    cpu_loss.set_error(Loss::Error::MeanSquaredError);
    const VectorR cpu_gradient = calculate_gradient(cpu_loss);

    Configuration::instance().set(Device::CUDA, Type::FP32);
    Network gpu_network;
    build(gpu_network);
    gpu_network.set_parameters(parameters);

    const auto* output_layer = dynamic_cast<const opennn::Dense*>(gpu_network.get_layers()[2].get());
    ASSERT_NE(output_layer, nullptr);
    EXPECT_TRUE(output_layer->single_output_relu_fusion_wired());

    Loss gpu_loss(&gpu_network, &dataset);
    gpu_loss.set_error(Loss::Error::MeanSquaredError);
    const VectorR gpu_gradient = calculate_gradient(gpu_loss);

    ASSERT_EQ(cpu_gradient.size(), gpu_gradient.size());
    EXPECT_LT(relative_difference(cpu_gradient, gpu_gradient), 1.0e-3f);
}

// A first layer over 28 features, rows that are not 16-byte multiples, and a
// long batch: its BF16 weight gradient may run split along the rows, the
// slices' FP32 products added in order. Whichever form the timing keeps, the
// gradient matches the CPU's.
TEST_F(GpuComparison, NarrowInputBf16WeightGradientMatchesCpu)
{
    if (device::cuda_compute_capability() < 80)
        GTEST_SKIP() << "BF16 training needs compute capability 8.0.";

    const Index samples_number = 4096;
    const Index inputs_number = 28;
    const Index hidden_number = 256;

    Configuration::instance().set(Device::CPU, Type::FP32);
    TabularDataset dataset(samples_number, {inputs_number}, {1});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    const auto build = [&](Network& network)
    {
        network.add_layer(make_unique<opennn::Dense>(Shape{inputs_number}, Shape{hidden_number}, "ReLU"));
        network.add_layer(make_unique<opennn::Dense>(Shape{hidden_number}, Shape{1}, "Identity"));
        network.compile();
    };

    Network cpu_network;
    build(cpu_network);
    cpu_network.set_parameters_random();
    const VectorR parameters = read_host_parameters(cpu_network);

    Loss cpu_loss(&cpu_network, &dataset);
    cpu_loss.set_error(Loss::Error::MeanSquaredError);
    const VectorR cpu_gradient = calculate_gradient(cpu_loss);

    Configuration::instance().set(Device::CUDA, Type::BF16);
    Network gpu_network;
    build(gpu_network);
    gpu_network.set_parameters(parameters);

    Loss gpu_loss(&gpu_network, &dataset);
    gpu_loss.set_error(Loss::Error::MeanSquaredError);
    const VectorR gpu_gradient = calculate_gradient(gpu_loss);

    ASSERT_EQ(cpu_gradient.size(), gpu_gradient.size());
    EXPECT_LT(relative_difference(cpu_gradient, gpu_gradient), 2.0e-2f);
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

    Configuration::instance().set(Device::CPU, Type::FP32);
    TabularDataset dataset(samples_number, {inputs_number}, {1});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    const auto build = [&](Network& network)
    {
        network.add_layer(make_unique<opennn::Dense>(Shape{inputs_number}, Shape{hidden_number}, "ReLU"));
        network.add_layer(make_unique<opennn::Dense>(Shape{hidden_number}, Shape{hidden_number}, "ReLU"));
        network.add_layer(make_unique<opennn::Dense>(Shape{hidden_number}, Shape{1}, "Identity"));
        network.compile();
    };

    Network cpu_network;
    build(cpu_network);
    cpu_network.set_parameters_random();
    const VectorR parameters = read_host_parameters(cpu_network);

    Loss cpu_loss(&cpu_network, &dataset);
    cpu_loss.set_error(Loss::Error::MeanSquaredError);
    const VectorR cpu_gradient = calculate_gradient(cpu_loss);

    Configuration::instance().set(Device::CUDA, Type::BF16);
    Network gpu_network;
    build(gpu_network);
    gpu_network.set_parameters(parameters);

    MatrixR inputs(samples_number, inputs_number);
    inputs.setRandom();
    ForwardPropagation forward(samples_number, &gpu_network);
    gpu_network.forward_propagate({TensorView(inputs.data(), {samples_number, inputs_number})},
                                  forward, ForwardPropagationMode::Training);
    ASSERT_EQ(forward.drelu_fused_by_layer[0], CombinationOperator::relu_mask_for_own_backward);

    const auto mask = ranges::find_if(forward.slots[0],
        [](const TensorView& slot) { return slot.is_int8() && !slot.empty(); });
    ASSERT_NE(mask, forward.slots[0].end());
    const TensorView& hidden = forward.slots[0].back();
    ASSERT_EQ(hidden.size(), samples_number * hidden_number);

    vector<float> hidden_host(static_cast<size_t>(hidden.size()));
    vector<uint8_t> bits(static_cast<size_t>(mask->size()));
    copy_device_to_host_float(hidden.get_data(), hidden.get_type(), hidden.size(),
                              hidden_host.data(), device::get_compute_stream());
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

    Loss gpu_loss(&gpu_network, &dataset);
    gpu_loss.set_error(Loss::Error::MeanSquaredError);
    const VectorR gpu_gradient = calculate_gradient(gpu_loss);

    ASSERT_EQ(cpu_gradient.size(), gpu_gradient.size());
    EXPECT_LT(relative_difference(cpu_gradient, gpu_gradient), 2.0e-2f);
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
        auto first = make_unique<opennn::Dense>(Shape{inputs_number}, Shape{hidden_number}, "ReLU");
        first->set_transposed_inference(true);
        network.add_layer(std::move(first));
        network.add_layer(make_unique<opennn::Dense>(Shape{hidden_number}, Shape{hidden_number}, "ReLU"));
        network.add_layer(make_unique<opennn::Dense>(Shape{hidden_number}, Shape{1}, "Sigmoid"));
        network.compile();
    };

    const auto transposed = [](Network& network, Index layer)
    {
        for (Operator* op : network.get_layer(layer)->get_operators())
            if (const auto* combination = dynamic_cast<const CombinationOperator*>(op))
                return combination->transposed_inference_active;
        return false;
    };

    MatrixR inputs(samples_number, inputs_number);
    inputs.setRandom();

    Configuration::instance().set(Device::CPU, Type::FP32);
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

        Buffer input_buffer;
        const Index input_bytes = inputs.size() * Index(sizeof(float));
        input_buffer.resize_bytes(input_bytes, Device::CUDA);
        device::copy_async(input_buffer.data(), inputs.data(), input_bytes, device::CopyKind::HostToDevice);
        const TensorView input_view(input_buffer.data(), {samples_number, inputs_number}, Type::FP32, Device::CUDA);

        ForwardPropagation forward_propagation(samples_number, &network, ForwardPropagationMode::Inference);
        network.upload_parameters_bf16_inference();

        // fp32 is deployed to compact storage only where it is transposed.
        const bool deployed = type == Type::BF16 || fp32_inference_weights_transposed();
        EXPECT_EQ(transposed(network, 0), deployed);
        if (type == Type::FP32 && deployed)
            EXPECT_EQ(transposed(network, 1), relu_head_reads_transposed_weights(Type::FP32));
        EXPECT_FALSE(transposed(network, 2));

        // The first pass may time the fused head against the two layers in turn.
        for (int pass = 0; pass < 2; ++pass)
        {
            const TensorView outputs = network.calculate_outputs_resident({input_view}, forward_propagation, true);
            vector<float> host(size_t(outputs.size()));
            device::synchronize();
            copy_device_to_host_float(outputs.get_data(), outputs.get_type(), outputs.size(), host.data(),
                                      device::get_compute_stream());
            device::synchronize();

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

        vector<float> input(input_size), weights(weight_size), residual(output_size), pairs(2 * size_t(d.kernels));
        for (float& value : input) value = uniform(generator);
        for (float& value : weights) value = 0.2f * uniform(generator);
        for (float& value : residual) value = uniform(generator);
        for (Index k = 0; k < d.kernels; ++k)
        {
            pairs[2 * size_t(k)] = 1.0f + 0.5f * uniform(generator);
            pairs[2 * size_t(k) + 1] = 0.25f * uniform(generator);
        }

        vector<double> reference(output_size);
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
                                    sum += double(input[((size_t(n) * d.height + h) * d.width + w) * d.channels + c])
                                         * double(weights[((size_t(k) * d.kernel_height + r) * d.kernel_width + s) * d.channels + c]);
                            }
                        const size_t index = ((size_t(n) * d.output_height + p) * d.output_width + q) * d.kernels + k;
                        double value = double(pairs[2 * size_t(k)]) * sum + double(pairs[2 * size_t(k) + 1]);
                        if (test_case.residual) value += double(residual[index]);
                        reference[index] = test_case.relu ? max(value, 0.0) : value;
                    }

        double largest = 0.0;
        for (const double value : reference) largest = max(largest, abs(value));

        Buffer device_input, device_weights, device_residual, device_pairs, device_output;
        device_input.resize_bytes(Index(input_size * sizeof(float)), Device::CUDA);
        device_weights.resize_bytes(Index(weight_size * sizeof(float)), Device::CUDA);
        device_residual.resize_bytes(Index(output_size * sizeof(float)), Device::CUDA);
        device_pairs.resize_bytes(Index(pairs.size() * sizeof(float)), Device::CUDA);
        device_output.resize_bytes(Index(output_size * sizeof(float)), Device::CUDA);
        ASSERT_EQ(cudaMemcpy(device_input.as<float>(), input.data(), input_size * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(device_weights.as<float>(), weights.data(), weight_size * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(device_residual.as<float>(), residual.data(), output_size * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(device_pairs.as<float>(), pairs.data(), pairs.size() * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);

        for (int variant = 0; variant < cutlass_convolution_variant_count(); ++variant)
        {
            ASSERT_EQ(cudaMemset(device_output.as<float>(), 0xff, output_size * sizeof(float)), cudaSuccess);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            ASSERT_TRUE(cutlass_convolution_forward(variant, d, device_input.as<float>(), device_weights.as<float>(),
                                                    device_pairs.as<float>(),
                                                    test_case.residual ? device_residual.as<float>() : nullptr,
                                                    device_output.as<float>(), test_case.relu, nullptr))
                << "variant " << variant;
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

            vector<float> output(output_size);
            ASSERT_EQ(cudaMemcpy(output.data(), device_output.as<float>(), output_size * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);

            double worst = 0.0;
            for (size_t i = 0; i < output_size; ++i)
            {
                ASSERT_TRUE(isfinite(output[i])) << "variant " << variant << " left element " << i << " unwritten";
                worst = max(worst, abs(double(output[i]) - reference[i]));
            }
            EXPECT_LT(worst / largest, 5.0e-3) << "variant " << variant << ", case " << d.height << "x" << d.width
                                               << "x" << d.channels << " k" << d.kernel_height << "x" << d.kernels
                                               << " s" << d.row_stride;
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
    const opennn_test::Fp32Guard fp32_guard;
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
    cpu_loss.set_error(Loss::Error::MeanSquaredError);
    const VectorR cpu_gradient = calculate_gradient(cpu_loss);

    Configuration::instance().set(Device::CUDA, Type::FP32);
    Network gpu_network;
    build_network(gpu_network);
    gpu_network.set_parameters(parameters);

    Loss gpu_loss(&gpu_network, &dataset);
    gpu_loss.set_error(Loss::Error::MeanSquaredError);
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
    cpu_loss.set_error(Loss::Error::MeanSquaredError);
    const VectorR numerical_gradient = calculate_numerical_gradient(cpu_loss);

    Configuration::instance().set(Device::CUDA, Type::FP32);
    Network gpu_network;
    build_network(gpu_network);
    gpu_network.set_parameters(parameters);

    Loss gpu_loss(&gpu_network, &dataset);
    gpu_loss.set_error(Loss::Error::MeanSquaredError);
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
    cpu_loss.set_error(Loss::Error::MeanSquaredError);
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
        gpu_loss.set_error(Loss::Error::MeanSquaredError);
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
    cpu_loss.set_error(Loss::Error::MeanSquaredError);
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
        gpu_loss.set_error(Loss::Error::MeanSquaredError);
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
        gpu_loss.set_error(Loss::Error::MeanSquaredError);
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
    cpu_loss.set_error(Loss::Error::MeanSquaredError);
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
        gpu_loss.set_error(Loss::Error::MeanSquaredError);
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

    const Index input_bytes = inputs.size() * Index(sizeof(float));
    Buffer input_buffer;
    input_buffer.resize_bytes(input_bytes, Device::CUDA);
    device::copy_async(input_buffer.data(), inputs.data(), input_bytes,
                       device::CopyKind::HostToDevice);
    device::synchronize();

    const TensorView input_view(input_buffer.data(),
                                Shape{samples_number, height, width, channels},
                                Type::FP32, Device::CUDA);

    ForwardPropagation forward_propagation(samples_number, &network);

    const auto read_outputs = [](const TensorView& outputs)
    {
        vector<float> host(size_t(outputs.size()));
        device::synchronize();
        copy_device_to_host_float(outputs.get_data(), outputs.get_type(), outputs.size(),
                                  host.data(), device::get_compute_stream());
        device::synchronize();
        return host;
    };

    network.calculate_outputs_resident({input_view}, forward_propagation, true);
    const TensorView eager_view =
        network.calculate_outputs_resident({input_view}, forward_propagation, false);
    const vector<float> reference = read_outputs(eager_view);

    forward_propagation.set_cuda_graph(true);
    network.calculate_outputs_resident({input_view}, forward_propagation, true);
    network.calculate_outputs_resident({input_view}, forward_propagation, false);
    ASSERT_TRUE(static_cast<bool>(forward_propagation.inference_graph_exec));

    for (Index i = 0; i < 3; ++i)
    {
        const TensorView replay_view =
            network.calculate_outputs_resident({input_view}, forward_propagation, false);
        const vector<float> replayed = read_outputs(replay_view);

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

    const Index input_bytes = inputs.size() * Index(sizeof(float));
    Buffer input_buffer;
    input_buffer.resize_bytes(input_bytes, Device::CUDA);
    device::copy_async(input_buffer.data(), inputs.data(), input_bytes,
                       device::CopyKind::HostToDevice);
    device::synchronize();

    const TensorView input_view(input_buffer.data(),
                                Shape{samples_number, height, width, channels},
                                Type::FP32, Device::CUDA);

    ForwardPropagation forward_propagation(samples_number, &network);
    forward_propagation.set_cuda_graph(true);

    network.calculate_outputs_resident({input_view}, forward_propagation, true);
    network.calculate_outputs_resident({input_view}, forward_propagation, false);
    ASSERT_TRUE(static_cast<bool>(forward_propagation.inference_graph_exec));

    const auto read_outputs = [](const TensorView& outputs)
    {
        vector<float> host(size_t(outputs.size()));
        device::synchronize();
        copy_device_to_host_float(outputs.get_data(), outputs.get_type(), outputs.size(),
                                  host.data(), device::get_compute_stream());
        device::synchronize();
        return host;
    };

    const vector<float> reference =
        read_outputs(network.calculate_outputs_resident({input_view}, forward_propagation, false));

    // upload_parameters = true re-uploads into the buffers the graph already
    // captured, so the addresses do not move and the graph stays valid. It used
    // to be reset unconditionally here, which discarded the graph on every call
    // and left the argument's default -- true -- as the slow path.
    const vector<float> uploaded =
        read_outputs(network.calculate_outputs_resident({input_view}, forward_propagation, true));

    EXPECT_TRUE(static_cast<bool>(forward_propagation.inference_graph_exec))
        << "re-uploading unchanged parameters discarded the captured CUDA graph";

    ASSERT_EQ(reference.size(), uploaded.size());
    for (size_t i = 0; i < reference.size(); ++i)
        EXPECT_NEAR(reference[i], uploaded[i], 1.0e-6f);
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

    const Index input_bytes = inputs.size() * Index(sizeof(float));
    Buffer input_buffer;
    input_buffer.resize_bytes(input_bytes, Device::CUDA);
    device::copy_async(input_buffer.data(), inputs.data(), input_bytes,
                       device::CopyKind::HostToDevice);
    Buffer second_input_buffer;
    second_input_buffer.resize_bytes(input_bytes, Device::CUDA);
    device::copy_async(second_input_buffer.data(), inputs.data(), input_bytes,
                       device::CopyKind::HostToDevice);
    device::synchronize();

    const TensorView input_view(input_buffer.data(),
                                Shape{samples_number, height, width, channels},
                                Type::FP32, Device::CUDA);
    const TensorView second_input_view(second_input_buffer.data(),
                                       Shape{samples_number, height, width, channels},
                                       Type::FP32, Device::CUDA);

    ForwardPropagation forward_propagation(samples_number, &network);

    const auto read_outputs = [](const TensorView& outputs)
    {
        vector<float> host(size_t(outputs.size()));
        device::synchronize();
        copy_device_to_host_float(outputs.get_data(), outputs.get_type(), outputs.size(),
                                  host.data(), device::get_compute_stream());
        device::synchronize();
        return host;
    };

    forward_propagation.set_cuda_graph(true);
    network.calculate_outputs_resident({input_view}, forward_propagation, true);
    const TensorView first_eager_view =
        network.calculate_outputs_resident({input_view}, forward_propagation, false);
    const vector<float> first_outputs = read_outputs(first_eager_view);
    ASSERT_TRUE(static_cast<bool>(forward_propagation.inference_graph_exec));

    const TensorView mismatch_view =
        network.calculate_outputs_resident({second_input_view}, forward_propagation, false);
    const vector<float> mismatch_outputs = read_outputs(mismatch_view);
    ASSERT_TRUE(static_cast<bool>(forward_propagation.inference_graph_exec));
    for (size_t j = 0; j < first_outputs.size(); ++j)
        ASSERT_NEAR(first_outputs[j], mismatch_outputs[j], 1.0e-6f);

    network.set_parameters(shifted_parameters);

    // set_parameters copies into the device buffer the graph already captured,
    // so the addresses do not move and a replay reads the new values. This used
    // to discard the graph unconditionally, which made upload_parameters = true
    // -- the argument's default -- recapture on every single call.
    network.calculate_outputs_resident({input_view}, forward_propagation, true);
    ASSERT_TRUE(static_cast<bool>(forward_propagation.inference_graph_exec));

    // The reference comes from a propagation of its own with no graph, so it is
    // independent of whatever the graph under test does.
    ForwardPropagation eager_propagation(samples_number, &network);
    const vector<float> second_reference =
        read_outputs(network.calculate_outputs_resident({input_view}, eager_propagation, true));

    const TensorView replay_view =
        network.calculate_outputs_resident({input_view}, forward_propagation, false);
    const vector<float> replayed = read_outputs(replay_view);

    ASSERT_TRUE(static_cast<bool>(forward_propagation.inference_graph_exec));

    float max_change = 0.0f;
    for (size_t j = 0; j < first_outputs.size(); ++j)
        max_change = max(max_change, abs(first_outputs[j] - second_reference[j]));
    EXPECT_GT(max_change, 1.0e-4f);

    // The point of the test: the graph that survived the parameter change still
    // produces the values that change implies, rather than the ones it was
    // captured with.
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

    // Pixel values, each image brighter than the one before: the scaling layer
    // divides by 255, and the global average pooling makes images of
    // identically distributed pixels all look alike to the classifier.
    Tensor4 inputs(samples_number, input_shape[0], input_shape[1], input_shape[2]);
    const Index pixels = inputs.size() / samples_number;
    for (Index sample = 0; sample < samples_number; ++sample)
        set_random_uniform(VectorMap(inputs.data() + sample * pixels, pixels),
                           0.0f, 255.0f * float(sample + 1) / float(samples_number));

    Configuration::instance().set(Device::CUDA, Type::BF16);
    // Glorot, not set_parameters_random: weights in [-1, 1] grow the
    // activations layer after layer until the outputs no longer depend on the
    // input, and a wrong fold would go unseen.
    ResNet mirrored_network(input_shape, {1, 1, 1, 1}, Shape{8, 16, 32, 64}, Shape{5}, true);
    mirrored_network.set_parameters_glorot();
    const VectorR parameters = read_host_parameters(mirrored_network);

    // Running means in [-0.1, 0.1] and variances in [0.5, 1.5]: away from their
    // initial zero and one, so that the fold has a scale and a shift to carry,
    // but not so far that the ReLUs zero every activation and hide any error
    // in it. Each batch normalization keeps its means, then its variances.
    VectorR states = VectorR::Zero(mirrored_network.get_states_buffer_size());
    Index offset = 0;
    for (const auto& layer : mirrored_network.get_layers())
    {
        const vector<TensorSpec> specs = layer->get_state_specs();
        for (size_t i = 0; i < specs.size(); ++i)
        {
            const Index size = specs[i].shape.size();
            if (i % 2 == 0)
                set_random_uniform(VectorMap(states.data() + offset, size), -0.1f, 0.1f);
            else
                set_random_uniform(VectorMap(states.data() + offset, size), 0.5f, 1.5f);
            offset += get_aligned_size(size);
        }
    }
    mirrored_network.set_states(states);

    const Index input_bytes = inputs.size() * Index(sizeof(float));
    Buffer input_buffer;
    input_buffer.resize_bytes(input_bytes, Device::CUDA);
    device::copy_async(input_buffer.data(), inputs.data(), input_bytes,
                       device::CopyKind::HostToDevice);
    device::synchronize();

    const TensorView input_view(input_buffer.data(),
                                Shape{samples_number, input_shape[0], input_shape[1], input_shape[2]},
                                Type::FP32, Device::CUDA);

    // The features the classifier reads, not its probabilities: a softmax over
    // five nearly equal logits squeezes any difference into the last bf16 step.
    const auto features_of = [&](Network& served)
    {
        ForwardPropagation forward_propagation(samples_number, &served);
        served.calculate_outputs_resident({input_view}, forward_propagation, true);
        const TensorView& features = forward_propagation.inputs[served.get_layers().size() - 1][0];
        VectorR host(features.size());
        device::synchronize();
        copy_device_to_host_float(features.get_data(), features.get_type(), features.size(),
                                  host.data(), device::get_compute_stream());
        device::synchronize();
        return host;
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
    network.upload_parameters_bf16_inference();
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
    const bool profiling = profiler::is_enabled();
    profiler::set_enabled(true);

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

    profiler::set_enabled(profiling);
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

    // Straddles the batch<=64 boundary the LSTM setup keys its bias mode on,
    // and returns to sizes already seen so cached slots are reused, not just
    // created.
    const vector<Index> batch_cycle = {2, 70, 5, 2, 96, 70, 2};

    const auto check = [&](ForecastingNetwork::Cell cell)
    {
        SCOPED_TRACE(cell == ForecastingNetwork::Cell::LSTM ? "LSTM" : "Recurrent");

        Configuration::instance().set(Device::CPU, Type::FP32);
        ForecastingNetwork cpu({past, features}, {6, 5}, {1}, cell);
        cpu.set_parameters_random();
        const VectorR parameters = read_host_parameters(cpu);

        Configuration::instance().set(Device::CUDA, Type::FP32);
        ForecastingNetwork gpu({past, features}, {6, 5}, {1}, cell);
        gpu.set_parameters(parameters);
        gpu.copy_parameters_device();

        for (size_t step = 0; step < batch_cycle.size(); ++step)
        {
            const Index batch_size = batch_cycle[step];

            SCOPED_TRACE("step " + to_string(step) + ", batch " + to_string(batch_size));

            Tensor3 inputs(batch_size, past, features);
            inputs.setRandom();

            // No Configuration::set here: each network resolved its device at
            // compile() and setting it again only warns.
            const MatrixR reference = cpu.calculate_outputs(inputs);
            const MatrixR actual = gpu.calculate_outputs(inputs);

            EXPECT_LT(relative_difference(reference, actual), 1.0e-3f);
        }
    };

    check(ForecastingNetwork::Cell::Recurrent);
    check(ForecastingNetwork::Cell::LSTM);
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
    cpu_loss.set_error(Loss::Error::MeanSquaredError);
    const VectorR cpu_gradient = calculate_gradient(cpu_loss);

    Configuration::instance().set(Device::CUDA, Type::FP32);
    ForecastingNetwork gpu_network(dataset.get_input_shape(), {6, 5}, dataset.get_target_shape());
    gpu_network.set_parameters(parameters);

    Loss gpu_loss(&gpu_network, &dataset);
    gpu_loss.set_error(Loss::Error::MeanSquaredError);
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
    cpu_loss.set_error(Loss::Error::MeanSquaredError);
    const VectorR cpu_gradient = calculate_gradient(cpu_loss);

    Configuration::instance().set(Device::CUDA, Type::FP32);
    ForecastingNetwork gpu_network(dataset.get_input_shape(), {6, 5}, dataset.get_target_shape(), ForecastingNetwork::Cell::LSTM);
    gpu_network.set_parameters(parameters);

    Loss gpu_loss(&gpu_network, &dataset);
    gpu_loss.set_error(Loss::Error::MeanSquaredError);
    const VectorR gpu_gradient = calculate_gradient(gpu_loss);

    ASSERT_EQ(cpu_gradient.size(), gpu_gradient.size());
    EXPECT_LT(relative_difference(cpu_gradient, gpu_gradient), 1.0e-3f);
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
        cpu_loss.set_error(Loss::Error::MeanSquaredError);
        const VectorR reference = calculate_gradient(cpu_loss);

        Configuration::instance().set(Device::CUDA, Type::BF16);
        ForecastingNetwork gpu(dataset.get_input_shape(), {6, 5}, dataset.get_target_shape(), cell);
        gpu.set_parameters(parameters);
        Loss gpu_loss(&gpu, &dataset);
        gpu_loss.set_error(Loss::Error::MeanSquaredError);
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
    cpu_loss.set_error(Loss::Error::MeanSquaredError);
    const VectorR cpu_gradient = calculate_gradient(cpu_loss);

    Configuration::instance().set(Device::CUDA, Type::FP32);
    ForecastingNetwork gpu_network(dataset.get_input_shape(), {64}, dataset.get_target_shape(), ForecastingNetwork::Cell::LSTM);
    gpu_network.set_parameters(parameters);

    Loss gpu_loss(&gpu_network, &dataset);
    gpu_loss.set_error(Loss::Error::MeanSquaredError);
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
    cpu_loss.set_error(Loss::Error::MeanSquaredError);
    const VectorR cpu_gradient = calculate_gradient(cpu_loss);

    Configuration::instance().set(Device::CUDA, Type::FP32);
    ForecastingNetwork gpu_network(dataset.get_input_shape(), {64}, dataset.get_target_shape());
    gpu_network.set_parameters(parameters);

    Loss gpu_loss(&gpu_network, &dataset);
    gpu_loss.set_error(Loss::Error::MeanSquaredError);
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
    loss.set_error(Loss::Error::MeanSquaredError);

    Batch batch(samples_number, &dataset, network.get_config());
    batch.fill(dataset.get_sample_indices("Training"), dataset.get_feature_selection());
    batch.upload_to_device_batch_async(batch, device::get_transfer_stream());
    batch.wait_h2d_complete();

    ForwardPropagation forward_propagation(samples_number, &network);
    BackPropagation back_propagation(samples_number, loss);

    network.forward_propagate(batch.get_inputs(), forward_propagation, ForwardPropagationMode::Training);
    loss.back_propagate(batch, forward_propagation, back_propagation);

    // The consumer reports through the same per-layer flag the DReLU epilogue
    // uses, and the producer's activation backward reads it to stay out.
    EXPECT_NE(forward_propagation.drelu_fused_by_layer[0], 0)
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
// one kernel, the hidden layer never stored, when the timing keeps that kernel:
// either way the outputs match the CPU's.
TEST_F(GpuComparison, DenseReluHeadInferenceMatchesCpu)
{
    const Index samples_number = 1000;
    const Index inputs_number = 32;
    const Index hidden_number = 264;   // two 128-unit blocks and part of a third

    const auto build = [&](Network& network)
    {
        network.add_layer(make_unique<opennn::Dense>(Shape{inputs_number}, Shape{256}, "ReLU"));
        network.add_layer(make_unique<opennn::Dense>(Shape{256}, Shape{hidden_number}, "ReLU"));
        network.add_layer(make_unique<opennn::Dense>(Shape{hidden_number}, Shape{1}, "Sigmoid"));
        network.compile();
    };

    MatrixR inputs(samples_number, inputs_number);
    inputs.setRandom();

    for (const Type type : {Type::FP32, Type::BF16})
    {
        Configuration::instance().set(Device::CPU, Type::FP32);
        Network cpu_network;
        build(cpu_network);
        cpu_network.set_parameters_random();
        const MatrixR reference = cpu_network.calculate_outputs(inputs);

        Configuration::instance().set(Device::CUDA, type);
        Network gpu_network;
        build(gpu_network);
        gpu_network.set_parameters(read_host_parameters(cpu_network));
        gpu_network.copy_parameters_device();

        const ForwardPropagation inference(samples_number, &gpu_network, ForwardPropagationMode::Inference);
        EXPECT_TRUE(inference.output_may_stay_unwritten(1));
        EXPECT_FALSE(inference.output_may_stay_unwritten(2));

        // The first call times the two ways, unless an earlier run kept the
        // verdict, and the second runs the one kept.
        const float tolerance = type == Type::BF16 ? 2.0e-2f : 2.0e-3f;
        EXPECT_LT(relative_difference(reference, gpu_network.calculate_outputs(inputs)), tolerance);
        EXPECT_LT(relative_difference(reference, gpu_network.calculate_outputs(inputs)), tolerance);
    }

    Configuration::instance().set(Device::CPU, Type::FP32);
}

// Once a timing has kept the one kernel, a later plan leaves the hidden layer
// room only for the partial sums. Where the kernel then declines, here for 250
// hidden inputs its accesses cannot load, the hidden layer gets its full room
// back and the two layers run in turn. Either way the outputs match the CPU's.
TEST_F(GpuComparison, DenseReluHeadScratchOnlyHiddenMatchesCpu)
{
    const Index samples_number = 384;
    const Index inputs_number = 48;
    const Index hidden_number = 392;   // three 128-unit blocks and part of a fourth

    MatrixR inputs(samples_number, inputs_number);
    inputs.setRandom();
    const TensorView input_view(inputs.data(), Shape{samples_number, inputs_number}, Type::FP32);

    for (const Index hidden_inputs : {Index(256), Index(250)})
        for (const Type type : {Type::FP32, Type::BF16})
        {
            SCOPED_TRACE(format("{} hidden inputs, {}", hidden_inputs, type == Type::BF16 ? "bf16" : "fp32"));

            const auto build = [&](Network& network)
            {
                network.add_layer(make_unique<opennn::Dense>(Shape{inputs_number}, Shape{hidden_inputs}, "ReLU"));
                network.add_layer(make_unique<opennn::Dense>(Shape{hidden_inputs}, Shape{hidden_number}, "ReLU"));
                network.add_layer(make_unique<opennn::Dense>(Shape{hidden_number}, Shape{1}, "Sigmoid"));
                network.compile();
            };

            Configuration::instance().set(Device::CPU, Type::FP32);
            Network cpu_network;
            build(cpu_network);
            cpu_network.set_parameters_random();
            const MatrixR reference = cpu_network.calculate_outputs(inputs);

            Configuration::instance().set(Device::CUDA, type);
            Network gpu_network;
            build(gpu_network);
            gpu_network.set_parameters(read_host_parameters(cpu_network));
            gpu_network.copy_parameters_device();

            // As though an earlier process had timed the one kernel faster.
            // On Hopper an fp32 network infers with its hidden weights transposed,
            // and the timing it reuses is the one for that layout.
            const bool transposed = type == Type::FP32 && fp32_inference_weights_transposed()
                                    && relu_head_reads_transposed_weights(Type::FP32);
            device::remember_choice(relu_head_choice_name(samples_number, hidden_inputs, hidden_number, type,
                                                          transposed), 0);
            if (relu_head_remembered_scratch_bytes(samples_number, hidden_inputs, hidden_number, type,
                                                   transposed) == 0)
                continue;   // Without CUTLASS, TF32 or the plan cache, no plan is made smaller.

            ForwardPropagation inference(samples_number, &gpu_network, ForwardPropagationMode::Inference);
            ASSERT_TRUE(inference.output_holds_only_scratch(1));
            EXPECT_FALSE(inference.output_holds_only_scratch(0));

            const auto run = [&]
            {
                gpu_network.forward_propagate({input_view}, inference, ForwardPropagationMode::Inference);
                const TensorView outputs = inference.get_outputs();
                MatrixR host(samples_number, 1);
                device::synchronize();
                copy_device_to_host_float(outputs.get_data(), outputs.get_type(), outputs.size(),
                                          host.data(), device::get_compute_stream());
                device::synchronize();
                return host;
            };

            const float tolerance = type == Type::BF16 ? 2.0e-2f : 2.0e-3f;
            EXPECT_LT(relative_difference(reference, run()), tolerance);
            EXPECT_EQ(inference.output_holds_only_scratch(1), hidden_inputs == 256);
            EXPECT_LT(relative_difference(reference, run()), tolerance);
        }

    Configuration::instance().set(Device::CPU, Type::FP32);
}

// An image's three channels are widened to four with zeros for the folded
// convolution on the GPU, and its weights with them, in fp32 and bf16.
TEST_F(GpuComparison, WidenedImageChannelsInferenceMatchesCpu)
{
    const Index samples_number = 5;
    const Shape input_shape{32, 32, 3};

    set_seed(29);

    // Each image brighter than the one before, so that the global average
    // pooling still tells them apart.
    Tensor4 inputs(samples_number, input_shape[0], input_shape[1], input_shape[2]);
    const Index pixels = inputs.size() / samples_number;
    for (Index sample = 0; sample < samples_number; ++sample)
        set_random_uniform(VectorMap(inputs.data() + sample * pixels, pixels),
                           0.0f, 255.0f * float(sample + 1) / float(samples_number));

    Configuration::instance().set(Device::CPU, Type::FP32);
    ResNet cpu_network(input_shape, {1}, Shape{8}, Shape{5}, true);
    cpu_network.set_parameters_glorot();

    // Running statistics away from zero and one, so that the fold has a scale
    // and a shift to carry.
    VectorR states = VectorR::Zero(cpu_network.get_states_buffer_size());
    Index offset = 0;
    for (const auto& layer : cpu_network.get_layers())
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
        // The scaling layer writes the first convolution's widened input.
        const float tolerance = type == Type::BF16 ? 3.0e-2f : 2.0e-3f;
        EXPECT_LT(relative_difference(reference, gpu_network.calculate_outputs(inputs)), tolerance);
        EXPECT_LT(relative_difference(reference, gpu_network.calculate_outputs(inputs)), tolerance);
    }

    Configuration::instance().set(Device::CPU, Type::FP32);
}

// A stride-2 convolution is a stride-1 one over its input in space-to-depth
// layout, with half the kernel and the weights rearranged alike: the first
// convolution of an image network may run so on the GPU. Odd extents, padding
// on either axis, uneven kernels and every channel count the layout takes are
// checked against a double-precision reference, with the batch normalization
// scale applied by the graph and, in bf16, carried by the weights; and the
// scaling layer's kernel must write the layout the copy writes. The raw CUDA
// copies and fills below run on the default stream, which the nonblocking
// compute stream does not wait for, so each is synchronized before its use.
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

    mt19937 generator(13);
    uniform_real_distribution<float> uniform(-1.0f, 1.0f);

    const auto upload = [](const vector<float>& host, Type type, Buffer& buffer)
    {
        buffer.resize_bytes(Index(host.size()) * type_bytes(type), Device::CUDA);
        if (type == Type::BF16)
        {
            vector<uint16_t> staged(host.size());
            for (size_t i = 0; i < host.size(); ++i) staged[i] = float_to_bfloat16_host(host[i]);
            ASSERT_EQ(cudaMemcpy(buffer.data(), staged.data(), staged.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
        }
        else
            ASSERT_EQ(cudaMemcpy(buffer.data(), host.data(), host.size() * 4, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    };
    const auto download = [](const Buffer& buffer, size_t size, Type type)
    {
        vector<float> host(size);
        if (type == Type::BF16)
        {
            vector<uint16_t> staged(size);
            EXPECT_EQ(cudaMemcpy(staged.data(), buffer.data(), size * 2, cudaMemcpyDeviceToHost), cudaSuccess);
            for (size_t i = 0; i < size; ++i) host[i] = bfloat16_to_float_host(staged[i]);
        }
        else
            EXPECT_EQ(cudaMemcpy(host.data(), buffer.data(), size * 4, cudaMemcpyDeviceToHost), cudaSuccess);
        return host;
    };

    for (const Case& c : cases)
    {
        const int output_height = (c.height + 2 * c.padding_height - c.kernel_height) / 2 + 1;
        const int output_width = (c.width + 2 * c.padding_width - c.kernel_width) / 2 + 1;
        const int blocked_kernel_height = (c.kernel_height + 1) / 2;
        const int blocked_kernel_width = (c.kernel_width + 1) / 2;
        const int blocked_height = output_height + blocked_kernel_height - 1;
        const int blocked_width = output_width + blocked_kernel_width - 1;

        const size_t input_size = size_t(c.batch) * c.height * c.width * c.channels;
        const size_t weight_size = size_t(kernels) * c.kernel_height * c.kernel_width * c.channels;
        const size_t output_size = size_t(c.batch) * output_height * output_width * kernels;
        const size_t blocked_size = size_t(c.batch) * blocked_height * blocked_width * c.blocked_channels;
        const size_t blocked_weight_size = size_t(kernels) * blocked_kernel_height * blocked_kernel_width * c.blocked_channels;

        vector<float> input(input_size), weights(weight_size), scale(kernels), shift(kernels);
        for (float& value : input) value = uniform(generator);
        for (float& value : weights) value = 0.2f * uniform(generator);
        for (int k = 0; k < kernels; ++k)
        {
            scale[size_t(k)] = 1.0f + 0.5f * uniform(generator);
            shift[size_t(k)] = 0.25f * uniform(generator);
        }

        const string name = format("{}x{}x{} k{}x{} pad {},{} into {} channels", c.height, c.width, c.channels,
                                   c.kernel_height, c.kernel_width, c.padding_height, c.padding_width,
                                   c.blocked_channels);

        for (const Type type : {Type::FP32, Type::BF16})
        {
            if (type == Type::BF16 && device::cuda_compute_capability() < 80) continue;

            // The reference takes the operands as the device holds them.
            const auto held = [&](float value) {
                return type == Type::BF16 ? bfloat16_to_float_host(float_to_bfloat16_host(value)) : value;
            };

            vector<double> reference(output_size);
            double largest = 0.0;
            for (int n = 0; n < c.batch; ++n)
                for (int p = 0; p < output_height; ++p)
                    for (int q = 0; q < output_width; ++q)
                        for (int k = 0; k < kernels; ++k)
                        {
                            double sum = 0.0;
                            for (int r = 0; r < c.kernel_height; ++r)
                                for (int t = 0; t < c.kernel_width; ++t)
                                {
                                    const int h = 2 * p - c.padding_height + r;
                                    const int w = 2 * q - c.padding_width + t;
                                    if (h < 0 || h >= c.height || w < 0 || w >= c.width) continue;
                                    for (int channel = 0; channel < c.channels; ++channel)
                                        sum += double(held(input[((size_t(n) * c.height + h) * c.width + w) * c.channels + channel]))
                                             * double(held(weights[((size_t(k) * c.kernel_height + r) * c.kernel_width + t) * c.channels + channel]));
                                }
                            const double value = max(double(scale[size_t(k)]) * sum + double(shift[size_t(k)]), 0.0);
                            reference[((size_t(n) * output_height + p) * output_width + q) * kernels + k] = value;
                            largest = max(largest, value);
                        }
            ASSERT_GT(largest, 0.0) << name;

            Buffer device_input, device_weights, device_scale, device_shift, device_shift_bf16;
            upload(input, type, device_input);
            upload(weights, type, device_weights);
            upload(scale, Type::FP32, device_scale);
            upload(shift, Type::FP32, device_shift);
            upload(shift, Type::BF16, device_shift_bf16);

            Buffer blocked, blocked_weights, output;
            blocked.resize_bytes(Index(blocked_size) * type_bytes(type), Device::CUDA);
            blocked_weights.resize_bytes(Index(blocked_weight_size) * type_bytes(type), Device::CUDA);
            output.resize_bytes(Index(output_size) * type_bytes(type), Device::CUDA);

            const TensorView input_view(device_input.data(), Shape{c.batch, c.height, c.width, c.channels}, type, Device::CUDA);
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

                Buffer scaled_weights;
                const void* weights_data = blocked_weights.data();
                if (scale_in_weights)
                {
                    scaled_weights.resize_bytes(Index(blocked_weight_size) * 2, Device::CUDA);
                    ASSERT_EQ(cudaMemcpy(scaled_weights.data(), blocked_weights.data(), blocked_weight_size * 2,
                                         cudaMemcpyDeviceToDevice), cudaSuccess);
                    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
                    batchnorm_scale_weights_cuda(kernels, Index(blocked_weight_size) / kernels,
                                                 device_scale.as<float>(), scaled_weights.as<__nv_bfloat16>());
                    weights_data = scaled_weights.data();
                }

                ConvolutionOperator convolution;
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
                convolution.weights = TensorView(const_cast<void*>(weights_data),
                                                 Shape{kernels, blocked_kernel_height, blocked_kernel_width, c.blocked_channels},
                                                 type, Device::CUDA);

                const TensorView blocked_view(blocked.data(), Shape{c.batch, blocked_height, blocked_width, c.blocked_channels},
                                              type, Device::CUDA);
                const TensorView scale_view(device_scale.data(), Shape{kernels}, Type::FP32, Device::CUDA);
                const TensorView shift_view = scale_in_weights
                    ? TensorView(device_shift_bf16.data(), Shape{kernels}, Type::BF16, Device::CUDA)
                    : TensorView(device_shift.data(), Shape{kernels}, Type::FP32, Device::CUDA);
                TensorView output_view(output.data(), Shape{c.batch, output_height, output_width, kernels}, type, Device::CUDA);

                ASSERT_EQ(cudaMemset(output.data(), 0xff, output_size * type_bytes(type)), cudaSuccess);
                ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
                convolution.apply_gpu_folded(blocked_view, scale_in_weights ? nullptr : &scale_view, shift_view,
                                             true, output_view);
                ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

                const vector<float> observed = download(output, output_size, type);
                double worst = 0.0;
                for (size_t i = 0; i < output_size; ++i)
                {
                    ASSERT_TRUE(isfinite(observed[i])) << name << " left element " << i << " unwritten";
                    worst = max(worst, abs(double(observed[i]) - reference[i]));
                }
                EXPECT_LT(worst / largest, type == Type::BF16 ? 3.0e-2 : 5.0e-3)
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

            Buffer device_raw, device_means, device_deviations, device_minimums, device_maximums, device_scalers;
            upload(raw, Type::FP32, device_raw);
            upload(means, Type::FP32, device_means);
            upload(deviations, Type::FP32, device_deviations);
            upload(minimums, Type::FP32, device_minimums);
            upload(maximums, Type::FP32, device_maximums);
            upload(scalers, Type::FP32, device_scalers);

            Buffer scaled, via_copy, direct;
            scaled.resize_bytes(Index(input_size) * type_bytes(type), Device::CUDA);
            via_copy.resize_bytes(Index(blocked_size) * type_bytes(type), Device::CUDA);
            direct.resize_bytes(Index(blocked_size) * type_bytes(type), Device::CUDA);
            ASSERT_EQ(cudaMemset(direct.data(), 0xff, blocked_size * type_bytes(type)), cudaSuccess);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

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
            EXPECT_EQ(download(via_copy, blocked_size, type), download(direct, blocked_size, type))
                << name << (type == Type::BF16 ? ", bf16" : ", fp32");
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

    Configuration::instance().set(Device::CPU, Type::FP32);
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
        embedding->set_export_valid_lengths(true);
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
        embedding->set_export_valid_lengths(true);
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
        embedding->set_export_valid_lengths(true);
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
        loss.set_error(Loss::Error::MeanSquaredError);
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

    if (!AttentionOperator::sdpa_supported(Type::FP32, Device::CUDA))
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
        auto* lookup = dynamic_cast<EmbeddingLookupOperator*>(
            network.get_layer(label)->get_operators().front());
        if (!lookup) throw runtime_error("Transformer quality embedding lookup missing");
        lookup->set_parameters_random();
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
        embedding->set_export_valid_lengths(true);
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
    if (!AttentionOperator::sdpa_supported(Type::FP32, Device::CUDA))
        GTEST_SKIP() << "SDPA is not available in this build.";

    Configuration::instance().set(Device::CUDA, Type::FP32);
    set_seed(7);

    const Index batch_size = 2;
    const Index sequence_length = 64;
    const Index embedding_dimension = 64;
    const Index heads_number = 4;

    auto attention = make_unique<MultiHeadAttention>(
        Shape{sequence_length, embedding_dimension}, heads_number);
    attention->set_sdpa_min_sequence_length(1);

    Network network;
    network.add_layer(std::move(attention));
    network.compile();
    network.set_parameters_random();

    ASSERT_TRUE(static_cast<MultiHeadAttention*>(network.get_layer(0).get())->should_use_sdpa());

    const auto make_batch = [&](const std::array<Index, 2>& valid_lengths)
    {
        VectorR data(batch_size * sequence_length * embedding_dimension);
        data.setRandom();
        for (Index sample = 0; sample < batch_size; ++sample)
            for (Index row = valid_lengths[size_t(sample)]; row < sequence_length; ++row)
                data.segment((sample * sequence_length + row) * embedding_dimension,
                             embedding_dimension).setZero();
        return data;
    };

    VectorR batch_short = make_batch({24, 40});
    VectorR batch_long  = make_batch({64, 56});

    const auto forward_outputs = [&](ForwardPropagation& forward_propagation, VectorR& batch)
    {
        vector<TensorView> inputs = {
            TensorView(batch.data(), {batch_size, sequence_length, embedding_dimension})};
        network.forward_propagate(inputs, forward_propagation, ForwardPropagationMode::Training);

        const TensorView outputs = forward_propagation.get_outputs();
        VectorR host(outputs.size());
        device::copy_async(host.data(), outputs.get_data(),
                           outputs.size() * Index(sizeof(float)),
                           device::CopyKind::DeviceToHost,
                           device::get_compute_stream());
        device::synchronize(device::get_compute_stream());
        return host;
    };

    ForwardPropagation reused_propagation(batch_size, &network);
    forward_outputs(reused_propagation, batch_short);
    const VectorR outputs_after_reuse = forward_outputs(reused_propagation, batch_long);

    ForwardPropagation fresh_propagation(batch_size, &network);
    const VectorR outputs_fresh = forward_outputs(fresh_propagation, batch_long);

    ASSERT_EQ(outputs_after_reuse.size(), outputs_fresh.size());
    EXPECT_LT(relative_difference(outputs_fresh, outputs_after_reuse), 1.0e-5f);
}

TEST_F(GpuComparison, SdpaAttentionBackwardGradient)
{
    if (!AttentionOperator::sdpa_supported(Type::FP32, Device::CUDA))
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
    cpu_loss.set_error(Loss::Error::MeanSquaredError);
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
    gpu_loss.set_error(Loss::Error::MeanSquaredError);
    const VectorR gpu_gradient = calculate_gradient(gpu_loss);

    ASSERT_EQ(cpu_gradient.size(), gpu_gradient.size());
    EXPECT_LT(relative_difference(cpu_gradient, gpu_gradient), 2.0e-2f);
}

TEST_F(GpuComparison, SdpaDropoutBackwardUsesForwardState)
{
    if (!AttentionOperator::sdpa_supported(Type::FP32, Device::CUDA))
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
    loss.set_error(Loss::Error::MeanSquaredError);

    const VectorR gradient = calculate_gradient(loss);
    EXPECT_TRUE(gradient.allFinite());
    EXPECT_GT(gradient.squaredNorm(), 0.0f);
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
    if (!AttentionOperator::sdpa_supported(Type::FP32, Device::CUDA))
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
        embedding->set_export_valid_lengths(true);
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
        loss.set_error(Loss::Error::MeanSquaredError);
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
    if (!AttentionOperator::sdpa_supported(Type::FP32, Device::CUDA))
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
        embedding->set_export_valid_lengths(true);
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
        loss.set_error(Loss::Error::MeanSquaredError);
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
