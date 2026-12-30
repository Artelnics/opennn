// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"
#include "tests/common/numerical_derivatives.h"

#include <limits>
#include <utility>

#include "opennn/network/layers/detection_layer.h"
#include "opennn/network/layers/detection_v8_layer.h"
#include "opennn/network/layers/convolutional_layer.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/network/layers/flatten_layer.h"
#include "opennn/dataset/tabular_dataset.h"
#include "opennn/network/network.h"
#include "opennn/training/loss.h"
#include "opennn/core/configuration.h"
#include "opennn/core/device_backend.h"
#include "opennn/core/json.h"
#include "opennn/core/tensor_types.h"

using namespace opennn;

namespace {

constexpr float tol = 1e-5f;

float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

struct HeadPasses
{
    vector<float> output;
    vector<float> input_delta;
    vector<float> logit_input_delta;
};

// One forward and both backwards of a lone detection head on the given device.
HeadPasses run_head(unique_ptr<Layer> head, const Shape& batch_shape, const vector<float>& input,
                    const vector<float>& output_delta, Device backend)
{
    Configuration::instance().set(backend, Type::FP32);

    Network network;
    network.add_layer(std::move(head));
    network.compile(backend);

    const Index bytes = Index(input.size() * sizeof(float));
    const auto upload = [&](Buffer& storage, const vector<float>& values)
    {
        storage.resize_bytes(bytes, backend);
        device::copy_async(storage.data(), values.data(), bytes, device::copy_kind(Device::CPU, backend));
        return TensorView(storage.data(), batch_shape, Type::FP32, backend);
    };
    const auto download = [&](const void* data)
    {
        vector<float> values(input.size());
        device::copy_async(values.data(), data, bytes, device::copy_kind(backend, Device::CPU));
        if (backend == Device::CUDA) device::synchronize(device::get_compute_stream());
        return values;
    };

    Buffer input_storage(backend);
    Buffer delta_storage(backend);
    Buffer input_delta_storage(backend);

    ForwardPropagation forward(batch_shape[0], &network);
    const vector<TensorView> inputs{upload(input_storage, input)};
    network.forward_propagate(inputs, forward, ForwardPropagationMode::Training);

    Loss loss(&network);
    BackPropagation backward(batch_shape[0], loss);
    backward.output_deltas[0] = upload(delta_storage, output_delta);
    backward.slots[0] = {TensorView{}, upload(input_delta_storage, vector<float>(input.size(), 0.0f))};

    const Layer& layer = *network.get_layer(0);
    HeadPasses passes;
    passes.output = download(forward.get_outputs().get_data());
    layer.back_propagate(forward, backward, 0);
    passes.input_delta = download(input_delta_storage.data());
    backward.logit_output_delta = true;
    layer.back_propagate(forward, backward, 0);
    passes.logit_input_delta = download(input_delta_storage.data());

    Configuration::instance().set(Device::CPU, Type::FP32);
    return passes;
}

// Logits spread over [-6, 6], beyond the size clamp on both sides.
vector<float> spread_logits(Index count)
{
    vector<float> logits(static_cast<size_t>(count));
    for (Index i = 0; i < count; ++i)
    {
        const float fraction = 0.6180340f * float(i + 1);
        logits[size_t(i)] = 12.0f * (fraction - std::floor(fraction)) - 6.0f;
    }
    return logits;
}

void expect_close(const vector<float>& actual, const vector<float>& expected, const string& what)
{
    ASSERT_EQ(actual.size(), expected.size()) << what;
    for (size_t i = 0; i < actual.size(); ++i)
        EXPECT_NEAR(actual[i], expected[i], 1e-5f + 1e-5f * std::abs(expected[i])) << what << " at " << i;
}

}

TEST(Detection, RejectsIncompatibleLogitGrid)
{
    Network network;
    const vector<std::array<float, 2>> anchors{{1.0f, 1.0f}};
    network.add_layer(make_unique<Detection>(Shape{2, 2, 6}, anchors));
    network.compile();
    ForwardPropagation forward(1, &network);
    Tensor4 logits(1, 4, 4, 6);
    logits.setZero();
    const TensorView input(logits.data(), {1, 4, 4, 6});
    EXPECT_THROW(network.forward_propagate({input}, forward, ForwardPropagationMode::Training), runtime_error);
}

TEST(Detection, ConstructorInfersClassesNumber)
{
    const Index grid = 4;
    const Index B = 2;
    const Index C = 3;
    const Index channels = B * (5 + C);

    const vector<std::array<float, 2>> anchors{{0.2f, 0.2f}, {0.5f, 0.5f}};

    Detection layer(Shape{grid, grid, channels}, anchors, "detection");

    EXPECT_EQ(layer.get_output_shape(), (Shape{grid, grid, channels}));
    ASSERT_EQ(layer.get_anchors().size(), size_t(B));
    EXPECT_FLOAT_EQ(layer.get_anchors()[0][0], 0.2f);
    EXPECT_FLOAT_EQ(layer.get_anchors()[1][1], 0.5f);
}

TEST(Detection, DefaultConstructorAndClassActivationDefault)
{
    Detection default_layer;

    EXPECT_EQ(default_layer.get_output_shape(), (Shape{}));
    EXPECT_EQ(default_layer.get_class_activation(), Detection::ClassActivation::Softmax);

    default_layer.set_class_activation(Detection::ClassActivation::Sigmoid);
    EXPECT_EQ(default_layer.get_class_activation(), Detection::ClassActivation::Sigmoid);

    default_layer.set_class_activation(Detection::ClassActivation::Softmax);
    EXPECT_EQ(default_layer.get_class_activation(), Detection::ClassActivation::Softmax);
}

TEST(Detection, ImplementsDetectionHeadContract)
{
    const vector<std::array<float, 2>> anchors{{0.2f, 0.3f}, {0.4f, 0.5f}};
    Detection anchored(Shape{2, 2, 16}, anchors);
    anchored.set_class_activation(Detection::ClassActivation::Sigmoid);
    DetectionV8 anchor_free(Shape{2, 2, 35}, 8);

    const DetectionHeadMetadata anchored_metadata =
        anchored.get_detection_head_metadata();
    EXPECT_EQ(anchored_metadata.kind, DetectionHeadKind::AnchorBased);
    EXPECT_EQ(anchored_metadata.boxes_per_cell, 2);
    EXPECT_EQ(anchored_metadata.classes_number, 3);
    EXPECT_EQ(anchored_metadata.regression_bins, 1);
    EXPECT_EQ(anchored_metadata.class_activation,
              DetectionClassActivation::Sigmoid);

    const DetectionHeadMetadata anchor_free_metadata =
        anchor_free.get_detection_head_metadata();
    EXPECT_EQ(anchor_free_metadata.kind, DetectionHeadKind::AnchorFree);
    EXPECT_EQ(anchor_free_metadata.classes_number, 3);
    EXPECT_EQ(anchor_free_metadata.regression_bins, 8);
    EXPECT_EQ(anchor_free_metadata.class_activation,
              DetectionClassActivation::Sigmoid);

    // Their backwards read the output and its delta only.
    EXPECT_FALSE(anchored.backward_uses_input(0));
    EXPECT_FALSE(anchor_free.backward_uses_input(0));
}

TEST(Detection, RejectedConfigurationKeepsTheConfiguredHead)
{
    const vector<std::array<float, 2>> anchors{{0.2f, 0.3f}, {0.4f, 0.5f}};
    Detection layer(Shape{2, 2, 16}, anchors, "head");

    const auto expect_rejected = [&](const Shape& shape, const vector<std::array<float, 2>>& new_anchors)
    {
        EXPECT_THROW(layer.set(shape, new_anchors, "other"), runtime_error);
        EXPECT_EQ(layer.get_output_shape(), (Shape{2, 2, 16}));
        EXPECT_EQ(layer.get_anchors(), anchors);
        EXPECT_EQ(layer.get_label(), "head");
        EXPECT_EQ(layer.get_detection_head_metadata().boxes_per_cell, 2);
        EXPECT_EQ(layer.get_detection_head_metadata().classes_number, 3);
    };

    // Three anchors do not divide 16 channels; one would turn the head's 3 classes into 11.
    expect_rejected(Shape{2, 2, 16}, {{0.1f, 0.1f}, {0.2f, 0.2f}, {0.3f, 0.3f}});
    expect_rejected(Shape{2, 2, 16}, {{0.1f, 0.1f}});
    expect_rejected(Shape{2, 2, 10}, anchors);
    expect_rejected(Shape{2, 2, 16}, {{0.2f, 0.0f}, {0.4f, 0.5f}});
    expect_rejected(Shape{2, 2, 16}, {{0.2f, numeric_limits<float>::quiet_NaN()}, {0.4f, 0.5f}});
    expect_rejected(Shape{2, 2, 16}, {{0.2f, numeric_limits<float>::infinity()}, {0.4f, 0.5f}});
    expect_rejected(Shape{2, 2, 17 * 6}, vector<std::array<float, 2>>(17, {0.5f, 0.5f}));

    // Other anchors of the same count, and another input, still apply.
    layer.set(Shape{2, 2, 16}, {{0.6f, 0.7f}, {0.8f, 0.9f}}, "head");
    EXPECT_FLOAT_EQ(layer.get_anchors()[1][1], 0.9f);
    layer.set(Shape{2, 2, 12}, {{0.6f, 0.7f}, {0.8f, 0.9f}}, "head");
    EXPECT_EQ(layer.get_detection_head_metadata().classes_number, 1);
}

TEST(Detection, LoadingRequiresAnchors)
{
    const Detection original(Shape{2, 2, 6}, {{0.5f, 0.25f}}, "head");
    Json document;
    original.to_JSON(document);
    Detection loaded;
    loaded.from_JSON(document);
    EXPECT_EQ(loaded.get_anchors(), original.get_anchors());
    EXPECT_EQ(loaded.get_detection_head_metadata().classes_number, 1);

    Json::Object& body = document.as_object().front().second.as_object();
    for (auto& [key, value] : body)
        if (key == "Anchors") value = Json("");
    EXPECT_THROW(Detection().from_JSON(document), runtime_error);

    erase_if(body, [](const auto& member) { return member.first == "Anchors"; });
    EXPECT_THROW(Detection().from_JSON(document), runtime_error);
}

TEST(Detection, ClampedSizeLogitHasNoGradient)
{
    // One box of one class: x, y, w, h, objectness, class. The width logit is past the clamp.
    const Shape batch_shape{1, 1, 1, 6};
    const vector<float> logits{0.3f, -0.2f, 5.0f, 1.0f, 0.4f, 0.0f};
    const vector<float> delta(6, 1.0f);

    const HeadPasses passes = run_head(make_unique<Detection>(Shape{1, 1, 6},
                                           vector<std::array<float, 2>>{{0.5f, 0.25f}}),
                                       batch_shape, logits, delta, Device::CPU);

    EXPECT_NEAR(passes.output[2], 0.5f * std::exp(4.0f), 1e-4f);
    EXPECT_EQ(passes.input_delta[2], 0.0f);
    EXPECT_NEAR(passes.input_delta[3], 0.25f * std::exp(1.0f), tol);
}

TEST(Detection, LogitBackwardPassesObjectnessAndSigmoidClassesThrough)
{
    // Two boxes of two classes, one sure of a wrong objectness at logit 20.
    const Shape batch_shape{1, 1, 1, 14};
    vector<float> logits = spread_logits(14);
    logits[4] = 20.0f;
    vector<float> delta = spread_logits(14);

    auto head = make_unique<Detection>(Shape{1, 1, 14},
                                       vector<std::array<float, 2>>{{0.5f, 0.25f}, {0.75f, 1.0f}});
    head->set_class_activation(Detection::ClassActivation::Sigmoid);
    const HeadPasses passes = run_head(std::move(head), batch_shape, logits, delta, Device::CPU);

    EXPECT_EQ(passes.output[4], 1.0f);
    EXPECT_EQ(passes.input_delta[4], 0.0f);
    for (const Index value : {Index(0), Index(1), Index(2), Index(3)})
        EXPECT_EQ(passes.logit_input_delta[size_t(value)], passes.input_delta[size_t(value)]);
    for (Index box = 0; box < 2; ++box)
        for (const Index value : {Index(4), Index(5), Index(6)})
            EXPECT_EQ(passes.logit_input_delta[size_t(box * 7 + value)], delta[size_t(box * 7 + value)]);
}

TEST(Detection, ClearingAnchorsClearsHeadMetadata)
{
    Detection layer(Shape{1, 1, 6}, {{0.2f, 0.3f}});
    layer.set(Shape{1, 1, 6}, {}, "empty");
    const auto metadata = layer.get_detection_head_metadata();
    EXPECT_EQ(metadata.boxes_per_cell, 0);
    EXPECT_EQ(metadata.classes_number, 0);
}

TEST(DetectionV8, InvalidBinCountPreservesTheConfiguredHead)
{
    DetectionV8 layer(Shape{1, 1, 9}, 2);
    EXPECT_THROW(layer.set(Shape{1, 1, 6}, numeric_limits<Index>::max(), "invalid"), runtime_error);
    EXPECT_EQ(layer.get_detection_head_metadata().regression_bins, 2);
    EXPECT_EQ(layer.get_classes_number(), 1);
    EXPECT_EQ(layer.get_output_shape(), (Shape{1, 1, 9}));
}

TEST(DetectionV8, RejectsNonPositiveRegressionBins)
{
    DetectionV8 layer(Shape{1, 1, 9}, 2);
    for (const Index bins : {Index(0), Index(-1)})
        EXPECT_THROW(layer.set(Shape{1, 1, 9}, bins, "invalid"), runtime_error);
    EXPECT_EQ(layer.get_detection_head_metadata().regression_bins, 2);
    EXPECT_EQ(layer.get_classes_number(), 1);
}

TEST(DetectionV8, UsesConfiguredRegressionBinsInBothPasses)
{
    const Shape shape{1, 2, 9};
    const Shape batch_shape{1, 1, 2, 9};
    Network network;
    network.add_layer(make_unique<DetectionV8>(shape, 2));
    network.compile();

    vector<float> input(18, 0.0f);
    input[8] = 1.0f;
    input[17] = -1.0f;
    ForwardPropagation forward(1, &network);
    const vector<TensorView> inputs{TensorView(input.data(), batch_shape)};
    network.forward_propagate(inputs, forward, ForwardPropagationMode::Training);

    Loss loss(&network);
    BackPropagation backward(1, loss);
    vector<float> output_delta(18, 2.0f);
    vector<float> input_delta(18);
    backward.output_deltas[0] = TensorView(output_delta.data(), batch_shape);
    backward.slots[0] = {TensorView{}, TensorView(input_delta.data(), batch_shape)};
    network.get_layer(0)->back_propagate(forward, backward, 0);

    const float* output = forward.get_outputs().as<float>();
    for (size_t i = 0; i < input.size(); ++i)
    {
        const bool regression = i % 9 < 8;
        const float expected = regression ? input[i] : sigmoid(input[i]);
        EXPECT_NEAR(output[i], expected, tol);
        EXPECT_NEAR(input_delta[i], regression ? 2.0f : 2.0f * expected * (1.0f - expected), tol);
    }
}

TEST(Detection, ForwardPropagateMatchesHandComputedValuesForKnownLogits)
{
    const Index batch_size = 1;
    const Index grid = 1;
    const Index B = 1;
    const Index C = 3;
    const Index values_per_box = 5 + C;
    const Index channels = B * values_per_box;

    const vector<std::array<float, 2>> anchors{{0.5f, 1.0f}};

    Network network;
    network.add_layer(make_unique<Detection>(Shape{grid, grid, channels}, anchors, "detection"));
    network.compile();

    Tensor4 input(batch_size, grid, grid, channels);
    const float logits[] = {1.0f, -1.0f, 0.5f, -0.5f, 2.0f, 0.0f, 1.0f, 2.0f};
    for (Index i = 0; i < channels; ++i)
        input.data()[i] = logits[i];

    ForwardPropagation forward_propagation(batch_size, &network);
    vector<TensorView> inputs = { TensorView(input.data(), {batch_size, grid, grid, channels}) };
    network.forward_propagate(inputs, forward_propagation, ForwardPropagationMode::Inference);

    const float* out = forward_propagation.get_outputs().as<float>();

    EXPECT_NEAR(out[0], sigmoid(1.0f), tol);
    EXPECT_NEAR(out[1], sigmoid(-1.0f), tol);
    EXPECT_NEAR(out[2], std::exp(0.5f) * anchors[0][0], tol);
    EXPECT_NEAR(out[3], std::exp(-0.5f) * anchors[0][1], tol);
    EXPECT_NEAR(out[4], sigmoid(2.0f), tol);

    const float e0 = std::exp(0.0f - 2.0f);
    const float e1 = std::exp(1.0f - 2.0f);
    const float e2 = std::exp(2.0f - 2.0f);
    const float s = e0 + e1 + e2;
    EXPECT_NEAR(out[5], e0 / s, tol);
    EXPECT_NEAR(out[6], e1 / s, tol);
    EXPECT_NEAR(out[7], e2 / s, tol);

    float class_sum = out[5] + out[6] + out[7];
    EXPECT_NEAR(class_sum, 1.0f, tol);
}

TEST(Detection, ForwardPropagateSigmoidClassActivation)
{
    const Index batch_size = 1;
    const Index grid = 1;
    const Index B = 1;
    const Index C = 3;
    const Index values_per_box = 5 + C;
    const Index channels = B * values_per_box;

    const vector<std::array<float, 2>> anchors{{0.5f, 1.0f}};

    auto detection = make_unique<Detection>(Shape{grid, grid, channels}, anchors, "detection");
    detection->set_class_activation(Detection::ClassActivation::Sigmoid);

    Network network;
    network.add_layer(std::move(detection));
    network.compile();

    Tensor4 input(batch_size, grid, grid, channels);
    const float logits[] = {1.0f, -1.0f, 0.5f, -0.5f, 2.0f, 0.0f, 1.0f, 2.0f};
    for (Index i = 0; i < channels; ++i)
        input.data()[i] = logits[i];

    ForwardPropagation forward_propagation(batch_size, &network);
    vector<TensorView> inputs = { TensorView(input.data(), {batch_size, grid, grid, channels}) };
    network.forward_propagate(inputs, forward_propagation, ForwardPropagationMode::Inference);

    const float* out = forward_propagation.get_outputs().as<float>();

    EXPECT_NEAR(out[0], sigmoid(1.0f), tol);
    EXPECT_NEAR(out[1], sigmoid(-1.0f), tol);
    EXPECT_NEAR(out[2], std::exp(0.5f) * anchors[0][0], tol);
    EXPECT_NEAR(out[3], std::exp(-0.5f) * anchors[0][1], tol);
    EXPECT_NEAR(out[4], sigmoid(2.0f), tol);

    EXPECT_NEAR(out[5], sigmoid(0.0f), tol);
    EXPECT_NEAR(out[6], sigmoid(1.0f), tol);
    EXPECT_NEAR(out[7], sigmoid(2.0f), tol);

    const float class_sum = out[5] + out[6] + out[7];
    EXPECT_GT(class_sum, 1.0f + tol);
}

TEST(Detection, GpuAnchorsRefreshAfterSameSizeReconfiguration)
{
    if (!device::has_cuda_device())
        GTEST_SKIP() << "No CUDA device.";

    constexpr Index batch_size = 1;
    constexpr Index grid = 1;
    constexpr Index channels = 6;
    const Shape input_shape{grid, grid, channels};

    Configuration::instance().set(Device::CUDA, Type::FP32);

    auto detection = make_unique<Detection>(
        input_shape,
        vector<std::array<float, 2>>{{0.25f, 0.5f}},
        "detection");
    Detection* const detection_ptr = detection.get();

    Network network;
    network.add_layer(std::move(detection));
    network.compile(Device::CUDA);

    vector<float> input(size_t(channels), 0.0f);
    Buffer device_input(Device::CUDA);
    const Index input_bytes = channels * Index(sizeof(float));
    device_input.resize_bytes(input_bytes, Device::CUDA);
    device::copy_async(device_input.data(), input.data(), input_bytes,
                       device::CopyKind::HostToDevice);

    ForwardPropagation forward_propagation(batch_size, &network);
    const vector<TensorView> inputs{
        TensorView(device_input.data(),
                   {batch_size, grid, grid, channels},
                   Type::FP32,
                   Device::CUDA)};

    const auto forward_and_read = [&]
    {
        network.forward_propagate(inputs, forward_propagation, ForwardPropagationMode::Inference);

        vector<float> output(static_cast<size_t>(channels), 0.0f);
        device::copy_async(output.data(),
                           forward_propagation.get_outputs().get_data(),
                           input_bytes,
                           device::CopyKind::DeviceToHost);
        device::synchronize(device::get_compute_stream());
        return output;
    };

    const vector<float> first = forward_and_read();

    detection_ptr->set(input_shape,
                       vector<std::array<float, 2>>{{0.75f, 1.25f}},
                       "detection");
    const vector<float> second = forward_and_read();

    EXPECT_NEAR(first[2], 0.25f, tol);
    EXPECT_NEAR(first[3], 0.5f, tol);
    EXPECT_NEAR(second[2], 0.75f, tol);
    EXPECT_NEAR(second[3], 1.25f, tol);
}

TEST(Detection, SigmoidClassBackwardGradientMatchesNumerical)
{
    const Index samples_number = 4;
    const Index grid = 2;
    const Index B = 1;
    const Index C = 2;
    const Index channels = B * (5 + C);
    const Index targets_number = 2;

    const Shape input_shape{grid, grid, 3};

    TabularDataset dataset(samples_number, input_shape, {targets_number});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    const vector<std::array<float, 2>> anchors{{0.5f, 0.5f}};

    Network network;

    const Index conv_index = network.add_layer(make_unique<Convolutional>(input_shape,
                                                                                 Shape{1, 1, 3, channels},
                                                                                 "Identity",
                                                                                 Shape{1, 1},
                                                                                 "Same",
                                                                                 BatchNormalization::No,
                                                                                 "logits"),
                                                      {-1});

    auto detection = make_unique<Detection>(network.get_layer(conv_index)->get_output_shape(), anchors, "detection");
    detection->set_class_activation(Detection::ClassActivation::Sigmoid);
    const Index detection_index = network.add_layer(std::move(detection), {conv_index});

    network.add_layer(make_unique<Flatten>(network.get_layer(detection_index)->get_output_shape()),
                             {detection_index});

    network.add_layer(make_unique<opennn::Dense>(network.get_output_shape(), Shape{targets_number}, "Identity"));

    network.compile();

    network.get_parameters_map().setConstant(0.1f);

    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);
    loss.set_regularization(Loss::Regularization::NoRegularization);

    const VectorR gradient = calculate_gradient(loss);
    const VectorR numerical_gradient = calculate_numerical_gradient(loss);

    EXPECT_LT((gradient - numerical_gradient).array().abs().maxCoeff(), type(1.0e-3));
}

// The CUDA kernels compute the CPU's numbers in both passes and both backwards, on a
// non-square grid.
TEST(Detection, CudaMatchesCpuInBothPasses)
{
    if (!device::has_cuda_device())
        GTEST_SKIP() << "No CUDA device.";

    const Shape input_shape{3, 2, 16};
    const Shape batch_shape{2, 3, 2, 16};
    const vector<float> logits = spread_logits(batch_shape.size());
    vector<float> delta = spread_logits(batch_shape.size() + 7);
    delta.erase(delta.begin(), delta.begin() + 7);

    for (const auto activation : {Detection::ClassActivation::Softmax, Detection::ClassActivation::Sigmoid})
    {
        SCOPED_TRACE(activation == Detection::ClassActivation::Sigmoid ? "sigmoid" : "softmax");
        const auto make_head = [&]
        {
            auto head = make_unique<Detection>(input_shape,
                                               vector<std::array<float, 2>>{{0.5f, 0.25f}, {0.75f, 1.0f}});
            head->set_class_activation(activation);
            return head;
        };

        const HeadPasses cpu = run_head(make_head(), batch_shape, logits, delta, Device::CPU);
        const HeadPasses cuda = run_head(make_head(), batch_shape, logits, delta, Device::CUDA);
        expect_close(cuda.output, cpu.output, "output");
        expect_close(cuda.input_delta, cpu.input_delta, "input delta");
        expect_close(cuda.logit_input_delta, cpu.logit_input_delta, "logit input delta");
    }
}

TEST(DetectionV8, CudaMatchesCpuInBothPasses)
{
    if (!device::has_cuda_device())
        GTEST_SKIP() << "No CUDA device.";

    for (const Index bins : {Index(1), Index(2)})
    {
        SCOPED_TRACE(bins);
        const Index channels = 4 * bins + 3;
        const Shape batch_shape{2, 3, 2, channels};
        const vector<float> logits = spread_logits(batch_shape.size());
        vector<float> delta = spread_logits(batch_shape.size() + 7);
        delta.erase(delta.begin(), delta.begin() + 7);

        const HeadPasses cpu = run_head(make_unique<DetectionV8>(Shape{3, 2, channels}, bins),
                                        batch_shape, logits, delta, Device::CPU);
        const HeadPasses cuda = run_head(make_unique<DetectionV8>(Shape{3, 2, channels}, bins),
                                         batch_shape, logits, delta, Device::CUDA);
        expect_close(cuda.output, cpu.output, "output");
        expect_close(cuda.input_delta, cpu.input_delta, "input delta");
        expect_close(cuda.logit_input_delta, cpu.logit_input_delta, "logit input delta");
    }
}
