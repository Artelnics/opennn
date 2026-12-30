// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"

#include "opennn/network/layers/non_max_suppression_layer.h"
#include "opennn/network/network.h"
#include "opennn/core/configuration.h"
#include "opennn/core/device_backend.h"
#include "opennn/core/tensor_types.h"

using namespace opennn;

namespace {

constexpr float tol = 1e-5f;

void write_box(float* cell, Index box, Index values_per_box,
               float x_cell_rel, float y_cell_rel, float w_abs, float h_abs,
               float obj, initializer_list<float> class_probs)
{
    float* base = cell + box * values_per_box;
    base[0] = x_cell_rel;
    base[1] = y_cell_rel;
    base[2] = w_abs;
    base[3] = h_abs;
    base[4] = obj;
    Index c = 0;
    for (float p : class_probs) base[5 + c++] = p;
}

}

TEST(NonMaxSuppression, DefaultConstructorAndGeneralConstructor)
{
    NonMaxSuppression default_nms;
    EXPECT_EQ(default_nms.get_name(), "NonMaxSuppression");
    EXPECT_EQ(default_nms.get_output_shape(), Shape{});

    constexpr Index grid = 7;
    constexpr Index B = 2;
    constexpr Index C = 3;
    constexpr Index channels = B * (5 + C);
    const Shape input_shape{grid, grid, channels};

    NonMaxSuppression nms(input_shape, B, 0.6f, 0.3f, "detector");
    EXPECT_EQ(nms.get_name(), "NonMaxSuppression");
    EXPECT_EQ(nms.get_label(), "detector");
    EXPECT_EQ(nms.get_input_shape(), input_shape);
    EXPECT_EQ(nms.get_output_shape(), (Shape{grid * grid * B, 6}));
}

TEST(NonMaxSuppression, RejectedSettingsKeepTheConfiguredLayer)
{
    const Shape input_shape{2, 2, 12};
    NonMaxSuppression nms(input_shape, 2, 0.6f, 0.3f, "nms");

    const float nan = numeric_limits<float>::quiet_NaN();
    const float infinity = numeric_limits<float>::infinity();
    for (const float threshold : {-0.1f, 1.5f, nan, infinity})
    {
        EXPECT_THROW(nms.set(input_shape, 2, threshold, 0.3f, "other"), runtime_error);
        EXPECT_THROW(nms.set(input_shape, 2, 0.6f, threshold, "other"), runtime_error);
        EXPECT_THROW(nms.set_confidence_threshold(threshold), runtime_error);
    }
    EXPECT_THROW(nms.set(input_shape, 5, 0.6f, 0.3f, "other"), runtime_error);
    EXPECT_THROW(nms.set(Shape{2, 2, 10}, 2, 0.6f, 0.3f, "other"), runtime_error);

    EXPECT_FLOAT_EQ(nms.get_confidence_threshold(), 0.6f);
    EXPECT_EQ(nms.get_label(), "nms");
    EXPECT_EQ(nms.get_output_shape(), (Shape{2 * 2 * 2, 6}));

    nms.set_confidence_threshold(0.0f);
    EXPECT_FLOAT_EQ(nms.get_confidence_threshold(), 0.0f);
}

TEST(NonMaxSuppression, DecodesBoxCoordinatesToImageRelative)
{
    constexpr Index batch_size = 1;
    constexpr Index grid = 2;
    constexpr Index B = 1;
    constexpr Index C = 1;
    constexpr Index values_per_box = 5 + C;
    constexpr Index channels = B * values_per_box;
    constexpr Index max_boxes = grid * grid * B;
    constexpr float confidence_threshold = 0.5f;
    constexpr float iou_threshold = 0.4f;

    Network network;
    network.add_layer(make_unique<NonMaxSuppression>(
        Shape{grid, grid, channels},
        B,
        confidence_threshold,
        iou_threshold,
        "nms"));
    network.compile();

    Tensor4 input(batch_size, grid, grid, channels);
    input.setZero();

    auto cell_ptr = [&](Index row, Index col) {
        return input.data() + ((0 * grid + row) * grid + col) * channels;
    };

    constexpr float x_cell_rel = 0.25f;
    constexpr float y_cell_rel = 0.75f;
    constexpr float w_abs = 0.30f;
    constexpr float h_abs = 0.40f;
    constexpr Index col = 1;
    constexpr Index row = 1;

    write_box(cell_ptr(row, col), 0, values_per_box,
              x_cell_rel, y_cell_rel, w_abs, h_abs,        0.9f, {1.0f});

    ForwardPropagation forward_propagation(batch_size, &network);
    vector<TensorView> inputs = { TensorView(input.data(), {batch_size, grid, grid, channels}) };
    network.forward_propagate(inputs, forward_propagation, ForwardPropagationMode::Inference);

    const float* out = forward_propagation.get_outputs().as<float>();

    EXPECT_NEAR(out[0 * 6 + 0], (float(col) + x_cell_rel) / float(grid), tol);
    EXPECT_NEAR(out[0 * 6 + 1], (float(row) + y_cell_rel) / float(grid), tol);
    EXPECT_NEAR(out[0 * 6 + 2], w_abs, tol);
    EXPECT_NEAR(out[0 * 6 + 3], h_abs, tol);
    EXPECT_NEAR(out[0 * 6 + 4], 0.9f, tol);
    EXPECT_EQ(Index(out[0 * 6 + 5]), 0);

    for (Index k = 1; k < max_boxes; ++k)
        for (Index v = 0; v < 6; ++v)
            EXPECT_FLOAT_EQ(out[k * 6 + v], 0.0f);
}

TEST(NonMaxSuppression, SuppressesSameClassOverlapKeepsDifferentClassOverlap)
{
    constexpr Index batch_size = 1;
    constexpr Index grid = 2;
    constexpr Index B = 2;
    constexpr Index C = 2;
    constexpr Index values_per_box = 5 + C;
    constexpr Index channels = B * values_per_box;
    constexpr Index max_boxes = grid * grid * B;
    constexpr float confidence_threshold = 0.5f;
    constexpr float iou_threshold = 0.4f;

    Network network;
    network.add_layer(make_unique<NonMaxSuppression>(
        Shape{grid, grid, channels},
        B,
        confidence_threshold,
        iou_threshold,
        "nms"));
    network.compile();

    Tensor4 input(batch_size, grid, grid, channels);
    input.setZero();

    auto cell_ptr = [&](Index row, Index col) {
        return input.data() + ((0 * grid + row) * grid + col) * channels;
    };

    write_box(cell_ptr(0, 0), 0, values_per_box,
              0.1f, 0.1f, 0.4f, 0.4f,        0.9f, {0.8f, 0.2f});
    write_box(cell_ptr(0, 0), 1, values_per_box,
              0.1f, 0.1f, 0.4f, 0.4f,        0.85f, {0.75f, 0.25f});

    write_box(cell_ptr(1, 1), 0, values_per_box,
              0.5f, 0.5f, 0.4f, 0.4f,        0.95f, {0.1f, 0.9f});

    ForwardPropagation forward_propagation(batch_size, &network);
    vector<TensorView> inputs = { TensorView(input.data(), {batch_size, grid, grid, channels}) };
    network.forward_propagate(inputs, forward_propagation, ForwardPropagationMode::Inference);

    TensorView output_view = forward_propagation.get_outputs();
    const float* out = output_view.as<float>();

    EXPECT_NEAR(out[0 * 6 + 4], 0.95f * 0.9f, tol);
    EXPECT_EQ(Index(out[0 * 6 + 5]), 1);

    EXPECT_NEAR(out[1 * 6 + 4], 0.9f * 0.8f, tol);
    EXPECT_EQ(Index(out[1 * 6 + 5]), 0);

    for (Index k = 2; k < max_boxes; ++k)
        for (Index v = 0; v < 6; ++v)
            EXPECT_FLOAT_EQ(out[k * 6 + v], 0.0f);
}

TEST(NonMaxSuppression, DropsBoxesBelowConfidenceThreshold)
{
    constexpr Index batch_size = 1;
    constexpr Index grid = 2;
    constexpr Index B = 1;
    constexpr Index C = 1;
    constexpr Index values_per_box = 5 + C;
    constexpr Index channels = B * values_per_box;
    constexpr Index max_boxes = grid * grid * B;
    constexpr float confidence_threshold = 0.5f;
    constexpr float iou_threshold = 0.4f;

    Network network;
    network.add_layer(make_unique<NonMaxSuppression>(
        Shape{grid, grid, channels},
        B,
        confidence_threshold,
        iou_threshold,
        "nms"));
    network.compile();

    Tensor4 input(batch_size, grid, grid, channels);
    input.setZero();

    auto cell_ptr = [&](Index row, Index col) {
        return input.data() + ((0 * grid + row) * grid + col) * channels;
    };

    write_box(cell_ptr(0, 0), 0, values_per_box,
              0.5f, 0.5f, 0.3f, 0.3f,        0.4f, {0.9f});

    write_box(cell_ptr(1, 1), 0, values_per_box,
              0.5f, 0.5f, 0.3f, 0.3f,        0.6f, {1.0f});

    ForwardPropagation forward_propagation(batch_size, &network);
    vector<TensorView> inputs = { TensorView(input.data(), {batch_size, grid, grid, channels}) };
    network.forward_propagate(inputs, forward_propagation, ForwardPropagationMode::Inference);

    const float* out = forward_propagation.get_outputs().as<float>();

    EXPECT_NEAR(out[0 * 6 + 4], 0.6f, tol);
    EXPECT_EQ(Index(out[0 * 6 + 5]), 0);

    for (Index k = 1; k < max_boxes; ++k)
        EXPECT_FLOAT_EQ(out[k * 6 + 4], 0.0f);
}

TEST(NonMaxSuppression, GpuStagingIsPropagationOwned)
{
    if (!device::has_cuda_device())
        GTEST_SKIP() << "No CUDA device.";

    constexpr Index batch_size = 1;
    constexpr Index grid = 2;
    constexpr Index channels = 6;

    Configuration::instance().set(Device::CUDA, Type::FP32);

    Network network;
    network.add_layer(make_unique<NonMaxSuppression>(
        Shape{grid, grid, channels}, 1, 0.5f, 0.4f, "nms"));
    network.compile(Device::CUDA);

    vector<float> host_input(size_t(batch_size * grid * grid * channels), 0.0f);
    Buffer device_input(Device::CUDA);
    const Index input_bytes = Index(host_input.size() * sizeof(float));
    device_input.resize_bytes(input_bytes, Device::CUDA);
    device::copy_async(device_input.data(), host_input.data(), input_bytes,
                       device::CopyKind::HostToDevice);

    ForwardPropagation first(batch_size, &network,
                             ForwardPropagationMode::Inference);
    ForwardPropagation second(batch_size, &network,
                              ForwardPropagationMode::Inference);
    vector<TensorView> inputs{
        TensorView(device_input.data(), {batch_size, grid, grid, channels},
                   Type::FP32, Device::CUDA)};

    network.forward_propagate(inputs, first, ForwardPropagationMode::Inference);
    network.forward_propagate(inputs, second, ForwardPropagationMode::Inference);
    device::synchronize(device::get_compute_stream());

    ASSERT_FALSE(first.layer_pinned_storage[0].empty());
    ASSERT_FALSE(second.layer_pinned_storage[0].empty());
    EXPECT_NE(first.layer_pinned_storage[0].data(),
              second.layer_pinned_storage[0].data());
}

TEST(NonMaxSuppression, RejectsUnsupportedPrecisionBeforeInference)
{
    NonMaxSuppression layer(Shape{1, 1, 6});
    EXPECT_NO_THROW(layer.set_compute_dtype(Type::FP32));
    EXPECT_THROW(layer.set_compute_dtype(Type::BF16), runtime_error);
    EXPECT_THROW(layer.set_compute_dtype(Type::INT8), runtime_error);

    float input[6]{};
    vector<uint8_t> output(64, 0xA5);
    ForwardPropagation forward;
    forward.inputs = {{TensorView(input, {1, 1, 1, 6})}};
    forward.slots = {{TensorView{}, TensorView(output.data(), {1, 1, 6}, Type::BF16)}};
    layer.set_compute_dtype(Type::FP32);
    EXPECT_THROW(layer.forward_propagate(forward, 0, ForwardPropagationMode::Inference), runtime_error);
    EXPECT_EQ(output, vector<uint8_t>(64, 0xA5));

    forward.inputs[0][0] = TensorView(input, {1, 1, 1, 6}, Type::BF16);
    forward.slots[0][1] = TensorView(output.data(), {1, 1, 6});
    EXPECT_THROW(layer.forward_propagate(forward, 0, ForwardPropagationMode::Inference), runtime_error);
    EXPECT_EQ(output, vector<uint8_t>(64, 0xA5));
}

TEST(NonMaxSuppression, CudaCompileRejectsBf16AndInt8)
{
    if (!device::has_cuda_device() || device::cuda_compute_capability() < 80)
        GTEST_SKIP() << "An Ampere or newer CUDA device is required.";

    for (const Type type : {Type::BF16, Type::INT8})
    {
        Configuration::instance().set(Device::CUDA, type);
        Network network;
        network.add_layer(make_unique<NonMaxSuppression>(Shape{1, 1, 6}));
        try
        {
            network.compile(Device::CUDA);
            FAIL() << "NMS must reject a network with BF16 activations.";
        }
        catch (const runtime_error& error)
        {
            EXPECT_NE(string(error.what()).find("NonMaxSuppression layer supports FP32"), string::npos);
        }
    }
}
