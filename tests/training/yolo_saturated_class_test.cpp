// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"

#if !defined(OPENNN_NO_VISION) && defined(OPENNN_HAS_CUDA)

#include "opennn/core/device_backend.h"
#include "opennn/core/tensor_types.h"
#include "opennn/training/kernel_losses.cuh"
#include "opennn/training/loss.h"

#include <cmath>
#include <vector>

using namespace opennn;

// Sigmoid classes predicted right with certainty leave their focal factor a zero base, which
// without focusing weighs 1: the anchor-based kernels give the CPU's finite error and gradient.
TEST(YoloSaturatedClass, CudaMatchesCpuWithoutFocusing)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";

    constexpr Index classes_number = 2;
    constexpr Index values_per_box = 5 + classes_number;
    const Shape head_shape{1, 1, 1, values_per_box};

    // One cell with one anchor holds an object of class 0; the classes are predicted at 1 and 0.
    vector<float> prediction{0.45f, 0.55f, 0.3f, 0.25f, 0.8f, 1.0f, 0.0f};
    vector<float> target{0.5f, 0.5f, 0.25f, 0.25f, 1.0f, 1.0f, 0.0f};
    vector<float> cpu_gradient(values_per_box, 0.0f);
    const YoloLambdas lambdas;

    const TensorView prediction_view(prediction.data(), head_shape, Type::FP32);
    const TensorView target_view(target.data(), head_shape, Type::FP32);
    const float cpu_error = yolo_error_kernel(prediction_view, target_view, 1, classes_number, true, lambdas);
    yolo_gradient_kernel(prediction_view, target_view, TensorView(cpu_gradient.data(), head_shape, Type::FP32),
                         1, classes_number, true, 1.0f, lambdas);

    const Index bytes = values_per_box * Index(sizeof(float));
    Buffer prediction_device(Device::CUDA);
    Buffer target_device(Device::CUDA);
    Buffer gradient_device(Device::CUDA);
    Buffer error_device(Device::CUDA);
    prediction_device.resize_bytes(bytes, Device::CUDA);
    target_device.resize_bytes(bytes, Device::CUDA);
    gradient_device.resize_bytes(bytes, Device::CUDA);
    error_device.resize_bytes(Index(sizeof(float)), Device::CUDA);

    const auto stream = device::get_compute_stream();
    device::copy_async(prediction_device.data(), prediction.data(), bytes, device::CopyKind::HostToDevice, stream);
    device::copy_async(target_device.data(), target.data(), bytes, device::CopyKind::HostToDevice, stream);
    device::set_zero_async(error_device.data(), Index(sizeof(float)), stream);
    yolo_error_cuda(prediction_device.as<float>(), target_device.as<float>(), error_device.as<float>(),
                    1, 1, 1, int(values_per_box), int(classes_number), 1, lambdas);
    yolo_gradient_cuda(prediction_device.as<float>(), target_device.as<float>(), gradient_device.as<float>(),
                       1, 1, 1, int(values_per_box), int(classes_number), 1, 1.0f, lambdas);

    float cuda_error = 0.0f;
    vector<float> cuda_gradient(values_per_box, 0.0f);
    device::copy_async(&cuda_error, error_device.data(), Index(sizeof(float)), device::CopyKind::DeviceToHost, stream);
    device::copy_async(cuda_gradient.data(), gradient_device.data(), bytes, device::CopyKind::DeviceToHost, stream);
    device::synchronize(stream);

    ASSERT_TRUE(std::isfinite(cpu_error));
    EXPECT_NEAR(cuda_error, cpu_error, 1e-4f * std::abs(cpu_error));
    for (Index k = 0; k < values_per_box; ++k)
        EXPECT_NEAR(cuda_gradient[k], cpu_gradient[k], 1e-4f * std::max(std::abs(cpu_gradient[k]), 1e-2f))
            << "value " << k;
}

#endif
