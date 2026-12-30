// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"

#include <cmath>
#include <vector>

#include "opennn/core/tensor_types.h"
#include "opennn/core/tensor_operations.h"
#include "opennn/network/layers/grouped_query_attention_layer.h"

#ifdef OPENNN_HAS_CUDA
#include "opennn/core/device_backend.h"
#endif

using namespace opennn;

TEST(QKNormTest, PerHeadUnitRootMeanSquare)
{
    const Index heads = 2, head_dim = 4;
    const float eps = 1.0e-6f;

    vector<float> weight(size_t(head_dim), 1.0f);

    vector<float> input = { 0.1f, 0.2f, 0.3f, 0.4f,   10.0f, -20.0f, 30.0f, -40.0f };
    vector<float> output(input.size(), 0.0f);

    TensorView in(input.data(), {1, 1, heads * head_dim});
    TensorView w(weight.data(), {head_dim});
    TensorView out(output.data(), {1, 1, heads * head_dim});
    qk_norm_forward(in, w, out, head_dim, eps);

    for (Index h = 0; h < heads; ++h)
    {
        double mean_square = 0.0;
        for (Index d = 0; d < head_dim; ++d)
        {
            const float y = output[size_t(h * head_dim + d)];
            mean_square += double(y) * y;
        }
        mean_square /= double(head_dim);
        EXPECT_NEAR(mean_square, 1.0, 1.0e-4);
    }
}

TEST(QKNormTest, WeightScalesOutput)
{
    const Index head_dim = 4;
    const float eps = 1.0e-6f;

    vector<float> weight = { 2.0f, 0.5f, 1.0f, 3.0f };
    vector<float> input  = { 1.0f, 2.0f, 3.0f, 4.0f };
    vector<float> output(input.size(), 0.0f);

    TensorView in(input.data(), {1, 1, head_dim});
    TensorView w(weight.data(), {head_dim});
    TensorView out(output.data(), {1, 1, head_dim});
    qk_norm_forward(in, w, out, head_dim, eps);

    const float rms = std::sqrt(7.5f);
    for (Index d = 0; d < head_dim; ++d)
        EXPECT_NEAR(output[size_t(d)], weight[size_t(d)] * input[size_t(d)] / rms, 1.0e-5f);
}

#ifdef OPENNN_HAS_CUDA

// The layer normalizes its projections in place. A head of 128, Qwen3's, takes
// the warp kernel in FP32 and the block kernel in BF16; one of 64 takes the
// block kernel in both. The CPU reads the values the GPU does.
TEST(QKNormTest, CudaMatchesTheCpuInPlace)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    const auto stream = device::get_compute_stream();
    const float eps = 1.0e-6f;
    const Index tokens = 3, heads = 4;

    for (const Type precision : {Type::FP32, Type::BF16})
    {
        if (precision == Type::BF16 && device::cuda_compute_capability() < 80) continue;

        for (const Index head_dim : {Index(64), Index(128)})
        {
            SCOPED_TRACE(string(precision == Type::FP32 ? "FP32 " : "BF16 ") + to_string(head_dim));

            visit_type<Type::FP32, Type::BF16>(precision, [&]<typename T>()
            {
                const Index width = heads * head_dim;
                const Index count = tokens * width;

                vector<T> values(size_t(count), T(0.0f));
                vector<float> expected(size_t(count), 0.0f), weight(size_t(head_dim), 0.0f);
                for (Index i = 0; i < count; ++i)
                {
                    values[size_t(i)] = T(sin(0.23f * float(i)) + 0.1f * float(i / head_dim));
                    expected[size_t(i)] = float(values[size_t(i)]);
                }
                for (Index d = 0; d < head_dim; ++d) weight[size_t(d)] = 1.0f + 0.01f * float(d);

                TensorView host(expected.data(), {1, tokens, width});
                qk_norm_forward(host, TensorView(weight.data(), {head_dim}), host, head_dim, eps);

                Buffer values_buffer(Device::CUDA), weight_buffer(Device::CUDA);
                T* device_values = values_buffer.ensure<T>(count);
                float* device_weight = weight_buffer.ensure<float>(head_dim);
                device::copy_async(device_values, values.data(), count * Index(sizeof(T)),
                                   device::CopyKind::HostToDevice, stream);
                device::copy_async(device_weight, weight.data(), head_dim * Index(sizeof(float)),
                                   device::CopyKind::HostToDevice, stream);

                TensorView gpu(device_values, {1, tokens, width}, precision, Device::CUDA);
                qk_norm_forward(gpu, TensorView(device_weight, {head_dim}, Type::FP32, Device::CUDA), gpu, head_dim, eps);

                device::copy_async(values.data(), device_values, count * Index(sizeof(T)),
                                   device::CopyKind::DeviceToHost, stream);
                device::synchronize(stream);

                // BF16 rounds each output to 8 significant bits and is allowed
                // twice that.
                const double rounding = precision == Type::BF16 ? 1.0 / 128 : 0.0;
                for (Index i = 0; i < count; ++i)
                    EXPECT_NEAR(float(values[size_t(i)]), expected[size_t(i)],
                                1.0e-5 * (1.0 + abs(expected[size_t(i)])) + rounding * abs(expected[size_t(i)]))
                        << "at " << i;
            });
        }
    }
}

#endif
