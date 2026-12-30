// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"

#include <limits>
#include <vector>

#include "opennn/core/device_backend.h"
#include "opennn/core/tensor_types.h"
#include "opennn/core/tensor_operations.h"

using namespace opennn;

// Weights held [outputs, inputs], with no epilogue and with the bias and ReLU
// ones, give what linear_forward gives on the same weights stored
// [inputs, outputs], on the CPU and, in fp32, on CUDA. The transposed side
// takes rank-3 [1, rows, features] views, as the language-model heads do.
TEST(LinearForwardTransposedTest, EpiloguesMatchTheStoredLayout)
{
    constexpr Index rows = 37, inputs = 24, outputs = 40;
    vector<float> input(size_t(rows * inputs)), stored(size_t(inputs * outputs)),
                  transposed(stored.size()), bias(static_cast<size_t>(outputs));
    for (size_t i = 0; i < input.size(); ++i) input[i] = float(int(i * 7 % 13) - 6) / 8.0f;
    for (Index i = 0; i < inputs; ++i)
        for (Index o = 0; o < outputs; ++o)
        {
            stored[size_t(i * outputs + o)] = float(int((i * 5 + o * 3) % 11) - 5) / 16.0f;
            transposed[size_t(o * inputs + i)] = stored[size_t(i * outputs + o)];
        }
    for (Index o = 0; o < outputs; ++o) bias[size_t(o)] = float(int(o % 7) - 3) / 4.0f;
    const vector<float> unwritten(size_t(rows * outputs), numeric_limits<float>::quiet_NaN());

    const vector<Device> devices = device::has_cuda_device() ? vector<Device>{Device::CPU, Device::CUDA}
                                                             : vector<Device>{Device::CPU};
    for (const Device device : devices)
        for (const LinearEpilogue epilogue : {LinearEpilogue::Default, LinearEpilogue::Relu,
                                              LinearEpilogue::Bias, LinearEpilogue::ReluBias})
        {
            SCOPED_TRACE(format("device={}, epilogue={}", device == Device::CPU ? "cpu" : "cuda", int(epilogue)));
            const bool on_cpu = device == Device::CPU;
            Buffer buffers[6];
            const auto place = [&](size_t slot, const vector<float>& values, const Shape& shape) {
                buffers[slot].resize_bytes(Index(values.size() * sizeof(float)), device);
                device::copy_async(buffers[slot].data(), values.data(), Index(values.size() * sizeof(float)),
                                   on_cpu ? device::CopyKind::HostToHost : device::CopyKind::HostToDevice,
                                   device::get_compute_stream());
                return TensorView(buffers[slot].data(), shape, Type::FP32, device);
            };
            const auto read = [&](const TensorView& view) {
                vector<float> host(size_t(view.size()));
                device::copy_async(host.data(), view.get_data(), view.byte_size(),
                                   on_cpu ? device::CopyKind::HostToHost : device::CopyKind::DeviceToHost,
                                   device::get_compute_stream());
                device::synchronize(device::get_compute_stream());
                return host;
            };
            const TensorView x = place(0, input, {rows, inputs});
            const TensorView w = place(1, stored, {inputs, outputs});
            const TensorView w_t = place(2, transposed, {outputs, inputs});
            const TensorView b = place(3, bias, {outputs});
            // Each output in a buffer of its own: Eigen's maps take aligned
            // storage, which an offset of rows x outputs floats is not.
            TensorView expected = place(4, unwritten, {rows, outputs});
            TensorView actual = place(5, unwritten, {1, rows, outputs});
            const TensorView x_rows(buffers[0].data(), {1, rows, inputs}, Type::FP32, device);
            const bool with_bias = epilogue == LinearEpilogue::Bias || epilogue == LinearEpilogue::ReluBias;

            linear_forward(x, w, with_bias ? b : TensorView{}, expected, epilogue);
            linear_forward_transposed(x_rows, w_t, actual, {}, with_bias ? b : TensorView{}, epilogue);

            const vector<float> want = read(expected), got = read(actual);

            // TF32 rounds each product's operands; both layouts round the same values.
            const float tolerance = on_cpu ? 1.0e-5f : 1.0e-2f;
            for (size_t i = 0; i < want.size(); ++i)
                ASSERT_NEAR(got[i], want[i], tolerance) << "element " << i;
        }
}
