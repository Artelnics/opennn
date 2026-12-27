// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"

#include <vector>

#include "opennn/core/device_backend.h"
#include "opennn/core/tensor_types.h"
#include "opennn/core/tensor_operations.h"

using namespace opennn;

TEST(LinearForwardTransposedTest, LogitsAreInputTimesEmbeddingTransposed)
{
    const Index batch = 1, seq = 2, hidden = 4, vocab = 3;

    vector<float> input = { 1, 0, 0, 0,   0, 1, 0, 0 };

    vector<float> embed = {
        1,  2,  3,  4,
        5,  6,  7,  8,
        9, 10, 11, 12
    };
    vector<float> output(size_t(seq * vocab), 0.0f);

    TensorView in(input.data(), {batch, seq, hidden});
    TensorView e(embed.data(), {vocab, hidden});
    TensorView out(output.data(), {batch, seq, vocab});
    linear_forward_transposed(in, e, out);

    EXPECT_NEAR(output[0], 1.0f, 1.0e-5f);
    EXPECT_NEAR(output[1], 5.0f, 1.0e-5f);
    EXPECT_NEAR(output[2], 9.0f, 1.0e-5f);
    EXPECT_NEAR(output[3], 2.0f, 1.0e-5f);
    EXPECT_NEAR(output[4], 6.0f, 1.0e-5f);
    EXPECT_NEAR(output[5], 10.0f, 1.0e-5f);
}

// The bias and ReLU epilogues on weights held [outputs, inputs] give what
// linear_forward gives on the same weights stored [inputs, outputs], on the
// CPU and, in fp32, on CUDA.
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

    const vector<Device> devices = device::has_cuda_device() ? vector<Device>{Device::CPU, Device::CUDA}
                                                             : vector<Device>{Device::CPU};
    for (const Device device : devices)
        for (const LinearEpilogue epilogue : {LinearEpilogue::Relu, LinearEpilogue::Bias, LinearEpilogue::ReluBias})
        {
            SCOPED_TRACE(format("device={}, epilogue={}", device == Device::CPU ? "cpu" : "cuda", int(epilogue)));
            Buffer buffers[6];
            const auto place = [&](size_t slot, const vector<float>& values, const Shape& shape) {
                buffers[slot].resize_bytes(Index(values.size() * sizeof(float)), device);
                device::copy_async(buffers[slot].data(), values.data(), Index(values.size() * sizeof(float)),
                                   device == Device::CPU ? device::CopyKind::HostToHost
                                                         : device::CopyKind::HostToDevice,
                                   device::get_compute_stream());
                return TensorView(buffers[slot].data(), shape, Type::FP32, device);
            };
            const TensorView x = place(0, input, {rows, inputs});
            const TensorView w = place(1, stored, {inputs, outputs});
            const TensorView w_t = place(2, transposed, {outputs, inputs});
            const TensorView b = place(3, bias, {outputs});
            // Each output in a buffer of its own: Eigen's maps take aligned
            // storage, which an offset of rows x outputs floats is not.
            buffers[4].resize_bytes(rows * outputs * Index(sizeof(float)), device);
            buffers[5].resize_bytes(rows * outputs * Index(sizeof(float)), device);
            TensorView expected(buffers[4].data(), {rows, outputs}, Type::FP32, device);
            TensorView actual(buffers[5].data(), {rows, outputs}, Type::FP32, device);
            const bool with_bias = epilogue != LinearEpilogue::Relu;

            linear_forward(x, w, with_bias ? b : TensorView{}, expected, epilogue);
            linear_forward_transposed(x, w_t, actual, {}, with_bias ? b : TensorView{}, epilogue);

            vector<float> host(size_t(2 * rows * outputs));
            for (size_t half = 0; half < 2; ++half)
                device::copy_async(host.data() + half * size_t(rows * outputs), buffers[4 + half].data(),
                                   rows * outputs * Index(sizeof(float)),
                                   device == Device::CPU ? device::CopyKind::HostToHost
                                                         : device::CopyKind::DeviceToHost,
                                   device::get_compute_stream());
            device::synchronize(device::get_compute_stream());

            // TF32 rounds each product's operands; both layouts round the same values.
            const float tolerance = device == Device::CPU ? 1.0e-5f : 1.0e-2f;
            for (Index i = 0; i < rows * outputs; ++i)
                ASSERT_NEAR(host[size_t(rows * outputs + i)], host[size_t(i)], tolerance) << "element " << i;
        }
}

#ifdef OPENNN_HAS_CUDA
namespace
{
template<typename T>
void check_padded_lt_invocations(DeviceDataType dtype, BlasOperation trans_a,
                                 BlasOperation trans_b, LinearEpilogue epilogue)
{
    constexpr int m = 8, n = 5, k = 16, ldd = m + 8;
    const int lda = (trans_a == CUBLAS_OP_N ? m : k) + 8;
    const int ldb = ((trans_b == CUBLAS_OP_N ? k : n) + 7) / 8 * 8 + 8;
    vector<T> a(lda * (trans_a == CUBLAS_OP_N ? k : m), T(7.0f));
    vector<T> b(ldb * (trans_b == CUBLAS_OP_N ? n : k), T(9.0f));
    vector<T> c(ldd * n, T(11.0f)), initial_d(ldd * n, T(13.0f)), bias(m);
    const auto a_index = [&](int row, int inner) {
        return trans_a == CUBLAS_OP_N ? row + inner * lda : inner + row * lda;
    };
    const auto b_index = [&](int inner, int column) {
        return trans_b == CUBLAS_OP_N ? inner + column * ldb : column + inner * ldb;
    };
    for (int row = 0; row < m; ++row)
        for (int inner = 0; inner < k; ++inner)
            a[a_index(row, inner)] = T(float((row * 3 + inner) % 9 - 4) / 8.0f);
    for (int column = 0; column < n; ++column)
    {
        for (int inner = 0; inner < k; ++inner)
            b[b_index(inner, column)] = T(float((inner * 5 + column) % 7 - 3) / 8.0f);
        for (int row = 0; row < m; ++row)
        {
            c[row + column * ldd] = T(float(row + column + 1) / 4.0f);
            initial_d[row + column * ldd] = T(float(row - column - 2) / 4.0f);
        }
    }

    Buffer device_a, device_b, device_c, device_d, device_bias;
    const DeviceStream stream = device::get_compute_stream();
    const auto upload = [&](Buffer& buffer, const vector<T>& values) {
        const Index bytes = Index(values.size() * sizeof(T));
        buffer.resize_bytes(bytes, Device::CUDA);
        device::copy_async(buffer.data(), values.data(), bytes, device::CopyKind::HostToDevice, stream);
    };
    upload(device_a, a);
    upload(device_b, b);
    upload(device_c, c);

    // The first call tunes with D also serving as C. Later calls reuse that
    // plan while changing the scalars, addend and bias; none belong to its key.
    for (int pass = 0; pass < 3; ++pass)
    {
        SCOPED_TRACE(format("dtype={}, transA={}, transB={}, epilogue={}, pass={}",
                            int(dtype), int(trans_a), int(trans_b), int(epilogue), pass));
        const bool in_place = pass != 1;
        const float alpha = pass == 0 ? 0.5f : pass == 1 ? 1.25f : -0.5f;
        const float beta = pass == 0 ? 0.25f : pass == 1 ? -0.5f : 1.0f;
        for (int row = 0; row < m; ++row) bias[row] = T(float(row - pass * 3) / 8.0f);
        upload(device_d, initial_d);
        upload(device_bias, bias);
        ASSERT_NO_THROW(run_lt_matmul_cached(
            m, n, k, trans_a, trans_b, epilogue,
            device_a.data(), device_b.data(), device_d.data(),
            epilogue == LinearEpilogue::Default ? nullptr : device_bias.data(), dtype, dtype, dtype,
            nullptr, in_place ? nullptr : device_c.data(), alpha, beta, lda, ldb, ldd));

        vector<T> actual(initial_d.size());
        device::copy_async(actual.data(), device_d.data(), Index(actual.size() * sizeof(T)),
                           device::CopyKind::DeviceToHost, stream);
        device::synchronize(stream);
        for (int column = 0; column < n; ++column)
            for (int row = 0; row < ldd; ++row)
            {
                const int index = row + column * ldd;
                float expected = float(initial_d[index]);
                if (row < m)
                {
                    float product = 0.0f;
                    for (int inner = 0; inner < k; ++inner)
                        product += float(a[a_index(row, inner)]) * float(b[b_index(inner, column)]);
                    expected = alpha * product + beta * float(in_place ? initial_d[index] : c[index]);
                    if (epilogue == LinearEpilogue::ReluBias)
                        expected = max(0.0f, expected + float(bias[row]));
                    expected = float(T(expected));
                }
                EXPECT_NEAR(float(actual[index]), expected, dtype == CUDA_R_32F ? 1.0e-5f : 0.015625f)
                    << "row=" << row << ", column=" << column;
            }
    }
}
}

TEST(LinearForwardTransposedTest, CudaLtPreservesPaddedOperandsAndCallTimeValues)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "CUDA device unavailable.";
    for (const auto trans_a : {CUBLAS_OP_N, CUBLAS_OP_T})
        for (const auto trans_b : {CUBLAS_OP_N, CUBLAS_OP_T})
            for (const auto epilogue : {LinearEpilogue::Default, LinearEpilogue::ReluBias})
            {
                check_padded_lt_invocations<float>(CUDA_R_32F, trans_a, trans_b, epilogue);
                if (device::cuda_compute_capability() >= 80)
                    check_padded_lt_invocations<opennn::bfloat16>(CUDA_R_16BF, trans_a, trans_b, epilogue);
            }
}
#endif
