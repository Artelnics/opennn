// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

// The normalization kernels were reached only through a transformer, so their
// two variants and the statistics they hand to the backward pass had no direct
// coverage. These pin the closed forms and the invariants that make the
// backward pass valid -- a normalized row has zero mean and unit variance for
// LayerNorm, and unit mean-square for RMS -- against an independent reference.

#include "tests/common/pch.h"

#include "opennn/core/normalization.h"
#include "opennn/core/tensor_types.h"

#include <omp.h>

#ifdef OPENNN_HAS_CUDA
#include "opennn/core/cuda/kernel_normalization.cuh"
#endif

using namespace opennn;

namespace
{

constexpr Index rows = 3;
constexpr Index dimension = 4;
constexpr float epsilon = 1.0e-6f;


TensorView matrix_view(MatrixR& values)
{
    return TensorView(values.data(), {values.rows(), values.cols()}, Type::FP32, Device::CPU);
}


TensorView vector_view(VectorR& values)
{
    return TensorView(values.data(), {values.size()}, Type::FP32, Device::CPU);
}


// Row-major, which is what the kernels index: element (r, c) is r*D + c.
MatrixR sample_input()
{
    MatrixR input(rows, dimension);

    input << 1.0f, -2.0f,  3.0f, 0.5f,
            -4.0f,  0.25f, 2.0f, 1.5f,
             0.0f,  0.0f,  0.0f, 0.0f;   // the degenerate row: zero variance

    return input;
}

}


TEST(NormalizationKernelsTest, ForwardMatchesTheClosedForm)
{
    MatrixR input = sample_input();

    VectorR gamma(dimension);
    VectorR beta(dimension);
    gamma << 1.0f, 2.0f, 0.5f, -1.0f;
    beta  << 0.0f, -1.0f, 0.25f, 3.0f;

    VectorR means = VectorR::Zero(rows);
    VectorR inverse_deviations = VectorR::Zero(rows);
    MatrixR output = MatrixR::Constant(rows, dimension, -999.0f);

    TensorView means_view = vector_view(means);
    TensorView inverse_view = vector_view(inverse_deviations);
    TensorView output_view = matrix_view(output);

    layer_normalization_forward(matrix_view(input), vector_view(gamma), vector_view(beta),
                                means_view, inverse_view, output_view, epsilon);

    for (Index row = 0; row < rows; ++row)
    {
        SCOPED_TRACE("row " + to_string(row));

        double sum = 0.0;
        for (Index column = 0; column < dimension; ++column) sum += input(row, column);
        const double mean = sum / dimension;

        double squared = 0.0;
        for (Index column = 0; column < dimension; ++column)
            squared += (input(row, column) - mean) * (input(row, column) - mean);
        const double variance = squared / dimension;
        const double inverse = 1.0 / sqrt(variance + epsilon);

        EXPECT_NEAR(means(row), float(mean), 1.0e-5f);

        // The CPU stores the inverse, as the CUDA kernels do.
        EXPECT_NEAR(inverse_deviations(row), float(inverse), 1.0e-5 * inverse);

        for (Index column = 0; column < dimension; ++column)
        {
            const double x_hat = (input(row, column) - mean) * inverse;
            const double expected = x_hat * gamma(column) + beta(column);

            EXPECT_NEAR(output(row, column), float(expected), 1.0e-4f)
                << "column " << column;
        }
    }
}


TEST(NormalizationKernelsTest, NormalizedRowsHaveZeroMeanAndUnitVariance)
{
    MatrixR input = sample_input();

    // Identity scale and shift, so the output is the normalization itself.
    VectorR gamma = VectorR::Constant(dimension, 1.0f);
    VectorR beta = VectorR::Zero(dimension);

    VectorR means = VectorR::Zero(rows);
    VectorR inverse_deviations = VectorR::Zero(rows);
    MatrixR output = MatrixR::Zero(rows, dimension);

    TensorView means_view = vector_view(means);
    TensorView inverse_view = vector_view(inverse_deviations);
    TensorView output_view = matrix_view(output);

    layer_normalization_forward(matrix_view(input), vector_view(gamma), vector_view(beta),
                                means_view, inverse_view, output_view, epsilon);

    for (Index row = 0; row < rows - 1; ++row)   // the zero row is checked below
    {
        SCOPED_TRACE("row " + to_string(row));

        double sum = 0.0;
        double squared = 0.0;

        for (Index column = 0; column < dimension; ++column)
        {
            sum += output(row, column);
            squared += double(output(row, column)) * output(row, column);
        }

        EXPECT_NEAR(sum / dimension, 0.0, 1.0e-4);
        EXPECT_NEAR(squared / dimension, 1.0, 1.0e-3);
    }

    // A constant row has zero variance: epsilon is what keeps this finite, and
    // the whole row must come out at beta rather than NaN.
    for (Index column = 0; column < dimension; ++column)
        EXPECT_TRUE(isfinite(output(rows - 1, column))) << "column " << column;
}


TEST(NormalizationKernelsTest, RmsForwardMatchesTheClosedFormAndSkipsCentring)
{
    MatrixR input = sample_input();

    VectorR weight(dimension);
    weight << 1.0f, 2.0f, 0.5f, -1.0f;

    VectorR inverse_rms = VectorR::Zero(rows);
    MatrixR output = MatrixR::Constant(rows, dimension, -999.0f);

    TensorView inverse_view = vector_view(inverse_rms);
    TensorView output_view = matrix_view(output);

    rms_normalization_forward(matrix_view(input), vector_view(weight),
                              inverse_view, output_view, epsilon);

    for (Index row = 0; row < rows; ++row)
    {
        SCOPED_TRACE("row " + to_string(row));

        // RMS divides by the root mean square without subtracting the mean,
        // which is the whole difference from LayerNorm.
        double mean_square = 0.0;
        for (Index column = 0; column < dimension; ++column)
            mean_square += double(input(row, column)) * input(row, column);
        mean_square /= dimension;

        const double inverse = 1.0 / sqrt(mean_square + epsilon);

        EXPECT_NEAR(inverse_rms(row), float(inverse), 1.0e-3f);

        for (Index column = 0; column < dimension; ++column)
            EXPECT_NEAR(output(row, column),
                        float(input(row, column) * inverse * weight(column)), 1.0e-4f)
                << "column " << column;
    }
}


// A forward may store no statistics, as the query-key normalization runs it.
// The backward reads them for every row and writes the parameter gradients, so
// it refuses empty views rather than dereference null.
TEST(NormalizationKernelsTest, BackwardRefusesMissingStatisticsAndGradients)
{
    MatrixR input = sample_input();
    MatrixR output_delta = MatrixR::Ones(rows, dimension);
    MatrixR input_delta = MatrixR::Zero(rows, dimension);
    VectorR gamma = VectorR::Ones(dimension);
    VectorR gamma_gradient = VectorR::Zero(dimension), beta_gradient = VectorR::Zero(dimension);
    VectorR means = VectorR::Zero(rows), inverse = VectorR::Ones(rows);

    const auto backward = [&](const TensorView& means_view, const TensorView& inverse_view,
                              const TensorView& gamma_gradient_view, const TensorView& beta_gradient_view,
                              NormalizationMethod method)
    {
        normalization_backward(matrix_view(output_delta), matrix_view(input), means_view, inverse_view,
                               vector_view(gamma), gamma_gradient_view, beta_gradient_view,
                               matrix_view(input_delta), {}, method);
    };
    const TensorView none;
    const NormalizationMethod rms = NormalizationMethod::RMS, layer_norm = NormalizationMethod::LayerNorm;

    EXPECT_THROW(backward(none, none, vector_view(gamma_gradient), none, rms), runtime_error);
    EXPECT_THROW(backward(none, vector_view(inverse), none, none, rms), runtime_error);
    EXPECT_THROW(backward(none, vector_view(inverse), vector_view(gamma_gradient), vector_view(beta_gradient),
                          layer_norm), runtime_error);
    EXPECT_THROW(backward(vector_view(means), vector_view(inverse), vector_view(gamma_gradient), none,
                          layer_norm), runtime_error);

    EXPECT_NO_THROW(backward(none, vector_view(inverse), vector_view(gamma_gradient), none, rms));
    EXPECT_NO_THROW(backward(vector_view(means), vector_view(inverse), vector_view(gamma_gradient),
                             vector_view(beta_gradient), layer_norm));
}

// The backward keeps each thread's gradient sums between calls and adds only
// those of the team that ran it. With no parallel region allowed to be active,
// as in a nested region, that team is one thread while omp_get_max_threads()
// still counts them all: after a call with the whole team, the same rows give
// the same gradients. A test TU compiled without OpenMP flags has _OPENMP
// undefined and still links the runtime. MSVC's runtime is OpenMP 2.0, without
// omp_set_max_active_levels, and its _OPENMP is below 200805, OpenMP 3.0.
TEST(NormalizationKernelsTest, BackwardInANestedRegionIgnoresAnEarlierCallsSums)
{
#if defined(_OPENMP) && _OPENMP < 200805
    GTEST_SKIP() << "No omp_set_max_active_levels before OpenMP 3.0 (_OPENMP " << _OPENMP << ").";
#else
    if (omp_get_max_threads() < 2) GTEST_SKIP() << "One OpenMP thread.";

    const Index batch = 64;
    const Index width = 20;

    MatrixR input(batch, width), output_delta(batch, width), output(batch, width);
    for (Index row = 0; row < batch; ++row)
        for (Index column = 0; column < width; ++column)
        {
            input(row, column) = float((row * 7 + column * 3) % 11) - 5.0f;
            output_delta(row, column) = float((row * 5 + column) % 7) - 3.0f;
        }

    VectorR gamma = VectorR::Ones(width), beta = VectorR::Zero(width);
    VectorR means(batch), inverse(batch);
    TensorView means_view = vector_view(means), inverse_view = vector_view(inverse);
    TensorView output_view = matrix_view(output);
    layer_normalization_forward(matrix_view(input), vector_view(gamma), vector_view(beta),
                                means_view, inverse_view, output_view, epsilon);

    Eigen::VectorXd expected_gamma = Eigen::VectorXd::Zero(width), expected_beta = Eigen::VectorXd::Zero(width);
    for (Index row = 0; row < batch; ++row)
        for (Index column = 0; column < width; ++column)
        {
            expected_gamma(column) += double(output_delta(row, column))
                                    * (double(input(row, column)) - double(means(row))) * double(inverse(row));
            expected_beta(column) += double(output_delta(row, column));
        }

    const auto backward = [&](VectorR& gamma_gradient, VectorR& beta_gradient)
    {
        MatrixR input_delta(batch, width);
        normalization_backward(matrix_view(output_delta), matrix_view(input), vector_view(means),
                               vector_view(inverse), vector_view(gamma), vector_view(gamma_gradient),
                               vector_view(beta_gradient), matrix_view(input_delta), {},
                               NormalizationMethod::LayerNorm);
    };

    VectorR gamma_gradient(width), beta_gradient(width);
    backward(gamma_gradient, beta_gradient);

    VectorR nested_gamma_gradient(width), nested_beta_gradient(width);
    {
        const int active_levels = omp_get_max_active_levels();
        ScopeExit restore_levels([active_levels] { omp_set_max_active_levels(active_levels); });
        omp_set_max_active_levels(0);
        backward(nested_gamma_gradient, nested_beta_gradient);
    }

    const auto tolerance_for = [](double expected) { return 1.0e-4 * (1.0 + abs(expected)); };
    for (Index column = 0; column < width; ++column)
    {
        SCOPED_TRACE("column " + to_string(column));
        EXPECT_NEAR(gamma_gradient(column), expected_gamma(column), tolerance_for(expected_gamma(column)));
        EXPECT_NEAR(beta_gradient(column), expected_beta(column), tolerance_for(expected_beta(column)));
        EXPECT_NEAR(nested_gamma_gradient(column), expected_gamma(column), tolerance_for(expected_gamma(column)));
        EXPECT_NEAR(nested_beta_gradient(column), expected_beta(column), tolerance_for(expected_beta(column)));
    }
#endif
}

#ifdef OPENNN_HAS_CUDA
TEST(NormalizationKernelsTest, CudaWarpShapesAndFallbackMatchForwardAndGradientFormulas)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    const auto stream = device::get_compute_stream();
    for (const Type precision : {Type::FP32, Type::BF16})
    {
        if (precision == Type::BF16 && device::cuda_compute_capability() < 80) continue;
        SCOPED_TRACE(precision == Type::FP32 ? "FP32" : "BF16");
        visit_type<Type::FP32, Type::BF16>(precision, [&]<typename T>()
        {
            // Every width the warp kernels take, up to the 1024 columns of
            // FP32 at eight vectors a lane, and one more that takes the fallback.
            constexpr int width = 32 * 16 / sizeof(T);
            vector<int> widths;
            for (int columns = width; columns <= 1024; columns += width) widths.push_back(columns);
            widths.push_back(width + 1);

            // The float arithmetic is held to 2e-6 of the magnitudes it
            // combines. BF16 rounds each output to 8 significant bits, a
            // relative error up to 2^-8, and is allowed twice that.
            const double float_error = 2.0e-6;
            const double output_rounding = precision == Type::BF16 ? 1.0 / 128 : 0.0;

            for (const int columns : widths)
            {
                SCOPED_TRACE(columns);
                const Index count = rows * columns;

                // Rows of mean 3 to 4 around an uneven wave, and an output
                // gradient unrelated to them. Every kernel takes the variance
                // around the mean, so the last row moves to 1e3, where
                // E[x^2] - mean^2 in float loses it; BF16 holds 1e3 in steps
                // of 4, so the wave there is 4 high.
                const float far_amplitude = precision == Type::BF16 ? 4.0f : 1.0f;
                vector<T> input(size_t(count), T(0.0f)), output_delta(size_t(count), T(0.0f));
                for (Index row = 0; row < rows; ++row)
                    for (int column = 0; column < columns; ++column)
                    {
                        const size_t index = size_t(row * columns + column);
                        const float wave = sin(0.37f * column);
                        input[index] = T(row == rows - 1 ? 1.0e3f + far_amplitude * wave
                                                         : 3.0f + 0.5f * row + wave);
                        output_delta[index] = T(cos(0.11f * column + row));
                    }
                vector<float> weights(size_t(2 * columns), 0.0f);
                for (int column = 0; column < columns; ++column)
                {
                    weights[size_t(column)] = 1.0f + 0.01f * column;
                    weights[size_t(columns + column)] = 0.1f * cos(float(column));
                }
                Buffer x_device(Device::CUDA), dy_device(Device::CUDA), y_device(Device::CUDA), dx_device(Device::CUDA);
                Buffer weights_device(Device::CUDA), stats_device(Device::CUDA), gradients_device(Device::CUDA);
                T* x = x_device.ensure<T>(count);
                T* dy = dy_device.ensure<T>(count);
                T* y = y_device.ensure<T>(count);
                T* dx = dx_device.ensure<T>(count);
                float* gamma = weights_device.ensure<float>(2 * columns);
                float* means = stats_device.ensure<float>(2 * rows);
                float* inverse = means + rows;
                float* gradients = gradients_device.ensure<float>(2 * columns);
                device::copy_async(x, input.data(), count * sizeof(T), device::CopyKind::HostToDevice, stream);
                device::copy_async(dy, output_delta.data(), count * sizeof(T), device::CopyKind::HostToDevice, stream);
                device::copy_async(gamma, weights.data(), Index(weights.size() * sizeof(float)),
                    device::CopyKind::HostToDevice, stream);

                for (const bool rms : {false, true})
                {
                    SCOPED_TRACE(rms ? "RMS" : "LayerNorm");
                    float* const row_means = rms ? nullptr : means;
                    norm_forward_cuda<T>(int(rows), columns, x, nullptr, nullptr, y, row_means, inverse,
                                         gamma, rms ? nullptr : gamma + columns, epsilon);
                    norm_backward_cuda<T>(int(rows), columns, dy, x, row_means, inverse, gamma,
                                          dx, nullptr, gradients, rms ? nullptr : gradients + columns);
                    vector<T> output(size_t(count), T(0.0f)), delta(size_t(count), T(0.0f));
                    vector<float> statistics(size_t(2 * rows), 0.0f), parameter_gradient(size_t(2 * columns), 0.0f);
                    device::copy_async(output.data(), y, count * sizeof(T), device::CopyKind::DeviceToHost, stream);
                    device::copy_async(delta.data(), dx, count * sizeof(T), device::CopyKind::DeviceToHost, stream);
                    device::copy_async(statistics.data(), means, Index(statistics.size() * sizeof(float)),
                        device::CopyKind::DeviceToHost, stream);
                    device::copy_async(parameter_gradient.data(), gradients, Index(parameter_gradient.size() * sizeof(float)),
                        device::CopyKind::DeviceToHost, stream);
                    device::synchronize(stream);

                    // The statistics are checked against the exact ones, the
                    // inverse to 2e-5, which E[x^2] - mean^2 misses on the FP32
                    // far row. The outputs and the gradients are checked against
                    // their formulas from the stored statistics, which the
                    // backward reads too.
                    vector<double> expected_gamma(size_t(columns), 0.0), expected_beta(size_t(columns), 0.0);
                    vector<double> gamma_tolerance(size_t(columns), 0.0), beta_tolerance(size_t(columns), 0.0);
                    for (Index row = 0; row < rows; ++row)
                    {
                        SCOPED_TRACE("row " + to_string(row));
                        const auto value = [&](const vector<T>& values, int column)
                        {
                            return double(float(values[size_t(row * columns + column)]));
                        };

                        double exact_mean = 0.0, squared = 0.0;
                        for (int column = 0; column < columns; ++column)
                            exact_mean += rms ? 0.0 : value(input, column) / columns;
                        for (int column = 0; column < columns; ++column)
                            squared += pow(value(input, column) - exact_mean, 2) / columns;
                        const double exact_inverse = 1.0 / sqrt(squared + epsilon);

                        const double mean = rms ? 0.0 : statistics[size_t(row)];
                        const double inv = statistics[size_t(rows + row)];
                        if (!rms) EXPECT_NEAR(mean, exact_mean, float_error * abs(exact_mean));
                        EXPECT_NEAR(inv, exact_inverse, 2.0e-5 * exact_inverse);

                        double mean_d = 0.0, mean_d_xhat = 0.0, reduction = 0.0;
                        for (int column = 0; column < columns; ++column)
                        {
                            const double d = value(output_delta, column) * weights[size_t(column)];
                            const double xhat = (value(input, column) - mean) * inv;
                            mean_d += rms ? 0.0 : d / columns;
                            mean_d_xhat += d * xhat / columns;
                            reduction += (abs(d) + abs(d * xhat)) / columns;
                        }

                        for (int column = 0; column < columns; ++column)
                        {
                            const size_t index = size_t(row * columns + column);
                            const double g = weights[size_t(column)];
                            const double b = rms ? 0.0 : weights[size_t(columns + column)];
                            const double dy_value = value(output_delta, column);
                            const double xhat = (value(input, column) - mean) * inv;
                            const double d = dy_value * g;
                            const double expected_output = g * xhat + b;
                            const double expected_delta = (d - mean_d - xhat * mean_d_xhat) * inv;
                            EXPECT_NEAR(float(output[index]), expected_output,
                                        float_error * (abs(g * xhat) + abs(b)) + output_rounding * abs(expected_output));
                            EXPECT_NEAR(float(delta[index]), expected_delta,
                                        float_error * inv * (abs(d) + (1.0 + abs(xhat)) * reduction)
                                        + output_rounding * abs(expected_delta));
                            expected_gamma[size_t(column)] += dy_value * xhat;
                            expected_beta[size_t(column)] += dy_value;
                            gamma_tolerance[size_t(column)] += float_error * abs(dy_value) * (1.0 + abs(xhat));
                            beta_tolerance[size_t(column)] += float_error * abs(dy_value);
                        }
                    }
                    for (int column = 0; column < columns; ++column)
                    {
                        EXPECT_NEAR(parameter_gradient[size_t(column)], expected_gamma[size_t(column)],
                                    gamma_tolerance[size_t(column)]);
                        if (!rms) EXPECT_NEAR(parameter_gradient[size_t(columns + column)], expected_beta[size_t(column)],
                                              beta_tolerance[size_t(column)]);
                    }
                }
            }
        });
    }
}

// FP32 rows of 32 and 64 values and BF16 rows of 128 are narrower than the warp
// kernels take, and rows of 2048 are wider, so the block kernels run them, the
// widest with eight values a thread. The rows sit near 1e3, and near 2e3 with
// the residual, which here is the input itself: there E[x^2] - mean^2 in float
// loses variances of a few units. Every tenth row instead waves around zero
// with 1e3 in its first column, the value the kernel shifts the row by, which
// is then the row's one outlier. The CPU, which centres every row on its mean
// before squaring, is the reference for the statistics and the outputs. Both
// backwards run from the statistics the GPU stored, and 130 rows split the
// parameter gradients over several blocks that accumulate them.
TEST(NormalizationKernelsTest, CudaBlockKernelsMatchTheCpuOnRowsFarFromZero)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    const auto stream = device::get_compute_stream();
    constexpr Index far_rows = 130;

    struct Width { Type precision; Index columns; };

    for (const Width width : {Width{Type::FP32, 32}, Width{Type::FP32, 64}, Width{Type::BF16, 128},
                              Width{Type::FP32, 2048}, Width{Type::BF16, 2048}})
    {
        const Type precision = width.precision;
        const Index columns = width.columns;
        const Index count = far_rows * columns;
        if (precision == Type::BF16 && device::cuda_compute_capability() < 80) continue;
        SCOPED_TRACE(string(precision == Type::FP32 ? "FP32 " : "BF16 ") + to_string(columns));

        visit_type<Type::FP32, Type::BF16>(precision, [&]<typename T>()
        {
            // BF16 holds 1e3 in steps of 4, so its wave is 4 high, and twice
            // the input, in steps of 8, exactly.
            const float amplitude = precision == Type::BF16 ? 4.0f : 1.0f;
            vector<T> input(size_t(count), T(0.0f)), output_delta(size_t(count), T(0.0f));
            MatrixR host_input(far_rows, columns), host_delta(far_rows, columns);
            for (Index row = 0; row < far_rows; ++row)
                for (Index column = 0; column < columns; ++column)
                {
                    const size_t index = size_t(row * columns + column);
                    const float wave = amplitude * sin(0.37f * float(column) + 0.5f * float(row));
                    const bool outlier_row = row % 10 == 0;
                    input[index] = T(outlier_row ? (column == 0 ? 1.0e3f : wave) : 1.0e3f + wave);
                    output_delta[index] = T(cos(0.11f * float(column) + float(row)));
                    host_input(row, column) = float(input[index]);
                    host_delta(row, column) = float(output_delta[index]);
                }

            VectorR gamma(columns), beta(columns);
            for (Index column = 0; column < columns; ++column)
            {
                gamma(column) = 1.0f + 0.01f * float(column);
                beta(column) = 0.1f * cos(float(column));
            }

            Buffer x_buffer(Device::CUDA), dy_buffer(Device::CUDA), sum_buffer(Device::CUDA), y_buffer(Device::CUDA);
            Buffer dx_buffer(Device::CUDA), parameters_buffer(Device::CUDA), statistics_buffer(Device::CUDA);
            Buffer gradients_buffer(Device::CUDA);
            T* x = x_buffer.ensure<T>(count);
            T* dy = dy_buffer.ensure<T>(count);
            T* sum = sum_buffer.ensure<T>(count);
            T* y = y_buffer.ensure<T>(count);
            T* dx = dx_buffer.ensure<T>(count);
            float* parameters = parameters_buffer.ensure<float>(2 * columns);
            float* statistics = statistics_buffer.ensure<float>(2 * far_rows);
            float* gradients = gradients_buffer.ensure<float>(2 * columns);
            const Index bytes = count * Index(sizeof(T));
            const Index vector_bytes = columns * Index(sizeof(float));
            device::copy_async(x, input.data(), bytes, device::CopyKind::HostToDevice, stream);
            device::copy_async(dy, output_delta.data(), bytes, device::CopyKind::HostToDevice, stream);
            device::copy_async(parameters, gamma.data(), vector_bytes, device::CopyKind::HostToDevice, stream);
            device::copy_async(parameters + columns, beta.data(), vector_bytes, device::CopyKind::HostToDevice, stream);

            const Shape matrix{far_rows, columns};
            const auto on_gpu = [](void* data, const Shape& shape, Type type)
            {
                return TensorView(data, shape, type, Device::CUDA);
            };
            const TensorView gpu_input = on_gpu(x, matrix, precision);
            const TensorView gpu_sum = on_gpu(sum, matrix, precision);
            const TensorView gpu_gamma = on_gpu(parameters, {columns}, Type::FP32);
            const TensorView gpu_means = on_gpu(statistics, {far_rows}, Type::FP32);
            const TensorView gpu_inverse = on_gpu(statistics + far_rows, {far_rows}, Type::FP32);

            for (const bool residual : {false, true})
            {
                SCOPED_TRACE(residual ? "residual" : "no residual");

                VectorR cpu_means(far_rows), cpu_inverse(far_rows);
                MatrixR cpu_sum(far_rows, columns), cpu_output(far_rows, columns);
                normalization_forward(matrix_view(host_input), residual ? matrix_view(host_input) : TensorView{},
                                      vector_view(gamma), vector_view(beta), vector_view(cpu_means),
                                      vector_view(cpu_inverse), residual ? matrix_view(cpu_sum) : TensorView{},
                                      matrix_view(cpu_output), epsilon, NormalizationMethod::LayerNorm);

                normalization_forward(gpu_input, residual ? gpu_input : TensorView{}, gpu_gamma,
                                      on_gpu(parameters + columns, {columns}, Type::FP32), gpu_means, gpu_inverse,
                                      residual ? gpu_sum : TensorView{}, on_gpu(y, matrix, precision),
                                      epsilon, NormalizationMethod::LayerNorm);
                normalization_backward(on_gpu(dy, matrix, precision), residual ? gpu_sum : gpu_input,
                                       gpu_means, gpu_inverse, gpu_gamma, on_gpu(gradients, {columns}, Type::FP32),
                                       on_gpu(gradients + columns, {columns}, Type::FP32),
                                       on_gpu(dx, matrix, precision), {}, NormalizationMethod::LayerNorm);

                vector<T> output(size_t(count), T(0.0f)), delta(size_t(count), T(0.0f)), sums(size_t(count), T(0.0f));
                VectorR stored(2 * far_rows), gpu_gradients(2 * columns);
                device::copy_async(output.data(), y, bytes, device::CopyKind::DeviceToHost, stream);
                device::copy_async(delta.data(), dx, bytes, device::CopyKind::DeviceToHost, stream);
                if (residual) device::copy_async(sums.data(), sum, bytes, device::CopyKind::DeviceToHost, stream);
                device::copy_async(stored.data(), statistics, 2 * far_rows * Index(sizeof(float)),
                                   device::CopyKind::DeviceToHost, stream);
                device::copy_async(gpu_gradients.data(), gradients, 2 * vector_bytes,
                                   device::CopyKind::DeviceToHost, stream);
                device::synchronize(stream);

                MatrixR& rows_normalized = residual ? cpu_sum : host_input;
                VectorR stored_means = stored.head(far_rows), stored_inverse = stored.tail(far_rows);
                MatrixR cpu_delta(far_rows, columns);
                VectorR cpu_gamma_gradient(columns), cpu_beta_gradient(columns);
                normalization_backward(matrix_view(host_delta), matrix_view(rows_normalized),
                                       vector_view(stored_means), vector_view(stored_inverse), vector_view(gamma),
                                       vector_view(cpu_gamma_gradient), vector_view(cpu_beta_gradient),
                                       matrix_view(cpu_delta), {}, NormalizationMethod::LayerNorm);

                // The GPU centres each row on its own mean, which may differ
                // from the CPU's by the mean tolerance. BF16 rounds each output
                // to 8 significant bits and is allowed twice that.
                const double rounding = precision == Type::BF16 ? 1.0 / 128 : 0.0;
                VectorR gamma_tolerance = VectorR::Zero(columns), beta_tolerance = VectorR::Zero(columns);
                for (Index row = 0; row < far_rows; ++row)
                {
                    SCOPED_TRACE("row " + to_string(row));
                    const double mean = cpu_means(row), inverse = cpu_inverse(row);

                    // The GPU shifts each row by its first value: its mean
                    // rounds at that value's size as well, and its inverse
                    // gains a relative error of about five float roundings,
                    // 3e-7, for each unit of (first - mean)^2 / variance.
                    const double first = rows_normalized(row, 0);
                    const double first_z2 = pow((first - mean) * inverse, 2);
                    const double mean_tolerance = 2.0e-6 * (abs(mean) + abs(first - mean));
                    const double inverse_error = 2.0e-5 + 3.0e-7 * first_z2;
                    EXPECT_NEAR(stored_means(row), mean, mean_tolerance);
                    EXPECT_NEAR(stored_inverse(row), inverse, inverse_error * inverse);

                    double reduction = 0.0;
                    for (Index column = 0; column < columns; ++column)
                    {
                        const double d = host_delta(row, column) * gamma(column);
                        const double x_hat = (rows_normalized(row, column) - stored_means(row)) * stored_inverse(row);
                        reduction += (abs(d) + abs(d * x_hat)) / double(columns);
                    }

                    for (Index column = 0; column < columns; ++column)
                    {
                        const size_t index = size_t(row * columns + column);
                        const double g = gamma(column);
                        const double x_hat = (rows_normalized(row, column) - mean) * inverse;
                        const double stored_x_hat = (rows_normalized(row, column) - stored_means(row)) * stored_inverse(row);
                        const double d = host_delta(row, column) * g;
                        if (residual) EXPECT_EQ(float(sums[index]), cpu_sum(row, column));
                        EXPECT_NEAR(float(output[index]), cpu_output(row, column),
                                    abs(g) * (inverse * mean_tolerance + inverse_error * abs(x_hat)) + 2.0e-6 * abs(beta(column))
                                    + rounding * abs(cpu_output(row, column)));
                        EXPECT_NEAR(float(delta[index]), cpu_delta(row, column),
                                    2.0e-6 * stored_inverse(row) * (abs(d) + (1.0 + abs(stored_x_hat)) * reduction)
                                    + rounding * abs(cpu_delta(row, column)));
                        gamma_tolerance(column) += 2.0e-6 * abs(host_delta(row, column)) * (1.0 + abs(stored_x_hat));
                        beta_tolerance(column) += 2.0e-6 * abs(host_delta(row, column));
                    }
                }
                for (Index column = 0; column < columns; ++column)
                {
                    EXPECT_NEAR(gpu_gradients(column), cpu_gamma_gradient(column), gamma_tolerance(column));
                    EXPECT_NEAR(gpu_gradients(columns + column), cpu_beta_gradient(column), beta_tolerance(column));
                }
            }
        });
    }
}
#endif
