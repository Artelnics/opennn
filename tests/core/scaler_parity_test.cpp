// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"

#include "opennn/core/tensor_types.h"
#include "opennn/core/tensor_operations.h"
#include "opennn/core/device_backend.h"
#include "opennn/core/variable.h"
#include "opennn/network/layers/scaling_layer.h"

using namespace opennn;

namespace
{

// One feature per interesting case. Healthy and degenerate variants of each
// scaler sit side by side so a guard that fires on only one path shows up as a
// single mismatched column rather than a whole-tensor difference.
struct Feature
{
    const char* name;
    ScalerMethod scaler;
    float minimum, maximum, mean, standard_deviation;
};

const vector<Feature> features_under_test = {
    {"none",              ScalerMethod::None,                 -3.0f,  4.0f,  0.5f, 1.5f},
    {"minmax",            ScalerMethod::MinimumMaximum,       -2.0f,  6.0f,  1.0f, 2.0f},
    {"minmax_flat",       ScalerMethod::MinimumMaximum,        3.0f,  3.0f,  3.0f, 0.0f},
    {"minmax_negative",   ScalerMethod::MinimumMaximum,      -10.0f, -4.0f, -7.0f, 1.5f},
    {"meanstd",           ScalerMethod::MeanStandardDeviation, 0.0f,  9.0f,  1.0f, 2.0f},
    {"meanstd_flat",      ScalerMethod::MeanStandardDeviation, 5.0f,  5.0f,  5.0f, 0.0f},
    {"std",               ScalerMethod::StandardDeviation,    -4.0f,  4.0f,  0.0f, 2.0f},
    {"std_flat",          ScalerMethod::StandardDeviation,     7.0f,  7.0f,  7.0f, 0.0f},
    {"logarithm",         ScalerMethod::Logarithm,             0.1f,  8.0f,  2.0f, 1.0f},
    {"image",             ScalerMethod::ImageMinMax,           0.0f,255.0f,128.0f,60.0f},
};

// Deliberately spans the awkward inputs: zero, negatives, and a value below the
// Logarithm clamp.
const vector<float> row_values = {0.0f, 1.0f, -1.0f, 2.5f, -7.0f, 255.0f, 1e-9f, 100.0f};

struct ScalerInputs
{
    Index rows = 0, features = 0;
    vector<float> input, minimums, maximums, means, standard_deviations, scalers;

    ScalerInputs(const vector<Feature>& columns = features_under_test, const vector<float>& values = row_values)
        : rows(Index(values.size())), features(Index(columns.size()))
    {
        input.resize(size_t(rows * features));
        for (Index r = 0; r < rows; ++r)
            for (Index f = 0; f < features; ++f)
                input[size_t(r * features + f)] = values[size_t(r)];

        for (const Feature& feature : columns)
        {
            minimums.push_back(feature.minimum);
            maximums.push_back(feature.maximum);
            means.push_back(feature.mean);
            standard_deviations.push_back(feature.standard_deviation);
            scalers.push_back(float(int(feature.scaler)));
        }
    }
};

// A TensorView promises its data is ALIGN_BYTES-aligned - the accessors build
// Eigen maps with AlignedMax, and Eigen then emits aligned vector loads and
// stores. std::vector does not promise that much, so host storage for a view
// goes through Buffer, which allocates the alignment the views assume.
struct AlignedFloats
{
    explicit AlignedFloats(const vector<float>& values)
    {
        buffer.resize_bytes(Index(values.size() * sizeof(float)), Device::CPU);
        copy(values.begin(), values.end(), buffer.as<float>());
    }

    explicit AlignedFloats(size_t count)
    {
        buffer.resize_bytes(Index(count * sizeof(float)), Device::CPU);
        buffer.setZero();
    }

    float* data() { return buffer.as<float>(); }

    vector<float> to_vector(size_t count) const
    {
        return vector<float>(buffer.as<float>(), buffer.as<float>() + count);
    }

    Buffer buffer;
};

// Runs scale() or unscale() on the host and returns the result.
vector<float> run_on_cpu(const ScalerInputs& in, bool inverse, float min_range, float max_range)
{
    ScalerInputs data = in;

    AlignedFloats input_data(data.input);
    AlignedFloats minimums_data(data.minimums);
    AlignedFloats maximums_data(data.maximums);
    AlignedFloats means_data(data.means);
    AlignedFloats deviations_data(data.standard_deviations);
    AlignedFloats scalers_data(data.scalers);
    AlignedFloats output_data(data.input.size());

    const Shape matrix_shape{data.rows, data.features};
    const Shape vector_shape{data.features};

    const TensorView input_view(input_data.data(), matrix_shape);
    const TensorView minimums_view(minimums_data.data(), vector_shape);
    const TensorView maximums_view(maximums_data.data(), vector_shape);
    const TensorView means_view(means_data.data(), vector_shape);
    const TensorView deviations_view(deviations_data.data(), vector_shape);
    const TensorView scalers_view(scalers_data.data(), vector_shape);
    TensorView output_view(output_data.data(), matrix_shape);

    if (inverse)
        unscale(input_view, minimums_view, maximums_view, means_view, deviations_view,
                scalers_view, min_range, max_range, output_view);
    else
        scale(input_view, minimums_view, maximums_view, means_view, deviations_view,
              scalers_view, min_range, max_range, output_view);

    return output_data.to_vector(data.input.size());
}

// These expected values are independent of the production coefficient helpers.
struct ScalingCase
{
    Feature feature;
    float input, scaled, unscaled;
};

vector<ScalingCase> boundary_cases()
{
    using enum ScalerMethod;
    const float below = nextafter(EPSILON, 0.0f);
    const float above = nextafter(EPSILON, 1.0f);
    const float large = 8388608.0f;
    vector<ScalingCase> cases = {
        {{"identity", None, 0, 0, 0, 0}, -2, -2, -2},
        {{"minmax", MinimumMaximum, 2, 10, 6, 3}, 4, -0.5f, 10},
        {{"centered", MeanStandardDeviation, 0, 0, large - 1, 3}, large, 1.0f / 3, (large - 1) + large * 3},
        {{"near_minimum", MinimumMaximum, large - 1, large + 8, 0, 1}, large,
         -2.0f + 6.0f / 9, (large + 2.0f) / 6 * 9 + (large - 1)},
        {{"deviation", StandardDeviation, 0, 0, 7, 4}, 2, 0.5f, 8},
        {{"negative_log", Logarithm, 0, 0, 0, 0}, -1, log(EPSILON), exp(-1.0f)},
        {{"zero_log", Logarithm, 0, 0, 0, 0}, 0, log(EPSILON), 1},
        {{"image", ImageMinMax, 0, 0, 0, 0}, 255, 1, 65025}
    };
    for (const float spread : {0.0f, below, EPSILON, above})
    {
        cases.push_back({{"minmax_threshold", MinimumMaximum, 0, spread, 0, 0}, EPSILON,
                         spread < EPSILON ? 0.0f : EPSILON / spread * 6 - 2,
                         spread < EPSILON ? 0.0f : (EPSILON + 2) / 6 * spread});
        cases.push_back({{"meanstd_threshold", MeanStandardDeviation, 0, 0, 7, spread}, large,
                         spread <= EPSILON ? 0.0f : (large - 7) / spread,
                         spread <= EPSILON ? 7.0f : large * spread + 7});
        cases.push_back({{"std_threshold", StandardDeviation, 0, 0, 7, spread}, large,
                         spread <= EPSILON ? 0.0f : large / spread,
                         spread <= EPSILON ? 7.0f : large * spread});
    }
    return cases;
}

ScalerInputs mixed_inputs(const vector<ScalingCase>& cases)
{
    vector<Feature> columns;
    for (const auto& c : cases) columns.push_back(c.feature);
    ScalerInputs inputs(columns, {0.0f});
    for (size_t i = 0; i < cases.size(); ++i) inputs.input[i] = cases[i].input;
    return inputs;
}

#ifdef OPENNN_HAS_CUDA

// Owns one device allocation for the lifetime of a test body.
struct DeviceArray
{
    float* data = nullptr;
    Index bytes = 0;

    template<typename T>
    explicit DeviceArray(const vector<T>& host)
        : bytes(Index(host.size() * sizeof(T)))
    {
        data = static_cast<float*>(device::allocate(Device::CUDA, bytes));
        device::copy_async(data, host.data(), bytes, device::CopyKind::HostToDevice);
    }

    explicit DeviceArray(Index float_count)
        : bytes(float_count * Index(sizeof(float)))
    {
        data = static_cast<float*>(device::allocate(Device::CUDA, bytes));
    }

    template<typename T>
    vector<float> to_host(size_t count) const
    {
        vector<T> host(count);
        device::synchronize();
        device::copy_async(host.data(), data, Index(count * sizeof(T)), device::CopyKind::DeviceToHost);
        device::synchronize();
        return vector<float>(host.begin(), host.end());
    }

    ~DeviceArray() { device::deallocate(Device::CUDA, data, bytes); }

    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
};

template<typename T = float>
vector<float> run_on_gpu(const ScalerInputs& in, bool inverse, float min_range, float max_range)
{
    const vector<T> values(in.input.begin(), in.input.end());
    DeviceArray input(values);
    constexpr Type precision = std::is_same_v<T, float> ? Type::FP32 : Type::BF16;
    DeviceArray minimums(in.minimums);
    DeviceArray maximums(in.maximums);
    DeviceArray means(in.means);
    DeviceArray deviations(in.standard_deviations);
    DeviceArray scalers(in.scalers);
    DeviceArray output(Index(in.input.size()));

    const Shape matrix_shape{in.rows, in.features};
    const Shape vector_shape{in.features};

    const TensorView input_view(input.data, matrix_shape, precision, Device::CUDA);
    const TensorView minimums_view(minimums.data, vector_shape, Type::FP32, Device::CUDA);
    const TensorView maximums_view(maximums.data, vector_shape, Type::FP32, Device::CUDA);
    const TensorView means_view(means.data, vector_shape, Type::FP32, Device::CUDA);
    const TensorView deviations_view(deviations.data, vector_shape, Type::FP32, Device::CUDA);
    const TensorView scalers_view(scalers.data, vector_shape, Type::FP32, Device::CUDA);
    TensorView output_view(output.data, matrix_shape, precision, Device::CUDA);

    if (inverse)
        unscale(input_view, minimums_view, maximums_view, means_view, deviations_view,
                scalers_view, min_range, max_range, output_view);
    else
        scale(input_view, minimums_view, maximums_view, means_view, deviations_view,
              scalers_view, min_range, max_range, output_view);

    return output.to_host<T>(values.size());
}

// Reports the first mismatch by feature name, so a failure says which scaler
// and which direction rather than just which flat index.
void expect_paths_agree(bool inverse, float min_range, float max_range)
{
    const ScalerInputs in;
    const vector<float> host = run_on_cpu(in, inverse, min_range, max_range);
    const vector<float> device_result = run_on_gpu(in, inverse, min_range, max_range);

    ASSERT_EQ(host.size(), device_result.size());

    for (Index r = 0; r < in.rows; ++r)
        for (Index f = 0; f < in.features; ++f)
        {
            const size_t i = size_t(r * in.features + f);
            EXPECT_NEAR(host[i], device_result[i], 1e-5f)
                << (inverse ? "unscale" : "scale") << " diverges on feature '"
                << features_under_test[size_t(f)].name << "' for input "
                << row_values[size_t(r)];
        }
}

#endif

}

#ifdef OPENNN_HAS_CUDA

TEST(ScalerParity, ScaleMatchesBetweenCpuAndGpu)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";

    expect_paths_agree(false, -1.0f, 1.0f);
}

TEST(ScalerParity, UnscaleMatchesBetweenCpuAndGpu)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";

    expect_paths_agree(true, -1.0f, 1.0f);
}

// The scalers are also used with an asymmetric target range, which changes
// which side of the guards the arithmetic lands on.
TEST(ScalerParity, MatchesBetweenCpuAndGpuOnAsymmetricRange)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";

    expect_paths_agree(false, 0.0f, 1.0f);
    expect_paths_agree(true, 0.0f, 1.0f);
}

#endif

// Runs in every build: a round trip through scale then unscale must return the
// original values for the features that carry enough information to invert.
TEST(ScalerParity, CpuRoundTripRecoversInvertibleFeatures)
{
    const ScalerInputs in;
    const vector<float> scaled = run_on_cpu(in, false, -1.0f, 1.0f);

    ScalerInputs round_trip = in;
    round_trip.input = scaled;
    const vector<float> recovered = run_on_cpu(round_trip, true, -1.0f, 1.0f);

    for (Index r = 0; r < in.rows; ++r)
        for (Index f = 0; f < in.features; ++f)
        {
            const Feature& feature = features_under_test[size_t(f)];

            // Logarithm clamps at EPSILON, so inputs at or below it are lost.
            if (feature.scaler == ScalerMethod::Logarithm && row_values[size_t(r)] <= EPSILON)
                continue;

            const bool has_spread = feature.scaler == ScalerMethod::MinimumMaximum
                ? feature.maximum - feature.minimum >= EPSILON
                : feature.standard_deviation >= EPSILON;

            // A feature with no spread held exactly one value, so that value -
            // not the input - is what a round trip must produce.
            const bool degenerate = !has_spread
                && (feature.scaler == ScalerMethod::MinimumMaximum
                    || feature.scaler == ScalerMethod::MeanStandardDeviation
                    || feature.scaler == ScalerMethod::StandardDeviation);

            const float original = row_values[size_t(r)];
            const float expected = degenerate
                ? (feature.scaler == ScalerMethod::MinimumMaximum ? feature.minimum : feature.mean)
                : original;

            const size_t i = size_t(r * in.features + f);
            EXPECT_NEAR(expected, recovered[i], 1e-3f * max(1.0f, abs(expected)))
                << "round trip lost feature '" << feature.name << "'";
        }
}


TEST(ScalerParity, MixedBoundaryCasesMatchScalarAndCpu)
{
    const auto cases = boundary_cases();
    const auto inputs = mixed_inputs(cases);
    const auto scaled = run_on_cpu(inputs, false, -2, 4);
    const auto unscaled = run_on_cpu(inputs, true, -2, 4);
    for (size_t i = 0; i < cases.size(); ++i)
    {
        const auto& c = cases[i];
        const auto& f = c.feature;
        SCOPED_TRACE(f.name);
        EXPECT_FLOAT_EQ(scaled[i], c.scaled);
        EXPECT_FLOAT_EQ(unscaled[i], c.unscaled);
        EXPECT_FLOAT_EQ(scale_value(f.scaler, {f.minimum, f.maximum, f.mean, f.standard_deviation},
                                    c.input, -2, 4), c.scaled);
    }
}

#ifdef OPENNN_HAS_CUDA
TEST(ScalerParity, MixedBoundaryCasesMatchCudaFp32AndBf16)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    const auto cases = boundary_cases();
    const auto inputs = mixed_inputs(cases);
    for (bool inverse : {false, true})
    {
        const auto fp32 = run_on_gpu(inputs, inverse, -2, 4);
        const auto bf16 = run_on_gpu<Eigen::bfloat16>(inputs, inverse, -2, 4);
        for (size_t i = 0; i < cases.size(); ++i)
        {
            SCOPED_TRACE(cases[i].feature.name);
            const float expected = inverse ? cases[i].unscaled : cases[i].scaled;
            EXPECT_FLOAT_EQ(fp32[i], expected);
            EXPECT_FLOAT_EQ(bf16[i], float(Eigen::bfloat16(expected)));
        }
    }
}
#endif
