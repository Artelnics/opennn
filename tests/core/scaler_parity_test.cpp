// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"
#include "tests/common/device_test_helpers.h"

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
    vector<float> input;
    vector<Descriptives> descriptives;
    vector<ScalerMethod> scalers;

    ScalerInputs(const vector<Feature>& columns = features_under_test, const vector<float>& values = row_values)
        : rows(Index(values.size())), features(Index(columns.size()))
    {
        input.resize(size_t(rows * features));
        for (Index r = 0; r < rows; ++r)
            for (Index f = 0; f < features; ++f)
                input[size_t(r * features + f)] = values[size_t(r)];

        for (const Feature& feature : columns)
        {
            descriptives.emplace_back(feature.minimum, feature.maximum, feature.mean, feature.standard_deviation);
            scalers.push_back(feature.scaler);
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

// The features of `in` in a Scaling or Unscaling layer linked to `device`.
unique_ptr<Scaling> make_layer(const ScalerInputs& in, bool inverse, float min_range, float max_range, Device device)
{
    auto layer = make_unique<Scaling>(inverse ? Scaling::Direction::Inverse : Scaling::Direction::Direct,
                                      Shape{in.features});
    layer->set_feature_scaling({in.descriptives, in.scalers, min_range, max_range});
    layer->link_states(nullptr, device);
    return layer;
}

// Runs the layer on the host and returns the result.
vector<float> run_on_cpu(const ScalerInputs& in, bool inverse, float min_range, float max_range)
{
    const unique_ptr<Scaling> layer = make_layer(in, inverse, min_range, max_range, Device::CPU);

    AlignedFloats input_data(in.input);
    AlignedFloats output_data(in.input.size());

    const Shape matrix_shape{in.rows, in.features};
    TensorView output_view(output_data.data(), matrix_shape);
    layer->apply(TensorView(input_data.data(), matrix_shape), output_view);

    return output_data.to_vector(in.input.size());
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
    const float large = 8388608.0f;
    // About 7e-9, with its multiples exact in BF16 inputs.
    const float tiny = ldexp(1.0f, -27);
    vector<ScalingCase> cases = {
        {{"identity", None, 0, 0, 0, 0}, -2, -2, -2},
        {{"minmax", MinimumMaximum, 2, 10, 6, 3}, 4, -0.5f, 10},
        {{"centered", MeanStandardDeviation, 0, 0, large - 1, 3}, large, 1.0f / 3, (large - 1) + large * 3},
        {{"near_minimum", MinimumMaximum, large - 1, large + 8, 0, 1}, large,
         -2.0f + 6.0f / 9, (large + 2.0f) / 6 * 9 + (large - 1)},
        {{"deviation", StandardDeviation, 0, 0, 7, 4}, 2, 0.5f, 8},
        {{"negative_log", Logarithm, 0, 0, 0, 0}, -1, log(EPSILON), exp(-1.0f)},
        {{"zero_log", Logarithm, 0, 0, 0, 0}, 0, log(EPSILON), 1},
        {{"image", ImageMinMax, 0, 0, 0, 0}, 255, 1, 65025},
        // Varying features of magnitude 1e-8 keep their spread.
        {{"tiny_minmax", MinimumMaximum, tiny, 3 * tiny, 0, 0}, 2 * tiny,
         1, (2 * tiny + 2) / 6 * (2 * tiny) + tiny},
        {{"tiny_meanstd", MeanStandardDeviation, 0, 0, 2 * tiny, tiny}, 3 * tiny,
         1, 3 * tiny * tiny + 2 * tiny},
    };

    // A spread counts as constant up to EPSILON times the feature's magnitude: a minimum of 1
    // allows one step of 1's float spacing, and a mean of 7 a deviation of 7 * EPSILON.
    const float one_step = nextafter(1.0f, 2.0f);
    for (const float maximum : {1.0f, one_step, nextafter(one_step, 2.0f), 1.0f + 1e-6f})
    {
        const bool flat = maximum <= one_step;
        cases.push_back({{"minmax_relative", MinimumMaximum, 1, maximum, 0, 0}, 1,
                         flat ? 0.0f : -2.0f, flat ? 1.0f : 3.0f / 6 * (maximum - 1) + 1});
    }
    for (const float spread : {0.0f, 7 * EPSILON, nextafter(7 * EPSILON, 1.0f)})
    {
        const bool flat = spread <= 7 * EPSILON;
        cases.push_back({{"meanstd_relative", MeanStandardDeviation, 0, 0, 7, spread}, large,
                         flat ? 0.0f : (large - 7) / spread, flat ? 7.0f : large * spread + 7});
        cases.push_back({{"std_relative", StandardDeviation, 0, 0, 7, spread}, large,
                         flat ? 0.0f : large / spread, flat ? 7.0f : large * spread});
    }

    // Around zero the magnitude is no bound and the threshold is FLT_MIN.
    const float floor = numeric_limits<float>::min();
    for (const float spread : {0.0f, floor, nextafter(floor, 1.0f), 1e-8f})
    {
        const bool flat = spread <= floor;
        cases.push_back({{"std_floor", StandardDeviation, 0, 0, 0, spread}, 2,
                         flat ? 0.0f : 2 / spread, flat ? 0.0f : 2 * spread});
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

using opennn_test::DeviceBlock;

template<typename TIn = float, typename TOut = TIn>
vector<float> run_on_gpu(const ScalerInputs& in, bool inverse, float min_range, float max_range)
{
    constexpr Type input_precision = std::is_same_v<TIn, float> ? Type::FP32 : Type::BF16;
    constexpr Type output_precision = std::is_same_v<TOut, float> ? Type::FP32 : Type::BF16;
    const unique_ptr<Scaling> layer = make_layer(in, inverse, min_range, max_range, Device::CUDA);
    const DeviceBlock input(in.input, input_precision);
    const DeviceBlock output(Index(in.input.size()), output_precision, numeric_limits<float>::quiet_NaN());

    const Shape matrix_shape{in.rows, in.features};
    TensorView output_view = output.view(matrix_shape);
    layer->apply(input.view(matrix_shape), output_view);

    return output.download();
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

// A reshape refreshes the device copy of the configuration at once, not at the next link.
TEST(ScalerParity, ReshapedLayerScalesEveryFeatureOnGpu)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";

    Scaling layer(Shape{2}, ScalerMethod::ImageMinMax);
    layer.link_states(nullptr, Device::CUDA);
    layer.set_input_shape({3});

    const DeviceBlock input(vector<float>{255.0f, 510.0f, 765.0f});
    const DeviceBlock output(3, Type::FP32, numeric_limits<float>::quiet_NaN());
    TensorView output_view = output.view({1, 3});
    layer.apply(input.view({1, 3}), output_view);

    EXPECT_EQ(output.download(), (vector<float>{255.0f, 510.0f, 765.0f}));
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

            const bool minmax = feature.scaler == ScalerMethod::MinimumMaximum;
            const float spread = minmax ? feature.maximum - feature.minimum : feature.standard_deviation;
            const float magnitude = minmax ? max(abs(feature.minimum), abs(feature.maximum)) : abs(feature.mean);
            const bool has_spread = spread > max(EPSILON * magnitude, numeric_limits<float>::min());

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
        const auto cpu = run_on_cpu(inputs, inverse, -2, 4);
        const auto fp32 = run_on_gpu(inputs, inverse, -2, 4);
        const auto bf16 = run_on_gpu<Eigen::bfloat16>(inputs, inverse, -2, 4);
        // The pair a BF16 network's Unscaling runs; the inputs are exact in BF16.
        const auto widened = run_on_gpu<Eigen::bfloat16, float>(inputs, inverse, -2, 4);
        for (size_t i = 0; i < cases.size(); ++i)
        {
            SCOPED_TRACE(cases[i].feature.name);
            const float expected = inverse ? cases[i].unscaled : cases[i].scaled;
            EXPECT_FLOAT_EQ(fp32[i], expected);
            EXPECT_FLOAT_EQ(bf16[i], float(Eigen::bfloat16(expected)));
            EXPECT_EQ(widened[i], fp32[i]);
            // The host pass runs the kernels' operations, but the host compiler may fuse the
            // multiply-add the kernel rounds in two steps (GCC with -march=native does), so
            // the last bits can differ. Logarithms differ in the last bits on their own.
            if (cases[i].feature.scaler != ScalerMethod::Logarithm)
                EXPECT_FLOAT_EQ(cpu[i], fp32[i]);
        }
    }
}
#endif
