// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

// Every kernel choice a selector makes is one debug line in the format that
// device::log_kernel_choice writes and the benchmark kit parses:
//
//   kernel choice: <site> | <problem> | <winner>
//   kernel choice: <site> | <problem> | <winner> | <ms0> <ms1> ... <msN> ms
//
// A tall fp32 linear layer makes several at its first call: whether to chunk
// its rows, the TF32 tiles against cuBLASLt for each row count, the cuBLASLt
// tuning of each new plan. A bf16 layer with a narrow contraction times the
// narrow-K tiles. Each is written once per key and process, and the narrow-K
// tiles are measured for a bounded number of shapes, so each test runs its
// layer in a child process of its own, where nothing was chosen yet.

#include "tests/common/pch.h"
#include "tests/common/device_test_helpers.h"

#include "opennn/core/device_backend.h"
#include "opennn/core/log.h"
#include "opennn/core/tensor_operations.h"
#include "opennn/core/tensor_types.h"
#include "opennn/core/cuda/cutlass_linear.cuh"
#include "opennn/network/layers/batch_norm.h"

#include <cstdlib>
#include <format>
#include <regex>

using namespace opennn;

#ifdef OPENNN_HAS_CUDA

using opennn_test::DeviceBlock;

namespace
{

class KernelChoiceTraceTest : public ::testing::Test
{
protected:
    void SetUp() override
    {
        previous_level = logging::level();
        logging::set_level(logging::Level::Debug);
        logging::set_sink([this](logging::Level, std::string_view text)
        {
            if (text.starts_with("kernel choice: ")) lines.emplace_back(text);
        });
    }

    void TearDown() override
    {
        logging::set_sink({});
        logging::set_level(previous_level);
    }

    vector<string> lines;
    logging::Level previous_level = logging::Level::Info;
};

}

// Runs `body` in a child process. The child's verdict is its exit code; on a
// failure it writes the lines it saw to stderr, which the parent's message
// shows.
template<typename Body>
static void in_fresh_process(const vector<string>& lines, Body&& body)
{
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT({
        body();
        const bool failed = ::testing::Test::HasFailure();
        if (failed) for (const string& line : lines) std::cerr << line;
        std::exit(failed ? EXIT_FAILURE : EXIT_SUCCESS);
    }, ::testing::ExitedWithCode(EXIT_SUCCESS), "");
}

// The site, the problem, the winner and, when there are times, the times.
static vector<string> trace_fields(const string& line)
{
    string_view rest(line);
    rest.remove_prefix(string_view("kernel choice: ").size());
    rest.remove_suffix(1);

    vector<string> fields;
    for (size_t bar = rest.find(" | "); bar != string_view::npos; bar = rest.find(" | "))
    {
        fields.emplace_back(rest.substr(0, bar));
        rest.remove_prefix(bar + 3);
    }
    fields.emplace_back(rest);
    return fields;
}

// Every line in the format, its winner a name rather than a bare index, and
// the lines of `site` for `problem`.
static vector<vector<string>> traces_of(const vector<string>& lines, const string& site, const string& problem)
{
    const std::regex line_format(R"(kernel choice: [^|]+ \| [^|]+ \| [^|]+( \| (([0-9.e+-]+|inf) )+ms)?\n)");
    const std::regex bare_index(R"(\s*[0-9]+\s*)");

    vector<vector<string>> found;
    for (const string& line : lines)
    {
        EXPECT_TRUE(std::regex_match(line, line_format)) << line;
        const vector<string> fields = trace_fields(line);
        if (fields.size() < 3) continue;
        EXPECT_FALSE(std::regex_match(fields[2], bare_index)) << line;
        if (fields[0] == site && fields[1] == problem) found.push_back(fields);
    }
    return found;
}

// How many times the last field holds, "<ms0> ... <msN> ms".
static size_t time_count(const string& times)
{
    return size_t(std::ranges::count(times, ' '));
}

TEST_F(KernelChoiceTraceTest, TallFp32LayerTracesItsRowChunking)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    if (!device::variant_timing_allowed()) GTEST_SKIP() << "Nothing is timed now.";

    in_fresh_process(lines, [&]
    {
        // Past one 16,384-row chunk.
        constexpr Index rows = 16384 + 8;
        constexpr Index inputs = 64;
        constexpr Index outputs = 36;

        const DeviceBlock input(rows * inputs, Type::FP32, 0.25f);
        const DeviceBlock weights(inputs * outputs, Type::FP32, 0.125f);
        const DeviceBlock bias(outputs, Type::FP32, 0.5f);
        const DeviceBlock output(rows * outputs, Type::FP32, 0.0f);
        TensorView output_view = output.view({rows, outputs});

        linear_forward(input.view({rows, inputs}), weights.view({inputs, outputs}), bias.view({outputs}),
                       output_view, LinearEpilogue::Bias);
        device::synchronize();

        const vector<vector<string>> chunking = traces_of(
            lines, "row chunking", format("rows={} inputs={} outputs={} fp32 bias", rows, inputs, outputs));
        ASSERT_EQ(chunking.size(), 1u);

        // The chunked product's time and the whole one's, or no times when the
        // library refused the whole product and chunking is all there is.
        const vector<string>& fields = chunking[0];
        if (fields.size() == 3)
            EXPECT_EQ(fields[2], "16384-row chunks");
        else
        {
            ASSERT_EQ(fields.size(), 4u);
            EXPECT_TRUE(fields[2] == "16384-row chunks" || fields[2] == "whole product") << fields[2];
            EXPECT_EQ(time_count(fields[3]), 2u) << fields[3];
        }
    });
}

TEST_F(KernelChoiceTraceTest, NarrowBf16LayerTracesItsTiles)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    if (device::cuda_compute_capability() < 80) GTEST_SKIP() << "bf16 needs compute capability 8.0.";
    if (cutlass_linear_variant_count() == 0) GTEST_SKIP() << "No CUTLASS tiles in this build.";
    if (!device::variant_timing_allowed()) GTEST_SKIP() << "Nothing is timed now.";

    in_fresh_process(lines, [&]
    {
        // 28 inputs reach the narrow-K tiles, and 72 outputs keep the small-K kernel out.
        constexpr Index rows = 520;
        constexpr Index inputs = 28;
        constexpr Index outputs = 72;

        const DeviceBlock input(rows * inputs, Type::BF16, 0.25f);
        const DeviceBlock weights(inputs * outputs, Type::BF16, 0.125f);
        const DeviceBlock bias(outputs, Type::BF16, 0.5f);
        const DeviceBlock output(rows * outputs, Type::BF16, 0.0f);
        TensorView output_view = output.view({rows, outputs});

        linear_forward(input.view({rows, inputs}), weights.view({inputs, outputs}), bias.view({outputs}),
                       output_view, LinearEpilogue::Bias);
        device::synchronize();

        const vector<vector<string>> narrow = traces_of(
            lines, "narrow-K linear", format("rows={} inputs={} outputs={} bf16 bias", rows, inputs, outputs));
        ASSERT_EQ(narrow.size(), 1u);

        // One time per tile, the three of them.
        ASSERT_EQ(narrow[0].size(), 4u);
        EXPECT_TRUE(narrow[0][2].starts_with("narrow-K tile ") || narrow[0][2] == "cuBLASLt") << narrow[0][2];
        EXPECT_EQ(time_count(narrow[0][3]), 3u) << narrow[0][3];
    });
}

// The INT8 linear rule names the path of a shape once per thread, for the
// thread's first 64 shapes, and each of its two functions counts its own: 65
// shapes through both, each twice, then the first again, write the first 64
// once each. A shape's second run comes before the 64 are reached, so only
// the per-shape check keeps it out.
TEST_F(KernelChoiceTraceTest, Int8LinearTracesTheFirst64ShapesOnce)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    if (device::cuda_compute_capability() < 80) GTEST_SKIP() << "bf16 needs compute capability 8.0.";

    in_fresh_process(lines, [&]
    {
        // At most 13 rows, within the GEMV's 16, so that nothing is timed.
        constexpr Index row_counts = 13;
        constexpr Index shapes = 65;
        constexpr Index outputs = 8;
        constexpr Index max_inputs = 8 * (shapes / row_counts);
        const auto shape = [&](Index k) { return pair{1 + k % row_counts, 8 * (1 + k / row_counts)}; };

        const DeviceBlock input(row_counts * max_inputs, Type::BF16, 0.25f);
        const DeviceBlock weights(max_inputs * outputs, Type::INT8, 0.0f);   // Zero bytes: int8 zeros.
        const DeviceBlock scale(outputs, Type::FP32, 1.0f);
        const DeviceBlock output(row_counts * outputs, Type::BF16, 0.0f);

        const auto run = [&](Index k)
        {
            const auto [rows, inputs] = shape(k);
            TensorView output_view = output.view({rows, outputs});
            linear_forward(input.view({rows, inputs}), weights.view({inputs, outputs}), {}, output_view,
                           LinearEpilogue::Default, nullptr, scale.view({outputs}));
            linear_forward_transposed(input.view({rows, inputs}), weights.view({outputs, inputs}), output_view,
                                      scale.view({outputs}));
        };
        for (Index k = 0; k < shapes; ++k)
        {
            run(k);
            run(k);
        }
        run(0);
        device::synchronize();

        for (const string layout : {"int8 weights", "int8 transposed weights"})
            for (Index k = 0; k < shapes; ++k)
            {
                const auto [rows, inputs] = shape(k);
                const string problem = format("rows={} inputs={} outputs={} {}", rows, inputs, outputs, layout);
                EXPECT_EQ(traces_of(lines, "INT8 linear", problem).size(), k < 64 ? 1u : 0u) << problem;
            }
    });
}

// The BatchNorm training forward keeps the same rule: 65 row counts, each
// twice, then the first again, write the first 64 once each.
TEST_F(KernelChoiceTraceTest, BatchNormForwardTracesTheFirst64ShapesOnce)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";

    in_fresh_process(lines, [&]
    {
        // OpenNN's own kernel, for a multiple of 8 features, builds no cuDNN graph.
        device::set_rung(device::BatchNormForwardRung::OwnKernel);

        constexpr Index features = 8;
        constexpr Index shapes = 65;
        constexpr Index max_rows = shapes + 1;

        const DeviceBlock input(max_rows * features, Type::FP32, 0.25f);
        const DeviceBlock output(max_rows * features, Type::FP32, 0.0f);
        const DeviceBlock gamma(features, Type::FP32, 1.0f), beta(features, Type::FP32, 0.0f);
        const DeviceBlock running_mean(features, Type::FP32, 0.0f), running_variance(features, Type::FP32, 1.0f);
        const DeviceBlock mean(features, Type::FP32, 0.0f), inverse_variance(features, Type::FP32, 0.0f);

        BatchNorm batch_norm;
        batch_norm.set(features);
        batch_norm.gamma = gamma.view({features});
        batch_norm.beta = beta.view({features});
        batch_norm.link_states(std::array{running_mean.view({features}), running_variance.view({features})});

        // Shape k has k + 2 rows, so that every batch has a variance.
        const auto run = [&](Index k)
        {
            TensorView output_view = output.view({k + 2, features});
            TensorView mean_view = mean.view({features});
            TensorView inverse_variance_view = inverse_variance.view({features});
            batch_norm.forward(input.view({k + 2, features}), output_view, mean_view, inverse_variance_view, true);
        };
        for (Index k = 0; k < shapes; ++k)
        {
            run(k);
            run(k);
        }
        run(0);
        device::synchronize();

        for (Index k = 0; k < shapes; ++k)
        {
            const string problem = format("features={} rows={} fp32", features, k + 2);
            EXPECT_EQ(traces_of(lines, "BatchNorm forward", problem).size(), k < 64 ? 1u : 0u) << problem;
        }
    });
}

#endif
