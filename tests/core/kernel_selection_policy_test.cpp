// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

// The timed kernel choices ask device::variant_timing_allowed() first, and it
// refuses under a capture of the compute stream, while plan creation is
// frozen, and in deterministic mode. A refusal must leave the untimed default
// and record nothing that would outlive it. Deterministic mode is read once
// per process, so it is tested in child processes: two of them, each with plan
// caches of its own that start empty, must compute a dense network to the
// same bits.

#include "tests/common/pch.h"
#include "tests/common/device_test_helpers.h"
#include "tests/common/test_helpers.h"

#include "opennn/core/configuration.h"
#include "opennn/core/device_backend.h"
#include "opennn/core/log.h"
#include "opennn/core/profiler.h"
#include "opennn/core/random_utilities.h"
#include "opennn/core/tensor_types.h"
#include "opennn/network/forward_propagation.h"
#include "opennn/network/layers/convolution_kernel.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/network/layers/multihead_attention_layer.h"
#include "opennn/network/network.h"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>

using namespace opennn;

#ifdef OPENNN_HAS_CUDA

namespace fs = std::filesystem;

// 3 when the choice is timed, 7 when it is not.
static int choose(vector<pair<int, int>>& choices, int& timings)
{
    return device::kept_choice(choices, 1, 7, [&] { ++timings; return 3; });
}

// Fixed, because a death-test child runs the test body again in a new process
// and has to find the directory its parent reads.
static fs::path policy_test_directory()
{
    return fs::temp_directory_path() / "opennn_kernel_selection_policy_test";
}

// 28 inputs reach CUTLASS's narrow bf16 tiles, 72 outputs keep the small-K
// kernel out, and the ReLU layer before a single output is the fused head's.
static vector<float> dense_outputs(Type precision)
{
    constexpr Index rows = 1024;
    constexpr Index inputs = 28;

    Configuration::instance().set(Device::CUDA, precision);

    Network network;
    network.add_layer(make_unique<opennn::Dense>(Shape{inputs}, Shape{72}, "ReLU"));
    network.add_layer(make_unique<opennn::Dense>(Shape{72}, Shape{64}, "ReLU"));
    network.add_layer(make_unique<opennn::Dense>(Shape{64}, Shape{1}, "Identity"));
    network.compile();
    network.set_parameters_glorot();
    network.copy_parameters_device();

    MatrixR values(rows, inputs);
    for (Index row = 0; row < rows; ++row)
        for (Index column = 0; column < inputs; ++column)
            values(row, column) = 0.002f * float((row * 11 + column * 17) % 193) - 0.19f;

    const TensorView input_view(values.data(), Shape{rows, inputs}, Type::FP32);
    ForwardPropagation forward_propagation(rows, &network);
    network.forward_propagate({input_view}, forward_propagation, ForwardPropagationMode::Inference);

    const TensorView& output = forward_propagation.get_outputs();
    vector<float> host(size_t(output.size()), 0.0f);
    copy_device_to_host_float(output.get_data(), output.get_type(), output.size(), host.data(),
                              device::get_compute_stream());
    device::synchronize(device::get_compute_stream());
    return host;
}

// A child's verdict reaches its parent's EXPECT_EXIT through stderr and the exit code.
[[noreturn]] static void fail_child(const char* reason)
{
    std::cerr << "kernel selection policy: " << reason << '\n';
    std::exit(EXIT_FAILURE);
}

// The exit code of a child that finds nothing to check on this card or cuDNN
// build. Its test is skipped. It is not 3, the code abort() exits with under
// the MSVC runtime, so that a child that aborts fails there too.
static constexpr int NOTHING_TO_CHECK = 77;

// The parent's verdict on such a child: it passes on EXIT_SUCCESS and on
// NOTHING_TO_CHECK, which it also writes to `nothing_to_check`.
static auto passed_or_nothing_to_check(bool& nothing_to_check)
{
    return [&nothing_to_check](int status)
    {
        nothing_to_check = ::testing::ExitedWithCode(NOTHING_TO_CHECK)(status);
        return nothing_to_check || ::testing::ExitedWithCode(EXIT_SUCCESS)(status);
    };
}

// Deterministic mode with plan caches in `run`, which starts empty: the gate
// refuses and records nothing, and the network's outputs, fp32 and then bf16
// where the card has it, go to run/outputs.bin.
[[noreturn]] static void run_deterministic_child(const fs::path& run)
{
    std::error_code error;
    fs::remove_all(run, error);
    fs::create_directories(run, error);

    const string lt_cache = (run / "lt").string();
    const string cudnn_cache = (run / "cudnn").string();
    const opennn_test::ScopedEnvironmentVariable deterministic("OPENNN_DETERMINISTIC", "1");
    const opennn_test::ScopedEnvironmentVariable lt_directory("OPENNN_LT_PLAN_CACHE_DIR", lt_cache.c_str());
    const opennn_test::ScopedEnvironmentVariable cudnn_directory("OPENNN_CUDNN_PLAN_CACHE_DIR",
                                                                 cudnn_cache.c_str());

    if (!device::deterministic_algorithms()) fail_child("OPENNN_DETERMINISTIC=1 was not read.");
    if (device::variant_timing_allowed()) fail_child("timing is allowed in deterministic mode.");

    vector<pair<int, int>> choices;
    int timings = 0;
    if (choose(choices, timings) != 7 || timings != 0 || !choices.empty())
        fail_child("kept_choice timed or recorded a choice in deterministic mode.");

    const string name = "kernel selection policy test";
    device::remember_choice(name, 3);
    if (device::remembered_choice(name)) fail_child("a stored choice was read in deterministic mode.");
    const fs::path choice_directory = device::lt_plan_cache_directory();
    if (!choice_directory.empty() && fs::exists(choice_directory, error)
        && !fs::is_empty(choice_directory, error))
        fail_child("a choice was stored in deterministic mode.");

    // Death-test children skip the test listener that seeds Glorot initialization.
    set_seed(1);
    vector<float> outputs = dense_outputs(Type::FP32);
    if (device::cuda_compute_capability() >= 80)
    {
        const vector<float> bf16 = dense_outputs(Type::BF16);
        outputs.insert(outputs.end(), bf16.begin(), bf16.end());
    }

    std::ofstream file(run / "outputs.bin", std::ios::binary);
    file.write(reinterpret_cast<const char*>(outputs.data()),
               std::streamsize(outputs.size() * sizeof(float)));
    file.close();
    if (!file) fail_child("the outputs could not be written.");
    std::exit(EXIT_SUCCESS);
}

static string file_bytes(const fs::path& path)
{
    std::ifstream file(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

namespace
{

class KernelChoiceLogTest : public ::testing::Test
{
protected:
    void SetUp() override { previous_level = logging::level(); }

    void TearDown() override
    {
        logging::set_sink({});
        logging::set_level(previous_level);
    }

    logging::Level previous_level = logging::Level::Info;
};

}

TEST_F(KernelChoiceLogTest, OneLineAtDebugAndNothingBelow)
{
    vector<string> messages;
    logging::set_sink([&](logging::Level, std::string_view text) { messages.emplace_back(text); });
    const float milliseconds[] = {0.5f, 1.25f, INFINITY};

    logging::set_level(logging::Level::Info);
    device::log_kernel_choice("ConvolutionKernel fwd folded CUTLASS", "8x8x4 batch 2", "CUTLASS tile 1", milliseconds);
    EXPECT_TRUE(messages.empty());

    logging::set_level(logging::Level::Debug);
    device::log_kernel_choice("ConvolutionKernel fwd folded CUTLASS", "8x8x4 batch 2", "CUTLASS tile 1", milliseconds);
    device::log_kernel_choice("cuDNN", "untimed", "plan 0");
    ASSERT_EQ(messages.size(), 2u);
    EXPECT_EQ(messages[0], "kernel choice: ConvolutionKernel fwd folded CUTLASS | 8x8x4 batch 2 | CUTLASS tile 1"
                           " | 0.5 1.25 inf ms\n");
    EXPECT_EQ(messages[1], "kernel choice: cuDNN | untimed | plan 0\n");
}

// The fields split on '|', so one inside a field is written as '/'; each time
// keeps four significant digits.
TEST_F(KernelChoiceLogTest, SeparatorInsideAFieldIsReplaced)
{
    vector<string> messages;
    logging::set_sink([&](logging::Level, std::string_view text) { messages.emplace_back(text); });
    logging::set_level(logging::Level::Debug);

    const float milliseconds[] = {0.123456f, 1234.4f};
    device::log_kernel_choice("site|a", "rows=8 | bf16", "tile|2", milliseconds);

    ASSERT_EQ(messages.size(), 1u);
    EXPECT_EQ(messages[0], "kernel choice: site/a | rows=8 / bf16 | tile/2 | 0.1235 1234 ms\n");
}

// With the convolution autotune on, a plan no earlier run stored is ranked at
// the convolution's first call, and the ranking is one line that names the
// convolution and the plan that runs. The child's plan cache is a directory of
// its own that starts empty, so the plan is ranked rather than read back from
// disk, and the directory is removed before the child exits. Returns the
// child's exit code.
static int rank_convolution_plans()
{
    const opennn_test::TempDir cache("convolution_plan_ranking");
    const opennn_test::ScopedEnvironmentVariable directory("OPENNN_CUDNN_PLAN_CACHE_DIR",
                                                           cache.path.string().c_str());
    device::set_conv_autotune(true);

    constexpr Index batch = 8, side = 8, channels = 8, kernels = 16;
    const Shape input_shape{batch, side, side, channels};
    const Shape output_shape{batch, side, side, kernels};
    const Shape kernel_shape{kernels, 3, 3, channels};

    ConvolutionKernel convolution;
    convolution.input_height = convolution.input_width = side;
    convolution.kernel_channels = channels;
    convolution.kernels_number = kernels;
    convolution.kernel_height = convolution.kernel_width = 3;
    convolution.padding_height = convolution.padding_width = 1;
    convolution.use_bias = false;

    const opennn_test::DeviceBlock input(input_shape.size(), Type::FP32, 0.5f);
    const opennn_test::DeviceBlock weights(kernel_shape.size(), Type::FP32, 0.25f);
    const opennn_test::DeviceBlock output(output_shape.size(), Type::FP32, 0.0f);
    convolution.weights = weights.view(kernel_shape);
    TensorView output_view = output.view(output_shape);

    vector<string> lines;
    logging::set_level(logging::Level::Debug);
    logging::set_sink([&lines](logging::Level, std::string_view text) { lines.emplace_back(text); });
    convolution.forward(input.view(input_shape), output_view);
    convolution.forward(input.view(input_shape), output_view);
    device::synchronize();
    logging::set_sink({});

    vector<string> rankings;
    for (const string& line : lines)
        if (line.starts_with("kernel choice: ConvolutionKernel fwd")) rankings.push_back(line);
    if (rankings.empty()) return NOTHING_TO_CHECK;

    const string start = "kernel choice: ConvolutionKernel fwd | " + convolution.describe(batch, Type::FP32)
                       + " | cuDNN plan ";
    if (rankings.size() == 1 && rankings[0].starts_with(start) && rankings[0].ends_with(" ms\n"))
        return EXIT_SUCCESS;

    std::cerr << "kernel selection policy: one ranking that starts with \"" << start << "\" was expected, not\n";
    for (const string& ranking : rankings) std::cerr << ranking;
    return EXIT_FAILURE;
}

TEST(KernelChoiceLogDeathTest, ConvolutionPlanRankingIsOneLine)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    if (device::deterministic_algorithms()) GTEST_SKIP() << "Nothing is timed in deterministic mode.";
    GTEST_FLAG_SET(death_test_style, "threadsafe");

    bool unranked = false;
    EXPECT_EXIT(std::exit(rank_convolution_plans()), passed_or_nothing_to_check(unranked), "");
    if (unranked) GTEST_SKIP() << "Fewer than two cuDNN plans were offered, or none could be timed.";
}

TEST(KernelSelectionPolicyTest, FrozenPlanCreationKeepsTheUntimedChoice)
{
    const device::CudaAllocationGrowthGuard freeze(true);
    EXPECT_FALSE(device::variant_timing_allowed());

    vector<pair<int, int>> choices;
    int timings = 0;
    EXPECT_EQ(choose(choices, timings), 7);
    EXPECT_EQ(timings, 0);
    EXPECT_TRUE(choices.empty());
}

TEST(KernelSelectionPolicyTest, CaptureKeepsTheUntimedChoice)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";

    const DeviceStream stream = device::get_compute_stream();
    EXPECT_FALSE(device::stream_capturing(stream));

    vector<pair<int, int>> choices;
    int timings = 0;
    {
        const device::StreamCapture capture(stream);
        EXPECT_TRUE(device::stream_capturing(stream));
        EXPECT_FALSE(device::variant_timing_allowed());
        EXPECT_EQ(choose(choices, timings), 7);
    }
    device::reset_last_error();

    EXPECT_EQ(timings, 0);
    EXPECT_TRUE(choices.empty());
    EXPECT_FALSE(device::stream_capturing(stream));
}

TEST(KernelSelectionPolicyTest, AllowedChoiceIsTimedOnce)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    if (device::deterministic_algorithms()) GTEST_SKIP() << "Nothing is timed in deterministic mode.";

    ASSERT_TRUE(device::variant_timing_allowed());
    vector<pair<int, int>> choices;
    int timings = 0;
    EXPECT_EQ(choose(choices, timings), 3);
    EXPECT_EQ(choose(choices, timings), 3);
    EXPECT_EQ(timings, 1);
}

// One time per variant and then the baseline's, infinite for the variant
// that declined.
TEST(KernelSelectionPolicyTest, FastestVariantReportsEveryTime)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";

    constexpr Index bytes = Index(1) << 20;
    Buffer scratch(Device::CUDA);
    scratch.resize_bytes(bytes, Device::CUDA);
    const auto clear = [&] { device::set_zero_async(scratch.data(), bytes, device::get_compute_stream()); };

    vector<float> milliseconds{1.0f};
    device::fastest_variant(clear, [&](int variant) { if (variant == 1) return false; clear(); return true; },
                            2, 1.0f, &milliseconds);

    ASSERT_EQ(milliseconds.size(), 3u);
    EXPECT_TRUE(std::isfinite(milliseconds[0]));
    EXPECT_TRUE(std::isinf(milliseconds[1]));
    EXPECT_TRUE(std::isfinite(milliseconds[2]));
}

// The .plan files under `directory`, by path, and when each was last written.
static map<fs::path, fs::file_time_type> plan_files(const fs::path& directory)
{
    map<fs::path, fs::file_time_type> files;
    for (const auto& file : fs::recursive_directory_iterator(directory))
        if (file.path().extension() == ".plan") files.emplace(file.path(), file.last_write_time());
    return files;
}

// The cache directory is read once per process. Let the first network die so
// the second one has to load the plan from disk, even in the same process.
// Each run builds the SDPA forward graph once, from nothing or from the disk,
// and the profiler counts both, so the second run must also leave the plan
// files of the first as they are: the same paths, none written again. Returns
// the child's exit code.
static int reuse_sdpa_plan()
{
    const opennn_test::TempDir cache("sdpa_plan");
    const opennn_test::ScopedEnvironmentVariable directory("OPENNN_CUDNN_PLAN_CACHE_DIR", cache.path.string().c_str());
    Configuration::instance().set(Device::CUDA, Type::FP32);
    device::set_rung(device::AttentionRung::CudnnGraph);
    const opennn_test::ScopedProfiler profiling;

    const auto run = []
    {
        const long builds = profiler::stats().call_count("cudnn:build sdpa fwd");
        Network network;
        network.add_layer(make_unique<MultiHeadAttention>(Shape{32, 64}, 2));
        network.compile();
        network.set_attention_sdpa_min_sequence_length(1);
        network.set_parameters_random();
        Tensor3 inputs(2, 32, 64);
        inputs.setConstant(0.25f);
        if (!network.calculate_outputs(inputs).allFinite()) return false;
        if (profiler::stats().call_count("cudnn:build sdpa fwd") == builds + 1) return true;
        std::cerr << "kernel selection policy: a run did not build the SDPA forward graph once.\n";
        return false;
    };

    if (!run()) return EXIT_FAILURE;

    // An hour back, so that a plan the second run writes again has a new time.
    for (const auto& [path, written] : plan_files(cache.path))
        fs::last_write_time(path, written - std::chrono::hours(1));
    const map<fs::path, fs::file_time_type> plans = plan_files(cache.path);
    if (plans.empty()) return NOTHING_TO_CHECK; // Some cuDNN builds cannot export plans.

    if (!run()) return EXIT_FAILURE;
    const map<fs::path, fs::file_time_type> reread = plan_files(cache.path);
    if (reread == plans) return EXIT_SUCCESS;
    std::cerr << "kernel selection policy: the second run wrote or removed plan files ("
              << plans.size() << " before it, " << reread.size() << " after it).\n";
    return EXIT_FAILURE;
}

TEST(KernelSelectionPolicyDeathTest, SdpaReusesThePlanOnDisk)
{
    if (!device::has_cuda_device() || device::cuda_compute_capability() < 80) GTEST_SKIP();
    GTEST_FLAG_SET(death_test_style, "threadsafe");

    bool unexported = false;
    EXPECT_EXIT(std::exit(reuse_sdpa_plan()), passed_or_nothing_to_check(unexported), "");
    if (unexported) GTEST_SKIP() << "This cuDNN build exports no SDPA plan to reuse.";
}

TEST(KernelSelectionPolicyDeathTest, DeterministicProcessesAgreeBitForBit)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    GTEST_FLAG_SET(death_test_style, "threadsafe");

    const fs::path base = policy_test_directory();
    EXPECT_EXIT(run_deterministic_child(base / "first"), ::testing::ExitedWithCode(EXIT_SUCCESS), "");
    EXPECT_EXIT(run_deterministic_child(base / "second"), ::testing::ExitedWithCode(EXIT_SUCCESS), "");

    const string first = file_bytes(base / "first" / "outputs.bin");
    const string second = file_bytes(base / "second" / "outputs.bin");
    std::error_code error;
    fs::remove_all(base, error);

    ASSERT_FALSE(first.empty());
    ASSERT_EQ(first.size(), second.size());
    const auto difference = std::ranges::mismatch(first, second);
    EXPECT_TRUE(difference.in1 == first.end())
        << "the outputs first differ at byte " << (difference.in1 - first.begin());
}

#endif
