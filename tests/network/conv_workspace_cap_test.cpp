// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

// A cuDNN convolution or batch-normalization plan is built under the workspace
// cap of the propagation whose pass builds it, unless a cap is set for every
// plan. An inference-only process that builds a pass for a whole batch and
// then one for a single sample plans the whole batch's convolutions under the
// whole batch's cap, and a training pass and a validation pass for as many
// samples plan the convolutions they share in shape under a cap each.

#include "tests/common/pch.h"
#include "tests/common/device_test_helpers.h"
#include "tests/common/test_helpers.h"

#include <cstdlib>
#include <filesystem>
#include <functional>
#include <iostream>
#include <optional>
#include <set>
#include <string>

#include "opennn/core/configuration.h"
#include "opennn/core/device_backend.h"
#include "opennn/dataset/batch.h"
#include "opennn/dataset/tabular_dataset.h"
#include "opennn/network/forward_propagation.h"
#include "opennn/network/network.h"
#include "opennn/training/loss.h"
#include "opennn/training/training_context.h"

#ifndef OPENNN_NO_VISION
#include "opennn/network/layers/convolutional_layer.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/network/layers/flatten_layer.h"
#endif

using namespace opennn;

TEST(ConvWorkspaceCapTest, APropagationsCapIsItsLargestLayerUpTo256MiB)
{
    constexpr int64_t ceiling = int64_t(256) << 20;

    EXPECT_EQ(device::conv_workspace_auto_limit_bytes(1000), 1000);
    EXPECT_EQ(device::conv_workspace_auto_limit_bytes(int64_t(1) << 40), ceiling);
    EXPECT_EQ(device::conv_workspace_auto_limit_bytes(0), ceiling);
}

#ifndef OPENNN_NO_VISION

static const Shape image_shape{8, 8, 4};

// A stride-2 convolution with batch normalization, which inference folds into
// it, one without, and a dense head. With `frozen_stem` the stride-2 one is
// frozen, so that training runs it folded too, and a trainable convolution
// with batch normalization follows it. Four input channels keep the input from
// being widened.
static void add_layers(Network& network, bool frozen_stem = false)
{
    const Shape features{4, 4, 8};
    const auto convolution = [&](BatchNormalization normalization, const char* label)
    {
        return make_unique<Convolutional>(features, Shape{3, 3, 8, 8}, "ReLU", Shape{1, 1}, "Same",
                                          normalization, label);
    };

    network.add_layer(make_unique<Convolutional>(image_shape, Shape{3, 3, 4, 8}, "ReLU", Shape{2, 2}, "Same",
                                                 BatchNormalization::Yes, "folded"));
    if (frozen_stem) network.add_layer(convolution(BatchNormalization::Yes, "trained"));
    network.add_layer(convolution(BatchNormalization::No, "plain"));
    network.add_layer(make_unique<Flatten>(features));
    network.add_layer(make_unique<opennn::Dense>(Shape{features.size()}, Shape{3}, "Identity"));
    network.compile();
    if (frozen_stem) network.get_layer(Index(0))->set_is_trainable(false);
}

// Each propagation's cap is its own largest layer's bytes, so a single-sample
// pass has a smaller one than a pass for 32 samples.
TEST(ConvWorkspaceCapTest, ASingleSamplePassHasASmallerCapThanABatchPass)
{
    Network network;
    add_layers(network);

    const ForwardPropagation batch_pass(32, &network, ForwardPropagationMode::Inference);
    const ForwardPropagation single_sample_pass(1, &network, ForwardPropagationMode::Inference);

    EXPECT_GT(single_sample_pass.get_conv_workspace_cap(), 0);
    EXPECT_LT(single_sample_pass.get_conv_workspace_cap(), batch_pass.get_conv_workspace_cap());
}

#ifdef OPENNN_HAS_CUDA

static std::set<std::string> plan_files(const std::filesystem::path& directory)
{
    std::set<std::string> names;
    std::error_code error;
    for (std::filesystem::recursive_directory_iterator file(directory, error), end; !error && file != end;
         file.increment(error))
        if (file->path().extension() == ".plan") names.insert(file->path().filename().string());
    return names;
}

// A new network runs an inference pass for 32 samples, with a pass for one
// sample built after it when asked.
static void run_batch_pass(bool with_single_sample_pass)
{
    constexpr Index batch = 32;

    Network network;
    add_layers(network);
    network.set_parameters_random();

    ForwardPropagation batch_pass(batch, &network, ForwardPropagationMode::Inference);
    std::optional<ForwardPropagation> single_sample_pass;
    if (with_single_sample_pass) single_sample_pass.emplace(1, &network, ForwardPropagationMode::Inference);

    const opennn_test::DeviceBlock input(batch * image_shape.size(), Type::FP32, 0.5f);
    network.calculate_outputs_resident({input.view(Shape{batch}.append(image_shape))}, batch_pass);
    device::synchronize();
}

namespace
{

// Whose cap a run of TrainingPasses sets for every plan, if anyone's.
enum class EveryPlan { OwnCaps, TrainingCap, ValidationCap };

// The training context of a network with a frozen stem (add_layers) and a
// validation pass beside it, as the optimizer builds them, both for 32
// samples: the stride-2 convolution runs folded in both passes, and the plain
// convolution's forward has the same shapes in both.
struct TrainingPasses
{
    static constexpr Index samples = 32;

    TabularDataset dataset;
    Network network;
    unique_ptr<Loss> loss;
    unique_ptr<TrainingContext> context;
    ForwardPropagation validation;

    TrainingPasses() : dataset(samples, image_shape, Shape{3})
    {
        dataset.set_data_random();
        dataset.set_sample_roles("Training");
        add_layers(network, true);
        network.set_parameters_random();
        loss = make_unique<Loss>(&network, &dataset);
        loss->set_error(Loss::Error::MeanSquaredError);
        context = make_unique<TrainingContext>(samples, *loss);
        validation.set(samples, &network, &context->forward.arena, ForwardPropagationMode::Inference);
    }

    // The passes asked for, the validation pass first as the optimizer's
    // warmup runs it. False, with the reason on stderr, when the validation
    // pass's cap is not the smaller one: their plans could not be told apart.
    bool run(bool validation_pass, bool training_pass, EveryPlan caps)
    {
        const int64_t training_cap = context->forward.get_conv_workspace_cap();
        const int64_t validation_cap = validation.get_conv_workspace_cap();
        if (validation_cap >= training_cap)
        {
            std::cerr << "the validation pass's cap, " << validation_cap
                      << " bytes, is not below the training pass's, " << training_cap << "\n";
            return false;
        }
        if (caps != EveryPlan::OwnCaps)
            device::set_conv_workspace_cap(caps == EveryPlan::TrainingCap ? training_cap : validation_cap);

        Batch batch(samples, &dataset, network.get_config());
        batch.fill(dataset.get_sample_indices("Training"), dataset.get_feature_selection());
        batch.upload_to_device_batch_async(batch, device::get_transfer_stream());
        batch.wait_h2d_complete();

        if (validation_pass)
            network.forward_propagate(batch.get_inputs(), validation, ForwardPropagationMode::Inference);
        if (training_pass)
        {
            network.forward_propagate(batch.get_inputs(), context->forward, ForwardPropagationMode::Training);
            loss->back_propagate(batch, context->forward, context->backward);
        }
        device::synchronize();
        return true;
    }
};

}

static std::filesystem::path plan_cache(const std::string& run)
{
    return std::filesystem::temp_directory_path() / ("opennn_conv_workspace_cap_test_" + run);
}

// Runs `passes` in this child process with an empty plan cache of its own,
// autotuning off and each propagation's own cap unless `passes` sets one. The
// verdict is the exit code, the reason on stderr.
[[noreturn]] static void store_plans(const std::filesystem::path& cache, const std::function<bool()>& passes)
{
    std::error_code removed;
    std::filesystem::remove_all(cache, removed);
    const opennn_test::ScopedEnvironmentVariable plans("OPENNN_CUDNN_PLAN_CACHE_DIR", cache.string().c_str());

    device::set_conv_workspace_cap(-1);
    device::set_conv_autotune(false);
    Configuration::instance().set(Device::CUDA, Type::FP32);

    std::exit(passes() ? EXIT_SUCCESS : EXIT_FAILURE);
}

// After changing only the cap, a fresh network at the second cap must find
// both batch normalization plans already stored by the original network.
TEST(ConvWorkspaceCapDeathTest, BatchNormalizationFollowsTheCapAtOneBatch)
{
    if (!device::has_cuda_device() || device::cuda_compute_capability() < 80)
        GTEST_SKIP() << "cuDNN batch normalization graphs require SM 8.0.";
    GTEST_FLAG_SET(death_test_style, "threadsafe");

    const auto cache = plan_cache("batch_normalization");
    EXPECT_EXIT(store_plans(cache, [&]
    {
        device::set_rung(device::BatchNormForwardRung::CudnnGraph);
        device::set_rung(device::BatchNormBackwardRung::PlainNative);
        TrainingPasses passes;
        if (!passes.run(false, true, EveryPlan::TrainingCap)
            || !passes.run(false, true, EveryPlan::ValidationCap)) return false;
        const auto stored = plan_files(cache);
        return TrainingPasses().run(false, true, EveryPlan::ValidationCap) && plan_files(cache) == stored;
    }), ::testing::ExitedWithCode(EXIT_SUCCESS), "");

    const bool stored_any = !plan_files(cache).empty();
    std::error_code removed;
    std::filesystem::remove_all(cache, removed);
    if (!stored_any) GTEST_SKIP() << "This cuDNN does not store plans on disk.";
}

// A cuDNN plan's file name hashes its workspace cap with the rest of its key,
// so a run of the 32-sample pass alone that finds every plan it needs on disk
// shows that the run with the single-sample pass alive planned under the
// 32-sample pass's cap.
TEST(ConvWorkspaceCapDeathTest, ABatchPassPlansUnderItsOwnCapWithASmallerPassAlive)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    GTEST_FLAG_SET(death_test_style, "threadsafe");

    const std::filesystem::path cache = plan_cache("inference");
    EXPECT_EXIT(store_plans(cache, [&]
    {
        run_batch_pass(true);
        const std::set<std::string> stored = plan_files(cache);
        run_batch_pass(false);
        const std::set<std::string> after = plan_files(cache);
        if (after != stored)
            std::cerr << "the 32-sample pass alone stored " << after.size() - stored.size()
                      << " plans that the run with a single-sample pass alive had not\n";
        return after == stored;
    }), ::testing::ExitedWithCode(EXIT_SUCCESS), "");

    const bool stored_any = !plan_files(cache).empty();
    std::error_code removed;
    std::filesystem::remove_all(cache, removed);
    if (!stored_any) GTEST_SKIP() << "This cuDNN does not store plans on disk.";
}

// Run together, the validation pass first, a training step and a validation
// pass for as many samples store exactly the plans each stores alone with its
// own cap set for every plan: the forward, weight-gradient, data-gradient and
// batch-normalization plans of the training step under its cap, and the
// validation pass's under its own. The frozen stem's folded forward and the
// plain convolution's forward, whose shapes the two passes share, are planned
// once under each cap.
TEST(ConvWorkspaceCapDeathTest, TrainingAndValidationForAsManySamplesPlanUnderACapEach)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    GTEST_FLAG_SET(death_test_style, "threadsafe");

    const auto store = [](const char* run, bool validation_pass, bool training_pass, EveryPlan caps)
    {
        store_plans(plan_cache(run), [=] { return TrainingPasses().run(validation_pass, training_pass, caps); });
    };
    EXPECT_EXIT(store("both", true, true, EveryPlan::OwnCaps), ::testing::ExitedWithCode(EXIT_SUCCESS), "");
    EXPECT_EXIT(store("training", false, true, EveryPlan::TrainingCap),
                ::testing::ExitedWithCode(EXIT_SUCCESS), "");
    EXPECT_EXIT(store("validation", true, false, EveryPlan::ValidationCap),
                ::testing::ExitedWithCode(EXIT_SUCCESS), "");

    const std::set<std::string> together = plan_files(plan_cache("both"));
    std::set<std::string> alone = plan_files(plan_cache("training"));
    alone.merge(plan_files(plan_cache("validation")));
    std::error_code removed;
    for (const char* run : {"both", "training", "validation"})
        std::filesystem::remove_all(plan_cache(run), removed);
    if (together.empty()) GTEST_SKIP() << "This cuDNN does not store plans on disk.";

    EXPECT_EQ(together, alone);
}

#endif

#endif
