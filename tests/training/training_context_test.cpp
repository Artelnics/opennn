// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

// TrainingContext exists to enforce three things its header spells out: the two
// halves are built in the one order that works, a context laid over another
// borrows its memory instead of allocating a second set, and a borrow that
// silently allocates anyway is refused rather than tolerated. That last one is
// the steady-state allocation guard, and none of the three had a test.

#include "tests/common/pch.h"

#include "opennn/dataset/batch.h"
#include "opennn/dataset/tabular_dataset.h"
#include "opennn/models/models.h"
#include "opennn/training/loss.h"
#include "opennn/training/optimizer.h"
#include "opennn/training/training_context.h"
#include "tests/common/numerical_derivatives.h"

using namespace opennn;

namespace
{

void expect_optimizer_slot_layout_and_reset(Device allocation_device)
{
    const DeviceStream stream = allocation_device == Device::CUDA
        ? device::get_compute_stream() : nullptr;
    const vector<Shape> shapes = {
        {ALIGN_BYTES / Index(sizeof(float)) + 1}, {},
        {ALIGN_BYTES / Index(sizeof(opennn::bfloat16)) + 1}, {0},
        {ALIGN_BYTES + 1}, {1}
    };
    // The final slot deliberately has no explicit dtype and must stay FP32.
    const vector<Type> types = {Type::FP32, Type::BF16, Type::BF16, Type::INT8, Type::INT8};
    OptimizerData state;
    state.set(shapes, types, allocation_device);
    ASSERT_EQ(state.data.byte_size(), 7 * ALIGN_BYTES);
    ASSERT_EQ(state.views.size(), shapes.size());
    const auto* base = state.data.as<uint8_t>();
    for (size_t slot : {size_t(0), size_t(2), size_t(4), size_t(5)})
    {
        SCOPED_TRACE(slot);
        EXPECT_EQ(state.views[slot].get_shape(), shapes[slot]);
        EXPECT_EQ(state.views[slot].get_device(), allocation_device);
        EXPECT_TRUE(is_aligned(state.views[slot].get_data()));
    }
    EXPECT_EQ(state.views[0].get_data(), base);
    EXPECT_EQ(state.views[2].get_data(), base + 2 * ALIGN_BYTES);
    EXPECT_EQ(state.views[4].get_data(), base + 4 * ALIGN_BYTES);
    EXPECT_EQ(state.views[5].get_data(), base + 6 * ALIGN_BYTES);
    EXPECT_EQ(state.views[0].get_type(), Type::FP32);
    EXPECT_EQ(state.views[2].get_type(), Type::BF16);
    EXPECT_EQ(state.views[4].get_type(), Type::INT8);
    EXPECT_EQ(state.views[5].get_type(), Type::FP32);
    for (size_t slot : {size_t(1), size_t(3)})
    {
        EXPECT_TRUE(state.views[slot].empty());
        EXPECT_EQ(state.views[slot].get_data(), nullptr);
        EXPECT_EQ(state.views[slot].get_type(), Type::FP32);
        EXPECT_EQ(state.views[slot].get_device(), Device::CPU);
    }

    const auto expect_zero_bytes = [&]
    {
        vector<uint8_t> bytes(size_t(state.data.byte_size()), 0xff);
        device::copy_async(bytes.data(), state.data.data(), state.data.byte_size(),
                           device::copy_kind(allocation_device, Device::CPU), stream);
        if (allocation_device == Device::CUDA) device::synchronize(stream);
        EXPECT_TRUE(ranges::all_of(bytes, [](uint8_t value) { return value == 0; }));
    };
    expect_zero_bytes();
    const vector<uint8_t> dirty_bytes(size_t(state.data.byte_size()), 0xa5);
    device::copy_async(state.data.data(), dirty_bytes.data(), state.data.byte_size(),
                       device::copy_kind(Device::CPU, allocation_device), stream);
    // Reuse the allocation: reset must clear payload and alignment padding,
    // ordered after the preceding upload on the CUDA compute stream.
    state.set(shapes, types, allocation_device);
    expect_zero_bytes();

    state.set({Shape{}, Shape{1}}, allocation_device);
    ASSERT_EQ(state.views.size(), 2);
    EXPECT_TRUE(state.views[0].empty());
    EXPECT_EQ(state.views[0].get_data(), nullptr);
    EXPECT_EQ(state.views[1].get_data(), state.data.data());
    EXPECT_EQ(state.views[1].get_type(), Type::FP32);
    EXPECT_EQ(state.views[1].get_device(), allocation_device);
    expect_zero_bytes();
    state.set({}, allocation_device);
    EXPECT_TRUE(state.data.empty());
    EXPECT_TRUE(state.views.empty());
}

}

TEST(OptimizerDataTest, MixedPrecisionSlotsDefaultToFp32AndReset)
{
    expect_optimizer_slot_layout_and_reset(Device::CPU);
}

#ifdef OPENNN_HAS_CUDA
TEST(OptimizerDataTest, MixedPrecisionSlotsDefaultToFp32AndResetCuda)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    expect_optimizer_slot_layout_and_reset(Device::CUDA);
}
#endif

class TrainingContextTest : public ::testing::Test
{
protected:

    static constexpr Index samples_number = 16;

    unique_ptr<TabularDataset> dataset;
    unique_ptr<ApproximationNetwork> network;
    unique_ptr<Loss> loss;

    void SetUp() override
    {
        dataset = make_unique<TabularDataset>(samples_number, Shape{2}, Shape{1});
        dataset->set_data_random();
        dataset->set_sample_roles("Training");

        network = make_unique<ApproximationNetwork>(Shape{2}, Shape{6}, Shape{1});

        loss = make_unique<Loss>(network.get(), dataset.get());
        loss->set_error(Loss::Error::MeanSquaredError);
    }
};


TEST(TrainingContextInputs, EncoderTokenizerCanFollowTrainableDecoderEmbedding)
{
    Transformer model(5, 4, 8, 8, 8, 2, 16, 1);
    Loss loss(&model);
    loss.set_error(Loss::Error::CrossEntropy3d);
    EXPECT_NO_THROW(TrainingContext(2, loss));
}

TEST_F(TrainingContextTest, AStandaloneContextOwnsItsArena)
{
    const TrainingContext context(8, *loss);

    EXPECT_FALSE(context.shares_memory());
    EXPECT_EQ(context.forward.batch_size, 8);
    EXPECT_FALSE(context.backward.has_joint_gradient_arena());
    ASSERT_EQ(context.backward.get_gradient_slices().size(), 1);
    EXPECT_EQ(context.backward.get_gradient_slices()[0].values.get_data(),
              context.backward.gradient.data());
    EXPECT_EQ(context.backward.get_gradient_slices()[0].parameter_offset, 0);
}


TEST_F(TrainingContextTest, ASmallerContextBorrowsTheArenaOfAWholeBatch)
{
    TrainingContext whole_batch(8, *loss);

    // The remainder batch: smaller, and running only after every whole batch has
    // been consumed, so laying it over the same memory is safe.
    const TrainingContext remainder(3, *loss, false, &whole_batch);

    EXPECT_TRUE(remainder.shares_memory());
    EXPECT_FALSE(whole_batch.shares_memory());
    EXPECT_EQ(remainder.forward.batch_size, 3);
}


TEST_F(TrainingContextTest, ABorrowThatWouldNotFitIsRefused)
{
    TrainingContext small(2, *loss);

    // Asking a two-sample arena to host sixteen samples cannot work. The point
    // is that it throws rather than quietly allocating a second arena, which
    // would break the steady-state guarantee without anything noticing.
    EXPECT_THROW(TrainingContext(samples_number, *loss, false, &small), runtime_error);
}


TEST_F(TrainingContextTest, AnEqualSizedBorrowFits)
{
    TrainingContext first(8, *loss);

    // The guard is about fitting, not about being strictly smaller: an arena
    // planned for eight samples hosts another eight.
    const TrainingContext second(8, *loss, false, &first);

    EXPECT_TRUE(second.shares_memory());
}


TEST_F(TrainingContextTest, JointGradientSlicesLiveInsideTheTrainingArena)
{
    const TrainingContext context(8, *loss, false, nullptr,
                                  /*joint_gradient_arena*/ true);

    ASSERT_TRUE(context.backward.has_joint_gradient_arena());
    EXPECT_TRUE(context.backward.gradient.empty());
    EXPECT_EQ(context.backward.gradient_logical_bytes(),
              network->get_parameters_buffer_size() * Index(sizeof(float)));

    const auto* arena_begin =
        static_cast<const uint8_t*>(context.forward.arena.data());
    const auto* arena_end = arena_begin + context.forward.arena.byte_size();

    Index covered_elements = 0;
    for(const BackPropagation::GradientSlice& slice :
        context.backward.get_gradient_slices())
    {
        const auto* begin =
            static_cast<const uint8_t*>(slice.values.get_data());
        const auto* end = begin + slice.values.byte_size();
        EXPECT_GE(begin, arena_begin);
        EXPECT_LE(end, arena_end);
        covered_elements += slice.values.size();
    }

    EXPECT_EQ(covered_elements, network->get_parameters_buffer_size());
}


TEST_F(TrainingContextTest, AlternatingGradientLayoutsWriteOnlyToTheActiveContext)
{
    network->compile(Device::CPU);
    network->set_parameters(VectorR::Constant(network->get_parameters_buffer_size(), 0.125f));
    dataset->set_data_constant(1.0f);
    const VectorR expected = calculate_gradient(*loss);
    ASSERT_GT(expected.norm(), 0.0f);

    TrainingContext joint(samples_number, *loss, false, nullptr, true);
    TrainingContext tail(3, *loss, false, &joint);
    TrainingContext contiguous(samples_number, *loss);
    ASSERT_TRUE(joint.backward.has_joint_gradient_arena());
    ASSERT_TRUE(tail.backward.has_joint_gradient_arena());
    ASSERT_EQ(joint.forward.arena.data(), tail.forward.arena.data());

    // All samples are identical, so the mean gradient is independent of batch size.
    for (TrainingContext* active : {&joint, &tail, &joint, &contiguous, &joint})
    {
        auto indices = dataset->get_sample_indices("Training");
        indices.resize(size_t(active->backward.batch_size));
        Batch batch(active->backward.batch_size, dataset.get(), network->get_config());
        batch.fill(indices, dataset->get_feature_selection());
        const auto& inactive = active == &contiguous ? joint.backward : contiguous.backward;
        for (const auto& slice : active->backward.get_gradient_slices())
            slice.values.as_vector().setZero();
        for (const auto& slice : inactive.get_gradient_slices())
            slice.values.as_vector().setZero();

        network->forward_propagate(batch.get_inputs(), active->forward, ForwardPropagationMode::Training);
        loss->back_propagate(batch, active->forward, active->backward);

        for (const auto& slice : active->backward.get_gradient_slices())
            EXPECT_TRUE(slice.values.as_vector().isApprox(expected.segment(slice.parameter_offset, slice.values.size())));
        for (const auto& slice : inactive.get_gradient_slices())
            EXPECT_TRUE(slice.values.as_vector().isZero(0.0f));
    }
}


// The output Unscaling and Clamping of an approximation network are read by
// neither the loss nor the backward: a training or validation pass plans no
// slots for them and stops before them, and computes the same error and gradient.
TEST_F(TrainingContextTest, APassForTheLossStopsAtTheLastLayerItReads)
{
    network->set_parameters_random();
    const Index last_read = network->get_last_trainable_layer_index();
    ASSERT_EQ(loss->get_last_read_layer_index(), last_read);
    ASSERT_LT(last_read + 1, network->get_layers_number());

    TrainingContext context(samples_number, *loss);
    ForwardPropagation validation(samples_number, network.get(), ForwardPropagationMode::Inference,
                                  {.retained_output_layers = {last_read}}, false, last_read);
    for (const ForwardPropagation* propagation : {&context.forward, &validation})
    {
        EXPECT_EQ(propagation->get_execution_end_layer(), last_read);
        for (Index layer = last_read + 1; layer < network->get_layers_number(); ++layer)
            EXPECT_TRUE(propagation->slots[size_t(layer)].empty()) << "layer " << layer;
    }

    Batch batch(samples_number, dataset.get(), network->get_config());
    batch.fill(dataset->get_sample_indices("Training"), dataset->get_feature_selection());
#ifdef OPENNN_HAS_CUDA
    if (network->is_gpu())
    {
        batch.upload_to_device_batch_async(batch, device::get_transfer_stream());
        batch.wait_h2d_complete();
    }
#endif

    network->forward_propagate(batch.get_inputs(), validation, ForwardPropagationMode::Inference);
    const float full_error = calculate_numerical_error(*loss);
    const float tolerance = 1e-5f * max(1.0f, abs(full_error));
    EXPECT_NEAR(loss->evaluate(batch, validation).error, full_error, tolerance);

    network->forward_propagate(batch.get_inputs(), context.forward, ForwardPropagationMode::Training);
    const auto result = loss->back_propagate(batch, context.forward, context.backward);
    EXPECT_NEAR(result.error, full_error, tolerance);

    context.backward.gradient.migrate_to(Device::CPU);
    const VectorR stopped = context.backward.gradient.as_vector();
    const VectorR full = calculate_gradient(*loss);
    ASSERT_EQ(stopped.size(), full.size());
    EXPECT_LE((stopped - full).cwiseAbs().maxCoeff(),
              1e-5f * max(1.0f, full.cwiseAbs().maxCoeff()));
}


// Without a cap set for every plan, each propagation's cuDNN plans are built
// under its own workspace cap, its largest layer's bytes, so a validation pass
// for fewer samples than the training context has the smaller cap, and a cap
// set for every plan wins over both. Which plans a pass builds under which cap
// is in conv_workspace_cap_test.cpp.
TEST_F(TrainingContextTest, EachPropagationPlansUnderItsOwnWorkspaceCap)
{
    struct RestoreCap
    {
        ~RestoreCap() { device::set_conv_workspace_cap(-1); }
    } restore;
    device::set_conv_workspace_cap(-1);

    TrainingContext context(samples_number, *loss);
    const int64_t training_cap = context.forward.get_conv_workspace_cap();

    ForwardPropagation validation;
    validation.set(1, network.get(), &context.forward.arena, ForwardPropagationMode::Inference);
    const int64_t validation_cap = validation.get_conv_workspace_cap();

    EXPECT_GT(validation_cap, 0);
    EXPECT_LT(validation_cap, training_cap);

    EXPECT_EQ(device::conv_workspace_limit_bytes(training_cap), training_cap);
    EXPECT_EQ(device::conv_workspace_limit_bytes(validation_cap), validation_cap);
    EXPECT_EQ(device::conv_workspace_limit_bytes(), int64_t(256) << 20)
        << "a plan built outside a propagation";

    // A cap set for every plan wins over each propagation's own, no cap included.
    for (const int64_t explicit_cap : {int64_t(16) << 20, int64_t(0)})
    {
        device::set_conv_workspace_cap(explicit_cap);
        EXPECT_EQ(device::conv_workspace_limit_bytes(training_cap), explicit_cap);
        EXPECT_EQ(device::conv_workspace_limit_bytes(validation_cap), explicit_cap);
    }

    device::set_conv_workspace_cap(-1);
    EXPECT_EQ(device::conv_workspace_limit_bytes(training_cap), training_cap);
    EXPECT_EQ(device::conv_workspace_limit_bytes(validation_cap), validation_cap);
}
