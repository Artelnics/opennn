// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

//   Pins the joint forward/delta memory arena. Both allocation paths produce
//   identical numbers, so nothing else in the suite notices if the joint plan
//   silently stops engaging -- only the footprint changes.

#include "tests/common/pch.h"

#include "opennn/network/back_propagation.h"
#include "opennn/core/configuration.h"
#include "opennn/dataset/batch.h"
#include "opennn/network/layers/addition_layer.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/network/forward_propagation.h"
#include "opennn/training/loss.h"
#include "opennn/training/training_context.h"
#include "opennn/network/network.h"
#include "opennn/dataset/tabular_dataset.h"
#include "opennn/core/tensor_types.h"
#include "tests/common/numerical_derivatives.h"

using namespace opennn;

namespace
{

struct Model
{
    TabularDataset dataset;
    Network network;
    unique_ptr<Loss> loss;

    // What a training context plans next to the forward slots.
    vector<MemoryPoolEntry> delta_lifetimes(Index batch) const
    {
        return BackPropagation::make_co_planned_lifetimes(*loss, batch);
    }

    Model(Index samples_number, Index inputs_number, Index targets_number, Index width = 64)
        : dataset(samples_number, Shape{inputs_number}, Shape{targets_number})
    {
        dataset.set_data_random();
        dataset.set_sample_roles("Training");

        const Shape input_shape{inputs_number};

        network.add_layer(
            make_unique<opennn::Dense>(input_shape, Shape{width}, "ReLU"), {-1});
        network.add_layer(
            make_unique<opennn::Dense>(Shape{width}, Shape{width}, "ReLU"),
            {network.get_layers_number() - 1});
        network.add_layer(
            make_unique<opennn::Dense>(Shape{width}, Shape{targets_number}, "Identity"),
            {network.get_layers_number() - 1});

        network.compile();

        loss = make_unique<Loss>(&network, &dataset);
        loss->set_error(Loss::Error::MeanSquaredError);
    }
};

// True when the view's whole byte range sits inside [base, base + bytes).
bool lies_within(const TensorView& view, const Buffer& arena)
{
    if (!view.get_data()) return true;

    const auto* first = static_cast<const uint8_t*>(view.get_data());
    const auto* base = arena.as<uint8_t>();

    return first >= base && first + view.byte_size() <= base + arena.byte_size();
}

Index count_delta_views_outside(const BackPropagation& back_propagation,
                                const Buffer& arena)
{
    Index outside = 0;

    for (const TensorView& delta : back_propagation.output_deltas)
        if (!lies_within(delta, arena)) ++outside;

    for (const vector<TensorView>& slots : back_propagation.slots)
        for (const TensorView& slot : slots)
            if (!lies_within(slot, arena)) ++outside;

    return outside;
}

}

// Co-planning must engage in a training context and stay disengaged in a
// BackPropagation built on its own.
TEST(JointArenaTest, CoPlanningEngagesOnlyInATrainingContext)
{
    const Index batch_size = 64;
    Model model(batch_size, 32, 4);

    BackPropagation separate(batch_size, *model.loss);
    EXPECT_GT(separate.arena.byte_size(), 0);

    ASSERT_FALSE(model.delta_lifetimes(batch_size).empty());
    const TrainingContext joint(batch_size, *model.loss);
    EXPECT_EQ(joint.backward.arena.byte_size(), 0);
}

// With the joint plan active BackPropagation must own no delta memory of its own,
// and every delta view must land inside the forward arena.
TEST(JointArenaTest, BackPropagationBindsIntoTheForwardArena)
{
    const Index batch_size = 7;
    Model model(batch_size, 3, 4, 4);
    model.dataset.set_data_constant(1.0f);

    // Layer 0 receives deltas through the original chain, a side branch and the sum itself.
    Network& network = model.network;
    const Index side = network.add_layer(make_unique<opennn::Dense>(Shape{4}, Shape{4}, "Tanh"), {0});
    network.add_layer(make_unique<Addition>(Shape{4}, "sum", 3), {0, 2, side});
    network.compile(Device::CPU);
    network.set_parameters(VectorR::Constant(network.get_parameters_buffer_size(), 0.125f));
    const VectorR expected = calculate_gradient(*model.loss);
    ASSERT_GT(expected.norm(), 0.0f);

    Batch batch(batch_size, &model.dataset, network.get_config());
    batch.fill(model.dataset.get_sample_indices("Training"), model.dataset.get_feature_selection());
    for (bool include_gradient : {false, true})
    {
        SCOPED_TRACE(include_gradient);
        TrainingContext joint(batch_size, *model.loss, false, nullptr, include_gradient);
        ASSERT_EQ(joint.backward.has_joint_gradient_arena(), include_gradient);
        EXPECT_EQ(joint.backward.arena.byte_size(), 0);
        ASSERT_GT(joint.forward.arena.byte_size(), 0);
        ASSERT_EQ(count_delta_views_outside(joint.backward, joint.forward.arena), 0);

        network.forward_propagate(batch.get_inputs(), joint.forward, ForwardPropagationMode::Training);
        model.loss->back_propagate(batch, joint.forward, joint.backward);
        VectorR actual = VectorR::Zero(expected.size());
        for (const auto& slice : joint.backward.get_gradient_slices())
            actual.segment(slice.parameter_offset, slice.values.size()) = slice.values.as_vector();
        EXPECT_TRUE(actual.isApprox(expected));
    }
}

// Without the joint plan, BackPropagation owns its own pool. This is the other
// half of BackPropagation's setup and must keep working.
TEST(JointArenaTest, SeparatePoolIsUsedWithoutTheJointPlan)
{
    const Index batch_size = 64;
    Model model(batch_size, 32, 4);

    BackPropagation back_propagation(batch_size, *model.loss);

    EXPECT_GT(back_propagation.arena.byte_size(), 0)
        << "without a joint plan BackPropagation owns its arena";
    EXPECT_EQ(count_delta_views_outside(back_propagation,
                                        back_propagation.arena), 0);
}

// A first-fit over the union should in principle never need more than the two
// independent peaks. With no early-release outputs it needs exactly
// batch * outputs * sizeof(float) more -- one output-delta tensor, constant across
// widths 64..1024 and batches 32..1024. That is the price of the Chronological
// ordering that activation recomputation depends on; see the comment at the
// plan_memory_pool call in ForwardPropagation::set. Architectures with early
// releases do not pay it: ResNet-50 measured -9.8% and a Transformer -6.3%
// against separate pools. Pin the gap so it cannot grow unnoticed.
TEST(JointArenaTest, JointArenaOverheadStaysBounded)
{
    const Index batch_size = 64;
    const Index targets_number = 4;
    Model model(batch_size, 32, targets_number);

    ForwardPropagation separate(batch_size, &model.network,
                                ForwardPropagationMode::Training);
    BackPropagation separate_back(batch_size, *model.loss);

    const Index separate_bytes = separate.arena.byte_size() + separate_back.arena.byte_size();

    const TrainingContext joint(batch_size, *model.loss);

    const Index joint_bytes = joint.forward.arena.byte_size() + joint.backward.arena.byte_size();

    ASSERT_EQ(joint.backward.arena.byte_size(), 0);

    const Index known_gap = batch_size * targets_number * Index(sizeof(float));

    EXPECT_LE(joint_bytes, separate_bytes + known_gap)
        << "joint arena " << joint_bytes << " B vs separate " << separate_bytes
        << " B, over the known " << known_gap << " B gap";
}

// Layers ahead of the first trainable one run in inference mode and are never
// back-propagated, so a training plan keeps nothing of theirs for a backward:
// the first layer's output goes once the second, also frozen, has read it. The
// trainable layers get the gradient of the unfrozen network, and a plan made
// with layers frozen refuses to train them after they are unfrozen.
TEST(JointArenaTest, FrozenLeadingLayersKeepNothingForBackward)
{
    const Index batch_size = 64;
    TabularDataset dataset(batch_size, Shape{32}, Shape{4});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    Network network;
    network.add_layer(make_unique<opennn::Dense>(Shape{32}, Shape{64}, "ReLU"));
    network.add_layer(make_unique<opennn::Dense>(Shape{64}, Shape{64}, "ReLU"));
    network.add_layer(make_unique<opennn::Dense>(Shape{64}, Shape{64}, "ReLU"));
    network.add_layer(make_unique<opennn::Dense>(Shape{64}, Shape{4}, "Identity"));
    network.compile();
    network.set_parameters_random();

    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);

    const ForwardPropagation unfrozen(batch_size, &network, ForwardPropagationMode::Training);
    const VectorR unfrozen_gradient = calculate_gradient(loss);

    network.get_layer(Index(0))->set_is_trainable(false);
    network.get_layer(Index(1))->set_is_trainable(false);

    ForwardPropagation frozen(batch_size, &network, ForwardPropagationMode::Training);
    EXPECT_LT(frozen.arena.byte_size(), unfrozen.arena.byte_size());

    const VectorR frozen_gradient = calculate_gradient(loss);
    ASSERT_EQ(frozen_gradient.size(), unfrozen_gradient.size());
    // The gradient follows the aligned parameter layout, so the tail of layers 2
    // and 3 includes their padding.
    const Index trainable = (get_aligned_bytes(network.get_layer(Index(2))->get_parameter_specs(), Type::FP32)
                           + get_aligned_bytes(network.get_layer(Index(3))->get_parameter_specs(), Type::FP32))
                          / Index(sizeof(float));
    EXPECT_LT((frozen_gradient.tail(trainable) - unfrozen_gradient.tail(trainable)).cwiseAbs().maxCoeff(),
              1.0e-5f);

    MatrixR inputs(batch_size, 32);
    inputs.setRandom();
    const vector<TensorView> views = {TensorView(inputs.data(), {batch_size, 32}, Type::FP32)};
    network.get_layer(Index(1))->set_is_trainable(true);
    EXPECT_THROW(network.forward_propagate(views, frozen, ForwardPropagationMode::Training), runtime_error);
}
