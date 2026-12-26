// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

//   Pins the joint forward/delta memory arena. Both allocation paths produce
//   identical numbers, so nothing else in the suite notices if the joint plan
//   silently stops engaging -- only the footprint changes.

#include "tests/common/pch.h"

#include "opennn/network/back_propagation.h"
#include "opennn/core/configuration.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/network/forward_propagation.h"
#include "opennn/training/loss.h"
#include "opennn/training/training_context.h"
#include "opennn/network/network.h"
#include "opennn/dataset/tabular_dataset.h"
#include "opennn/core/tensor_types.h"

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
    const Index batch_size = 64;
    Model model(batch_size, 32, 4);

    const TrainingContext joint(batch_size, *model.loss);

    EXPECT_EQ(joint.backward.arena.byte_size(), 0)
        << "joint planning is active, so BackPropagation must not allocate an arena";

    ASSERT_GT(joint.forward.arena.byte_size(), 0);
    EXPECT_EQ(count_delta_views_outside(joint.backward, joint.forward.arena), 0)
        << "every delta view must point inside the forward arena";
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
