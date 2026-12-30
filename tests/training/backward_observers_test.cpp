// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

// A data-parallel optimizer averages each layer's gradient as soon as the
// backward pass is done with it, so the pass must report the layers from the
// last to the first, then the end before the regularization gradient, and each
// layer's gradient view must cover exactly the aligned storage its parameters use.

#include "tests/common/pch.h"

#include "opennn/core/configuration.h"
#include "opennn/dataset/batch.h"
#include "opennn/dataset/tabular_dataset.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/network/network.h"
#include "opennn/training/loss.h"
#include "opennn/training/training_context.h"

using namespace opennn;

namespace
{

struct RestoreConfiguration
{
    EffectiveConfig previous = Configuration::instance().resolve();
    ~RestoreConfiguration() { Configuration::instance().set(previous.device, previous.training_type); }
};

}

TEST(BackwardObserversTest, ReportLayersInBackwardOrderThenTheEnd)
{
    RestoreConfiguration restore;
    Configuration::instance().set(Device::CPU, Type::FP32);

    TabularDataset dataset(6, {3}, {1});
    MatrixR data(6, 4);
    data << 0.1f, -0.2f, 0.3f, 1.0f,
            0.4f, 0.5f, -0.6f, 0.0f,
            -0.7f, 0.8f, 0.9f, 1.0f,
            1.0f, -1.1f, 1.2f, 0.0f,
            -1.3f, 1.4f, -1.5f, 1.0f,
            1.6f, 1.7f, 1.8f, 0.0f;
    dataset.set_data(data);
    dataset.set_sample_roles("Training");

    Network network;
    network.add_layer(make_unique<opennn::Dense>(Shape{3}, Shape{4}, "Tanh"));
    network.add_layer(make_unique<opennn::Dense>(Shape{4}, Shape{2}, "Tanh"));
    network.add_layer(make_unique<opennn::Dense>(Shape{2}, Shape{1}, "Sigmoid"));
    network.compile();
    network.set_parameters_glorot();

    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::CrossEntropy);
    loss.set_regularization(Loss::Regularization::L2);

    Batch batch(6, &dataset, network.get_config());
    batch.fill({0, 1, 2, 3, 4, 5}, dataset.get_feature_selection());

    for (const bool joint : {false, true})
    {
        SCOPED_TRACE(joint);
        TrainingContext context(6, loss, false, nullptr, joint);
        BackPropagation& backward = context.backward;
        ASSERT_EQ(backward.has_joint_gradient_arena(), joint);

        Index offset = 0;
        for (size_t layer = 0; layer < 3; ++layer)
        {
            SCOPED_TRACE(layer);
            const TensorView& view = backward.get_layer_gradient(layer);
            ASSERT_FALSE(view.empty());
            if (!joint) EXPECT_EQ(view.as<float>(), backward.gradient.as<float>() + offset);

            Index within = 0;
            for (const auto& slot : network.get_layer(layer)->parameter_slots())
            {
                if (!slot.present) continue;
                ASSERT_NE(slot.gradient, nullptr);
                EXPECT_EQ(slot.gradient->get_data(), view.as<float>() + within);
                within += get_aligned_size(slot.gradient->size());
            }
            EXPECT_EQ(within, view.size());
            offset += view.size();
        }
        EXPECT_EQ(offset, network.get_parameters_buffer_size());

        vector<Index> events;
        backward.layer_gradient_ready = [&](size_t layer) { events.push_back(Index(layer)); };
        backward.gradient_ready = [&] { events.push_back(-1); };

        network.forward_propagate(batch.get_inputs(), context.forward, ForwardPropagationMode::Training);
        loss.back_propagate(batch, context.forward, backward);

        EXPECT_EQ(events, (vector<Index>{2, 1, 0, -1}));
    }
}
