// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

// A layer writes its parameter gradients through views, so only one
// BackPropagation's buffer is reachable at a time. Training with a remainder
// batch keeps two contexts alive and alternates between them every epoch, and
// the optimizer used to re-run BackPropagation::set on each switch just to move
// those views. The link now belongs to the backward pass: whichever context is
// handed to Loss::back_propagate is the one written.
//
// Without that, the pass below writes into whichever BackPropagation happened to
// be constructed last, and the caller's own buffer comes back untouched.

#include "tests/common/pch.h"

#include "opennn/dataset/batch.h"
#include "opennn/dataset/dataset.h"
#include "opennn/dataset/tabular_dataset.h"
#include "opennn/network/back_propagation.h"
#include "opennn/network/forward_propagation.h"
#include "opennn/network/network.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/models/models.h"
#include "opennn/training/loss.h"
#include "opennn/core/configuration.h"
#include "opennn/core/random_utilities.h"

#include "gtest/gtest.h"

using namespace opennn;

namespace
{

float gradient_magnitude(BackPropagation& back_propagation)
{
    back_propagation.gradient.migrate_to(Device::CPU);

    const Index size = back_propagation.gradient.size_in_floats();
    const float* values = back_propagation.gradient.as<float>();

    float total = 0.0f;
    for (Index i = 0; i < size; ++i)
        total += abs(values[i]);

    return total;
}

}

TEST(GradientLink, BackPropagateWritesTheContextItIsGiven)
{
    set_seed(7u);

    TabularDataset dataset(4, {2}, {1});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    ApproximationNetwork network({2}, {3}, {1});
    network.set_parameters_glorot();

    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);

    // Through the base class: TabularDataset overrides the argument-less
    // get_samples_number, which hides the role-taking overloads.
    Dataset& base_dataset = dataset;

    const Index samples_number = base_dataset.get_samples_number("Training");

    Batch batch(samples_number, &dataset, network.get_config());
    batch.fill(base_dataset.get_sample_indices("Training"),
               base_dataset.get_feature_selection());

    ForwardPropagation forward_propagation(samples_number, &network);

    // Two contexts over one network, as a remainder-batch run keeps. `second` is
    // built last, so it is the one a construction-time link would leave wired up.
    BackPropagation first(samples_number, loss);
    BackPropagation second(samples_number, loss);

    ASSERT_EQ(gradient_magnitude(first), 0.0f);
    ASSERT_EQ(gradient_magnitude(second), 0.0f);

    network.forward_propagate(batch.get_inputs(), forward_propagation, ForwardPropagationMode::Training);
    loss.back_propagate(batch, forward_propagation, first);

    EXPECT_GT(gradient_magnitude(first), 0.0f)
        << "back_propagate wrote somewhere other than the context it was given";
    EXPECT_EQ(gradient_magnitude(second), 0.0f)
        << "back_propagate wrote into a context it was not given";

    // And back again, which is the per-epoch switch the tail batch performs.
    network.forward_propagate(batch.get_inputs(), forward_propagation, ForwardPropagationMode::Training);
    loss.back_propagate(batch, forward_propagation, second);

    EXPECT_GT(gradient_magnitude(second), 0.0f);
}

TEST(GradientLink, RecompilingWithMoreWeightsRequiresNewGradientStorage)
{
    Network network;
    network.add_layer(make_unique<opennn::Dense>(Shape{4}, Shape{2}, "Identity"));
    network.compile(Device::CPU);
    Loss loss(&network);
    BackPropagation backward(4, loss);

    network.get_layer(0)->set_output_shape({64});
    network.compile(Device::CPU);
    EXPECT_THROW(backward.link_parameter_gradients(), runtime_error);
    backward.set(4, loss);
    EXPECT_EQ(backward.gradient.size_in_floats(), network.get_parameters_buffer_size());
}
