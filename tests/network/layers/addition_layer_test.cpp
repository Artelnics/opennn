// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"
#include "tests/common/numerical_derivatives.h"

#include "opennn/core/configuration.h"
#include "opennn/core/json.h"
#include "opennn/core/tensor_types.h"
#include "opennn/network/layers/addition_layer.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/network/layers/flatten_layer.h"
#include "opennn/dataset/tabular_dataset.h"
#include "opennn/network/network.h"
#include "opennn/training/loss.h"

using namespace opennn;

TEST(AdditionLayerTest, DefaultConstructor)
{
    Addition addition_layer;

    EXPECT_EQ(addition_layer.get_name(), "Addition");
    EXPECT_EQ(addition_layer.get_sources_number(), 2);
}

TEST(AdditionLayerTest, GeneralConstructor)
{
    const Shape input_shape{4, 3};

    Addition addition_layer(input_shape, "residual_add", 3);

    EXPECT_EQ(addition_layer.get_name(), "Addition");
    EXPECT_EQ(addition_layer.get_label(), "residual_add");
    EXPECT_EQ(addition_layer.get_sources_number(), 3);
    EXPECT_EQ(addition_layer.get_input_shape(), input_shape);
    EXPECT_EQ(addition_layer.get_output_shape(), input_shape);
}

TEST(AdditionLayerTest, OutputShapeMatchesInputShapeRank3)
{
    const Shape input_shape{5, 5, 8};

    Addition addition_layer(input_shape);

    EXPECT_EQ(addition_layer.get_output_shape(), input_shape);
    EXPECT_EQ(addition_layer.get_output_shape().size(), 5 * 5 * 8);
}

TEST(AdditionLayerTest, BackwardSpecsCountMatchesInputsNumber)
{
    const Index batch_size = 7;
    const Index inputs_number = 3;

    Addition addition_layer(Shape{4, 2}, "", inputs_number);

    const vector<TensorSpec> backward_specs = addition_layer.get_backward_specs(batch_size);

    EXPECT_EQ(ssize(backward_specs), inputs_number);

    for (const TensorSpec& spec : backward_specs)
    {
        const Shape& shape = spec.shape;
        ASSERT_EQ(shape.get_rank(), 3);
        EXPECT_EQ(shape[0], batch_size);
        EXPECT_EQ(shape[1], 4);
        EXPECT_EQ(shape[2], 2);
    }
}

TEST(AdditionLayerTest, ForwardPropagateSumsTwoInputs)
{
    const Index batch_size = 2;
    const Index rows = 3;
    const Index cols = 2;
    const Index sample_size = rows * cols;
    const Index total = batch_size * sample_size;

    Network network;
    network.add_layer(make_unique<Addition>(Shape{rows, cols}, "add", 2),
                             {-1, -2});
    network.compile();

    Tensor3 input_a(batch_size, rows, cols);
    Tensor3 input_b(batch_size, rows, cols);

    for (Index i = 0; i < total; ++i)
    {
        input_a.data()[i] = float(i);
        input_b.data()[i] = float(2 * i + 1);
    }

    ForwardPropagation forward_propagation(batch_size, &network);

    vector<TensorView> input_views = {
        TensorView(input_a.data(), {batch_size, rows, cols}),
        TensorView(input_b.data(), {batch_size, rows, cols})
    };

    network.forward_propagate(input_views, forward_propagation, ForwardPropagationMode::Inference);

    const TensorView output_view = forward_propagation.get_outputs();

    ASSERT_EQ(output_view.get_shape().get_rank(), 3);
    EXPECT_EQ(output_view.get_shape()[0], batch_size);
    EXPECT_EQ(output_view.get_shape()[1], rows);
    EXPECT_EQ(output_view.get_shape()[2], cols);
    EXPECT_EQ(output_view.size(), total);

    const float* output_data = output_view.as<type>();

    for (Index i = 0; i < total; ++i)
        EXPECT_NEAR(output_data[i], input_a.data()[i] + input_b.data()[i], 1.0e-5f);
}

TEST(AdditionLayerTest, ForwardPropagateSumsThreeInputs)
{
    const Index batch_size = 2;
    const Index rows = 2;
    const Index cols = 2;
    const Index sample_size = rows * cols;
    const Index total = batch_size * sample_size;

    Network network;
    network.add_layer(make_unique<Addition>(Shape{rows, cols}, "add3", 3),
                             {-1, -2, -3});
    network.compile();

    Tensor3 input_a(batch_size, rows, cols);
    Tensor3 input_b(batch_size, rows, cols);
    Tensor3 input_c(batch_size, rows, cols);
    input_a.setConstant(1.0f);
    input_b.setConstant(2.0f);
    input_c.setConstant(4.0f);

    ForwardPropagation forward_propagation(batch_size, &network);

    vector<TensorView> input_views = {
        TensorView(input_a.data(), {batch_size, rows, cols}),
        TensorView(input_b.data(), {batch_size, rows, cols}),
        TensorView(input_c.data(), {batch_size, rows, cols})
    };

    network.forward_propagate(input_views, forward_propagation, ForwardPropagationMode::Inference);

    const TensorView output_view = forward_propagation.get_outputs();

    ASSERT_EQ(output_view.size(), total);

    const float* output_data = output_view.as<type>();

    for (Index i = 0; i < total; ++i)
        EXPECT_NEAR(output_data[i], 7.0f, 1.0e-5f);
}

TEST(AdditionLayerTest, BackwardSkipsUnusedMiddleInput)
{
    const Shape shape{1, 1, 2};
    Network network;
    network.add_layer(make_unique<Addition>(Shape{1, 2}, "sum", 3), {-1, -2, -3});
    network.compile();
    Loss loss(&network, nullptr);
    BackPropagation bp(1, loss);
    ForwardPropagation fp;

    Tensor3 delta(1, 1, 2), first(1, 1, 2), third(1, 1, 2);
    delta.data()[0] = 2.0f;
    delta.data()[1] = -3.0f;
    first.setZero();
    third.setZero();

    bp.output_deltas[0] = TensorView(delta.data(), shape);
    bp.slots[0] = {TensorView{}, TensorView(first.data(), shape), TensorView{}, TensorView(third.data(), shape)};
    network.get_layer(0)->back_propagate(fp, bp, 0);

    for (Index i = 0; i < delta.size(); ++i)
    {
        EXPECT_EQ(first.data()[i], delta.data()[i]);
        EXPECT_EQ(third.data()[i], delta.data()[i]);
    }
}

TEST(AdditionLayerTest, ResidualBackwardGradientMatchesNumerical)
{
    const Index samples_number = 5;
    const Index sequence_length = 3;
    const Index embedding_dimension = 4;

    const Shape input_shape{sequence_length, embedding_dimension};
    const Index targets_number = 2;

    TabularDataset dataset(samples_number, input_shape, {targets_number});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    Network network;

    const Index dense_index = network.add_layer(make_unique<opennn::Dense>(input_shape, Shape{embedding_dimension}, "Identity"),
                                                       {-1});

    const Index addition_index = network.add_layer(make_unique<Addition>(input_shape, "residual_add", 2),
                                                          {dense_index, -1});

    network.add_layer(make_unique<Flatten>(network.get_layer(addition_index)->get_output_shape()),
                             {addition_index});

    network.add_layer(make_unique<opennn::Dense>(network.get_output_shape(), Shape{targets_number}, "Identity"));

    network.compile();
    network.set_parameters_random();

    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);

    const type error = calculate_numerical_error(loss);
    EXPECT_GE(error, 0);

    const VectorR gradient = calculate_gradient(loss);
    const VectorR numerical_gradient = calculate_numerical_gradient(loss);

    EXPECT_LT((gradient - numerical_gradient).array().abs().maxCoeff(), type(1.0e-3));
}


// Two Dense branches of one trunk merged by an Addition, with the given
// sources, and when merge_twice merged again with branch_b. The gradient must
// match the numerical one whatever deltas the planner shares; returns, for
// each merge, whether its two inputs share one delta.
static vector<bool> merged_branches_share_deltas(const vector<Index>& merge_sources,
                                                 bool merge_twice)
{
    Configuration::instance().set(Device::CPU, Type::FP32);

    const Index samples_number = 6;
    const Shape branch_shape{2, 4};

    TabularDataset dataset(samples_number, Shape{2, 5}, {3});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    Network network;
    network.add_layer(make_unique<opennn::Dense>(Shape{2, 5}, Shape{4}, "Tanh"), {-1});
    network.add_layer(make_unique<opennn::Dense>(branch_shape, Shape{4}, "Tanh", BatchNormalization::No, "branch_a"), {0});
    network.add_layer(make_unique<opennn::Dense>(branch_shape, Shape{4}, "Identity", BatchNormalization::No, "branch_b"), {0});

    vector<Index> merges{network.add_layer(make_unique<Addition>(branch_shape, "merge", 2), merge_sources)};
    if (merge_twice)
        merges.push_back(network.add_layer(make_unique<Addition>(branch_shape, "merge_again", 2), {merges[0], 2}));

    network.add_layer(make_unique<Flatten>(branch_shape), {merges.back()});
    network.add_layer(make_unique<opennn::Dense>(Shape{8}, Shape{3}, "Identity"));
    network.compile();
    network.set_parameters_random();

    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);

    const VectorR gradient = calculate_gradient(loss);
    const VectorR numerical_gradient = calculate_numerical_gradient(loss);

    Index worst = 0;
    const float difference = (gradient - numerical_gradient).array().abs().maxCoeff(&worst);
    EXPECT_LT(difference, type(1.0e-3))
        << "parameter " << worst << " analytical " << gradient(worst)
        << " numerical " << numerical_gradient(worst);

    const BackPropagation back_propagation(samples_number, loss);

    vector<bool> shared;
    for (const Index merge : merges)
    {
        const auto& slots = back_propagation.slots[size_t(merge)];
        shared.push_back(slots[1].get_data() == slots[2].get_data());
    }
    return shared;
}

TEST(AdditionLayerTest, SharesTheResidualDeltaWhicheverSourceComesFirst)
{
    EXPECT_EQ(merged_branches_share_deltas({1, 2}, false), vector<bool>{true});
    EXPECT_EQ(merged_branches_share_deltas({2, 1}, false), vector<bool>{true});
}

// branch_b's delta sums those of both merges, so the first merge keeps its
// inputs' deltas apart; the second, whose later source is the first merge,
// shares them.
TEST(AdditionLayerTest, KeepsDeltasApartWhenTheLaterSourceFansOut)
{
    EXPECT_EQ(merged_branches_share_deltas({1, 2}, true), (vector<bool>{false, true}));
}

TEST(AdditionLayerTest, RejectsASingleInputFromJson)
{
    Addition addition_layer(Shape{2, 3});
    const Json json = Json::parse(R"({"InputsNumber": 1})");

    EXPECT_ANY_THROW(addition_layer.read_JSON_body(&json));
    EXPECT_EQ(addition_layer.get_sources_number(), 2);
}
