// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

// A frozen layer keeps its parameters bit for bit wherever it sits: no
// optimizer step, regularization term or gradient clip reads its gradient, and
// a layer without a backward pass never becomes trainable.

#include "tests/common/pch.h"

#include <cmath>
#include <cstring>
#include <filesystem>
#include <functional>
#include <utility>

#include "opennn/core/configuration.h"
#include "opennn/core/device_backend.h"
#include "opennn/core/json.h"
#include "opennn/core/random_utilities.h"
#include "opennn/dataset/batch.h"
#include "opennn/dataset/tabular_dataset.h"
#include "opennn/models/models.h"
#include "opennn/network/back_propagation.h"
#include "opennn/network/forward_propagation.h"
#include "opennn/network/layers/activation_layer.h"
#include "opennn/network/layers/addition_layer.h"
#include "opennn/network/layers/clamping_layer.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/network/layers/flatten_layer.h"
#include "opennn/network/layers/layer_registry.h"
#include "opennn/network/layers/lstm_layer.h"
#include "opennn/network/layers/non_max_suppression_layer.h"
#include "opennn/network/layers/recurrent_layer.h"
#include "opennn/network/layers/scaling_layer.h"
#include "opennn/network/layers/tokenizer_layer.h"
#include "opennn/network/network.h"
#include "opennn/training/adam.h"
#include "opennn/training/levenberg_marquardt.h"
#include "opennn/training/loss.h"
#include "opennn/training/quasi_newton.h"
#include "opennn/training/sgd.h"
#include "opennn/training/training_context.h"
#include "tests/common/numerical_derivatives.h"
#include "tests/common/test_helpers.h"

#ifndef OPENNN_NO_VISION
#include "opennn/dataset/yolo_dataset.h"
#include "opennn/network/layers/concatenation_layer.h"
#include "opennn/network/layers/convolutional_layer.h"
#include "opennn/network/layers/detection_v8_layer.h"
#include "opennn/network/layers/embedding_layer.h"
#include "opennn/network/layers/grouped_query_attention_layer.h"
#endif

using namespace opennn;
using namespace opennn_test;

namespace
{

using ParameterRange = Network::ParameterRange;

class GradientClipProbe final : public Optimizer
{
public:
    static void clip(BackPropagation& back_propagation, float max_norm)
    {
        clip_gradient_norm(back_propagation, max_norm);
    }
};

// Samples of `input_shape` inputs and `targets_number` targets in [-1, 1], the
// network `build` lays out with Glorot weights, and its mean squared error.
struct Model
{
    TabularDataset dataset;
    Network network;
    unique_ptr<Loss> loss;

    explicit Model(const function<void(Network&)>& build, Index samples_number = 16, Index targets_number = 2,
                   const Shape& input_shape = Shape{3})
        : dataset(samples_number, input_shape, Shape{targets_number})
    {
        dataset.set_data_random();
        dataset.set_data(MatrixR(10.0f * dataset.get_data()));
        dataset.set_sample_roles("Training");
        build(network);
        network.compile();
        network.set_parameters_glorot();
        loss = make_unique<Loss>(&network, &dataset);
        loss->set_error(Loss::Error::MeanSquaredError);
    }

    void freeze(Index layer) { network.get_layer(layer)->set_is_trainable(false); }

    void regularize(float weight)
    {
        loss->set_regularization(Loss::Regularization::L2);
        loss->set_regularization_weight(weight);
    }
};

// The parameters of one training run.
struct Trajectory
{
    VectorR before;
    VectorR after;
};

class FrozenLayersTest : public ::testing::Test
{
protected:
    void TearDown() override { Configuration::instance().set(Device::CPU, Type::FP32); }
};

}

// Dense 3 -> 5 -> 4 -> 2: Tanh, Tanh, Identity.
static void build_chain(Network& network)
{
    network.add_layer(make_unique<opennn::Dense>(Shape{3}, Shape{5}, "Tanh", BatchNormalization::No, "hidden_1"));
    network.add_layer(make_unique<opennn::Dense>(Shape{5}, Shape{4}, "Tanh", BatchNormalization::No, "hidden_2"));
    network.add_layer(make_unique<opennn::Dense>(Shape{4}, Shape{2}, "Identity", BatchNormalization::No, "output"));
}

// The chain with batch normalization in its middle layer.
static void build_normalized_chain(Network& network)
{
    network.add_layer(make_unique<opennn::Dense>(Shape{3}, Shape{5}, "Tanh", BatchNormalization::No, "hidden_1"));
    network.add_layer(make_unique<opennn::Dense>(Shape{5}, Shape{4}, "Tanh", BatchNormalization::Yes, "normalized"));
    network.add_layer(make_unique<opennn::Dense>(Shape{4}, Shape{2}, "Identity", BatchNormalization::No, "output"));
}

// Layer 0 feeds layers 1 and 2; an addition joins them before the output layer.
static void build_branches(Network& network)
{
    const Index stem = network.add_layer(make_unique<opennn::Dense>(Shape{3}, Shape{4}, "Tanh"));
    const Index left = network.add_layer(make_unique<opennn::Dense>(Shape{4}, Shape{4}, "Tanh"), {stem});
    const Index right = network.add_layer(make_unique<opennn::Dense>(Shape{4}, Shape{4}, "Tanh"), {stem});
    const Index sum = network.add_layer(make_unique<Addition>(Shape{4}), {left, right});
    network.add_layer(make_unique<opennn::Dense>(Shape{4}, Shape{2}, "Identity"), {sum});
}

// Layer 0 reaches the addition through a flatten layer, which passes its delta
// back unchanged, and through the Dense layer 2.
static void build_flatten_branch(Network& network)
{
    const Index stem = network.add_layer(make_unique<opennn::Dense>(Shape{3}, Shape{4}, "Tanh"));
    const Index flat = network.add_layer(make_unique<Flatten>(Shape{4}), {stem});
    const Index right = network.add_layer(make_unique<opennn::Dense>(Shape{4}, Shape{4}, "Tanh"), {stem});
    const Index sum = network.add_layer(make_unique<Addition>(Shape{4}), {flat, right});
    network.add_layer(make_unique<opennn::Dense>(Shape{4}, Shape{2}, "Identity"), {sum});
}

// The same with the flatten layer after the Dense layer 1, whose backward then
// folds the flatten layer's delta into layer 0's.
static void build_late_flatten_branch(Network& network)
{
    const Index stem = network.add_layer(make_unique<opennn::Dense>(Shape{3}, Shape{4}, "Tanh"));
    const Index left = network.add_layer(make_unique<opennn::Dense>(Shape{4}, Shape{4}, "Tanh"), {stem});
    const Index flat = network.add_layer(make_unique<Flatten>(Shape{4}), {stem});
    const Index sum = network.add_layer(make_unique<Addition>(Shape{4}), {left, flat});
    network.add_layer(make_unique<opennn::Dense>(Shape{4}, Shape{2}, "Identity"), {sum});
}

// Layer 0 feeds the output layer and a side layer added after it.
static void build_side_branch(Network& network)
{
    const Index stem = network.add_layer(make_unique<opennn::Dense>(Shape{3}, Shape{4}, "Tanh"));
    network.add_layer(make_unique<opennn::Dense>(Shape{4}, Shape{2}, "Identity", BatchNormalization::No, "head"), {stem});
    network.add_layer(make_unique<opennn::Dense>(Shape{4}, Shape{2}, "Identity", BatchNormalization::No, "side"), {stem});
}

static void build_scaling_inside(Network& network)
{
    network.add_layer(make_unique<opennn::Dense>(Shape{3}, Shape{4}, "Tanh"));
    network.add_layer(make_unique<Scaling>(Scaling::Direction::Direct, Shape{4}, "inner_scaling"));
    network.add_layer(make_unique<opennn::Dense>(Shape{4}, Shape{2}, "Identity"));
}

// A trainable activation, which has no parameters, ahead of a batch-normalized layer.
static void build_activation_ahead(Network& network)
{
    network.add_layer(make_unique<opennn::Activation>(Shape{3}, "Tanh"));
    network.add_layer(make_unique<opennn::Dense>(Shape{3}, Shape{4}, "Tanh", BatchNormalization::Yes, "normalized"));
    network.add_layer(make_unique<opennn::Dense>(Shape{4}, Shape{2}, "Identity", BatchNormalization::No, "output"));
}

#ifdef OPENNN_HAS_CUDA

// The chain with ReLU hidden layers.
static void build_relu_chain(Network& network)
{
    network.add_layer(make_unique<opennn::Dense>(Shape{3}, Shape{5}, "ReLU"));
    network.add_layer(make_unique<opennn::Dense>(Shape{5}, Shape{4}, "ReLU"));
    network.add_layer(make_unique<opennn::Dense>(Shape{4}, Shape{2}, "Identity"));
}

// A ReLU layer feeding a one-output layer, which CUDA fuses at compile time.
static void build_relu_head(Network& network)
{
    network.add_layer(make_unique<opennn::Dense>(Shape{3}, Shape{5}, "Tanh"));
    network.add_layer(make_unique<opennn::Dense>(Shape{5}, Shape{4}, "ReLU"));
    network.add_layer(make_unique<opennn::Dense>(Shape{4}, Shape{1}, "Identity"));
}

#endif

#ifndef OPENNN_NO_VISION

// A stem convolution with batch normalization feeding `heads` anchor-free heads
// in sequence, each with a box and a class branch.
static unique_ptr<Network> build_detector(Index heads = 1)
{
    constexpr Index grid = 4;
    constexpr Index channels = 8;
    const Shape feature{grid, grid, channels};

    auto network = make_unique<Network>();
    const Index stem = network->add_layer(make_unique<Convolutional>(
        Shape{32, 32, 3}, Shape{3, 3, 3, channels}, "LeakyReLU", Shape{8, 8}, "Same",
        BatchNormalization::Yes, "stem"));

    for (Index head = 0; head < heads; ++head)
    {
        const string prefix = head == 0 ? "" : "head_" + to_string(head + 1) + "_";
        const Index box_hidden = network->add_layer(make_unique<Convolutional>(
            feature, Shape{3, 3, channels, channels}, "LeakyReLU", Shape{1, 1}, "Same",
            BatchNormalization::Yes, prefix + "box_c1"), {stem});
        const Index box = network->add_layer(make_unique<Convolutional>(
            feature, Shape{1, 1, channels, 4}, "Identity", Shape{1, 1}, "Same",
            BatchNormalization::No, prefix + "box_out"), {box_hidden});
        const Index class_hidden = network->add_layer(make_unique<Convolutional>(
            feature, Shape{3, 3, channels, channels}, "LeakyReLU", Shape{1, 1}, "Same",
            BatchNormalization::Yes, prefix + "cls_c1"), {stem});
        const Index classes = network->add_layer(make_unique<Convolutional>(
            feature, Shape{1, 1, channels, 1}, "Identity", Shape{1, 1}, "Same",
            BatchNormalization::No, prefix + "cls_out"), {class_hidden});
        const Index joined = network->add_layer(make_unique<Concatenation>(
            Shape{grid, grid, 4}, vector<Index>{4, 1}, prefix + "cat"), {box, classes});
        network->add_layer(make_unique<DetectionV8>(Shape{grid, grid, 5}, prefix + "det"), {joined});
    }

    network->compile();
    network->get_parameters_map().setConstant(0.05f);
    return network;
}

#endif

static ParameterRange layer_range(const vector<vector<TensorSpec>>& specs, Index layer)
{
    Index offset = 0;
    for (Index i = 0; i < layer; ++i)
        offset += get_aligned_size(specs[size_t(i)]);
    return {offset, get_aligned_size(specs[size_t(layer)])};
}

static ParameterRange layer_parameters(const Network& network, Index layer)
{
    return layer_range(network.get_parameter_specs(), layer);
}

// The layers other than `frozen` that hold parameters.
static vector<Index> trained_layers(const Network& network, Index frozen)
{
    vector<Index> layers;
    for (Index layer = 0; layer < network.get_layers_number(); ++layer)
        if (layer != frozen && layer_parameters(network, layer).size > 0) layers.push_back(layer);
    return layers;
}

static VectorR host_parameters(Network& network)
{
    const Network::HostAccess on_host(network);
    return as_const(network).get_parameters_map();
}

static VectorR host_states(Network& network)
{
    const auto on_host = Network::HostAccess::for_states(network);
    return Eigen::Map<const VectorR>(as_const(network).get_states_data(), network.get_states_buffer_size());
}

static VectorR segment(const VectorR& values, const ParameterRange& range)
{
    return values.segment(range.offset, range.size);
}

static bool same_bits(const VectorR& left, const VectorR& right, const ParameterRange& range)
{
    return memcmp(left.data() + range.offset, right.data() + range.offset,
                  size_t(range.size) * sizeof(float)) == 0;
}

static bool all_zero(const VectorR& values, const ParameterRange& range)
{
    return (segment(values, range).array() == 0.0f).all();
}

static unique_ptr<Optimizer> make_optimizer(const string& name, Loss& loss)
{
    if (name == "QuasiNewton") return make_unique<QuasiNewton>(&loss);
    if (name == "LevenbergMarquardt") return make_unique<LevenbergMarquardt>(&loss);

    if (name == "SGD")
    {
        auto sgd = make_unique<SGD>(&loss);
        sgd->set_initial_learning_rate(5.0e-2f);
        return sgd;
    }

    auto adam = make_unique<Adam>(&loss);
    adam->set_learning_rate(1.0e-2f);
    return adam;
}

static void configure(Optimizer& optimizer, Index epochs, Index batch_size)
{
    optimizer.set_maximum_epochs(epochs);
    optimizer.set_batch_size(batch_size);
    optimizer.set_shuffle(false);
    optimizer.set_restore_best(false);
    optimizer.set_display(false);
}

// Trains, then checks that the frozen layer kept its bits and every layer in
// `trained` moved. The parameters before and after go to `trajectory`.
static void expect_training_keeps_frozen(Model& model, Optimizer& optimizer, Index frozen,
                                         const vector<Index>& trained, Trajectory* trajectory = nullptr)
{
    const VectorR initial = host_parameters(model.network);
    ASSERT_NO_THROW(optimizer.train());
    const VectorR final_parameters = host_parameters(model.network);

    EXPECT_TRUE(same_bits(initial, final_parameters, layer_parameters(model.network, frozen)))
        << "frozen layer " << frozen << " moved";
    for (const Index layer : trained)
        EXPECT_FALSE(same_bits(initial, final_parameters, layer_parameters(model.network, layer)))
            << "trainable layer " << layer << " kept its parameters";

    if (trajectory) *trajectory = {initial, final_parameters};
}

static vector<ParameterRange> slice_ranges(const BackPropagation& back_propagation)
{
    vector<ParameterRange> extents;
    for (const BackPropagation::GradientSlice& slice : back_propagation.get_gradient_slices())
        extents.push_back({slice.parameter_offset, slice.values.size()});
    return extents;
}

static vector<ParameterRange> context_slices(Model& model, bool joint_gradient_arena)
{
    const TrainingContext context(4, *model.loss, false, nullptr, joint_gradient_arena);
    return slice_ranges(context.backward);
}

static void expect_ranges(const vector<ParameterRange>& actual, const vector<ParameterRange>& expected)
{
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i)
    {
        EXPECT_EQ(actual[i].offset, expected[i].offset) << "range " << i;
        EXPECT_EQ(actual[i].size, expected[i].size) << "range " << i;
    }
}

// The gradient of one joint-arena training pass over every sample, laid out
// as the parameter buffer: zero outside the trained slices.
static VectorR joint_arena_gradient(Model& model)
{
    const Index samples_number = model.dataset.get_samples_number();
    TrainingContext context(samples_number, *model.loss, false, nullptr, true);
    Batch batch(samples_number, &model.dataset, model.network.get_config());
    batch.fill(model.dataset.get_sample_indices("Training"), model.dataset.get_feature_selection());
#ifdef OPENNN_HAS_CUDA
    if (model.network.is_gpu())
    {
        batch.upload_to_device_batch_async(batch, device::get_transfer_stream());
        batch.wait_h2d_complete();
    }
#endif
    model.network.forward_propagate(batch.get_inputs(), context.forward, ForwardPropagationMode::Training);
    model.loss->back_propagate(batch, context.forward, context.backward);

    VectorR gradient = VectorR::Zero(model.network.get_parameters_buffer_size());
    for (const BackPropagation::GradientSlice& slice : context.backward.get_gradient_slices())
        device::copy_async(gradient.data() + slice.parameter_offset, slice.values.get_data(),
                           slice.values.size() * Index(sizeof(float)),
                           device::copy_kind(slice.values.get_device(), Device::CPU));
    return gradient;
}

// The analytic gradient of one layer matches its central differences to 1%,
// or another analytic gradient to `tolerance`. Central differences need a
// gradient well above their rounding noise; another analytic one, any.
static void expect_layer_gradient(const VectorR& analytic, const VectorR& reference,
                                  const Network& network, Index layer,
                                  float tolerance = 1.0e-2f, float minimum_norm = 1.0e-2f)
{
    const ParameterRange range = layer_parameters(network, layer);
    const VectorR expected = segment(reference, range);
    ASSERT_GT(expected.norm(), minimum_norm) << "layer " << layer << " has too small a gradient to compare";
    EXPECT_LT((segment(analytic, range) - expected).norm(), tolerance * expected.norm()) << "layer " << layer;
}

// `action` throws, with every fragment in its message.
static void expect_refused(const function<void()>& action, const vector<string>& fragments)
{
    try
    {
        action();
        ADD_FAILURE() << "nothing was thrown";
    }
    catch (const exception& error)
    {
        const string message = error.what();
        for (const string& fragment : fragments)
            EXPECT_NE(message.find(fragment), string::npos) << "\"" << fragment << "\" is not in: " << message;
    }
}

// Both ways of setting up a training pass refuse the network.
static void expect_setup_refused(Loss& loss, const vector<string>& fragments)
{
    {
        SCOPED_TRACE("BackPropagation");
        expect_refused([&] { const BackPropagation back_propagation(4, loss); }, fragments);
    }
    {
        SCOPED_TRACE("TrainingContext");
        expect_refused([&] { const TrainingContext context(4, loss); }, fragments);
    }
}

TEST_F(FrozenLayersTest, AFrozenFirstLayerKeepsItsParametersUnderL2)
{
    for (const string name : {"Adam", "SGD", "QuasiNewton"})
    {
        SCOPED_TRACE(name);
        Model model(build_chain);
        model.regularize(0.1f);
        model.freeze(0);
        const unique_ptr<Optimizer> optimizer = make_optimizer(name, *model.loss);
        configure(*optimizer, 3, 4);
        expect_training_keeps_frozen(model, *optimizer, 0, {1, 2});
    }
}

// Without regularization the layers ahead of the frozen one move only if the
// delta crosses it.
TEST_F(FrozenLayersTest, AFrozenLayerBetweenTrainableOnesKeepsItsParametersUnderL2)
{
    for (void (*build)(Network&) : {build_chain, build_branches})
        for (const Index samples_number : {Index(16), Index(5)})
            for (const float weight : {0.1f, 0.0f})
                for (const string name : {"Adam", "SGD", "QuasiNewton"})
                {
                    SCOPED_TRACE(string(build == build_chain ? "chain, " : "branches, ")
                                 + to_string(samples_number) + " samples, "
                                 + (weight > 0.0f ? "L2, " : "no regularization, ") + name);
                    Model model(build, samples_number);
                    if (weight > 0.0f) model.regularize(weight);
                    model.freeze(1);
                    const unique_ptr<Optimizer> optimizer = make_optimizer(name, *model.loss);
                    configure(*optimizer, 3, samples_number == 5 ? 2 : 4);
                    expect_training_keeps_frozen(model, *optimizer, 1, trained_layers(model.network, 1));
                }
}

TEST_F(FrozenLayersTest, GradientSlicesCoverOnlyTrainableLayers)
{
    Model model(build_chain);
    const Index total = model.network.get_parameters_buffer_size();
    const ParameterRange first = layer_parameters(model.network, 0);
    const ParameterRange middle = layer_parameters(model.network, 1);
    const ParameterRange last = layer_parameters(model.network, 2);
    ASSERT_EQ(last.offset + last.size, total);

    // Without frozen layers the contiguous gradient is a single slice.
    expect_ranges(context_slices(model, false), {{0, total}});
    expect_ranges(context_slices(model, true), {first, middle, last});
    expect_ranges(model.network.get_parameter_ranges([](Index) { return true; }), {{0, total}});
    expect_ranges(model.network.get_parameter_ranges([](Index) { return false; }), {});

    model.freeze(0);
    expect_ranges(context_slices(model, false), {{middle.offset, total - middle.offset}});
    expect_ranges(context_slices(model, true), {middle, last});

    model.network.get_layer(Index(0))->set_is_trainable(true);
    model.freeze(1);
    expect_ranges(context_slices(model, false), {first, last});
    expect_ranges(context_slices(model, true), {first, last});
    expect_ranges(model.network.get_parameter_ranges([](Index layer) { return layer != 1; }), {first, last});

    // The addition has no parameters, so the right branch and the output layer merge.
    Model branches(build_branches);
    branches.freeze(1);
    const Index branches_total = branches.network.get_parameters_buffer_size();
    const ParameterRange stem = layer_parameters(branches.network, 0);
    const ParameterRange right = layer_parameters(branches.network, 2);
    const ParameterRange output = layer_parameters(branches.network, 4);
    expect_ranges(context_slices(branches, false), {stem, {right.offset, branches_total - right.offset}});
    expect_ranges(context_slices(branches, true), {stem, right, output});
}

TEST_F(FrozenLayersTest, TheGradientCrossesAFrozenLayerBetweenTrainableOnes)
{
    for (void (*build)(Network&) : {build_chain, build_branches})
    {
        SCOPED_TRACE(build == build_chain ? "chain" : "branches");
        Model model(build);
        model.freeze(1);
        const VectorR numerical = calculate_numerical_gradient(*model.loss, 4.0f);
        const VectorR contiguous = calculate_gradient(*model.loss);
        const VectorR joint = joint_arena_gradient(model);

        for (const VectorR* analytic : {&contiguous, &joint})
            for (const Index layer : trained_layers(model.network, 1))
                expect_layer_gradient(*analytic, numerical, model.network, layer);

        // Quasi-Newton reads the whole contiguous gradient.
        EXPECT_TRUE(all_zero(contiguous, layer_parameters(model.network, 1)));
    }
}

// A layer with several consumers adds the delta that a passthrough consumer
// takes from its own consumer, whether or not the other branch is frozen.
TEST_F(FrozenLayersTest, TheDeltaThroughAPassthroughConsumerReachesItsSource)
{
    for (void (*build)(Network&) : {build_flatten_branch, build_late_flatten_branch})
        for (const bool frozen_branch : {false, true})
        {
            const Index branch = build == build_flatten_branch ? 2 : 1;
            SCOPED_TRACE(string(build == build_flatten_branch ? "flatten first" : "flatten last")
                         + (frozen_branch ? ", frozen branch" : ""));
            Model model(build);
            if (frozen_branch) model.freeze(branch);
            const VectorR numerical = calculate_numerical_gradient(*model.loss, 4.0f);
            const VectorR contiguous = calculate_gradient(*model.loss);
            const VectorR joint = joint_arena_gradient(model);

            for (const VectorR* analytic : {&contiguous, &joint})
                for (const Index layer : trained_layers(model.network, frozen_branch ? branch : -1))
                    expect_layer_gradient(*analytic, numerical, model.network, layer);
        }
}

TEST_F(FrozenLayersTest, FlattenRestoresTheOriginalShapeOfTheSummedBranchDelta)
{
    constexpr Index batch = 6;
    Model model([](Network& network)
    {
        network.add_layer(make_unique<opennn::Dense>(Shape{2, 3}, Shape{4}, "Tanh"));
        const Index flat = network.add_layer(make_unique<Flatten>(Shape{2, 4}));
        const Index left = network.add_layer(make_unique<opennn::Dense>(Shape{8}, Shape{4}, "Tanh"), {flat});
        const Index right = network.add_layer(make_unique<opennn::Dense>(Shape{8}, Shape{4}, "Identity"), {flat});
        network.add_layer(make_unique<Addition>(Shape{4}), {left, right});
        network.add_layer(make_unique<opennn::Dense>(Shape{4}, Shape{2}, "Identity"));
    }, batch, 2, Shape{2, 3});
    model.dataset.set_data_constant(1.0f);
    model.network.set_parameters(VectorR::Constant(model.network.get_parameters_buffer_size(), 0.125f));

    const VectorR numerical = calculate_numerical_gradient(*model.loss, 4.0f);
    for (const VectorR& gradient : {calculate_gradient(*model.loss), joint_arena_gradient(model)})
        for (Index layer : trained_layers(model.network, -1))
            expect_layer_gradient(gradient, numerical, model.network, layer);

    const BackPropagation separate(batch, *model.loss);
    const TrainingContext joint(batch, *model.loss, false, nullptr, true);
    for (const BackPropagation* backward : {&separate, &joint.backward})
    {
        const auto& deltas = backward->output_deltas;
        EXPECT_EQ(deltas[0].get_shape(), (Shape{batch, 2, 4}));
        EXPECT_EQ(deltas[1].get_shape(), (Shape{batch, 8}));
        EXPECT_EQ(deltas[0].get_data(), deltas[1].get_data());
    }
}

TEST_F(FrozenLayersTest, TheReportedLossPenalizesOnlyTrainableParameters)
{
    constexpr float weight = 0.5f;

    for (const string name : {"Adam", "QuasiNewton"})
    {
        SCOPED_TRACE(name);
        Model model(build_chain);
        model.regularize(weight);
        model.freeze(0);
        const unique_ptr<Optimizer> optimizer = make_optimizer(name, *model.loss);
        configure(*optimizer, 2, 16);

        TrainingResult result;
        ASSERT_NO_THROW(result = optimizer->train());
        ASSERT_GT(result.training_error_history.size(), 0);

        const VectorR parameters = host_parameters(model.network);
        const ParameterRange frozen = layer_parameters(model.network, 0);
        const ParameterRange trainable{frozen.size, parameters.size() - frozen.size};
        ASSERT_GT(0.5f * weight * segment(parameters, frozen).squaredNorm(), 1.0e-2f);
        const float penalty = 0.5f * weight * segment(parameters, trainable).squaredNorm();

        // Adam reports the epoch's mean error, measured before its updates;
        // Quasi-Newton the error at the parameters it ends with.
        const float error = name == "Adam"
            ? result.training_error_history(result.training_error_history.size() - 1)
            : calculate_numerical_error(*model.loss);
        EXPECT_NEAR(result.loss - error, penalty, 1.0e-4f * max(1.0f, penalty));
    }

    Model model(build_chain);
    model.regularize(weight);
    model.freeze(0);
    const VectorR parameters = host_parameters(model.network);
    const Index total = parameters.size();
    const ParameterRange frozen = layer_parameters(model.network, 0);
    const ParameterRange trainable{frozen.size, total - frozen.size};

    const float penalty = 0.5f * weight * segment(parameters, trainable).squaredNorm();
    EXPECT_NEAR(model.loss->calculate_regularization(parameters), penalty, 1.0e-5f * max(1.0f, penalty));

    VectorR gradient = VectorR::Zero(total);
    model.loss->add_regularization_gradient(TensorView(gradient.data(), Shape{total}));
    EXPECT_TRUE(all_zero(gradient, frozen));
    const VectorR expected = weight * segment(parameters, trainable);
    EXPECT_LT((segment(gradient, trainable) - expected).norm(), 1.0e-6f * expected.norm());

    // A view shorter than the parameter buffer cannot be matched to the layers.
    expect_refused([&] { model.loss->calculate_regularization(VectorR(parameters.head(total - 1))); },
                   {"frozen layers", "needs the whole"});
}

TEST_F(FrozenLayersTest, GradientClippingMeasuresOnlyTrainableLayers)
{
    for (const Index frozen_layer : {Index(0), Index(1)})
        for (const float trainable_norm : {0.5f, 2.0f})
        {
            SCOPED_TRACE("frozen layer " + to_string(frozen_layer)
                         + ", trainable norm " + to_string(trainable_norm));
            Model model(build_chain);
            model.freeze(frozen_layer);
            BackPropagation back_propagation(4, *model.loss);

            const Index total = model.network.get_parameters_buffer_size();
            const ParameterRange frozen = layer_parameters(model.network, frozen_layer);
            VectorMap gradient = back_propagation.gradient.as_vector();
            ASSERT_EQ(gradient.size(), total);
            gradient.setConstant(trainable_norm / sqrt(float(total - frozen.size)));
            gradient.segment(frozen.offset, frozen.size).setConstant(10.0f / sqrt(float(frozen.size)));
            const VectorR before = gradient;

            GradientClipProbe::clip(back_propagation, 1.0f);
            const VectorR after = gradient;

            EXPECT_TRUE(same_bits(before, after, frozen)) << "the clip scaled the frozen layer";
            VectorR trainable_part = after;
            trainable_part.segment(frozen.offset, frozen.size).setZero();
            EXPECT_NEAR(trainable_part.norm(), min(trainable_norm, 1.0f), 1.0e-4f);
            if (trainable_norm < 1.0f)
            {
                EXPECT_TRUE(same_bits(before, after, {0, total}));
            }
        }
}

TEST_F(FrozenLayersTest, LayersWithoutABackwardPassStayFrozen)
{
    vector<pair<string, function<unique_ptr<Layer>()>>> factories = {
        {"Scaling", []() -> unique_ptr<Layer> { return make_unique<Scaling>(Shape{3}); }},
        {"Unscaling", []() -> unique_ptr<Layer>
            { return make_unique<Scaling>(Scaling::Direction::Inverse, Shape{3}); }},
        {"NonMaxSuppression", []() -> unique_ptr<Layer>
            { return make_unique<NonMaxSuppression>(Shape{4, 4, 14}, 2); }},
        {"Tokenizer", []() -> unique_ptr<Layer>
            {
                auto tokenizer = make_unique<Tokenizer>(Shape{4});
                tokenizer->set_vocabulary({"[PAD]", "[UNK]", "[START]", "[END]", "alpha", "beta", "gamma"});
                return tokenizer;
            }}};
#ifndef OPENNN_NO_VISION
    factories.emplace_back("GroupedQueryAttention", []() -> unique_ptr<Layer>
        { return make_unique<GroupedQueryAttention>(Shape{16, 32}, 4, 2, 8); });
#endif

    for (const auto& [name, make] : factories)
    {
        SCOPED_TRACE(name);
        const unique_ptr<Layer> layer = make();
        EXPECT_FALSE(layer->can_train());
        EXPECT_FALSE(layer->get_is_trainable());

        layer->set_is_trainable(true);
        EXPECT_FALSE(layer->get_is_trainable());
        EXPECT_TRUE(layer->get_backward_specs(2).empty());

        Json document;
        layer->to_JSON(document);
        EXPECT_FALSE(read_json_bool(&document[layer->get_name()], "Trainable", true));

        document[layer->get_name()].set("Trainable", true);
        const unique_ptr<Layer> loaded = make();
        loaded->from_JSON(document);
        EXPECT_FALSE(loaded->get_is_trainable());
    }

    // Clamping has a backward pass: it starts frozen and can be unfrozen.
    Clamping clamping(Shape{3});
    EXPECT_TRUE(clamping.can_train());
    EXPECT_FALSE(clamping.get_is_trainable());
    clamping.set_is_trainable(true);
    EXPECT_TRUE(clamping.get_is_trainable());
}

TEST_F(FrozenLayersTest, UnfreezingEveryLayerOfAClassifierLeavesScalingOut)
{
    TabularDataset dataset(16, Shape{2}, Shape{1});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");
    ClassificationNetwork network(Shape{2}, Shape{6}, Shape{1});

    for (const unique_ptr<Layer>& layer : network.get_layers())
        layer->set_is_trainable(true);

    EXPECT_FALSE(network.get_layer(Index(0))->get_is_trainable());
    EXPECT_EQ(network.get_first_trainable_layer_index(), 1);
    EXPECT_EQ(network.get_last_trainable_layer_index(), network.get_layers_number() - 1);

    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);
    Adam adam(&loss);
    adam.set_learning_rate(1.0e-2f);
    configure(adam, 3, 4);

    const VectorR initial = host_parameters(network);
    ASSERT_NO_THROW(adam.train());
    const VectorR final_parameters = host_parameters(network);
    for (const Index layer : trained_layers(network, 0))
        EXPECT_FALSE(same_bits(initial, final_parameters, layer_parameters(network, layer))) << "layer " << layer;
}

// Clamping becomes trainable, so the range reaches it across the unscaling layer.
TEST_F(FrozenLayersTest, UnfreezingEveryLayerOfAnApproximationNetworkIsRefused)
{
    TabularDataset dataset(16, Shape{2}, Shape{1});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");
    ApproximationNetwork network(Shape{2}, Shape{6}, Shape{1});
    ASSERT_EQ(network.get_last_trainable_layer_index(), 2);

    for (const unique_ptr<Layer>& layer : network.get_layers())
        layer->set_is_trainable(true);

    ASSERT_EQ(network.get_last_trainable_layer_index(), network.get_layers_number() - 1);

    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);
    const vector<string> fragments{"unscaling_layer", "has no backward pass"};
    expect_setup_refused(loss, fragments);

    Adam adam(&loss);
    configure(adam, 1, 4);
    expect_refused([&] { adam.train(); }, fragments);
}

TEST_F(FrozenLayersTest, ALayerWithoutABackwardPassInsideTheTrainableRangeIsRefused)
{
    Model model(build_scaling_inside);
    expect_setup_refused(*model.loss, {"inner_scaling", "has no backward pass"});
}

#ifndef OPENNN_NO_VISION

TEST_F(FrozenLayersTest, AGroupedQueryAttentionLayerInsideTheTrainableRangeIsRefused)
{
    Network network;
    network.add_layer(make_unique<opennn::Dense>(Shape{4, 8}, Shape{8}, "Tanh"));
    network.add_layer(make_unique<GroupedQueryAttention>(Shape{4, 8}, 2, 1, 4, 1.0e6f, 1.0e-6f, true,
                                                         "inner_attention"));
    network.add_layer(make_unique<opennn::Dense>(Shape{4, 8}, Shape{2}, "Identity"));
    network.compile();

    Loss loss(&network);
    expect_setup_refused(loss, {"inner_attention", "has no backward pass"});
}

TEST_F(FrozenLayersTest, ATiedProjectionInsideTheTrainableRangeIsRefused)
{
    Network network;
    auto embedding = make_unique<Embedding>(Shape{11, 4}, 6, "embedding");
    const Layer* const source = embedding.get();
    network.add_layer(std::move(embedding));

    auto projection = make_unique<opennn::Dense>(Shape{4, 6}, Shape{11}, "Identity",
                                                 BatchNormalization::No, "tied_output");
    projection->set_use_bias(false);
    projection->set_tied_weight_source(source);
    network.add_layer(std::move(projection));
    network.compile();

    Loss loss(&network);
    expect_setup_refused(loss, {"tied_output", "is a tied projection"});
}

#endif

TEST_F(FrozenLayersTest, TrainingWithNothingTrainableIsRefused)
{
    const vector<string> fragments{"no layer is trainable"};

    Model model(build_chain);
    for (Index layer = 0; layer < model.network.get_layers_number(); ++layer)
        model.freeze(layer);
    ASSERT_EQ(model.network.get_last_trainable_layer_index(), -1);

    expect_setup_refused(*model.loss, fragments);

    Adam adam(model.loss.get());
    configure(adam, 1, 4);
    expect_refused([&] { adam.train(); }, fragments);

#ifndef OPENNN_NO_VISION
    SCOPED_TRACE("detector");
    const unique_ptr<Network> detector = build_detector();
    for (const unique_ptr<Layer>& layer : detector->get_layers())
        layer->set_is_trainable(false);

    Loss detection_loss(detector.get());
    detection_loss.set_error(Loss::Error::Yolo);
    expect_setup_refused(detection_loss, fragments);
#endif
}

// Levenberg-Marquardt updates every parameter. Frozen layers without
// parameters, as in an approximation network, do not stop it.
TEST_F(FrozenLayersTest, LevenbergMarquardtRefusesFrozenLayers)
{
    Model model(build_chain);
    model.freeze(1);
    const unique_ptr<Optimizer> refusing = make_optimizer("LevenbergMarquardt", *model.loss);
    configure(*refusing, 2, 16);
    expect_refused([&] { refusing->train(); }, {"hidden_2", "is frozen"});

    TabularDataset dataset(16, Shape{2}, Shape{1});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");
    ApproximationNetwork network(Shape{2}, Shape{6}, Shape{1});
    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);
    LevenbergMarquardt levenberg_marquardt(&loss);
    configure(levenberg_marquardt, 2, 16);

    const VectorR initial = host_parameters(network);
    ASSERT_NO_THROW(levenberg_marquardt.train());
    EXPECT_FALSE(same_bits(initial, host_parameters(network), {0, initial.size()}));
}

// A frozen layer inside the trainable range runs as in training: it passes the
// delta back and re-estimates its batch statistics.
TEST_F(FrozenLayersTest, AFrozenBatchNormalizationHoleKeepsItsParametersAndUpdatesItsStatistics)
{
    for (const string name : {"Adam", "SGD"})
    {
        SCOPED_TRACE(name);
        Model model(build_normalized_chain);
        model.freeze(1);
        const ParameterRange states = layer_range(model.network.get_state_specs(), 1);
        ASSERT_GT(states.size, 0);
        const VectorR initial_states = host_states(model.network);

        const unique_ptr<Optimizer> optimizer = make_optimizer(name, *model.loss);
        configure(*optimizer, 3, 4);
        expect_training_keeps_frozen(model, *optimizer, 1, {0, 2});

        EXPECT_FALSE(same_bits(initial_states, host_states(model.network), states))
            << "the frozen layer kept its batch statistics";
    }
}

// The range starts at the first trainable layer with parameters, so the frozen
// layer behind the activation runs as in inference.
TEST_F(FrozenLayersTest, TrainableParameterlessLayersAheadOfTheFirstLayerWithParametersRunInInference)
{
    Model model(build_activation_ahead);
    model.freeze(1);
    EXPECT_EQ(model.network.get_first_trainable_layer_index(), 2);
    EXPECT_EQ(model.network.get_last_trainable_layer_index(), 2);

    const ParameterRange states = layer_range(model.network.get_state_specs(), 1);
    ASSERT_GT(states.size, 0);
    const VectorR initial_states = host_states(model.network);

    const unique_ptr<Optimizer> optimizer = make_optimizer("Adam", *model.loss);
    configure(*optimizer, 3, 4);
    expect_training_keeps_frozen(model, *optimizer, 1, {2});

    EXPECT_TRUE(same_bits(initial_states, host_states(model.network), states))
        << "the frozen layer re-estimated its batch statistics";
}

TEST_F(FrozenLayersTest, FreezingAfterTheBackPropagationWasSetIsRefused)
{
    for (const bool freezing : {true, false})
    {
        SCOPED_TRACE(freezing ? "frozen after set" : "unfrozen after set");
        Model model(build_chain);
        if (!freezing) model.freeze(0);

        const Index samples_number = model.dataset.get_samples_number();
        BackPropagation back_propagation(samples_number, *model.loss);

        const Index changed = freezing ? 1 : 0;
        model.network.get_layer(changed)->set_is_trainable(!freezing);

        // Set after the change, so that only the back propagation is stale.
        ForwardPropagation forward_propagation(samples_number, &model.network);
        Batch batch(samples_number, &model.dataset, model.network.get_config());
        batch.fill(model.dataset.get_sample_indices("Training"), model.dataset.get_feature_selection());
        model.network.forward_propagate(batch.get_inputs(), forward_propagation, ForwardPropagationMode::Training);

        expect_refused([&] { model.loss->back_propagate(batch, forward_propagation, back_propagation); },
                       {model.network.get_layer(changed)->get_label(), "was frozen or unfrozen after"});
    }
}

TEST_F(FrozenLayersTest, RestoringTrainabilityRevalidatesOnlyTheMatchingContext)
{
    for (const bool joint : {false, true})
    {
        SCOPED_TRACE(joint ? "joint" : "contiguous");
        Model model(build_chain);
        Layer& middle = *model.network.get_layer(1);
        TrainingContext unfrozen(4, *model.loss, false, nullptr, joint);
        middle.set_is_trainable(false);
        TrainingContext frozen(4, *model.loss, false, nullptr, joint);

        for (const bool trainable : {true, false})
        {
            middle.set_is_trainable(trainable);
            EXPECT_EQ(model.network.get_first_trainable_layer_index(), 0);
            EXPECT_EQ(model.network.get_last_trainable_layer_index(), 2);

            auto& current = trainable ? unfrozen.backward : frozen.backward;
            auto& stale = trainable ? frozen.backward : unfrozen.backward;
            // Even the currently linked buffer must be checked after a change.
            expect_refused([&] { stale.link_parameter_gradients(); }, {middle.get_label()});
            ASSERT_NO_THROW(current.link_parameter_gradients());
            EXPECT_NO_THROW(current.link_parameter_gradients());
            expect_refused([&] { stale.link_parameter_gradients(); }, {middle.get_label()});
        }
    }
}

TEST_F(FrozenLayersTest, ReassigningTheLossRechecksTheNetworkEvenAtTheSameVersion)
{
    Model first(build_chain), second(build_chain);
    first.freeze(1);
    second.freeze(0);
    BackPropagation backward(4, *first.loss);
    first.loss->set_network(&second.network);
    expect_refused([&] { backward.link_parameter_gradients(); }, {"hidden_1", "was frozen or unfrozen after"});
}

// The loss reads the last trainable layer, so a frozen layer after it adds no
// delta to the layer they share.
TEST_F(FrozenLayersTest, AConsumerAfterTheLastTrainableLayerAddsNoDelta)
{
    Model model(build_side_branch);
    model.freeze(2);
    ASSERT_EQ(model.network.get_last_trainable_layer_index(), 1);

    const VectorR numerical = calculate_numerical_gradient(*model.loss, 4.0f);
    const VectorR contiguous = calculate_gradient(*model.loss);
    const VectorR joint = joint_arena_gradient(model);

    for (const VectorR* analytic : {&contiguous, &joint})
    {
        for (const Index layer : {Index(0), Index(1)})
            expect_layer_gradient(*analytic, numerical, model.network, layer);
        EXPECT_TRUE(all_zero(*analytic, layer_parameters(model.network, 2)));
    }
}

// Dense over 5 steps of 3 inputs, then an LSTM, or a Recurrent layer with
// `activation`, of `units` over that 4-feature sequence, then Dense from its
// last step to 2 targets.
static void build_recurrent_hole(Network& network, LayerType type, Index units, const string& activation)
{
    constexpr Index steps = 5;
    network.add_layer(make_unique<opennn::Dense>(Shape{steps, 3}, Shape{4}, "Tanh"));
    if (type == LayerType::LSTM)
        network.add_layer(make_unique<LSTM>(Shape{steps, 4}, Shape{units}));
    else
        network.add_layer(make_unique<Recurrent>(Shape{steps, 4}, Shape{units}, activation));
    network.add_layer(make_unique<opennn::Dense>(Shape{units}, Shape{2}, "Identity"));
}

// With the recurrent layer frozen, both Dense layers get the gradient they get
// with it trainable, in either gradient layout, and on CPU a narrow layer's
// central differences too: the frozen layer passes the delta back. Its own
// gradient stays zero, and an Adam step with L2 keeps its parameters.
static void expect_delta_crosses_frozen_recurrent(LayerType type, Index units, const string& activation = "Tanh")
{
    constexpr Index samples_number = 8;
    Model model([&](Network& network) { build_recurrent_hole(network, type, units, activation); },
                samples_number, 2, Shape{5, 3});
    const bool gpu = model.network.is_gpu();
    // A reduction in another order moves the gradient by rounding: about 2^-8 in BF16.
    const float tolerance = model.network.get_config().training_type == Type::BF16 ? 2.0e-2f
                          : gpu ? 1.0e-4f : 1.0e-5f;
    const VectorR trainable = calculate_gradient(*model.loss);

    model.freeze(1);
    const VectorR contiguous = calculate_gradient(*model.loss);
    const VectorR joint = joint_arena_gradient(model);
    EXPECT_TRUE(all_zero(contiguous, layer_parameters(model.network, 1)));

    const bool central_differences = !gpu && units < 8;
    const VectorR numerical = central_differences ? calculate_numerical_gradient(*model.loss, 4.0f) : VectorR();

    for (const VectorR* frozen : {&contiguous, &joint})
        for (const Index layer : {Index(0), Index(2)})
        {
            expect_layer_gradient(*frozen, trainable, model.network, layer, tolerance, 0.0f);
            if (central_differences) expect_layer_gradient(*frozen, numerical, model.network, layer);
        }

    // The optimizers take the joint arena on CUDA only.
    model.regularize(0.1f);
    for (const bool joint_gradient_arena : gpu ? vector<bool>{false, true} : vector<bool>{false})
    {
        SCOPED_TRACE(joint_gradient_arena ? "joint arena" : "contiguous gradient");
        const unique_ptr<Optimizer> optimizer = make_optimizer("Adam", *model.loss);
        configure(*optimizer, 1, samples_number);
        optimizer->set_joint_gradient_arena(joint_gradient_arena);
        expect_training_keeps_frozen(model, *optimizer, 1, {0, 2});
    }
}

// The CPU LSTM backward runs per-sample kernels below 96 units, GEMMs from
// there and, built with oneDNN, oneDNN's primitive from 128.
TEST_F(FrozenLayersTest, TheGradientCrossesAFrozenRecurrentLayer)
{
    for (const Index units : {Index(4), Index(96), Index(128)})
    {
        SCOPED_TRACE("LSTM of " + to_string(units) + " units");
        expect_delta_crosses_frozen_recurrent(LayerType::LSTM, units);
    }

    SCOPED_TRACE("Recurrent");
    expect_delta_crosses_frozen_recurrent(LayerType::Recurrent, 5);
}

#ifndef OPENNN_NO_VISION

// The warmup before fine-tuning a pretrained detector: L2 regularization, Adam
// with the gradient norm clipped to 1, and the stem frozen or, as in Neural
// Designer, every layer before the first detection layer. That layer has no
// parameters, and the trainable range starts at it because the loss reads it.
TEST_F(FrozenLayersTest, TheYoloWarmupLeavesTheFrozenBackboneUntouched)
{
    TempDir directory("opennn_frozen_warmup_");
    const filesystem::path images = directory.path / "images";
    const filesystem::path labels = directory.path / "labels";
    filesystem::create_directories(images);
    filesystem::create_directories(labels);
    const float centres[4][2] = {{0.375f, 0.375f}, {0.125f, 0.125f}, {0.875f, 0.625f}, {0.125f, 0.875f}};
    for (int i = 0; i < 4; ++i)
    {
        const string name = "image_" + to_string(i);
        write_bmp_24(images / (name + ".bmp"), 32, 32, uint8_t(50 + 50 * i), 50, 200);
        write_label(labels / (name + ".txt"), 0, centres[i][0], centres[i][1], 0.15f, 0.15f);
    }
    write_classes(labels / "classes.names", {"object"});

    YoloDataset dataset;
    dataset.set_display(false);
    dataset.set(images, labels, Shape{32, 32, 3}, 4, 0, {});
    dataset.set_v8_mode(true);
    YoloDataset::AugmentationPolicy no_augmentation;
    no_augmentation.enabled = false;
    dataset.set_augmentation_policy(no_augmentation);
    dataset.set_sample_roles("Training");

    for (const bool up_to_the_first_head : {false, true})
    {
        SCOPED_TRACE(up_to_the_first_head ? "frozen up to the first head" : "frozen stem");
        const unique_ptr<Network> network = build_detector(2);
        const auto& layers = network->get_layers();
        const Index first_head = Index(ranges::find_if(layers, [](const unique_ptr<Layer>& layer)
            { return layer->get_name() == "DetectionV8"; }) - layers.begin());
        ASSERT_LT(first_head, network->get_layers_number() - 1);

        // The layers before `frozen` are frozen.
        const Index frozen = up_to_the_first_head ? first_head : 1;
        for (Index layer = 0; layer < frozen; ++layer)
            network->get_layer(layer)->set_is_trainable(false);
        EXPECT_EQ(network->get_first_trainable_layer_index(), frozen);

        Loss loss(network.get(), &dataset);
        loss.set_error(Loss::Error::Yolo);
        loss.set_regularization("L2");

        const VectorR initial_parameters = host_parameters(*network);
        const VectorR initial_states = host_states(*network);
        ASSERT_GT(layer_range(network->get_state_specs(), 0).size, 0);

        Adam adam(&loss);
        adam.set_learning_rate(1.0e-3f);
        adam.set_gradient_clip_norm(1.0f);
        configure(adam, 5, 4);
        ASSERT_NO_THROW(adam.train());

        const VectorR final_parameters = host_parameters(*network);
        const VectorR final_states = host_states(*network);
        for (Index layer = 0; layer < network->get_layers_number(); ++layer)
        {
            const ParameterRange parameters = layer_parameters(*network, layer);
            if (layer >= frozen)
            {
                EXPECT_TRUE(parameters.size == 0 || !same_bits(initial_parameters, final_parameters, parameters))
                    << "layer " << layer << " did not train";
                continue;
            }
            EXPECT_TRUE(same_bits(initial_parameters, final_parameters, parameters))
                << "frozen layer " << layer << " moved";
            EXPECT_TRUE(same_bits(initial_states, final_states, layer_range(network->get_state_specs(), layer)))
                << "frozen layer " << layer << " re-estimated its batch statistics";
        }
    }

    // The loss reads every head, so the last one cannot be frozen.
    const unique_ptr<Network> network = build_detector(2);
    network->get_layer(network->get_layers_number() - 1)->set_is_trainable(false);
    Loss loss(network.get(), &dataset);
    loss.set_error(Loss::Error::Yolo);
    expect_setup_refused(loss, {"outside the trainable range"});
}

#endif

#ifdef OPENNN_HAS_CUDA

TEST_F(FrozenLayersTest, GraphReplayRejectsAChangeToAnIntermediateLayer)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    Configuration::instance().set(Device::CUDA, Type::FP32);
    Model model(build_chain);
    Adam adam(model.loss.get());
    configure(adam, 2, 4);
    adam.set_cuda_graph(true);
    Index batches = 0;
    adam.post_batch_callback = [&](Network* network)
    {
        ++batches;
        network->get_layer(1)->set_is_trainable(false);
    };

    expect_refused([&] { adam.train(); }, {"hidden_2", "was frozen or unfrozen after"});
    EXPECT_FALSE(adam.get_cuda_graph_capture_failed());
    EXPECT_EQ(batches, 1);
}

// One run on the current CUDA configuration from seed 7, with L2.
static Trajectory train_on_gpu(void (*build)(Network&), Index targets_number, Index frozen,
                               const string& name, bool cuda_graph, bool joint_gradient_arena)
{
    set_seed(7);
    Model model(build, 10, targets_number);
    model.regularize(0.1f);
    model.freeze(frozen);
    const unique_ptr<Optimizer> optimizer = make_optimizer(name, *model.loss);
    configure(*optimizer, 3, 4);
    optimizer->set_cuda_graph(cuda_graph);
    optimizer->set_joint_gradient_arena(joint_gradient_arena);

    Trajectory trajectory;
    expect_training_keeps_frozen(model, *optimizer, frozen, trained_layers(model.network, frozen), &trajectory);
    return trajectory;
}

// Compare the entire parameter buffer, including the alignment gaps.
static void expect_layouts_agree(const auto& train, float tolerance)
{
    Trajectory contiguous;
    {
        SCOPED_TRACE("contiguous gradient");
        contiguous = train(false);
    }
    Trajectory joint;
    {
        SCOPED_TRACE("joint arena");
        joint = train(true);
    }

    ASSERT_GT(contiguous.after.size(), 0);
    ASSERT_EQ(joint.before.size(), contiguous.before.size());
    ASSERT_EQ(joint.after.size(), contiguous.after.size());
    ASSERT_TRUE(same_bits(contiguous.before, joint.before, {0, contiguous.before.size()}))
        << "the runs started from different parameters";

    const float travelled = (contiguous.after - contiguous.before).norm();
    ASSERT_GT(travelled, 0.0f);
    EXPECT_LT((joint.after - contiguous.after).norm(), tolerance * travelled);
}

static void expect_layouts_agree(void (*build)(Network&), Index targets_number, Index frozen,
                                 const string& name, bool cuda_graph, float tolerance)
{
    expect_layouts_agree([&](bool joint)
    {
        return train_on_gpu(build, targets_number, frozen, name, cuda_graph, joint);
    }, tolerance);
}

TEST_F(FrozenLayersTest, FirstOrderOptimizersKeepFrozenLayersOnTheGpu)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";

    for (const Type type : {Type::FP32, Type::BF16})
    {
        if (type == Type::BF16 && device::cuda_compute_capability() < 80) continue;

        for (void (*build)(Network&) : {build_chain, build_relu_chain})
            for (const Index frozen : {Index(0), Index(1)})
                for (const bool cuda_graph : {false, true})
                    for (const string name : {"Adam", "SGD"})
                    {
                        SCOPED_TRACE(string(type == Type::FP32 ? "FP32, " : "BF16, ")
                                     + (build == build_chain ? "Tanh" : "ReLU")
                                     + ", frozen layer " + to_string(frozen)
                                     + (cuda_graph ? ", CUDA graph, " : ", eager, ") + name);
                        Configuration::instance().set(Device::CUDA, type);
                        expect_layouts_agree(build, 2, frozen, name, cuda_graph,
                                             type == Type::FP32 ? 1.0e-3f : 5.0e-2f);
                    }
    }
}

// The joint arena may hold old activations in the alignment gaps. Reproduce
// that between epochs, when the last batch has released its temporary values.
static void dirty_output_gradient_padding(Network& network)
{
    const Index output = network.get_layers_number() - 1;
    const auto& projection = static_cast<const opennn::Dense&>(*network.get_layer(output)).get_projection();
    const TensorView& bias = projection.bias_gradient;
    const TensorView& weights = projection.weight_gradient;
    ASSERT_TRUE(bias.is_cuda() && weights.is_cuda() && bias.is_fp32() && weights.is_fp32());
    ASSERT_GT(bias.size(), 0);
    ASSERT_GT(weights.size(), 0);
    const Index offset = get_aligned_size(bias.size());
    ASSERT_EQ(weights.as<float>(), bias.as<float>() + offset);
    ASSERT_EQ(offset + get_aligned_size(weights.size()), layer_parameters(network, output).size);
    ASSERT_GT(offset, bias.size());
    for (const TensorView& gradient : {bias, weights})
    {
        const Index count = gradient.size();
        const Index gap = get_aligned_size(count) - count;
        if (gap > 0)
            TensorView(gradient.as<float>() + count, Shape{gap}, Type::FP32, Device::CUDA).fill(1024.0f);
    }
}

TEST_F(FrozenLayersTest, FirstOrderUpdatesIgnoreReusedGradientPaddingOnTheGpu)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    Configuration::instance().set(Device::CUDA, Type::FP32);

    void (*build_regression)(Network&) = [](Network& network)
    {
        network.add_layer(make_unique<opennn::Dense>(Shape{8}, Shape{32}, "ReLU"));
        network.add_layer(make_unique<opennn::Dense>(Shape{32}, Shape{1}, "Identity"));
    };

    for (const string name : {"SGD", "Adam"})
        for (const bool graph : {false, true})
        {
            SCOPED_TRACE(name + (graph ? ", CUDA graph" : ", eager"));
            const auto check = [&](void (*build)(Network&), bool regularize, float clip)
            {
                const bool chain = build == build_chain;
                SCOPED_TRACE(string(chain ? "3-5-4-2" : "8-32-1") + (regularize ? ", L2" : "")
                             + (clip > 0.0f ? ", clipped" : ""));
                expect_layouts_agree([&](bool joint)
                {
                    set_seed(7);
                    Model model(build, 10, chain ? 2 : 1, Shape{chain ? 3 : 8});
                    if (chain) model.freeze(1);
                    if (regularize) model.regularize(0.1f);
                    auto optimizer = make_optimizer(name, *model.loss);
                    configure(*optimizer, 3, 4);
                    optimizer->set_cuda_graph(graph);
                    optimizer->set_joint_gradient_arena(joint);
                    optimizer->set_gradient_clip_norm(clip);
                    if (chain && name == "SGD") static_cast<SGD&>(*optimizer).set_momentum(0.9f);
                    if (joint)
                        optimizer->post_epoch_callback = [](Index epoch, float, float, Network* network)
                        {
                            if (epoch == 0) dirty_output_gradient_padding(*network);
                        };

                    const VectorR before = host_parameters(model.network);
                    EXPECT_EQ(optimizer->train().get_epochs_number(), 3);
                    EXPECT_FALSE(optimizer->get_cuda_graph_capture_failed());
                    return Trajectory{before, host_parameters(model.network)};
                }, 1.0e-3f);
            };
            check(build_regression, false, 0.0f);
            check(build_chain, false, 0.0f);
            check(build_chain, true, 0.1f);
        }
}

// The ReLU layer is fused into the one-output layer at compile time and frozen afterwards.
TEST_F(FrozenLayersTest, AFusedReluProducerFrozenAfterCompileIsAHoleInTheJointArena)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    Configuration::instance().set(Device::CUDA, Type::FP32);

    {
        const Model compiled(build_relu_head, 10, 1);
        ASSERT_TRUE(static_cast<const opennn::Dense&>(*compiled.network.get_layer(Index(2)))
                        .single_output_relu_fusion_wired());
    }

    for (const bool cuda_graph : {false, true})
    {
        SCOPED_TRACE(cuda_graph ? "CUDA graph" : "eager");
        expect_layouts_agree(build_relu_head, 1, 1, "Adam", cuda_graph, 1.0e-3f);
    }
}

// cuDNN runs the LSTM and the Tanh recurrent layer, the layer's own kernels the
// Sigmoid one. Without TF32 every fp32 product is full fp32, whichever kernel
// serves it. A cuDNN without BF16 recurrent layers rejects a BF16 LSTM and
// leaves the Tanh layer to the layer's own kernels.
TEST_F(FrozenLayersTest, TheGradientCrossesAFrozenRecurrentLayerOnTheGpu)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";

    const bool tf32 = device::allow_tf32();
    const ScopeExit restore_tf32([=] { device::set_allow_tf32(tf32); });
    device::set_allow_tf32(false);

    for (const Type type : {Type::FP32, Type::BF16})
    {
        if (type == Type::BF16 && device::cuda_compute_capability() < 80) continue;

        SCOPED_TRACE(type == Type::FP32 ? "FP32" : "BF16");
        Configuration::instance().set(Device::CUDA, type);

        if (type == Type::FP32 || cudnn_rnn_supports_bf16())
        {
            SCOPED_TRACE("LSTM");
            expect_delta_crosses_frozen_recurrent(LayerType::LSTM, 4);
        }

        for (const char* activation : {"Tanh", "Sigmoid"})
        {
            SCOPED_TRACE(string("Recurrent ") + activation);
            expect_delta_crosses_frozen_recurrent(LayerType::Recurrent, 5, activation);
        }
    }
}

#endif
