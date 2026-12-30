// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

// A frozen layer between trainable ones passes the delta back and computes no
// gradient of its own: the other layers get the gradient they get with it
// trainable, in either gradient layout, its part of the gradient stays zero,
// and an Adam or quasi-Newton step keeps its parameters. A frozen layer that
// reads only from outside the trainable range has no backward slots, so its
// backward returns at once. The LSTM and Recurrent layers between trainable
// ones are checked in frozen_layers_test.cpp.

#include "tests/common/pch.h"

#include <cstring>
#include <functional>

#include "opennn/core/configuration.h"
#include "opennn/core/device_backend.h"
#include "opennn/core/random_utilities.h"
#include "opennn/dataset/batch.h"
#include "opennn/dataset/tabular_dataset.h"
#include "opennn/network/back_propagation.h"
#include "opennn/network/forward_propagation.h"
#include "opennn/network/layers/addition_layer.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/network/layers/lstm_layer.h"
#include "opennn/network/layers/recurrent_layer.h"
#include "opennn/network/network.h"
#include "opennn/training/adam.h"
#include "opennn/training/loss.h"
#include "opennn/training/quasi_newton.h"
#include "opennn/training/training_context.h"
#include "tests/common/numerical_derivatives.h"

#ifndef OPENNN_NO_VISION
#include "opennn/network/layers/c2psa_layer.h"
#include "opennn/network/layers/convolutional_layer.h"
#include "opennn/network/layers/embedding_layer.h"
#include "opennn/network/layers/flatten_layer.h"
#include "opennn/network/layers/multihead_attention_layer.h"
#include "opennn/network/layers/normalization_layer_3d.h"
#endif

using namespace opennn;

namespace
{

using ParameterRange = Network::ParameterRange;
using Builder = function<void(Network&)>;
using LayerFactory = function<unique_ptr<Layer>()>;

// Eight samples of `input_shape` inputs in [-1, 1], or of token ids from 1 to
// `vocabulary` - 1 when it is set, `targets_number` targets, the network
// `build` lays out with Glorot weights, and its mean squared error.
struct Model
{
    static constexpr Index samples_number = 8;

    TabularDataset dataset;
    Network network;
    unique_ptr<Loss> loss;

    Model(const Builder& build, const Shape& input_shape, Index targets_number = 2, Index vocabulary = 0)
        : dataset(samples_number, input_shape, Shape{targets_number})
    {
        set_seed(5);
        dataset.set_data_random();
        if (vocabulary > 0)
        {
            MatrixR data = dataset.get_data();
            for (Index sample = 0; sample < samples_number; ++sample)
                for (Index token = 0; token < input_shape.size(); ++token)
                    data(sample, token) = float(1 + (3 * sample + 5 * token) % (vocabulary - 1));
            dataset.set_data(std::move(data));
        }
        dataset.set_sample_roles("Training");
        build(network);
        network.compile();
        network.set_parameters_glorot();
        loss = make_unique<Loss>(&network, &dataset);
        loss->set_error(Loss::Error::MeanSquaredError);
    }
};

class FrozenHoleSkipTest : public ::testing::Test
{
protected:
    void TearDown() override { Configuration::instance().set(Device::CPU, Type::FP32); }
};

}

static ParameterRange layer_parameters(const Network& network, Index layer)
{
    const vector<vector<TensorSpec>> specs = network.get_parameter_specs();
    Index offset = 0;
    for (Index i = 0; i < layer; ++i)
        offset += get_aligned_size(specs[size_t(i)]);
    return {offset, get_aligned_size(specs[size_t(layer)])};
}

static VectorR segment(const VectorR& values, const ParameterRange& range)
{
    return values.segment(range.offset, range.size);
}

static bool all_zero(const VectorR& values, const ParameterRange& range)
{
    return (segment(values, range).array() == 0.0f).all();
}

static bool same_bits(const VectorR& left, const VectorR& right, const ParameterRange& range)
{
    return memcmp(left.data() + range.offset, right.data() + range.offset,
                  size_t(range.size) * sizeof(float)) == 0;
}

static VectorR host_parameters(Network& network)
{
    const Network::HostAccess on_host(network);
    return as_const(network).get_parameters_map();
}

static VectorR host_gradient(const Buffer& gradient)
{
    VectorR values(gradient.size_in_floats());
    device::copy_async(values.data(), gradient.data(), gradient.byte_size(),
                       device::copy_kind(gradient.get_device(), Device::CPU));
    if (gradient.get_device() == Device::CUDA) device::synchronize();
    return values;
}

// Every training sample, on the network's device.
static void fill_training_batch(Model& model, Batch& batch)
{
    batch.fill(model.dataset.get_sample_indices("Training"), model.dataset.get_feature_selection());
#ifdef OPENNN_HAS_CUDA
    if (model.network.is_gpu())
    {
        batch.upload_to_device_batch_async(batch, device::get_transfer_stream());
        batch.wait_h2d_complete();
    }
#endif
}

// The gradient of one joint-arena training pass over every sample, laid out
// as the parameter buffer: zero outside the trained slices.
static VectorR joint_arena_gradient(Model& model)
{
    TrainingContext context(Model::samples_number, *model.loss, false, nullptr, true);
    Batch batch(Model::samples_number, &model.dataset,
                model.network.get_batch_config(model.dataset.get_input_source_index()));
    fill_training_batch(model, batch);
    model.network.forward_propagate(batch.get_inputs(), context.forward, ForwardPropagationMode::Training);
    model.loss->back_propagate(batch, context.forward, context.backward);

    VectorR gradient = VectorR::Zero(model.network.get_parameters_buffer_size());
    for (const BackPropagation::GradientSlice& slice : context.backward.get_gradient_slices())
        device::copy_async(gradient.data() + slice.parameter_offset, slice.values.get_data(),
                           slice.values.size() * Index(sizeof(float)),
                           device::copy_kind(slice.values.get_device(), Device::CPU));
    if (model.network.is_gpu()) device::synchronize();
    return gradient;
}

// One epoch of `optimizer` over every sample keeps the hole's parameters bit
// for bit and moves every layer in `trained`.
static void expect_epoch_keeps_hole(Model& model, Optimizer& optimizer, Index hole, const vector<Index>& trained)
{
    optimizer.set_maximum_epochs(1);
    optimizer.set_batch_size(Model::samples_number);
    optimizer.set_shuffle(false);
    optimizer.set_restore_best(false);
    optimizer.set_display(false);

    const VectorR before = host_parameters(model.network);
    ASSERT_NO_THROW(optimizer.train());
    const VectorR after = host_parameters(model.network);
    EXPECT_TRUE(same_bits(before, after, layer_parameters(model.network, hole))) << "the frozen layer moved";
    for (const Index layer : trained)
        EXPECT_FALSE(same_bits(before, after, layer_parameters(model.network, layer)))
            << "layer " << layer << " kept its parameters";
}

// Freezes layer `hole`, unless it was frozen before compile; then
// `trainable_gradient` is the gradient of the same network compiled with it
// trainable. Every other layer with parameters gets the gradient it gets with
// the hole trainable, in either gradient layout, and the hole's part of the
// gradient is zero. Adam steps along the trained slices alone, so it keeps the
// hole's parameters whatever that part holds; quasi-Newton, on the CPU, steps
// along the whole gradient, so it keeps them only while that part is zero. A
// dead hole, which reads only from outside the trainable range, has no backward
// specs, so no backward slot past its output delta's, and its backward returns
// at once.
static void expect_hole(Model& model, Index hole, bool dead, const VectorR* trainable_gradient = nullptr)
{
    Network& network = model.network;
    const bool gpu = network.is_gpu();
    // Another product or reduction order moves a gradient by rounding: about 2^-8 in BF16.
    const float tolerance = network.get_config().training_type == Type::BF16 ? 2.0e-2f
                          : gpu ? 1.0e-4f : 1.0e-5f;

    const VectorR reference = trainable_gradient ? *trainable_gradient : calculate_gradient(*model.loss);
    network.get_layer(hole)->set_is_trainable(false);
    ASSERT_EQ(network.get_backward_specs(Model::samples_number)[size_t(hole)].empty(), dead);
    ASSERT_EQ(BackPropagation(Model::samples_number, *model.loss).slots[size_t(hole)].size() == 1, dead);

    const VectorR contiguous = calculate_gradient(*model.loss);
    const VectorR joint = joint_arena_gradient(model);
    EXPECT_TRUE(all_zero(contiguous, layer_parameters(network, hole))) << "the frozen layer has a gradient";

    vector<Index> trained;
    for (Index layer = 0; layer < network.get_layers_number(); ++layer)
        if (layer != hole && layer_parameters(network, layer).size > 0) trained.push_back(layer);
    ASSERT_FALSE(trained.empty());

    for (const VectorR* frozen : {&contiguous, &joint})
        for (const Index layer : trained)
        {
            const VectorR expected = segment(reference, layer_parameters(network, layer));
            ASSERT_GT(expected.norm(), 0.0f) << "layer " << layer << " has no gradient to compare";
            EXPECT_LT((segment(*frozen, layer_parameters(network, layer)) - expected).norm(),
                      tolerance * expected.norm()) << "layer " << layer;
        }

    // The optimizers take the joint arena on CUDA only.
    for (const bool joint_gradient_arena : gpu ? vector<bool>{false, true} : vector<bool>{false})
    {
        SCOPED_TRACE(joint_gradient_arena ? "Adam, joint arena" : "Adam, contiguous gradient");
        Adam adam(model.loss.get());
        adam.set_learning_rate(1.0e-2f);
        adam.set_joint_gradient_arena(joint_gradient_arena);
        expect_epoch_keeps_hole(model, adam, hole, trained);
    }

    if (gpu) return;

    SCOPED_TRACE("quasi-Newton");
    QuasiNewton quasi_newton(model.loss.get());
    expect_epoch_keeps_hole(model, quasi_newton, hole, trained);
}

// CUDA in FP32 without TF32, so that every fp32 product is full fp32 whichever
// kernel serves it, and from compute capability 8.0 in BF16, when there is a
// device.
static void for_each_gpu_configuration(const function<void(Type)>& check)
{
    if (!device::has_cuda_device()) return;

    const bool tf32 = device::allow_tf32();
    const ScopeExit restore_tf32([=] { device::set_allow_tf32(tf32); });
    device::set_allow_tf32(false);

    for (const Type type : {Type::FP32, Type::BF16})
    {
        if (type == Type::BF16 && device::cuda_compute_capability() < 80) continue;

        SCOPED_TRACE(type == Type::FP32 ? "CUDA FP32" : "CUDA BF16");
        Configuration::instance().set(Device::CUDA, type);
        check(type);
    }
}

static void for_each_configuration(const function<void(Type)>& check)
{
    {
        SCOPED_TRACE("CPU");
        Configuration::instance().set(Device::CPU, Type::FP32);
        check(Type::FP32);
    }
    for_each_gpu_configuration(check);
}

// A cuDNN without BF16 recurrent layers rejects a BF16 LSTM.
static bool lstm_runs_in(Type type)
{
#ifdef OPENNN_HAS_CUDA
    return type == Type::FP32 || cudnn_rnn_supports_bf16();
#else
    return type == Type::FP32;
#endif
}

// Dense 3 -> 5 -> 4 -> `outputs`: Tanh, then `activation`, with batch
// normalization or gated when asked, then Identity.
static void build_dense_chain(Network& network, const string& activation,
                              BatchNormalization normalization = BatchNormalization::No,
                              bool gated = false, Index outputs = 2)
{
    network.add_layer(make_unique<opennn::Dense>(Shape{3}, Shape{5}, "Tanh"));
    auto middle = make_unique<opennn::Dense>(Shape{5}, Shape{4}, activation, normalization);
    if (gated) middle->set_gated(true);
    network.add_layer(std::move(middle));
    network.add_layer(make_unique<opennn::Dense>(Shape{4}, Shape{outputs}, "Identity"));
}

// A Dense layer from the output of `layer` to 2 targets, through a flatten
// layer when that output has more than one dimension.
static void add_dense_head(Network& network, Index layer)
{
    Shape shape = network.get_layer(layer)->get_output_shape();
#ifndef OPENNN_NO_VISION
    if (shape.get_rank() > 1)
    {
        layer = network.add_layer(make_unique<Flatten>(shape), {layer});
        shape = Shape{shape.size()};
    }
#endif
    network.add_layer(make_unique<opennn::Dense>(shape, Shape{2}, "Identity"), {layer});
}

// Layers 0 and 1, which `make_branch` builds, both over the network input; an
// addition of their outputs; a Dense head.
static void build_twin_branches(Network& network, const LayerFactory& make_branch)
{
    const Index left = network.add_layer(make_branch(), {-1});
    const Index right = network.add_layer(make_branch(), {-1});
    const Shape output = network.get_layer(left)->get_output_shape();
    add_dense_head(network, network.add_layer(make_unique<Addition>(output), {left, right}));
}

TEST_F(FrozenHoleSkipTest, DenseHolesPassTheDeltaBack)
{
    for_each_configuration([](Type)
    {
        for (const BatchNormalization normalization : {BatchNormalization::No, BatchNormalization::Yes})
        {
            SCOPED_TRACE(normalization == BatchNormalization::Yes ? "batch normalization" : "Tanh");
            Model model([&](Network& network) { build_dense_chain(network, "Tanh", normalization); }, Shape{3});
            expect_hole(model, 1, false);
        }

        SCOPED_TRACE("gated");
        Model model([](Network& network) { build_dense_chain(network, "Identity", BatchNormalization::No, true); },
                    Shape{3});
        expect_hole(model, 1, false);
    });
}

// On CUDA a Dense layer's ReLU goes back fused with its bias reduction, and a
// one-output layer wired after it at compile time takes the derivative into
// its own product. Frozen after compile, the ReLU layer gets no bias gradient
// either way.
TEST_F(FrozenHoleSkipTest, FusedReluHolesPassTheDeltaBackOnTheGpu)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";

    for_each_gpu_configuration([](Type type)
    {
        for (const Index outputs : {Index(2), Index(1)})
        {
            SCOPED_TRACE(to_string(outputs) + " outputs");
            Model model([&](Network& network)
                        { build_dense_chain(network, "ReLU", BatchNormalization::No, false, outputs); },
                        Shape{3}, outputs);
            if (outputs == 1 && type == Type::FP32)
                ASSERT_TRUE(static_cast<const opennn::Dense&>(*model.network.get_layer(Index(2)))
                                .single_output_relu_fusion_wired());
            expect_hole(model, 1, false);
        }
    });
}

// Dense 3 -> 8 -> 64 -> `outputs`: Tanh, ReLU, Identity. On CUDA in BF16 the
// ReLU layer's 8 inputs and 64 outputs take the small-K kernel, which writes
// its ReLU mask.
static void build_relu_chain(Network& network, Index outputs)
{
    network.add_layer(make_unique<opennn::Dense>(Shape{3}, Shape{8}, "Tanh"));
    network.add_layer(make_unique<opennn::Dense>(Shape{8}, Shape{64}, "ReLU"));
    network.add_layer(make_unique<opennn::Dense>(Shape{64}, Shape{outputs}, "Identity"));
}

// Frozen before compile, a ReLU layer keeps no mask and no one-output layer is
// wired to take its derivative, so its own backward applies it. The same
// network compiled with it trainable gives the reference.
TEST_F(FrozenHoleSkipTest, ReluHolesFrozenBeforeCompilePassTheDeltaBack)
{
    for_each_configuration([](Type)
    {
        for (const Index outputs : {Index(2), Index(1)})
        {
            SCOPED_TRACE(to_string(outputs) + " outputs");
            const Builder build = [=](Network& network) { build_relu_chain(network, outputs); };
            Model trainable(build, Shape{3}, outputs);
            Model model([&](Network& network)
                        {
                            build(network);
                            network.get_layer(Index(1))->set_is_trainable(false);
                        }, Shape{3}, outputs);
            ASSERT_FALSE(static_cast<const opennn::Dense&>(*model.network.get_layer(Index(2)))
                             .single_output_relu_fusion_wired());
            model.network.set_parameters(host_parameters(trainable.network));
            const VectorR reference = calculate_gradient(*trainable.loss);
            expect_hole(model, 1, false, &reference);
        }
    });
}

TEST_F(FrozenHoleSkipTest, DeadHolesRunNoBackward)
{
    for_each_configuration([](Type type)
    {
        {
            SCOPED_TRACE("Dense");
            Model model([](Network& network)
                        { build_twin_branches(network, [] { return make_unique<opennn::Dense>(Shape{3}, Shape{4}); }); },
                        Shape{3});
            expect_hole(model, 1, true);
        }

        if (lstm_runs_in(type))
        {
            SCOPED_TRACE("LSTM");
            Model model([](Network& network)
                        { build_twin_branches(network, [] { return make_unique<LSTM>(Shape{5, 3}, Shape{4}); }); },
                        Shape{5, 3});
            expect_hole(model, 1, true);
        }

        SCOPED_TRACE("Recurrent");
        Model model([](Network& network)
                    { build_twin_branches(network, [] { return make_unique<Recurrent>(Shape{5, 3}, Shape{4}); }); },
                    Shape{5, 3});
        expect_hole(model, 1, true);
    });
}

// Trained, then frozen: the next set zeroes the gradient memory it reuses,
// which held the layer's gradient, and the frozen layer's backward, its batch
// normalization's included, leaves its part zero.
TEST_F(FrozenHoleSkipTest, ALayerFrozenAfterTrainingKeepsNoStaleGradient)
{
    for_each_configuration([](Type)
    {
        Model model([](Network& network) { build_dense_chain(network, "Tanh", BatchNormalization::Yes); }, Shape{3});
        Batch batch(Model::samples_number, &model.dataset, model.network.get_config());
        fill_training_batch(model, batch);
        ForwardPropagation forward(Model::samples_number, &model.network);
        BackPropagation backward(Model::samples_number, *model.loss);
        const auto gradient_of_a_pass = [&]
        {
            model.network.forward_propagate(batch.get_inputs(), forward, ForwardPropagationMode::Training);
            model.loss->back_propagate(batch, forward, backward);
            return host_gradient(backward.gradient);
        };

        const ParameterRange hole = layer_parameters(model.network, 1);
        ASSERT_FALSE(all_zero(gradient_of_a_pass(), hole));
        const void* const storage = backward.gradient.data();

        model.network.get_layer(Index(1))->set_is_trainable(false);
        forward.set(Model::samples_number, &model.network);
        backward.set(Model::samples_number, *model.loss);
        ASSERT_EQ(backward.gradient.data(), storage) << "the set took new gradient memory";
        EXPECT_TRUE(all_zero(gradient_of_a_pass(), hole));
    });
}

#ifndef OPENNN_NO_VISION

// Dense over 4 steps of 3 inputs to 16 features, then the layer `make_hole`
// builds over that sequence, then a Dense head.
static void build_sequence_hole(Network& network, const LayerFactory& make_hole)
{
    network.add_layer(make_unique<opennn::Dense>(Shape{4, 3}, Shape{16}, "Tanh"));
    add_dense_head(network, network.add_layer(make_hole()));
}

TEST_F(FrozenHoleSkipTest, AttentionAndNormalizationHolesPassTheDeltaBack)
{
    for_each_configuration([](Type)
    {
        {
            SCOPED_TRACE("multi-head attention");
            Model model([](Network& network)
                        { build_sequence_hole(network, [] { return make_unique<MultiHeadAttention>(Shape{4, 16}, 2); }); },
                        Shape{4, 3});
            expect_hole(model, 1, false);
        }

        for (const NormalizationMethod method : {NormalizationMethod::LayerNorm, NormalizationMethod::RMS})
        {
            SCOPED_TRACE(method == NormalizationMethod::LayerNorm ? "layer normalization" : "RMS normalization");
            Model model([&](Network& network)
                        { build_sequence_hole(network, [&] { return make_unique<Normalization3d>(Shape{4, 16}, method); }); },
                        Shape{4, 3});
            expect_hole(model, 1, false);
        }
    });
}

// Two 3x3 convolutions over 6x6 images of 8 channels, the second with
// `activation` and batch normalization when asked, then a Dense head.
static void build_convolution_chain(Network& network, const string& activation, BatchNormalization normalization)
{
    const Shape image{6, 6, 8};
    network.add_layer(make_unique<Convolutional>(image, Shape{3, 3, 8, 8}, "Tanh", Shape{1, 1}, "Same"));
    add_dense_head(network, network.add_layer(make_unique<Convolutional>(
        image, Shape{3, 3, 8, 8}, activation, Shape{1, 1}, "Same", normalization)));
}

TEST_F(FrozenHoleSkipTest, ConvolutionHolesPassTheDeltaBack)
{
    for_each_configuration([](Type)
    {
        for (const BatchNormalization normalization : {BatchNormalization::No, BatchNormalization::Yes})
        {
            const bool normalized = normalization == BatchNormalization::Yes;
            SCOPED_TRACE(normalized ? "batch normalization and ReLU" : "Tanh");
            Model model([&](Network& network)
                        { build_convolution_chain(network, normalized ? "ReLU" : "Tanh", normalization); },
                        Shape{6, 6, 8});
            expect_hole(model, 1, false);
        }
    });
}

// The layer has kernels for FP32 only.
TEST_F(FrozenHoleSkipTest, C2psaHolesPassTheDeltaBack)
{
    for_each_configuration([](Type type)
    {
        if (type != Type::FP32) return;

        Model model([](Network& network)
        {
            const Shape image{2, 2, 8};
            network.add_layer(make_unique<Convolutional>(image, Shape{1, 1, 8, 8}, "Tanh", Shape{1, 1}, "Same"));
            add_dense_head(network, network.add_layer(make_unique<C2PSA>(image)));
        }, Shape{2, 2, 8});
        expect_hole(model, 1, false);
    });
}

TEST_F(FrozenHoleSkipTest, DeadVisionHolesRunNoBackward)
{
    for_each_configuration([](Type)
    {
        {
            SCOPED_TRACE("convolution with batch normalization");
            Model model([](Network& network)
            {
                build_twin_branches(network, []
                {
                    return make_unique<Convolutional>(Shape{6, 6, 8}, Shape{3, 3, 8, 8}, "ReLU", Shape{1, 1}, "Same",
                                                      BatchNormalization::Yes);
                });
            }, Shape{6, 6, 8});
            expect_hole(model, 1, true);
        }

        // Token ids take no delta, so a frozen embedding has nothing to compute.
        SCOPED_TRACE("embedding");
        Model model([](Network& network)
                    { build_twin_branches(network, [] { return make_unique<Embedding>(Shape{10, 4}, 8); }); },
                    Shape{4}, 2, 10);
        expect_hole(model, 1, true);
    });
}

#endif
