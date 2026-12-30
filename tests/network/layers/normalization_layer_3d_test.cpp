// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"
#include "tests/common/numerical_derivatives.h"

#include <utility>

#include "opennn/core/configuration.h"
#include "opennn/core/device_backend.h"
#include "opennn/core/json.h"
#include "opennn/core/tensor_types.h"
#include "opennn/core/random_utilities.h"
#include "opennn/network/layers/layer_registry.h"
#include "opennn/network/layers/normalization_layer_3d.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/network/layers/flatten_layer.h"
#include "opennn/network/layers/addition_layer.h"
#include "opennn/dataset/tabular_dataset.h"
#include "opennn/network/network.h"
#include "opennn/network/back_propagation.h"
#include "opennn/training/loss.h"

using namespace opennn;

TEST(Normalization3dTest, DefaultConstructor)
{
    Normalization3d normalization_3d;

    EXPECT_EQ(normalization_3d.get_input_shape().get_rank(), 2);
    EXPECT_EQ(normalization_3d.get_input_shape()[0], 0);
    EXPECT_EQ(normalization_3d.get_output_shape().get_rank(), 2);
    EXPECT_EQ(normalization_3d.get_output_shape()[0], 0);
}

TEST(Normalization3dTest, GeneralConstructor)
{
    const Index sequence_length = 15;
    const Index embedding_dimension = 32;

    Normalization3d normalization_3d({sequence_length, embedding_dimension}, "encoder_norm");

    EXPECT_EQ(normalization_3d.get_name(), "Normalization3d");
    EXPECT_EQ(normalization_3d.get_label(), "encoder_norm");
    EXPECT_EQ(normalization_3d.get_sequence_length(), sequence_length);
    EXPECT_EQ(normalization_3d.get_embedding_dimension(), embedding_dimension);
    EXPECT_EQ(normalization_3d.get_input_shape()[0], sequence_length);
    EXPECT_EQ(normalization_3d.get_input_shape()[1], embedding_dimension);
    EXPECT_EQ(normalization_3d.get_output_shape()[0], sequence_length);
    EXPECT_EQ(normalization_3d.get_output_shape()[1], embedding_dimension);

    Normalization3d rms_normalization(
        {sequence_length, embedding_dimension},
        NormalizationMethod::RMS,
        1.0e-5f,
        "rms_norm");

    EXPECT_EQ(rms_normalization.get_method(), NormalizationMethod::RMS);
    EXPECT_FLOAT_EQ(rms_normalization.get_epsilon(), 1.0e-5f);
    EXPECT_EQ(rms_normalization.get_label(), "rms_norm");
}

TEST(Normalization3dTest, ForwardMatchesHandComputedLayerNorm)
{
    const Index batch_size = 1;
    const Index seq = 1;
    const Index dim = 4;

    Network network;
    network.add_layer(make_unique<Normalization3d>(Shape{seq, dim}, "norm"));
    network.compile();
    network.set_parameters_random();

    Tensor3 inputs(batch_size, seq, dim);
    inputs.data()[0] = type(1);
    inputs.data()[1] = type(2);
    inputs.data()[2] = type(3);
    inputs.data()[3] = type(4);

    ForwardPropagation forward_propagation(batch_size, &network);
    vector<TensorView> input_views = { TensorView(inputs.data(), {batch_size, seq, dim}) };
    network.forward_propagate(input_views, forward_propagation, ForwardPropagationMode::Inference);

    const TensorView output_view = forward_propagation.get_outputs();
    const float* output_data = output_view.as<type>();

    const type inv_std = type(1) / std::sqrt(type(1.25));

    EXPECT_NEAR(output_data[0], type(-1.5) * inv_std, 1.0e-4f);
    EXPECT_NEAR(output_data[1], type(-0.5) * inv_std, 1.0e-4f);
    EXPECT_NEAR(output_data[2], type(0.5)  * inv_std, 1.0e-4f);
    EXPECT_NEAR(output_data[3], type(1.5)  * inv_std, 1.0e-4f);
}

TEST(Normalization3dTest, BackwardGradientMatchesNumerical)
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

    const Index norm_index = network.add_layer(make_unique<Normalization3d>(input_shape, "norm"), {-1});

    network.add_layer(make_unique<Flatten>(network.get_layer(norm_index)->get_output_shape()),
                             {norm_index});

    network.add_layer(make_unique<opennn::Dense>(network.get_output_shape(), Shape{targets_number}, "Identity"));

    network.compile();
    network.set_parameters_random();

    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);

    const type error = calculate_numerical_error(loss);
    EXPECT_GE(error, 0);

    const VectorR gradient = calculate_gradient(loss);
    const VectorR numerical_gradient = calculate_numerical_gradient(loss);

    EXPECT_LT((gradient - numerical_gradient).array().abs().maxCoeff(), type(2.0e-3));
}

TEST(Normalization3dTest, FusedResidualAddForward)
{
    const Index batch_size = 1;
    const Index seq = 1;
    const Index dim = 4;

    auto norm = make_unique<Normalization3d>(Shape{seq, dim}, "fused_norm");
    norm->set_fuse_add(true);
    EXPECT_EQ(norm->get_sources_number(), 2);

    Network network;
    network.add_layer(std::move(norm), {-1, -2});
    network.compile();
    network.set_parameters_random();

    Tensor3 main_input(batch_size, seq, dim);
    Tensor3 residual_input(batch_size, seq, dim);

    main_input.data()[0]     = type(1);
    main_input.data()[1]     = type(2);
    main_input.data()[2]     = type(3);
    main_input.data()[3]     = type(4);

    residual_input.data()[0] = type(1);
    residual_input.data()[1] = type(0);
    residual_input.data()[2] = type(1);
    residual_input.data()[3] = type(0);

    ForwardPropagation forward_propagation(batch_size, &network);
    vector<TensorView> input_views = {
        TensorView(main_input.data(), {batch_size, seq, dim}),
        TensorView(residual_input.data(), {batch_size, seq, dim})
    };
    network.forward_propagate(input_views, forward_propagation, ForwardPropagationMode::Inference);

    const TensorView output_view = forward_propagation.get_outputs();
    const float* output_data = output_view.as<type>();

    EXPECT_NEAR(output_data[0], type(-1), 1.0e-4f);
    EXPECT_NEAR(output_data[1], type(-1), 1.0e-4f);
    EXPECT_NEAR(output_data[2], type(1),  1.0e-4f);
    EXPECT_NEAR(output_data[3], type(1),  1.0e-4f);
}

TEST(Normalization3dTest, FusedResidualAddAliasesSafeBranchDelta)
{
    const Index samples_number = 3;
    const Shape input_shape{1, 3};

    TabularDataset dataset(samples_number, input_shape, {2});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    Network network;
    const Index residual_index = network.add_layer(
                                     make_unique<opennn::Dense>(input_shape, Shape{3}, "Identity", BatchNormalization::No,
                                                                "residual"),
                                     {-1});

    const Index branch_index = network.add_layer(
                                   make_unique<opennn::Dense>(input_shape, Shape{3}, "Identity", BatchNormalization::No,
                                                              "branch"),
                                   {residual_index});

    auto normalization =
        make_unique<Normalization3d>(input_shape, "fused_norm");
    normalization->set_fuse_add(true);
    const Index normalization_index = network.add_layer(
        std::move(normalization),
        {residual_index, branch_index});

    network.add_layer(
        make_unique<Flatten>(input_shape),
        {normalization_index});
    network.add_layer(
        make_unique<opennn::Dense>(
            network.get_output_shape(), Shape{2}, "Identity"));

    network.compile();
    network.set_parameters_random();

    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);
    BackPropagation back_propagation(samples_number, loss);

    ASSERT_EQ(
        back_propagation.slots[size_t(normalization_index)].size(),
        size_t(3));
    EXPECT_EQ(
        back_propagation.slots[size_t(normalization_index)][1].get_data(),
        back_propagation.slots[size_t(normalization_index)][2].get_data());

    const VectorR gradient = calculate_gradient(loss);

    Network reference_network;
    reference_network.add_layer(
        make_unique<opennn::Dense>(input_shape, Shape{3}, "Identity", BatchNormalization::No,
                                   "residual"),
        {-1});
    reference_network.add_layer(
        make_unique<opennn::Dense>(input_shape, Shape{3}, "Identity", BatchNormalization::No,
                                   "branch"),
        {residual_index});
    reference_network.add_layer(make_unique<Addition>(input_shape),
                                {residual_index, branch_index});
    reference_network.add_layer(
        make_unique<Normalization3d>(input_shape, "plain_norm"), {2});
    reference_network.add_layer(make_unique<Flatten>(input_shape), {3});
    reference_network.add_layer(
        make_unique<opennn::Dense>(
            reference_network.get_output_shape(), Shape{2}, "Identity"));
    reference_network.compile();

    const VectorR parameters = network.get_parameters_map();
    reference_network.set_parameters(parameters);

    Loss reference_loss(&reference_network, &dataset);
    reference_loss.set_error(Loss::Error::MeanSquaredError);
    const VectorR reference_gradient = calculate_gradient(reference_loss);

    ASSERT_EQ(gradient.size(), reference_gradient.size());
    EXPECT_LT((gradient - reference_gradient).array().abs().maxCoeff(),
              type(1.0e-6));
}

TEST(Normalization3dTest, RMSGeneralConstructor)
{
    const Index sequence_length = 15;
    const Index embedding_dimension = 32;

    Normalization3d rms_normalization_3d({sequence_length, embedding_dimension}, "decoder_norm");
    rms_normalization_3d.set_method(NormalizationMethod::RMS);

    EXPECT_EQ(rms_normalization_3d.get_name(), "Normalization3d");
    EXPECT_EQ(rms_normalization_3d.get_label(), "decoder_norm");
    EXPECT_EQ(rms_normalization_3d.get_method(), NormalizationMethod::RMS);
    EXPECT_EQ(rms_normalization_3d.get_sequence_length(), sequence_length);
    EXPECT_EQ(rms_normalization_3d.get_embedding_dimension(), embedding_dimension);
    EXPECT_EQ(rms_normalization_3d.get_parameters_number(), embedding_dimension);
}

TEST(Normalization3dTest, RMSFuseAddRejected)
{
    Normalization3d rms_normalization_3d({2, 4}, "norm");
    rms_normalization_3d.set_method(NormalizationMethod::RMS);

    EXPECT_ANY_THROW(rms_normalization_3d.set_fuse_add(true));
}

TEST(Normalization3dTest, RMSForwardMatchesHandComputedRMSNorm)
{
    const Index batch_size = 1;
    const Index seq = 1;
    const Index dim = 4;

    auto norm = make_unique<Normalization3d>(Shape{seq, dim}, "norm");
    norm->set_method(NormalizationMethod::RMS);

    Network network;
    network.add_layer(std::move(norm));
    network.compile();
    network.set_parameters_random();

    Tensor3 inputs(batch_size, seq, dim);
    inputs.data()[0] = type(1);
    inputs.data()[1] = type(2);
    inputs.data()[2] = type(3);
    inputs.data()[3] = type(4);

    ForwardPropagation forward_propagation(batch_size, &network);
    vector<TensorView> input_views = { TensorView(inputs.data(), {batch_size, seq, dim}) };
    network.forward_propagate(input_views, forward_propagation, ForwardPropagationMode::Inference);

    const TensorView output_view = forward_propagation.get_outputs();
    const float* output_data = output_view.as<type>();

    const type inv_rms = type(1) / std::sqrt(type(7.5));

    EXPECT_NEAR(output_data[0], type(1) * inv_rms, 1.0e-4f);
    EXPECT_NEAR(output_data[1], type(2) * inv_rms, 1.0e-4f);
    EXPECT_NEAR(output_data[2], type(3) * inv_rms, 1.0e-4f);
    EXPECT_NEAR(output_data[3], type(4) * inv_rms, 1.0e-4f);
}

TEST(Normalization3dTest, RMSBackwardGradientMatchesNumerical)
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

    auto norm = make_unique<Normalization3d>(input_shape, "norm");
    norm->set_method(NormalizationMethod::RMS);
    const Index norm_index = network.add_layer(std::move(norm), {-1});

    network.add_layer(make_unique<Flatten>(network.get_layer(norm_index)->get_output_shape()),
                             {norm_index});

    network.add_layer(make_unique<opennn::Dense>(network.get_output_shape(), Shape{targets_number}, "Identity"));

    network.compile();
    network.set_parameters_random();

    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);

    const type error = calculate_numerical_error(loss);
    EXPECT_GE(error, 0);

    const VectorR gradient = calculate_gradient(loss);
    const VectorR numerical_gradient = calculate_numerical_gradient(loss);

    EXPECT_LT((gradient - numerical_gradient).array().abs().maxCoeff(), type(2.0e-3));
}

TEST(Normalization3dTest, RMSSaveLoadRoundTrip)
{
    const Index batch_size = 2;
    const Index seq = 3;
    const Index dim = 4;
    const float epsilon = 1.0e-5f;

    auto norm = make_unique<Normalization3d>(Shape{seq, dim}, "norm");
    norm->set_method(NormalizationMethod::RMS);
    norm->set_epsilon(epsilon);

    Network network;
    network.add_layer(std::move(norm));
    network.compile();
    network.set_parameters_random();

    vector<float> input_values(size_t(batch_size * seq * dim));
    for (size_t i = 0; i < input_values.size(); ++i)
        input_values[i] = 0.25f * float(i) - 1.0f;

    auto make_inputs = [&]() {
        return vector<TensorView>{ TensorView(input_values.data(), {batch_size, seq, dim}) };
    };

    ForwardPropagation forward_before(batch_size, &network);
    vector<TensorView> inputs_before = make_inputs();
    network.forward_propagate(inputs_before, forward_before, ForwardPropagationMode::Inference);
    const TensorView out_before = forward_before.get_outputs();
    const vector<float> expected(out_before.as<float>(), out_before.as<float>() + out_before.size());

    const string path = (filesystem::temp_directory_path() / "opennn_rms_norm_roundtrip.json").string();
    network.save(path);

    Network loaded;
    loaded.load(path);

    const auto* loaded_norm = dynamic_cast<const Normalization3d*>(loaded.get_layer(Index(0)).get());
    ASSERT_NE(loaded_norm, nullptr);
    EXPECT_EQ(loaded_norm->get_method(), NormalizationMethod::RMS);
    EXPECT_NEAR(loaded_norm->get_epsilon(), epsilon, 1.0e-9f);

    ForwardPropagation forward_after(batch_size, &loaded);
    vector<TensorView> inputs_after = make_inputs();
    loaded.forward_propagate(inputs_after, forward_after, ForwardPropagationMode::Inference);
    const TensorView out_after = forward_after.get_outputs();

    for (Index i = 0; i < out_after.size(); ++i)
        EXPECT_NEAR(out_after.as<float>()[i], expected[size_t(i)], 1.0e-5f);

    error_code file_error;
    filesystem::remove(path, file_error);
    filesystem::remove(filesystem::path(path).replace_extension(".bin"), file_error);
}

TEST(Normalization3dTest, LoadsLegacyRMSLayerName)
{
    auto norm = make_unique<Normalization3d>(Shape{3, 4}, "legacy_rms_norm");
    norm->set_method(NormalizationMethod::RMS);
    norm->set_epsilon(0.002f);

    Network original;
    original.add_layer(std::move(norm));
    original.compile();

    Json legacy_document;
    original.to_JSON(legacy_document);

    Json& layers = legacy_document["Network"]["Layers"];
    Json& item = layers["Items"].as_array().front();
    ASSERT_EQ(item.as_object().front().first, "Normalization3d");

    item.as_object().front().first = "RMSNormalization3d";
    Json& body = item.as_object().front().second;
    erase_if(body.as_object(),
             [](const auto& field) { return field.first == "Method"; });

    Network restored;
    restored.from_JSON(legacy_document);

    ASSERT_EQ(restored.get_layers_number(), 1);
    const auto* restored_norm =
        dynamic_cast<const Normalization3d*>(restored.get_layer(0).get());
    ASSERT_NE(restored_norm, nullptr);
    EXPECT_EQ(restored_norm->get_type(), LayerType::Normalization3d);
    EXPECT_EQ(restored_norm->get_name(), "Normalization3d");
    EXPECT_EQ(restored_norm->get_method(), NormalizationMethod::RMS);
    EXPECT_NEAR(restored_norm->get_epsilon(), 0.002f, 1.0e-9f);
}

static void check_fused_residual_gradient(bool residual_first)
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

    auto norm = make_unique<Normalization3d>(input_shape, "fused_norm");
    norm->set_fuse_add(true);
    const vector<Index> sources = residual_first ? vector<Index>{-1, dense_index} : vector<Index>{dense_index, -1};
    const Index norm_index = network.add_layer(std::move(norm), sources);

    network.add_layer(make_unique<Flatten>(network.get_layer(norm_index)->get_output_shape()),
                             {norm_index});

    network.add_layer(make_unique<opennn::Dense>(network.get_output_shape(), Shape{targets_number}, "Identity"));

    network.compile();
    network.set_parameters_random();

    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);

    const type error = calculate_numerical_error(loss);
    EXPECT_GE(error, 0);

    const VectorR gradient = calculate_gradient(loss);
    const VectorR numerical_gradient = calculate_numerical_gradient(loss);

    EXPECT_LT((gradient - numerical_gradient).array().abs().maxCoeff(), type(2.0e-3));
}

TEST(Normalization3dTest, FusedResidualAddGradientMatchesNumerical)
{
    check_fused_residual_gradient(false);
}

TEST(Normalization3dTest, FusedResidualAddGradientWithExternalFirstInput)
{
    check_fused_residual_gradient(true);
}

// A rank-3 shape {H, W, C} would size the parameters by W while the kernels
// take the row length C from the input, reading past gamma and the output.
TEST(Normalization3dTest, RefusesAnInputOfRankThree)
{
    EXPECT_THROW(Normalization3d(Shape{2, 3, 4}), exception);

    Normalization3d normalization(Shape{2, 4});
    EXPECT_FALSE(normalization.accepts_input_rank(3));
    EXPECT_THROW(normalization.set_input_shape(Shape{2, 3, 4}), exception);
    EXPECT_EQ(normalization.get_input_shape(), (Shape{2, 4}));
}

TEST(Normalization3dTest, ForwardRefusesRowsOrResidualsOfAnotherShape)
{
    Network network;
    auto norm = make_unique<Normalization3d>(Shape{1, 4}, "fused_norm");
    norm->set_fuse_add(true);
    network.add_layer(std::move(norm), {-1, -2});
    network.compile();
    network.set_parameters_random();

    vector<float> values(8, 1.0f);
    ForwardPropagation forward_propagation(1, &network);

    const auto expect_refused = [&](const Shape& input_shape, const Shape& residual_shape)
    {
        const vector<TensorView> inputs{TensorView(values.data(), input_shape),
                                        TensorView(values.data(), residual_shape)};
        try
        {
            network.forward_propagate(inputs, forward_propagation, ForwardPropagationMode::Inference);
            FAIL() << "the forward accepted inputs it cannot normalize";
        }
        catch (const exception& error)
        {
            EXPECT_NE(string(error.what()).find("Normalization3d"), string::npos) << error.what();
        }
    };

    expect_refused({1, 1, 8}, {1, 1, 8});
    expect_refused({1, 1, 4}, {1, 2, 2});
}

// Epsilon is all that keeps a constant row's 1 / sqrt(variance + epsilon)
// finite, so zero is refused along with the values that are not numbers.
TEST(Normalization3dTest, RefusesAnEpsilonThatCannotKeepAConstantRowFinite)
{
    Normalization3d normalization(Shape{2, 4}, "norm");

    for (const float epsilon : {0.0f, -1.0e-6f, numeric_limits<float>::infinity(),
                                numeric_limits<float>::quiet_NaN()})
        EXPECT_THROW(normalization.set_epsilon(epsilon), exception) << epsilon;

    EXPECT_FLOAT_EQ(normalization.get_epsilon(), 1.0e-6f);
    EXPECT_THROW(Normalization3d(Shape{2, 4}, NormalizationMethod::RMS, 0.0f), exception);

    Json document;
    normalization.to_JSON(document);
    document["Normalization3d"].set("Epsilon", -1.0f);

    Normalization3d restored;
    EXPECT_THROW(restored.from_JSON(document), exception);
}

// set_fuse_add changes the source count after add_layer has checked it.
TEST(Normalization3dTest, CompileRefusesASourceCountTheLayerNoLongerTakes)
{
    Network network;
    network.add_layer(make_unique<Normalization3d>(Shape{2, 4}, "norm"), {-1});
    static_cast<Normalization3d*>(network.get_layer(0).get())->set_fuse_add(true);

    EXPECT_THROW(network.compile(), exception);
}

#ifdef OPENNN_HAS_CUDA

// 1024 columns is the widest row the FP32 warp kernels take, at eight vectors
// a lane. The CPU is the reference for the outputs and for every gradient,
// the first Dense's included, which only the normalization's input delta reaches.
TEST(Normalization3dTest, WideRowsMatchTheCpuOnTheGpu)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    const ScopeExit reset_configuration([] { Configuration::instance().set(Device::CPU, Type::FP32); });

    constexpr Index samples = 4, sequence = 3, features = 8, width = 1024, targets = 2;
    const Shape input_shape{sequence, features};

    TabularDataset dataset(samples, input_shape, {targets});
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    enum class Variant { LayerNorm, FusedAdd, RMS };

    for (const Variant variant : {Variant::LayerNorm, Variant::FusedAdd, Variant::RMS})
    {
        SCOPED_TRACE(int(variant));

        const auto build = [&](Network& network)
        {
            const auto add_dense = [&](const string& label)
            {
                return network.add_layer(make_unique<opennn::Dense>(input_shape, Shape{width}, "Identity",
                                                                    BatchNormalization::No, label), {-1});
            };

            const Index first = add_dense("first");
            auto norm = make_unique<Normalization3d>(Shape{sequence, width}, "norm");
            if (variant == Variant::RMS) norm->set_method(NormalizationMethod::RMS);
            if (variant == Variant::FusedAdd) norm->set_fuse_add(true);
            const vector<Index> sources = variant == Variant::FusedAdd
                ? vector<Index>{first, add_dense("second")}
                : vector<Index>{first};
            const Index norm_index = network.add_layer(std::move(norm), sources);

            network.add_layer(make_unique<Flatten>(Shape{sequence, width}), {norm_index});
            network.add_layer(make_unique<opennn::Dense>(network.get_output_shape(), Shape{targets}, "Identity"));
            network.compile();
        };

        Configuration::instance().set(Device::CPU, Type::FP32);
        Network cpu;
        build(cpu);
        cpu.set_parameters_random();
        const VectorR parameters = cpu.get_parameters_map();
        Loss cpu_loss(&cpu, &dataset);
        cpu_loss.set_error(Loss::Error::MeanSquaredError);
        const VectorR cpu_gradient = calculate_gradient(cpu_loss);

        Configuration::instance().set(Device::CUDA, Type::FP32);
        Network gpu;
        build(gpu);
        gpu.set_parameters(parameters);
        Loss gpu_loss(&gpu, &dataset);
        gpu_loss.set_error(Loss::Error::MeanSquaredError);
        const VectorR gpu_gradient = calculate_gradient(gpu_loss);

        ASSERT_EQ(cpu_gradient.size(), gpu_gradient.size());
        const float scale = max(1.0f, cpu_gradient.array().abs().maxCoeff());
        EXPECT_LT((cpu_gradient - gpu_gradient).array().abs().maxCoeff() / scale, 1.0e-3f);
    }
}

#endif
