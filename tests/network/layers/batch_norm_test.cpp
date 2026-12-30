// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"
#include "tests/common/numerical_derivatives.h"

#include "opennn/core/tensor_types.h"
#include "opennn/network/layers/batch_norm.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/network/network.h"
#include "opennn/dataset/tabular_dataset.h"
#include "opennn/training/loss.h"

using namespace opennn;

TEST(BatchNormTest, DefaultIsInactive)
{
    BatchNorm batch_norm;

    EXPECT_FALSE(batch_norm.active());
    EXPECT_EQ(batch_norm.features, 0);
    for (const ParameterSlot& slot : batch_norm.parameter_slots())
        EXPECT_FALSE(slot.present);
    EXPECT_TRUE(batch_norm.state_specs().empty());
}

TEST(BatchNormTest, SetActivatesAndStoresMomentum)
{
    BatchNorm batch_norm;
    batch_norm.set(7, 0.25f);

    EXPECT_TRUE(batch_norm.active());
    EXPECT_EQ(batch_norm.features, 7);
    EXPECT_FLOAT_EQ(batch_norm.momentum, 0.25f);
}

TEST(BatchNormTest, SetRejectsInvalidMomentum)
{
    BatchNorm batch_norm;

    EXPECT_ANY_THROW(batch_norm.set(4, 1.0f));
    EXPECT_ANY_THROW(batch_norm.set(4, -0.1f));
}

TEST(BatchNormTest, ParameterAndStateSpecsMatchFeatures)
{
    const Index features = 5;

    BatchNorm batch_norm;
    batch_norm.set(features);

    const auto slots = batch_norm.parameter_slots();
    const vector<TensorSpec> state_specs = batch_norm.state_specs();

    ASSERT_EQ(slots.size(), 2u);
    ASSERT_EQ(state_specs.size(), 2u);

    EXPECT_EQ(slots[0].spec.shape[0], features);
    EXPECT_EQ(slots[1].spec.shape[0], features);
    EXPECT_EQ(state_specs[0].shape[0], features);
    EXPECT_EQ(state_specs[1].shape[0], features);

    EXPECT_EQ(slots[0].spec.dtype, Type::FP32);
}

TEST(BatchNormTest, LinkAndInitDefaults)
{
    const Index features = 4;

    VectorR gamma_storage(features);
    VectorR beta_storage(features);
    VectorR running_mean_storage(features);
    VectorR running_variance_storage(features);

    gamma_storage.setConstant(3.0f);
    beta_storage.setConstant(9.0f);
    running_mean_storage.setConstant(7.0f);
    running_variance_storage.setConstant(5.0f);

    opennn::Dense dense({features}, {features}, "Identity", BatchNormalization::Yes);
    dense.set_use_bias(false);
    MatrixR weights = MatrixR::Zero(features, features);
    dense.link_parameters(std::array{TensorView(weights.data(), {features, features}),
                                     TensorView(gamma_storage.data(), {features}),
                                     TensorView(beta_storage.data(), {features})});
    dense.link_states(std::array{TensorView(running_mean_storage.data(), {features}),
                                 TensorView(running_variance_storage.data(), {features})});
    dense.set_parameters_glorot();
    dense.initialize_states();

    EXPECT_FLOAT_EQ(gamma_storage.maxCoeff(), 1.0f);
    EXPECT_FLOAT_EQ(gamma_storage.minCoeff(), 1.0f);
    EXPECT_FLOAT_EQ(beta_storage.cwiseAbs().maxCoeff(), 0.0f);
    EXPECT_FLOAT_EQ(running_mean_storage.cwiseAbs().maxCoeff(), 0.0f);
    EXPECT_FLOAT_EQ(running_variance_storage.minCoeff(), 1.0f);
    EXPECT_FLOAT_EQ(running_variance_storage.maxCoeff(), 1.0f);

    const Index stride = get_aligned_size(features);
    Buffer storage;
    VectorMap states(storage.ensure<float>(2 * stride), 2 * stride);
    states.setConstant(-1.0f);
    EXPECT_EQ(dense.link_states(states.data(), Device::CPU), states.data() + states.size());
    dense.initialize_states();
    EXPECT_TRUE(states.head(features).isZero());
    EXPECT_TRUE(states.segment(stride, features).isOnes());
}

TEST(BatchNormTest, DenseEnablesBatchNormalization)
{
    opennn::Dense dense({6}, {4}, "Identity", BatchNormalization::Yes);

    EXPECT_TRUE(dense.get_batch_normalization());
}

TEST(BatchNormTest, DenseDisabledByDefault)
{
    opennn::Dense dense({6}, {4}, "Identity");

    EXPECT_FALSE(dense.get_batch_normalization());
}

TEST(BatchNormTest, ForwardTrainingNormalizesPerFeature)
{
    const Index batch_size = 32;
    const Index inputs_number = 5;
    const Index outputs_number = 3;

    Network network;
    network.add_layer(make_unique<opennn::Dense>(Shape{inputs_number}, Shape{outputs_number}, "Identity", BatchNormalization::Yes));
    network.compile();
    network.set_parameters_random();

    MatrixR input_data(batch_size, inputs_number);
    input_data.setRandom();

    ForwardPropagation forward_propagation(batch_size, &network);
    vector<TensorView> inputs = { TensorView(input_data.data(), {batch_size, inputs_number}) };
    network.forward_propagate(inputs, forward_propagation, ForwardPropagationMode::Training);

    TensorView output_view = forward_propagation.get_outputs();

    ASSERT_EQ(output_view.get_shape().get_rank(), 2);
    ASSERT_EQ(output_view.get_shape()[0], batch_size);
    ASSERT_EQ(output_view.get_shape()[1], outputs_number);

    const MatrixMap output = output_view.as_flat_matrix();

    const VectorR feature_mean = output.colwise().mean();

    const Index N = output.rows();
    const VectorR feature_variance =
        (output.rowwise() - feature_mean.transpose()).array().square().colwise().sum() / float(N);

    EXPECT_LT(feature_mean.cwiseAbs().maxCoeff(), 1.0e-4f);

    // Batch norm divides by sqrt(var + BN_EPSILON), so the normalized variance is
    // var/(var + BN_EPSILON) and falls short of 1 by about BN_EPSILON/var. This layer's
    // pre-normalization feature variances are O(1e-3), which puts the shortfall near
    // 2e-3. The bound tracks BN_EPSILON: raise it if that constant grows again.
    EXPECT_LT((feature_variance.array() - 1.0f).abs().maxCoeff(), 5.0e-3f);
}

TEST(BatchNormTest, DenseInferenceReusesOutputAndRefreshesRunningStatistics)
{
    Network network;
    network.add_layer(make_unique<opennn::Dense>(Shape{2}, Shape{2}, "Identity", BatchNormalization::Yes));
    network.compile(Device::CPU);
    network.set_parameters_random();
    const auto& projection = static_cast<const opennn::Dense&>(*network.get_layer(0)).get_projection();
    projection.weights.as_matrix().setIdentity();
    projection.bias.setZero();

    ForwardPropagation inference(8, &network, ForwardPropagationMode::Inference);
    ForwardPropagation training(8, &network, ForwardPropagationMode::Training);
    for (size_t slot : {1u, 2u, 3u})
    {
        EXPECT_TRUE(inference.slots[0][slot].empty());
        EXPECT_FALSE(training.slots[0][slot].empty());
    }

    MatrixR input = MatrixR::Constant(8, 2, 2.0f);
    const vector<TensorView> inputs{TensorView(input.data(), {8, 2})};
    const auto check = [&](float mean, float variance)
    {
        network.forward_propagate(inputs, inference, ForwardPropagationMode::Inference);
        const float expected = (2.0f - mean) / sqrtf(variance + BN_EPSILON);
        EXPECT_TRUE(inference.get_outputs().as_flat_matrix().isConstant(expected, 1.e-6f));
    };
    check(0, 1);
    network.forward_propagate(inputs, training, ForwardPropagationMode::Training);
    check(0.2f, 0.9f);
    network.get_layer(0)->initialize_states();
    check(0, 1);
}

// Batch norm only means anything if inference reproduces training. Drive the
// running statistics onto a fixed batch and the two modes must then agree - to
// within one known factor: the running variance is Bessel-corrected (the cuDNN
// and PyTorch convention) while training normalizes by the biased batch
// variance, so inference divides by sqrt(M/(M-1)) more and the outputs differ
// by exactly 1 - sqrt((M-1)/M). Anything beyond that is a real divergence; this
// caught an inference epsilon of 1e-2 against training's 1e-5, which shrank
// every channel whose variance was near or below it to 50-66% of its trained
// value - two orders of magnitude above the tolerance below.
TEST(BatchNormTest, InferenceMatchesTrainingOnConvergedStatistics)
{
    const Index batch_size = 32, inputs_number = 5, outputs_number = 4;

    Network network;
    network.add_layer(make_unique<opennn::Dense>(
        Shape{inputs_number}, Shape{outputs_number}, "Identity", BatchNormalization::Yes));
    network.compile();
    network.set_parameters_random();

    MatrixR input_data(batch_size, inputs_number);
    input_data.setRandom();

    ForwardPropagation forward_propagation(batch_size, &network);
    vector<TensorView> inputs = { TensorView(input_data.data(), {batch_size, inputs_number}) };

    for (int i = 0; i < 2000; ++i)
        network.forward_propagate(inputs, forward_propagation, ForwardPropagationMode::Training);

    const MatrixR training_output = forward_propagation.get_outputs().as_flat_matrix();

    network.forward_propagate(inputs, forward_propagation, ForwardPropagationMode::Inference);
    const MatrixR inference_output = forward_propagation.get_outputs().as_flat_matrix();

    const float scale = training_output.cwiseAbs().maxCoeff();
    ASSERT_GT(scale, 0.0f);

    const float divergence = (inference_output - training_output).cwiseAbs().maxCoeff() / scale;

    // The Bessel factor alone, with room for float noise and for gamma/beta
    // spreading it unevenly across channels.
    const float bessel_divergence =
        1.0f - sqrt(float(batch_size - 1) / float(batch_size));

    EXPECT_LT(divergence, 2.0f * bessel_divergence);
}

TEST(BatchNormTest, InferenceIsDeterministicAcrossRows)
{
    const Index batch_size = 5;
    const Index inputs_number = 4;
    const Index outputs_number = 2;

    Network network;
    network.add_layer(make_unique<opennn::Dense>(Shape{inputs_number}, Shape{outputs_number}, "Identity", BatchNormalization::Yes));
    network.compile();
    network.set_parameters_random();

    MatrixR input_data(batch_size, inputs_number);
    input_data.setConstant(0.5f);

    ForwardPropagation forward_propagation(batch_size, &network);
    vector<TensorView> inputs = { TensorView(input_data.data(), {batch_size, inputs_number}) };
    network.forward_propagate(inputs, forward_propagation, ForwardPropagationMode::Inference);

    const MatrixMap output = forward_propagation.get_outputs().as_flat_matrix();

    for (Index column = 0; column < output.cols(); ++column)
    {
        const float reference = output(0, column);
        for (Index row = 1; row < output.rows(); ++row)
            EXPECT_NEAR(output(row, column), reference, 1.0e-5f);
    }
}

// The running variance takes the SAMPLE (Bessel-corrected) batch variance, the
// convention cuDNN stores, the library's own GPU kernel applies and every other
// framework uses. The CPU folded in the biased variance until 2026-08-22, so the
// same model trained on the two devices inferred differently by M/(M-1); cuDNN's
// side cannot be changed, so the CPU moved. Pinned here because the convention
// is invisible in any single-device run and a model saved before that date
// reloads with a running variance scaled by (M-1)/M.
TEST(BatchNormTest, RunningVarianceUsesSampleEstimate)
{
    const Index batch_size = 8;
    const Index features   = 3;
    const float momentum   = 0.1f;   // Dense's batch-norm default.

    Network network;
    network.add_layer(make_unique<opennn::Dense>(Shape{features}, Shape{features}, "Identity", BatchNormalization::Yes));
    network.compile();
    network.set_parameters_random();

    // Scaled up so the two conventions separate well clear of float noise: they
    // differ by momentum * variance * (M/(M-1) - 1), which at a Glorot-scale
    // variance of ~3e-3 is only 5e-5 and cannot be told apart reliably.
    MatrixR input_data(batch_size, features);
    input_data.setRandom();
    input_data *= 50.0f;

    // The state buffer is aligned per spec, so the running variances are not
    // simply the second block. Locate them: init_defaults is the only thing that
    // writes exactly 1.0, so those slots are the variances.
    const VectorMap states_before(network.get_states_data(), network.get_states_size());
    vector<Index> variance_slots;
    for (Index i = 0; i < states_before.size(); ++i)
        if (states_before(i) == 1.0f) variance_slots.push_back(i);

    ASSERT_EQ(Index(variance_slots.size()), features)
        << "could not locate the running variances in the state buffer";

    ForwardPropagation forward_propagation(batch_size, &network);
    vector<TensorView> inputs = { TensorView(input_data.data(), {batch_size, features}) };
    network.forward_propagate(inputs, forward_propagation, ForwardPropagationMode::Training);

    // Recover the variance the forward pass actually normalized by, rather than
    // recomputing it from the inputs: slot 2 holds inverse_variance, which is
    // rsqrt(var + BN_EPSILON) over the batch. That variance is biased by
    // definition - it is what normalization divides by - so comparing the running
    // statistic against it isolates the one question this test asks, and does so
    // without depending on the parameter layout or on what the layer computes.
    // Slot 3 is inverse_variance: the layer's forward slots carry one leading
    // entry ahead of get_forward_specs, so the two per-channel statistic slots
    // land at 2 (mean) and 3, not 1 and 2.
    constexpr float bn_epsilon = 1.0e-5f;
    const VectorMap inverse_variance = forward_propagation.slots[0][3].as_vector();
    ASSERT_EQ(inverse_variance.size(), features);

    const VectorMap states(network.get_states_data(), network.get_states_size());

    for (Index i = 0; i < features; ++i)
    {
        const float normalizing_variance =
            1.0f / (inverse_variance(i) * inverse_variance(i)) - bn_epsilon;

        // Running variance starts at 1, so one update leaves
        // (1 - momentum) + momentum * variance.
        const float observed = states(variance_slots[size_t(i)]);
        const float biased   = (1.0f - momentum) + momentum * normalizing_variance;
        const float bessel   = (1.0f - momentum) + momentum * normalizing_variance
                             * float(batch_size) / float(batch_size - 1);

        EXPECT_NEAR(observed, bessel, 1.0e-3f * max(1.0f, abs(bessel)));
        ASSERT_GT(abs(bessel - biased), 1.0e-2f) << "variance too small to tell the conventions apart";
        EXPECT_GT(abs(observed - biased), 1.0e-2f) << "running variance is not the biased estimate";
    }
}

TEST(BatchNormTest, GradientMatchesFiniteDifferences)
{
    const Index samples_number = 16;
    const Index inputs_number = 4;
    const Index targets_number = 2;

    TabularDataset dataset(samples_number, { inputs_number }, { targets_number });
    dataset.set_data_random();
    dataset.set_sample_roles("Training");

    Network network;
    network.add_layer(make_unique<opennn::Dense>(Shape{ inputs_number },
                                                        dataset.get_target_shape(),
                                                        "Identity",
                                                        BatchNormalization::Yes));
    network.compile();
    network.set_parameters_random();

    Loss loss(&network, &dataset);
    loss.set_error(Loss::Error::MeanSquaredError);

    const type error = calculate_numerical_error(loss);
    EXPECT_GE(error, 0);

    const VectorR gradient = calculate_gradient(loss);
    const VectorR numerical_gradient = calculate_numerical_gradient(loss);

    const type max_abs_diff = (gradient - numerical_gradient).array().abs().maxCoeff();
    const type gradient_scale = max(type(1), numerical_gradient.array().abs().maxCoeff());

    EXPECT_LT(max_abs_diff / gradient_scale, type(2.0e-2));
}

// The host affine is gamma over the root of the running variance, a negative
// one counting as zero, plus BN_EPSILON, and beta less the running mean times
// that scale; inference on the host applies it.
TEST(BatchNormTest, InferenceAppliesTheHostAffine)
{
    const Index features = 3;
    const Index rows = 4;

    VectorR gamma(features), beta(features), mean(features), variance(features);
    gamma << 2.0f, -0.5f, 1.25f;
    beta << 0.25f, 1.0f, -3.0f;
    mean << 1.5f, -2.0f, 0.0f;
    variance << 4.0f, -1.0f, 0.0625f;

    BatchNorm batch_norm;
    batch_norm.set(features);
    batch_norm.gamma = TensorView(gamma.data(), {features});
    batch_norm.beta = TensorView(beta.data(), {features});
    EXPECT_THROW(batch_norm.inference_affine(), runtime_error);
    batch_norm.link_states(std::array{TensorView(mean.data(), {features}),
                                      TensorView(variance.data(), {features})});

    VectorR scale, shift;
    batch_norm.host_affine(scale, shift);

    ASSERT_EQ(scale.size(), features);
    ASSERT_EQ(shift.size(), features);
    for (Index i = 0; i < features; ++i)
    {
        const float expected_scale = gamma(i) / sqrt(max(variance(i), 0.0f) + BN_EPSILON);
        EXPECT_FLOAT_EQ(scale(i), expected_scale) << "feature " << i;
        EXPECT_FLOAT_EQ(shift(i), beta(i) - mean(i) * expected_scale) << "feature " << i;
    }

    MatrixR input(rows, features);
    input.setRandom();
    MatrixR output = MatrixR::Zero(rows, features);
    TensorView unused;
    TensorView output_view(output.data(), {rows, features});
    batch_norm.forward(TensorView(input.data(), {rows, features}), output_view, unused, unused, false);

    for (Index row = 0; row < rows; ++row)
        for (Index i = 0; i < features; ++i)
        {
            const float product = input(row, i) * scale(i);
            EXPECT_NEAR(output(row, i), product + shift(i), 1.0e-6f * (abs(product) + abs(shift(i))))
                << "row " << row << ", feature " << i;
        }
}
