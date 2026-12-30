// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

// A layer that takes an external input as exact values, as an Embedding takes
// token ids, gets that input in FP32 however the network computes, also behind
// a layer that passes the input on as a view or a Scaling, which None scalers
// set after compile() make one. A CUDA BF16 step, and Adam epochs with CUDA
// graphs, a remainder batch or validation samples, over a plain TabularDataset
// match those over a dataset that refuses BF16 inputs, BF16 inference keeps the
// ids above 256 that BF16 cannot hold, and an input that every reader takes
// rounded keeps its BF16 batches. BF16 ids are refused, from a batch or from a
// layer that computes in BF16. The CPU is unaffected.

#include "tests/common/pch.h"

#include <numeric>

#include "opennn/core/configuration.h"
#include "opennn/core/device_backend.h"
#include "opennn/core/random_utilities.h"
#include "opennn/dataset/batch.h"
#include "opennn/dataset/tabular_dataset.h"
#include "opennn/network/back_propagation.h"
#include "opennn/network/forward_propagation.h"
#include "opennn/network/layers/addition_layer.h"
#include "opennn/network/layers/dense_layer.h"
#include "opennn/network/layers/scaling_layer.h"
#include "opennn/network/network.h"
#include "opennn/training/adam.h"
#include "opennn/training/loss.h"

#ifndef OPENNN_NO_VISION
#include "opennn/network/layers/embedding_layer.h"
#include "opennn/network/layers/flatten_layer.h"
#endif

using namespace opennn;

#ifndef OPENNN_NO_VISION

static constexpr Index samples_number = 8;
static constexpr Index sequence_length = 4;
static constexpr Index vocabulary_size = 1000;
static constexpr Index embedding_dimension = 4;
static constexpr Index features_number = 3;

// Odd ids from 257 to 999: BF16 rounds each of them to an even neighbour.
static MatrixR token_ids()
{
    MatrixR ids(samples_number, sequence_length);
    for (Index sample = 0; sample < samples_number; ++sample)
        for (Index token = 0; token < sequence_length; ++token)
            ids(sample, token) = float(257 + 2 * ((37 * sample + 91 * token) % 372));
    return ids;
}

// The ids and one target per sample, the first `training` samples for training
// and the others for validation.
static void set_token_data(TabularDataset& dataset, Index training = samples_number)
{
    MatrixR data(samples_number, sequence_length + 1);
    data.leftCols(sequence_length) = token_ids();
    for (Index sample = 0; sample < samples_number; ++sample)
        data(sample, sequence_length) = 0.125f * float(sample % 4);
    dataset.set_data(data);
    for (Index sample = 0; sample < samples_number; ++sample)
        dataset.set_sample_role(sample, sample < training ? SampleRole::Training : SampleRole::Validation);
}

// Embedding of the ids, behind the layer `front` makes if given, flattened
// into one Identity output.
static void build_embedding_network(Network& network, const function<unique_ptr<Layer>()>& front = {})
{
    if (front) network.add_layer(front());
    network.add_layer(make_unique<Embedding>(Shape{vocabulary_size, sequence_length}, embedding_dimension));
    network.add_layer(make_unique<Flatten>(network.get_output_shape()));
    network.add_layer(make_unique<opennn::Dense>(network.get_output_shape(), Shape{1}, "Identity"));
    network.compile();
}

// Features into input 0, through a Dense that is the first layer, and the ids
// into input 1, through a Scaling of `direction` that is the second and an
// Embedding; the two added, flattened, into one Identity output.
static void build_two_input_network(Network& network, Scaling::Direction direction)
{
    const Index embedded = sequence_length * embedding_dimension;
    network.add_layer(make_unique<opennn::Dense>(Shape{features_number}, Shape{embedded}, "Identity"), {-1});
    network.add_layer(make_unique<Scaling>(direction, Shape{sequence_length}), {-2});
    network.add_layer(make_unique<Embedding>(Shape{vocabulary_size, sequence_length}, embedding_dimension), {1});
    network.add_layer(make_unique<Flatten>(network.get_output_shape()), {2});
    network.add_layer(make_unique<Addition>(Shape{embedded}), {0, 3});
    network.add_layer(make_unique<opennn::Dense>(Shape{embedded}, Shape{1}, "Identity"), {4});
    network.compile();
}

// Row r of the table of the Embedding at layer `embedding` holds (r mod 8) / 8,
// and the Dense at layer `sum` adds every value it reads: each sum is exact in
// BF16, and a rounded id reads an even row, so it moves the output by at least
// 4 / 8.
static void set_row_sums(Network& network, Index embedding, Index sum)
{
    MatrixMap table = network.get_layer(embedding)->get_parameter_views()[0].as_matrix();
    for (Index row = 0; row < vocabulary_size; ++row)
        table.row(row).setConstant(0.125f * float(row % 8));
    auto& dense = network.get_layer(sum)->get_parameter_views();
    ASSERT_EQ(dense.size(), 2);
    dense[0].as_vector().setZero();
    dense[1].as_vector().setOnes();
}

namespace
{

// The contract of the language datasets for token ids, on a tabular dataset.
class ExactInputDataset final : public TabularDataset
{
public:
    using TabularDataset::TabularDataset;
    bool supports_bf16_inputs() const override { return false; }
};

struct Step
{
    float error = 0.0f;
    VectorR gradient;
};

// A network on each dataset, both from the same Glorot parameters.
struct Twins
{
    TabularDataset plain{samples_number, Shape{sequence_length}, Shape{1}};
    ExactInputDataset exact{samples_number, Shape{sequence_length}, Shape{1}};
    Network network, reference;
    VectorR parameters;
    unique_ptr<Loss> plain_loss, exact_loss;

    explicit Twins(Index training = samples_number, const function<unique_ptr<Layer>()>& front = {})
    {
        set_token_data(plain, training);
        set_token_data(exact, training);
        build_embedding_network(network, front);
        build_embedding_network(reference, front);
        set_seed(5);
        network.set_parameters_glorot();
        parameters = network.get_parameters_map();
        reference.set_parameters(parameters);
        plain_loss = make_unique<Loss>(&network, &plain);
        exact_loss = make_unique<Loss>(&reference, &exact);
        plain_loss->set_error(Loss::Error::MeanSquaredError);
        exact_loss->set_error(Loss::Error::MeanSquaredError);
    }
};

// An Adam epoch over the first `training` samples, the others validating it.
struct EpochRun
{
    const char* name = "";
    Index training = samples_number;
    Index batch_size = samples_number;
    bool cuda_graph = false;
};

class ExactInputBatchTest : public ::testing::Test
{
protected:
    void TearDown() override { Configuration::instance().set(Device::CPU, Type::FP32); }
};

}

static bool has_bf16_device()
{
    return device::has_cuda_device() && device::cuda_compute_capability() >= 80;
}

// The error and gradient of one training pass over every sample, read from a
// batch in `batch_config`.
static Step training_step(Loss& loss, const EffectiveConfig& batch_config)
{
    Network& network = *loss.get_network();
    Dataset& dataset = *loss.get_dataset();
    Batch batch(samples_number, &dataset, batch_config);
    batch.fill(dataset.get_sample_indices("Training"), dataset.get_feature_selection());
#ifdef OPENNN_HAS_CUDA
    if (network.is_gpu())
    {
        batch.upload_to_device_batch_async(batch, device::get_transfer_stream());
        batch.wait_h2d_complete();
    }
#endif
    ForwardPropagation forward(samples_number, &network);
    BackPropagation backward(samples_number, loss);
    network.forward_propagate(batch.get_inputs(), forward, ForwardPropagationMode::Training);
    const float error = loss.back_propagate(batch, forward, backward).error;
    backward.gradient.migrate_to(Device::CPU);
    return {error, backward.gradient.as_vector()};
}

// The parameters after the Adam epoch `run` describes.
static VectorR adam_epoch(Loss& loss, const EpochRun& run = {})
{
    Adam adam(&loss);
    adam.set_learning_rate(1.0e-2f);
    adam.set_maximum_epochs(1);
    adam.set_batch_size(run.batch_size);
    adam.set_cuda_graph(run.cuda_graph);
    adam.set_shuffle(false);
    adam.set_restore_best(false);
    adam.set_display(false);
    adam.train();
    EXPECT_FALSE(adam.get_cuda_graph_capture_failed());
    Network& network = *loss.get_network();
    const Network::HostAccess on_host(network);
    return as_const(network).get_parameters_map();
}

// The epoch over the plain dataset ends where the one over the exact dataset does.
static void expect_same_epoch(Twins& twins, const EpochRun& run = {})
{
    const VectorR actual = adam_epoch(*twins.plain_loss, run);
    const VectorR expected = adam_epoch(*twins.exact_loss, run);
    ASSERT_EQ(actual.size(), expected.size());
    const float travelled = (expected - twins.parameters).norm();
    ASSERT_GT(travelled, 0.0f);
    EXPECT_LE((actual - expected).norm(), 1.0e-6f * travelled);
}

static void expect_same_step(const Step& actual, const Step& expected)
{
    ASSERT_EQ(actual.gradient.size(), expected.gradient.size());
    ASSERT_GT(expected.gradient.norm(), 0.0f);
    EXPECT_NEAR(actual.error, expected.error, 1.0e-6f * abs(expected.error));
    EXPECT_LE((actual.gradient - expected.gradient).norm(), 1.0e-6f * expected.gradient.norm());
}

// BF16 inference of build_embedding_network behind `front`, deployed for
// inference, equals the CPU result exactly, from host inputs and from a device
// batch in the network's batch configuration, and refuses a device batch that
// rounds the ids (set_row_sums).
static void expect_bf16_deployment_keeps_ids(const function<unique_ptr<Layer>()>& front = {})
{
    const Index embedding = front ? 1 : 0;
    Configuration::instance().set(Device::CPU, Type::FP32);
    Network cpu;
    build_embedding_network(cpu, front);
    ASSERT_NO_FATAL_FAILURE(set_row_sums(cpu, embedding, embedding + 2));
    const VectorR parameters = cpu.get_parameters_map();
    cpu.set_parameters(parameters);
    const MatrixR ids = token_ids();
    const MatrixR expected = cpu.calculate_outputs(ids);
    ASSERT_EQ(expected.rows(), samples_number);
    ASSERT_EQ(expected.cols(), 1);

    Configuration::instance().set(Device::CUDA, Type::BF16);
    Network gpu;
    build_embedding_network(gpu, front);
    gpu.set_parameters(parameters);
    gpu.upload_parameters_for_inference();
    EXPECT_FALSE(gpu.accepts_bf16_input(-1));

    // Host inputs, staged by the network.
    const MatrixR staged = gpu.calculate_outputs(ids);
    ASSERT_EQ(staged.rows(), expected.rows());
    ASSERT_EQ(staged.cols(), expected.cols());
    EXPECT_EQ(staged, expected);

    // Device inputs from a batch in the network's batch configuration.
    TabularDataset dataset(samples_number, Shape{sequence_length}, Shape{1});
    set_token_data(dataset);
    vector<Index> rows(static_cast<size_t>(samples_number));
    iota(rows.begin(), rows.end(), Index(0));
    const auto device_batch = [&](const EffectiveConfig& config)
    {
        auto batch = make_unique<Batch>(samples_number, &dataset, config);
        batch->fill(rows, dataset.get_feature_selection(), FillMode::Inference);
#ifdef OPENNN_HAS_CUDA
        batch->upload_to_device_batch_async(*batch, device::get_transfer_stream());
        batch->wait_h2d_complete();
#endif
        return batch;
    };

    const EffectiveConfig batch_config = gpu.get_batch_config(dataset.get_input_source_index());
    EXPECT_EQ(batch_config.training_type, Type::FP32);
    const auto exact = device_batch(batch_config);
    ASSERT_EQ(exact->input.type, Type::FP32);
    ForwardPropagation forward(samples_number, &gpu, ForwardPropagationMode::Inference);
    const TensorView output = gpu.calculate_outputs_resident(exact->get_inputs(), forward, false);
    ASSERT_EQ(output.size(), samples_number);
    vector<float> actual(static_cast<size_t>(samples_number));
    copy_device_to_host_float(output.get_data(), output.get_type(), output.size(), actual.data(),
                              device::get_compute_stream());
    device::synchronize();
    for (Index sample = 0; sample < samples_number; ++sample)
        EXPECT_EQ(actual[size_t(sample)], expected(sample, 0)) << "sample " << sample;

    const auto rounded = device_batch(gpu.get_config());
    ASSERT_EQ(rounded->input.type, Type::BF16);
    EXPECT_THROW(gpu.calculate_outputs_resident(rounded->get_inputs(), forward, false), runtime_error);
}

TEST_F(ExactInputBatchTest, CpuBatchesAndStepsAreUnchanged)
{
    Configuration::instance().set(Device::CPU, Type::FP32);
    Twins twins;

    const EffectiveConfig config = twins.network.get_config();
    const EffectiveConfig batch_config = twins.network.get_batch_config(twins.plain.get_input_source_index());
    EXPECT_FALSE(twins.network.accepts_bf16_input(-1));
    EXPECT_EQ(batch_config.device, config.device);
    EXPECT_EQ(batch_config.training_type, config.training_type);
    EXPECT_EQ(batch_config.generation, config.generation);
    EXPECT_EQ(Batch::get_input_type(twins.plain, config), Type::FP32);

    const Step expected = training_step(*twins.exact_loss, twins.reference.get_config());
    expect_same_step(training_step(*twins.plain_loss, batch_config), expected);
    expect_same_step(training_step(*twins.plain_loss, config), expected);
}

TEST_F(ExactInputBatchTest, OnlyInputsWithAnExactReaderStayFp32)
{
    if (!has_bf16_device()) GTEST_SKIP() << "BF16 needs a CUDA device of compute capability 8.0 or newer.";

    for (const Type type : {Type::FP32, Type::BF16})
    {
        SCOPED_TRACE(type == Type::BF16 ? "CUDA BF16" : "CUDA FP32");
        Configuration::instance().set(Device::CUDA, type);
        const bool bf16 = type == Type::BF16;

        // Token ids into input 0, features into input 1, summed into one output.
        Network network;
        const Index ids = network.add_layer(
            make_unique<Embedding>(Shape{vocabulary_size, sequence_length}, embedding_dimension), {-1});
        const Index features = network.add_layer(
            make_unique<opennn::Dense>(Shape{sequence_length, 3}, Shape{embedding_dimension}, "Tanh"), {-2});
        network.add_layer(make_unique<Addition>(Shape{sequence_length, embedding_dimension}), {ids, features});
        network.compile();

        EXPECT_FALSE(network.accepts_bf16_input(-1));
        EXPECT_EQ(network.accepts_bf16_input(-2), bf16);
        EXPECT_EQ(network.get_batch_config(-1).training_type, Type::FP32);
        EXPECT_EQ(network.get_batch_config(-2).training_type, type);
        EXPECT_EQ(network.get_batch_config(-1).device, Device::CUDA);

        // The dataset keeps its veto, as the language datasets use it.
        const TabularDataset plain(2, Shape{sequence_length, 3}, Shape{1});
        const ExactInputDataset exact(2, Shape{sequence_length, 3}, Shape{1});
        EXPECT_EQ(Batch::get_input_type(plain, network.get_batch_config(-2)), bf16 ? Type::BF16 : Type::FP32);
        EXPECT_EQ(Batch::get_input_type(exact, network.get_batch_config(-2)), Type::FP32);
        EXPECT_EQ(Batch::get_input_type(plain, network.get_batch_config(-1)), Type::FP32);

        // A network of Dense layers keeps its BF16 batches.
        Network dense;
        dense.add_layer(make_unique<opennn::Dense>(Shape{3}, Shape{2}, "Identity"));
        dense.compile();
        TabularDataset dataset(2, Shape{3}, Shape{2});
        const Batch batch(2, &dataset, dense.get_batch_config(dataset.get_input_source_index()));
        EXPECT_EQ(batch.input.type, bf16 ? Type::BF16 : Type::FP32);
    }
}

TEST_F(ExactInputBatchTest, Bf16StepOverAPlainDatasetMatchesAnExactInputDataset)
{
    if (!has_bf16_device()) GTEST_SKIP() << "BF16 needs a CUDA device of compute capability 8.0 or newer.";

    Configuration::instance().set(Device::CUDA, Type::BF16);
    Twins twins;
    const EffectiveConfig batch_config = twins.network.get_batch_config(twins.plain.get_input_source_index());
    EXPECT_EQ(Batch::get_input_type(twins.plain, batch_config), Type::FP32);

    const Step expected = training_step(*twins.exact_loss, twins.reference.get_config());
    expect_same_step(training_step(*twins.plain_loss, batch_config), expected);

    // The network's own configuration rounds the ids to BF16, which the
    // Embedding would read as FP32: the pass refuses the batch.
    EXPECT_EQ(Batch::get_input_type(twins.plain, twins.network.get_config()), Type::BF16);
    EXPECT_THROW(training_step(*twins.plain_loss, twins.network.get_config()), runtime_error);
}

// Each run reaches other batches of Optimizer::train: one batch of every
// sample; the CUDA-graph slots; a remainder batch; and, with fewer training
// samples than a batch and more validation samples, the validation pool, its
// transfers and its remainder batch.
TEST_F(ExactInputBatchTest, Bf16AdamEpochOverAPlainDatasetMatchesAnExactInputDataset)
{
    if (!has_bf16_device()) GTEST_SKIP() << "BF16 needs a CUDA device of compute capability 8.0 or newer.";

    Configuration::instance().set(Device::CUDA, Type::BF16);
    const vector<EpochRun> runs{{"one batch", samples_number, samples_number, false},
                                {"CUDA graphs", samples_number, samples_number / 2, true},
                                {"remainder batch", samples_number, 3, false},
                                {"validation", 2, 4, false}};
    for (const EpochRun& run : runs)
    {
        SCOPED_TRACE(run.name);
        Twins twins(run.training);
        expect_same_epoch(twins, run);
    }
}

// The Scaling that opens the network takes the dataset's scalers in training,
// which skips it over the inputs the dataset scales: the Embedding behind it
// reads the ids of the batches.
TEST_F(ExactInputBatchTest, Bf16AdamEpochBehindAnOpeningScalingKeepsTokenIds)
{
    if (!has_bf16_device()) GTEST_SKIP() << "BF16 needs a CUDA device of compute capability 8.0 or newer.";

    Configuration::instance().set(Device::CUDA, Type::BF16);
    Twins twins(samples_number, [] { return make_unique<Scaling>(Shape{sequence_length}); });
    twins.plain.set_variable_scalers("None");
    twins.exact.set_variable_scalers("None");
    EXPECT_FALSE(twins.network.accepts_bf16_input(-1));
    expect_same_epoch(twins);
}

TEST_F(ExactInputBatchTest, Bf16DeploymentKeepsTokenIdsAbove256)
{
    if (!has_bf16_device()) GTEST_SKIP() << "BF16 needs a CUDA device of compute capability 8.0 or newer.";

    expect_bf16_deployment_keeps_ids();
}

// A Flatten, or a Scaling without scalers, hands the Embedding a view of the
// input: the input stays FP32 all the same.
TEST_F(ExactInputBatchTest, Bf16DeploymentKeepsTokenIdsBehindAView)
{
    if (!has_bf16_device()) GTEST_SKIP() << "BF16 needs a CUDA device of compute capability 8.0 or newer.";

    const vector<pair<string, function<unique_ptr<Layer>()>>> fronts{
        {"Flatten", [] { return make_unique<Flatten>(Shape{sequence_length}); }},
        {"Scaling without scalers", [] { return make_unique<Scaling>(Shape{sequence_length}, ScalerMethod::None); }}};
    for (const auto& front : fronts)
    {
        SCOPED_TRACE(front.first);
        expect_bf16_deployment_keeps_ids(front.second);
    }
}

// BF16 inference of build_two_input_network with a Scaling of `direction`,
// deployed for inference, equals the CPU result exactly from host inputs
// (set_row_sums); with `none_after_compile`, after None scalers are set on the
// Scaling without compiling again. The Dense of the features adds zeros.
static void expect_bf16_deployment_keeps_ids_behind(Scaling::Direction direction, bool none_after_compile)
{
    MatrixR features(samples_number, features_number);
    for (Index sample = 0; sample < samples_number; ++sample)
        for (Index feature = 0; feature < features_number; ++feature)
            features(sample, feature) = float(sample + feature);
    MatrixR ids = token_ids();
    const vector<TensorView> inputs{TensorView(features.data(), {samples_number, features_number}),
                                    TensorView(ids.data(), {samples_number, sequence_length})};
    const auto set_scalers = [none_after_compile](Network& network)
    {
        if (none_after_compile) dynamic_cast<Scaling&>(*network.get_layer(1)).set_scalers(ScalerMethod::None);
    };

    Configuration::instance().set(Device::CPU, Type::FP32);
    Network cpu;
    build_two_input_network(cpu, direction);
    for (TensorView& view : cpu.get_layer(0)->get_parameter_views()) view.as_vector().setZero();
    ASSERT_NO_FATAL_FAILURE(set_row_sums(cpu, 2, 5));
    const VectorR parameters = cpu.get_parameters_map();
    cpu.set_parameters(parameters);
    set_scalers(cpu);
    const MatrixR expected = cpu.calculate_outputs(inputs);
    ASSERT_EQ(expected.rows(), samples_number);
    ASSERT_EQ(expected.cols(), 1);

    Configuration::instance().set(Device::CUDA, Type::BF16);
    Network gpu;
    build_two_input_network(gpu, direction);
    gpu.set_parameters(parameters);
    gpu.upload_parameters_for_inference();
    EXPECT_TRUE(gpu.accepts_bf16_input(-1));
    EXPECT_FALSE(gpu.accepts_bf16_input(-2));
    set_scalers(gpu);

    MatrixR inferred;
    ASSERT_NO_THROW(inferred = gpu.calculate_outputs(inputs));
    ASSERT_EQ(inferred.rows(), expected.rows());
    ASSERT_EQ(inferred.cols(), expected.cols());
    EXPECT_EQ(inferred, expected);
}

// The Embedding reads the ids exactly behind a Scaling that is not the first
// layer and computes when compile() runs: one of either direction that None
// scalers, set without compiling again, make a view, and an Unscaling, which
// writes FP32. The features, which only a Dense reads, keep their BF16 casts.
TEST_F(ExactInputBatchTest, Bf16DeploymentKeepsTokenIdsBehindAScalingPastTheFirstLayer)
{
    if (!has_bf16_device()) GTEST_SKIP() << "BF16 needs a CUDA device of compute capability 8.0 or newer.";

    struct Case
    {
        const char* name = "";
        Scaling::Direction direction = Scaling::Direction::Direct;
        bool none_after_compile = false;
    };
    const vector<Case> cases{{"Scaling set to None", Scaling::Direction::Direct, true},
                             {"Unscaling set to None", Scaling::Direction::Inverse, true},
                             {"Unscaling", Scaling::Direction::Inverse, false}};
    for (const Case& c : cases)
    {
        SCOPED_TRACE(c.name);
        expect_bf16_deployment_keeps_ids_behind(c.direction, c.none_after_compile);
    }
}

// A Dense that computes in BF16 hands the Embedding rounded ids: the Embedding
// refuses them, and its message names it.
TEST_F(ExactInputBatchTest, Bf16EmbeddingRefusesIdsALayerRounded)
{
    if (!has_bf16_device()) GTEST_SKIP() << "BF16 needs a CUDA device of compute capability 8.0 or newer.";

    Configuration::instance().set(Device::CUDA, Type::BF16);
    Network network;
    build_embedding_network(network, []
        { return make_unique<opennn::Dense>(Shape{sequence_length}, Shape{sequence_length}, "Identity"); });
    EXPECT_TRUE(network.accepts_bf16_input(-1));
    network.set_parameters_glorot();
    network.upload_parameters_for_inference();

    const string name = "Embedding '" + network.get_layer(1)->get_label() + "'";
    try
    {
        network.calculate_outputs(token_ids());
        ADD_FAILURE() << "The Embedding read the BF16 output of the Dense.";
    }
    catch (const runtime_error& error)
    {
        EXPECT_NE(string(error.what()).find(name), string::npos) << error.what();
    }
}

#endif
