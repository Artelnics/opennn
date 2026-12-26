// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"

#include "opennn/dataset/batch.h"
#include "opennn/core/configuration.h"
#include "opennn/dataset/tabular_dataset.h"
#include "tests/common/test_helpers.h"

#include <omp.h>

using namespace opennn;

TEST(BatchTest, FreshCpuBatchUsesConfiguredDevice)
{
    TabularDataset dataset(2, {3}, {1});
    const EffectiveConfig config{Device::CPU, Type::FP32, 0};

    Batch batch(2, &dataset, config);

    EXPECT_FALSE(batch.uses_cuda());
    EXPECT_EQ(batch.input.buffer.get_device(), Device::CPU);
    EXPECT_EQ(batch.input.buffer.byte_size(), 2 * 3 * Index(sizeof(float)));
}

TEST(BatchTest, ValidationQueueIsDerivedFromPoolOwnership)
{
    BatchPools pools;

    EXPECT_EQ(&pools.validation_queue(), &pools.training_empty_queue);

    pools.validation_pool.emplace_back();
    EXPECT_EQ(&pools.validation_queue(), &pools.validation_empty_queue);
}

TEST(BatchTest, PrefetchSessionPublishesBatchesWithoutPointerSentinels)
{
    TabularDataset dataset(2, {3}, {1});
    const EffectiveConfig config{Device::CPU, Type::FP32, 0};
    Batch batch(2, &dataset, config);
    ThreadSafeQueue<Batch*> queue;
    BatchPrefetchSession session(queue, 1);

    EXPECT_TRUE(session.publish(0, &batch));

    EXPECT_EQ(session.wait(0), &batch);
}

TEST(BatchTest, PrefetchSessionWakesWaitersWithTheWorkerError)
{
    ThreadSafeQueue<Batch*> queue;
    BatchPrefetchSession session(queue, 1);

    try
    {
        throw runtime_error("prefetch failed");
    }
    catch (...)
    {
        session.capture_current_exception();
    }

    EXPECT_FALSE(session.publish(0, nullptr));
    EXPECT_THROW(session.wait(0), runtime_error);
}

namespace
{

class ThreadRecordingDataset : public TabularDataset
{
public:
    ThreadRecordingDataset() : TabularDataset(2, {1}, {1}) { set_data_constant(0.5f); }
    void fill_batch(Batch& batch, const vector<Index>& indices,
                    const FeatureSelection& features, FillMode mode) const override
    {
        threads_seen = omp_get_max_threads();
        if (fail) throw runtime_error("test fill failure");
        TabularDataset::fill_batch(batch, indices, features, mode);
    }
    mutable int threads_seen = 0;
    bool fail = false;
};

}

TEST(BatchTest, PrefetchReturnsBatchToQueueWhenFillThrows)
{
    ThreadRecordingDataset dataset;
    dataset.fail = true;
    const auto features = dataset.get_feature_selection();
    const vector<vector<Index>> batches{{0, 1}};
    Batch batch(2, &dataset, {Device::CPU, Type::FP32, 0});
    ThreadSafeQueue<Batch*> queue;
    queue.push(&batch);
    {
        BatchPrefetchSession session(queue, batches, features, FillMode::Training, 1);
        try
        {
            session.wait(0);
            FAIL() << "Expected the fill error from the prefetch worker";
        }
        catch (const runtime_error& error)
        {
            EXPECT_STREQ(error.what(), "test fill failure");
        }
    }

    queue.close();
    Batch* returned = nullptr;
    ASSERT_TRUE(queue.wait_pop(returned));
    EXPECT_EQ(returned, &batch);
    EXPECT_FALSE(queue.wait_pop(returned));
}

TEST(BatchTest, PrefetchWorkersDeliverBatchesInIterationOrder)
{
    TabularDataset dataset(4, {1}, {1});
    MatrixR data(4, 2);
    data << 10, 0, 20, 1, 30, 0, 40, 1;
    dataset.set_data(data);
    const auto features = dataset.get_feature_selection();
    const vector<vector<Index>> batches{{3}, {1}, {0}, {2}};
    const EffectiveConfig config{Device::CPU, Type::FP32, 0};
    Batch first(1, &dataset, config), second(1, &dataset, config);
    ThreadSafeQueue<Batch*> queue;
    queue.push(&first);
    queue.push(&second);
    atomic<int> fills{0};
    {
        BatchPrefetchSession session(queue, batches, features, FillMode::Validation, 2,
                                     [&](auto, auto) { ++fills; });
        for (Index i = 0; i < Index(batches.size()); ++i)
        {
            Batch* batch = session.wait(i);
            ASSERT_NE(batch, nullptr);
            EXPECT_EQ(*batch->get_inputs().front().as<float>(), data(batches[size_t(i)][0], 0));
            queue.push(batch);
        }
    }
    EXPECT_EQ(fills.load(), 4);
}

#ifdef OPENNN_HAS_CUDA

namespace
{

std::array<float, 4> read_cuda_dataset_batch(TabularDataset& dataset, FillMode mode = FillMode::Validation,
                                            bool expect_resident = true)
{
    const EffectiveConfig config{Device::CUDA, Type::FP32, 0};
    Batch staged(2, &dataset, config, true);
    Batch destination(2, &dataset, config);
    staged.fill({0, 1}, dataset.get_feature_selection(), mode);
    EXPECT_EQ(staged.device_gather.has_value(), expect_resident);
    const DeviceStream stream = device::get_compute_stream();
    staged.upload_to_device_batch_async(destination, stream);
    std::array<float, 4> values{};
    device::copy_async(values.data(), destination.input.buffer.data(), 2 * sizeof(float),
                       device::CopyKind::DeviceToHost, stream);
    device::copy_async(values.data() + 2, destination.target.buffer.data(), 2 * sizeof(float),
                       device::CopyKind::DeviceToHost, stream);
    device::synchronize(stream);
    return values;
}

TEST(BatchTest, CudaFillRestoresCallerThreadsAfterSuccessAndFailure)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "CUDA device unavailable.";
    const opennn_test::ScopedEnvironmentVariable threads("OPENNN_BATCH_THREADS", "2");
    ThreadRecordingDataset dataset;
    Batch batch(2, &dataset, {Device::CUDA, Type::FP32, 0}, true);
    const int previous = omp_get_max_threads();
    ScopeExit restore([previous] { omp_set_num_threads(previous); });
    omp_set_num_threads(4);
    batch.fill({0, 1}, dataset.get_feature_selection());
    EXPECT_EQ(dataset.threads_seen, 2);
    EXPECT_EQ(omp_get_max_threads(), 4);
    dataset.fail = true;
    EXPECT_THROW(batch.fill({0, 1}, dataset.get_feature_selection()), runtime_error);
    EXPECT_EQ(omp_get_max_threads(), 4);
}

}

TEST(BatchTest, DatasetMutationsRefreshCudaBatches)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "CUDA device unavailable.";
    TabularDataset dataset(2, {1}, {1});
    MatrixR first(2, 2);
    first << 1.0f, 10.0f, 2.0f, 20.0f;
    dataset.set_data(first);
    dataset.enable_device_residency();
    ASSERT_TRUE(dataset.is_device_resident());

    const MatrixR replacement = 100.0f * first;
    dataset.set_data(replacement);
    EXPECT_FALSE(dataset.is_device_resident());
    EXPECT_EQ(dataset.get_device_data_columns(), 0);
    dataset.enable_device_residency();
    EXPECT_EQ(read_cuda_dataset_batch(dataset),
              (std::array<float, 4>{100.0f, 200.0f, 1000.0f, 2000.0f}));

    dataset.set_data(MatrixR(first));
    EXPECT_FALSE(dataset.is_device_resident());
    dataset.enable_device_residency();
    EXPECT_EQ(read_cuda_dataset_batch(dataset),
              (std::array<float, 4>{1.0f, 2.0f, 10.0f, 20.0f}));

    dataset.set_data_constant(7.0f);
    EXPECT_FALSE(dataset.is_device_resident());
    dataset.enable_device_residency();
    EXPECT_EQ(read_cuda_dataset_batch(dataset),
              (std::array<float, 4>{7.0f, 7.0f, 7.0f, 7.0f}));
    dataset.set_storage_mode(Dataset::StorageMode::BinaryFile);
    EXPECT_FALSE(dataset.is_device_resident());
    EXPECT_EQ(dataset.get_device_data_columns(), 0);
}

TEST(BatchTest, TrainingScalingRefreshesCudaBatchesWithoutLosingInputTransform)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "CUDA device unavailable.";
    TabularDataset dataset(2, {1}, {1});
    MatrixR raw(2, 2);
    raw << 1.0f, 10.0f, 2.0f, 20.0f;
    dataset.set_data(raw);
    dataset.set_sample_roles(SampleRole::Training);
    dataset.set_variable_scalers("MinimumMaximum");
    dataset.enable_device_residency();
    dataset.prepare_training_scaling(VariableRole::Input, FeatureScaling{}, 1);
    EXPECT_FALSE(dataset.is_device_resident());
    dataset.prepare_training_scaling(VariableRole::Target, FeatureScaling{}, 1);
    dataset.enable_device_residency();
    EXPECT_EQ(read_cuda_dataset_batch(dataset),
              (std::array<float, 4>{-1.0f, 1.0f, -1.0f, 1.0f}));
    EXPECT_EQ(read_cuda_dataset_batch(dataset, FillMode::Inference, false),
              (std::array<float, 4>{1.0f, 2.0f, 10.0f, 20.0f}));

    FeatureScaling target_scaling;
    target_scaling.min_range = 0.0f;
    dataset.prepare_training_scaling(VariableRole::Target, target_scaling, 1);
    EXPECT_FALSE(dataset.is_device_resident());
    dataset.enable_device_residency();
    EXPECT_EQ(read_cuda_dataset_batch(dataset),
              (std::array<float, 4>{-1.0f, 1.0f, 0.0f, 1.0f}));

    // Editing the data drops the training transforms along with the resident copy.
    MatrixR edited(2, 2);
    edited << -1.0f, 10.0f, 1.0f, 20.0f;
    dataset.set_data(edited);
    EXPECT_FALSE(dataset.is_device_resident());
    dataset.enable_device_residency();
    EXPECT_EQ(read_cuda_dataset_batch(dataset),
              (std::array<float, 4>{-1.0f, 1.0f, 10.0f, 20.0f}));
}

TEST(BatchTest, FreshCudaBatchUsesConfiguredDevice)
{
    TabularDataset dataset(2, {3}, {1});
    const EffectiveConfig config{Device::CUDA, Type::FP32, 0};

    Batch batch(2, &dataset, config);

    EXPECT_TRUE(batch.uses_cuda());
    EXPECT_EQ(batch.input.buffer.get_device(), Device::CUDA);
    EXPECT_EQ(batch.input.buffer.byte_size(), 2 * 3 * Index(sizeof(float)));
}

TEST(BatchTest, CudaPrefetchBatchKeepsDeviceIdentityWithoutDeviceStorage)
{
    TabularDataset dataset(2, {3}, {1});
    const EffectiveConfig config{Device::CUDA, Type::FP32, 0};

    Batch batch(2, &dataset, config, true);

    EXPECT_TRUE(batch.uses_cuda());
    EXPECT_EQ(batch.input.buffer.get_device(), Device::CUDA);
    EXPECT_EQ(batch.input.buffer.byte_size(), 0);
}

TEST(BatchTest, CudaDeviceOnlyBatchReceivesUploadsWithoutHostStaging)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "CUDA device unavailable.";
    TabularDataset dataset(2, {1}, {1});
    MatrixR raw(2, 2);
    raw << 1.0f, 10.0f, 2.0f, 20.0f;
    dataset.set_data(raw);
    const FeatureSelection features = dataset.get_feature_selection();
    for (const Type dtype : {Type::FP32, Type::BF16})
    {
        if (dtype == Type::BF16 && device::cuda_compute_capability() < 80) continue;
        SCOPED_TRACE(dtype == Type::BF16 ? "BF16" : "FP32");
        const EffectiveConfig config{Device::CUDA, dtype, 0};
        Batch staged(2, &dataset, config, true);
        Batch destination(2, &dataset, config, BatchStorage::DeviceOnly);
        EXPECT_TRUE(destination.input.has_data() && destination.target.has_data());
        EXPECT_FALSE(destination.input.host || destination.target.host || destination.input_host_bf16);
        EXPECT_THROW(destination.fill({0, 1}, features), runtime_error);

        staged.fill({0, 1}, features, FillMode::Inference);
        staged.upload_to_device_batch_async(destination, device::get_transfer_stream());
        staged.wait_h2d_on_compute_stream();
        const DeviceStream stream = device::get_compute_stream();
        std::array<float, 4> values{};
        copy_device_to_host_float(destination.input.buffer.data(), destination.input.type, 2,
                                  values.data(), stream);
        device::copy_async(values.data() + 2, destination.target.buffer.data(), 2 * sizeof(float),
                           device::CopyKind::DeviceToHost, stream);
        device::synchronize(stream);
        EXPECT_EQ(values, (std::array<float, 4>{1.0f, 2.0f, 10.0f, 20.0f}));
    }
}

#endif
