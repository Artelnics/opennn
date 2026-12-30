// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"
#include "tests/common/device_test_helpers.h"
#include "tests/common/test_helpers.h"

#include "opennn/core/configuration.h"
#include "opennn/core/device_backend.h"
#include "opennn/core/log.h"
#include "opennn/core/tensor_operations.h"
#include "opennn/core/tensor_types.h"

#include <cstdlib>
#include <filesystem>
#include <format>
#include <chrono>
#include <thread>

using namespace opennn;

#ifdef OPENNN_HAS_CUDA
namespace
{
// Constructed before main initializes the backend, so destruction exercises
// GPU storage that outlives the backend and block cache.
Buffer static_cuda_buffer;

void CUDART_CB delay_compute(void*)
{
    // Keep work pending on the nonblocking stream so a default-stream copy
    // cannot accidentally pass merely because the GPU finished first.
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
}
}

TEST(DeviceBackendDeathTest, StaticCudaBufferExitsCleanly)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT({
        static_cuda_buffer.resize_bytes(256, Device::CUDA);
        std::exit(EXIT_SUCCESS);
    }, ::testing::ExitedWithCode(EXIT_SUCCESS), "");
}

TEST(DeviceBackendTest, BufferMigrationWaitsForPendingCompute)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    Buffer values(Device::CUDA);
    values.resize_bytes(256, Device::CUDA);
    values.setZero();
    device::synchronize();
    const auto stream = device::get_compute_stream();
    ASSERT_EQ(cudaLaunchHostFunc(stream, delay_compute, nullptr), cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(values.data(), 0x5a, 256, stream), cudaSuccess);
    values.migrate_to(Device::CPU);
    device::synchronize(stream);
    EXPECT_TRUE(std::all_of(values.as<unsigned char>(), values.as<unsigned char>() + 256,
                            [](unsigned char value) { return value == 0x5a; }));
}

TEST(DeviceBackendTest, DefaultClearFollowsPendingCompute)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    Buffer values(Device::CUDA);
    values.resize_bytes(256, Device::CUDA);
    const auto stream = device::get_compute_stream();
    ASSERT_EQ(cudaLaunchHostFunc(stream, delay_compute, nullptr), cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(values.data(), 0x5a, 256, stream), cudaSuccess);
    values.setZero();
    values.migrate_to(Device::CPU, stream);
    EXPECT_TRUE(std::all_of(values.as<unsigned char>(), values.as<unsigned char>() + 256,
                            [](unsigned char value) { return value == 0; }));
}

TEST(DeviceBackendTest, DefaultUploadFollowsPendingCompute)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    Buffer values(Device::CUDA);
    values.resize_bytes(256, Device::CUDA);
    const auto stream = device::get_compute_stream();
    ASSERT_EQ(cudaLaunchHostFunc(stream, delay_compute, nullptr), cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(values.data(), 0, 256, stream), cudaSuccess);
    const std::vector<unsigned char> source(256, 0x5a);
    device::copy_async(values.data(), source.data(), 256, device::CopyKind::HostToDevice);
    values.migrate_to(Device::CPU, stream);
    EXPECT_TRUE(std::all_of(values.as<unsigned char>(), values.as<unsigned char>() + 256,
                            [](unsigned char value) { return value == 0x5a; }));
}
#endif

TEST(DeviceBackendTest, IsCudaBuildMatchesBuild)
{
#ifdef OPENNN_HAS_CUDA
    EXPECT_TRUE(device::is_cuda_build());
#else
    EXPECT_FALSE(device::is_cuda_build());
#endif
}

TEST(DeviceBackendTest, HasCudaDeviceMatchesBuild)
{
#ifdef OPENNN_HAS_CUDA
    EXPECT_EQ(device::has_cuda_device(), device::cuda_compute_capability() > 0);
#else
    EXPECT_FALSE(device::has_cuda_device());
#endif
}

TEST(DeviceBackendTest, ComputeCapabilityMatchesBuild)
{
    if (device::has_cuda_device())
        EXPECT_GT(device::cuda_compute_capability(), 0);
    else
        EXPECT_EQ(device::cuda_compute_capability(), -1);
}

TEST(DeviceBackendTest, AvailableMemoryMatchesBuild)
{
    if (device::has_cuda_device())
        EXPECT_GT(device::available_memory(), 0u);
    else
        EXPECT_THROW(device::available_memory(), runtime_error);
}

TEST(DeviceBackendTest, AllocationGrowthFlagRoundTrips)
{
    const bool previous = device::cuda_allocation_growth_forbidden();

    device::set_cuda_allocation_growth_forbidden(true);
    EXPECT_TRUE(device::cuda_allocation_growth_forbidden());

    device::set_cuda_allocation_growth_forbidden(false);
    EXPECT_FALSE(device::cuda_allocation_growth_forbidden());

    device::set_cuda_allocation_growth_forbidden(previous);
}

TEST(DeviceBackendTest, GrowthGuardMatchesBuild)
{
    const bool previous = device::cuda_allocation_growth_forbidden();

    device::set_cuda_allocation_growth_forbidden(false);

    {
        device::CudaAllocationGrowthGuard guard(true);
        EXPECT_EQ(device::cuda_allocation_growth_forbidden(), device::is_cuda_build());
    }

    EXPECT_FALSE(device::cuda_allocation_growth_forbidden());

    device::set_cuda_allocation_growth_forbidden(previous);
}

TEST(DeviceBackendTest, AllocateZeroBytesReturnsNull)
{
    EXPECT_EQ(device::allocate(Device::CPU, 0), nullptr);
}

TEST(DeviceBackendTest, AllocateNegativeBytesThrows)
{
    EXPECT_THROW(device::allocate(Device::CPU, -1), runtime_error);
}

TEST(DeviceBackendTest, BoundedCacheRetainsHitsAndLimitsEntries)
{
    unordered_map<int, string> entries;

    detail::bounded_cache_entry(entries, 1, 2) = "one";
    detail::bounded_cache_entry(entries, 2, 2) = "two";

    EXPECT_EQ(detail::bounded_cache_entry(entries, 1, 2), "one");
    EXPECT_EQ(entries.size(), 2);

    detail::bounded_cache_entry(entries, 3, 2) = "three";

    EXPECT_EQ(entries.size(), 2);
    EXPECT_TRUE(entries.contains(3));
}

TEST(DeviceBackendTest, AllocateAutoDeviceThrows)
{
    EXPECT_THROW(device::allocate(Device::Auto, 16), runtime_error);
}

TEST(DeviceBackendTest, AllocateAndDeallocateHostMemory)
{
    const Index byte_count = 64;

    void* pointer = device::allocate(Device::CPU, byte_count);
    ASSERT_NE(pointer, nullptr);

    device::set_zero(pointer, byte_count, Device::CPU);

    const unsigned char* bytes = static_cast<const unsigned char*>(pointer);
    for (Index i = 0; i < byte_count; i++)
        EXPECT_EQ(bytes[i], 0);

    device::deallocate(Device::CPU, pointer, byte_count);
}

TEST(DeviceBackendTest, DeallocateNullIsSafe)
{
    EXPECT_NO_THROW(device::deallocate(Device::CPU, nullptr, 0));
}

TEST(DeviceBackendTest, SetZeroNegativeThrows)
{
    int value = 7;
    EXPECT_THROW(device::set_zero(&value, -1, Device::CPU), runtime_error);
}

TEST(DeviceBackendTest, SetZeroAutoDeviceThrows)
{
    int value = 7;
    EXPECT_THROW(device::set_zero(&value, sizeof(value), Device::Auto), runtime_error);
}

TEST(DeviceBackendTest, SetZeroAsyncClearsHostBuffer)
{
    const Index byte_count = 32;

#ifdef OPENNN_HAS_CUDA
    if (!device::has_cuda_device())
        GTEST_SKIP() << "no CUDA device available";

    void* device_buffer = device::allocate(Device::CUDA, byte_count);
    ASSERT_NE(device_buffer, nullptr);

    vector<unsigned char> host(static_cast<size_t>(byte_count), 0xFF);
    device::copy_async(device_buffer, host.data(), byte_count,
                       device::CopyKind::HostToDevice, nullptr);
    device::set_zero_async(device_buffer, byte_count, nullptr);
    device::copy_async(host.data(), device_buffer, byte_count,
                       device::CopyKind::DeviceToHost, nullptr);
    device::synchronize(nullptr);

    for (Index i = 0; i < byte_count; i++)
        EXPECT_EQ(host[static_cast<size_t>(i)], 0);

    device::deallocate(Device::CUDA, device_buffer, byte_count);
#else
    void* pointer = device::allocate(Device::CPU, byte_count);
    ASSERT_NE(pointer, nullptr);

    memset(pointer, 0xFF, static_cast<size_t>(byte_count));
    device::set_zero_async(pointer, byte_count, nullptr);

    const unsigned char* bytes = static_cast<const unsigned char*>(pointer);
    for (Index i = 0; i < byte_count; i++)
        EXPECT_EQ(bytes[i], 0);

    device::deallocate(Device::CPU, pointer, byte_count);
#endif
}

TEST(DeviceBackendTest, CopyHostToHostCopiesBytes)
{
    const Index count = 5;
    const Index byte_count = count * static_cast<Index>(sizeof(float));

    vector<float> source = { 1.0f, 2.0f, 3.0f, 4.0f, 5.0f };
    vector<float> destination(static_cast<size_t>(count), 0.0f);

    device::copy_async(destination.data(), source.data(), byte_count,
                       device::CopyKind::HostToHost, nullptr);

    for (Index i = 0; i < count; i++)
        EXPECT_FLOAT_EQ(destination[static_cast<size_t>(i)], source[static_cast<size_t>(i)]);
}

TEST(DeviceBackendTest, CopyKindFollowsTheDevices)
{
    using device::CopyKind;
    EXPECT_EQ(device::copy_kind(Device::CPU, Device::CPU), CopyKind::HostToHost);
    EXPECT_EQ(device::copy_kind(Device::CPU, Device::CUDA), CopyKind::HostToDevice);
    EXPECT_EQ(device::copy_kind(Device::CUDA, Device::CPU), CopyKind::DeviceToHost);
    EXPECT_EQ(device::copy_kind(Device::CUDA, Device::CUDA), CopyKind::DeviceToDevice);
    EXPECT_THROW(device::copy_kind(Device::Auto, Device::CPU), runtime_error);
    EXPECT_THROW(device::copy_kind(Device::CPU, Device::Auto), runtime_error);
}

TEST(DeviceBackendTest, CopyNegativeBytesThrows)
{
    int source = 1;
    int destination = 0;
    EXPECT_THROW(device::copy_async(&destination, &source, -1,
                                    device::CopyKind::HostToHost, nullptr),
                 runtime_error);
}

TEST(DeviceBackendTest, CopyDeviceKindMatchesBuild)
{
#ifdef OPENNN_HAS_CUDA
    if (!device::has_cuda_device())
        GTEST_SKIP() << "no CUDA device available";

    const Index count = 6;
    const Index byte_count = count * static_cast<Index>(sizeof(float));

    const vector<float> source = { 1.5f, -2.0f, 3.25f, 0.0f, 42.0f, -7.5f };
    vector<float> destination(static_cast<size_t>(count), 0.0f);

    void* device_buffer = device::allocate(Device::CUDA, byte_count);
    ASSERT_NE(device_buffer, nullptr);

    device::copy_async(device_buffer, source.data(), byte_count,
                       device::CopyKind::HostToDevice, nullptr);
    device::copy_async(destination.data(), device_buffer, byte_count,
                       device::CopyKind::DeviceToHost, nullptr);
    device::synchronize(nullptr);

    for (Index i = 0; i < count; i++)
        EXPECT_FLOAT_EQ(destination[static_cast<size_t>(i)], source[static_cast<size_t>(i)]);

    device::deallocate(Device::CUDA, device_buffer, byte_count);
#else
    int source = 1;
    int destination = 0;
    EXPECT_THROW(device::copy_async(&destination, &source, sizeof(int),
                                    device::CopyKind::HostToDevice, nullptr),
                 runtime_error);
#endif
}

TEST(DeviceBackendTest, CopyZeroBytesIsNoOp)
{
    int source = 99;
    int destination = 7;
    EXPECT_NO_THROW(device::copy_async(&destination, &source, 0,
                                       device::CopyKind::HostToHost, nullptr));
    EXPECT_EQ(destination, 7);
}

TEST(DeviceBackendTest, SynchronizeAndCheckLastErrorAreNoOps)
{
    EXPECT_NO_THROW(device::synchronize(nullptr));
    EXPECT_NO_THROW(device::check_last_error());
}

#ifdef OPENNN_HAS_CUDA
TEST(DeviceBackendTest, CudnnDescriptorOwnsAndReplacesTheCreatedHandle)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "No CUDA device.";
    CudnnDescriptor<DnnTensorDescriptor> source;
    ASSERT_EQ(source.create(), CUDNN_STATUS_SUCCESS);
    const auto first = source.get();
    ASSERT_NE(first, nullptr);
    ASSERT_EQ(source.create(), CUDNN_STATUS_SUCCESS);
    EXPECT_NE(source.get(), first);

    CudnnDescriptor<DnnTensorDescriptor> destination;
    ASSERT_EQ(destination.create(), CUDNN_STATUS_SUCCESS);
    const auto replacement = source.get();
    destination = std::move(source);
    EXPECT_FALSE(source);
    EXPECT_EQ(destination.get(), replacement);
    destination.reset();
    destination.reset();
    EXPECT_FALSE(destination);
}
#endif

TEST(DeviceBackendTest, CudaEventOwnsAndTransfersHandle)
{
    device::CudaEvent event;
    event.create();
    const cudaEvent_t handle = event.get();

    EXPECT_EQ(static_cast<bool>(event), device::has_cuda_device());

    device::CudaEvent moved(std::move(event));

    EXPECT_FALSE(event);
    EXPECT_EQ(moved.get(), handle);

    device::CudaEvent assigned;
    assigned = std::move(moved);

    EXPECT_FALSE(moved);
    EXPECT_EQ(assigned.get(), handle);
}

TEST(DeviceBackendTest, EventOperationsTolerateNull)
{
    EXPECT_NO_THROW(device::synchronize_event(nullptr));
    EXPECT_NO_THROW(device::stream_wait_event(nullptr, nullptr));
}

TEST(DeviceBackendTest, PinnedBufferOwnsAndTransfersAllocation)
{
    const Index byte_count = 128;
    device::PinnedBuffer buffer(byte_count);
    ASSERT_NE(buffer.data(), nullptr);
    EXPECT_EQ(buffer.byte_size(), byte_count);

    memset(buffer.data(), 0, static_cast<size_t>(byte_count));
    void* const pointer = buffer.data();

    device::PinnedBuffer moved(std::move(buffer));
    EXPECT_TRUE(buffer.empty());
    EXPECT_EQ(moved.data(), pointer);

    device::PinnedBuffer assigned;
    assigned = std::move(moved);
    EXPECT_TRUE(moved.empty());
    EXPECT_EQ(assigned.data(), pointer);
}

TEST(DeviceBackendTest, PinnedBufferGrowthDoesNotShrink)
{
    device::PinnedBuffer buffer;
    EXPECT_TRUE(buffer.empty());

    buffer.grow_to(128);
    void* const pointer = buffer.data();
    buffer.grow_to(64);

    EXPECT_EQ(buffer.data(), pointer);
    EXPECT_EQ(buffer.byte_size(), 128);

    buffer.resize_bytes(0);
    EXPECT_TRUE(buffer.empty());
}

TEST(DeviceBackendTest, PinnedBufferRejectsNegativeSize)
{
    EXPECT_THROW((void)device::PinnedBuffer(-8), runtime_error);
    device::PinnedBuffer buffer(32);
    void* const pointer = buffer.data();
    EXPECT_THROW(buffer.resize_bytes(-8), runtime_error);
    EXPECT_THROW(buffer.grow_to(-8), runtime_error);
    EXPECT_EQ(buffer.data(), pointer);
    EXPECT_EQ(buffer.byte_size(), 32);
}

TEST(DeviceBackendTest, ComputeStreamMatchesBuild)
{
    if (device::has_cuda_device())
    {
        EXPECT_NE(device::get_compute_stream(), nullptr);
        EXPECT_NE(device::get_transfer_stream(), nullptr);
        EXPECT_NE(device::get_compute_stream(), device::get_transfer_stream());
    }
    else
    {
        EXPECT_EQ(device::get_compute_stream(), nullptr);
        EXPECT_EQ(device::get_transfer_stream(), nullptr);
    }
}

TEST(DeviceBackendTest, LibraryHandlesMatchBuild)
{
    if (device::has_cuda_device())
    {
        EXPECT_NE(device::get_cublas_handle(), nullptr);
        EXPECT_NE(device::get_cublas_lt_handle(), nullptr);
        EXPECT_NE(device::get_cudnn_handle(), nullptr);
    }
    else
    {
        EXPECT_EQ(device::get_cublas_handle(), nullptr);
        EXPECT_EQ(device::get_cublas_lt_handle(), nullptr);
        EXPECT_EQ(device::get_cudnn_handle(), nullptr);
    }
}

TEST(DeviceBackendTest, Tf32SettingRefreshesExistingHandles)
{
#ifdef OPENNN_HAS_CUDA
    if (!device::has_cuda_device()) GTEST_SKIP() << "CUDA device unavailable.";
#endif
    const bool original = device::allow_tf32();
    const int original_lane = device::active_lane();
    const ScopeExit restore([=] {
        device::set_active_lane(original_lane);
        device::set_allow_tf32(original);
    });

#ifdef OPENNN_HAS_CUDA
    vector<BlasHandle> handles;
    for (int lane = 0; lane < device::lanes_available(); ++lane)
    {
        device::set_active_lane(lane);
        handles.push_back(device::get_cublas_handle());
        ASSERT_NE(handles.back(), nullptr);
    }
#endif
    for (const bool enabled : {false, true, false})
    {
        device::set_allow_tf32(enabled);
        EXPECT_EQ(device::allow_tf32(), enabled);
#ifdef OPENNN_HAS_CUDA
        for (const BlasHandle handle : handles)
        {
            cublasMath_t mode = CUBLAS_DEFAULT_MATH;
            ASSERT_EQ(cublasGetMathMode(handle, &mode), CUBLAS_STATUS_SUCCESS);
            EXPECT_EQ(mode, enabled ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_DEFAULT_MATH);
        }
#endif
    }
}

#ifdef OPENNN_HAS_CUDA
TEST(DeviceBackendTest, LibraryHandlesStayBoundToTheirComputeLane)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "CUDA device unavailable.";
    const int original = device::active_lane();
    const ScopeExit restore([=] { device::set_active_lane(original); });
    for (int lane = 0; lane < device::lanes_available(); ++lane)
    {
        device::set_active_lane(lane);
        const auto stream = device::get_compute_stream();
        const auto blas = device::get_cublas_handle();
        const auto dnn = device::get_cudnn_handle();
        ASSERT_NE(stream, nullptr);
        ASSERT_NE(blas, nullptr);
        ASSERT_NE(dnn, nullptr);
        DeviceStream actual = nullptr;
        ASSERT_EQ(cublasGetStream(blas, &actual), CUBLAS_STATUS_SUCCESS);
        EXPECT_EQ(actual, stream);
        ASSERT_EQ(cudnnGetStream(dnn, &actual), CUDNN_STATUS_SUCCESS);
        EXPECT_EQ(actual, stream);
        EXPECT_EQ(device::get_cublas_handle(), blas);
        EXPECT_EQ(device::get_cudnn_handle(), dnn);
    }
}

TEST(DeviceBackendTest, CublasModeGuardsRestoreIndependently)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "CUDA device unavailable.";

    const BlasHandle handle = device::get_cublas_handle();
    const auto pointer_mode = [handle] {
        BlasPointerMode mode{};
        CHECK_CUBLAS(cublasGetPointerMode(handle, &mode));
        return mode;
    };
    const auto math_mode = [handle] {
        BlasMathMode mode{};
        CHECK_CUBLAS(cublasGetMathMode(handle, &mode));
        return mode;
    };

    const auto original_pointer = pointer_mode();
    const auto original_math = math_mode();
    const auto new_pointer = original_pointer == CUBLAS_POINTER_MODE_HOST
                           ? CUBLAS_POINTER_MODE_DEVICE : CUBLAS_POINTER_MODE_HOST;
    const auto new_math = original_math == CUBLAS_DEFAULT_MATH
                        ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_DEFAULT_MATH;
    {
        const device::CublasPointerModeGuard pointer_guard(handle, new_pointer);
        EXPECT_EQ(pointer_mode(), new_pointer);
        EXPECT_EQ(math_mode(), original_math);

        EXPECT_THROW({
            const device::CublasMathModeGuard math_guard(handle, new_math);
            EXPECT_EQ(math_mode(), new_math);
            EXPECT_EQ(pointer_mode(), new_pointer);
            throw std::logic_error("unwind the inner guard");
        }, std::logic_error);

        EXPECT_EQ(math_mode(), original_math);
        EXPECT_EQ(pointer_mode(), new_pointer);
    }
    EXPECT_EQ(pointer_mode(), original_pointer);
    EXPECT_EQ(math_mode(), original_math);
}
#endif

TEST(DeviceBackendTest, ThreadsNumberFollowsTheSetting)
{
    const int previous = get_threads_number();
    EXPECT_GT(previous, 0);

    set_threads_number(3);
    EXPECT_EQ(get_threads_number(), 3);

    set_threads_number(previous);
    EXPECT_EQ(get_threads_number(), previous);
}

#ifdef OPENNN_HAS_CUDA
// The cuBLASLt tuner times its candidates and the timings overlap, so two
// processes could pick different kernels -- and different bf16 rounding -- for
// the same GEMM. The plan cache is what makes the second process take the
// first one's verdict. Whether it does is a cross-process property, checked by
// the Qwen benchmark's within_engine_deterministic gate; what a unit test can
// hold is that a tuned shape leaves a plan on disk under a directory that
// names the card and the library, so a driver or cuBLASLt update cannot serve
// a stale kernel.
TEST(DeviceBackendTest, LtPlanCacheNamesCardAndLibraryAndStoresTunedShape)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "CUDA device unavailable.";

    const string directory = device::lt_plan_cache_directory();
    if (directory.empty()) GTEST_SKIP() << "cuBLASLt plan cache disabled or without a directory.";

    const string name = std::filesystem::path(directory).filename().string();
    EXPECT_NE(name.find(format("-sm{}-", device::cuda_compute_capability())), string::npos) << name;
    EXPECT_NE(name.find("-cublaslt"), string::npos) << name;

    // Qwen3-4B's gate projection at decode: eight heuristic candidates on every
    // card measured, so the tuner has to choose and its choice is persisted.
    const int m = 9728, n = 1, k = 2560;
    const Index bf16 = Index(sizeof(uint16_t));
    void* a = device::allocate(Device::CUDA, Index(m) * k * bf16);
    void* b = device::allocate(Device::CUDA, Index(k) * n * bf16);
    void* d = device::allocate(Device::CUDA, Index(m) * n * bf16);
    device::set_zero(a, Index(m) * k * bf16, Device::CUDA);
    device::set_zero(b, Index(k) * n * bf16, Device::CUDA);

    run_lt_matmul_cached(m, n, k, CUBLAS_OP_N, CUBLAS_OP_N, LinearEpilogue::Default,
                         a, b, d, nullptr, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF);
    device::synchronize(device::get_compute_stream());

    device::deallocate(Device::CUDA, d, Index(m) * n * bf16);
    device::deallocate(Device::CUDA, b, Index(k) * n * bf16);
    device::deallocate(Device::CUDA, a, Index(m) * k * bf16);

    size_t plans = 0;
    std::error_code failed;
    for (const auto& entry : std::filesystem::directory_iterator(directory, failed))
        if (entry.path().extension() == ".ltplan") ++plans;

    EXPECT_FALSE(failed) << directory;
    EXPECT_GE(plans, 1u) << directory;
}

using opennn_test::DeviceBlock;

// Materialized attention's two products at a translation transformer's
// sequence length: scores 130 wide, which no aligned tensor-core kernel loads.
// The tuner may keep cuBLAS's default or a TF32 or full-fp32 cuBLASLt kernel
// for each; whichever it keeps computes the host's product, and the call that
// tunes leaves the same output as the calls that follow it.
TEST(DeviceBackendTest, TunedStridedBatchedGemmMatchesHostProduct)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "CUDA device unavailable.";

    constexpr int rows = 130, depth = 64, batch = 24;
    constexpr float alpha = 0.125f;
    const size_t operand = size_t(rows) * depth, square = size_t(rows) * rows;
    const auto operand_stride = static_cast<long long>(operand);
    const auto square_stride = static_cast<long long>(square);

    mt19937 generator(7);
    uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    vector<float> query(operand * batch), key(operand * batch), weights(square * batch);
    for (vector<float>* values : {&query, &key, &weights})
        for (float& value : *values) value = uniform(generator);

    // scores = alpha Q K^T and context = W K, per batch entry.
    vector<float> scores(square * batch, 0.0f), context(operand * batch, 0.0f);
    for (size_t b = 0; b < size_t(batch); ++b)
        for (size_t i = 0; i < size_t(rows); ++i)
        {
            for (size_t j = 0; j < size_t(rows); ++j)
            {
                float sum = 0.0f;
                for (size_t d = 0; d < size_t(depth); ++d)
                    sum += query[b * operand + i * depth + d] * key[b * operand + j * depth + d];
                scores[b * square + i * rows + j] = alpha * sum;
            }
            for (size_t d = 0; d < size_t(depth); ++d)
            {
                float sum = 0.0f;
                for (size_t j = 0; j < size_t(rows); ++j)
                    sum += weights[b * square + i * rows + j] * key[b * operand + j * depth + d];
                context[b * operand + i * depth + d] = sum;
            }
        }

    // The outputs start as NaN, so a product that writes nothing cannot pass.
    const DeviceBlock q(query), k(key), w(weights);
    const DeviceBlock s(Index(scores.size()), Type::FP32, numeric_limits<float>::quiet_NaN());
    const DeviceBlock c(Index(context.size()), Type::FP32, numeric_limits<float>::quiet_NaN());

    const auto check = [&](const vector<float>& expected, const DeviceBlock& output, const auto& multiply)
    {
        float largest = 0.0f;
        for (const float value : expected) largest = max(largest, fabs(value));

        multiply();
        const vector<float> tuned = output.download();
        multiply();
        const vector<float> planned = output.download();

        EXPECT_TRUE(ranges::all_of(tuned, [](float value) { return isfinite(value); }));
        float error = 0.0f;
        for (size_t i = 0; i < expected.size(); ++i) error = max(error, fabs(tuned[i] - expected[i]));
        EXPECT_LT(error, 5.0e-3f * largest);
        EXPECT_EQ(tuned, planned);
    };

    check(scores, s, [&] {
        gemm_strided_batched_cuda(CUBLAS_OP_T, CUBLAS_OP_N, rows, rows, depth,
                                  k.data, CUDA_R_32F, depth, operand_stride,
                                  q.data, CUDA_R_32F, depth, operand_stride,
                                  s.data, CUDA_R_32F, rows, square_stride, batch, alpha, 0.0f); });

    check(context, c, [&] {
        gemm_strided_batched_cuda(CUBLAS_OP_N, CUBLAS_OP_N, depth, rows, rows,
                                  k.data, CUDA_R_32F, depth, operand_stride,
                                  w.data, CUDA_R_32F, rows, square_stride,
                                  c.data, CUDA_R_32F, depth, operand_stride, batch); });
}

// run_lt_matmul_cached with leading dimensions past the operands' extents.
template<typename T>
static void check_padded_lt_invocations(DeviceDataType dtype, BlasOperation trans_a,
                                        BlasOperation trans_b, LinearEpilogue epilogue)
{
    constexpr int m = 8, n = 5, k = 16, ldd = m + 8;
    const int lda = (trans_a == CUBLAS_OP_N ? m : k) + 8;
    const int ldb = ((trans_b == CUBLAS_OP_N ? k : n) + 7) / 8 * 8 + 8;
    vector<T> a(lda * (trans_a == CUBLAS_OP_N ? k : m), T(7.0f));
    vector<T> b(ldb * (trans_b == CUBLAS_OP_N ? n : k), T(9.0f));
    vector<T> c(ldd * n, T(11.0f)), initial_d(ldd * n, T(13.0f)), bias(m);
    const auto a_index = [&](int row, int inner) {
        return trans_a == CUBLAS_OP_N ? row + inner * lda : inner + row * lda;
    };
    const auto b_index = [&](int inner, int column) {
        return trans_b == CUBLAS_OP_N ? inner + column * ldb : column + inner * ldb;
    };
    for (int row = 0; row < m; ++row)
        for (int inner = 0; inner < k; ++inner)
            a[a_index(row, inner)] = T(float((row * 3 + inner) % 9 - 4) / 8.0f);
    for (int column = 0; column < n; ++column)
    {
        for (int inner = 0; inner < k; ++inner)
            b[b_index(inner, column)] = T(float((inner * 5 + column) % 7 - 3) / 8.0f);
        for (int row = 0; row < m; ++row)
        {
            c[row + column * ldd] = T(float(row + column + 1) / 4.0f);
            initial_d[row + column * ldd] = T(float(row - column - 2) / 4.0f);
        }
    }

    Buffer device_a, device_b, device_c, device_d, device_bias;
    const DeviceStream stream = device::get_compute_stream();
    const auto upload = [&](Buffer& buffer, const vector<T>& values) {
        const Index bytes = Index(values.size() * sizeof(T));
        buffer.resize_bytes(bytes, Device::CUDA);
        device::copy_async(buffer.data(), values.data(), bytes, device::CopyKind::HostToDevice, stream);
    };
    upload(device_a, a);
    upload(device_b, b);
    upload(device_c, c);

    // The first call tunes with D also serving as C. Later calls reuse that
    // plan while changing the scalars, addend and bias; none belong to its key.
    for (int pass = 0; pass < 3; ++pass)
    {
        SCOPED_TRACE(format("dtype={}, transA={}, transB={}, epilogue={}, pass={}",
                            int(dtype), int(trans_a), int(trans_b), int(epilogue), pass));
        const bool in_place = pass != 1;
        const float alpha = pass == 0 ? 0.5f : pass == 1 ? 1.25f : -0.5f;
        const float beta = pass == 0 ? 0.25f : pass == 1 ? -0.5f : 1.0f;
        for (int row = 0; row < m; ++row) bias[row] = T(float(row - pass * 3) / 8.0f);
        upload(device_d, initial_d);
        upload(device_bias, bias);
        ASSERT_NO_THROW(run_lt_matmul_cached(
            m, n, k, trans_a, trans_b, epilogue,
            device_a.data(), device_b.data(), device_d.data(),
            epilogue == LinearEpilogue::Default ? nullptr : device_bias.data(), dtype, dtype, dtype,
            nullptr, in_place ? nullptr : device_c.data(), alpha, beta, lda, ldb, ldd));

        vector<T> actual(initial_d.size());
        device::copy_async(actual.data(), device_d.data(), Index(actual.size() * sizeof(T)),
                           device::CopyKind::DeviceToHost, stream);
        device::synchronize(stream);
        for (int column = 0; column < n; ++column)
            for (int row = 0; row < ldd; ++row)
            {
                const int index = row + column * ldd;
                float expected = float(initial_d[index]);
                if (row < m)
                {
                    float product = 0.0f;
                    for (int inner = 0; inner < k; ++inner)
                        product += float(a[a_index(row, inner)]) * float(b[b_index(inner, column)]);
                    expected = alpha * product + beta * float(in_place ? initial_d[index] : c[index]);
                    if (epilogue == LinearEpilogue::ReluBias)
                        expected = max(0.0f, expected + float(bias[row]));
                    expected = float(T(expected));
                }
                EXPECT_NEAR(float(actual[index]), expected, dtype == CUDA_R_32F ? 1.0e-5f : 0.015625f)
                    << "row=" << row << ", column=" << column;
            }
    }
}

TEST(DeviceBackendTest, CudaLtPreservesPaddedOperandsAndCallTimeValues)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "CUDA device unavailable.";
    for (const auto trans_a : {CUBLAS_OP_N, CUBLAS_OP_T})
        for (const auto trans_b : {CUBLAS_OP_N, CUBLAS_OP_T})
            for (const auto epilogue : {LinearEpilogue::Default, LinearEpilogue::ReluBias})
            {
                check_padded_lt_invocations<float>(CUDA_R_32F, trans_a, trans_b, epilogue);
                if (device::cuda_compute_capability() >= 80)
                    check_padded_lt_invocations<opennn::bfloat16>(CUDA_R_16BF, trans_a, trans_b, epilogue);
            }
}

// linear_backward's accumulating input delta, as self-attention's key and value
// projections and a gated layer's gate take it: output_delta * weights^T added
// to the delta already there, through a cuBLASLt plan whose C is its D. The
// call that tunes the plan, and every call after it, adds the product once.
// A plan read back from the cache on disk is not tuned, so this runs in a
// child process with an empty cache of its own, and the tuning must be traced.
// The verdict is the exit code, the reason on stderr.
[[noreturn]] static void run_accumulating_input_delta(const std::filesystem::path& cache)
{
    std::error_code removed;
    std::filesystem::remove_all(cache, removed);
    const opennn_test::ScopedEnvironmentVariable plans("OPENNN_LT_PLAN_CACHE_DIR", cache.string().c_str());
    bool tuned = false;
    logging::set_level(logging::Level::Debug);
    logging::set_sink([&tuned](logging::Level, std::string_view text)
    {
        constexpr std::string_view accumulating =
            "kernel choice: cuBLASLt autotune | m=40 n=96 k=72 TN fp32 fp32 to fp32 accumulate";
        tuned = tuned || text.starts_with(accumulating);
    });

    constexpr Index rows = 96, inputs = 40, outputs = 72;
    const auto pattern = [](Index count, Index seed)
    {
        vector<float> values(static_cast<size_t>(count));
        for (Index i = 0; i < count; ++i) values[size_t(i)] = float((i * 37 + seed * 53) % 101) / 101.0f - 0.5f;
        return values;
    };
    const vector<float> input = pattern(rows * inputs, 1);
    const vector<float> weights = pattern(inputs * outputs, 2);
    const vector<float> output_delta = pattern(rows * outputs, 3);
    const vector<float> initial = pattern(rows * inputs, 4);

    vector<float> expected(initial.size());
    float largest = 0.0f;
    for (Index row = 0; row < rows; ++row)
        for (Index column = 0; column < inputs; ++column)
        {
            double sum = initial[size_t(row * inputs + column)];
            for (Index output = 0; output < outputs; ++output)
                sum += double(output_delta[size_t(row * outputs + output)])
                     * double(weights[size_t(column * outputs + output)]);
            expected[size_t(row * inputs + column)] = float(sum);
            largest = max(largest, float(fabs(sum)));
        }

    const DeviceBlock x(input), w(weights), dy(output_delta);
    const DeviceBlock dw(inputs * outputs, Type::FP32, 0.0f);
    bool passed = true;
    const DeviceBlock residual(initial);
    const TensorView addend = residual.view({rows, inputs});
    for (int pass = 0; pass < 5; ++pass)
    {
        // The last two passes use frozen weights, first accumulating in place
        // and then reading the same residual from a separate buffer.
        const bool separate = pass == 4;
        const DeviceBlock dx(separate ? input : initial);
        TensorView dx_view = dx.view({rows, inputs});
        linear_backward(dy.view({rows, outputs}), x.view({rows, inputs}), w.view({inputs, outputs}),
                        pass < 3 ? dw.view({inputs, outputs}) : TensorView{}, {}, dx_view, !separate,
                        {.addend = separate ? &addend : nullptr});

        const vector<float> actual = dx.download();
        float error = 0.0f;
        for (size_t i = 0; i < actual.size(); ++i) error = max(error, fabs(actual[i] - expected[i]));
        if (error >= 5.0e-3f * largest)
        {
            std::cerr << "pass " << pass << ": the input delta is off by " << error << " of " << largest << '\n';
            passed = false;
        }
    }
    logging::set_sink({});

    // Nothing is tuned in deterministic mode.
    if (!tuned && !device::deterministic_algorithms())
    {
        std::cerr << "the accumulating plan was not tuned\n";
        passed = false;
    }
    std::exit(passed ? EXIT_SUCCESS : EXIT_FAILURE);
}

TEST(DeviceBackendDeathTest, LinearBackwardAccumulatesTheInputDeltaOnce)
{
    if (!device::has_cuda_device()) GTEST_SKIP() << "CUDA device unavailable.";
    GTEST_FLAG_SET(death_test_style, "threadsafe");

    const std::filesystem::path cache =
        std::filesystem::temp_directory_path() / "opennn_accumulating_input_delta_test";
    EXPECT_EXIT(run_accumulating_input_delta(cache), ::testing::ExitedWithCode(EXIT_SUCCESS), "");

    std::error_code removed;
    std::filesystem::remove_all(cache, removed);
}
#endif
