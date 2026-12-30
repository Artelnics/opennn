// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#ifdef OPENNN_HAS_CUDA

#include <cstdint>
#include <vector>

#include "opennn/core/device_backend.h"
#include "opennn/core/tensor_types.h"

namespace opennn_test
{

// One CUDA allocation holding an fp32 or bf16 copy of host values, freed with
// the block: the operands of a kernel driven from raw device pointers, and its
// outputs filled with a poison so that whatever it leaves unwritten shows.
struct DeviceBlock
{
    void* data = nullptr;
    Index bytes = 0;
    opennn::Type type = opennn::Type::FP32;

    DeviceBlock(const float* host, Index count, opennn::Type new_type = opennn::Type::FP32)
        : bytes(count * opennn::type_bytes(new_type)), type(new_type)
    {
        data = opennn::device::allocate(opennn::Device::CUDA, bytes);

        if (type == opennn::Type::BF16)
        {
            std::vector<uint16_t> staged(static_cast<size_t>(count));
            for (size_t i = 0; i < staged.size(); ++i) staged[i] = opennn::float_to_bfloat16_host(host[i]);
            opennn::device::copy_async(data, staged.data(), bytes, opennn::device::CopyKind::HostToDevice);
        }
        else
            opennn::device::copy_async(data, host, bytes, opennn::device::CopyKind::HostToDevice);

        opennn::device::synchronize();
    }

    explicit DeviceBlock(const std::vector<float>& host, opennn::Type new_type = opennn::Type::FP32)
        : DeviceBlock(host.data(), Index(host.size()), new_type)
    {
    }

    DeviceBlock(Index count, opennn::Type new_type, float fill)
        : DeviceBlock(std::vector<float>(size_t(count), fill), new_type)
    {
    }

    ~DeviceBlock() { opennn::device::deallocate(opennn::Device::CUDA, data, bytes); }

    DeviceBlock(const DeviceBlock&) = delete;
    DeviceBlock& operator=(const DeviceBlock&) = delete;

    Index size() const { return bytes / opennn::type_bytes(type); }

    template<typename T>
    T* as() const { return static_cast<T*>(data); }

    void* at(Index offset) const { return static_cast<uint8_t*>(data) + offset * opennn::type_bytes(type); }

    opennn::TensorView view(const opennn::Shape& shape, Index offset = 0) const
    {
        return opennn::TensorView(at(offset), shape, type, opennn::Device::CUDA);
    }

    // Every value as fp32, once the device has finished all its work.
    std::vector<float> download() const
    {
        std::vector<float> host(size_t(size()), 0.0f);
        opennn::device::synchronize();
        opennn::copy_device_to_host_float(data, type, size(), host.data(), opennn::device::get_compute_stream());
        return host;
    }
};

}

#endif
