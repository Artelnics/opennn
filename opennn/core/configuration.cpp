// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/core/configuration.h"
#include "opennn/core/device_backend.h"

#include <cstdlib>
#include <string_view>

namespace opennn
{

Configuration::Configuration()
    : blas(Blas::Eigen)
{
    if (const char* requested = getenv("OPENNN_BLAS"); requested && string_view(requested) == "mkl")
        blas.store(Blas::Mkl);
}

void Configuration::set_blas(const Blas new_blas)
{
    // Deliberately outside `configuration_mutex`, and deliberately not bumping
    // `generation`: nothing caches a kernel choice, so a change takes effect on
    // the next GEMM without anything needing to be rebuilt.
    blas.store(new_blas, memory_order_relaxed);
}

Blas Configuration::get_blas() const
{
    return blas.load(memory_order_relaxed);
}

Configuration& Configuration::instance()
{
    static Configuration configuration;
    return configuration;
}

void Configuration::set(Device new_device,
                        Type new_training_type)
{
    const lock_guard<mutex> lock(configuration_mutex);

    device         = new_device;
    training_type  = new_training_type;
    ++generation;
}

unsigned Configuration::get_generation() const
{
    const lock_guard<mutex> lock(configuration_mutex);

    return generation;
}

EffectiveConfig Configuration::resolve() const
{
    const lock_guard<mutex> lock(configuration_mutex);
    return resolve_effective(device);
}

EffectiveConfig Configuration::resolve_for(const Device requested_device) const
{
    const lock_guard<mutex> lock(configuration_mutex);

    if (requested_device == Device::CPU)
        return {Device::CPU, Type::FP32, generation};

    return resolve_effective(requested_device);
}

EffectiveConfig Configuration::resolve_effective(const Device requested_device) const
{
    const bool cuda = (requested_device == Device::Auto || requested_device == Device::CUDA)
                   && device::has_cuda_device();
    throw_if(requested_device == Device::CUDA && !cuda,
             "Configuration: CUDA requested but no GPU detected.");

    EffectiveConfig resolved{cuda ? Device::CUDA : Device::CPU, Type::FP32, generation};
    if (training_type == Type::FP32) return resolved;

    const bool supports_bf16 = cuda && device::cuda_compute_capability() >= 80;
    if (training_type == Type::Auto)
        resolved.training_type = supports_bf16 ? Type::BF16 : Type::FP32;
    else if (training_type == Type::BF16 || training_type == Type::INT8)
    {
        const char* const type_name = training_type == Type::BF16 ? "BF16" : "INT8";
        throw_if(!cuda, "Configuration: {} requires CUDA.", type_name);
        throw_if(!supports_bf16,
                 "Configuration: {} requires CUDA compute capability >= 8.0 (Ampere+).",
                 type_name);
        resolved.training_type = training_type;
    }

    return resolved;
}

}
