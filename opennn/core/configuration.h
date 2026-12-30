// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include <atomic>
#include <mutex>

namespace opennn
{

enum class Device { Auto, CPU, CUDA };
enum class Type { Auto, FP32, BF16, INT8 };

struct PrecisionPlan
{
    Type activations = Type::FP32;
    Type weights = Type::FP32;
    Type master_weights = Type::FP32;
    Type gradients = Type::FP32;
    Type optimizer_state = Type::FP32;

    bool quantized_weights() const noexcept { return weights == Type::INT8; }
};

constexpr PrecisionPlan make_precision_plan(const Type type) noexcept
{
    if(type == Type::BF16 || type == Type::INT8)
        return {Type::BF16, type};
    return {};
}

// Which BLAS the CPU kernels dispatch to. Eigen is the default because it is
// what a plain build has: MKL is compiled in only when the build asks for it,
// and even then an application opts in rather than inheriting it. Read on
// every GEMM, so it is atomic rather than guarded by the configuration mutex.
enum class Blas { Eigen, Mkl };

enum class ActivationFunction { Identity, Sigmoid, Tanh, ReLU, Softmax, LeakyReLU, GELU, GELUTanh, SiLU };

enum class LinearEpilogue
{
    Default,
    Relu,
    Bias,
    ReluBias,
    ReluAuxBias,
    GeluAuxBias,
    BiasGradient
};

inline constexpr float LEAKY_RELU_SLOPE = 0.1f;

// Without exported lengths, a token is padding when no feature is farther from
// zero than this, on the host and on the device alike.
inline constexpr float PADDING_EPSILON = 1e-7f;

inline Type activation_dtype(Type type) { return make_precision_plan(type).activations; }

struct EffectiveConfig
{
    Device device         = Device::CPU;
    Type   training_type  = Type::FP32;
    unsigned generation   = 0;
};

class Configuration
{
public:

    static Configuration& instance();

    void set(Device new_device        = Device::Auto,
             Type   new_training_type = Type::Auto);

    // Selecting Mkl on a build without it is not an error -- the MKL paths
    // simply are not there to dispatch to, and `blas_mkl_available()` says so.
    void set_blas(Blas new_blas);
    [[nodiscard]] Blas get_blas() const;

    [[nodiscard]] EffectiveConfig resolve() const;
    [[nodiscard]] EffectiveConfig resolve_for(Device) const;

    unsigned get_generation() const;

private:

    Configuration();

    EffectiveConfig resolve_effective(Device) const;

    mutable std::mutex configuration_mutex;

    Device device        = Device::Auto;
    Type   training_type = Type::Auto;
    unsigned generation  = 0;

    std::atomic<Blas> blas;
};

}
