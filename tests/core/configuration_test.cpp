// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "tests/common/pch.h"

#include "opennn/core/configuration.h"

using namespace opennn;

TEST(ConfigurationTest, EffectiveConfigDefaultsToCpuFp32)
{
    const EffectiveConfig config;

    EXPECT_EQ(config.device, Device::CPU);
    EXPECT_EQ(config.training_type, Type::FP32);
    EXPECT_EQ(config.generation, 0U);
}

TEST(ConfigurationTest, ResolveForCpuReturnsIndependentValue)
{
    Configuration& configuration = Configuration::instance();
    configuration.set(Device::Auto, Type::Auto);

    const EffectiveConfig config = configuration.resolve_for(Device::CPU);

    EXPECT_EQ(config.device, Device::CPU);
    EXPECT_EQ(config.training_type, Type::FP32);
    EXPECT_EQ(config.generation, configuration.get_generation());
}

TEST(ConfigurationTest, ExplicitMixedPrecisionRequiresCudaButCpuOverrideUsesFp32)
{
    Configuration& configuration = Configuration::instance();
    for (const Type precision : {Type::BF16, Type::INT8})
    {
        configuration.set(Device::CPU, precision);
        EXPECT_THROW((void)configuration.resolve(), std::runtime_error);
        const EffectiveConfig config = configuration.resolve_for(Device::CPU);
        EXPECT_EQ(config.device, Device::CPU);
        EXPECT_EQ(config.training_type, Type::FP32);
        EXPECT_EQ(config.generation, configuration.get_generation());
    }
    configuration.set(Device::CPU, Type::FP32);
}

TEST(ConfigurationTest, PrecisionPlanSeparatesStorageAndComputeTypes)
{
    const PrecisionPlan bf16 = make_precision_plan(Type::BF16);
    EXPECT_EQ(bf16.activations, Type::BF16);
    EXPECT_EQ(bf16.weights, Type::BF16);
    EXPECT_EQ(bf16.master_weights, Type::FP32);
    EXPECT_EQ(bf16.gradients, Type::FP32);

    const PrecisionPlan int8 = make_precision_plan(Type::INT8);
    EXPECT_EQ(int8.activations, Type::BF16);
    EXPECT_EQ(int8.weights, Type::INT8);
    EXPECT_EQ(int8.gradients, Type::FP32);
    EXPECT_TRUE(int8.quantized_weights());
}
