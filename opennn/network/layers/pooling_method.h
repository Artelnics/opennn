// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include <string>

namespace opennn
{

enum class PoolingMethod
{
    MaxPooling,
    AveragePooling,
    FirstToken
};

const std::string& pooling_method_to_string(PoolingMethod);
PoolingMethod string_to_pooling_method(const std::string&);

}
