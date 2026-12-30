// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <string>
#include <string_view>

#include "opennn/core/profiler.h"
#include "opennn/core/device_backend.h"
#include "opennn/core/tensor_types.h"

namespace opennn_test
{

// Restore the previous value, including an originally absent variable, on exit.
class ScopedEnvironmentVariable
{
public:
    ScopedEnvironmentVariable(const char* name, const char* value);
    ~ScopedEnvironmentVariable();

    ScopedEnvironmentVariable(const ScopedEnvironmentVariable&) = delete;
    ScopedEnvironmentVariable& operator=(const ScopedEnvironmentVariable&) = delete;

private:
    std::string name;
    std::string original;
    bool had_original = false;
};

// The profiler on while in scope, and as it was again on exit, a failed
// ASSERT's early return included.
class ScopedProfiler
{
public:
    ScopedProfiler() : was_enabled(opennn::profiler::is_enabled()) { opennn::profiler::set_enabled(true); }
    ~ScopedProfiler() { opennn::profiler::set_enabled(was_enabled); }

    ScopedProfiler(const ScopedProfiler&) = delete;
    ScopedProfiler& operator=(const ScopedProfiler&) = delete;

private:
    bool was_enabled;
};

// The network passes (ForwardPropagation::set calls) that work makes.
template<typename Work>
long count_forward_passes(Work&& work)
{
    const ScopedProfiler profiling;
    const long previous_calls = opennn::profiler::stats().call_count("fp:set");
    work();
    return opennn::profiler::stats().call_count("fp:set") - previous_calls;
}

// IEEE fp32 on the GPU while in scope, for comparisons with a CPU reference at
// a tolerance TF32's 10-bit mantissa cannot meet.
class Fp32Guard
{
public:
    Fp32Guard() : original(opennn::device::allow_tf32()) { opennn::device::set_allow_tf32(false); }
    ~Fp32Guard() { opennn::device::set_allow_tf32(original); }

    Fp32Guard(const Fp32Guard&) = delete;
    Fp32Guard& operator=(const Fp32Guard&) = delete;

private:
    bool original;
};

inline bool logical_parameters_are_approx(
    const std::vector<std::vector<opennn::TensorSpec>>& specs,
    const VectorR& left,
    const VectorR& right,
    const float tolerance)
{
    if(left.size() != right.size()) return false;

    Index offset = 0;
    for(const auto& layer_specs : specs)
        for(const opennn::TensorSpec& spec : layer_specs)
        {
            const Index size = spec.shape.size();
            if(size > 0
               && !left.segment(offset, size).isApprox(
                      right.segment(offset, size), tolerance))
                return false;
            offset += opennn::get_aligned_size(size);
        }

    // Alignment padding is deliberately excluded: it is not linked to an
    // operator and therefore is not part of the model's numerical state.
    return offset == left.size();
}

// A solid-colour 24-bit BMP, the fixture image every dataset suite needs.
//
// Seven suites carried their own copy of this and three of those copies had
// drifted apart: two wrote the width into one byte and the height into one or
// two, so any dimension past 255 produced a malformed header. This version
// writes all four bytes of each.
void write_bmp_24(const std::filesystem::path& path,
                  int width,
                  int height,
                  std::uint8_t red,
                  std::uint8_t green,
                  std::uint8_t blue);

// One YOLO label line: a class id and a box as normalised centre and size.
void write_label(const std::filesystem::path& path,
                 int class_id,
                 float centre_x,
                 float centre_y,
                 float width,
                 float height);

void write_text_file(const std::filesystem::path&, std::string_view content);

// A class-names file, one name per line.
void write_classes(const std::filesystem::path& path,
                   std::initializer_list<const char*> names);

// A directory under temp_directory_path(), removed when it goes out of scope.
// The prefix keeps each suite's directories apart, so one left behind by a
// crash still says which suite made it.
struct TempDir
{
    explicit TempDir(std::string_view prefix);
    ~TempDir();

    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;

    std::filesystem::path path;
};

}
