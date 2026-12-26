// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#pragma once

#include "opennn/core/opennn_types.h"

#include <cstdio>
#include <type_traits>
#include <functional>
#include <memory>

namespace opennn
{

void download_if_missing(const filesystem::path&, const string&);
void download_files_if_missing(const filesystem::path& directory,
                               string_view base_url,
                               const vector<string_view>& filenames);

string read_text_file(const filesystem::path&);

vector<filesystem::path> list_files(const filesystem::path& directory,
                                    std::function<bool(const filesystem::path&)> predicate);
vector<filesystem::path> list_directories(const filesystem::path& directory,
                                          std::function<bool(const filesystem::path&)> predicate);

// Throws before a long write that will not fit: without it the write fails part
// way with a stream error. Does nothing when the free space cannot be read.
void throw_if_not_enough_disk_space(const filesystem::path& directory,
                                    uintmax_t required_bytes,
                                    string_view purpose);

// Host RAM that new allocations can take without swapping, including the page
// cache the system can reclaim: MemAvailable on Linux, free plus inactive pages
// on macOS, ullAvailPhys on Windows. Throws when the system cannot tell.
size_t available_host_memory();

class FileReader
{
public:
    FileReader() = default;
    ~FileReader();

    FileReader(const FileReader&)            = delete;
    FileReader& operator=(const FileReader&) = delete;
    FileReader(FileReader&&) noexcept;
    FileReader& operator=(FileReader&&) noexcept;

    void open(const filesystem::path&);
    void close();
    bool is_open() const;

    void read_at(span<std::byte>, uint64_t offset) const;

    template <typename T, size_t Extent>
        requires (!is_const_v<T> && is_trivially_copyable_v<T>)
    void read_at(const span<T, Extent> buffer, const uint64_t offset) const
    {
        read_at(span<std::byte>(as_writable_bytes(buffer)), offset);
    }

    uint64_t file_size() const;
    // The full-file view survives moves and remains valid until close() or open().
    string_view view() { return load_view(true); }
    string_view open_view(const filesystem::path&);

private:
    bool open_file(const filesystem::path&, bool allow_shared_writer);
    string_view load_view(bool allow_mapping);

    string_view contents_;
    unique_ptr<char[]> buffer_;
#if defined(_WIN32)
    void* handle_ = nullptr;
#else
    int fd_ = -1;
#endif
};

void read_int32_batch(const FileReader&,
                      const vector<Index>& sample_indices,
                      Index samples_number,
                      uint64_t record_values,
                      Index source_offset,
                      Index values_number,
                      span<float> output,
                      Index output_stride,
                      Index output_offset,
                      string_view context);

class FileWriter
{
public:
    FileWriter() = default;
    explicit FileWriter(const filesystem::path& destination) : FileWriter() { open(destination); }
    ~FileWriter();

    FileWriter(const FileWriter&)            = delete;
    FileWriter& operator=(const FileWriter&) = delete;
    FileWriter(FileWriter&&)                 = delete;
    FileWriter& operator=(FileWriter&&)      = delete;

    void open(const filesystem::path&);

    void write(span<const std::byte>);

    template <typename T, size_t Extent>
        requires is_trivially_copyable_v<remove_const_t<T>>
    void write(const span<T, Extent> buffer)
    {
        write(span<const std::byte>(as_bytes(buffer)));
    }

    void commit();
    static void discard_abandoned(const filesystem::path& directory);

private:
    void discard();
    filesystem::path destination_;
    filesystem::path tmp_path_;
    ofstream stream_;
    std::FILE* owner_ = nullptr;
};

}
