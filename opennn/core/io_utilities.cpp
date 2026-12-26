// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

#include "opennn/core/io_utilities.h"
#include "opennn/core/string_utilities.h"

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <utility>

#if defined(_WIN32)
    #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
    #endif
    #include <windows.h>
    #include <share.h>
#else
    #include <fcntl.h>
    #include <unistd.h>
    #include <sys/stat.h>
    #include <sys/types.h>
    #include <sys/mman.h>
    #include <sys/file.h>
    #include <cerrno>
#endif

#if defined(__APPLE__)
    #include <mach/mach.h>
#endif

namespace opennn
{

static const filesystem::path writer_prefix(".opennn-write-");
// Where a Windows commit moves the file it replaces, which a reader may still map.
static const filesystem::path replaced_name("replaced");

static filesystem::path reserve_temporary_path(const filesystem::path& destination, const filesystem::path& prefix)
{
    const filesystem::path parent = destination.parent_path();
    if (!parent.empty()) filesystem::create_directories(parent);
    for (;;)
    {
        auto directory = parent / prefix;
        directory += to_string(random_device{}());
        const auto payload = directory / "payload";
        if (directory != destination && filesystem::create_directory(directory)) return payload;
    }
}

// A live writer holds this lock from before it creates the payload until after
// publication or rollback. The OS releases it even if the process is killed.
static std::FILE* lock_owner(const filesystem::path& directory, bool create)
{
    const auto path = directory / "owner";
#if defined(_WIN32)
    return ::_wfsopen(path.c_str(), create ? L"w+bN" : L"r+bN", _SH_DENYRW);
#else
    std::FILE* owner = std::fopen(path.c_str(), create ? "w+b" : "r+b");
    struct stat status{};
    if (owner && (::fcntl(::fileno(owner), F_SETFD, FD_CLOEXEC) != 0
                  || ::flock(::fileno(owner), LOCK_EX | LOCK_NB) != 0
                  || ::fstat(::fileno(owner), &status) != 0 || !status.st_nlink))
    {
        std::fclose(owner);
        return nullptr;
    }
    return owner;
#endif
}

static void discard_temporary_path(const filesystem::path& temporary, std::FILE* owner = nullptr)
{
    if (temporary.empty()) return;
    error_code ignored;
    filesystem::remove(temporary, ignored);
    const auto directory = temporary.parent_path();
    filesystem::remove(directory / replaced_name, ignored);
    if (owner) std::fclose(owner);
    filesystem::remove(directory / "owner", ignored);
    filesystem::remove(directory, ignored);
}

void download_if_missing(const filesystem::path& path, const string& url)
{
    if (filesystem::exists(path)) return;
    const auto temporary = reserve_temporary_path(path, ".opennn-download-");
    const ScopeExit cleanup([&] { discard_temporary_path(temporary); });

#if defined(_WIN32)
    const string curl = "curl.exe";
#else
    const string curl = "curl";
#endif

    const string command =
        curl + " -L --fail -o \"" + temporary.string() + "\" \"" + url + "\"";

    if (system(command.c_str()) != 0 || !filesystem::is_regular_file(temporary))
        throw runtime_error("Download failed. Get it manually from:\n  " + url);

    if (!filesystem::exists(path))
        filesystem::rename(temporary, path);
}

void download_files_if_missing(const filesystem::path& directory,
                               const string_view base_url,
                               const vector<string_view>& filenames)
{
    const string base(base_url);
    for (const string_view filename : filenames)
    {
        string url = base;
        url += string(filename);
        download_if_missing(directory / filename, url);
    }
}

string read_text_file(const filesystem::path& path)
{
    ifstream file(path, ios::binary | ios::ate);

    throw_if(!file.is_open(), "Cannot open file {}", path.string());

    const streamoff byte_count = file.tellg();
    throw_if(byte_count < 0, "Cannot determine size for file {}", path.string());
    throw_if(byte_count > streamoff(numeric_limits<streamsize>::max()),
             "File {} is too large to read into memory", path.string());

    file.seekg(0);

    string contents(size_t(byte_count), '\0');
    if (byte_count > 0)
        file.read(contents.data(), streamsize(byte_count));

    throw_if(!file, "Cannot read file {}", path.string());
    return contents;
}

template <typename Kind>
static vector<filesystem::path> list_entries(const filesystem::path& directory,
                                             Kind is_wanted_kind,
                                             std::function<bool(const filesystem::path&)> predicate)
{
    vector<filesystem::path> paths;

    for (const filesystem::directory_entry& entry : filesystem::directory_iterator(directory))
        if (is_wanted_kind(entry) && predicate(entry.path()))
            paths.push_back(entry.path());

    ranges::sort(paths);
    return paths;
}

vector<filesystem::path> list_files(const filesystem::path& directory,
                                    std::function<bool(const filesystem::path&)> predicate)
{
    return list_entries(directory,
                        [](const filesystem::directory_entry& e) { return e.is_regular_file(); },
                        predicate);
}

vector<filesystem::path> list_directories(const filesystem::path& directory,
                                          std::function<bool(const filesystem::path&)> predicate)
{
    return list_entries(directory,
                        [](const filesystem::directory_entry& e) { return e.is_directory(); },
                        predicate);
}

static string disk_size_text(const uintmax_t bytes)
{
    if (bytes < 1024) return format("{} bytes", bytes);

    constexpr const char* units[] = {"KB", "MB", "GB", "TB", "PB", "EB"};
    double value = double(bytes) / 1024.0;
    size_t unit = 0;

    while (value >= 1024.0 && unit + 1 < size(units))
    {
        value /= 1024.0;
        ++unit;
    }

    return format("{:.1f} {}", value, units[unit]);
}

void throw_if_not_enough_disk_space(const filesystem::path& directory,
                                    const uintmax_t required_bytes,
                                    const string_view purpose)
{
    error_code error;
    const filesystem::space_info space = filesystem::space(directory, error);
    if (error) return;

    throw_if(space.available < required_bytes,
             "Not enough disk space for {} in {}: it needs {} and only {} are free.",
             purpose, directory.string(), disk_size_text(required_bytes), disk_size_text(space.available));
}

size_t available_host_memory()
{
#if defined(__APPLE__)

    // VM counters are in the kernel's page unit, so the page size must come
    // from the same host port (it differs from sysconf under Rosetta 2).

    const mach_port_t host = mach_host_self();

    vm_size_t page_size = 0;
    const kern_return_t page_size_status = host_page_size(host, &page_size);

    vm_statistics64_data_t vm_statistics{};
    mach_msg_type_number_t statistics_count = HOST_VM_INFO64_COUNT;
    const kern_return_t statistics_status =
        host_statistics64(host, HOST_VM_INFO64,
                          reinterpret_cast<host_info64_t>(&vm_statistics),
                          &statistics_count);

    mach_port_deallocate(mach_task_self(), host);

    throw_if(page_size_status != KERN_SUCCESS
             || statistics_status != KERN_SUCCESS
             || page_size == 0,
             "available_host_memory: could not query available RAM from Mach.");

    return (size_t(vm_statistics.free_count) + size_t(vm_statistics.inactive_count))
         * size_t(page_size);

#elif defined(__linux__) || defined(__unix__)

    // _SC_AVPHYS_PAGES is MemFree, which leaves out the page cache: right after
    // reading a large dataset it is a small part of what a batch can take.
    if (ifstream meminfo("/proc/meminfo"); meminfo)
        for (string key; meminfo >> key;)
        {
            size_t kibibytes = 0;
            if (key == "MemAvailable:" && meminfo >> kibibytes) return kibibytes * 1024;
            meminfo.ignore(numeric_limits<streamsize>::max(), '\n');
        }

    const long pages = sysconf(_SC_AVPHYS_PAGES);
    const long page_size = sysconf(_SC_PAGE_SIZE);

    throw_if(pages <= 0 || page_size <= 0,
             "available_host_memory: sysconf failed to query available RAM.");

    return size_t(pages) * size_t(page_size);

#elif defined(_WIN32)

    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);

    throw_if(!GlobalMemoryStatusEx(&status),
             "available_host_memory: GlobalMemoryStatusEx failed.");

    return size_t(status.ullAvailPhys);

#else

    throw runtime_error(
        "available_host_memory: no portable API to query available RAM on this platform.");

#endif
}

FileReader::FileReader(FileReader&& other) noexcept { *this = std::move(other); }

FileReader& FileReader::operator=(FileReader&& other) noexcept
{
    if (this == &other) return *this;
    close();
    contents_ = std::exchange(other.contents_, {});
    buffer_ = std::move(other.buffer_);
#if defined(_WIN32)
    handle_ = std::exchange(other.handle_, nullptr);
#else
    fd_ = std::exchange(other.fd_, -1);
#endif
    return *this;
}

void FileReader::open(const filesystem::path& path) { open_file(path, false); }

string_view FileReader::open_view(const filesystem::path& path)
{
    const bool allow_mapping = open_file(path, true);
    return load_view(allow_mapping);
}

string_view FileReader::load_view([[maybe_unused]] bool allow_mapping)
{
    if (contents_.data()) return contents_;
    const uint64_t bytes = file_size();
    if (bytes == 0) return contents_ = "";
    throw_if(bytes > numeric_limits<size_t>::max(), "FileReader: file is too large to map.");
    const size_t size = size_t(bytes);

    const char* data = nullptr;
#if defined(_WIN32)
    HANDLE mapping = allow_mapping ? ::CreateFileMappingW(handle_, nullptr, PAGE_READONLY, 0, 0, nullptr) : nullptr;
    if (mapping)
    {
        data = static_cast<const char*>(::MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, size));
        ::CloseHandle(mapping);  // The mapped view keeps the section alive.
    }
#else
    void* address = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (address != MAP_FAILED) data = static_cast<const char*>(address);
#endif
    if (!data)
    {
        auto buffer = make_unique_for_overwrite<char[]>(size);
        read_at(span(buffer.get(), size), 0);
        data = buffer.get();
        buffer_ = std::move(buffer);
    }
    contents_ = string_view(data, size);
    return contents_;
}

FileReader::~FileReader() { close(); }

void FileReader::close()
{
    if (!contents_.empty() && !buffer_)
    {
#if defined(_WIN32)
        ::UnmapViewOfFile(contents_.data());
#else
        ::munmap(const_cast<char*>(contents_.data()), contents_.size());
#endif
    }
    contents_ = {};
    buffer_.reset();
#if defined(_WIN32)
    if (handle_ && handle_ != INVALID_HANDLE_VALUE)
    {
        ::CloseHandle(handle_);
        handle_ = nullptr;
    }
#else
    if (fd_ >= 0)
    {
        ::close(fd_);
        fd_ = -1;
    }
#endif
}

bool FileReader::is_open() const
{
#if defined(_WIN32)
    return handle_ != nullptr && handle_ != INVALID_HANDLE_VALUE;
#else
    return fd_ >= 0;
#endif
}

#if defined(_WIN32)

bool FileReader::open_file(const filesystem::path& path, bool allow_shared_writer)
{
    close();
    const auto open_handle = [&](DWORD share)
    {
        return ::CreateFileW(path.c_str(), GENERIC_READ, share, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    };
    constexpr DWORD share = FILE_SHARE_READ | FILE_SHARE_DELETE;
    handle_ = open_handle(share);
    if (is_open()) return true;
    if (allow_shared_writer && ::GetLastError() == ERROR_SHARING_VIOLATION)
    {
        // An editor can hold the CSV for writing. Read a private copy from the
        // shared handle instead of exposing bytes it could subsequently change.
        handle_ = open_handle(share | FILE_SHARE_WRITE);
        if (is_open()) return false;
    }
    handle_ = nullptr;
    throw runtime_error(format("FileReader: cannot open {}", path.string()));
}

void FileReader::read_at(const span<std::byte> buffer, const uint64_t offset) const
{
    throw_if(!is_open(), "FileReader::read_at: file not open.");

    const size_t bytes = buffer.size_bytes();
    size_t total = 0;
    std::byte* const dst = buffer.data();
    while (total < bytes)
    {
        const uint64_t current_offset = offset + total;
        const DWORD bytes_to_read = DWORD(min(bytes - total, size_t(0x7FFFFFFF)));

        OVERLAPPED overlapped{};
        overlapped.Offset     = DWORD(current_offset);
        overlapped.OffsetHigh = DWORD(current_offset >> 32);

        DWORD read_bytes = 0;
        const BOOL ok = ::ReadFile(handle_, dst + total, bytes_to_read, &read_bytes, &overlapped);
        throw_if(!ok || read_bytes == 0,
                 "FileReader::read_at: ReadFile failed (offset={}, n={}).",
                        current_offset, bytes_to_read);
        total += read_bytes;
    }
}

#else

bool FileReader::open_file(const filesystem::path& path, bool)
{
    close();

    fd_ = ::open(path.c_str(), O_RDONLY);
    throw_if(fd_ < 0,
             "FileReader: cannot open {} (errno={}).",
                    path.string(), errno);
    return true;
}

void FileReader::read_at(const span<std::byte> buffer, const uint64_t offset) const
{
    throw_if(!is_open(), "FileReader::read_at: file not open.");

    const size_t bytes = buffer.size_bytes();
    size_t total = 0;
    std::byte* const dst = buffer.data();
    while (total < bytes)
    {
        const ssize_t n = ::pread(fd_, dst + total, bytes - total, off_t(offset + total));
        if (n < 0)
        {
            if (errno == EINTR) continue;
            throw runtime_error(format("FileReader::read_at: pread failed (errno={}, offset={}).",
                                       errno, offset + total));
        }
        throw_if(n == 0,
                 "FileReader::read_at: unexpected EOF at offset {}.",
                        offset + total);
        total += size_t(n);
    }
}

#endif

uint64_t FileReader::file_size() const
{
    throw_if(!is_open(), "FileReader::file_size: file not open.");
#if defined(_WIN32)
    LARGE_INTEGER size{};
    throw_if(!::GetFileSizeEx(handle_, &size),
             "FileReader::file_size: GetFileSizeEx failed.");
    return uint64_t(size.QuadPart);
#else
    struct stat st{};
    throw_if(::fstat(fd_, &st) != 0,
             "FileReader::file_size: fstat failed.");
    return uint64_t(st.st_size);
#endif
}

void read_int32_batch(const FileReader& reader,
                      const vector<Index>& sample_indices,
                      const Index samples_number,
                      const uint64_t record_values,
                      const Index source_offset,
                      const Index values_number,
                      const span<float> output,
                      const Index output_stride,
                      const Index output_offset,
                      const string_view context)
{
    throw_if(record_values == 0,
             "{} record width must be greater than zero.", context);
    throw_if(source_offset < 0 || values_number < 0
          || uint64_t(source_offset) + uint64_t(values_number) > record_values,
             "{} record range is invalid.", context);
    throw_if(output_offset < 0 || output_stride < 0
          || uint64_t(output_stride) < uint64_t(output_offset) + uint64_t(values_number),
             "{} output range is invalid.", context);
    if (sample_indices.empty()) return;

    const Index required_size = (ssize(sample_indices) - 1) * output_stride
                              + output_offset + values_number;

    throw_if(ssize(output) < required_size,
             "{} output buffer holds {} values but {} are required.",
             context, ssize(output), required_size);

    float* const output_data = output.data();

    string omp_error;
    const int workers = static_cast<int>(
        max<Index>(1, min<Index>(omp_get_max_threads(), ssize(sample_indices))));

    #pragma omp parallel num_threads(workers)
    {
        vector<int32_t> buffer(static_cast<size_t>(values_number));

        #pragma omp for
        for (Index i = 0; i < ssize(sample_indices); ++i)
        {
            try
            {
                const Index sample_index = sample_indices[size_t(i)];
                throw_if(sample_index < 0 || sample_index >= samples_number,
                         "{} sample index is out of range.", context);

                reader.read_at(span(buffer),
                               (uint64_t(sample_index) * record_values
                                + uint64_t(source_offset)) * sizeof(int32_t));

                for (Index j = 0; j < values_number; ++j)
                    output_data[i * output_stride + output_offset + j] = float(buffer[size_t(j)]);
            }
            catch (const exception& exception)
            {
                #pragma omp critical
                {
                    if (omp_error.empty()) omp_error = exception.what();
                }
            }
        }
    }

    throw_if(!omp_error.empty(), omp_error);
}

FileWriter::~FileWriter() { discard(); }

void FileWriter::discard()
{
    if (stream_.is_open()) stream_.close();
    discard_temporary_path(tmp_path_, std::exchange(owner_, nullptr));
    tmp_path_.clear();
}

void FileWriter::discard_abandoned(const filesystem::path& directory)
{
    error_code error;
    for (filesystem::directory_iterator it(directory, error), end; !error && it != end; it.increment(error))
    {
        const auto& path = it->path();
        const auto name = path.filename().native();
        const auto& prefix = writer_prefix.native();
        if (!name.starts_with(prefix) || name.size() == prefix.size()
            || !std::all_of(name.begin() + prefix.size(), name.end(), [](auto c) { return c >= '0' && c <= '9'; }))
            continue;
        error_code ignored;
        if (!filesystem::is_directory(it->symlink_status(ignored))) continue;
        const auto payload = path / "payload";
        const bool has_payload = filesystem::is_regular_file(filesystem::symlink_status(payload, ignored));
        const bool has_replaced = filesystem::is_regular_file(filesystem::symlink_status(path / replaced_name, ignored));
        if (!has_payload && !has_replaced) continue;
        // A committed writer leaves no owner behind, only the file it replaced
        // if a reader still mapped it then.
        if (!filesystem::is_regular_file(filesystem::symlink_status(path / "owner", ignored)))
        {
            if (!has_payload) discard_temporary_path(payload);
            continue;
        }
        if (std::FILE* owner = lock_owner(path, false))
            discard_temporary_path(payload, owner);
    }
}

void FileWriter::open(const filesystem::path& destination)
{
    throw_if(!tmp_path_.empty(), "FileWriter already has an unfinished write.");
    throw_if(destination.filename().empty(), "FileWriter requires a destination filename.");
    destination_ = filesystem::absolute(destination);
    discard_abandoned(destination_.parent_path());
    tmp_path_ = reserve_temporary_path(destination_, writer_prefix);
    owner_ = lock_owner(tmp_path_.parent_path(), true);
    if (owner_) stream_.open(tmp_path_, ios::binary | ios::trunc);
    if (!stream_.is_open())
    {
        discard();
        throw runtime_error(format("FileWriter: cannot open temporary file for {}", destination.string()));
    }
}

void FileWriter::write(const span<const std::byte> buffer)
{
    throw_if(!stream_.is_open(), "FileWriter::write: not open.");
    if (buffer.empty()) return;
    stream_.write(reinterpret_cast<const char*>(buffer.data()), streamsize(buffer.size_bytes()));
    throw_if(!stream_.good(), "FileWriter::write: stream error.");
}

void FileWriter::commit()
{
    throw_if(!stream_.is_open(), "FileWriter::commit: not open.");
    stream_.flush();
    stream_.close();
    throw_if(stream_.fail(), "FileWriter::commit: flush/close failed.");

#if defined(_WIN32)
    if (!::MoveFileExW(tmp_path_.c_str(), destination_.c_str(),
                       MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
    {
        DWORD error = ::GetLastError();
        // ReplaceFile can publish the new cache while readers finish using the old
        // file. It moves that file aside and cannot delete it while it is mapped, so
        // it goes to this writer's directory, which is cleared once the reader is done.
        const auto replaced = tmp_path_.parent_path() / replaced_name;
        if (error == ERROR_ACCESS_DENIED || error == ERROR_SHARING_VIOLATION)
            error = ::ReplaceFileW(destination_.c_str(), tmp_path_.c_str(), replaced.c_str(), 0, nullptr, nullptr)
                  ? ERROR_SUCCESS : ::GetLastError();
        throw_if(error != ERROR_SUCCESS, "FileWriter: cannot replace {} with {} (Windows error {}).",
                 destination_.string(), tmp_path_.string(), error);
    }
#else
    throw_if(::rename(tmp_path_.c_str(), destination_.c_str()) != 0,
             "FileWriter::commit: rename failed for {} -> {} (errno={}).",
             tmp_path_.string(), destination_.string(), errno);
#endif

    discard();
}

}
