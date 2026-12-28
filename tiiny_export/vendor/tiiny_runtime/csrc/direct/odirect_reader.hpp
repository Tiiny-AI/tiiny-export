#pragma once

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fcntl.h>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <unistd.h>
#include <vector>

namespace tiiny::xh2::odirect {

inline constexpr size_t BLOCK = 4096;

constexpr uint64_t align_down(uint64_t value) noexcept {
    return value & ~(static_cast<uint64_t>(BLOCK) - 1);
}

constexpr uint64_t align_up(uint64_t value) noexcept {
    return align_down(value + BLOCK - 1);
}

// A contiguous run of entries (sorted by file_offset) served by one aligned read.
struct Window {
    size_t first = 0;
    size_t last  = 0; // one past the final entry
    uint64_t start = 0; // align_down(first offset)
    uint64_t end   = 0; // align_up(max entry end)
};

// Entries must be sorted by file_offset and expose file_offset / size.
// Returns false and sets `error` if any entry lies outside [0, file_size).
template<typename Entry>
bool plan_windows(std::span<const Entry> entries, uint64_t file_size, uint64_t max_window, std::vector<Window> &out,
                  std::string &error) {
    out.clear();
    uint64_t max_end = 0;
    Window cur;
    bool open = false;
    for (size_t i = 0; i < entries.size(); ++i) {
        const uint64_t off = entries[i].file_offset;
        const uint64_t len = entries[i].size;
        if (off > file_size || len > file_size - off) {
            error = "weight range exceeds weights.bin size";
            return false;
        }
        const uint64_t end = off + len;
        if (open) {
            const uint64_t new_end = align_up(std::max(max_end, end));
            if (new_end - cur.start > max_window) {
                out.push_back(cur);
                open = false;
            } else {
                cur.last = i + 1;
                cur.end  = new_end;
                max_end  = std::max(max_end, end);
                continue;
            }
        }
        cur      = Window{i, i + 1, align_down(off), align_up(end)};
        max_end  = end;
        open     = true;
    }
    if (open) {
        out.push_back(cur);
    }
    return true;
}

class AlignedBuffer {
private:
    uint8_t *data_ = nullptr;
    size_t capacity_ = 0;

public:
    AlignedBuffer() = default;
    AlignedBuffer(const AlignedBuffer &)            = delete;
    AlignedBuffer &operator=(const AlignedBuffer &) = delete;
    ~AlignedBuffer() noexcept {
        std::free(data_);
    }

    // Grows only; contents are not preserved.
    bool reserve(size_t size) noexcept {
        if (size <= capacity_) {
            return true;
        }
        void *p = nullptr;
        if (::posix_memalign(&p, BLOCK, size) != 0) {
            return false;
        }
        std::free(data_);
        data_     = static_cast<uint8_t *>(p);
        capacity_ = size;
        return true;
    }

    uint8_t *data() noexcept {
        return data_;
    }
};

using OpenFn = int (*)(const char *, int, ...);

class DirectFile {
private:
    int fd_ = -1;

    explicit DirectFile(int fd) noexcept : fd_(fd) {}

public:
    DirectFile(DirectFile &&other) noexcept : fd_(other.fd_) {
        other.fd_ = -1;
    }
    DirectFile(const DirectFile &)            = delete;
    DirectFile &operator=(const DirectFile &) = delete;
    DirectFile &operator=(DirectFile &&)      = delete;
    ~DirectFile() noexcept {
        if (fd_ >= 0) {
            ::close(fd_);
        }
    }

    // Returns nullopt when O_DIRECT is unavailable here (non-Linux, EINVAL / EOPNOTSUPP
    // on open, or a failing first-block probe); callers use the buffered path instead.
    static std::optional<DirectFile> open(const std::filesystem::path &path, OpenFn open_fn = ::open) {
#ifdef __linux__
        const int fd = open_fn(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
        if (fd < 0) {
            return std::nullopt;
        }
        DirectFile file(fd);
        AlignedBuffer probe;
        if (!probe.reserve(BLOCK)) {
            return std::nullopt;
        }
        for (;;) {
            const ssize_t n = ::pread(fd, probe.data(), BLOCK, 0);
            if (n >= 0) {
                break;
            }
            if (errno != EINTR) {
                return std::nullopt;
            }
        }
        return file;
#else
        (void)path;
        (void)open_fn;
        return std::nullopt;
#endif
    }

    // Reads [start, end) into buf; start, end and buf must be BLOCK aligned. A short read
    // is fine only past EOF: `required_end` is the last byte that must be present.
    bool read(uint8_t *buf, uint64_t start, uint64_t end, uint64_t required_end) const noexcept {
        uint64_t pos = start;
        while (pos < end) {
            const ssize_t n = ::pread(fd_, buf + (pos - start), static_cast<size_t>(end - pos), static_cast<off_t>(pos));
            if (n < 0) {
                if (errno == EINTR) {
                    continue;
                }
                return false;
            }
            if (n == 0) {
                break;
            }
            pos += static_cast<uint64_t>(n);
        }
        return pos >= required_end;
    }
};

} // namespace tiiny::xh2::odirect
