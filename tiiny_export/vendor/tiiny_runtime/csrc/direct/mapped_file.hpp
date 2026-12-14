#pragma once

#include <cstddef>
#include <cstdint>
#include <fcntl.h>
#include <filesystem>
#include <span>
#include <sys/mman.h>
#include <unistd.h>

namespace tiiny::xh2 {

class ReadOnlyFile {
private:
    int descriptor_ = -1;

public:
    explicit ReadOnlyFile(const std::filesystem::path &path) : descriptor_(::open(path.c_str(), O_RDONLY | O_CLOEXEC)) {}

    ReadOnlyFile(const ReadOnlyFile &)            = delete;
    ReadOnlyFile &operator=(const ReadOnlyFile &) = delete;

    ~ReadOnlyFile() noexcept {
        if (descriptor_ >= 0) {
            ::close(descriptor_);
        }
    }

    int get() const noexcept {
        return descriptor_;
    }
};

class ReadOnlyMapping {
private:
    void *address_    = MAP_FAILED;
    size_t byte_size_ = 0;

public:
    ReadOnlyMapping(int descriptor, size_t size) : address_(::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, descriptor, 0)), byte_size_(size) {}

    ReadOnlyMapping(const ReadOnlyMapping &)            = delete;
    ReadOnlyMapping &operator=(const ReadOnlyMapping &) = delete;

    ~ReadOnlyMapping() noexcept {
        if (address_ != MAP_FAILED) {
            ::munmap(address_, byte_size_);
        }
    }

    bool valid() const noexcept {
        return address_ != MAP_FAILED;
    }

    std::span<const uint8_t> bytes() const noexcept {
        return {static_cast<const uint8_t *>(address_), byte_size_};
    }
};

} // namespace tiiny::xh2
