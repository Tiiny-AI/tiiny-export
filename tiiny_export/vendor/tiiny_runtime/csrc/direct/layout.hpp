#pragma once

#include "dtype.hpp"
#include "device.hpp"
#include "error.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace tiiny::xh2 {

inline bool byte_strides_compatible(std::span<const int64_t> shape, std::span<const int64_t> lhs,
                                    std::span<const int64_t> rhs) noexcept {
    if (lhs.size() != rhs.size()) {
        return false;
    }
    for (size_t index = 0; index < lhs.size(); ++index) {
        if (lhs[index] < 0 || rhs[index] < 0) {
            if (lhs[index] != rhs[index]) {
                return false;
            }
            continue;
        }
        if (index < shape.size() && shape[index] <= 1) {
            continue;
        }
        if (lhs[index] != rhs[index]) {
            return false;
        }
    }
    return true;
}

struct QuantMeta {
    std::vector<float> scales;
    std::vector<float> zero_points;
    std::vector<int64_t> block_shape;
    uint64_t hmfp_sub_type = 0;

    bool empty() const noexcept {
        return scales.empty() && zero_points.empty() && block_shape.empty() && hmfp_sub_type == 0;
    }

    bool operator==(const QuantMeta &other) const noexcept = default;
};

struct LayoutDesc {
    std::string name;
    int32_t format               = 0;
    int32_t native_dtype         = 0;
    DataType logical_dtype = DataType::FLOAT32;
    size_t elem_bytes            = 4;
    std::vector<int64_t> shape;
    std::vector<int64_t> byte_strides;
    size_t mem_size = 0;
    bool contiguous = true;
    QuantMeta quant;

    size_t logical_bytes() const noexcept;
    bool layout_compatible(const LayoutDesc &other) const noexcept;
    bool bind_compatible(const LayoutDesc &expected, bool require_exact_quant) const noexcept;
    bool exact_match(const LayoutDesc &other) const noexcept;
};

class HostStagingBuffer {
private:
    static constexpr size_t RETAIN_LIMIT_BYTES = 4ULL * 1024 * 1024;
    std::vector<uint8_t> storage_;

public:
    uint8_t *acquire(size_t bytes) {
        if (storage_.size() < bytes) {
            storage_.resize(bytes);
        }
        return storage_.data();
    }

    size_t capacity() const noexcept {
        return storage_.size();
    }

    void trim_if_oversized() noexcept {
        if (storage_.capacity() > RETAIN_LIMIT_BYTES) {
            release();
        }
    }

    void release() noexcept {
        storage_.clear();
        storage_.shrink_to_fit();
    }
};

class LayoutCodec {
public:
    static Xh2aError pack_contiguous_to_device(const void *host_contiguous, size_t host_bytes, const LayoutDesc &layout,
                                               const DeviceSlice &destination, HostStagingBuffer &staging, Xh2aDevice &device);

    static Xh2aError unpack_device_to_contiguous(const DeviceSlice &source, const LayoutDesc &layout, void *host_contiguous,
                                                 size_t host_bytes, HostStagingBuffer &staging, Xh2aDevice &device);

    static Xh2aError pack_host(const void *src_contiguous, size_t src_bytes, void *dst_physical, size_t dst_bytes,
                               const LayoutDesc &layout);

    static Xh2aError unpack_host(const void *src_physical, size_t src_bytes, void *dst_contiguous, size_t dst_bytes,
                                 const LayoutDesc &layout);
};

} // namespace tiiny::xh2
