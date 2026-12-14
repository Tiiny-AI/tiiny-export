#include "layout.hpp"

#include "logging.hpp"

#include <algorithm>
#include <cstring>
#include <limits>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace tiiny::xh2 {

namespace {

constexpr int32_t FORMAT_ND_BINARY = 5; // tcim::binary::TensorFmt_ND

bool checked_mul(size_t lhs, size_t rhs, size_t &out) noexcept {
    if (lhs != 0 && rhs > std::numeric_limits<size_t>::max() / lhs) {
        return false;
    }
    out = lhs * rhs;
    return true;
}

bool checked_add(size_t lhs, size_t rhs, size_t &out) noexcept {
    if (lhs > std::numeric_limits<size_t>::max() - rhs) {
        return false;
    }
    out = lhs + rhs;
    return true;
}

bool compute_checked_physical_span(const LayoutDesc &layout, size_t &out_logical, size_t &out_max_end) noexcept {
    out_logical = 0;
    out_max_end = 0;
    if (layout.elem_bytes == 0) {
        return false;
    }
    size_t elem_count = 1;
    for (const int64_t dim : layout.shape) {
        if (dim < 0) {
            return false;
        }
        if (!checked_mul(elem_count, static_cast<size_t>(dim), elem_count)) {
            return false;
        }
    }
    if (!checked_mul(elem_count, layout.elem_bytes, out_logical)) {
        return false;
    }
    if (out_logical == 0) {
        return true;
    }
    if (layout.contiguous) {
        out_max_end = out_logical;
        return true;
    }
    if (layout.byte_strides.size() != layout.shape.size()) {
        return false;
    }
    size_t max_offset = 0;
    for (size_t dim = 0; dim < layout.shape.size(); ++dim) {
        if (layout.byte_strides[dim] < 0) {
            return false;
        }
        if (layout.shape[dim] <= 1) {
            continue;
        }
        size_t term = 0;
        if (!checked_mul(static_cast<size_t>(layout.shape[dim] - 1), static_cast<size_t>(layout.byte_strides[dim]), term)) {
            return false;
        }
        if (!checked_add(max_offset, term, max_offset)) {
            return false;
        }
    }
    return checked_add(max_offset, layout.elem_bytes, out_max_end);
}

std::vector<int64_t> compute_contiguous_byte_strides(const std::vector<int64_t> &shape, size_t elem_bytes) {
    std::vector<int64_t> strides(shape.size(), 0);
    int64_t running = static_cast<int64_t>(elem_bytes);
    for (int index = static_cast<int>(shape.size()) - 1; index >= 0; --index) {
        strides[index] = running;
        running *= shape[index];
    }
    return strides;
}

void analyze_contiguous_suffix(const std::vector<int64_t> &shape, const std::vector<int64_t> &byte_strides, size_t elem_bytes,
                               size_t &outer_rank, size_t &inner_bytes) {
    inner_bytes   = elem_bytes;
    size_t suffix = 0;
    for (int dim = static_cast<int>(shape.size()) - 1; dim >= 0; --dim) {
        if (shape[dim] == 1 && byte_strides[dim] >= 0) {
            ++suffix;
        } else if (byte_strides[dim] == static_cast<int64_t>(inner_bytes)) {
            inner_bytes *= static_cast<size_t>(shape[dim]);
            ++suffix;
        } else {
            break;
        }
    }
    outer_rank = shape.size() - suffix;
}

bool check_collapsed_2d_row_padded(const std::vector<int64_t> &shape, const std::vector<int64_t> &byte_strides, size_t outer_rank,
                                   size_t &out_rows, size_t &out_row_stride) {
    if (outer_rank == 0) {
        return false;
    }
    int anchor = static_cast<int>(outer_rank) - 1;
    while (anchor >= 0 && shape[anchor] == 1) {
        if (byte_strides[anchor] < 0) {
            return false;
        }
        --anchor;
    }
    if (anchor < 0) {
        return false;
    }
    const int64_t innermost_outer_stride = byte_strides[anchor];
    if (innermost_outer_stride <= 0) {
        return false;
    }
    int64_t expected_stride = innermost_outer_stride;
    size_t total_rows       = 1;
    for (int dim = anchor; dim >= 0; --dim) {
        if (shape[dim] == 1) {
            if (byte_strides[dim] < 0) {
                return false;
            }
            continue;
        }
        if (byte_strides[dim] != expected_stride) {
            return false;
        }
        total_rows *= static_cast<size_t>(shape[dim]);
        expected_stride *= shape[dim];
    }
    out_rows       = total_rows;
    out_row_stride = static_cast<size_t>(innermost_outer_stride);
    return true;
}

inline void fast_copy_row(uint8_t *dst, const uint8_t *src, size_t bytes) noexcept {
#if defined(__aarch64__)
    size_t offset = 0;
    while (offset + 64 <= bytes) {
        const uint8x16_t v0 = vld1q_u8(src + offset);
        const uint8x16_t v1 = vld1q_u8(src + offset + 16);
        const uint8x16_t v2 = vld1q_u8(src + offset + 32);
        const uint8x16_t v3 = vld1q_u8(src + offset + 48);
        vst1q_u8(dst + offset, v0);
        vst1q_u8(dst + offset + 16, v1);
        vst1q_u8(dst + offset + 32, v2);
        vst1q_u8(dst + offset + 48, v3);
        offset += 64;
    }
    if (offset < bytes) {
        std::memcpy(dst + offset, src + offset, bytes - offset);
    }
#else
    std::memcpy(dst, src, bytes);
#endif
}

template<bool PackToPhysical>
void copy_strided_recursive(const uint8_t *src_base, uint8_t *dst_base, const std::vector<int64_t> &shape,
                            const std::vector<int64_t> &phys_strides, const std::vector<int64_t> &contig_strides, size_t outer_rank,
                            size_t inner_bytes, size_t dim, size_t phys_off, size_t contig_off) noexcept {
    if (dim == outer_rank) {
        if constexpr (PackToPhysical) {
            fast_copy_row(dst_base + phys_off, src_base + contig_off, inner_bytes);
        } else {
            fast_copy_row(dst_base + contig_off, src_base + phys_off, inner_bytes);
        }
        return;
    }
    const int64_t extent  = shape[dim];
    const size_t p_stride = static_cast<size_t>(phys_strides[dim]);
    const size_t c_stride = static_cast<size_t>(contig_strides[dim]);
    for (int64_t index = 0; index < extent; ++index) {
        copy_strided_recursive<PackToPhysical>(src_base, dst_base, shape, phys_strides, contig_strides, outer_rank, inner_bytes, dim + 1,
                                               phys_off + static_cast<size_t>(index) * p_stride,
                                               contig_off + static_cast<size_t>(index) * c_stride);
    }
}

Xh2aError validate_layout_for_codec(const LayoutDesc &layout, size_t contig_bytes, size_t phys_bytes, std::string_view operation) {
    if (layout.format != FORMAT_ND_BINARY) {
        return Xh2aError{
            .category  = ErrorCategory::Layout,
            .reason    = ErrorReason::UnsupportedLayout,
            .operation = std::string(operation),
            .detail    = fmt::format("tensor '{}' has unsupported format {} (only ND={} supported)", layout.name, layout.format,
                                     FORMAT_ND_BINARY),
        };
    }
    size_t expected_logical = 0;
    size_t max_phys_end     = 0;
    if (!compute_checked_physical_span(layout, expected_logical, max_phys_end)) {
        return Xh2aError{
            .category  = ErrorCategory::Layout,
            .reason    = ErrorReason::UnsupportedLayout,
            .operation = std::string(operation),
            .detail    = fmt::format("tensor '{}' has invalid shape, negative stride, or size overflow", layout.name),
        };
    }
    if (max_phys_end > layout.mem_size) {
        return Xh2aError{
            .category        = ErrorCategory::Layout,
            .reason          = ErrorReason::LayoutMismatch,
            .requested_bytes = max_phys_end,
            .operation       = std::string(operation),
            .detail          = fmt::format("tensor '{}' physical span {} exceeds mem_size {}", layout.name, max_phys_end, layout.mem_size),
        };
    }
    if (contig_bytes < expected_logical) {
        return Xh2aError{
            .category        = ErrorCategory::Layout,
            .reason          = ErrorReason::LayoutMismatch,
            .requested_bytes = expected_logical,
            .operation       = std::string(operation),
            .detail          = fmt::format("tensor '{}' host buffer {} < logical_bytes {}", layout.name, contig_bytes, expected_logical),
        };
    }
    if (phys_bytes < layout.mem_size) {
        return Xh2aError{
            .category        = ErrorCategory::Layout,
            .reason          = ErrorReason::LayoutMismatch,
            .requested_bytes = layout.mem_size,
            .operation       = std::string(operation),
            .detail          = fmt::format("tensor '{}' physical buffer {} < mem_size {}", layout.name, phys_bytes, layout.mem_size),
        };
    }
    return {};
}

} // namespace

size_t LayoutDesc::logical_bytes() const noexcept {
    size_t count = 1;
    for (const int64_t dim : shape) {
        if (dim <= 0) {
            return 0;
        }
        if (!checked_mul(count, static_cast<size_t>(dim), count)) {
            return 0;
        }
    }
    size_t bytes = 0;
    return checked_mul(count, elem_bytes, bytes) ? bytes : 0;
}

bool LayoutDesc::layout_compatible(const LayoutDesc &other) const noexcept {
    return format == other.format && native_dtype == other.native_dtype && shape == other.shape && mem_size == other.mem_size &&
           byte_strides_compatible(shape, byte_strides, other.byte_strides);
}

bool LayoutDesc::bind_compatible(const LayoutDesc &expected, bool require_exact_quant) const noexcept {
    return format == expected.format && native_dtype == expected.native_dtype && shape == expected.shape &&
           mem_size >= expected.mem_size && byte_strides_compatible(shape, byte_strides, expected.byte_strides) &&
           (!require_exact_quant || quant == expected.quant);
}

bool LayoutDesc::exact_match(const LayoutDesc &other) const noexcept {
    return layout_compatible(other) && quant == other.quant;
}

Xh2aError LayoutCodec::pack_host(const void *src_contiguous, size_t src_bytes, void *dst_physical, size_t dst_bytes,
                                 const LayoutDesc &layout) {
    const Xh2aError check = validate_layout_for_codec(layout, src_bytes, dst_bytes, "layout.pack_host");
    if (!check.ok()) {
        return check;
    }
    const size_t logical = layout.logical_bytes();
    if (logical == 0 || layout.mem_size == 0) {
        return {};
    }
    const auto *src = static_cast<const uint8_t *>(src_contiguous);
    auto *dst       = static_cast<uint8_t *>(dst_physical);

    if (layout.contiguous) {
        fast_copy_row(dst, src, logical);
        if (layout.mem_size > logical) {
            std::memset(dst + logical, 0, layout.mem_size - logical);
        }
        return {};
    }

    size_t outer_rank  = 0;
    size_t inner_bytes = 0;
    analyze_contiguous_suffix(layout.shape, layout.byte_strides, layout.elem_bytes, outer_rank, inner_bytes);

    size_t rows       = 0;
    size_t row_stride = 0;
    if (check_collapsed_2d_row_padded(layout.shape, layout.byte_strides, outer_rank, rows, row_stride)) {
        for (size_t row = 0; row < rows; ++row) {
            const size_t row_base  = row * row_stride;
            uint8_t *row_dst       = dst + row_base;
            const uint8_t *row_src = src + row * inner_bytes;
            fast_copy_row(row_dst, row_src, inner_bytes);
            // Clamp padding write to layout.mem_size so last row never writes past buffer end.
            const size_t pad_start = row_base + inner_bytes;
            const size_t pad_end   = std::min(row_base + row_stride, layout.mem_size);
            if (pad_end > pad_start) {
                std::memset(dst + pad_start, 0, pad_end - pad_start);
            }
        }
        const size_t covered = rows * row_stride;
        if (layout.mem_size > covered) {
            std::memset(dst + covered, 0, layout.mem_size - covered);
        }
        return {};
    }

    XH2_LOG_DEBUG("xh2a.layout_fallback op=pack tensor={} rank={} outer_rank={} inner_bytes={}", layout.name, layout.shape.size(),
                     outer_rank, inner_bytes);
    std::memset(dst, 0, layout.mem_size);
    const std::vector<int64_t> contig_strides = compute_contiguous_byte_strides(layout.shape, layout.elem_bytes);
    copy_strided_recursive<true>(src, dst, layout.shape, layout.byte_strides, contig_strides, outer_rank, inner_bytes, 0, 0, 0);
    return {};
}

Xh2aError LayoutCodec::unpack_host(const void *src_physical, size_t src_bytes, void *dst_contiguous, size_t dst_bytes,
                                   const LayoutDesc &layout) {
    const Xh2aError check = validate_layout_for_codec(layout, dst_bytes, src_bytes, "layout.unpack_host");
    if (!check.ok()) {
        return check;
    }
    const size_t logical = layout.logical_bytes();
    if (logical == 0 || layout.mem_size == 0) {
        return {};
    }
    const auto *src = static_cast<const uint8_t *>(src_physical);
    auto *dst       = static_cast<uint8_t *>(dst_contiguous);

    if (layout.contiguous) {
        fast_copy_row(dst, src, logical);
        return {};
    }

    size_t outer_rank  = 0;
    size_t inner_bytes = 0;
    analyze_contiguous_suffix(layout.shape, layout.byte_strides, layout.elem_bytes, outer_rank, inner_bytes);

    size_t rows       = 0;
    size_t row_stride = 0;
    if (check_collapsed_2d_row_padded(layout.shape, layout.byte_strides, outer_rank, rows, row_stride)) {
        for (size_t row = 0; row < rows; ++row) {
            fast_copy_row(dst + row * inner_bytes, src + row * row_stride, inner_bytes);
        }
        return {};
    }

    XH2_LOG_DEBUG("xh2a.layout_fallback op=unpack tensor={} rank={} outer_rank={} inner_bytes={}", layout.name, layout.shape.size(),
                     outer_rank, inner_bytes);
    const std::vector<int64_t> contig_strides = compute_contiguous_byte_strides(layout.shape, layout.elem_bytes);
    copy_strided_recursive<false>(src, dst, layout.shape, layout.byte_strides, contig_strides, outer_rank, inner_bytes, 0, 0, 0);
    return {};
}

Xh2aError LayoutCodec::pack_contiguous_to_device(const void *host_contiguous, size_t host_bytes, const LayoutDesc &layout,
                                                 const DeviceSlice &destination, HostStagingBuffer &staging, Xh2aDevice &device) {
    const Xh2aError check = validate_layout_for_codec(layout, host_bytes, destination.size_bytes, "layout.pack_to_device");
    if (!check.ok()) {
        return check;
    }
    if (layout.mem_size == 0) {
        return {};
    }
    const size_t logical = layout.logical_bytes();
    if (layout.contiguous && logical == layout.mem_size) {
        return device.transfer_h2d(host_contiguous, destination, layout.mem_size);
    }
    uint8_t *staged          = staging.acquire(layout.mem_size);
    const Xh2aError pack_err = pack_host(host_contiguous, host_bytes, staged, layout.mem_size, layout);
    if (!pack_err.ok()) {
        staging.trim_if_oversized();
        return pack_err;
    }
    const Xh2aError dma_err = device.transfer_h2d(staged, destination, layout.mem_size);
    staging.trim_if_oversized();
    return dma_err;
}

Xh2aError LayoutCodec::unpack_device_to_contiguous(const DeviceSlice &source, const LayoutDesc &layout, void *host_contiguous,
                                                   size_t host_bytes, HostStagingBuffer &staging, Xh2aDevice &device) {
    const Xh2aError check = validate_layout_for_codec(layout, host_bytes, source.size_bytes, "layout.unpack_from_device");
    if (!check.ok()) {
        return check;
    }
    if (layout.mem_size == 0) {
        return {};
    }
    const size_t logical = layout.logical_bytes();
    if (layout.contiguous && logical == layout.mem_size) {
        return device.transfer_d2h(source, host_contiguous, layout.mem_size);
    }
    uint8_t *staged         = staging.acquire(layout.mem_size);
    const Xh2aError dma_err = device.transfer_d2h(source, staged, layout.mem_size);
    if (!dma_err.ok()) {
        staging.trim_if_oversized();
        return dma_err;
    }
    const Xh2aError unpack_err = unpack_host(staged, layout.mem_size, host_contiguous, host_bytes, layout);
    staging.trim_if_oversized();
    return unpack_err;
}

} // namespace tiiny::xh2
