#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace tiiny::xh2 {

struct InputCopySpan {
    size_t source_offset;
    size_t destination_offset;
    size_t bytes;
};

inline std::vector<InputCopySpan> input_slice_copy_spans(std::span<const int64_t> shape, std::span<const int64_t> strides,
                                                         size_t element_bytes, size_t axis, size_t source_offset,
                                                         size_t destination_offset, size_t length, size_t buffer_bytes) {
    if (axis >= shape.size() || shape.size() != strides.size() || element_bytes == 0) {
        throw std::invalid_argument("invalid input slice copy layout");
    }
    for (size_t dimension = 0; dimension < shape.size(); ++dimension) {
        if (shape[dimension] <= 0 || strides[dimension] < 0 || (shape[dimension] > 1 && strides[dimension] == 0)) {
            throw std::invalid_argument("input slice copy requires concrete positive dimensions and strides");
        }
    }
    const size_t axis_length = shape[axis];
    if (source_offset > axis_length || destination_offset > axis_length ||
        length > axis_length - source_offset || length > axis_length - destination_offset) {
        throw std::out_of_range("input slice copy exceeds its axis");
    }
    size_t row_bytes = element_bytes;
    for (size_t dimension = shape.size(); dimension-- > axis;) {
        if (shape[dimension] > 1 && static_cast<size_t>(strides[dimension]) != row_bytes) {
            throw std::invalid_argument("input slice copy requires a contiguous axis and suffix");
        }
        if (dimension != axis) {
            if (row_bytes > std::numeric_limits<size_t>::max() / shape[dimension]) {
                throw std::overflow_error("input slice copy size overflow");
            }
            row_bytes *= shape[dimension];
        }
    }
    if (length == 0 || source_offset == destination_offset) {
        return {};
    }
    if (length > std::numeric_limits<size_t>::max() / row_bytes) {
        throw std::overflow_error("input slice copy size overflow");
    }
    const size_t bytes = length * row_bytes;
    size_t outer_count = 1;
    for (size_t dimension = 0; dimension < axis; ++dimension) {
        if (outer_count > std::numeric_limits<size_t>::max() / shape[dimension]) {
            throw std::overflow_error("input slice copy count overflow");
        }
        outer_count *= shape[dimension];
    }
    std::vector<InputCopySpan> spans;
    spans.reserve(outer_count);
    for (size_t outer = 0; outer < outer_count; ++outer) {
        size_t index = outer;
        size_t base  = 0;
        for (size_t dimension = axis; dimension-- > 0;) {
            const size_t coordinate = index % shape[dimension];
            if (coordinate != 0 && static_cast<size_t>(strides[dimension]) > (buffer_bytes - base) / coordinate) {
                throw std::out_of_range("input slice copy exceeds its device buffer");
            }
            base += coordinate * strides[dimension];
            index /= shape[dimension];
        }
        if (source_offset > (buffer_bytes - base) / row_bytes || destination_offset > (buffer_bytes - base) / row_bytes) {
            throw std::out_of_range("input slice copy exceeds its device buffer");
        }
        const size_t source      = base + source_offset * row_bytes;
        const size_t destination = base + destination_offset * row_bytes;
        if (source > buffer_bytes || bytes > buffer_bytes - source ||
            destination > buffer_bytes || bytes > buffer_bytes - destination) {
            throw std::out_of_range("input slice copy exceeds its device buffer");
        }
        spans.push_back({.source_offset = source, .destination_offset = destination, .bytes = bytes});
    }
    return spans;
}

} // namespace tiiny::xh2
