// Copyright 2026 Tiiny Inc.
// Licensed under the Apache License, Version 2.0.

#pragma once

#include "dtype.hpp"

#include <flatbuffers/tcim_binary.h>
#include <fmt/format.h>
#include <optional>
#include <stdexcept>

namespace tiiny::xh2 {

inline DataType logical_dtype(NativeDataType dtype) {
    switch (dtype) {
    case NativeDataType::INT8:
    case NativeDataType::UINT8:
    case NativeDataType::HMFP8:
        return DataType::UINT8;
    case NativeDataType::FLOAT32:
        return DataType::FLOAT32;
    case NativeDataType::FLOAT16:
    case NativeDataType::HMFP16:
    case NativeDataType::INT16:
    case NativeDataType::UINT16:
        return DataType::FLOAT16;
    case NativeDataType::INT32:
        return DataType::INT32;
    case NativeDataType::UINT32:
        return DataType::UINT32;
    default:
        throw std::runtime_error(fmt::format("unsupported native tensor dtype: {}", static_cast<int>(dtype)));
    }
}

inline std::optional<NativeDataType> binary_dtype(const tcim::binary::DataType *dtype, uint64_t hmfp_sub_type) {
    if (!dtype) {
        return std::nullopt;
    }
    // HMM encodes HMFP as signed integer storage with the type ID in bits 63..56.
    const bool is_hmfp = (hmfp_sub_type >> 56) != 0;
    switch (dtype->code()) {
    case tcim::binary::TypeCode_INT:
        if (dtype->bits() == 8) {
            return is_hmfp ? NativeDataType::HMFP8 : NativeDataType::INT8;
        }
        if (dtype->bits() == 16) {
            return is_hmfp ? NativeDataType::HMFP16 : NativeDataType::INT16;
        }
        if (dtype->bits() == 32) {
            return NativeDataType::INT32;
        }
        break;
    case tcim::binary::TypeCode_UINT:
        if (dtype->bits() == 8) {
            return NativeDataType::UINT8;
        }
        if (dtype->bits() == 16) {
            return NativeDataType::UINT16;
        }
        if (dtype->bits() == 32) {
            return NativeDataType::UINT32;
        }
        break;
    case tcim::binary::TypeCode_FLOAT:
        if (dtype->bits() == 16) {
            return NativeDataType::FLOAT16;
        }
        if (dtype->bits() == 32) {
            return NativeDataType::FLOAT32;
        }
        break;
    default:
        break;
    }
    return std::nullopt;
}

} // namespace tiiny::xh2
