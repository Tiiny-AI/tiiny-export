// Copyright 2026 Tiiny Inc.
// Licensed under the Apache License, Version 2.0.

#pragma once

#include <fmt/format.h>

#include <array>
#include <cstddef>
#include <stdexcept>
#include <string_view>

namespace tiiny::xh2 {

enum class NativeDataType : int {
    INT8    = 0,
    UINT8   = 1,
    INT16   = 2,
    UINT16  = 3,
    INT32   = 4,
    UINT32  = 5,
    FLOAT16 = 6,
    FLOAT32 = 7,
    HMFP8   = 8,
    HMFP16  = 9,
};

enum class DataType {
    FLOAT32  = 0,
    FLOAT16  = 1,
    BFLOAT16 = 2,
    INT32    = 3,
    INT64    = 4,
    UINT8    = 5,
    BOOL     = 6,
    UINT32   = 7,
    UINT64   = 8,
    FLOAT64  = 9,
};

struct NativeDataTypeInfo {
    NativeDataType dtype;
    std::string_view numpy_name;
    std::string_view info_name;
};

inline constexpr std::array NATIVE_DATA_TYPE_INFOS = {
    NativeDataTypeInfo{.dtype = NativeDataType::INT8,    .numpy_name = "int8",    .info_name = "INT8"},
    NativeDataTypeInfo{.dtype = NativeDataType::UINT8,   .numpy_name = "uint8",   .info_name = "UINT8"},
    NativeDataTypeInfo{.dtype = NativeDataType::INT16,   .numpy_name = "int16",   .info_name = "INT16"},
    NativeDataTypeInfo{.dtype = NativeDataType::UINT16,  .numpy_name = "uint16",  .info_name = "UINT16"},
    NativeDataTypeInfo{.dtype = NativeDataType::INT32,   .numpy_name = "int32",   .info_name = "INT32"},
    NativeDataTypeInfo{.dtype = NativeDataType::UINT32,  .numpy_name = "uint32",  .info_name = "UINT32"},
    NativeDataTypeInfo{.dtype = NativeDataType::FLOAT16, .numpy_name = "float16", .info_name = "FLOAT16"},
    NativeDataTypeInfo{.dtype = NativeDataType::FLOAT32, .numpy_name = "float32", .info_name = "FLOAT32"},
    NativeDataTypeInfo{.dtype = NativeDataType::HMFP8,   .numpy_name = "int8",    .info_name = "INT8"},
    NativeDataTypeInfo{.dtype = NativeDataType::HMFP16,  .numpy_name = "float16", .info_name = "FLOAT16"},
};

inline constexpr const NativeDataTypeInfo *native_dtype_info(NativeDataType dtype) noexcept {
    for (const NativeDataTypeInfo &info : NATIVE_DATA_TYPE_INFOS) {
        if (info.dtype == dtype) {
            return &info;
        }
    }
    return nullptr;
}

struct DataTypeInfo {
    DataType dtype;
    std::string_view name;
    size_t size;
};

inline constexpr std::array DATA_TYPE_INFOS = {
    DataTypeInfo{.dtype = DataType::FLOAT32, .name = "float32", .size = 4},
    DataTypeInfo{.dtype = DataType::FLOAT16, .name = "float16", .size = 2},
    DataTypeInfo{.dtype = DataType::BFLOAT16, .name = "bfloat16", .size = 2},
    DataTypeInfo{.dtype = DataType::INT32, .name = "int32", .size = 4},
    DataTypeInfo{.dtype = DataType::INT64, .name = "int64", .size = 8},
    DataTypeInfo{.dtype = DataType::UINT8, .name = "uint8", .size = 1},
    DataTypeInfo{.dtype = DataType::UINT32, .name = "uint32", .size = 4},
    DataTypeInfo{.dtype = DataType::UINT64, .name = "uint64", .size = 8},
    DataTypeInfo{.dtype = DataType::BOOL, .name = "bool", .size = 1},
    DataTypeInfo{.dtype = DataType::FLOAT64, .name = "float64", .size = 8},
};

inline const DataTypeInfo *dtype_info(DataType dtype) {
    for (const DataTypeInfo &info : DATA_TYPE_INFOS) {
        if (info.dtype == dtype) {
            return &info;
        }
    }
    return nullptr;
}

inline std::string_view to_string(DataType dtype) {
    const DataTypeInfo *info = dtype_info(dtype);
    return info == nullptr ? "unknown" : info->name;
}

inline size_t dtype_size(DataType dtype) {
    const DataTypeInfo *info = dtype_info(dtype);
    if (info == nullptr) {
        throw std::invalid_argument("Unknown data type");
    }
    return info->size;
}

inline size_t dtype_size(DataType dtype, size_t num_elements) {
    return dtype_size(dtype) * num_elements;
}

} // namespace tiiny::xh2

namespace fmt {

template<>
struct formatter<tiiny::xh2::DataType> : formatter<std::string_view> {
    template<typename FormatContext>
    auto format(tiiny::xh2::DataType dtype, FormatContext &ctx) const -> decltype(ctx.out()) {
        return formatter<std::string_view>::format(tiiny::xh2::to_string(dtype), ctx);
    }
};

template<>
struct formatter<tiiny::xh2::NativeDataType> {
    bool uppercase = false;

    constexpr auto parse(format_parse_context &ctx) -> decltype(ctx.begin()) {
        auto it = ctx.begin();
        if (it != ctx.end() && *it == 'U') {
            uppercase = true;
            ++it;
        }
        return it;
    }

    template<typename FormatContext>
    auto format(tiiny::xh2::NativeDataType dtype, FormatContext &ctx) const -> decltype(ctx.out()) {
        const auto *info = tiiny::xh2::native_dtype_info(dtype);
        if (info == nullptr) {
            return format_to(ctx.out(), "{}", uppercase ? "UNKNOWN" : "unknown");
        }
        return format_to(ctx.out(), "{}", uppercase ? info->info_name : info->numpy_name);
    }
};

} // namespace fmt
