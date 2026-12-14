#pragma once


#include <array>
#include <cstdint>
#include <fmt/format.h>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace tiiny::xh2 {

enum class ErrorCategory {
    None,
    Load,
    Allocation,
    Layout,
    Transfer,
    Execution,
};

enum class ErrorReason {
    Ok,
    DeviceMemoryExhausted,
    MemoryFragmented,
    InvalidAllocation,
    AllocationUnknown,
    TransferInvalidArg,
    TransferInterrupted,
    TransferCanceled,
    TransferFailed,
    UnsupportedLayout,
    LayoutMismatch,
    PortUnbound,
    OverlapViolation,
    FormatInvalid,
    VersionIncompatible,
    MissingWeight,
    ParamLimitExceeded,
    SpmAllocationFailed,
    DeviceBusy,
    DeadlineExceeded,
    Timeout,
    KernelFailure,
    ResetInProgress,
    ResetRequired,
    DeviceLost,
    Unknown,
};

enum class DeviceHealth {
    Healthy,
    Degraded,
    ResetInProgress,
    ResetRequired,
    Lost,
};

enum class RetryDisposition {
    None,
    AfterEviction,
    ImmediateBounded,
};

struct MemoryPoolSnapshot {
    uint64_t start_addr           = 0;
    uint64_t total_bytes          = 0;
    uint64_t free_bytes           = 0;
    uint64_t max_contiguous_bytes = 0;
    bool valid                    = false;
};

struct Xh2aError {
    ErrorCategory category      = ErrorCategory::None;
    ErrorReason reason          = ErrorReason::Ok;
    RetryDisposition retry      = RetryDisposition::None;
    DeviceHealth device_health  = DeviceHealth::Healthy;
    int32_t device_id           = 0;
    int32_t hal_rc              = 0;
    int32_t ioctl_errno         = 0;
    uint32_t group_result       = 0;
    uint64_t requested_bytes    = 0;
    bool partial_write_possible = false;
    std::string operation;
    std::string detail;
    std::optional<MemoryPoolSnapshot> pool_snapshot;
    std::vector<std::string> secondary_errors;

    bool ok() const noexcept {
        return reason == ErrorReason::Ok;
    }

    explicit operator bool() const noexcept {
        return ok();
    }

    std::string format_message() const;
};

class Xh2aException final : public std::runtime_error {
private:
    Xh2aError error_;

public:
    explicit Xh2aException(Xh2aError error) : std::runtime_error(error.format_message()), error_(std::move(error)) {}

    const Xh2aError &error() const noexcept {
        return error_;
    }
};


} // namespace tiiny::xh2

namespace fmt {

template<>
struct formatter<tiiny::xh2::ErrorCategory> : formatter<std::string_view> {
    template<typename FormatContext>
    auto format(tiiny::xh2::ErrorCategory value, FormatContext &ctx) const -> decltype(ctx.out()) {
        static constexpr std::array<std::string_view, 6> NAMES = {
            "None", "Load", "Allocation", "Layout", "Transfer", "Execution",
        };
        const auto idx = static_cast<size_t>(value);
        return formatter<std::string_view>::format(idx < NAMES.size() ? NAMES[idx] : "Unknown", ctx);
    }
};

template<>
struct formatter<tiiny::xh2::ErrorReason> : formatter<std::string_view> {
    template<typename FormatContext>
    auto format(tiiny::xh2::ErrorReason value, FormatContext &ctx) const -> decltype(ctx.out()) {
        static constexpr std::array<std::string_view, 26> NAMES = {
            "Ok",
            "DeviceMemoryExhausted",
            "MemoryFragmented",
            "InvalidAllocation",
            "AllocationUnknown",
            "TransferInvalidArg",
            "TransferInterrupted",
            "TransferCanceled",
            "TransferFailed",
            "UnsupportedLayout",
            "LayoutMismatch",
            "PortUnbound",
            "OverlapViolation",
            "FormatInvalid",
            "VersionIncompatible",
            "MissingWeight",
            "ParamLimitExceeded",
            "SpmAllocationFailed",
            "DeviceBusy",
            "DeadlineExceeded",
            "Timeout",
            "KernelFailure",
            "ResetInProgress",
            "ResetRequired",
            "DeviceLost",
            "Unknown",
        };
        const auto idx = static_cast<size_t>(value);
        return formatter<std::string_view>::format(idx < NAMES.size() ? NAMES[idx] : "Unknown", ctx);
    }
};

template<>
struct formatter<tiiny::xh2::DeviceHealth> : formatter<std::string_view> {
    template<typename FormatContext>
    auto format(tiiny::xh2::DeviceHealth value, FormatContext &ctx) const -> decltype(ctx.out()) {
        static constexpr std::array<std::string_view, 5> NAMES = {
            "Healthy", "Degraded", "ResetInProgress", "ResetRequired", "Lost",
        };
        const auto idx = static_cast<size_t>(value);
        return formatter<std::string_view>::format(idx < NAMES.size() ? NAMES[idx] : "Unknown", ctx);
    }
};

template<>
struct formatter<tiiny::xh2::RetryDisposition> : formatter<std::string_view> {
    template<typename FormatContext>
    auto format(tiiny::xh2::RetryDisposition value, FormatContext &ctx) const -> decltype(ctx.out()) {
        static constexpr std::array<std::string_view, 3> NAMES = {
            "None", "AfterEviction", "ImmediateBounded",
        };
        const auto idx = static_cast<size_t>(value);
        return formatter<std::string_view>::format(idx < NAMES.size() ? NAMES[idx] : "None", ctx);
    }
};

} // namespace fmt
