// Copyright 2026 Tiiny Inc.
// Licensed under the Apache License, Version 2.0.

#pragma once

#include <fmt/format.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tiiny::xh2 {

inline int log_level() noexcept {
    static const int level = []() -> int {
        const char *env = std::getenv("TIINY_XH2A_LOG_LEVEL");
        if (!env || !env[0]) {
            return 1; // WARN and above by default
        }
        std::string_view v(env);
        if (v == "0" || v == "error" || v == "ERROR") return 0;
        if (v == "1" || v == "warn" || v == "WARN") return 1;
        if (v == "2" || v == "info" || v == "INFO") return 2;
        if (v == "3" || v == "debug" || v == "DEBUG") return 3;
        return 1;
    }();
    return level;
}

template<typename... Args>
inline void emit_log(int level, const char *tag, fmt::format_string<Args...> fmt_str, Args &&...args) {
    if (level <= log_level()) {
        const std::string msg = fmt::format(fmt_str, std::forward<Args>(args)...);
        std::fprintf(stderr, "[xh2a:%s] %s\n", tag, msg.c_str());
    }
}

class DeadlineExceeded final : public std::runtime_error {
public:
    DeadlineExceeded() : std::runtime_error("inference request deadline exceeded") {}
};

class ExecutionScope {
public:
    using Clock    = std::chrono::steady_clock;
    using Deadline = Clock::time_point;

private:
    static inline thread_local Deadline current_ = Deadline::max();
    Deadline previous_;

public:
    explicit ExecutionScope(Deadline deadline) noexcept : previous_(current_) {
        current_ = std::min(previous_, deadline);
    }

    ~ExecutionScope() noexcept {
        current_ = previous_;
    }

    ExecutionScope(const ExecutionScope &)            = delete;
    ExecutionScope &operator=(const ExecutionScope &) = delete;

    static Deadline deadline() noexcept {
        return current_;
    }

    static bool expired() noexcept {
        return current_ != Deadline::max() && Clock::now() >= current_;
    }

    static void check() {
        if (expired()) {
            throw DeadlineExceeded();
        }
    }
};

struct TimeoutBucket {
    uint64_t max_workload = 0;
    std::chrono::milliseconds timeout{};
};

struct GraphProfile {
    std::string workload_input;
    std::chrono::milliseconds fixed_timeout{};
    std::vector<TimeoutBucket> buckets;

    std::chrono::milliseconds timeout_for(uint64_t workload) const noexcept {
        if (fixed_timeout.count() > 0) {
            return fixed_timeout;
        }
        for (const auto &bucket : buckets) {
            if (workload <= bucket.max_workload) {
                return bucket.timeout;
            }
        }
        return {};
    }
};

} // namespace tiiny::xh2

#define XH2_LOG_ERROR(...)       ::tiiny::xh2::emit_log(0, "error", __VA_ARGS__)
#define XH2_LOG_WARN(...)        ::tiiny::xh2::emit_log(1, "warn", __VA_ARGS__)
#define XH2_LOG_DETAIL_WARN(...) ::tiiny::xh2::emit_log(2, "warn", __VA_ARGS__)
#define XH2_LOG_INFO(...)        ::tiiny::xh2::emit_log(2, "info", __VA_ARGS__)
#define XH2_LOG_DETAIL(...)      ::tiiny::xh2::emit_log(3, "detail", __VA_ARGS__)
#define XH2_LOG_DEBUG(...)       ::tiiny::xh2::emit_log(3, "debug", __VA_ARGS__)
