// Copyright 2026 Tiiny Inc.
// Licensed under the Apache License, Version 2.0.

#pragma once

#include <cstdint>
#include <span>

namespace tiiny::xh2 {

std::span<const uint8_t> embedded_zero_fill_4mb_graph() noexcept;

} // namespace tiiny::xh2
