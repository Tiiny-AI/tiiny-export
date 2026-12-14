// Copyright 2026 Tiiny Inc.
// Licensed under the Apache License, Version 2.0.

#include "zero_fill.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

#if !defined(TIINY_XH2_ZERO_FILL_HMM_PATH)
#error "TIINY_XH2_ZERO_FILL_HMM_PATH must be defined by CMake"
#endif

#if defined(__has_embed)
#if __has_embed(TIINY_XH2_ZERO_FILL_HMM_PATH)
#define TIINY_USE_CPP_EMBED_ZERO 1
#endif
#endif

#if !defined(TIINY_USE_CPP_EMBED_ZERO)
extern "C" {
extern const uint8_t tiiny_xh2_zero_fill_hmm_start[];
extern const uint8_t tiiny_xh2_zero_fill_hmm_end[];
}

__asm__(".section .rodata\n"
        ".balign 64\n"
        ".hidden tiiny_xh2_zero_fill_hmm_start\n"
        ".globl tiiny_xh2_zero_fill_hmm_start\n"
        "tiiny_xh2_zero_fill_hmm_start:\n"
        ".incbin \"" TIINY_XH2_ZERO_FILL_HMM_PATH "\"\n"
        ".hidden tiiny_xh2_zero_fill_hmm_end\n"
        ".globl tiiny_xh2_zero_fill_hmm_end\n"
        "tiiny_xh2_zero_fill_hmm_end:\n"
        ".previous\n");
#endif

namespace tiiny::xh2 {

std::span<const uint8_t> embedded_zero_fill_4mb_graph() noexcept {
#if defined(TIINY_USE_CPP_EMBED_ZERO)
    static constexpr uint8_t DATA[] = {
#embed TIINY_XH2_ZERO_FILL_HMM_PATH
    };
    return DATA;
#else
    return {tiiny_xh2_zero_fill_hmm_start,
            static_cast<size_t>(tiiny_xh2_zero_fill_hmm_end - tiiny_xh2_zero_fill_hmm_start)};
#endif
}

} // namespace tiiny::xh2
