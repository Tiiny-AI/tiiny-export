// Fused single-pass IEEE-754 RNE SSFP linear quantizer (FP16/BF16/FP32 -> INT8 mantissa + FP16 scale).
// Compiled as Python C extension tiiny_craft.weights._ssfp_native with portable runtime F16C dispatch.
// Produces bit-exact identical output to tiiny_craft.weights.quantize._quantize_ssfp_linear_numpy.

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define TIINY_HAS_RUNTIME_F16C 1
#else
#define TIINY_HAS_RUNTIME_F16C 0
#endif

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(__GNUC__) || defined(__clang__)
#define TIINY_EXPORT __attribute__((visibility("default")))
#else
#define TIINY_EXPORT
#endif

namespace {

constexpr uint16_t kFp16One = 0x3C00;
constexpr uint16_t kFp16MinSubnormal = 0x0001;
constexpr float kFp16MinSubnormalF32 = 5.9604644775390625e-08f; // 2^-24

inline uint32_t float_to_bits(float v) noexcept {
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

inline float bits_to_float(uint32_t bits) noexcept {
    float v;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

// Exact IEEE-754 bfloat16 -> binary32 conversion.
inline float bf16_to_fp32(uint16_t b) noexcept {
    return bits_to_float(static_cast<uint32_t>(b) << 16);
}

// Portable exact IEEE-754 binary16 -> binary32 conversion.
inline float fp16_to_fp32_scalar(uint16_t h) noexcept {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t frac = h & 0x03FFu;
    if (exp == 0) {
        if (frac == 0) {
            return bits_to_float(sign);
        }
        float val = static_cast<float>(frac) * kFp16MinSubnormalF32;
        return sign ? -val : val;
    }
    if (exp == 31) {
        uint32_t f32 = sign | 0x7F800000u | (frac << 13);
        return bits_to_float(f32);
    }
    uint32_t f32 = sign | ((exp + 112u) << 23) | (frac << 13);
    return bits_to_float(f32);
}

// Portable exact IEEE-754 binary32 -> binary16 conversion (round-to-nearest-even).
inline uint16_t fp32_to_fp16_rne_scalar(float v) noexcept {
    uint32_t x = float_to_bits(v);
    uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
    uint32_t abs_x = x & 0x7FFFFFFFu;
    if (abs_x >= 0x47800000u) {
        if (abs_x > 0x7F800000u) {
            uint16_t nan_payload = static_cast<uint16_t>((abs_x & 0x007FFFFFu) >> 13);
            return static_cast<uint16_t>(sign | 0x7E00u | nan_payload);
        }
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (abs_x < 0x38800000u) {
        if (abs_x < 0x33000000u) {
            return sign;
        }
        uint32_t exp = abs_x >> 23;
        uint32_t mant = (abs_x & 0x007FFFFFu) | 0x00800000u;
        uint32_t shift = 113u - exp; // in [1, 11]
        uint32_t half_lsb = 1u << (shift + 12u);
        uint32_t rounded = mant + half_lsb - 1u + ((mant >> (shift + 13u)) & 1u);
        uint16_t sub = static_cast<uint16_t>(rounded >> (shift + 13u));
        return static_cast<uint16_t>(sign | sub);
    }
    uint32_t exp = ((abs_x >> 23) - 112u) << 10;
    uint32_t mant = abs_x & 0x007FFFFFu;
    uint32_t round_bias = 0x00000FFFu + ((mant >> 13) & 1u);
    uint32_t shifted = (mant + round_bias) >> 13;
    return static_cast<uint16_t>(sign | (exp + shifted));
}

// IEEE-754 round-to-nearest-even matching NumPy np.rint on float32.
inline float rint_rne(float x) noexcept {
    return std::nearbyintf(x);
}

enum class SrcMode {
    kFp32,
    kFp16,
    kBf16,
    kFp32AsFp16,
    kBf16AsFp16,
};

struct ScalarFp16Ops {
    static inline float to_fp32(uint16_t h) noexcept { return fp16_to_fp32_scalar(h); }
    static inline uint16_t from_fp32(float v) noexcept { return fp32_to_fp16_rne_scalar(v); }
};

#if TIINY_HAS_RUNTIME_F16C
struct F16cFp16Ops {
    __attribute__((target("f16c"), always_inline)) static inline float to_fp32(uint16_t h) noexcept {
        return _cvtsh_ss(h);
    }
    __attribute__((target("f16c"), always_inline)) static inline uint16_t from_fp32(float v) noexcept {
        return _cvtss_sh(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    }
};

inline bool cpu_supports_f16c() noexcept {
    static const bool supported = []() noexcept {
        __builtin_cpu_init();
        return __builtin_cpu_supports("f16c") != 0;
    }();
    return supported;
}

__attribute__((target("f16c"), always_inline)) inline int quantize_group_64_f16c(
    const float* vals,
    int qmin,
    int qmax,
    int8_t* out_q,
    uint16_t* out_scale
) noexcept {
    float mn = vals[0];
    float mx = vals[0];
    for (int k = 0; k < 64; ++k) {
        float v = vals[k];
        if (!std::isfinite(v)) {
            return 1;
        }
        if (v < mn) mn = v;
        if (v > mx) mx = v;
    }
    if (mn == 0.0f && mx == 0.0f) {
        *out_scale = kFp16One;
        std::memset(out_q, 0, 64);
        return 0;
    }
    float a = mn / static_cast<float>(qmin);
    if (a < 0.0f) a = 0.0f;
    float b = std::fabs(mx / static_cast<float>(qmax));
    float scale32 = (a > b) ? a : b;
    uint16_t s16 = F16cFp16Ops::from_fp32(scale32);
    if ((s16 & 0x7FFFu) == 0) {
        const float qmin_f = static_cast<float>(qmin);
        const float qmax_f = static_cast<float>(qmax);
        for (int k = 0; k < 64; ++k) {
            float c = rint_rne(vals[k] / kFp16MinSubnormalF32);
            if (c < qmin_f) c = qmin_f;
            if (c > qmax_f) c = qmax_f;
            if (c * kFp16MinSubnormalF32 != vals[k]) {
                return 2;
            }
            out_q[k] = static_cast<int8_t>(static_cast<int>(c));
        }
        *out_scale = kFp16MinSubnormal;
        return 0;
    }
    if ((s16 & 0x8000u) != 0 || (s16 & 0x7C00u) == 0x7C00u) {
        return 2;
    }
    const float s32 = F16cFp16Ops::to_fp32(s16);
    const float qmin_f = static_cast<float>(qmin);
    const float qmax_f = static_cast<float>(qmax);
    for (int k = 0; k < 64; ++k) {
        float q = rint_rne(vals[k] / s32);
        if (q < qmin_f) q = qmin_f;
        if (q > qmax_f) q = qmax_f;
        out_q[k] = static_cast<int8_t>(static_cast<int>(q));
    }
    *out_scale = s16;
    return 0;
}
#else
inline bool cpu_supports_f16c() noexcept { return false; }
#endif

template <typename Fp16Ops>
inline int quantize_group_64(
    const float* vals,
    int qmin,
    int qmax,
    int8_t* out_q,
    uint16_t* out_scale
) noexcept {
    float mn = vals[0];
    float mx = vals[0];
    for (int k = 0; k < 64; ++k) {
        float v = vals[k];
        if (!std::isfinite(v)) {
            return 1; // non-finite
        }
        if (v < mn) mn = v;
        if (v > mx) mx = v;
    }

    if (mn == 0.0f && mx == 0.0f) {
        *out_scale = kFp16One;
        std::memset(out_q, 0, 64);
        return 0;
    }

    float a = mn / static_cast<float>(qmin);
    if (a < 0.0f) a = 0.0f;
    float b = std::fabs(mx / static_cast<float>(qmax));
    float scale32 = (a > b) ? a : b;
    uint16_t s16 = Fp16Ops::from_fp32(scale32);

    if ((s16 & 0x7FFFu) == 0) {
        const float qmin_f = static_cast<float>(qmin);
        const float qmax_f = static_cast<float>(qmax);
        for (int k = 0; k < 64; ++k) {
            float c = rint_rne(vals[k] / kFp16MinSubnormalF32);
            if (c < qmin_f) c = qmin_f;
            if (c > qmax_f) c = qmax_f;
            if (c * kFp16MinSubnormalF32 != vals[k]) {
                return 2; // non-representable underflowing scale
            }
            out_q[k] = static_cast<int8_t>(static_cast<int>(c));
        }
        *out_scale = kFp16MinSubnormal;
        return 0;
    }

    if ((s16 & 0x8000u) != 0 || (s16 & 0x7C00u) == 0x7C00u) {
        return 2;
    }

    const float s32 = Fp16Ops::to_fp32(s16);
    const float qmin_f = static_cast<float>(qmin);
    const float qmax_f = static_cast<float>(qmax);
    for (int k = 0; k < 64; ++k) {
        float q = rint_rne(vals[k] / s32);
        if (q < qmin_f) q = qmin_f;
        if (q > qmax_f) q = qmax_f;
        out_q[k] = static_cast<int8_t>(static_cast<int>(q));
    }
    *out_scale = s16;
    return 0;
}

template <SrcMode Mode, typename SrcT, typename Fp16Ops>
inline int process_one_group(
    const SrcT* src,
    int64_t g,
    int64_t channels,
    int64_t aligned_channels,
    int64_t inputs,
    int qmin,
    int qmax,
    int8_t* mantissa,
    uint16_t* scale,
    const std::atomic<int>& err
) noexcept {
    constexpr int64_t kTileC = 32;
    const int64_t col_base = g * 64;
    int8_t tile_q[kTileC][64];
    uint16_t tile_s[kTileC];
    float buf[64];

    for (int64_t c0 = 0; c0 < channels; c0 += kTileC) {
        if (err.load(std::memory_order_relaxed) != 0) {
            return 0;
        }
        const int64_t cn = (c0 + kTileC <= channels) ? kTileC : (channels - c0);
        for (int64_t dc = 0; dc < cn; ++dc) {
            const SrcT* row = src + (c0 + dc) * inputs + col_base;
            if constexpr (Mode == SrcMode::kFp16) {
                for (int k = 0; k < 64; ++k) {
                    buf[k] = Fp16Ops::to_fp32(row[k]);
                }
            } else if constexpr (Mode == SrcMode::kBf16) {
                for (int k = 0; k < 64; ++k) {
                    buf[k] = bf16_to_fp32(row[k]);
                }
            } else if constexpr (Mode == SrcMode::kFp32AsFp16) {
                for (int k = 0; k < 64; ++k) {
                    buf[k] = Fp16Ops::to_fp32(Fp16Ops::from_fp32(row[k]));
                }
            } else if constexpr (Mode == SrcMode::kBf16AsFp16) {
                for (int k = 0; k < 64; ++k) {
                    buf[k] = Fp16Ops::to_fp32(Fp16Ops::from_fp32(bf16_to_fp32(row[k])));
                }
            } else {
                std::memcpy(buf, row, 64 * sizeof(float));
            }
            int rc = quantize_group_64<Fp16Ops>(buf, qmin, qmax, tile_q[dc], &tile_s[dc]);
            if (rc != 0) {
                return rc;
            }
        }
        uint16_t* s_dst = scale + g * aligned_channels + c0;
        std::memcpy(s_dst, tile_s, static_cast<size_t>(cn) * sizeof(uint16_t));
        int8_t* m_group_base = mantissa + (g * 64) * aligned_channels + c0;
        for (int k = 0; k < 64; ++k) {
            int8_t* m_dst = m_group_base + k * aligned_channels;
            for (int64_t dc = 0; dc < cn; ++dc) {
                m_dst[dc] = tile_q[dc][k];
            }
        }
    }

    if (aligned_channels > channels && err.load(std::memory_order_relaxed) == 0) {
        const int64_t pad = aligned_channels - channels;
        uint16_t* s_pad = scale + g * aligned_channels + channels;
        for (int64_t dc = 0; dc < pad; ++dc) {
            s_pad[dc] = kFp16One;
        }
        int8_t* m_group_base = mantissa + (g * 64) * aligned_channels + channels;
        for (int k = 0; k < 64; ++k) {
            std::memset(m_group_base + k * aligned_channels, 0, static_cast<size_t>(pad));
        }
    }
    return 0;
}

#if TIINY_HAS_RUNTIME_F16C
template <SrcMode Mode, typename SrcT>
__attribute__((target("f16c"), noinline)) int process_one_group_f16c(
    const SrcT* src,
    int64_t g,
    int64_t channels,
    int64_t aligned_channels,
    int64_t inputs,
    int qmin,
    int qmax,
    int8_t* mantissa,
    uint16_t* scale,
    const std::atomic<int>& err
) noexcept {
    constexpr int64_t kTileC = 32;
    const int64_t col_base = g * 64;
    int8_t tile_q[kTileC][64];
    uint16_t tile_s[kTileC];
    float buf[64];

    for (int64_t c0 = 0; c0 < channels; c0 += kTileC) {
        if (err.load(std::memory_order_relaxed) != 0) {
            return 0;
        }
        const int64_t cn = (c0 + kTileC <= channels) ? kTileC : (channels - c0);
        for (int64_t dc = 0; dc < cn; ++dc) {
            const SrcT* row = src + (c0 + dc) * inputs + col_base;
            if constexpr (Mode == SrcMode::kFp16) {
                for (int k = 0; k < 64; ++k) {
                    buf[k] = F16cFp16Ops::to_fp32(row[k]);
                }
            } else if constexpr (Mode == SrcMode::kBf16) {
                for (int k = 0; k < 64; ++k) {
                    buf[k] = bf16_to_fp32(row[k]);
                }
            } else if constexpr (Mode == SrcMode::kFp32AsFp16) {
                for (int k = 0; k < 64; ++k) {
                    buf[k] = F16cFp16Ops::to_fp32(F16cFp16Ops::from_fp32(row[k]));
                }
            } else if constexpr (Mode == SrcMode::kBf16AsFp16) {
                for (int k = 0; k < 64; ++k) {
                    buf[k] = F16cFp16Ops::to_fp32(F16cFp16Ops::from_fp32(bf16_to_fp32(row[k])));
                }
            } else {
                std::memcpy(buf, row, 64 * sizeof(float));
            }
            int rc = quantize_group_64_f16c(buf, qmin, qmax, tile_q[dc], &tile_s[dc]);
            if (rc != 0) {
                return rc;
            }
        }
        uint16_t* s_dst = scale + g * aligned_channels + c0;
        std::memcpy(s_dst, tile_s, static_cast<size_t>(cn) * sizeof(uint16_t));
        int8_t* m_group_base = mantissa + (g * 64) * aligned_channels + c0;
        for (int k = 0; k < 64; ++k) {
            int8_t* m_dst = m_group_base + k * aligned_channels;
            for (int64_t dc = 0; dc < cn; ++dc) {
                m_dst[dc] = tile_q[dc][k];
            }
        }
    }

    if (aligned_channels > channels && err.load(std::memory_order_relaxed) == 0) {
        const int64_t pad = aligned_channels - channels;
        uint16_t* s_pad = scale + g * aligned_channels + channels;
        for (int64_t dc = 0; dc < pad; ++dc) {
            s_pad[dc] = kFp16One;
        }
        int8_t* m_group_base = mantissa + (g * 64) * aligned_channels + channels;
        for (int k = 0; k < 64; ++k) {
            std::memset(m_group_base + k * aligned_channels, 0, static_cast<size_t>(pad));
        }
    }
    return 0;
}
#endif

template <SrcMode Mode, typename SrcT>
int quantize_linear_impl(
    const SrcT* src,
    int64_t channels,
    int64_t aligned_channels,
    int64_t inputs,
    int bits,
    int8_t* mantissa,
    uint16_t* scale,
    int num_threads
) noexcept {
    const int64_t groups = inputs / 64;
    const int qmin = -(1 << (bits - 1));
    const int qmax = (1 << (bits - 1)) - 1;
    const bool use_f16c = cpu_supports_f16c();
    std::atomic<int> err{0};

#if defined(_OPENMP)
    const bool use_omp = (num_threads != 1) && (groups >= 2);
#pragma omp parallel for schedule(static) num_threads(num_threads > 0 ? num_threads : omp_get_max_threads()) if (use_omp)
#endif
    for (int64_t g = 0; g < groups; ++g) {
        if (err.load(std::memory_order_relaxed) != 0) {
            continue;
        }
        int rc = 0;
#if TIINY_HAS_RUNTIME_F16C
        if (use_f16c) {
            rc = process_one_group_f16c<Mode, SrcT>(
                src, g, channels, aligned_channels, inputs, qmin, qmax, mantissa, scale, err);
        } else {
            rc = process_one_group<Mode, SrcT, ScalarFp16Ops>(
                src, g, channels, aligned_channels, inputs, qmin, qmax, mantissa, scale, err);
        }
#else
        (void)use_f16c;
        rc = process_one_group<Mode, SrcT, ScalarFp16Ops>(
            src, g, channels, aligned_channels, inputs, qmin, qmax, mantissa, scale, err);
#endif
        if (rc != 0) {
            int expected = 0;
            err.compare_exchange_strong(expected, rc, std::memory_order_relaxed);
        }
    }

    return err.load(std::memory_order_relaxed);
}

static PyModuleDef kSsfpNativeModule = {
    PyModuleDef_HEAD_INIT,
    "_ssfp_native",
    "Fused C++ / OpenMP SSFP linear quantizer native library.",
    -1,
    nullptr,
};

} // namespace

extern "C" {

TIINY_EXPORT int ssfp_quantize_has_f16c(void) {
    return cpu_supports_f16c() ? 1 : 0;
}

TIINY_EXPORT int ssfp_quantize_linear_f32(
    const float* src,
    int64_t channels,
    int64_t aligned_channels,
    int64_t inputs,
    int bits,
    int8_t* mantissa,
    uint16_t* scale,
    int num_threads
) {
    return quantize_linear_impl<SrcMode::kFp32, float>(
        src, channels, aligned_channels, inputs, bits, mantissa, scale, num_threads);
}

TIINY_EXPORT int ssfp_quantize_linear_f16(
    const uint16_t* src,
    int64_t channels,
    int64_t aligned_channels,
    int64_t inputs,
    int bits,
    int8_t* mantissa,
    uint16_t* scale,
    int num_threads
) {
    return quantize_linear_impl<SrcMode::kFp16, uint16_t>(
        src, channels, aligned_channels, inputs, bits, mantissa, scale, num_threads);
}

TIINY_EXPORT int ssfp_quantize_linear_bf16(
    const uint16_t* src,
    int64_t channels,
    int64_t aligned_channels,
    int64_t inputs,
    int bits,
    int8_t* mantissa,
    uint16_t* scale,
    int num_threads
) {
    return quantize_linear_impl<SrcMode::kBf16, uint16_t>(
        src, channels, aligned_channels, inputs, bits, mantissa, scale, num_threads);
}

TIINY_EXPORT int ssfp_quantize_linear_f32_as_f16(
    const float* src,
    int64_t channels,
    int64_t aligned_channels,
    int64_t inputs,
    int bits,
    int8_t* mantissa,
    uint16_t* scale,
    int num_threads
) {
    return quantize_linear_impl<SrcMode::kFp32AsFp16, float>(
        src, channels, aligned_channels, inputs, bits, mantissa, scale, num_threads);
}

TIINY_EXPORT int ssfp_quantize_linear_bf16_as_f16(
    const uint16_t* src,
    int64_t channels,
    int64_t aligned_channels,
    int64_t inputs,
    int bits,
    int8_t* mantissa,
    uint16_t* scale,
    int num_threads
) {
    return quantize_linear_impl<SrcMode::kBf16AsFp16, uint16_t>(
        src, channels, aligned_channels, inputs, bits, mantissa, scale, num_threads);
}

PyMODINIT_FUNC PyInit__ssfp_native(void) {
    return PyModule_Create(&kSsfpNativeModule);
}

} // extern "C"
