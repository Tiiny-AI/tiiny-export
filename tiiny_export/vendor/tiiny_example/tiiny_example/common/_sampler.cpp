// Fast native CPU sampler extension for tiiny_example (C++17, CPython C API).
// Operates directly on contiguous FP16 or FP32 logit buffers without full-vocab copies.

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {

static inline float f16_to_f32(uint16_t h) {
#if defined(__aarch64__)
    __fp16 v;
    std::memcpy(&v, &h, sizeof(v));
    return static_cast<float>(v);
#else
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

// Fast exp(x) for x <= 0 (~4e-5 max relative error on [-20, 0]); only used for coarse bucketing.
static inline float fast_exp_neg(float x) {
    if (x < -20.0f) return 0.0f;
    constexpr float INV_LN2 = 1.4426950408889634f;
    constexpr float LN2 = 0.6931471805599453f;
    float kf = std::floor(x * INV_LN2 + 0.5f);
    int k = static_cast<int>(kf);
    float r = x - kf * LN2;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * 0.041666668f)));
    uint32_t bits = static_cast<uint32_t>(k + 127) << 23;
    float pow2k;
    std::memcpy(&pow2k, &bits, sizeof(float));
    return p * pow2k;
}

static inline float apply_penalties(float v, int32_t count, float rep, float pres, float freq) {
    if (rep != 1.0f) {
        v = (v < 0.0f) ? (v * rep) : (v / rep);
    }
    if (pres != 0.0f) {
        v -= pres;
    }
    if (freq != 0.0f) {
        v -= freq * static_cast<float>(count);
    }
    return v;
}

struct Cand {
    float val;
    int32_t id;
};

struct MinHeapCmp {
    bool operator()(const Cand& a, const Cand& b) const { return a.val > b.val; }
};

struct SamplerCtx {
    uint64_t rng_state;
    std::vector<uint64_t> seen_bits;
    std::vector<int32_t> seen_counts;
    std::vector<Cand> cands;

    explicit SamplerCtx(uint64_t seed) : rng_state(seed ? seed : 0x9e3779b97f4a7c15ULL) {}

    void reseed(uint64_t seed) { rng_state = seed ? seed : 0x9e3779b97f4a7c15ULL; }

    // splitmix64 -> uniform float in [0, 1)
    float uniform01() {
        uint64_t z = (rng_state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        z = z ^ (z >> 31);
        return static_cast<float>(z >> 40) * (1.0f / 16777216.0f);
    }

    void mark_seen(const int32_t* ids, const int32_t* counts, int32_t n, int32_t vocab, bool need_counts) {
        size_t words = (static_cast<size_t>(vocab) + 63) >> 6;
        if (seen_bits.size() < words) seen_bits.assign(words, 0ULL);
        if (need_counts && seen_counts.size() < static_cast<size_t>(vocab)) {
            seen_counts.assign(static_cast<size_t>(vocab), 0);
        }
        for (int32_t i = 0; i < n; ++i) {
            uint32_t id = static_cast<uint32_t>(ids[i]);
            if (id < static_cast<uint32_t>(vocab)) {
                seen_bits[id >> 6] |= (1ULL << (id & 63));
                if (need_counts) {
                    seen_counts[id] = (counts != nullptr) ? counts[i] : 1;
                }
            }
        }
    }

    void clear_seen(const int32_t* ids, int32_t n, int32_t vocab, bool need_counts) {
        for (int32_t i = 0; i < n; ++i) {
            uint32_t id = static_cast<uint32_t>(ids[i]);
            if (id < static_cast<uint32_t>(vocab)) {
                seen_bits[id >> 6] = 0ULL;
                if (need_counts) seen_counts[id] = 0;
            }
        }
    }
};

template <typename LoadFn>
int32_t sample_impl(
    SamplerCtx& ctx,
    LoadFn load,
    int32_t vocab,
    bool has_pen,
    float rep_pen,
    float pres_pen,
    float freq_pen,
    float temp,
    int32_t top_k,
    float top_p,
    float min_p
) {
    const uint64_t* bits = has_pen ? ctx.seen_bits.data() : nullptr;
    const int32_t* counts = (has_pen && freq_pen != 0.0f) ? ctx.seen_counts.data() : nullptr;

    auto get_logit = [&](int32_t i) -> float {
        float v = load(i);
        if (has_pen && ((bits[i >> 6] >> (i & 63)) & 1ULL)) {
            v = apply_penalties(v, counts ? counts[i] : 1, rep_pen, pres_pen, freq_pen);
        }
        return v;
    };

    // 1. Greedy fast path
    if (temp <= 0.0f) {
        float best_v = -std::numeric_limits<float>::infinity();
        int32_t best_id = 0;
        for (int32_t blk = 0; blk < vocab; blk += 64) {
            int32_t end = std::min(blk + 64, vocab);
            uint64_t mask = has_pen ? bits[blk >> 6] : 0ULL;
            if (mask == 0ULL) {
                for (int32_t i = blk; i < end; ++i) {
                    float v = load(i);
                    if (v > best_v) {
                        best_v = v;
                        best_id = i;
                    }
                }
            } else {
                for (int32_t i = blk; i < end; ++i) {
                    float v = load(i);
                    if ((mask >> (i & 63)) & 1ULL) {
                        v = apply_penalties(v, counts ? counts[i] : 1, rep_pen, pres_pen, freq_pen);
                    }
                    if (v > best_v) {
                        best_v = v;
                        best_id = i;
                    }
                }
            }
        }
        return best_id;
    }

    const float inv_temp = 1.0f / temp;
    auto& cands = ctx.cands;
    cands.clear();
    double tail_exp = 0.0;

    // 2. top_k > 0: single-pass min-heap of size top_k
    if (top_k > 0 && top_k < vocab) {
        cands.reserve(static_cast<size_t>(top_k));
        int32_t i = 0;
        for (; i < top_k; ++i) cands.push_back({get_logit(i), i});
        std::make_heap(cands.begin(), cands.end(), MinHeapCmp{});
        float thresh = cands.front().val;

        for (int32_t blk = i; blk < vocab;) {
            int32_t end = std::min((blk + 64) & ~63, vocab);
            uint64_t mask = has_pen ? bits[blk >> 6] : 0ULL;
            if (mask == 0ULL) {
                for (int32_t j = blk; j < end; ++j) {
                    float v = load(j);
                    if (v > thresh) {
                        std::pop_heap(cands.begin(), cands.end(), MinHeapCmp{});
                        cands.back() = {v, j};
                        std::push_heap(cands.begin(), cands.end(), MinHeapCmp{});
                        thresh = cands.front().val;
                    }
                }
            } else {
                for (int32_t j = blk; j < end; ++j) {
                    float v = load(j);
                    if ((mask >> (j & 63)) & 1ULL) {
                        v = apply_penalties(v, counts ? counts[j] : 1, rep_pen, pres_pen, freq_pen);
                    }
                    if (v > thresh) {
                        std::pop_heap(cands.begin(), cands.end(), MinHeapCmp{});
                        cands.back() = {v, j};
                        std::push_heap(cands.begin(), cands.end(), MinHeapCmp{});
                        thresh = cands.front().val;
                    }
                }
            }
            blk = end;
        }
    } else if (min_p > 0.0f || top_p < 1.0f) {
        // 3. top_k == 0 with min_p and/or top_p: find max_v, then prune via min_p and/or 256-bin histogram
        float max_v = -std::numeric_limits<float>::infinity();
        int32_t max_id = 0;
        for (int32_t blk = 0; blk < vocab; blk += 64) {
            int32_t end = std::min(blk + 64, vocab);
            uint64_t mask = has_pen ? bits[blk >> 6] : 0ULL;
            if (mask == 0ULL) {
                for (int32_t i = blk; i < end; ++i) {
                    float v = load(i);
                    if (v > max_v) {
                        max_v = v;
                        max_id = i;
                    }
                }
            } else {
                for (int32_t i = blk; i < end; ++i) {
                    float v = load(i);
                    if ((mask >> (i & 63)) & 1ULL) {
                        v = apply_penalties(v, counts ? counts[i] : 1, rep_pen, pres_pen, freq_pen);
                    }
                    if (v > max_v) {
                        max_v = v;
                        max_id = i;
                    }
                }
            }
        }

        float logit_cut = -std::numeric_limits<float>::infinity();
        if (min_p > 0.0f) {
            // p_i >= min_p * p_max  <=>  (v_i - max_v) / temp >= ln(min_p)
            logit_cut = max_v + temp * std::log(min_p);
        }

        if (top_p < 1.0f && min_p <= 0.0f) {
            // Pure top_p without min_p: 256-bin histogram to avoid sorting the entire vocabulary.
            constexpr int NBINS = 256;
            constexpr float RANGE = 20.0f;
            constexpr float SCALE = static_cast<float>(NBINS - 1) / RANGE;
            double bin_sum[NBINS] = {};
            double total_exp = 0.0;

            for (int32_t blk = 0; blk < vocab; blk += 64) {
                int32_t end = std::min(blk + 64, vocab);
                uint64_t mask = has_pen ? bits[blk >> 6] : 0ULL;
                if (mask == 0ULL) {
                    for (int32_t i = blk; i < end; ++i) {
                        float s = (load(i) - max_v) * inv_temp;
                        if (s >= -RANGE) {
                            float e = fast_exp_neg(s);
                            int b = static_cast<int>((s + RANGE) * SCALE);
                            if (b < 0) b = 0;
                            else if (b >= NBINS) b = NBINS - 1;
                            bin_sum[b] += e;
                            total_exp += e;
                        }
                    }
                } else {
                    for (int32_t i = blk; i < end; ++i) {
                        float v = load(i);
                        if ((mask >> (i & 63)) & 1ULL) {
                            v = apply_penalties(v, counts ? counts[i] : 1, rep_pen, pres_pen, freq_pen);
                        }
                        float s = (v - max_v) * inv_temp;
                        if (s >= -RANGE) {
                            float e = fast_exp_neg(s);
                            int b = static_cast<int>((s + RANGE) * SCALE);
                            if (b < 0) b = 0;
                            else if (b >= NBINS) b = NBINS - 1;
                            bin_sum[b] += e;
                            total_exp += e;
                        }
                    }
                }
            }

            double target = total_exp * static_cast<double>(top_p);
            double cum = 0.0;
            int b_cut = 0;
            for (int b = NBINS - 1; b >= 0; --b) {
                cum += bin_sum[b];
                if (cum >= target) {
                    b_cut = std::max(0, b - 1);  // Keep one extra bin for fast_exp_neg rounding margin.
                    break;
                }
            }
            if (cum >= target) {
                float hist_cut = max_v + ((static_cast<float>(b_cut) / SCALE) - RANGE) * temp;
                if (hist_cut > logit_cut) {
                    logit_cut = hist_cut;
                    // Estimate tail mass below logit_cut so top_p uses full-vocab normalization.
                    for (int b = 0; b < b_cut; ++b) tail_exp += bin_sum[b];
                }
            }
        }

        for (int32_t blk = 0; blk < vocab; blk += 64) {
            int32_t end = std::min(blk + 64, vocab);
            uint64_t mask = has_pen ? bits[blk >> 6] : 0ULL;
            if (mask == 0ULL) {
                for (int32_t i = blk; i < end; ++i) {
                    float v = load(i);
                    if (v >= logit_cut) cands.push_back({v, i});
                }
            } else {
                for (int32_t i = blk; i < end; ++i) {
                    float v = load(i);
                    if ((mask >> (i & 63)) & 1ULL) {
                        v = apply_penalties(v, counts ? counts[i] : 1, rep_pen, pres_pen, freq_pen);
                    }
                    if (v >= logit_cut) cands.push_back({v, i});
                }
            }
        }
        if (cands.empty()) cands.push_back({max_v, max_id});
    } else {
        // 4. Pure temperature sampling (top_k == 0, top_p >= 1.0, min_p == 0.0)
        float max_v = -std::numeric_limits<float>::infinity();
        for (int32_t i = 0; i < vocab; ++i) {
            float v = get_logit(i);
            if (v > max_v) max_v = v;
        }
        double total = 0.0;
        for (int32_t i = 0; i < vocab; ++i) {
            total += std::exp((get_logit(i) - max_v) * inv_temp);
        }
        double r = static_cast<double>(ctx.uniform01()) * total;
        double acc = 0.0;
        for (int32_t i = 0; i < vocab; ++i) {
            acc += std::exp((get_logit(i) - max_v) * inv_temp);
            if (acc >= r) return i;
        }
        return vocab - 1;
    }

    // 5. Apply min_p (when top_k path was taken) and exact softmax + top_p + multinomial on candidates
    float max_v = cands[0].val;
    for (const auto& c : cands) {
        if (c.val > max_v) max_v = c.val;
    }

    if (min_p > 0.0f && top_k > 0 && top_k < vocab) {
        float min_cut = max_v + temp * std::log(min_p);
        auto it = std::remove_if(cands.begin(), cands.end(), [min_cut](const Cand& c) {
            return c.val < min_cut;
        });
        if (it != cands.begin()) cands.erase(it, cands.end());
    }

    if (top_p < 1.0f) {
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            return a.val > b.val;
        });
        max_v = cands[0].val;
    }

    double sum = 0.0;
    for (auto& c : cands) {
        c.val = std::exp((c.val - max_v) * inv_temp);
        sum += c.val;
    }

    size_t keep = cands.size();
    if (top_p < 1.0f) {
        double target = (sum + tail_exp) * static_cast<double>(top_p);
        double cum = 0.0;
        keep = 0;
        for (size_t i = 0; i < cands.size(); ++i) {
            cum += cands[i].val;
            keep = i + 1;
            if (cum >= target) break;
        }
        sum = cum;
    }

    double r = static_cast<double>(ctx.uniform01()) * sum;
    double acc = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        acc += cands[i].val;
        if (acc >= r) return cands[i].id;
    }
    return cands[keep - 1].id;
}

constexpr const char* kCapsuleName = "tiiny_example.common._sampler.SamplerCtx";

void destroy_capsule(PyObject* capsule) {
    auto* ctx = static_cast<SamplerCtx*>(PyCapsule_GetPointer(capsule, kCapsuleName));
    delete ctx;
}

PyObject* py_create(PyObject*, PyObject* args) {
    unsigned long long seed = 0;
    if (!PyArg_ParseTuple(args, "K", &seed)) return nullptr;
    auto* ctx = new SamplerCtx(static_cast<uint64_t>(seed));
    PyObject* cap = PyCapsule_New(ctx, kCapsuleName, destroy_capsule);
    if (cap == nullptr) delete ctx;
    return cap;
}

PyObject* py_reseed(PyObject*, PyObject* args) {
    PyObject* cap = nullptr;
    unsigned long long seed = 0;
    if (!PyArg_ParseTuple(args, "OK", &cap, &seed)) return nullptr;
    auto* ctx = static_cast<SamplerCtx*>(PyCapsule_GetPointer(cap, kCapsuleName));
    if (ctx == nullptr) return nullptr;
    ctx->reseed(static_cast<uint64_t>(seed));
    Py_RETURN_NONE;
}

PyObject* py_sample(PyObject*, PyObject* args) {
    PyObject* cap = nullptr;
    unsigned long long logits_addr = 0;
    int vocab_size = 0;
    int is_fp16 = 0;
    unsigned long long seen_ids_addr = 0;
    unsigned long long seen_counts_addr = 0;
    int num_seen = 0;
    float temperature = 0.0f;
    int top_k = 0;
    float top_p = 1.0f;
    float min_p = 0.0f;
    float repetition_penalty = 1.0f;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;

    if (!PyArg_ParseTuple(
            args,
            "OKiiKKififffff",
            &cap,
            &logits_addr,
            &vocab_size,
            &is_fp16,
            &seen_ids_addr,
            &seen_counts_addr,
            &num_seen,
            &temperature,
            &top_k,
            &top_p,
            &min_p,
            &repetition_penalty,
            &presence_penalty,
            &frequency_penalty
        )) {
        return nullptr;
    }

    auto* ctx = static_cast<SamplerCtx*>(PyCapsule_GetPointer(cap, kCapsuleName));
    if (ctx == nullptr) return nullptr;
    if (vocab_size <= 0 || logits_addr == 0) {
        PyErr_SetString(PyExc_ValueError, "logits buffer must be non-empty");
        return nullptr;
    }

    const void* logits = reinterpret_cast<const void*>(static_cast<uintptr_t>(logits_addr));
    const auto* seen_ids = reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(seen_ids_addr));
    const auto* seen_counts = reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(seen_counts_addr));

    bool has_pen = (seen_ids != nullptr && num_seen > 0) &&
                   (repetition_penalty != 1.0f || presence_penalty != 0.0f || frequency_penalty != 0.0f);
    bool need_counts = has_pen && (frequency_penalty != 0.0f);
    if (has_pen) ctx->mark_seen(seen_ids, seen_counts, num_seen, vocab_size, need_counts);

    int32_t tok;
    if (is_fp16) {
        const auto* ptr = static_cast<const uint16_t*>(logits);
        tok = sample_impl(
            *ctx,
            [ptr](int32_t i) { return f16_to_f32(ptr[i]); },
            vocab_size,
            has_pen,
            repetition_penalty,
            presence_penalty,
            frequency_penalty,
            temperature,
            top_k,
            top_p,
            min_p
        );
    } else {
        const auto* ptr = static_cast<const float*>(logits);
        tok = sample_impl(
            *ctx,
            [ptr](int32_t i) { return ptr[i]; },
            vocab_size,
            has_pen,
            repetition_penalty,
            presence_penalty,
            frequency_penalty,
            temperature,
            top_k,
            top_p,
            min_p
        );
    }

    if (has_pen) ctx->clear_seen(seen_ids, num_seen, vocab_size, need_counts);
    return PyLong_FromLong(tok);
}

PyMethodDef kMethods[] = {
    {"create", py_create, METH_VARARGS, "Create native sampler state."},
    {"reseed", py_reseed, METH_VARARGS, "Reseed native sampler RNG state."},
    {"sample", py_sample, METH_VARARGS, "Sample one token from a contiguous FP16 or FP32 logits buffer."},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef kModule = {
    PyModuleDef_HEAD_INIT,
    "_sampler",
    "Fast native CPU token sampler.",
    -1,
    kMethods,
};

}  // namespace

PyMODINIT_FUNC PyInit__sampler(void) {
    return PyModule_Create(&kModule);
}
