#include "direct/odirect_reader.hpp"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <sys/stat.h>

namespace od = tiiny::xh2::odirect;

namespace {

struct Entry {
    uint64_t file_offset;
    size_t size;
};

int failures = 0;

#define CHECK(cond)                                                                                                    \
    do {                                                                                                               \
        if (!(cond)) {                                                                                                 \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                                       \
            ++failures;                                                                                                \
        }                                                                                                              \
    } while (0)

std::vector<uint8_t> make_file(const std::string &path, size_t size) {
    std::mt19937 rng(1234);
    std::vector<uint8_t> data(size);
    for (auto &b : data) {
        b = static_cast<uint8_t>(rng());
    }
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char *>(data.data()), static_cast<std::streamsize>(size));
    return data;
}

// Mirrors install(): plan windows, read each via O_DIRECT, slice by pointer offset,
// and compare to the buffered (mmap) view of the same entries.
void run_case(const char *name, const std::string &path, const std::vector<uint8_t> &truth, std::vector<Entry> entries,
              uint64_t max_window, size_t expect_min_windows) {
    std::sort(entries.begin(), entries.end(), [](auto &a, auto &b) { return a.file_offset < b.file_offset; });
    auto file = od::DirectFile::open(path);
    if (!file) {
        std::printf("SKIP %s: O_DIRECT unavailable on this filesystem\n", name);
        return;
    }
    std::vector<od::Window> windows;
    std::string err;
    CHECK((od::plan_windows<Entry>(entries, truth.size(), max_window, windows, err)));
    CHECK(windows.size() >= expect_min_windows);

    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    CHECK(fd >= 0);
    void *map = ::mmap(nullptr, truth.size(), PROT_READ, MAP_PRIVATE, fd, 0);
    CHECK(map != MAP_FAILED);
    const auto *mapped = static_cast<const uint8_t *>(map);

    od::AlignedBuffer buf;
    size_t checked = 0;
    for (const auto &w : windows) {
        CHECK(w.start % od::BLOCK == 0 && w.end % od::BLOCK == 0);
        CHECK(buf.reserve(static_cast<size_t>(w.end - w.start)));
        CHECK(reinterpret_cast<uintptr_t>(buf.data()) % od::BLOCK == 0);
        uint64_t req = 0;
        for (size_t i = w.first; i < w.last; ++i) {
            req = std::max<uint64_t>(req, entries[i].file_offset + entries[i].size);
        }
        CHECK(file->read(buf.data(), w.start, w.end, req));
        for (size_t i = w.first; i < w.last; ++i) {
            const uint8_t *p = buf.data() + (entries[i].file_offset - w.start);
            CHECK(std::memcmp(p, truth.data() + entries[i].file_offset, entries[i].size) == 0);
            CHECK(std::memcmp(p, mapped + entries[i].file_offset, entries[i].size) == 0);
            ++checked;
        }
    }
    CHECK(checked == entries.size());
    ::munmap(map, truth.size());
    ::close(fd);
    std::printf("ok   %s: %zu entries, %zu windows\n", name, entries.size(), windows.size());
}

int fake_open_einval(const char *, int, ...) {
    errno = EINVAL;
    return -1;
}

int fake_open_eopnotsupp(const char *, int, ...) {
    errno = EOPNOTSUPP;
    return -1;
}

} // namespace

int main() {
    const char *dir = std::getenv("TIINY_TEST_DIR");
    const std::string path = std::string(dir ? dir : "/tmp") + "/odirect_reader_test.bin";
    const size_t file_size = 5 * 1024 * 1024 + 123; // deliberately not block aligned
    const auto truth = make_file(path, file_size);

    // Unaligned offsets, tiny norms/scales, boundary sizes, aliasing, tail at EOF.
    std::vector<Entry> mixed = {
        {0, 1},        {1, 64},        {65, 4095},      {4160, 4096},     {8256, 4097},   {12353, 3},
        {12356, 128},  {12356, 128},   {12400, 16},     {100000, 5},      {1000003, 8192}, {2000001, 1},
        {file_size - 7, 7},
    };
    run_case("single window", path, truth, mixed, 1ULL << 30, 1);
    run_case("multi window", path, truth, mixed, 16384, 3);
    run_case("one window per block", path, truth, mixed, od::BLOCK, 1);

    // Oversized single weight larger than max_window gets its own window.
    run_case("oversized weight", path, truth, {{10, 1 << 20}, {(1 << 20) + 100, 40}}, 65536, 2);

    // Many small weights, random layout.
    std::mt19937 rng(7);
    std::vector<Entry> many;
    uint64_t off = 3;
    while (off + 2048 < file_size) {
        const size_t sz = 1 + rng() % 2000;
        many.push_back({off, sz});
        off += sz + rng() % 50;
    }
    run_case("many small", path, truth, many, 1 << 20, 2);

    // Bounds validation.
    {
        std::vector<od::Window> w;
        std::string err;
        std::vector<Entry> oob = {{file_size - 4, 5}};
        CHECK(!(od::plan_windows<Entry>(oob, file_size, 1 << 20, w, err)));
        std::vector<Entry> huge = {{10, ~size_t{0}}};
        CHECK(!(od::plan_windows<Entry>(huge, file_size, 1 << 20, w, err)));
        std::vector<Entry> past = {{file_size + 1, 0}};
        CHECK(!(od::plan_windows<Entry>(past, file_size, 1 << 20, w, err)));
    }

    // Fallback signalling.
    CHECK(!od::DirectFile::open(path, fake_open_einval).has_value());
    CHECK(!od::DirectFile::open(path, fake_open_eopnotsupp).has_value());
    CHECK(!od::DirectFile::open("/nonexistent/odirect_test").has_value());

    std::remove(path.c_str());
    if (failures) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::puts("ALL PASSED");
    return 0;
}
