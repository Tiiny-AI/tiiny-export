#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

namespace tiiny::xh2 {
struct WeightEntry {
    uint64_t hash;
    uint64_t file_offset;
    size_t size;
    std::string name;
};

// Metadata only: payload reads and device residency belong to the loader/scope.
class WeightPackage {
private:
    std::filesystem::path manifest_path_;
    std::filesystem::path binary_path_;
    std::unordered_map<uint64_t, WeightEntry> weights_;
    std::unordered_map<std::string, std::vector<uint64_t>> graphs_;

public:
    explicit WeightPackage(const std::filesystem::path &manifest_path);

    const std::filesystem::path &manifest_path() const noexcept {
        return manifest_path_;
    }

    const std::filesystem::path &binary_path() const noexcept {
        return binary_path_;
    }

    const std::unordered_map<uint64_t, WeightEntry> &all_weights() const noexcept {
        return weights_;
    }

    std::vector<WeightEntry> graph_weights(const std::filesystem::path &graph_path) const;
};
} // namespace tiiny::xh2
