#include "weight_package.hpp"

#include <algorithm>
#include <charconv>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <unordered_set>

namespace tiiny::xh2 {
namespace {
uint64_t read_hash(const nlohmann::json &value) {
    const std::string text = value.get<std::string>();
    uint64_t hash          = 0;
    if (!text.starts_with("0x") || text.size() <= 2) {
        throw std::invalid_argument("external weight hash must be a hexadecimal string");
    }
    const auto result = std::from_chars(text.data() + 2, text.data() + text.size(), hash, 16);
    if (result.ec != std::errc{} || result.ptr != text.data() + text.size()) {
        throw std::invalid_argument("invalid external weight hash");
    }
    return hash;
}

uint64_t read_unsigned(const nlohmann::json &value) {
    if (!value.is_number_unsigned()) {
        throw std::invalid_argument("external weight metadata requires unsigned integers");
    }
    return value.get<uint64_t>();
}

std::string read_filename(const nlohmann::json &value) {
    const std::string name = value.get<std::string>();
    if (name.empty() || name == "." || name == ".." || name.find_first_of("/\\") != std::string::npos) {
        throw std::invalid_argument("external weight package requires local file names");
    }
    return name;
}
} // namespace

WeightPackage::WeightPackage(const std::filesystem::path &manifest_path)
    : manifest_path_(std::filesystem::weakly_canonical(manifest_path)) {
    const std::string label = manifest_path_.string();
    std::ifstream input(manifest_path_);
    if (!input) {
        throw std::runtime_error("cannot open external weight manifest");
    }
    const nlohmann::json manifest = nlohmann::json::parse(input);
    if (manifest.at("format_version") != 1) {
        throw std::invalid_argument("unsupported external weight package version");
    }
    binary_path_               = manifest_path_.parent_path() / read_filename(manifest.at("binary_file"));
    const uint64_t binary_size = read_unsigned(manifest.at("binary_size"));
    if (std::filesystem::file_size(binary_path_) != binary_size) {
        throw std::invalid_argument("external weight binary size does not match its manifest");
    }
    if (!manifest.at("weights").is_array() || !manifest.at("graphs").is_array()) {
        throw std::invalid_argument("external weight package requires weight and graph arrays");
    }
    for (const auto &weight : manifest.at("weights")) {
        const uint64_t hash      = read_hash(weight.at("hash"));
        const uint64_t offset    = read_unsigned(weight.at("offset"));
        const uint64_t size      = read_unsigned(weight.at("size"));
        const uint64_t alignment = read_unsigned(weight.at("align"));
        if (size == 0 || size > std::numeric_limits<size_t>::max() || offset > binary_size || size > binary_size - offset ||
            alignment == 0 || (alignment & (alignment - 1)) != 0 || offset % alignment != 0) {
            throw std::invalid_argument("invalid external weight range or alignment");
        }
        if (!weights_.emplace(hash, WeightEntry{.hash = hash, .file_offset = offset, .size = size, .name = weight.at("hash").get<std::string>()}).second) {
            throw std::invalid_argument("duplicate external weight hash");
        }
    }
    for (const auto &graph : manifest.at("graphs")) {
        const std::string name = read_filename(graph.at("file"));
        std::vector<uint64_t> hashes;
        std::unordered_set<uint64_t> seen;
        if (!graph.at("sub_models").is_array()) {
            throw std::invalid_argument("external graph requires sub-model dependencies");
        }
        for (const auto &sub_model : graph.at("sub_models")) {
            if (!sub_model.at("weight_hashes").is_array()) {
                throw std::invalid_argument("external graph requires weight hash dependencies");
            }
            for (const auto &value : sub_model.at("weight_hashes")) {
                const uint64_t hash = read_hash(value);
                if (!weights_.contains(hash)) {
                    throw std::invalid_argument("external graph references a missing weight");
                }
                if (seen.insert(hash).second) {
                    hashes.push_back(hash);
                }
            }
        }
        if (!graphs_.emplace(name, std::move(hashes)).second) {
            throw std::invalid_argument("duplicate external graph file");
        }
    }
}

std::vector<WeightEntry> WeightPackage::graph_weights(const std::filesystem::path &graph_path) const {
    const auto path = std::filesystem::weakly_canonical(graph_path);
    if (path.parent_path() != manifest_path_.parent_path()) {
        throw std::invalid_argument("graph is outside its external weight package");
    }
    const auto found = graphs_.find(path.filename().string());
    if (found == graphs_.end()) {
        throw std::invalid_argument("graph is absent from its external weight manifest");
    }
    std::vector<WeightEntry> entries;
    entries.reserve(found->second.size());
    for (uint64_t hash : found->second) {
        entries.push_back(weights_.at(hash));
    }
    std::ranges::sort(entries, {}, &WeightEntry::file_offset);
    return entries;
}
} // namespace tiiny::xh2
