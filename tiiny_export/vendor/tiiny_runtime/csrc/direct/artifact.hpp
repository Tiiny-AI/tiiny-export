#pragma once

#include "device.hpp"
#include "error.hpp"
#include "layout.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace tiiny::xh2 {

inline constexpr uint64_t STRIPPED_WEIGHT_OFFSET_MARKER = 0xFFFFFFFFFFFFFFFFULL;

struct WeightRef {
    uint64_t hash        = 0;
    uint64_t file_offset = 0;
    size_t size_bytes    = 0;
    bool is_stripped     = false;
};

struct KernelSectionRef {
    std::string name;
    uint64_t content_hash = 0;
    std::vector<uint8_t> bytes;
    bool is_entry = false;
};

struct UploadedKernelSection {
    std::string name;
    std::shared_ptr<DeviceBuffer> buffer;
    bool is_entry = false;
};

// TCIM converts the HMM tile count to the driver's per-core count by dividing by four.
inline constexpr uint32_t HMM_TILE_COUNT = TILES_PER_CORE * 4U;

struct HmmArtifact {
    std::string model_name;
    std::string backend_name;
    std::string compatibility;
    uint64_t model_version = 0;
    uint32_t core_num      = 1;
    uint32_t tile_num      = HMM_TILE_COUNT;
    int64_t core_mask      = 0;
    bool is_pack_inout     = false;
    std::vector<LayoutDesc> inputs;
    std::vector<LayoutDesc> outputs;
    std::vector<size_t> workspace_sizes;
    std::vector<WeightRef> weights;
    std::vector<KernelSectionRef> kernel_sections;

    static Xh2aError parse_file(const std::filesystem::path &path, HmmArtifact &out_artifact);
    static Xh2aError parse_memory(std::span<const uint8_t> bytes, std::string_view label, HmmArtifact &out_artifact);

    size_t total_workspace_bytes() const noexcept;
    size_t total_input_bytes() const noexcept;
    size_t total_output_bytes() const noexcept;
};

class KernelCache {
private:
    struct CacheKey {
        int32_t device_id     = 0;
        uint64_t health_epoch = 0;
        uint64_t content_hash = 0;
        size_t size_bytes     = 0;
        std::string section_name;

        bool operator==(const CacheKey &other) const noexcept = default;
    };

    struct CacheKeyHash {
        size_t operator()(const CacheKey &key) const noexcept;
    };

    mutable std::mutex mutex_;
    std::unordered_map<CacheKey, std::weak_ptr<DeviceBuffer>, CacheKeyHash> entries_;

public:
    Xh2aError upload_or_reuse(const std::shared_ptr<Xh2aDevice> &device, const HmmArtifact &artifact,
                              std::vector<UploadedKernelSection> &out_sections);

    void clear_for_device(int32_t device_id) noexcept;
    void clear() noexcept;
    size_t size() const noexcept;
};

} // namespace tiiny::xh2
