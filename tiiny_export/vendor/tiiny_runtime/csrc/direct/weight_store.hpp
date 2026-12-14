#pragma once

#include "device.hpp"
#include "error.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace tiiny::xh2 {

enum class WeightRetentionMode {
    Strong,
    Weak,
};

struct HostWeight {
    uint64_t hash;
    const void *data;
    size_t size_bytes;
};

class WeightStore {
private:
    struct WeightRecord {
        CorePhyAddr addr{};
        size_t size_bytes = 0;
        std::weak_ptr<DeviceBuffer> weak_arena;
        std::shared_ptr<DeviceBuffer> strong_arena;

        std::shared_ptr<DeviceBuffer> arena() const noexcept {
            return strong_arena ? strong_arena : weak_arena.lock();
        }
    };

    mutable std::mutex mutex_;
    std::shared_ptr<Xh2aDevice> device_;
    WeightRetentionMode retention_mode_ = WeightRetentionMode::Strong;
    std::unordered_map<uint64_t, WeightRecord> weights_;
    std::vector<std::shared_ptr<DeviceBuffer>> strong_arenas_;

public:
    explicit WeightStore(std::shared_ptr<Xh2aDevice> device, WeightRetentionMode retention_mode = WeightRetentionMode::Strong);

    const std::shared_ptr<Xh2aDevice> &device() const noexcept {
        return device_;
    }

    WeightRetentionMode retention_mode() const noexcept {
        return retention_mode_;
    }

    bool contains(uint64_t hash) const noexcept;
    bool lookup(uint64_t hash, CorePhyAddr &out_addr, size_t &out_size, std::shared_ptr<DeviceBuffer> *out_arena = nullptr) const noexcept;

    // Collects all currently live weight hashes (pruning expired weak entries) and optionally
    // pins their underlying arenas into out_pins so concurrent callers cannot lose them mid-load.
    void pin_live_hashes(std::unordered_set<uint64_t> &out_live_hashes,
                         std::vector<std::shared_ptr<DeviceBuffer>> *out_pins = nullptr);

    // All sources must come from the same read slab. Publish the new arena only
    // after every upload succeeds.
    Xh2aError install_group(std::span<const HostWeight> weights, size_t alignment = 64,
                            std::vector<std::shared_ptr<DeviceBuffer>> *out_batch_pins = nullptr);

    void erase_hashes(std::span<const uint64_t> hashes) noexcept;
    void clear() noexcept;
    size_t installed_count() const noexcept;
    size_t total_device_bytes() const;
};

} // namespace tiiny::xh2
