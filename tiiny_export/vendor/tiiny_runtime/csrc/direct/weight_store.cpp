#include "weight_store.hpp"

#include <fmt/format.h>
#include <limits>
#include <utility>

namespace tiiny::xh2 {

namespace {

size_t align_up_size(size_t value, size_t alignment) noexcept {
    if (alignment <= 1) {
        return value;
    }
    const size_t remainder = value % alignment;
    return remainder == 0 ? value : value + (alignment - remainder);
}

void append_unique_pin(std::vector<std::shared_ptr<DeviceBuffer>> *out_pins, const std::shared_ptr<DeviceBuffer> &arena) {
    if (!out_pins || !arena) {
        return;
    }
    for (const std::shared_ptr<DeviceBuffer> &existing : *out_pins) {
        if (existing.get() == arena.get()) {
            return;
        }
    }
    out_pins->push_back(arena);
}

} // namespace

WeightStore::WeightStore(std::shared_ptr<Xh2aDevice> device, WeightRetentionMode retention_mode)
    : device_(std::move(device)), retention_mode_(retention_mode) {}

bool WeightStore::contains(uint64_t hash) const noexcept {
    const std::lock_guard<std::mutex> lock(mutex_);
    const auto found = weights_.find(hash);
    if (found == weights_.end()) {
        return false;
    }
    const std::shared_ptr<DeviceBuffer> arena = found->second.arena();
    return arena != nullptr && arena->valid();
}

bool WeightStore::lookup(uint64_t hash, CorePhyAddr &out_addr, size_t &out_size,
                         std::shared_ptr<DeviceBuffer> *out_arena) const noexcept {
    const std::lock_guard<std::mutex> lock(mutex_);
    const auto found = weights_.find(hash);
    if (found == weights_.end()) {
        return false;
    }
    std::shared_ptr<DeviceBuffer> arena = found->second.arena();
    if (!arena || !arena->valid()) {
        return false;
    }
    out_addr = found->second.addr;
    out_size = found->second.size_bytes;
    if (out_arena) {
        *out_arena = std::move(arena);
    }
    return true;
}

void WeightStore::pin_live_hashes(std::unordered_set<uint64_t> &out_live_hashes,
                                  std::vector<std::shared_ptr<DeviceBuffer>> *out_pins) {
    const std::lock_guard<std::mutex> lock(mutex_);
    for (auto it = weights_.begin(); it != weights_.end();) {
        std::shared_ptr<DeviceBuffer> arena = it->second.arena();
        if (!arena || !arena->valid()) {
            it = weights_.erase(it);
            continue;
        }
        out_live_hashes.insert(it->first);
        append_unique_pin(out_pins, arena);
        ++it;
    }
}

Xh2aError WeightStore::install_group(std::span<const HostWeight> weights, size_t alignment,
                                     std::vector<std::shared_ptr<DeviceBuffer>> *out_batch_pins) {
    struct PendingEntry {
        uint64_t hash        = 0;
        const void *host_ptr = nullptr;
        size_t size_bytes    = 0;
        size_t offset_bytes  = 0;
    };

    std::vector<PendingEntry> pending;
    pending.reserve(weights.size());
    std::unordered_map<uint64_t, size_t> seen_in_batch;
    size_t total_bytes = 0;

    {
        const std::lock_guard<std::mutex> lock(mutex_);
        for (size_t index = 0; index < weights.size(); ++index) {
            const auto &[hash, data, size] = weights[index];
            if (!data || size == 0) {
                return Xh2aError{
                    .category  = ErrorCategory::Load,
                    .reason    = ErrorReason::InvalidAllocation,
                    .device_id = device_->device_id(),
                    .operation = "weight_store.install_group",
                    .detail    = fmt::format("weight[{}] hash=0x{:x} has null host_ptr or zero size", index, hash),
                };
            }
            if (const auto existing = weights_.find(hash); existing != weights_.end()) {
                const std::shared_ptr<DeviceBuffer> live_arena = existing->second.arena();
                if (live_arena && live_arena->valid()) {
                    if (existing->second.size_bytes != size) {
                        return Xh2aError{
                            .category  = ErrorCategory::Load,
                            .reason    = ErrorReason::FormatInvalid,
                            .device_id = device_->device_id(),
                            .operation = "weight_store.install_group",
                            .detail    = fmt::format("weight hash=0x{:x} size conflict: installed={} new={}", hash,
                                                     existing->second.size_bytes, size),
                        };
                    }
                    append_unique_pin(out_batch_pins, live_arena);
                    continue;
                }
                weights_.erase(existing);
            }
            if (const auto dup = seen_in_batch.find(hash); dup != seen_in_batch.end()) {
                if (dup->second != size) {
                    return Xh2aError{
                        .category  = ErrorCategory::Load,
                        .reason    = ErrorReason::FormatInvalid,
                        .device_id = device_->device_id(),
                        .operation = "weight_store.install_group",
                        .detail    = fmt::format("duplicate weight hash=0x{:x} with conflicting sizes", hash),
                    };
                }
                continue;
            }
            seen_in_batch.emplace(hash, size);
            const size_t offset = align_up_size(total_bytes, alignment);
            if (offset < total_bytes || size > std::numeric_limits<size_t>::max() - offset) {
                return Xh2aError{
                    .category  = ErrorCategory::Load,
                    .reason    = ErrorReason::InvalidAllocation,
                    .device_id = device_->device_id(),
                    .operation = "weight_store.install_group",
                    .detail    = "aligned weight arena size overflow",
                };
            }
            pending.push_back(PendingEntry{
                .hash         = hash,
                .host_ptr     = data,
                .size_bytes   = size,
                .offset_bytes = offset,
            });
            total_bytes = offset + size;
        }
    }

    if (pending.empty()) {
        return {};
    }

    auto arena                = std::make_shared<DeviceBuffer>();
    const Xh2aError alloc_err = device_->allocate(MemoryPool::Ddr, total_bytes, *arena);
    if (!alloc_err.ok()) {
        return alloc_err;
    }

    // A loader batch comes from one read slab. Never DMA across gaps or alignment padding.
    for (size_t first = 0; first < pending.size();) {
        const PendingEntry &entry = pending[first];
        size_t bytes              = entry.size_bytes;
        size_t next               = first + 1;
        while (next < pending.size() && pending[next].offset_bytes == entry.offset_bytes + bytes &&
               reinterpret_cast<uintptr_t>(pending[next].host_ptr) == reinterpret_cast<uintptr_t>(entry.host_ptr) + bytes) {
            bytes += pending[next].size_bytes;
            ++next;
        }
        first                   = next;
        const Xh2aError dma_err = device_->transfer_h2d(entry.host_ptr, arena->global_addr().offset(entry.offset_bytes), bytes);
        if (!dma_err.ok()) {
            return dma_err;
        }
    }

    const std::lock_guard<std::mutex> lock(mutex_);
    if (retention_mode_ == WeightRetentionMode::Strong) {
        strong_arenas_.push_back(arena);
    }
    append_unique_pin(out_batch_pins, arena);
    for (const PendingEntry &entry : pending) {
        weights_.insert_or_assign(entry.hash,
                                  WeightRecord{
                                      .addr         = arena->core_phy_addr().offset(entry.offset_bytes),
                                      .size_bytes   = entry.size_bytes,
                                      .weak_arena   = arena,
                                      .strong_arena = retention_mode_ == WeightRetentionMode::Strong ? arena : nullptr,
                                  });
    }
    return {};
}

void WeightStore::erase_hashes(std::span<const uint64_t> hashes) noexcept {
    const std::lock_guard<std::mutex> lock(mutex_);
    for (uint64_t hash : hashes) {
        weights_.erase(hash);
    }
    if (strong_arenas_.empty()) {
        return;
    }
    std::unordered_set<const DeviceBuffer *> referenced;
    referenced.reserve(strong_arenas_.size());
    for (const auto &[hash, record] : weights_) {
        (void)hash;
        if (record.strong_arena) {
            referenced.insert(record.strong_arena.get());
        }
    }
    std::erase_if(strong_arenas_, [&](const std::shared_ptr<DeviceBuffer> &arena) {
        return !arena || !referenced.contains(arena.get());
    });
}

void WeightStore::clear() noexcept {
    const std::lock_guard<std::mutex> lock(mutex_);
    weights_.clear();
    strong_arenas_.clear();
}

size_t WeightStore::installed_count() const noexcept {
    const std::lock_guard<std::mutex> lock(mutex_);
    size_t live_count = 0;
    for (const auto &[hash, record] : weights_) {
        (void)hash;
        const std::shared_ptr<DeviceBuffer> arena = record.arena();
        if (arena && arena->valid()) {
            ++live_count;
        }
    }
    return live_count;
}

size_t WeightStore::total_device_bytes() const {
    const std::lock_guard<std::mutex> lock(mutex_);
    std::unordered_set<const DeviceBuffer *> unique_arenas;
    size_t total = 0;
    for (const auto &[hash, record] : weights_) {
        (void)hash;
        const std::shared_ptr<DeviceBuffer> arena = record.arena();
        if (arena && arena->valid() && unique_arenas.insert(arena.get()).second) {
            total += arena->size_bytes();
        }
    }
    return total;
}

} // namespace tiiny::xh2
