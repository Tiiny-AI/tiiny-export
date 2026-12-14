#pragma once

#include "graph_instance.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace tiiny::xh2 {

class DirectFastMemOps {
public:
    static constexpr size_t CHUNK_BYTES         = 4U * 1024U * 1024U;
    static constexpr size_t DMA_ALIGNMENT_BYTES = 64U;
    static constexpr size_t BATCH_SLOT_COUNT    = 4U;

private:
    std::shared_ptr<Xh2aDevice> device_;
    std::shared_ptr<KernelCache> kernel_cache_;
    bool enabled_ = true;

    std::mutex copy_mutex_;
    uint64_t copy_epoch_      = 0;
    bool copy_init_attempted_ = false;
    bool copy_ready_          = false;
    std::shared_ptr<LaunchPlan> copy_plan_;
    std::shared_ptr<WeightStore> copy_weights_;
    DeviceArena copy_aux_arena_;
    std::vector<std::unique_ptr<GraphInstance>> copy_slots_;
    std::vector<KernelLaunchSpec> copy_kernels_;

    std::mutex zero_mutex_;
    uint64_t zero_epoch_      = 0;
    bool zero_init_attempted_ = false;
    bool zero_ready_          = false;
    std::shared_ptr<LaunchPlan> zero_plan_;
    std::shared_ptr<WeightStore> zero_weights_;
    DeviceArena zero_aux_arena_;
    std::vector<std::unique_ptr<GraphInstance>> zero_slots_;
    std::vector<KernelLaunchSpec> zero_kernels_;

public:
    explicit DirectFastMemOps(std::shared_ptr<Xh2aDevice> device, std::shared_ptr<KernelCache> kernel_cache = nullptr);
    ~DirectFastMemOps() noexcept = default;

    DirectFastMemOps(const DirectFastMemOps &)            = delete;
    DirectFastMemOps &operator=(const DirectFastMemOps &) = delete;

    const std::shared_ptr<Xh2aDevice> &device() const noexcept {
        return device_;
    }

    bool enabled() const noexcept {
        return enabled_;
    }

    void set_enabled(bool value) noexcept {
        enabled_ = value;
    }

    Xh2aError copy(const DeviceSlice &source, const DeviceSlice &destination, size_t size_bytes);
    Xh2aError zero(const DeviceSlice &destination, size_t size_bytes);
    void release() noexcept;

private:
    bool ensure_copy_ready_locked() noexcept;
    bool ensure_zero_ready_locked() noexcept;
    void reset_copy_locked() noexcept;
    void reset_zero_locked() noexcept;
    Xh2aError copy_non_overlapping(const DeviceSlice &active_source, const DeviceSlice &active_destination, size_t size_bytes);
};

} // namespace tiiny::xh2
