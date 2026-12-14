#include "fast_mem.hpp"

#include "fast_memcpy.hpp"
#include "zero_fill.hpp"
#include "logging.hpp"

#include <algorithm>
#include <cstdlib>
#include <string_view>

namespace tiiny::xh2 {

namespace {

// For small remainders one DMA beats replaying a full 4 MiB window.
constexpr size_t ZERO_DMA_TAIL_BYTES = 64U * 1024U;
constexpr size_t COPY_DMA_TAIL_BYTES = 1024U * 1024U;

struct ScopedFastMemBindings {
    std::span<const std::unique_ptr<GraphInstance>> slots;
    bool copy;

    ~ScopedFastMemBindings() {
        for (const auto &slot : slots) {
            if (copy) {
                slot->unbind_input(0);
            }
            slot->unbind_output(0);
        }
    }
};

bool resolve_fast_memops_enabled() noexcept {
    const char *setting = std::getenv("TIINY_XH2A_FAST_MEMOPS");
    if (!setting || setting[0] == '\0') {
        return true;
    }
    return std::string_view(setting) != "0";
}

size_t align_up_64(size_t bytes) noexcept {
    return (bytes + 63U) & ~size_t{63U};
}

// Allocates one zero-initialized arena holding per-slot workspaces plus auxiliary inputs
// (e.g. zero scalar input and compiler-emitted multi-tile scratch input arg1).
bool allocate_auxiliary_arena(const std::shared_ptr<Xh2aDevice> &device, const HmmArtifact &artifact, size_t first_aux_input,
                              size_t slot_count, DeviceArena &out_arena, std::vector<std::vector<DeviceSlice>> &out_slot_workspaces,
                              std::vector<std::vector<DeviceSlice>> &out_slot_aux_inputs) noexcept {
    out_slot_workspaces.assign(slot_count, {});
    out_slot_aux_inputs.assign(slot_count, {});

    size_t per_slot_bytes = 0;
    for (const size_t workspace_size : artifact.workspace_sizes) {
        if (workspace_size > 0) {
            per_slot_bytes += align_up_64(workspace_size);
        }
    }
    for (size_t input_index = first_aux_input; input_index < artifact.inputs.size(); ++input_index) {
        const size_t input_bytes = std::max<size_t>(64U, artifact.inputs[input_index].mem_size);
        per_slot_bytes += align_up_64(input_bytes);
    }

    if (per_slot_bytes == 0) {
        for (size_t slot_index = 0; slot_index < slot_count; ++slot_index) {
            out_slot_workspaces[slot_index].resize(artifact.workspace_sizes.size());
        }
        return true;
    }

    try {
        const size_t total_arena_bytes = per_slot_bytes * slot_count;
        out_arena                      = DeviceArena::create(device, total_arena_bytes, MemoryPool::Ddr);
        const DeviceSlice full_arena   = out_arena.slice_at(0, total_arena_bytes);
        if (!device->memset_device(full_arena, 0, total_arena_bytes).ok()) {
            out_arena = {};
            return false;
        }
        for (size_t slot_index = 0; slot_index < slot_count; ++slot_index) {
            auto &workspaces = out_slot_workspaces[slot_index];
            workspaces.reserve(artifact.workspace_sizes.size());
            for (const size_t workspace_size : artifact.workspace_sizes) {
                if (workspace_size > 0) {
                    workspaces.push_back(out_arena.allocate_slice(workspace_size, 64));
                } else {
                    workspaces.emplace_back();
                }
            }
            auto &aux_inputs = out_slot_aux_inputs[slot_index];
            aux_inputs.reserve(artifact.inputs.size() - first_aux_input);
            for (size_t input_index = first_aux_input; input_index < artifact.inputs.size(); ++input_index) {
                const size_t raw_size   = artifact.inputs[input_index].mem_size;
                const size_t alloc_size = std::max<size_t>(64U, raw_size);
                DeviceSlice slice       = out_arena.allocate_slice(alloc_size, 64);
                aux_inputs.push_back(slice.subslice(0, raw_size));
            }
        }
        return true;
    } catch (...) {
        out_arena = {};
        return false;
    }
}

} // namespace

DirectFastMemOps::DirectFastMemOps(std::shared_ptr<Xh2aDevice> device, std::shared_ptr<KernelCache> kernel_cache)
    : device_(std::move(device)),
      kernel_cache_(kernel_cache ? std::move(kernel_cache) : std::make_shared<KernelCache>()),
      enabled_(resolve_fast_memops_enabled()) {}

void DirectFastMemOps::reset_copy_locked() noexcept {
    copy_slots_.clear();
    copy_aux_arena_ = {};
    copy_weights_.reset();
    copy_plan_.reset();
    copy_ready_          = false;
    copy_init_attempted_ = false;
    copy_epoch_          = 0;
}

void DirectFastMemOps::reset_zero_locked() noexcept {
    zero_slots_.clear();
    zero_aux_arena_ = {};
    zero_weights_.reset();
    zero_plan_.reset();
    zero_ready_          = false;
    zero_init_attempted_ = false;
    zero_epoch_          = 0;
}

void DirectFastMemOps::release() noexcept {
    {
        const std::lock_guard<std::mutex> copy_lock(copy_mutex_);
        reset_copy_locked();
    }
    {
        const std::lock_guard<std::mutex> zero_lock(zero_mutex_);
        reset_zero_locked();
    }
}

bool DirectFastMemOps::ensure_copy_ready_locked() noexcept {
    if (!device_ || device_->health() == DeviceHealth::Lost) {
        return false;
    }
    const uint64_t current_epoch = device_->health_epoch();
    if (copy_epoch_ != current_epoch) {
        reset_copy_locked();
        copy_epoch_ = current_epoch;
    }
    if (copy_init_attempted_) {
        return copy_ready_;
    }
    copy_init_attempted_ = true;

    HmmArtifact artifact;
    const Xh2aError parse_error = HmmArtifact::parse_memory(embedded_copy_4mb_graph(), "xh2a_copy_4mb.hmm", artifact);
    if (!parse_error.ok()) {
        XH2_LOG_DETAIL_WARN("xh2a.fast_copy.init_failed stage=parse reason={}", parse_error.reason);
        return false;
    }
    if (artifact.inputs.empty() || artifact.outputs.size() != 1 || artifact.inputs[0].mem_size != CHUNK_BYTES ||
        artifact.outputs[0].mem_size != CHUNK_BYTES || !artifact.weights.empty()) {
        XH2_LOG_DETAIL_WARN("xh2a.fast_copy.init_failed stage=contract inputs={} outputs={}", artifact.inputs.size(),
                               artifact.outputs.size());
        return false;
    }

    std::shared_ptr<LaunchPlan> plan;
    const Xh2aError plan_error = LaunchPlan::prepare(device_, *kernel_cache_, std::move(artifact), plan);
    if (!plan_error.ok()) {
        XH2_LOG_DETAIL_WARN("xh2a.fast_copy.init_failed stage=plan reason={}", plan_error.reason);
        return false;
    }

    DeviceArena aux_arena;
    std::vector<std::vector<DeviceSlice>> slot_workspaces;
    std::vector<std::vector<DeviceSlice>> slot_aux_inputs;
    if (!allocate_auxiliary_arena(device_, plan->artifact, 1, BATCH_SLOT_COUNT, aux_arena, slot_workspaces, slot_aux_inputs)) {
        XH2_LOG_DETAIL_WARN("xh2a.fast_copy.init_failed stage=aux_arena");
        return false;
    }

    auto weight_store = std::make_shared<WeightStore>(device_);
    std::vector<std::unique_ptr<GraphInstance>> slots;
    slots.reserve(BATCH_SLOT_COUNT);
    for (size_t slot_index = 0; slot_index < BATCH_SLOT_COUNT; ++slot_index) {
        std::unique_ptr<GraphInstance> instance;
        const Xh2aError inst_error =
            GraphInstance::instantiate(device_, plan, weight_store, slot_workspaces[slot_index], false, instance);
        if (!inst_error.ok()) {
            XH2_LOG_DETAIL_WARN("xh2a.fast_copy.init_failed stage=instantiate reason={}", inst_error.reason);
            return false;
        }
        for (size_t aux_index = 0; aux_index < slot_aux_inputs[slot_index].size(); ++aux_index) {
            const Xh2aError bind_error = instance->bind_input(1 + aux_index, slot_aux_inputs[slot_index][aux_index]);
            if (!bind_error.ok()) {
                XH2_LOG_DETAIL_WARN("xh2a.fast_copy.init_failed stage=bind_aux reason={}", bind_error.reason);
                return false;
            }
        }
        slots.push_back(std::move(instance));
    }

    copy_plan_      = std::move(plan);
    copy_weights_   = std::move(weight_store);
    copy_aux_arena_ = std::move(aux_arena);
    copy_slots_     = std::move(slots);
    copy_ready_     = true;
    XH2_LOG_DETAIL("xh2a.fast_copy.ready device={} chunk_bytes={} batch_slots={}", device_->device_id(), CHUNK_BYTES, BATCH_SLOT_COUNT);
    return true;
}

bool DirectFastMemOps::ensure_zero_ready_locked() noexcept {
    if (!device_ || device_->health() == DeviceHealth::Lost) {
        return false;
    }
    const uint64_t current_epoch = device_->health_epoch();
    if (zero_epoch_ != current_epoch) {
        reset_zero_locked();
        zero_epoch_ = current_epoch;
    }
    if (zero_init_attempted_) {
        return zero_ready_;
    }
    zero_init_attempted_ = true;

    HmmArtifact artifact;
    const Xh2aError parse_error = HmmArtifact::parse_memory(embedded_zero_fill_4mb_graph(), "xh2a_zero_fill_4mb.hmm", artifact);
    if (!parse_error.ok()) {
        XH2_LOG_DETAIL_WARN("xh2a.fast_zero.init_failed stage=parse reason={}", parse_error.reason);
        return false;
    }
    if (artifact.inputs.empty() || artifact.outputs.size() != 1 || artifact.outputs[0].mem_size != CHUNK_BYTES ||
        !artifact.weights.empty()) {
        XH2_LOG_DETAIL_WARN("xh2a.fast_zero.init_failed stage=contract inputs={} outputs={}", artifact.inputs.size(),
                               artifact.outputs.size());
        return false;
    }

    std::shared_ptr<LaunchPlan> plan;
    const Xh2aError plan_error = LaunchPlan::prepare(device_, *kernel_cache_, std::move(artifact), plan);
    if (!plan_error.ok()) {
        XH2_LOG_DETAIL_WARN("xh2a.fast_zero.init_failed stage=plan reason={}", plan_error.reason);
        return false;
    }

    DeviceArena aux_arena;
    std::vector<std::vector<DeviceSlice>> slot_workspaces;
    std::vector<std::vector<DeviceSlice>> slot_aux_inputs;
    if (!allocate_auxiliary_arena(device_, plan->artifact, 0, BATCH_SLOT_COUNT, aux_arena, slot_workspaces, slot_aux_inputs)) {
        XH2_LOG_DETAIL_WARN("xh2a.fast_zero.init_failed stage=aux_arena");
        return false;
    }

    auto weight_store = std::make_shared<WeightStore>(device_);
    std::vector<std::unique_ptr<GraphInstance>> slots;
    slots.reserve(BATCH_SLOT_COUNT);
    for (size_t slot_index = 0; slot_index < BATCH_SLOT_COUNT; ++slot_index) {
        std::unique_ptr<GraphInstance> instance;
        const Xh2aError inst_error =
            GraphInstance::instantiate(device_, plan, weight_store, slot_workspaces[slot_index], false, instance);
        if (!inst_error.ok()) {
            XH2_LOG_DETAIL_WARN("xh2a.fast_zero.init_failed stage=instantiate reason={}", inst_error.reason);
            return false;
        }
        for (size_t input_index = 0; input_index < slot_aux_inputs[slot_index].size(); ++input_index) {
            const Xh2aError bind_error = instance->bind_input(input_index, slot_aux_inputs[slot_index][input_index]);
            if (!bind_error.ok()) {
                XH2_LOG_DETAIL_WARN("xh2a.fast_zero.init_failed stage=bind_input reason={}", bind_error.reason);
                return false;
            }
        }
        slots.push_back(std::move(instance));
    }

    zero_plan_      = std::move(plan);
    zero_weights_   = std::move(weight_store);
    zero_aux_arena_ = std::move(aux_arena);
    zero_slots_     = std::move(slots);
    zero_ready_     = true;
    XH2_LOG_DETAIL("xh2a.fast_zero.ready device={} chunk_bytes={} batch_slots={}", device_->device_id(), CHUNK_BYTES, BATCH_SLOT_COUNT);
    return true;
}

Xh2aError DirectFastMemOps::zero(const DeviceSlice &destination, size_t size_bytes) {
    if (size_bytes == 0) {
        return {};
    }
    if (!device_ || !destination.valid() || size_bytes > destination.size_bytes ||
        destination.owner->device().get() != device_.get() || destination.owner->pool() != MemoryPool::Ddr) {
        return device_->memset_device(destination, 0, size_bytes);
    }
    if (!enabled_ || size_bytes < CHUNK_BYTES) {
        return device_->memset_device(destination, 0, size_bytes);
    }

    const DeviceSlice active_destination = destination.subslice(0, size_bytes);
    const size_t head_misalign           = static_cast<size_t>(active_destination.core_phy_addr().value % DMA_ALIGNMENT_BYTES);
    const size_t head_bytes              = head_misalign == 0 ? 0 : (DMA_ALIGNMENT_BYTES - head_misalign);
    if (size_bytes - head_bytes < CHUNK_BYTES) {
        return device_->memset_device(active_destination, 0, size_bytes);
    }
    if (head_bytes > 0) {
        const Xh2aError head_error = device_->memset_device(active_destination.subslice(0, head_bytes), 0, head_bytes);
        if (!head_error.ok()) {
            return head_error;
        }
    }

    size_t cursor = head_bytes;
    std::unique_lock<std::mutex> lock(zero_mutex_);
    if (!ensure_zero_ready_locked()) {
        lock.unlock();
        return device_->memset_device(active_destination.subslice(cursor, size_bytes - cursor), 0, size_bytes - cursor);
    }

    GraphInstance *batch_instances[BATCH_SLOT_COUNT]{};
    while (cursor + CHUNK_BYTES <= size_bytes) {
        const size_t full_chunks = (size_bytes - cursor) / CHUNK_BYTES;
        const size_t batch_count = std::min(full_chunks, BATCH_SLOT_COUNT);
        const ScopedFastMemBindings bindings{.slots = std::span(zero_slots_).first(batch_count), .copy = false};
        for (size_t slot_index = 0; slot_index < batch_count; ++slot_index) {
            const DeviceSlice chunk_slice = active_destination.subslice(cursor + slot_index * CHUNK_BYTES, CHUNK_BYTES);
            const Xh2aError bind_error    = zero_slots_[slot_index]->bind_output(0, chunk_slice);
            if (!bind_error.ok()) {
                return bind_error;
            }
            batch_instances[slot_index] = zero_slots_[slot_index].get();
        }
        const Xh2aError exec_error = GraphInstance::execute_batch(std::span<GraphInstance *const>(batch_instances, batch_count), zero_kernels_);
        if (!exec_error.ok()) {
            return exec_error;
        }
        cursor += batch_count * CHUNK_BYTES;
    }

    const size_t remaining_bytes = size_bytes - cursor;
    if (remaining_bytes > 0) {
        const size_t overlap_offset   = size_bytes - CHUNK_BYTES;
        const DeviceSlice tail_window = active_destination.subslice(overlap_offset, CHUNK_BYTES);
        if (remaining_bytes > ZERO_DMA_TAIL_BYTES && (tail_window.core_phy_addr().value % DMA_ALIGNMENT_BYTES) == 0) {
            const ScopedFastMemBindings bindings{.slots = std::span(zero_slots_).first(1), .copy = false};
            const Xh2aError bind_error = zero_slots_[0]->bind_output(0, tail_window);
            if (!bind_error.ok()) {
                return bind_error;
            }
            return zero_slots_[0]->execute();
        }
        lock.unlock();
        return device_->memset_device(active_destination.subslice(cursor, remaining_bytes), 0, remaining_bytes);
    }
    return {};
}

Xh2aError DirectFastMemOps::copy(const DeviceSlice &source, const DeviceSlice &destination, size_t size_bytes) {
    if (size_bytes == 0) {
        return {};
    }
    if (!device_ || !source.valid() || !destination.valid() || size_bytes > source.size_bytes || size_bytes > destination.size_bytes ||
        source.owner->device().get() != device_.get() || destination.owner->device().get() != device_.get() ||
        source.owner->pool() != MemoryPool::Ddr || destination.owner->pool() != MemoryPool::Ddr) {
        return device_->transfer_d2d(source, destination, size_bytes);
    }

    const DeviceSlice active_source      = source.subslice(0, size_bytes);
    const DeviceSlice active_destination = destination.subslice(0, size_bytes);
    if (active_source.global_addr() == active_destination.global_addr()) {
        return {};
    }

    if (active_source.overlaps(active_destination)) {
        auto scratch_buffer       = std::make_shared<DeviceBuffer>();
        const Xh2aError alloc_err = device_->allocate(MemoryPool::Ddr, size_bytes, *scratch_buffer);
        if (!alloc_err.ok()) {
            return alloc_err;
        }
        const DeviceSlice scratch_slice{.owner = std::move(scratch_buffer), .offset_bytes = 0, .size_bytes = size_bytes};
        const Xh2aError first_leg = copy_non_overlapping(active_source, scratch_slice, size_bytes);
        if (!first_leg.ok()) {
            return first_leg;
        }
        return copy_non_overlapping(scratch_slice, active_destination, size_bytes);
    }

    return copy_non_overlapping(active_source, active_destination, size_bytes);
}

Xh2aError DirectFastMemOps::copy_non_overlapping(const DeviceSlice &active_source, const DeviceSlice &active_destination,
                                                 size_t size_bytes) {
    if (!enabled_ || size_bytes < CHUNK_BYTES) {
        return device_->transfer_d2d(active_source, active_destination, size_bytes);
    }

    const size_t source_misalign      = static_cast<size_t>(active_source.core_phy_addr().value % DMA_ALIGNMENT_BYTES);
    const size_t destination_misalign = static_cast<size_t>(active_destination.core_phy_addr().value % DMA_ALIGNMENT_BYTES);
    if (source_misalign != destination_misalign) {
        return device_->transfer_d2d(active_source, active_destination, size_bytes);
    }

    const size_t head_bytes = source_misalign == 0 ? 0 : (DMA_ALIGNMENT_BYTES - source_misalign);
    if (size_bytes - head_bytes < CHUNK_BYTES) {
        return device_->transfer_d2d(active_source, active_destination, size_bytes);
    }
    if (head_bytes > 0) {
        const Xh2aError head_error =
            device_->transfer_d2d(active_source.subslice(0, head_bytes), active_destination.subslice(0, head_bytes), head_bytes);
        if (!head_error.ok()) {
            return head_error;
        }
    }

    size_t cursor = head_bytes;
    std::unique_lock<std::mutex> lock(copy_mutex_);
    if (!ensure_copy_ready_locked()) {
        lock.unlock();
        return device_->transfer_d2d(active_source.subslice(cursor, size_bytes - cursor),
                                     active_destination.subslice(cursor, size_bytes - cursor), size_bytes - cursor);
    }

    GraphInstance *batch_instances[BATCH_SLOT_COUNT]{};
    while (cursor + CHUNK_BYTES <= size_bytes) {
        const size_t full_chunks = (size_bytes - cursor) / CHUNK_BYTES;
        const size_t batch_count = std::min(full_chunks, BATCH_SLOT_COUNT);
        const ScopedFastMemBindings bindings{.slots = std::span(copy_slots_).first(batch_count), .copy = true};
        for (size_t slot_index = 0; slot_index < batch_count; ++slot_index) {
            const size_t chunk_offset   = cursor + slot_index * CHUNK_BYTES;
            const DeviceSlice src_chunk = active_source.subslice(chunk_offset, CHUNK_BYTES);
            const DeviceSlice dst_chunk = active_destination.subslice(chunk_offset, CHUNK_BYTES);
            const Xh2aError in_error    = copy_slots_[slot_index]->bind_input(0, src_chunk);
            if (!in_error.ok()) {
                return in_error;
            }
            const Xh2aError out_error = copy_slots_[slot_index]->bind_output(0, dst_chunk);
            if (!out_error.ok()) {
                return out_error;
            }
            batch_instances[slot_index] = copy_slots_[slot_index].get();
        }
        const Xh2aError exec_error = GraphInstance::execute_batch(std::span<GraphInstance *const>(batch_instances, batch_count), copy_kernels_);
        if (!exec_error.ok()) {
            return exec_error;
        }
        cursor += batch_count * CHUNK_BYTES;
    }

    const size_t remaining_bytes = size_bytes - cursor;
    if (remaining_bytes > 0) {
        const size_t overlap_offset = size_bytes - CHUNK_BYTES;
        const DeviceSlice src_tail  = active_source.subslice(overlap_offset, CHUNK_BYTES);
        const DeviceSlice dst_tail  = active_destination.subslice(overlap_offset, CHUNK_BYTES);
        if (remaining_bytes > COPY_DMA_TAIL_BYTES && (src_tail.core_phy_addr().value % DMA_ALIGNMENT_BYTES) == 0 &&
            (dst_tail.core_phy_addr().value % DMA_ALIGNMENT_BYTES) == 0) {
            const ScopedFastMemBindings bindings{.slots = std::span(copy_slots_).first(1), .copy = true};
            const Xh2aError in_error = copy_slots_[0]->bind_input(0, src_tail);
            if (!in_error.ok()) {
                return in_error;
            }
            const Xh2aError out_error = copy_slots_[0]->bind_output(0, dst_tail);
            if (!out_error.ok()) {
                return out_error;
            }
            return copy_slots_[0]->execute();
        }
        lock.unlock();
        return device_->transfer_d2d(active_source.subslice(cursor, remaining_bytes),
                                     active_destination.subslice(cursor, remaining_bytes), remaining_bytes);
    }
    return {};
}

} // namespace tiiny::xh2
