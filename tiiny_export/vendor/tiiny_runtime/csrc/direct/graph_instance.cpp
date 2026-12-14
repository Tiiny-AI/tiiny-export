#include "graph_instance.hpp"

#include "logging.hpp"

#include <algorithm>
#include <cstring>
#include <flatbuffers/binary_params_generated.h>
#include <flatbuffers/binary_params_schd_generated.h>
#include <limits>
#include <utility>

namespace tiiny::xh2 {

namespace {

constexpr size_t EXTERNAL_HEAD_U64  = 2;
constexpr size_t REGISTER_PARAM_U64 = 8;
constexpr size_t PARAM_OFFSET_U64   = EXTERNAL_HEAD_U64 + REGISTER_PARAM_U64;

size_t align_u64_words(size_t byte_size) noexcept {
    return (byte_size + sizeof(uint64_t) - 1) / sizeof(uint64_t);
}

uint16_t compute_param_checksum(const uint64_t *data, size_t word_count) noexcept {
    uint64_t sum           = 0;
    const auto *byte_begin = reinterpret_cast<const uint8_t *>(data);
    const size_t byte_len  = word_count * sizeof(uint64_t);
    for (size_t index = 0; index < byte_len; ++index) {
        sum += byte_begin[index];
    }
    return static_cast<uint16_t>(sum & 0xEFFFULL);
}

uint64_t encode_param_header(int16_t param_words, int16_t checksum) noexcept {
    const int16_t version = static_cast<int16_t>(
        (tcim::binary::ParamMagic_VERSION_MAJOR << tcim::binary::ParamMagic_VERSION_SUB_BITS) + tcim::binary::ParamMagic_VERSION_SUB);
    tcim::binary::ParamHeader header(tcim::binary::ParamMagic_MAGIC, version, param_words, checksum);
    uint64_t encoded = 0;
    static_assert(sizeof(encoded) >= sizeof(header));
    std::memcpy(&encoded, &header, sizeof(header));
    return encoded;
}

} // namespace

void LaunchPlan::set_timeout(uint32_t total_us) {
    if (total_us < kernel_templates.size()) {
        throw std::invalid_argument("execution_timeout must allow at least one microsecond per kernel");
    }
    for (size_t index = 0; index < kernel_templates.size(); ++index) {
        kernel_templates[index].timeout_us = kernel_timeout_share(total_us, kernel_templates.size(), index);
    }
}

void LaunchPlan::configure_profile(const GraphProfile &entry, std::string label) {
    if (kernel_templates.empty()) {
        throw std::invalid_argument("execution profile requires at least one entry kernel");
    }
    const auto largest = entry.buckets.empty() ? entry.fixed_timeout : entry.buckets.back().timeout;
    if (largest.count() > MAX_GROUP_TIMEOUT_US / 1000) {
        throw std::invalid_argument("profile timeout exceeds the XH2A group limit");
    }
    if (!entry.workload_input.empty()) {
        const auto found = input_index.find(entry.workload_input);
        if (found == input_index.end()) {
            throw std::invalid_argument(fmt::format("unknown workload input '{}'", entry.workload_input));
        }
        const auto &input = artifact.inputs[found->second];
        if ((input.logical_dtype != DataType::INT32 && input.logical_dtype != DataType::INT64) ||
            !std::ranges::all_of(input.shape, [](int64_t dim) { return dim == 1; })) {
            throw std::invalid_argument(fmt::format("workload input '{}' must be an int32 or int64 scalar", entry.workload_input));
        }
        workload_input = found->second;
    }
    // An unseen shape must never get less time than the largest calibrated bucket.
    const uint64_t default_us = uint64_t(kernel_templates.front().timeout_us) * kernel_templates.size();
    if (entry.fixed_timeout.count() > 0 || uint64_t(largest.count()) * 1000 > default_us) {
        set_timeout(static_cast<uint32_t>(largest.count() * 1000));
    }
    profile      = entry;
    sample_label = std::move(label);
}

Xh2aError LaunchPlan::prepare(const std::shared_ptr<Xh2aDevice> &device, KernelCache &kernel_cache, HmmArtifact artifact,
                              std::shared_ptr<LaunchPlan> &out_plan) {
    out_plan.reset();
    if (artifact.core_num == 0 || artifact.core_num > MAX_CORES || artifact.tile_num != HMM_TILE_COUNT) {
        return Xh2aError{
            .category  = ErrorCategory::Load,
            .reason    = ErrorReason::FormatInvalid,
            .device_id = device->device_id(),
            .operation = "launch_plan.prepare",
            .detail    = fmt::format("invalid topology core_num={} tile_num={}", artifact.core_num, artifact.tile_num),
        };
    }
    if ((artifact.compatibility == "cv0" && device->chip_version() != 1) ||
        (artifact.compatibility == "cv2" && device->chip_version() != 2)) {
        return Xh2aError{
            .category  = ErrorCategory::Load,
            .reason    = ErrorReason::VersionIncompatible,
            .device_id = device->device_id(),
            .operation = "launch_plan.prepare",
            .detail    = fmt::format("target {} is incompatible with configured XH2 V{}", artifact.compatibility, device->chip_version()),
        };
    }
    auto plan      = std::make_shared<LaunchPlan>();
    plan->artifact = std::move(artifact);

    const Xh2aError kernel_err = kernel_cache.upload_or_reuse(device, plan->artifact, plan->kernel_sections);
    if (!kernel_err.ok()) {
        return kernel_err;
    }
    // Free host-side ELF section bytes immediately after upload so multi-graph
    // packages do not retain duplicate kernel blobs in host RAM.
    for (KernelSectionRef &section : plan->artifact.kernel_sections) {
        section.bytes.clear();
        section.bytes.shrink_to_fit();
    }

    // Build default single-device ParamSchd (HSCD) and upload once to DDR.
    flatbuffers::FlatBufferBuilder schd_fbb;
    tcim::binary::SchdInfo schd_info{};
    schd_info.mutate_chip_type(tcim::binary::ChipType_CHIP_TYPE_XH2);
    schd_info.mutate_logic_id(0);
    schd_info.mutate_card_id(0);
    schd_info.mutate_chip_id(0);
    const std::vector<tcim::binary::SchdInfo> schd_list{schd_info};
    const auto param_schd = tcim::binary::CreateParamSchd(schd_fbb, 0, schd_fbb.CreateVectorOfStructs(schd_list));
    schd_fbb.Finish(param_schd, tcim::binary::ParamSchdIdentifier());

    plan->ext_cfg_buffer          = std::make_shared<DeviceBuffer>();
    const Xh2aError cfg_alloc_err = device->allocate(MemoryPool::Ddr, schd_fbb.GetSize(), *plan->ext_cfg_buffer);
    if (!cfg_alloc_err.ok()) {
        return cfg_alloc_err;
    }
    const Xh2aError cfg_dma_err = device->transfer_h2d(schd_fbb.GetBufferPointer(), plan->ext_cfg_buffer->global_addr(), schd_fbb.GetSize());
    if (!cfg_dma_err.ok()) {
        return cfg_dma_err;
    }

    for (const UploadedKernelSection &section : plan->kernel_sections) {
        if (!section.is_entry) {
            continue;
        }
        plan->kernel_templates.push_back(KernelLaunchSpec{
            .kernel_addr = section.buffer->core_phy_addr(),
            .kernel_size = static_cast<uint32_t>(section.buffer->size_bytes()),
            .param_addr  = 0,
            .param_size  = 0,
            .param_type  = PARAM_TYPE_SPM,
            .core_num    = plan->artifact.core_num,
            .tile_num    = TILES_PER_CORE,
            .ilm_mode    = 1,
            .timeout_us  = device->kernel_timeout_us(),
        });
    }
    if (plan->kernel_templates.empty()) {
        return Xh2aError{
            .category  = ErrorCategory::Load,
            .reason    = ErrorReason::FormatInvalid,
            .device_id = device->device_id(),
            .operation = "launch_plan.prepare",
            .detail    = "no entry kernel sections uploaded",
        };
    }

    for (size_t index = 0; index < plan->artifact.inputs.size(); ++index) {
        plan->input_index.emplace(plan->artifact.inputs[index].name, index);
    }
    for (size_t index = 0; index < plan->artifact.outputs.size(); ++index) {
        plan->output_index.emplace(plan->artifact.outputs[index].name, index);
    }

    out_plan = std::move(plan);
    return {};
}

BoundedDeviceQueue::BoundedDeviceQueue(size_t capacity) : slots_(std::max<size_t>(1, capacity)) {
    worker_ = std::thread([this]() { worker_loop(); });
}

BoundedDeviceQueue::~BoundedDeviceQueue() noexcept {
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
    }
    cv_not_empty_.notify_all();
    cv_not_full_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }
}

Xh2aError BoundedDeviceQueue::Task::wait() {
    std::unique_lock<std::mutex> lock(mutex_);
    completed_.wait(lock, [this]() { return ready_ || !pending(); });
    if (!ready_) {
        return {};
    }
    ready_ = false;
    pending_.store(false);
    return std::move(result_);
}

void BoundedDeviceQueue::submit(const std::shared_ptr<Task> &task) {
    if (!task) {
        throw std::invalid_argument("null device queue task");
    }
    {
        std::unique_lock<std::mutex> lock(mutex_);
        const auto available = [this]() { return stop_ || count_ < slots_.size(); };
        const auto deadline  = ExecutionScope::deadline();
        if (deadline == ExecutionScope::Deadline::max()) {
            cv_not_full_.wait(lock, available);
        } else if (!cv_not_full_.wait_until(lock, deadline, available) || ExecutionScope::expired()) {
            lock.unlock();
            cv_not_full_.notify_one();
            throw DeadlineExceeded();
        }
        if (stop_) {
            throw Xh2aException({.category = ErrorCategory::Execution, .reason = ErrorReason::ResetInProgress, .operation = "device_queue.submit", .detail = "queue is stopping"});
        }
        if (task->pending_.exchange(true)) {
            throw std::logic_error("device queue task still pending");
        }
        task->deadline_                          = deadline;
        slots_[(head_ + count_) % slots_.size()] = task;
        ++count_;
    }
    cv_not_empty_.notify_one();
}

void BoundedDeviceQueue::worker_loop() {
    while (true) {
        std::shared_ptr<Task> task;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_not_empty_.wait(lock, [this]() { return stop_ || count_ != 0; });
            if (count_ == 0) {
                return;
            }
            task  = std::move(slots_[head_]);
            head_ = (head_ + 1) % slots_.size();
            --count_;
        }
        cv_not_full_.notify_one();
        Xh2aError result;
        try {
            const ExecutionScope scope(task->deadline_);
            ExecutionScope::check();
            result = task->work_();
        } catch (const DeadlineExceeded &) {
            result = {.category = ErrorCategory::Execution, .reason = ErrorReason::DeadlineExceeded, .operation = "device_queue.worker"};
        } catch (const Xh2aException &error) {
            result = error.error();
        } catch (const std::exception &error) {
            result = {.category = ErrorCategory::Execution, .reason = ErrorReason::Unknown, .operation = "device_queue.worker", .detail = error.what()};
        } catch (...) {
            result = {.category = ErrorCategory::Execution, .reason = ErrorReason::Unknown, .operation = "device_queue.worker", .detail = "unknown exception"};
        }
        {
            const std::lock_guard<std::mutex> lock(task->mutex_);
            task->result_ = std::move(result);
            task->ready_  = true;
        }
        task->completed_.notify_all();
    }
}

Xh2aError GraphInstance::instantiate(const std::shared_ptr<Xh2aDevice> &device, const std::shared_ptr<LaunchPlan> &plan,
                                     const std::shared_ptr<WeightStore> &weight_store, std::span<const DeviceSlice> workspaces,
                                     bool use_ddr_params, std::unique_ptr<GraphInstance> &out_instance) {
    out_instance.reset();
    if (!device || !plan || !weight_store) {
        return Xh2aError{
            .category  = ErrorCategory::Load,
            .reason    = ErrorReason::FormatInvalid,
            .operation = "graph_instance.instantiate",
            .detail    = "null device, plan, or weight_store",
        };
    }

    // Resolve all weights up front and pin their backing arenas so release_cached_weights()
    // cannot free device memory still referenced by live graph instances.
    std::vector<uint64_t> weight_phy_addrs;
    weight_phy_addrs.reserve(plan->artifact.weights.size());
    std::vector<std::shared_ptr<DeviceBuffer>> pinned_arenas;
    std::unordered_map<const DeviceBuffer *, bool> seen_arenas;
    for (const WeightRef &ref : plan->artifact.weights) {
        CorePhyAddr phy_addr{};
        size_t installed_size = 0;
        std::shared_ptr<DeviceBuffer> arena;
        if (!weight_store->lookup(ref.hash, phy_addr, installed_size, &arena)) {
            return Xh2aError{
                .category  = ErrorCategory::Load,
                .reason    = ErrorReason::MissingWeight,
                .device_id = device->device_id(),
                .operation = "graph_instance.resolve_weights",
                .detail    = fmt::format("missing weight hash=0x{:x} size={} in model '{}'", ref.hash, ref.size_bytes, plan->artifact.model_name),
            };
        }
        if (installed_size != ref.size_bytes) {
            return Xh2aError{
                .category  = ErrorCategory::Load,
                .reason    = ErrorReason::FormatInvalid,
                .device_id = device->device_id(),
                .operation = "graph_instance.resolve_weights",
                .detail    = fmt::format("weight hash=0x{:x} size mismatch: expected={} installed={}", ref.hash, ref.size_bytes, installed_size),
            };
        }
        if (arena && seen_arenas.emplace(arena.get(), true).second) {
            pinned_arenas.push_back(std::move(arena));
        }
        weight_phy_addrs.push_back(phy_addr.value);
    }

    auto instance                   = std::make_unique<GraphInstance>();
    instance->device_               = device;
    instance->resource_epoch_       = device->health_epoch();
    instance->plan_                 = plan;
    instance->weight_store_         = weight_store;
    instance->pinned_weight_arenas_ = std::move(pinned_arenas);
    instance->use_ddr_params_       = use_ddr_params;
    instance->input_bindings_.resize(plan->artifact.inputs.size());
    instance->output_bindings_.resize(plan->artifact.outputs.size());
    instance->input_bound_.assign(plan->artifact.inputs.size(), false);
    instance->output_bound_.assign(plan->artifact.outputs.size(), false);
    instance->workspace_bindings_.resize(plan->artifact.workspace_sizes.size());

    const Xh2aError ws_err = instance->bind_workspaces(workspaces);
    if (!ws_err.ok()) {
        return ws_err;
    }

    const Xh2aError param_err = instance->build_initial_params(weight_phy_addrs);
    if (!param_err.ok()) {
        return param_err;
    }

    const Xh2aError resource_error = instance->validate_resources();
    if (!resource_error.ok()) {
        return resource_error;
    }
    out_instance = std::move(instance);
    return {};
}

Xh2aError GraphInstance::build_initial_params(const std::vector<uint64_t> &weight_phy_addrs) {
    const size_t io_count        = plan_->artifact.inputs.size() + plan_->artifact.outputs.size();
    const size_t workspace_count = plan_->artifact.workspace_sizes.size();
    const size_t weight_count    = weight_phy_addrs.size();

    if (io_count > 0) {
        const Xh2aError alloc_err = device_->allocate(MemoryPool::Ddr, io_count * sizeof(uint64_t), io_table_buf_);
        if (!alloc_err.ok()) {
            return alloc_err;
        }
    }
    if (weight_count > 0) {
        const size_t table_bytes  = weight_count * sizeof(uint64_t);
        const Xh2aError alloc_err = device_->allocate(MemoryPool::Ddr, table_bytes, weight_table_buf_);
        if (!alloc_err.ok()) {
            return alloc_err;
        }
        const Xh2aError dma_err = device_->transfer_h2d(weight_phy_addrs.data(), weight_table_buf_.global_addr(), table_bytes);
        if (!dma_err.ok()) {
            return dma_err;
        }
    }

    flatbuffers::FlatBufferBuilder fbb;
    fbb.ForceDefaults(true);
    const tcim::binary::ElemDescriptor ptr_desc(tcim::binary::ParamDataType_POINTER, tcim::binary::MemRegion_GM, sizeof(uint64_t), 0, 0);

    flatbuffers::Offset<tcim::binary::ParamBuffer> in_out_pb{0};
    if (io_count > 0) {
        const auto blob = tcim::binary::CreatePointerBlob(fbb, io_table_buf_.core_phy_addr().value, io_count, &ptr_desc);
        in_out_pb       = tcim::binary::CreateParamBuffer(fbb, tcim::binary::Payload_PointerBlob, blob.Union());
    }

    flatbuffers::Offset<tcim::binary::ParamBuffer> ws_pb{0};
    if (workspace_count > 0) {
        std::vector<uint64_t> ws_addrs(workspace_count, 0);
        for (size_t index = 0; index < workspace_count; ++index) {
            ws_addrs[index] = workspace_bindings_[index].core_phy_addr().value;
        }
        const auto arr            = tcim::binary::CreateU64Array(fbb, fbb.CreateVector(ws_addrs), &ptr_desc);
        ws_pb                     = tcim::binary::CreateParamBuffer(fbb, tcim::binary::Payload_U64Array, arr.Union());
        uploaded_workspace_addrs_ = std::move(ws_addrs);
    }

    flatbuffers::Offset<tcim::binary::ParamBuffer> weight_pb{0};
    if (weight_count > 0) {
        const auto blob = tcim::binary::CreatePointerBlob(fbb, weight_table_buf_.core_phy_addr().value, weight_count, &ptr_desc);
        weight_pb       = tcim::binary::CreateParamBuffer(fbb, tcim::binary::Payload_PointerBlob, blob.Union());
    }

    // Default observability attr matching TCIM BinaryParams::BuildDefaultObservabilityAttrs().
    const auto attr_key = fbb.CreateString("skip_prolog_epilog_recording");
    const std::vector<uint8_t> attr_val{0};
    const tcim::binary::ElemDescriptor attr_desc(tcim::binary::ParamDataType_UINT, tcim::binary::MemRegion_INSTANCE, 1, 0, 0);
    const std::vector<flatbuffers::Offset<tcim::binary::ParamStruct>> attrs{
        tcim::binary::CreateParamStruct(fbb, attr_key, fbb.CreateVector(attr_val), &attr_desc),
    };
    const uint64_t schd_phy = plan_->ext_cfg_buffer ? plan_->ext_cfg_buffer->core_phy_addr().value : 0;
    const auto cfg          = tcim::binary::CreateParamCfg(fbb, 1, 0, schd_phy, fbb.CreateVector(attrs));

    const auto params = tcim::binary::CreateParams(fbb, in_out_pb, ws_pb, weight_pb, cfg, 0, 0);
    fbb.Finish(params, tcim::binary::ParamsIdentifier());

    const size_t param_words = align_u64_words(fbb.GetSize());
    if (param_words > static_cast<size_t>(std::numeric_limits<int16_t>::max())) {
        return Xh2aError{
            .category        = ErrorCategory::Load,
            .reason          = ErrorReason::ParamLimitExceeded,
            .device_id       = device_->device_id(),
            .requested_bytes = param_words * sizeof(uint64_t),
            .operation       = "graph_instance.build_params",
            .detail          = fmt::format("param word count {} exceeds ParamHeader int16 limit", param_words),
        };
    }
    param_offset_ = PARAM_OFFSET_U64;
    param_buf_.assign(param_offset_ + param_words, 0);
    std::memcpy(&param_buf_[param_offset_], fbb.GetBufferPointer(), fbb.GetSize());
    param_buf_[1]                 = param_words + REGISTER_PARAM_U64;
    param_buf_[EXTERNAL_HEAD_U64] = encode_param_header(static_cast<int16_t>(param_words), -1);
    update_param_checksum();

    const size_t param_bytes = param_buf_.size() * sizeof(uint64_t);
    if (param_bytes > MAX_GROUP_PARAM_BYTES) {
        return Xh2aError{
            .category        = ErrorCategory::Load,
            .reason          = ErrorReason::ParamLimitExceeded,
            .device_id       = device_->device_id(),
            .requested_bytes = param_bytes,
            .operation       = "graph_instance.build_params",
            .detail          = fmt::format("param block {} bytes exceeds 1 MiB limit", param_bytes),
        };
    }

    if (use_ddr_params_) {
        const Xh2aError alloc_err = device_->allocate(MemoryPool::Ddr, param_bytes, ddr_param_buf_);
        if (!alloc_err.ok()) {
            return alloc_err;
        }
        const Xh2aError dma_err = device_->transfer_h2d(param_buf_.data(), ddr_param_buf_.global_addr(), param_bytes);
        if (!dma_err.ok()) {
            return dma_err;
        }
        ddr_param_uploaded_ = true;
    }

    // The parameter buffer stays at the same address for the lifetime of the instance.
    kernels_ = plan_->kernel_templates;
    for (KernelLaunchSpec &kernel : kernels_) {
        kernel.param_addr = use_ddr_params_ ? ddr_param_buf_.core_phy_addr().value : reinterpret_cast<uint64_t>(param_buf_.data());
        kernel.param_size = static_cast<uint32_t>(param_bytes);
        kernel.param_type = use_ddr_params_ ? PARAM_TYPE_DDR : PARAM_TYPE_SPM;
    }
    return {};
}

void GraphInstance::update_param_checksum() noexcept {
    const uint16_t sum = compute_param_checksum(&param_buf_[param_offset_], param_buf_.size() - param_offset_);
    auto *header       = reinterpret_cast<tcim::binary::ParamHeader *>(&param_buf_[EXTERNAL_HEAD_U64]);
    header->mutate_check_sum(static_cast<int16_t>(sum));
}

Xh2aError GraphInstance::bind_input(size_t index, const DeviceSlice &slice) {
    if (index >= plan_->artifact.inputs.size()) {
        return Xh2aError{
            .category  = ErrorCategory::Layout,
            .reason    = ErrorReason::LayoutMismatch,
            .device_id = device_->device_id(),
            .operation = "graph_instance.bind_input",
            .detail    = fmt::format("input index {} out of range ({})", index, plan_->artifact.inputs.size()),
        };
    }
    const size_t required = plan_->artifact.inputs[index].mem_size;
    if (!slice.valid() || slice.owner->device().get() != device_.get() || slice.owner->pool() != MemoryPool::Ddr ||
        slice.size_bytes < required) {
        return Xh2aError{
            .category        = ErrorCategory::Layout,
            .reason          = ErrorReason::LayoutMismatch,
            .device_id       = device_->device_id(),
            .requested_bytes = required,
            .operation       = "graph_instance.bind_input",
            .detail          = fmt::format("input '{}' slice invalid, wrong device/pool, or size {} < required {}",
                                           plan_->artifact.inputs[index].name, slice.size_bytes, required),
        };
    }
    record_workload(index, 0);
    bindings_dirty_        = true;
    input_bindings_[index] = slice;
    input_bound_[index]    = true;
    return {};
}

Xh2aError GraphInstance::bind_input(const std::string &name, const DeviceSlice &slice) {
    const auto found = plan_->input_index.find(name);
    if (found == plan_->input_index.end()) {
        return Xh2aError{
            .category  = ErrorCategory::Layout,
            .reason    = ErrorReason::PortUnbound,
            .device_id = device_->device_id(),
            .operation = "graph_instance.bind_input",
            .detail    = fmt::format("unknown input port '{}'", name),
        };
    }
    return bind_input(found->second, slice);
}

Xh2aError GraphInstance::bind_output(size_t index, const DeviceSlice &slice) {
    if (index >= plan_->artifact.outputs.size()) {
        return Xh2aError{
            .category  = ErrorCategory::Layout,
            .reason    = ErrorReason::LayoutMismatch,
            .device_id = device_->device_id(),
            .operation = "graph_instance.bind_output",
            .detail    = fmt::format("output index {} out of range ({})", index, plan_->artifact.outputs.size()),
        };
    }
    const size_t required = plan_->artifact.outputs[index].mem_size;
    if (!slice.valid() || slice.owner->device().get() != device_.get() || slice.owner->pool() != MemoryPool::Ddr ||
        slice.size_bytes < required) {
        return Xh2aError{
            .category        = ErrorCategory::Layout,
            .reason          = ErrorReason::LayoutMismatch,
            .device_id       = device_->device_id(),
            .requested_bytes = required,
            .operation       = "graph_instance.bind_output",
            .detail          = fmt::format("output '{}' slice invalid, wrong device/pool, or size {} < required {}",
                                           plan_->artifact.outputs[index].name, slice.size_bytes, required),
        };
    }
    bindings_dirty_         = true;
    output_bindings_[index] = slice;
    output_bound_[index]    = true;
    return {};
}

Xh2aError GraphInstance::bind_output(const std::string &name, const DeviceSlice &slice) {
    const auto found = plan_->output_index.find(name);
    if (found == plan_->output_index.end()) {
        return Xh2aError{
            .category  = ErrorCategory::Layout,
            .reason    = ErrorReason::PortUnbound,
            .device_id = device_->device_id(),
            .operation = "graph_instance.bind_output",
            .detail    = fmt::format("unknown output port '{}'", name),
        };
    }
    return bind_output(found->second, slice);
}

void GraphInstance::unbind_input(size_t index) noexcept {
    if (index < input_bindings_.size()) {
        record_workload(index, 0);
        input_bindings_[index] = {};
        input_bound_[index]    = false;
        bindings_dirty_        = true;
    }
}

void GraphInstance::unbind_output(size_t index) noexcept {
    if (index < output_bindings_.size()) {
        output_bindings_[index] = {};
        output_bound_[index]    = false;
        bindings_dirty_         = true;
    }
}

Xh2aError GraphInstance::bind_workspaces(std::span<const DeviceSlice> workspaces) {
    if (workspaces.size() != plan_->artifact.workspace_sizes.size()) {
        return Xh2aError{
            .category  = ErrorCategory::Allocation,
            .reason    = ErrorReason::InvalidAllocation,
            .device_id = device_->device_id(),
            .operation = "graph_instance.bind_workspaces",
            .detail    = fmt::format("workspace count {} != required {}", workspaces.size(), plan_->artifact.workspace_sizes.size()),
        };
    }
    for (size_t index = 0; index < workspaces.size(); ++index) {
        const size_t required = plan_->artifact.workspace_sizes[index];
        if (required == 0) {
            continue;
        }
        if (!workspaces[index].valid() || workspaces[index].owner->device().get() != device_.get() ||
            workspaces[index].owner->pool() != MemoryPool::Ddr || workspaces[index].size_bytes < required) {
            return Xh2aError{
                .category        = ErrorCategory::Allocation,
                .reason          = ErrorReason::InvalidAllocation,
                .device_id       = device_->device_id(),
                .requested_bytes = required,
                .operation       = "graph_instance.bind_workspaces",
                .detail          = fmt::format("workspace[{}] invalid, wrong device/pool, or size {} < required {}", index,
                                               workspaces[index].size_bytes, required),
            };
        }
    }
    std::copy(workspaces.begin(), workspaces.end(), workspace_bindings_.begin());
    bindings_dirty_ = true;
    return {};
}

Xh2aError GraphInstance::validate_bindings() const {
    const auto check_owned = [&](const DeviceSlice &slice, std::string_view label) -> Xh2aError {
        if (!slice.owner || slice.owner->device().get() != device_.get() || slice.owner->pool() != MemoryPool::Ddr) {
            return Xh2aError{
                .category  = ErrorCategory::Layout,
                .reason    = ErrorReason::LayoutMismatch,
                .device_id = device_->device_id(),
                .operation = "graph_instance.validate_bindings",
                .detail    = fmt::format("{} belongs to another device or non-DDR pool", label),
            };
        }
        if (!slice.valid()) {
            return Xh2aError{
                .category      = ErrorCategory::Execution,
                .reason        = ErrorReason::ResetRequired,
                .device_health = device_->health(),
                .device_id     = device_->device_id(),
                .operation     = "graph_instance.validate_bindings",
                .detail        = fmt::format("{} belongs to an expired health_epoch", label),
            };
        }
        return {};
    };

    for (size_t index = 0; index < input_bound_.size(); ++index) {
        if (!input_bound_[index]) {
            return Xh2aError{
                .category  = ErrorCategory::Layout,
                .reason    = ErrorReason::PortUnbound,
                .device_id = device_->device_id(),
                .operation = "graph_instance.validate_bindings",
                .detail    = fmt::format("input port '{}' is not bound", plan_->artifact.inputs[index].name),
            };
        }
        const Xh2aError err = check_owned(input_bindings_[index], plan_->artifact.inputs[index].name);
        if (!err.ok()) {
            return err;
        }
    }
    for (size_t index = 0; index < output_bound_.size(); ++index) {
        if (!output_bound_[index]) {
            return Xh2aError{
                .category  = ErrorCategory::Layout,
                .reason    = ErrorReason::PortUnbound,
                .device_id = device_->device_id(),
                .operation = "graph_instance.validate_bindings",
                .detail    = fmt::format("output port '{}' is not bound", plan_->artifact.outputs[index].name),
            };
        }
        const Xh2aError err = check_owned(output_bindings_[index], plan_->artifact.outputs[index].name);
        if (!err.ok()) {
            return err;
        }
    }
    for (size_t index = 0; index < workspace_bindings_.size(); ++index) {
        if (plan_->artifact.workspace_sizes[index] == 0) {
            continue;
        }
        const Xh2aError err = check_owned(workspace_bindings_[index], "workspace");
        if (!err.ok()) {
            return err;
        }
    }

    // Reject intra-graph write hazards: output-output, input-output, and workspace-IO overlaps.
    for (size_t out_i = 0; out_i < output_bindings_.size(); ++out_i) {
        for (size_t out_j = out_i + 1; out_j < output_bindings_.size(); ++out_j) {
            if (output_bindings_[out_i].overlaps(output_bindings_[out_j])) {
                return Xh2aError{
                    .category  = ErrorCategory::Layout,
                    .reason    = ErrorReason::OverlapViolation,
                    .device_id = device_->device_id(),
                    .operation = "graph_instance.validate_bindings",
                    .detail    = fmt::format("outputs '{}' and '{}' overlap in device memory", plan_->artifact.outputs[out_i].name,
                                             plan_->artifact.outputs[out_j].name),
                };
            }
        }
        for (size_t in_i = 0; in_i < input_bindings_.size(); ++in_i) {
            if (output_bindings_[out_i].overlaps(input_bindings_[in_i])) {
                return Xh2aError{
                    .category  = ErrorCategory::Layout,
                    .reason    = ErrorReason::OverlapViolation,
                    .device_id = device_->device_id(),
                    .operation = "graph_instance.validate_bindings",
                    .detail    = fmt::format("output '{}' overlaps input '{}' in device memory", plan_->artifact.outputs[out_i].name,
                                             plan_->artifact.inputs[in_i].name),
                };
            }
        }
    }
    for (size_t ws_i = 0; ws_i < workspace_bindings_.size(); ++ws_i) {
        if (plan_->artifact.workspace_sizes[ws_i] == 0) {
            continue;
        }
        for (size_t in_i = 0; in_i < input_bindings_.size(); ++in_i) {
            if (workspace_bindings_[ws_i].overlaps(input_bindings_[in_i])) {
                return Xh2aError{
                    .category  = ErrorCategory::Layout,
                    .reason    = ErrorReason::OverlapViolation,
                    .device_id = device_->device_id(),
                    .operation = "graph_instance.validate_bindings",
                    .detail    = fmt::format("workspace[{}] overlaps input '{}'", ws_i, plan_->artifact.inputs[in_i].name),
                };
            }
        }
        for (size_t out_i = 0; out_i < output_bindings_.size(); ++out_i) {
            if (workspace_bindings_[ws_i].overlaps(output_bindings_[out_i])) {
                return Xh2aError{
                    .category  = ErrorCategory::Layout,
                    .reason    = ErrorReason::OverlapViolation,
                    .device_id = device_->device_id(),
                    .operation = "graph_instance.validate_bindings",
                    .detail    = fmt::format("workspace[{}] overlaps output '{}'", ws_i, plan_->artifact.outputs[out_i].name),
                };
            }
        }
    }
    return {};
}

Xh2aError GraphInstance::validate_resources() const {
    // Verify all device-resident resources belong to the current device health_epoch.
    for (const UploadedKernelSection &section : plan_->kernel_sections) {
        if (!section.buffer || section.buffer->device() != device_ || !section.buffer->valid()) {
            return Xh2aError{
                .category      = ErrorCategory::Execution,
                .reason        = ErrorReason::ResetRequired,
                .device_health = device_->health(),
                .device_id     = device_->device_id(),
                .operation     = "graph_instance.validate_resources",
                .detail        = "kernel buffer belongs to an expired health_epoch",
            };
        }
    }
    if ((plan_->ext_cfg_buffer && (plan_->ext_cfg_buffer->device() != device_ || !plan_->ext_cfg_buffer->valid())) ||
        (io_table_buf_.size_bytes() > 0 && !io_table_buf_.valid()) ||
        (weight_table_buf_.size_bytes() > 0 && !weight_table_buf_.valid()) ||
        (use_ddr_params_ && !ddr_param_buf_.valid())) {
        return Xh2aError{
            .category      = ErrorCategory::Execution,
            .reason        = ErrorReason::ResetRequired,
            .device_health = device_->health(),
            .device_id     = device_->device_id(),
            .operation     = "graph_instance.validate_resources",
            .detail        = "parameter or schedule buffer belongs to an expired health_epoch",
        };
    }
    for (const std::shared_ptr<DeviceBuffer> &arena : pinned_weight_arenas_) {
        if (!arena || arena->device() != device_ || !arena->valid()) {
            return Xh2aError{
                .category      = ErrorCategory::Execution,
                .reason        = ErrorReason::ResetRequired,
                .device_health = device_->health(),
                .device_id     = device_->device_id(),
                .operation     = "graph_instance.validate_resources",
                .detail        = "pinned weight arena belongs to an expired health_epoch",
            };
        }
    }

    return {};
}

Xh2aError GraphInstance::prepare_launch(int64_t run_round) {
    // Immutable allocations are pinned by the plan and instance. A reset invalidates all of them.
    if (device_->health_epoch() != resource_epoch_ || device_->health() == DeviceHealth::Lost) {
        return Xh2aError{
            .category      = ErrorCategory::Execution,
            .reason        = ErrorReason::ResetRequired,
            .device_health = device_->health(),
            .device_id     = device_->device_id(),
            .operation     = "graph_instance.prepare_launch",
            .detail        = "graph resources belong to an expired device epoch",
        };
    }
    if (bindings_dirty_) {
        const Xh2aError bind_error = validate_bindings();
        if (!bind_error.ok()) {
            return bind_error;
        }
    }

    const size_t io_count = input_bindings_.size() + output_bindings_.size();
    if (bindings_dirty_ && io_count > 0) {
        scratch_io_addrs_.resize(io_count);
        size_t cursor = 0;
        for (const DeviceSlice &slice : input_bindings_) {
            scratch_io_addrs_[cursor++] = slice.core_phy_addr().value;
        }
        for (const DeviceSlice &slice : output_bindings_) {
            scratch_io_addrs_[cursor++] = slice.core_phy_addr().value;
        }

        if (!io_table_uploaded_ || scratch_io_addrs_ != uploaded_io_addrs_) {
            // Invalidate before H2D so a partial upload failure can never be mistaken for a clean prior state.
            io_table_uploaded_ = false;
            const Xh2aError dma_err =
                device_->transfer_h2d(scratch_io_addrs_.data(), io_table_buf_.global_addr(), scratch_io_addrs_.size() * sizeof(uint64_t));
            if (!dma_err.ok()) {
                return dma_err;
            }
            uploaded_io_addrs_ = scratch_io_addrs_;
            io_table_uploaded_ = true;
            device_->record_param_upload(true);
        } else {
            device_->record_param_upload(false);
        }
    } else if (io_count > 0) {
        device_->record_param_upload(false);
    }

    bool top_param_dirty = false;
    auto *mutable_params = tcim::binary::GetMutableParams(&param_buf_[param_offset_]);
    if (bindings_dirty_ && !workspace_bindings_.empty() && mutable_params->workspaces()) {
        scratch_ws_addrs_.resize(workspace_bindings_.size());
        for (size_t index = 0; index < workspace_bindings_.size(); ++index) {
            scratch_ws_addrs_[index] = workspace_bindings_[index].core_phy_addr().value;
        }
        if (scratch_ws_addrs_ != uploaded_workspace_addrs_) {
            const auto *ws_arr = mutable_params->workspaces()->payload_as_U64Array();
            auto *ws_data      = const_cast<uint64_t *>(ws_arr->data()->data());
            std::memcpy(ws_data, scratch_ws_addrs_.data(), scratch_ws_addrs_.size() * sizeof(uint64_t));
            uploaded_workspace_addrs_ = scratch_ws_addrs_;
            top_param_dirty           = true;
        }
    }

    if (run_round != last_run_round_) {
        mutable_params->mutable_config()->mutate_run_round(run_round);
        last_run_round_ = run_round;
        top_param_dirty = true;
    }

    if (top_param_dirty) {
        update_param_checksum();
        ddr_param_uploaded_ = false;
    }

    const size_t param_bytes = param_buf_.size() * sizeof(uint64_t);
    if (use_ddr_params_ && !ddr_param_uploaded_) {
        const Xh2aError dma_err = device_->transfer_h2d(param_buf_.data(), ddr_param_buf_.global_addr(), param_bytes);
        if (!dma_err.ok()) {
            return dma_err;
        }
        ddr_param_uploaded_ = true;
    }

    bindings_dirty_ = false;
    return {};
}

void GraphInstance::snapshot_workload(uint64_t explicit_workload) noexcept {
    // Each session owns its launch descriptors until sync(). Consume host observations once,
    // since a device alias can update the input between submissions without another set_input.
    const auto observed = std::exchange(pending_workload_, 0);
    submitted_workload_ = explicit_workload ? explicit_workload : observed;
    if (plan_->profile.buckets.empty()) {
        return;
    }
    const auto total_us = static_cast<uint32_t>(plan_->profile.timeout_for(submitted_workload_).count() * 1000);
    for (size_t index = 0; index < kernels_.size(); ++index) {
        kernels_[index].timeout_us = total_us ? kernel_timeout_share(total_us, kernels_.size(), index) : plan_->kernel_templates[index].timeout_us;
    }
}

Xh2aError GraphInstance::execute(int64_t run_round, uint32_t timeout_us, uint32_t core_mask, GroupDiagnostics *out_diagnostics) {
    const Xh2aError prep_err = prepare_launch(run_round);
    if (!prep_err.ok()) {
        return prep_err;
    }
    const uint32_t effective_mask = core_mask != 0 ? core_mask : static_cast<uint32_t>(plan_->artifact.core_mask);
    GroupDiagnostics local;
    if (!plan_->sample_label.empty() && !out_diagnostics) {
        out_diagnostics = &local;
    }
    auto result = device_->execute_group(kernels_, timeout_us, effective_mask, out_diagnostics);
    if (result.ok() && !plan_->sample_label.empty()) {
        XH2_LOG_INFO("xh2a.execution_sample graph={} workload={} group_wait_ns={} timeout_us={}", plan_->sample_label, submitted_workload_,
                        out_diagnostics->wait_ns, out_diagnostics->timeout_us);
    }
    return result;
}

bool GraphInstance::can_execute_batch(std::span<GraphInstance *const> instances) noexcept {
    if (instances.empty() || !instances.front() || instances.front()->kernels_.empty()) {
        return false;
    }
    const GraphInstance &leader = *instances.front();
    size_t kernel_count         = 0;
    size_t param_bytes          = 0;
    for (const GraphInstance *instance : instances) {
        if (!instance || instance->kernels_.empty() || instance->device_ != leader.device_ ||
            instance->plan_->artifact.core_mask != leader.plan_->artifact.core_mask || instance->kernels_.size() > MAX_KERNELS_PER_GROUP - kernel_count) {
            return false;
        }
        kernel_count += instance->kernels_.size();
        for (const KernelLaunchSpec &kernel : instance->kernels_) {
            if (!kernel.compatible_with(leader.kernels_.front()) || kernel.param_size > MAX_GROUP_PARAM_BYTES - param_bytes) {
                return false;
            }
            param_bytes += kernel.param_size;
        }
    }
    return true;
}

Xh2aError GraphInstance::execute_batch(std::span<GraphInstance *const> instances, std::vector<KernelLaunchSpec> &kernels,
                                       int64_t run_round, uint32_t timeout_us, uint32_t core_mask, GroupDiagnostics *out_diagnostics) {
    if (instances.empty()) {
        return {};
    }
    if (!instances[0]) {
        return Xh2aError{
            .category  = ErrorCategory::Execution,
            .reason    = ErrorReason::ParamLimitExceeded,
            .operation = "graph_instance.execute_batch",
            .detail    = "null leader GraphInstance in execute_batch",
        };
    }
    const std::shared_ptr<Xh2aDevice> &device = instances[0]->device();
    const uint32_t leader_plan_mask           = static_cast<uint32_t>(instances[0]->plan().artifact.core_mask);
    kernels.clear();
    kernels.reserve(instances.size());
    bool log_group = false;
    for (GraphInstance *instance : instances) {
        if (!instance || instance->device().get() != device.get()) {
            return Xh2aError{
                .category  = ErrorCategory::Execution,
                .reason    = ErrorReason::ParamLimitExceeded,
                .device_id = device->device_id(),
                .operation = "graph_instance.execute_batch",
                .detail    = "all batched instances must belong to the same Xh2aDevice",
            };
        }
        if (core_mask == 0 && static_cast<uint32_t>(instance->plan().artifact.core_mask) != leader_plan_mask) {
            return Xh2aError{
                .category  = ErrorCategory::Execution,
                .reason    = ErrorReason::ParamLimitExceeded,
                .device_id = device->device_id(),
                .operation = "graph_instance.execute_batch",
                .detail    = "batched instances have conflicting artifact core_mask values",
            };
        }
        instance->snapshot_workload();
        log_group |= !instance->plan_->sample_label.empty();
        const Xh2aError prep_err = instance->prepare_launch(run_round);
        if (!prep_err.ok()) {
            return prep_err;
        }
        kernels.insert(kernels.end(), instance->kernels_.begin(), instance->kernels_.end());
    }
    const uint32_t effective_mask = core_mask != 0 ? core_mask : leader_plan_mask;
    GroupDiagnostics local;
    if (log_group && !out_diagnostics) {
        out_diagnostics = &local;
    }
    auto result = device->execute_group(kernels, timeout_us, effective_mask, out_diagnostics);
    if (result.ok() && log_group) {
        XH2_LOG_INFO("xh2a.group_sample graphs={} group_wait_ns={} timeout_us={}", instances.size(), out_diagnostics->wait_ns, out_diagnostics->timeout_us);
    }
    return result;
}

} // namespace tiiny::xh2
