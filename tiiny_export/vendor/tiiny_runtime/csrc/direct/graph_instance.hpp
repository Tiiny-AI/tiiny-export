#pragma once

#include "artifact.hpp"
#include "logging.hpp"
#include "device.hpp"
#include "error.hpp"
#include "layout.hpp"
#include "weight_store.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace tiiny::xh2 {

struct LaunchPlan {
    HmmArtifact artifact;
    std::vector<UploadedKernelSection> kernel_sections;
    std::vector<KernelLaunchSpec> kernel_templates;
    std::shared_ptr<DeviceBuffer> ext_cfg_buffer;
    std::unordered_map<std::string, size_t> input_index;
    std::unordered_map<std::string, size_t> output_index;

    GraphProfile profile;
    std::string sample_label;
    size_t workload_input = SIZE_MAX;

    void set_timeout(uint32_t total_us);
    void configure_profile(const GraphProfile &entry, std::string label);

    static Xh2aError prepare(const std::shared_ptr<Xh2aDevice> &device, KernelCache &kernel_cache, HmmArtifact artifact,
                             std::shared_ptr<LaunchPlan> &out_plan);
};

class BoundedDeviceQueue {
public:
    // One reusable task per execution session. A result must be consumed before resubmission.
    class Task {
        friend class BoundedDeviceQueue;

        std::function<Xh2aError()> work_;
        ExecutionScope::Deadline deadline_ = ExecutionScope::Deadline::max();
        std::atomic<bool> pending_{false};
        std::mutex mutex_;
        std::condition_variable completed_;
        bool ready_ = false;
        Xh2aError result_;

    public:
        explicit Task(std::function<Xh2aError()> work) : work_(std::move(work)) {}

        bool pending() const noexcept {
            return pending_.load();
        }

        Xh2aError wait();
    };

private:
    bool stop_ = false;
    std::mutex mutex_;
    std::condition_variable cv_not_empty_;
    std::condition_variable cv_not_full_;
    std::vector<std::shared_ptr<Task>> slots_;
    size_t head_  = 0;
    size_t count_ = 0;
    std::thread worker_;

public:
    explicit BoundedDeviceQueue(size_t capacity = 16);
    ~BoundedDeviceQueue() noexcept;

    BoundedDeviceQueue(const BoundedDeviceQueue &)            = delete;
    BoundedDeviceQueue &operator=(const BoundedDeviceQueue &) = delete;

    void submit(const std::shared_ptr<Task> &task);

private:
    void worker_loop();
};

class GraphInstance {
private:
    std::shared_ptr<Xh2aDevice> device_;
    std::shared_ptr<LaunchPlan> plan_;
    std::shared_ptr<WeightStore> weight_store_;
    std::vector<std::shared_ptr<DeviceBuffer>> pinned_weight_arenas_;
    bool use_ddr_params_ = false;

    std::vector<DeviceSlice> input_bindings_;
    std::vector<DeviceSlice> output_bindings_;
    std::vector<DeviceSlice> workspace_bindings_;
    std::vector<bool> input_bound_;
    std::vector<bool> output_bound_;
    uint64_t resource_epoch_ = 0;
    bool bindings_dirty_ = true;
    std::vector<KernelLaunchSpec> kernels_;
    uint64_t pending_workload_   = 0;
    uint64_t submitted_workload_ = 0;

    // Device pointer tables & serialized FlatBuffer params.
    DeviceBuffer io_table_buf_;
    DeviceBuffer weight_table_buf_;
    DeviceBuffer ddr_param_buf_;
    std::vector<uint64_t> param_buf_;
    size_t param_offset_ = 0;

    // Dirty tracking: invalidated before H2D and only committed after H2D succeeds.
    std::vector<uint64_t> uploaded_io_addrs_;
    std::vector<uint64_t> uploaded_workspace_addrs_;
    std::vector<uint64_t> scratch_io_addrs_;
    std::vector<uint64_t> scratch_ws_addrs_;
    bool io_table_uploaded_  = false;
    bool ddr_param_uploaded_ = false;
    int64_t last_run_round_  = 1;

public:
    GraphInstance() = default;

    static Xh2aError instantiate(const std::shared_ptr<Xh2aDevice> &device, const std::shared_ptr<LaunchPlan> &plan,
                                 const std::shared_ptr<WeightStore> &weight_store, std::span<const DeviceSlice> workspaces,
                                 bool use_ddr_params, std::unique_ptr<GraphInstance> &out_instance);

    const std::shared_ptr<Xh2aDevice> &device() const noexcept {
        return device_;
    }

    const LaunchPlan &plan() const noexcept {
        return *plan_;
    }

    bool use_ddr_params() const noexcept {
        return use_ddr_params_;
    }

    Xh2aError bind_input(size_t index, const DeviceSlice &slice);
    Xh2aError bind_input(const std::string &name, const DeviceSlice &slice);
    Xh2aError bind_output(size_t index, const DeviceSlice &slice);
    Xh2aError bind_output(const std::string &name, const DeviceSlice &slice);
    Xh2aError bind_workspaces(std::span<const DeviceSlice> workspaces);

    void unbind_input(size_t index) noexcept;
    void unbind_output(size_t index) noexcept;

    bool is_input_bound(size_t index) const noexcept {
        return index < input_bound_.size() && input_bound_[index];
    }

    bool is_output_bound(size_t index) const noexcept {
        return index < output_bound_.size() && output_bound_[index];
    }

    const DeviceSlice &input_slice(size_t index) const {
        return input_bindings_.at(index);
    }

    const DeviceSlice &output_slice(size_t index) const {
        return output_bindings_.at(index);
    }

    void record_workload(size_t index, uint64_t value) noexcept {
        if (index == plan_->workload_input) {
            pending_workload_ = value;
        }
    }

    void snapshot_workload(uint64_t explicit_workload = 0) noexcept;

    // Synchronous single-graph execution (zero background threads).
    Xh2aError execute(int64_t run_round = 1, uint32_t timeout_us = 0, uint32_t core_mask = 0,
                      GroupDiagnostics *out_diagnostics = nullptr);

    static bool can_execute_batch(std::span<GraphInstance *const> instances) noexcept;

    // Multi-graph single-group batch execution (requires matching topology and <= 1 MiB params).
    static Xh2aError execute_batch(std::span<GraphInstance *const> instances, std::vector<KernelLaunchSpec> &kernels, int64_t run_round = 1,
                                   uint32_t timeout_us = 0, uint32_t core_mask = 0,
                                   GroupDiagnostics *out_diagnostics = nullptr);

private:
    Xh2aError build_initial_params(const std::vector<uint64_t> &weight_phy_addrs);
    Xh2aError validate_resources() const;
    Xh2aError prepare_launch(int64_t run_round);
    Xh2aError validate_bindings() const;
    void update_param_checksum() noexcept;
};

} // namespace tiiny::xh2
