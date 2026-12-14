#include "artifact.hpp"

#include "binary_dtype.hpp"
#include "mapped_file.hpp"
#include "logging.hpp"

#include <cerrno>
#include <cstring>
#include <elf.h>
#include <flatbuffers/tcim_binary.h>
#include <numeric>
#include <sys/stat.h>

namespace tiiny::xh2 {

namespace {

uint64_t fnv1a_64(const uint8_t *data, size_t size) noexcept {
    uint64_t hash = 14695981039346656037ULL;
    for (size_t index = 0; index < size; ++index) {
        hash ^= static_cast<uint64_t>(data[index]);
        hash *= 1099511628211ULL;
    }
    return hash;
}

std::vector<int64_t> compute_contiguous_strides(const std::vector<int64_t> &shape, size_t elem_bytes) {
    std::vector<int64_t> strides(shape.size(), 0);
    int64_t running = static_cast<int64_t>(elem_bytes);
    for (int index = static_cast<int>(shape.size()) - 1; index >= 0; --index) {
        strides[index] = running;
        running *= shape[index];
    }
    return strides;
}

template<typename ElfEhdr, typename ElfShdr>
Xh2aError parse_elf_sections_impl(std::span<const uint8_t> elf_bytes, const std::string &model_name,
                                  std::vector<KernelSectionRef> &out_sections) {
    if (elf_bytes.size() < sizeof(ElfEhdr)) {
        return Xh2aError{
            .category  = ErrorCategory::Load,
            .reason    = ErrorReason::FormatInvalid,
            .operation = "artifact.parse_elf",
            .detail    = "ELF header truncated",
        };
    }
    ElfEhdr ehdr{};
    std::memcpy(&ehdr, elf_bytes.data(), sizeof(ElfEhdr));
    if (ehdr.e_shoff == 0 || ehdr.e_shnum == 0 || ehdr.e_shentsize < sizeof(ElfShdr)) {
        return Xh2aError{
            .category  = ErrorCategory::Load,
            .reason    = ErrorReason::FormatInvalid,
            .operation = "artifact.parse_elf",
            .detail    = "ELF missing section header table",
        };
    }
    if (ehdr.e_shoff > elf_bytes.size() || ehdr.e_shstrndx >= ehdr.e_shnum) {
        return Xh2aError{
            .category  = ErrorCategory::Load,
            .reason    = ErrorReason::FormatInvalid,
            .operation = "artifact.parse_elf",
            .detail    = "ELF section table offset or shstrndx out of bounds",
        };
    }
    const uint64_t sh_table_bytes = static_cast<uint64_t>(ehdr.e_shnum) * ehdr.e_shentsize;
    if (sh_table_bytes > elf_bytes.size() - ehdr.e_shoff) {
        return Xh2aError{
            .category  = ErrorCategory::Load,
            .reason    = ErrorReason::FormatInvalid,
            .operation = "artifact.parse_elf",
            .detail    = "ELF section table size out of bounds",
        };
    }

    ElfShdr str_shdr{};
    std::memcpy(&str_shdr, elf_bytes.data() + ehdr.e_shoff + static_cast<uint64_t>(ehdr.e_shstrndx) * ehdr.e_shentsize, sizeof(ElfShdr));
    if (str_shdr.sh_offset > elf_bytes.size() || str_shdr.sh_size > elf_bytes.size() - str_shdr.sh_offset) {
        return Xh2aError{
            .category  = ErrorCategory::Load,
            .reason    = ErrorReason::FormatInvalid,
            .operation = "artifact.parse_elf",
            .detail    = "ELF shstrtab out of bounds",
        };
    }
    const char *shstrtab    = reinterpret_cast<const char *>(elf_bytes.data() + str_shdr.sh_offset);
    const size_t shstr_size = static_cast<size_t>(str_shdr.sh_size);

    for (uint16_t index = 0; index < ehdr.e_shnum; ++index) {
        ElfShdr shdr{};
        std::memcpy(&shdr, elf_bytes.data() + ehdr.e_shoff + static_cast<uint64_t>(index) * ehdr.e_shentsize, sizeof(ElfShdr));
        // TCIM InitKernel checks sec->get_type() == STT_OBJECT (1), which equals SHT_PROGBITS (1).
        if (shdr.sh_type != SHT_PROGBITS || shdr.sh_size == 0) {
            continue;
        }
        if (shdr.sh_offset > elf_bytes.size() || shdr.sh_size > elf_bytes.size() - shdr.sh_offset || shdr.sh_name >= shstr_size) {
            return Xh2aError{
                .category  = ErrorCategory::Load,
                .reason    = ErrorReason::FormatInvalid,
                .operation = "artifact.parse_elf",
                .detail    = fmt::format("ELF section {} out of bounds", index),
            };
        }
        const char *name_ptr  = shstrtab + shdr.sh_name;
        const size_t max_len  = shstr_size - shdr.sh_name;
        const size_t name_len = ::strnlen(name_ptr, max_len);
        std::string sec_name(name_ptr, name_len);
        const uint8_t *sec_data = elf_bytes.data() + shdr.sh_offset;
        const size_t sec_size   = static_cast<size_t>(shdr.sh_size);

        KernelSectionRef ref{
            .name         = std::move(sec_name),
            .content_hash = fnv1a_64(sec_data, sec_size),
            .bytes        = std::vector<uint8_t>(sec_data, sec_data + sec_size),
            .is_entry     = false,
        };
        ref.is_entry = (ref.name.find(model_name) != std::string::npos) || (ref.name.find("kernel_entry") != std::string::npos);
        out_sections.push_back(std::move(ref));
    }
    return {};
}

Xh2aError parse_elf_sections(std::span<const uint8_t> elf_bytes, const std::string &model_name,
                             std::vector<KernelSectionRef> &out_sections) {
    if (elf_bytes.size() < EI_NIDENT || elf_bytes[EI_MAG0] != ELFMAG0 || elf_bytes[EI_MAG1] != ELFMAG1 || elf_bytes[EI_MAG2] != ELFMAG2 ||
        elf_bytes[EI_MAG3] != ELFMAG3) {
        return Xh2aError{
            .category  = ErrorCategory::Load,
            .reason    = ErrorReason::FormatInvalid,
            .operation = "artifact.parse_elf",
            .detail    = "invalid ELF magic in kernel blob",
        };
    }
    if (elf_bytes[EI_DATA] != ELFDATA2LSB) {
        return Xh2aError{
            .category  = ErrorCategory::Load,
            .reason    = ErrorReason::VersionIncompatible,
            .operation = "artifact.parse_elf",
            .detail    = fmt::format("unsupported ELF endianness {}", static_cast<int>(elf_bytes[EI_DATA])),
        };
    }
    if (elf_bytes[EI_CLASS] == ELFCLASS64) {
        return parse_elf_sections_impl<Elf64_Ehdr, Elf64_Shdr>(elf_bytes, model_name, out_sections);
    }
    if (elf_bytes[EI_CLASS] == ELFCLASS32) {
        return parse_elf_sections_impl<Elf32_Ehdr, Elf32_Shdr>(elf_bytes, model_name, out_sections);
    }
    return Xh2aError{
        .category  = ErrorCategory::Load,
        .reason    = ErrorReason::FormatInvalid,
        .operation = "artifact.parse_elf",
        .detail    = fmt::format("unsupported ELF class {}", static_cast<int>(elf_bytes[EI_CLASS])),
    };
}

Xh2aError parse_tensor_layout(const tcim::binary::TensorInfo &fb_tensor, const tcim::binary::TensorQuant *quant, LayoutDesc &out_layout) {
    if (!fb_tensor.name()) {
        return Xh2aError{
            .category  = ErrorCategory::Load,
            .reason    = ErrorReason::FormatInvalid,
            .operation = "artifact.parse_tensor",
            .detail    = "unnamed tensor in HMM",
        };
    }
    const uint64_t hmfp_sub_type = quant ? quant->hmfp_sub_type() : 0;
    const auto dtype             = binary_dtype(fb_tensor.dtype(), hmfp_sub_type);
    if (!dtype) {
        return Xh2aError{
            .category  = ErrorCategory::Load,
            .reason    = ErrorReason::UnsupportedLayout,
            .operation = "artifact.parse_tensor",
            .detail    = fmt::format("unsupported dtype for tensor '{}'", fb_tensor.name()->str()),
        };
    }

    const size_t elem_bytes = fb_tensor.dtype()->bits() / 8;
    std::vector<int64_t> shape;
    if (const auto *fb_shape = fb_tensor.shape()) {
        shape.assign(fb_shape->begin(), fb_shape->end());
    }
    std::vector<int64_t> strides;
    if (const auto *fb_stride = fb_tensor.stride(); fb_stride && fb_stride->size() > 0) {
        strides.assign(fb_stride->begin(), fb_stride->end());
    }
    const std::vector<int64_t> contig_strides = compute_contiguous_strides(shape, elem_bytes);
    const bool is_contiguous                  = strides.empty() || byte_strides_compatible(shape, strides, contig_strides);
    if (strides.empty()) {
        strides = contig_strides;
    }

    size_t mem_size = 0;
    if (fb_tensor.dsize() > 0) {
        mem_size = static_cast<size_t>(fb_tensor.dsize());
    } else {
        size_t count = 1;
        for (const int64_t dim : shape) {
            if (dim < 0) {
                return Xh2aError{
                    .category  = ErrorCategory::Load,
                    .reason    = ErrorReason::FormatInvalid,
                    .operation = "artifact.parse_tensor",
                    .detail    = fmt::format("dynamic tensor '{}' missing dsize", fb_tensor.name()->str()),
                };
            }
            count *= static_cast<size_t>(dim);
        }
        mem_size = count * elem_bytes;
    }

    QuantMeta quant_meta{};
    if (quant) {
        quant_meta.hmfp_sub_type = hmfp_sub_type;
        if (const auto *scales = quant->scale()) {
            quant_meta.scales.assign(scales->begin(), scales->end());
        }
        if (const auto *zeros = quant->zero_point()) {
            quant_meta.zero_points.assign(zeros->begin(), zeros->end());
        }
        if (const auto *block = quant->block_shape()) {
            quant_meta.block_shape.assign(block->begin(), block->end());
        }
    }

    out_layout = LayoutDesc{
        .name          = fb_tensor.name()->str(),
        .format        = static_cast<int32_t>(fb_tensor.format()),
        .native_dtype  = static_cast<int32_t>(*dtype),
        .logical_dtype = logical_dtype(*dtype),
        .elem_bytes    = elem_bytes,
        .shape         = std::move(shape),
        .byte_strides  = std::move(strides),
        .mem_size      = mem_size,
        .contiguous    = is_contiguous,
        .quant         = std::move(quant_meta),
    };
    return {};
}

} // namespace

Xh2aError HmmArtifact::parse_file(const std::filesystem::path &path, HmmArtifact &out_artifact) {
    const ReadOnlyFile file(path);
    if (file.get() < 0) {
        return Xh2aError{
            .category    = ErrorCategory::Load,
            .reason      = ErrorReason::FormatInvalid,
            .ioctl_errno = errno,
            .operation   = "artifact.open_file",
            .detail      = fmt::format("cannot open {}", path.string()),
        };
    }
    struct stat file_stat{};
    if (::fstat(file.get(), &file_stat) != 0 || file_stat.st_size <= 0) {
        return Xh2aError{
            .category    = ErrorCategory::Load,
            .reason      = ErrorReason::FormatInvalid,
            .ioctl_errno = errno,
            .operation   = "artifact.stat_file",
            .detail      = fmt::format("invalid file size for {}", path.string()),
        };
    }
    const ReadOnlyMapping mapped(file.get(), static_cast<size_t>(file_stat.st_size));
    if (!mapped.valid()) {
        return Xh2aError{
            .category    = ErrorCategory::Load,
            .reason      = ErrorReason::FormatInvalid,
            .ioctl_errno = errno,
            .operation   = "artifact.mmap_file",
            .detail      = fmt::format("mmap failed for {}", path.string()),
        };
    }
    return parse_memory(mapped.bytes(), path.string(), out_artifact);
}

Xh2aError HmmArtifact::parse_memory(std::span<const uint8_t> bytes, std::string_view label, HmmArtifact &out_artifact) {
    out_artifact = {};
    tcim::binary::ModelManager manager;
    if (manager.Load(bytes.data(), bytes.size()) != tcim::Status::OK || !manager.operator->()) {
        return Xh2aError{
            .category  = ErrorCategory::Load,
            .reason    = ErrorReason::FormatInvalid,
            .operation = "artifact.parse_memory",
            .detail    = fmt::format("ModelManager::Load failed for {}", label),
        };
    }

    const tcim::binary::Model *model = manager.operator->();
    out_artifact.model_name          = model->model_name() ? model->model_name()->str() : std::string(label);
    out_artifact.backend_name        = manager.GetBackendName();
    out_artifact.compatibility       = manager.GetCompatibilityVersion();
    out_artifact.model_version       = model->header() ? model->header()->version() : 0;
    if (!out_artifact.backend_name.empty() && out_artifact.backend_name != "Xh2HalBackend" && out_artifact.backend_name != "xh2" &&
        out_artifact.backend_name != "xh2a" && out_artifact.backend_name != "XH2A") {
        return Xh2aError{
            .category  = ErrorCategory::Load,
            .reason    = ErrorReason::VersionIncompatible,
            .operation = "artifact.check_target",
            .detail    = fmt::format("unsupported xh2a target backend '{}'", out_artifact.backend_name),
        };
    }
    if (!out_artifact.compatibility.empty() && out_artifact.compatibility != "cv0" && out_artifact.compatibility != "cv1" &&
        out_artifact.compatibility != "cv2") {
        return Xh2aError{
            .category  = ErrorCategory::Load,
            .reason    = ErrorReason::VersionIncompatible,
            .operation = "artifact.check_compatibility",
            .detail    = fmt::format("unknown compatibility version '{}'", out_artifact.compatibility),
        };
    }
    if (const tcim::binary::ModelConfig *cfg = model->config()) {
        out_artifact.core_mask     = cfg->core_mask();
        out_artifact.is_pack_inout = cfg->is_pack_inout();
        if (cfg->core_num() > 0) {
            out_artifact.core_num = static_cast<uint32_t>(cfg->core_num());
        }
        if (cfg->tile_num() > 0) {
            out_artifact.tile_num = static_cast<uint32_t>(cfg->tile_num());
        }
    }

    std::unordered_map<std::string, const tcim::binary::TensorQuant *> quant_map;
    if (const auto *quants = model->quant_info()) {
        for (const tcim::binary::TensorQuant *quant : *quants) {
            if (quant && quant->name()) {
                quant_map.emplace(quant->name()->str(), quant);
            }
        }
    }

    if (const auto *inputs = model->inputs()) {
        out_artifact.inputs.reserve(inputs->size());
        for (const tcim::binary::TensorInfo *tensor : *inputs) {
            if (!tensor) {
                continue;
            }
            const auto quant_it = tensor->name() ? quant_map.find(tensor->name()->str()) : quant_map.end();
            LayoutDesc layout{};
            const Xh2aError err = parse_tensor_layout(*tensor, quant_it == quant_map.end() ? nullptr : quant_it->second, layout);
            if (!err.ok()) {
                return err;
            }
            out_artifact.inputs.push_back(std::move(layout));
        }
    }

    if (const auto *outputs = model->outputs()) {
        out_artifact.outputs.reserve(outputs->size());
        for (const tcim::binary::TensorInfo *tensor : *outputs) {
            if (!tensor) {
                continue;
            }
            const auto quant_it = tensor->name() ? quant_map.find(tensor->name()->str()) : quant_map.end();
            LayoutDesc layout{};
            const Xh2aError err = parse_tensor_layout(*tensor, quant_it == quant_map.end() ? nullptr : quant_it->second, layout);
            if (!err.ok()) {
                return err;
            }
            out_artifact.outputs.push_back(std::move(layout));
        }
    }

    if (const auto *workspaces = model->workspaces()) {
        out_artifact.workspace_sizes.reserve(workspaces->size());
        for (const auto *workspace : *workspaces) {
            out_artifact.workspace_sizes.push_back(workspace ? static_cast<size_t>(workspace->size()) : 0);
        }
    }

    const uint8_t *raw_ptr = manager.GetRawData();
    const uint64_t raw_base =
        (raw_ptr && raw_ptr >= bytes.data() && raw_ptr <= bytes.data() + bytes.size())
            ? static_cast<uint64_t>(raw_ptr - bytes.data())
            : 0ULL;
    if (const auto *weights = model->weights()) {
        for (const auto *weight : *weights) {
            if (!weight || weight->type() == tcim::binary::BinaryType_CUSTOM || !weight->headers()) {
                continue;
            }
            const uint64_t payload_base =
                (weight->data() && weight->data()->data() >= bytes.data() &&
                 weight->data()->data() <= bytes.data() + bytes.size())
                    ? static_cast<uint64_t>(weight->data()->data() - bytes.data())
                    : raw_base;
            for (const auto *header : *weight->headers()) {
                if (!header) {
                    continue;
                }
                const bool stripped = header->offset() == STRIPPED_WEIGHT_OFFSET_MARKER;
                out_artifact.weights.push_back(WeightRef{
                    .hash        = header->hash(),
                    .file_offset = stripped ? STRIPPED_WEIGHT_OFFSET_MARKER : (payload_base + header->offset()),
                    .size_bytes  = static_cast<size_t>(header->size()),
                    .is_stripped = stripped,
                });
            }
        }
    }

    if (!model->kernels() || model->kernels()->size() == 0) {
        return Xh2aError{
            .category  = ErrorCategory::Load,
            .reason    = ErrorReason::FormatInvalid,
            .operation = "artifact.parse_kernels",
            .detail    = fmt::format("HMM '{}' contains no kernels", label),
        };
    }

    for (const tcim::binary::Binary *kernel_blob : *model->kernels()) {
        if (!kernel_blob || !kernel_blob->data()) {
            continue;
        }
        const std::span<const uint8_t> elf_span(kernel_blob->data()->data(), kernel_blob->data()->size());
        const Xh2aError elf_err = parse_elf_sections(elf_span, out_artifact.model_name, out_artifact.kernel_sections);
        if (!elf_err.ok()) {
            return elf_err;
        }
    }

    bool has_entry = false;
    for (const KernelSectionRef &section : out_artifact.kernel_sections) {
        if (section.is_entry) {
            has_entry = true;
            break;
        }
    }
    if (!has_entry) {
        return Xh2aError{
            .category  = ErrorCategory::Load,
            .reason    = ErrorReason::FormatInvalid,
            .operation = "artifact.parse_kernels",
            .detail    = fmt::format("HMM '{}' has no kernel entry section", label),
        };
    }
    return {};
}

size_t HmmArtifact::total_workspace_bytes() const noexcept {
    return std::accumulate(workspace_sizes.begin(), workspace_sizes.end(), size_t{0});
}

size_t HmmArtifact::total_input_bytes() const noexcept {
    size_t total = 0;
    for (const LayoutDesc &input : inputs) {
        total += input.mem_size;
    }
    return total;
}

size_t HmmArtifact::total_output_bytes() const noexcept {
    size_t total = 0;
    for (const LayoutDesc &output : outputs) {
        total += output.mem_size;
    }
    return total;
}

size_t KernelCache::CacheKeyHash::operator()(const CacheKey &key) const noexcept {
    size_t hash = std::hash<int32_t>{}(key.device_id);
    hash ^= std::hash<uint64_t>{}(key.health_epoch) + 0x9e3779b97f4a7c15ULL + (hash << 6) + (hash >> 2);
    hash ^= std::hash<uint64_t>{}(key.content_hash) + 0x9e3779b97f4a7c15ULL + (hash << 6) + (hash >> 2);
    hash ^= std::hash<size_t>{}(key.size_bytes) + 0x9e3779b97f4a7c15ULL + (hash << 6) + (hash >> 2);
    hash ^= std::hash<std::string>{}(key.section_name) + 0x9e3779b97f4a7c15ULL + (hash << 6) + (hash >> 2);
    return hash;
}

Xh2aError KernelCache::upload_or_reuse(const std::shared_ptr<Xh2aDevice> &device, const HmmArtifact &artifact,
                                       std::vector<UploadedKernelSection> &out_sections) {
    out_sections.clear();
    out_sections.reserve(artifact.kernel_sections.size());
    const int32_t dev_id     = device->device_id();
    const uint64_t dev_epoch = device->health_epoch();

    for (const KernelSectionRef &section : artifact.kernel_sections) {
        const CacheKey key{
            .device_id    = dev_id,
            .health_epoch = dev_epoch,
            .content_hash = section.content_hash,
            .size_bytes   = section.bytes.size(),
            .section_name = section.name,
        };
        std::shared_ptr<DeviceBuffer> cached;
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            for (auto it = entries_.begin(); it != entries_.end();) {
                const std::shared_ptr<DeviceBuffer> existing = it->second.lock();
                if (!existing || !existing->valid() || (it->first.device_id == dev_id && it->first.health_epoch != dev_epoch)) {
                    it = entries_.erase(it);
                } else {
                    ++it;
                }
            }
            const auto found = entries_.find(key);
            if (found != entries_.end()) {
                std::shared_ptr<DeviceBuffer> existing = found->second.lock();
                if (existing && existing->valid()) {
                    cached = std::move(existing);
                }
            }
        }

        if (!cached) {
            auto buffer               = std::make_shared<DeviceBuffer>();
            const Xh2aError alloc_err = device->allocate(MemoryPool::Ddr, section.bytes.size(), *buffer);
            if (!alloc_err.ok()) {
                return alloc_err;
            }
            const Xh2aError dma_err = device->transfer_h2d(section.bytes.data(), buffer->global_addr(), section.bytes.size());
            if (!dma_err.ok()) {
                return dma_err;
            }
            const std::lock_guard<std::mutex> lock(mutex_);
            const auto found = entries_.find(key);
            if (found != entries_.end()) {
                if (std::shared_ptr<DeviceBuffer> existing = found->second.lock(); existing && existing->valid()) {
                    cached = std::move(existing);
                }
            }
            if (!cached) {
                entries_[key] = buffer;
                cached        = std::move(buffer);
            }
        }

        out_sections.push_back(UploadedKernelSection{
            .name     = section.name,
            .buffer   = std::move(cached),
            .is_entry = section.is_entry,
        });
    }
    return {};
}

void KernelCache::clear_for_device(int32_t device_id) noexcept {
    const std::lock_guard<std::mutex> lock(mutex_);
    for (auto it = entries_.begin(); it != entries_.end();) {
        if (it->first.device_id == device_id) {
            it = entries_.erase(it);
        } else {
            ++it;
        }
    }
}

void KernelCache::clear() noexcept {
    const std::lock_guard<std::mutex> lock(mutex_);
    entries_.clear();
}

size_t KernelCache::size() const noexcept {
    const std::lock_guard<std::mutex> lock(mutex_);
    size_t live_count = 0;
    for (const auto &[key, weak_buf] : entries_) {
        (void)key;
        if (const std::shared_ptr<DeviceBuffer> buf = weak_buf.lock(); buf && buf->valid()) {
            ++live_count;
        }
    }
    return live_count;
}

} // namespace tiiny::xh2
