#pragma once
#ifndef __TCIM_BINARY_H__
#define __TCIM_BINARY_H__

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#if __has_include(<filesystem>)
#include <filesystem>
namespace fs = std::filesystem;
#elif __has_include(<experimental/filesystem>)
#include <experimental/filesystem>
namespace fs = std::experimental::filesystem;
#endif

#include "binary_container_generated.h"
#include "binary_model64_generated.h"
#include "binary_model_header_generated.h"
#include "binary_models64_generated.h"
#include "binary_models_header_generated.h"
#include "tcim_status.h"

// ---------------------------------------------------------------------------
// Private-to-this-header logging helpers.
//
// TCIM_BINARY_LOG / TCIM_BINARY_LOGT use unique names to avoid clashing with
// macros defined by tcim_logging.h (HLOG / HLOGT).  When the project logging
// system is already included the real macros are delegated to; otherwise a
// NullLog sink is used so that external consumers without spdlog still compile.
// ---------------------------------------------------------------------------
namespace tcim {
namespace binary {
namespace detail {
/*! \brief No-op stream sink for TCIM_BINARY_LOG fallback. */
struct NullLog {
  template <typename T>
  const NullLog& operator<<(const T&) const noexcept {
    return *this;
  }
};

/*! \brief Type trait: true iff T is flatbuffers::FlatBufferBuilderImpl<Is64Aware>.
 *
 * Matches both FlatBufferBuilder (Is64Aware=false) and
 * FlatBufferBuilder64 (Is64Aware=true).
 */
template <typename T>
struct is_flatbuffer_builder : std::false_type {};

template <bool Is64Aware>
struct is_flatbuffer_builder<flatbuffers::FlatBufferBuilderImpl<Is64Aware>> : std::true_type {};

template <typename T>
inline constexpr bool is_flatbuffer_builder_v = is_flatbuffer_builder<T>::value;

}  // namespace detail
}  // namespace binary
}  // namespace tcim

#ifdef HLOG
#define TCIM_BINARY_LOG(lvl) HLOG(lvl)
#define TCIM_BINARY_LOGT(tag, lvl) HLOGT(tag, lvl)
#else
#define TCIM_BINARY_LOG(lvl) (::tcim::binary::detail::NullLog{})
#define TCIM_BINARY_LOGT(tag, lvl) (::tcim::binary::detail::NullLog{})
#endif

// TCIM_LOG_VAL is only meaningful when tcim_base.h brought the logging system.
#ifndef TCIM_LOG_VAL
#define TCIM_LOG_VAL(level, ...) \
  do {                           \
  } while (false)
#endif

// TCIM_CHECK_ERR: accept the same (cond, ret, ...) signature as tcim_base.h.
// The optional third argument is a message expression used by the real macro;
// the fallback silently discards it.
#ifndef TCIM_CHECK_ERR
#define TCIM_CHECK_ERR(cond, ret, ...) \
  do {                                 \
    if (!(cond)) return (ret);         \
  } while (false)
#endif
namespace tcim {
namespace binary {

template <typename T>
class RawData {
 public:
  bool Load(const char* path) {
    if (!fs::is_regular_file(path)) {
      TCIM_BINARY_LOG(ERROR) << "File " << path << " Not Found!";
      return false;
    }
    FILE* fp = fopen(path, "rb");
    if (fp) {
      fseek(fp, 0, SEEK_END);
#ifdef _WIN32
      fpos_t pos;
      TCIM_CHECK_ERR(fgetpos(fp, &pos) == 0, false);
      auto fsize = static_cast<uint64_t>(pos);
#else
      auto fsize = ftell(fp);
      TCIM_CHECK_ERR(fsize > 0, false);
#endif
      fseek(fp, 0, SEEK_SET);
      data_.reset(new T[fsize], [](T* ptr) { delete[] ptr; });
      size_ = fsize;
      auto ret = fread(data_.get(), sizeof(T), size_, fp);
      (void)ret;
      fclose(fp);
      return true;
    }
    TCIM_BINARY_LOG(ERROR) << "Load " << path << " failed!\r\n";
    return false;
  }

  void Set(T* data, size_t size) {
    size_ = size;
    data_.reset(data, [](T*) {});
  }

  void Read(T* data, size_t size) {
    data_.reset(new T[size], [](T* ptr) { delete[] ptr; });
    size_ = size;
    memcpy(data_.get(), data, size * sizeof(T));
  }

  T* data() { return size_ == 0 ? nullptr : data_.get(); }
  const T* data() const { return size_ == 0 ? nullptr : data_.get(); }

  size_t size() { return size_; }
  size_t size() const { return size_; }

  template <typename T2>
  T2* Get() {
    return reinterpret_cast<T2*>(data_.get());
  }

 private:
  std::shared_ptr<T> data_;
  size_t size_ = 0;
};

class AttrsMap {
 public:
  AttrsMap() {}
  AttrsMap(const flatbuffers::Vector<::flatbuffers::Offset<tcim::binary::Attribute>>* attrs) : attrs_(attrs) {
    if (attrs) {
      for (const auto& attr : *attrs) {
        TCIM_BINARY_LOGT(Model, INFO) << attr->key()->str() << ": "
                                      << (attr->value_type() == tcim::binary::AttrValue_str
                                              ? attr->value_as_str()->str()
                                              : (attr->value_type() == tcim::binary::AttrValue_byte ? "byte_data"
                                                                                                    : "unknown_type"));
      }
      for (size_t i = 0; i < attrs->size(); i++) map_[attrs->operator[](i)->key()->str()] = attrs_->operator[](i);
    }
  }

  const char* GetStr(const char* key) {
    auto iter = map_.find(key);
    if (iter != map_.end()) {
      auto attr = iter->second;
      if (attr->value_type() == tcim::binary::AttrValue_str) {
        return attr->value_as_str()->c_str();
      }
    }
    return nullptr;
  }

  template <typename T>
  const T* GetAs(const char* key) {
    auto iter = map_.find(key);
    if (iter != map_.end()) {
      auto attr = iter->second;
      if (attr->value_type() == tcim::binary::AttrValue_byte) {
        auto value = attr->value_as_byte();
        TCIM_CHECK_ERR((size_t)value->type()->reserve() == sizeof(T), nullptr);
        return reinterpret_cast<const T*>(value->val()->data());
      }
    }
    return nullptr;
  }

  auto& Map() const { return map_; }

 private:
  const flatbuffers::Vector<::flatbuffers::Offset<tcim::binary::Attribute>>* attrs_ = nullptr;
  std::map<std::string, const tcim::binary::Attribute*> map_;
};

template <typename FBB, std::enable_if_t<tcim::binary::detail::is_flatbuffer_builder_v<FBB>, int> = 0>
auto AutoCreateAttribute(const char* key, const char* value, FBB& builder) {
  return tcim::binary::CreateAttribute(builder, builder.CreateString(key), tcim::binary::AttrValue_str,
                                       builder.CreateString(value).Union());
}

template <typename T, typename FBB, std::enable_if_t<tcim::binary::detail::is_flatbuffer_builder_v<FBB>, int> = 0>
auto AutoCreateAttribute(const char* key, T& value, FBB& builder) {
  tcim::binary::DataType dtype;
  dtype.mutate_code(tcim::binary::TypeCode_OBJECT);
  dtype.mutate_reserve(sizeof(T));
  return tcim::binary::CreateAttribute(
      builder, builder.CreateString(key), tcim::binary::AttrValue_byte,
      tcim::binary::CreateAttrByte(builder, builder.CreateVector(reinterpret_cast<uint8_t*>(&value), sizeof(T)), &dtype)
          .Union());
}

template <typename T, typename FBB, std::enable_if_t<tcim::binary::detail::is_flatbuffer_builder_v<FBB>, int> = 0>
auto AutoCreateSingleAttributes(const char* key, T& value, FBB& builder) {
  std::vector<flatbuffers::Offset<tcim::binary::Attribute>> vec;
  vec.push_back(AutoCreateAttribute(key, value, builder));
  return builder.CreateVector(vec);
}

template <typename T>
auto GetPtrVector(std::vector<T>& input) {
  std::vector<const T*> output;
  for (auto& in : input) {
    output.push_back(&in);
  }
  return output;
}

// ================================ ModelContainer ================================

/*!
 * \brief Abstracts all four model binary representations:
 *        Model, ModelHeader, Models, ModelsHeader.
 *
 * \section Formats
 *
 * **Inline format** (Model / Models):
 *   A single FlatBuffer blob where raw_data is embedded as a 64-bit vector
 *   with 64-byte alignment.  File identifiers: "HMM0" / "HMMS".
 *
 * **Container format** (ModelHeader / ModelsHeader):
 *   An external-raw_data file whose layout is:
 *
 *   \code
 *   [ ContainerMagic   : 8B ]         -- kContainerMagic
 *   [ self_header_size : 4B LE u32 ]  -- byte size of the ContainerLayout FB
 *   [ ContainerLayout FB : self_header_size bytes ]
 *   [ ModelHeader / ModelsHeader FB : ContainerLayout.main_fb_size bytes ]
 *   [ padding : to ContainerLayout.raw_data_align boundary ]
 *   [ raw_data : ContainerLayout.raw_data_size bytes ]
 *   \endcode
 *
 *   File identifiers embedded in the ModelHeader/ModelsHeader FB: "HMMH" / "HMSH".
 *
 * \section Usage
 * \code
 *   tcim::binary::ModelContainer mc;
 *   if (mc.Load("model.hmm") == tcim::Status::OK) {
 *     if (mc.type() == ModelContainer::Type::Model) {
 *       const auto* m = mc.AsModel();        // access body->model_name() etc.
 *     } else if (mc.type() == ModelContainer::Type::ModelHeader) {
 *       const auto* h = mc.AsModelHeader();  // same body fields, raw_data via GetRawData()
 *     }
 *   }
 * \endcode
 */
class ModelContainer {
 public:
  /// 8-byte magic that identifies a container-format file.
  /// ASCII "HCMTCIM\0".
  static constexpr uint64_t kContainerMagic = 0x48434D5443494D00ULL;

  /// Offset of the 4-byte self_header_size field within a container file.
  static constexpr size_t kSelfHeaderSizeOffset = 8;
  /// Offset of the ContainerLayout FlatBuffer within a container file.
  static constexpr size_t kContainerLayoutOffset = 12;

  /// Which of the four model types this container holds.
  enum class Type { Model, ModelHeader, Models, ModelsHeader, Unknown };

  // --- Load / Init ----------------------------------------------------------

  /// Load from file path. Auto-detects inline vs. container format and model type.
  /// For container format: validates that file size >= total_size_threshold.
  /// Returns Status::INVALID_ARGUMENT if size validation fails.
  tcim::Status Load(const char* path) {
    TCIM_CHECK_ERR(file_data_.Load(path), tcim::Status::INVALID_ARGUMENT);
    return ParseBuffer();
  }

  /// Load from an in-memory buffer. Caller must keep the buffer alive, or pass
  /// owns=true so that the container takes ownership.
  /// For container format: validates that buffer size >= total_size_threshold.
  /// Returns Status::INVALID_ARGUMENT if size validation fails.
  tcim::Status Load(const void* data, size_t size) {
    TCIM_CHECK_ERR(data && size > 8, tcim::Status::INVALID_ARGUMENT);
    file_data_.Set(const_cast<uint8_t*>(static_cast<const uint8_t*>(data)), size);
    return ParseBuffer();
  }

  // --- Accessors ------------------------------------------------------------

  Type type() const { return type_; }

  /// Non-null only when type() == Type::Model.
  const tcim::binary::Model* AsModel() const {
    if (type_ == Type::Model) return tcim::binary::GetModel(file_data_.data());
    return nullptr;
  }

  /// Non-null only when type() == Type::ModelHeader.
  const tcim::binary::ModelHeader* AsModelHeader() const {
    if (type_ == Type::ModelHeader) return tcim::binary::GetModelHeader(fb_ptr_);
    return nullptr;
  }

  /// Non-null only when type() == Type::Models.
  const tcim::binary::Models* AsModels() const {
    if (type_ == Type::Models) return tcim::binary::GetModels(file_data_.data());
    return nullptr;
  }

  /// Non-null only when type() == Type::ModelsHeader.
  const tcim::binary::ModelsHeader* AsModelsHeader() const {
    if (type_ == Type::ModelsHeader) return tcim::binary::GetModelsHeader(fb_ptr_);
    return nullptr;
  }

  /// Pointer to raw_data.
  /// - For Model/Models: points into the inline FlatBuffer vector.
  /// - For ModelHeader/ModelsHeader: points to the raw_data section in the container file.
  const uint8_t* GetRawData() const { return raw_data_ptr_; }

  /// Size of raw_data in bytes (0 if none).
  size_t GetRawDataSize() const { return raw_data_size_; }

  /// Returns the ContainerLayout for container-format files; nullptr for inline formats.
  const tcim::binary::ContainerLayout* GetContainerLayout() const { return container_layout_; }

  /// Pointer to the full model binary (the entire loaded file/buffer).
  /// This is the complete blob suitable for transmission (e.g. over RPC) so
  /// that the receiver can call ModelContainer::Load() / ModelManager::Load() on it.
  const uint8_t* GetBinaryData() const { return file_data_.data(); }

  /// Size of the full model binary in bytes.
  size_t GetBinarySize() const { return file_data_.size(); }

  // --- Serialization -------------------------------------------------------

  /*!
   * \brief Serialize a pre-built ModelHeader / ModelsHeader FlatBuffer together
   *        with external raw_data into the container binary format.
   *
   * The caller is responsible for building the header FlatBuffer (e.g. via
   * `flatbuffers::FlatBufferBuilder` + `FinishModelHeaderBuffer()`).  The
   * resulting blob can be loaded back with `ModelContainer::Load()`.
   *
   * **Layout on disk / in memory:**
   * \code
   *   [ kContainerMagic      : 8 B                          ]
   *   [ layout_fb_size       : 4 B, LE u32                  ]
   *   [ ContainerLayout FB   : layout_fb_size bytes         ]
   *   [ ModelHeader/ModelsHeader FB : header_fb_size bytes  ]
   *   [ padding              : up to (align-1) zero bytes   ]
   *   [ raw_data             : raw_data_size bytes          ]
   * \endcode
   *
   * **Size threshold validation:**
   * The total_size_threshold field in ContainerLayout is automatically set to
   * the computed total container size. When the container is loaded, the size
   * validation checks that the provided buffer/file size is >= total_size_threshold.
   * If not, Load() returns Status::INVALID_ARGUMENT.
   *   - provided_size >= total_size_threshold: OK (normal)
   *   - provided_size <  total_size_threshold: ERROR
   *
   * \param header_fb       Pointer to a finished ModelHeader or ModelsHeader
   *                        FlatBuffer blob.
   * \param header_fb_size  Size of the FlatBuffer blob in bytes.
   * \param raw_data        Pointer to the weight/activation data to embed
   *                        (may be nullptr when raw_data_size == 0).
   * \param raw_data_size   Size of raw_data in bytes.
   * \param align           Byte-alignment of the raw_data section; must be a
   *                        power of two (default: 64).
   * \return                Assembled container binary.  Empty vector on error.
   */
  static std::vector<uint8_t> Serialize(const void* header_fb, size_t header_fb_size, const void* raw_data,
                                        size_t raw_data_size, uint32_t align = 64) {
    if (!header_fb || header_fb_size == 0) return {};
    if (align == 0 || (align & (align - 1)) != 0) return {};  // must be power-of-2

    // ── Pass 1: dry-run ContainerLayout to learn its serialized size ─────────
    // ForceDefaults(true) ensures all scalar fields are written even when their
    // value equals the FlatBuffers default (0 / schema default).  Without this,
    // Pass 1 (all-zero probe values) would omit those fields while Pass 2 would
    // include them with real non-zero values, producing a different buffer size
    // and causing the sanity check below to fail.
    flatbuffers::FlatBufferBuilder probe(256);
    probe.ForceDefaults(true);
    tcim::binary::ContainerLayoutBuilder clb1(probe);
    clb1.add_magic(static_cast<uint64_t>(tcim::binary::ContainerMagic_MAGIC));
    clb1.add_version(1u);
    clb1.add_main_fb_offset(0u);
    clb1.add_main_fb_size(0u);
    clb1.add_raw_data_offset(0ull);
    clb1.add_raw_data_size(0ull);
    clb1.add_raw_data_align(align);
    clb1.add_raw_data_hash(0ull);
    clb1.add_total_size_threshold(0ull);
    probe.Finish(clb1.Finish());
    const size_t layout_fb_size = probe.GetSize();

    // ── Compute layout positions ─────────────────────────────────────────────
    //
    //   [0 .. 8)                    kContainerMagic (8 B)
    //   [8 .. 12)                   layout_fb_size  (4 B LE u32)
    //   [12 .. 12+L)                ContainerLayout FB    (L = layout_fb_size)
    //   [12+L .. 12+L+H)            main FB               (H = header_fb_size)
    //   [12+L+H .. R)               padding to `align` boundary
    //   [R .. R+S)                  raw_data              (S = raw_data_size)
    //
    const size_t main_fb_offset = kContainerLayoutOffset + layout_fb_size;
    const uint64_t after_main_fb = static_cast<uint64_t>(main_fb_offset) + header_fb_size;
    const uint64_t raw_data_offset =
        (raw_data_size == 0) ? after_main_fb : (after_main_fb + align - 1u) & ~static_cast<uint64_t>(align - 1u);
    const uint64_t total_size = raw_data_offset + raw_data_size;

    // ── Pass 2: build ContainerLayout with real offsets ──────────────────────
    flatbuffers::FlatBufferBuilder layout_builder(256);
    layout_builder.ForceDefaults(true);
    tcim::binary::ContainerLayoutBuilder clb2(layout_builder);
    clb2.add_magic(static_cast<uint64_t>(tcim::binary::ContainerMagic_MAGIC));
    clb2.add_version(1u);
    clb2.add_main_fb_offset(static_cast<uint32_t>(main_fb_offset));
    clb2.add_main_fb_size(static_cast<uint32_t>(header_fb_size));
    clb2.add_raw_data_offset(raw_data_offset);
    clb2.add_raw_data_size(static_cast<uint64_t>(raw_data_size));
    clb2.add_raw_data_align(align);
    clb2.add_raw_data_hash(0ull);
    // Set total_size_threshold to the computed total size of the container.
    // This enables size validation: provided_size must be >= total_size_threshold.
    clb2.add_total_size_threshold(total_size);
    layout_builder.Finish(clb2.Finish());
    if (layout_builder.GetSize() != layout_fb_size) return {};  // sanity check

    // ── Assemble output buffer ────────────────────────────────────────────────
    std::vector<uint8_t> out(static_cast<size_t>(total_size), 0u);
    uint8_t* p = out.data();

    // Magic (8 B, stored as little-endian uint64)
    const uint64_t magic_le = kContainerMagic;
    std::memcpy(p, &magic_le, 8);
    p += 8;

    // layout_fb_size as LE u32 (4 B)
    const uint32_t lfs32 = static_cast<uint32_t>(layout_fb_size);
    std::memcpy(p, &lfs32, 4);
    p += 4;

    // ContainerLayout FlatBuffer
    std::memcpy(p, layout_builder.GetBufferPointer(), layout_fb_size);
    p += layout_fb_size;

    // main FlatBuffer (ModelHeader / ModelsHeader)
    std::memcpy(p, header_fb, header_fb_size);
    // padding section is already zeroed by vector initialisation.

    // raw_data
    if (raw_data && raw_data_size > 0) {
      std::memcpy(out.data() + static_cast<size_t>(raw_data_offset), raw_data, raw_data_size);
    }
    return out;
  }

  /*!
   * \brief Serialize and write directly to an already-opened binary FILE*.
   * \return tcim::Status::OK on success.
   */
  static tcim::Status SerializeTo(FILE* fp, const void* header_fb, size_t header_fb_size, const void* raw_data,
                                  size_t raw_data_size, uint32_t align = 64) {
    if (!fp) return tcim::Status::INVALID_ARGUMENT;
    auto buf = Serialize(header_fb, header_fb_size, raw_data, raw_data_size, align);
    if (buf.empty()) return tcim::Status::INVALID_ARGUMENT;
    const size_t written = std::fwrite(buf.data(), 1u, buf.size(), fp);
    return (written == buf.size()) ? tcim::Status::OK : tcim::Status::ERR_UNDEFINED;
  }

  /*!
   * \brief Serialize and write to a file at the given path.
   * \return tcim::Status::OK on success.
   */
  static tcim::Status SerializeToFile(const char* path, const void* header_fb, size_t header_fb_size,
                                      const void* raw_data, size_t raw_data_size, uint32_t align = 64) {
    if (!path) return tcim::Status::INVALID_ARGUMENT;
    FILE* fp = std::fopen(path, "wb");
    if (!fp) return tcim::Status::INVALID_ARGUMENT;
    const tcim::Status st = SerializeTo(fp, header_fb, header_fb_size, raw_data, raw_data_size, align);
    std::fclose(fp);
    return st;
  }

 private:
  // ---- Internal parsing --------------------------------------------------

  tcim::Status ParseBuffer() {
    auto* buf = file_data_.data();
    auto buf_size = file_data_.size();
    TCIM_CHECK_ERR(buf && buf_size > 8, tcim::Status::INVALID_ARGUMENT);

    // Read the first 8 bytes to determine format.
    uint64_t magic = 0;
    std::memcpy(&magic, buf, sizeof(magic));

    if (magic == kContainerMagic) {
      return ParseContainerFormat(buf, buf_size);
    }
    return ParseInlineFormat(buf, buf_size);
  }

  /// Parse inline format: a single FlatBuffer with embedded raw_data.
  tcim::Status ParseInlineFormat(const uint8_t* buf, size_t size) {
    // Check minimum size for FlatBuffer header (4-byte offset + 4-byte file identifier)
    TCIM_CHECK_ERR(size >= 8, tcim::Status::INVALID_ARGUMENT);

    // Detect type via the 4-byte file_identifier at bytes [4..8).
    char ident[5] = {};
    std::memcpy(ident, buf + 4, 4);
    flatbuffers::Verifier::Options opt;
    opt.check_nested_flatbuffers = false;
    opt.assert = false;
    opt.max_size = FLATBUFFERS_MAX_64_BUFFER_SIZE;

    if (std::strncmp(ident, "HMM0", 4) == 0) {
      type_ = Type::Model;
      // Verify Model FlatBuffer structure integrity.
      // Model uses 64-bit offsets (vector64), so Verify() checks with VerifyOffset64.
      flatbuffers::Verifier verifier(buf, size, opt);
      auto* m = tcim::binary::GetModel(buf);
      TCIM_CHECK_ERR(m && m->Verify(verifier), tcim::Status::INVALID_ARGUMENT);
      if (m->raw_data()) {
        raw_data_ptr_ = m->raw_data()->data();
        raw_data_size_ = m->raw_data()->size();
      }
      return tcim::Status::OK;
    }
    if (std::strncmp(ident, "HMMS", 4) == 0) {
      type_ = Type::Models;
      // Verify Models FlatBuffer structure integrity.
      // Models uses 64-bit offsets (vector64), so Verify() checks with VerifyOffset64.
      flatbuffers::Verifier verifier(buf, size, opt);
      auto* ms = tcim::binary::GetModels(buf);
      TCIM_CHECK_ERR(ms && ms->Verify(verifier), tcim::Status::INVALID_ARGUMENT);
      if (ms->raw_data()) {
        raw_data_ptr_ = ms->raw_data()->data();
        raw_data_size_ = ms->raw_data()->size();
      }
      return tcim::Status::OK;
    }
    TCIM_BINARY_LOG(ERROR) << "Unknown inline file identifier: " << ident;
    return tcim::Status::INVALID_ARGUMENT;
  }

  /// Parse container format: Magic + self_header + FlatBuffer + align + raw_data.
  tcim::Status ParseContainerFormat(const uint8_t* buf, size_t size) {
    TCIM_CHECK_ERR(size >= kContainerLayoutOffset, tcim::Status::INVALID_ARGUMENT);

    uint32_t self_hdr_size = 0;
    std::memcpy(&self_hdr_size, buf + kSelfHeaderSizeOffset, sizeof(self_hdr_size));
    TCIM_CHECK_ERR(kContainerLayoutOffset + self_hdr_size <= size, tcim::Status::INVALID_ARGUMENT);

    container_layout_ = tcim::binary::GetContainerLayout(buf + kContainerLayoutOffset);
    TCIM_CHECK_ERR(container_layout_, tcim::Status::UNINITIALIZED);
    TCIM_CHECK_ERR(container_layout_->magic() == static_cast<uint64_t>(tcim::binary::ContainerMagic_MAGIC),
                   tcim::Status::INVALID_ARGUMENT);

    // Verify total_size_threshold: if set (non-zero), provided size must >= threshold.
    const uint64_t total_size_threshold = container_layout_->total_size_threshold();
    if (total_size_threshold > 0 && size < total_size_threshold) {
      TCIM_BINARY_LOG(ERROR) << "Buffer size (" << size << ") is less than total_size_threshold ("
                             << total_size_threshold << ")";
      return tcim::Status::INVALID_ARGUMENT;
    }

    const uint32_t fb_offset = container_layout_->main_fb_offset();
    const uint32_t fb_size = container_layout_->main_fb_size();
    TCIM_CHECK_ERR(static_cast<size_t>(fb_offset) + fb_size <= size, tcim::Status::INVALID_ARGUMENT);

    fb_ptr_ = buf + fb_offset;

    // Detect main FB type via its file_identifier.
    char ident[5] = {};
    std::memcpy(ident, fb_ptr_ + 4, 4);

    if (std::strncmp(ident, "HMMH", 4) == 0) {
      type_ = Type::ModelHeader;
    } else if (std::strncmp(ident, "HMSH", 4) == 0) {
      type_ = Type::ModelsHeader;
    } else {
      TCIM_BINARY_LOG(ERROR) << "Unknown container main FB identifier: " << ident;
      return tcim::Status::INVALID_ARGUMENT;
    }

    // Locate raw_data.
    const uint64_t rd_offset = container_layout_->raw_data_offset();
    const uint64_t rd_size = container_layout_->raw_data_size();
    if (rd_size > 0) {
      TCIM_CHECK_ERR(rd_offset + rd_size <= size, tcim::Status::INVALID_ARGUMENT);
      raw_data_ptr_ = buf + rd_offset;
      raw_data_size_ = static_cast<size_t>(rd_size);
    }

    return tcim::Status::OK;
  }

  // ---- State ---------------------------------------------------------------
  Type type_ = Type::Unknown;
  RawData<uint8_t> file_data_;

  /// For container format: pointer to the main FlatBuffer within file_data_.
  const uint8_t* fb_ptr_ = nullptr;

  /// Pointer to raw_data bytes (may alias into file_data_ or inline vector).
  const uint8_t* raw_data_ptr_ = nullptr;
  size_t raw_data_size_ = 0;

  /// Non-null for container-format files only.
  const tcim::binary::ContainerLayout* container_layout_ = nullptr;
};

// ================================ ModelsAccessor ================================

/*!
 * \brief Lightweight accessor providing uniform access to Models or ModelsHeader fields.
 *
 * Models and ModelsHeader have **different VTable offsets** (Models has raw_data as field 0,
 * shifting all subsequent fields), so one cannot be safely reinterpreted as the other.
 * This struct extracts the common field pointers for use in shared code paths (e.g. HostJit).
 */
struct ModelsAccessor {
  const ::flatbuffers::Vector<::flatbuffers::Offset<tcim::binary::BinaryHeader>>* models = nullptr;
  const ::flatbuffers::Vector<::flatbuffers::Offset<tcim::binary::ModelDevice>>* devices = nullptr;
  const ::flatbuffers::Vector<::flatbuffers::Offset<tcim::binary::ValueDef>>* inputs = nullptr;
  const ::flatbuffers::Vector<::flatbuffers::Offset<tcim::binary::ValueDef>>* outputs = nullptr;
  const ::flatbuffers::Vector<::flatbuffers::Offset<tcim::binary::Operation>>* operations = nullptr;
  const ::flatbuffers::Vector<::flatbuffers::Offset<tcim::binary::Attribute>>* attrs = nullptr;
  const uint8_t* raw_data = nullptr;
  size_t raw_data_size = 0;

  /// Construct from inline Models (raw_data embedded in FlatBuffer).
  static ModelsAccessor FromModels(const tcim::binary::Models* m) {
    ModelsAccessor a;
    a.models = m->models();
    a.devices = m->devices();
    a.inputs = m->inputs();
    a.outputs = m->outputs();
    a.operations = m->operations();
    a.attrs = m->attrs();
    if (m->raw_data()) {
      a.raw_data = m->raw_data()->data();
      a.raw_data_size = m->raw_data()->size();
    }
    return a;
  }

  /// Construct from container ModelsHeader + external raw_data.
  static ModelsAccessor FromModelsHeader(const tcim::binary::ModelsHeader* h, const uint8_t* raw, size_t raw_sz) {
    ModelsAccessor a;
    a.models = h->models();
    a.devices = h->devices();
    a.inputs = h->inputs();
    a.outputs = h->outputs();
    a.operations = h->operations();
    a.attrs = h->attrs();
    a.raw_data = raw;
    a.raw_data_size = raw_sz;
    return a;
  }
};

// ================================ ModelManager ================================

/*!
 * \brief Manages a single-device model loaded from either inline Model (HMM0)
 *        or container ModelHeader (HMMH) format.
 *
 * Uses ModelContainer internally for auto-detection.  Model and ModelHeader
 * share identical VTable offsets for fields 4–24, so a ModelHeader FlatBuffer
 * can be safely read through a Model pointer (raw_data() returns nullptr).
 * Raw data is always accessed via GetRawData()/GetRawDataSize().
 */
class ModelManager {
 public:
  tcim::Status Load(const char* path) {
    TCIM_CHECK_ERR(container_.Load(path) == tcim::Status::OK, tcim::Status::INVALID_ARGUMENT);
    TCIM_BINARY_LOGT(Model, DEBUG) << "Load binary model finished";
    return InitFromContainer();
  }

  tcim::Status Load(const void* data, size_t size) {
    TCIM_CHECK_ERR(data && size > 8, tcim::Status::INVALID_ARGUMENT);
    TCIM_CHECK_ERR(container_.Load(data, size) == tcim::Status::OK, tcim::Status::INVALID_ARGUMENT);
    return InitFromContainer();
  }

  inline bool IsInitted() { return is_initted_; }

  inline auto& operator->() const { return model_; }

  inline auto& GetInputsMap() const { return input_index_maps_; }

  inline auto& GetOutputsMap() const { return output_index_maps_; }

  inline auto& GetQuantInfoMap() const { return quant_info_maps_; }

  inline auto& GetBackendName() const { return target_; }

  inline auto& GetCompatibilityVersion() const { return compatibility_; }

  inline auto& GetCustomMsg() const { return custom_msg_; }

  /// Unified raw_data pointer - works for both inline Model and container ModelHeader.
  const uint8_t* GetRawData() const { return container_.GetRawData(); }

  /// Size of raw_data in bytes (0 if none).
  size_t GetRawDataSize() const { return container_.GetRawDataSize(); }

  /// Returns true if the model was loaded from a container-format file.
  bool IsContainerFormat() const { return container_.type() == ModelContainer::Type::ModelHeader; }

  /// Pointer to the full model binary (entire loaded file).  Suitable for RPC
  /// transmission: the receiver can reconstruct the model via Load(data, size).
  const uint8_t* GetBinaryData() const { return container_.GetBinaryData(); }

  /// Size of the full model binary in bytes.
  size_t GetBinarySize() const { return container_.GetBinarySize(); }

 private:
  tcim::Status InitFromContainer() {
    auto type = container_.type();
    if (type == ModelContainer::Type::Model) {
      model_ = container_.AsModel();
    } else if (type == ModelContainer::Type::ModelHeader) {
      // ModelHeader has VTable-compatible field layout with Model (VT 4–24 match).
      // Reading a ModelHeader buffer as Model is safe; raw_data() returns nullptr,
      // but raw data is accessible via GetRawData() from the container.
      auto* mh = container_.AsModelHeader();
      TCIM_CHECK_ERR(mh, tcim::Status::UNINITIALIZED);
      model_ = reinterpret_cast<const tcim::binary::Model*>(mh);
    } else {
      TCIM_BINARY_LOG(ERROR) << "ModelManager: unsupported container type (expected Model or ModelHeader)";
      return tcim::Status::INVALID_ARGUMENT;
    }
    TCIM_CHECK_ERR(model_, tcim::Status::UNINITIALIZED);
    TCIM_CHECK_ERR(CheckAndInit() == tcim::Status::OK, tcim::Status::UNINITIALIZED);
    return tcim::Status::OK;
  }

  void DumpBuildInfo() {
    // Dump build information as `0c2060f4(dirty)`
    auto attrs = model_->attrs();
    if (attrs) {
      std::string build_info;
      for (auto attr = attrs->begin(); attr != attrs->end(); ++attr) {
        if (attr->key()->str() == "commit_hash") {
          build_info += attr->value_as_str()->str() + "(";
        }
        if (attr->key()->str() == "git_status") {
          build_info += attr->value_as_str()->str() + ")";
        }
        if (attr->key()->str() == "custom_msg") {
          custom_msg_ = attr->value_as_str()->str();
        }
        if (attr->key()->str() == "target") {
          target_ = attr->value_as_str()->str();
        }
        if (attr->key()->str() == "compatibility_version") {
          compatibility_ = attr->value_as_str()->str();
        }
      }
      TCIM_BINARY_LOGT(Model, INFO) << "Model " << model_->model_name()->str() << " BuildInfo: " << build_info;
    }
  }

  tcim::Status CheckAndInit() {
    if (model_->header()->magic() != tcim::binary::BinaryMagic_MAGIC) {
      TCIM_BINARY_LOG(ERROR) << "Model magic mismatch: expected 0x" << std::hex << tcim::binary::BinaryMagic_MAGIC
                             << ", got 0x" << model_->header()->magic() << std::dec;
      return tcim::Status::INVALID_ARGUMENT;
    }
    TCIM_LOG_VAL(DEBUG, model_->header()->version());
    if (model_->header()->version() != tcim::binary::BinaryMagic_VERSION) {
      TCIM_BINARY_LOG(ERROR) << "Model version mismatch: expected " << tcim::binary::BinaryMagic_VERSION << ", got "
                             << model_->header()->version();
      return tcim::Status::INVALID_ARGUMENT;
    }
    DumpBuildInfo();
    input_index_maps_.clear();
    int indx = 0;
    if (model_->inputs()) {
      for (auto input : *model_->inputs()) {
        input_index_maps_[input->name()->c_str()] = indx++;
      }
    }
    TCIM_BINARY_LOGT(Model, DEBUG) << "Registered " << input_index_maps_.size() << " inputs";

    output_index_maps_.clear();
    indx = 0;
    if (model_->outputs()) {
      for (auto output : *model_->outputs()) {
        output_index_maps_[output->name()->c_str()] = indx++;
      }
    }
    TCIM_BINARY_LOGT(Model, DEBUG) << "Registered " << output_index_maps_.size() << " outputs";

    quant_info_maps_.clear();
    indx = 0;
    if (model_->quant_info()) {
      for (auto info : *model_->quant_info()) {
        quant_info_maps_[info->name()->c_str()] = indx++;
      }
    }
    TCIM_BINARY_LOGT(Model, DEBUG) << "Registered " << quant_info_maps_.size() << " quant infos";

    attrs_ = AttrsMap(model_->attrs());

    is_initted_ = true;
    TCIM_BINARY_LOGT(Model, DEBUG) << "CheckAndInit done, model: "
                                   << (model_->model_name() ? model_->model_name()->c_str() : "<unnamed>");
    return tcim::Status::OK;
  }

  bool is_initted_ = false;
  const tcim::binary::Model* model_ = nullptr;
  ModelContainer container_;
  std::unordered_map<std::string, int64_t> input_index_maps_;
  std::unordered_map<std::string, int64_t> output_index_maps_;
  std::unordered_map<std::string, int64_t> quant_info_maps_;
  AttrsMap attrs_;
  std::string custom_msg_;
  std::string target_;
  std::string compatibility_;
};

}  // namespace binary
}  // namespace tcim
#endif
