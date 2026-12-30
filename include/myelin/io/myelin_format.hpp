#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace myelin::io {

static_assert(std::endian::native == std::endian::little ||
                  std::endian::native == std::endian::big,
              "myelin::io requiere endianness little o big.");
static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == 4,
              "myelin::io requiere IEEE-754 float de 32 bits.");
static_assert(std::numeric_limits<double>::is_iec559 && sizeof(double) == 8,
              "myelin::io requiere IEEE-754 double de 64 bits.");

// Layout secuencial .myelin v1 (little-endian, recorrible con (ptr, remaining) sin malloc):
//   [0 .. 32)           Cabecera fija (magic, version, model_kind, dtype, flags,
//                       num_sections, payload_bytes, reserved=0)
//   [32 .. size - 4)    num_sections bloques TLV:
//                       (u32 tag, u32 flags, u64 section_bytes, u8 payload[section_bytes])
//   [size - 4 .. size)  CRC32 IEEE 802.3 calculado exactamente sobre [0 .. size - 4)

inline constexpr std::array<std::uint8_t, 8> kMagic = {
    'M', 'Y', 'E', 'L', 'I', 'N', '\0', '\0'};
inline constexpr std::uint16_t kFormatVersionMajor = 1U;
inline constexpr std::uint16_t kFormatVersionMinor = 0U;
inline constexpr std::size_t kFileHeaderBytes = 32U;
inline constexpr std::size_t kSectionHeaderBytes = 16U;
inline constexpr std::size_t kFileFooterBytes = 4U;
inline constexpr std::uint8_t kMaxTensorRank = 8U;

// Flags de sección (uint32_t)
inline constexpr std::uint32_t kSectionFlagNone = 0U;
inline constexpr std::uint32_t kSectionFlagOptional = 1U << 0U;

// Tipo de modelo en cabecera (extensible para DAGs y modelos clásicos loCus)
enum class ModelKind : std::uint16_t {
  SequentialNN = 0x0001U,
  GraphNN = 0x0002U,     // Reservado v3.0
  ClassicalML = 0x0010U, // Reservado loCus (SVM / LogReg)
  Custom = 0x00FFU
};

// Tipos de dato extensibles (uint8_t)
enum class DType : std::uint8_t {
  Float32 = 1U,
  Float64 = 2U,
  Int8 = 3U,    // Reservado v2.2 (PTQ)
  Int32 = 4U,   // Reservado v2.2 (acumuladores / bias int32)
  Float16 = 5U, // Reservado
  BFloat16 = 6U // Reservado
};

inline constexpr std::size_t dtype_size(DType dt) noexcept {
  switch (dt) {
  case DType::Float32:
  case DType::Int32:
    return 4U;
  case DType::Float64:
    return 8U;
  case DType::Int8:
    return 1U;
  case DType::Float16:
  case DType::BFloat16:
    return 2U;
  }
  return 0U;
}

inline constexpr bool is_valid_dtype(std::uint8_t raw) noexcept {
  return raw >= static_cast<std::uint8_t>(DType::Float32) &&
         raw <= static_cast<std::uint8_t>(DType::BFloat16);
}

inline constexpr const char *dtype_name(DType dt) noexcept {
  switch (dt) {
  case DType::Float32:
    return "float32";
  case DType::Float64:
    return "float64";
  case DType::Int8:
    return "int8";
  case DType::Int32:
    return "int32";
  case DType::Float16:
    return "float16";
  case DType::BFloat16:
    return "bfloat16";
  }
  return "unknown";
}

// Etiquetas de sección TLV (espacios de rangos reservados por dominio)
enum class SectionTag : std::uint32_t {
  // 0x0001..0x00FF: metadatos y preprocesado
  Metadata = 0x0001U,
  StandardScaler = 0x0002U,

  // 0x0100..0x01FF: redes neuronales
  SequentialArch = 0x0100U,
  TensorTable = 0x0101U,
  GraphTopology = 0x0102U, // Reservado v3.0
  QuantParams = 0x0110U,   // Reservado v2.2 (PTQ)

  // 0x0200..0x02FF: modelos clásicos (reservado loCus / C11 bare-metal)
  LinearSVM = 0x0200U,
  RBFSVM = 0x0201U,
  LogisticRegression = 0x0202U,

  // 0x0300..0x03FF: checkpoints de entrenamiento (reservado Commit 20)
  CheckpointState = 0x0300U
};

// Tipos de capa para SequentialArch (extensible)
enum class LayerType : std::uint16_t {
  Linear = 0x0101U,
  ReLU = 0x0102U,
  LeakyReLU = 0x0103U,
  Sigmoid = 0x0104U,
  Tanh = 0x0105U,
  Softmax = 0x0106U,
  Dropout = 0x0107U,
  BatchNorm1d = 0x0108U,
  LayerNorm = 0x0109U,

  // Reservados v3.0
  GELU = 0x010AU,
  SiLU = 0x010BU,
  RMSNorm = 0x010CU,
  GRUCell = 0x0120U,
  Conv1D = 0x0121U
};

// --- Utilidades de endianness, aritmética segura y CRC32 (solo host) ---

namespace detail {

inline constexpr std::uint16_t bswap16(std::uint16_t v) noexcept {
  return static_cast<std::uint16_t>((v >> 8U) | (v << 8U));
}

inline constexpr std::uint32_t bswap32(std::uint32_t v) noexcept {
  return ((v & 0x000000FFU) << 24U) | ((v & 0x0000FF00U) << 8U) |
         ((v & 0x00FF0000U) >> 8U) | ((v & 0xFF000000U) >> 24U);
}

inline constexpr std::uint64_t bswap64(std::uint64_t v) noexcept {
  return ((v & 0x00000000000000FFULL) << 56U) |
         ((v & 0x000000000000FF00ULL) << 40U) |
         ((v & 0x0000000000FF0000ULL) << 24U) |
         ((v & 0x00000000FF000000ULL) << 8U) |
         ((v & 0x000000FF00000000ULL) >> 8U) |
         ((v & 0x0000FF0000000000ULL) >> 24U) |
         ((v & 0x00FF000000000000ULL) >> 40U) |
         ((v & 0xFF00000000000000ULL) >> 56U);
}

inline constexpr std::uint16_t to_le16(std::uint16_t v) noexcept {
  if constexpr (std::endian::native == std::endian::big) {
    return bswap16(v);
  }
  return v;
}

inline constexpr std::uint32_t to_le32(std::uint32_t v) noexcept {
  if constexpr (std::endian::native == std::endian::big) {
    return bswap32(v);
  }
  return v;
}

inline constexpr std::uint64_t to_le64(std::uint64_t v) noexcept {
  if constexpr (std::endian::native == std::endian::big) {
    return bswap64(v);
  }
  return v;
}

inline constexpr std::uint16_t from_le16(std::uint16_t v) noexcept {
  return to_le16(v);
}

inline constexpr std::uint32_t from_le32(std::uint32_t v) noexcept {
  return to_le32(v);
}

inline constexpr std::uint64_t from_le64(std::uint64_t v) noexcept {
  return to_le64(v);
}

} // namespace detail

inline constexpr bool checked_mul_u64(std::uint64_t a, std::uint64_t b,
                                      std::uint64_t &out) noexcept {
  if (a != 0ULL && b > (std::numeric_limits<std::uint64_t>::max() / a)) {
    return false;
  }
  out = a * b;
  return true;
}

inline constexpr bool checked_add_u64(std::uint64_t a, std::uint64_t b,
                                      std::uint64_t &out) noexcept {
  if (b > (std::numeric_limits<std::uint64_t>::max() - a)) {
    return false;
  }
  out = a + b;
  return true;
}

// CRC32 estándar IEEE 802.3 (equivalente a zlib.crc32(...) & 0xFFFFFFFF en Python)
inline std::uint32_t crc32(std::span<const std::uint8_t> data,
                           std::uint32_t seed = 0U) noexcept {
  static constexpr auto kTable = []() {
    std::array<std::uint32_t, 256> tbl{};
    for (std::uint32_t i = 0; i < 256U; ++i) {
      std::uint32_t c = i;
      for (int bit = 0; bit < 8; ++bit) {
        c = ((c & 1U) != 0U) ? (0xEDB88320U ^ (c >> 1U)) : (c >> 1U);
      }
      tbl[i] = c;
    }
    return tbl;
  }();

  std::uint32_t crc = seed ^ 0xFFFFFFFFU;
  for (std::uint8_t byte : data) {
    crc = kTable[(crc ^ byte) & 0xFFU] ^ (crc >> 8U);
  }
  return crc ^ 0xFFFFFFFFU;
}

// --- Escritor y lector binarios little-endian con comprobación de límites ---

class ByteWriter {
public:
  void reserve(std::size_t bytes) { buf_.reserve(bytes); }

  void write_u8(std::uint8_t v) { buf_.push_back(v); }

  void write_u16(std::uint16_t v) {
    const std::uint16_t le = detail::to_le16(v);
    append_raw(&le, sizeof(le));
  }

  void write_u32(std::uint32_t v) {
    const std::uint32_t le = detail::to_le32(v);
    append_raw(&le, sizeof(le));
  }

  void write_u64(std::uint64_t v) {
    const std::uint64_t le = detail::to_le64(v);
    append_raw(&le, sizeof(le));
  }

  void write_f32(float v) { write_u32(std::bit_cast<std::uint32_t>(v)); }

  void write_f64(double v) { write_u64(std::bit_cast<std::uint64_t>(v)); }

  void write_bytes(std::span<const std::uint8_t> bytes) {
    buf_.insert(buf_.end(), bytes.begin(), bytes.end());
  }

  void write_string_u16(std::string_view text) {
    if (text.size() > std::numeric_limits<std::uint16_t>::max()) {
      throw std::invalid_argument(
          "myelin::io::ByteWriter: cadena demasiado larga (> 65535 bytes).");
    }
    write_u16(static_cast<std::uint16_t>(text.size()));
    const auto *ptr = reinterpret_cast<const std::uint8_t *>(text.data());
    write_bytes(std::span<const std::uint8_t>(ptr, text.size()));
  }

  const std::vector<std::uint8_t> &bytes() const noexcept { return buf_; }
  std::vector<std::uint8_t> take_bytes() noexcept { return std::move(buf_); }
  std::size_t size() const noexcept { return buf_.size(); }

private:
  void append_raw(const void *src, std::size_t n) {
    const std::size_t old_size = buf_.size();
    buf_.resize(old_size + n);
    std::memcpy(buf_.data() + old_size, src, n);
  }

  std::vector<std::uint8_t> buf_;
};

class ByteReader {
public:
  explicit ByteReader(std::span<const std::uint8_t> data) noexcept
      : data_(data) {}

  std::size_t position() const noexcept { return pos_; }
  std::size_t size() const noexcept { return data_.size(); }
  std::size_t remaining() const noexcept { return data_.size() - pos_; }
  bool eof() const noexcept { return pos_ == data_.size(); }

  std::span<const std::uint8_t> read_bytes(std::size_t n) {
    if (n > remaining()) {
      throw std::runtime_error(
          "myelin::io::ByteReader: fin inesperado de datos (truncado).");
    }
    auto slice = data_.subspan(pos_, n);
    pos_ += n;
    return slice;
  }

  std::uint8_t read_u8() {
    auto slice = read_bytes(1U);
    return slice[0];
  }

  std::uint16_t read_u16() {
    auto slice = read_bytes(sizeof(std::uint16_t));
    std::uint16_t raw = 0U;
    std::memcpy(&raw, slice.data(), sizeof(raw));
    return detail::from_le16(raw);
  }

  std::uint32_t read_u32() {
    auto slice = read_bytes(sizeof(std::uint32_t));
    std::uint32_t raw = 0U;
    std::memcpy(&raw, slice.data(), sizeof(raw));
    return detail::from_le32(raw);
  }

  std::uint64_t read_u64() {
    auto slice = read_bytes(sizeof(std::uint64_t));
    std::uint64_t raw = 0U;
    std::memcpy(&raw, slice.data(), sizeof(raw));
    return detail::from_le64(raw);
  }

  float read_f32() { return std::bit_cast<float>(read_u32()); }

  double read_f64() { return std::bit_cast<double>(read_u64()); }

  std::string read_string_u16() {
    const std::uint16_t len = read_u16();
    auto slice = read_bytes(len);
    return std::string(reinterpret_cast<const char *>(slice.data()), len);
  }

private:
  std::span<const std::uint8_t> data_;
  std::size_t pos_ = 0U;
};

// --- Estructuras de alto nivel del contenedor .myelin v1 ---

struct FileHeader {
  std::uint16_t version_major = kFormatVersionMajor;
  std::uint16_t version_minor = kFormatVersionMinor;
  ModelKind model_kind = ModelKind::SequentialNN;
  DType default_dtype = DType::Float32;
  std::uint8_t flags = 0U;
  std::uint32_t num_sections = 0U;
  std::uint64_t payload_bytes = 0U;
};

struct SectionRecord {
  std::uint32_t tag = 0U;
  std::uint32_t flags = kSectionFlagNone;
  std::vector<std::uint8_t> payload;
};

struct LayerDescriptor {
  LayerType type = LayerType::Linear;
  std::uint16_t flags = 0U;
  std::vector<std::uint8_t> hyperparams;
};

struct TensorRecord {
  std::string name;
  DType dtype = DType::Float32;
  std::vector<std::uint64_t> shape;
  std::vector<std::uint8_t> raw_data; // bytes little-endian

  std::uint64_t num_elements() const {
    if (shape.empty()) {
      return 0ULL;
    }
    std::uint64_t total = 1ULL;
    for (std::uint64_t dim : shape) {
      if (!checked_mul_u64(total, dim, total)) {
        throw std::overflow_error(
            "myelin::io::TensorRecord: desbordamiento en shape.");
      }
    }
    return total;
  }
};

struct MyelinFile {
  FileHeader header;
  std::vector<SectionRecord> sections;
};

// --- Codificación y decodificación del contenedor completo (.myelin v1) ---

inline std::vector<std::uint8_t> encode_container(const MyelinFile &file) {
  std::uint64_t payload_len = 0ULL;
  for (const auto &sec : file.sections) {
    std::uint64_t sec_total = 0ULL;
    if (!checked_add_u64(kSectionHeaderBytes,
                         static_cast<std::uint64_t>(sec.payload.size()),
                         sec_total) ||
        !checked_add_u64(payload_len, sec_total, payload_len)) {
      throw std::overflow_error(
          "myelin::io::encode_container: tamaño total desbordado.");
    }
  }
  if (file.sections.size() > std::numeric_limits<std::uint32_t>::max()) {
    throw std::invalid_argument(
        "myelin::io::encode_container: demasiadas secciones.");
  }

  ByteWriter w;
  w.reserve(static_cast<std::size_t>(kFileHeaderBytes + payload_len +
                                     kFileFooterBytes));

  // Cabecera fija (32 bytes)
  w.write_bytes(kMagic);
  w.write_u16(file.header.version_major);
  w.write_u16(file.header.version_minor);
  w.write_u16(static_cast<std::uint16_t>(file.header.model_kind));
  w.write_u8(static_cast<std::uint8_t>(file.header.default_dtype));
  w.write_u8(file.header.flags);
  w.write_u32(static_cast<std::uint32_t>(file.sections.size()));
  w.write_u64(payload_len);
  w.write_u32(0U); // reserved

  // Secciones TLV secuenciales
  for (const auto &sec : file.sections) {
    w.write_u32(sec.tag);
    w.write_u32(sec.flags);
    w.write_u64(static_cast<std::uint64_t>(sec.payload.size()));
    w.write_bytes(sec.payload);
  }

  // Pie CRC32 calculado exactamente sobre [0 .. size - 4)
  const std::uint32_t checksum = crc32(w.bytes());
  w.write_u32(checksum);
  return w.take_bytes();
}

inline MyelinFile decode_container(std::span<const std::uint8_t> bytes) {
  if (bytes.size() < kFileHeaderBytes + kFileFooterBytes) {
    throw std::runtime_error(
        "myelin::io::decode_container: archivo demasiado corto para ser "
        ".myelin válido.");
  }

  // 1) Verificar magic
  if (!std::equal(kMagic.begin(), kMagic.end(), bytes.begin())) {
    throw std::runtime_error(
        "myelin::io::decode_container: cabecera mágica inválida (no es "
        ".myelin).");
  }

  // 2) Verificar CRC32 sobre exactamente [0 .. size - 4)
  const std::size_t body_len = bytes.size() - kFileFooterBytes;
  const std::uint32_t computed_crc = crc32(bytes.subspan(0U, body_len));
  ByteReader footer_reader(bytes.subspan(body_len, kFileFooterBytes));
  const std::uint32_t stored_crc = footer_reader.read_u32();
  if (computed_crc != stored_crc) {
    throw std::runtime_error(
        "myelin::io::decode_container: CRC32 inválido (archivo corrupto).");
  }

  // 3) Leer y validar cabecera
  ByteReader r(bytes.subspan(0U, body_len));
  (void)r.read_bytes(kMagic.size());

  MyelinFile out;
  out.header.version_major = r.read_u16();
  out.header.version_minor = r.read_u16();
  if (out.header.version_major != kFormatVersionMajor) {
    throw std::runtime_error(
        "myelin::io::decode_container: versión mayor de formato no soportada (" +
        std::to_string(out.header.version_major) + ").");
  }

  out.header.model_kind = static_cast<ModelKind>(r.read_u16());
  const std::uint8_t raw_dtype = r.read_u8();
  if (!is_valid_dtype(raw_dtype)) {
    throw std::runtime_error(
        "myelin::io::decode_container: default_dtype desconocido (" +
        std::to_string(raw_dtype) + ").");
  }
  out.header.default_dtype = static_cast<DType>(raw_dtype);
  out.header.flags = r.read_u8();
  out.header.num_sections = r.read_u32();
  out.header.payload_bytes = r.read_u64();
  const std::uint32_t reserved = r.read_u32();
  if (reserved != 0U) {
    throw std::runtime_error(
        "myelin::io::decode_container: campo reservado distinto de 0.");
  }

  // Longitud exacta: rechaza truncamientos y bytes sobrantes
  if (out.header.payload_bytes != static_cast<std::uint64_t>(r.remaining())) {
    throw std::runtime_error(
        "myelin::io::decode_container: payload_bytes no coincide con el tamaño "
        "real del archivo.");
  }

  // Cota anti-OOM antes de reservar vector de secciones
  const std::uint64_t max_possible_sections =
      out.header.payload_bytes / kSectionHeaderBytes;
  if (static_cast<std::uint64_t>(out.header.num_sections) >
      max_possible_sections) {
    throw std::runtime_error(
        "myelin::io::decode_container: num_sections excede los bytes "
        "disponibles.");
  }

  out.sections.reserve(out.header.num_sections);
  for (std::uint32_t idx = 0U; idx < out.header.num_sections; ++idx) {
    SectionRecord sec;
    sec.tag = r.read_u32();
    sec.flags = r.read_u32();
    const std::uint64_t sec_bytes = r.read_u64();
    if (sec_bytes > static_cast<std::uint64_t>(r.remaining())) {
      throw std::runtime_error(
          "myelin::io::decode_container: tamaño de sección excede el archivo "
          "(truncado o manipulado).");
    }
    auto slice = r.read_bytes(static_cast<std::size_t>(sec_bytes));
    sec.payload.assign(slice.begin(), slice.end());
    out.sections.push_back(std::move(sec));
  }

  if (!r.eof()) {
    throw std::runtime_error(
        "myelin::io::decode_container: existen bytes sobrantes tras las "
        "secciones declaradas.");
  }

  return out;
}

// --- Codificación/decodificación de secciones estándar ---

inline std::vector<std::uint8_t> encode_metadata_section(
    const std::vector<std::pair<std::string, std::string>> &kv) {
  if (kv.size() > std::numeric_limits<std::uint32_t>::max()) {
    throw std::invalid_argument(
        "myelin::io::encode_metadata_section: demasiadas entradas.");
  }
  ByteWriter w;
  w.write_u32(static_cast<std::uint32_t>(kv.size()));
  for (const auto &[k, v] : kv) {
    w.write_string_u16(k);
    w.write_string_u16(v);
  }
  return w.take_bytes();
}

inline std::vector<std::pair<std::string, std::string>>
decode_metadata_section(std::span<const std::uint8_t> payload) {
  ByteReader r(payload);
  const std::uint32_t count = r.read_u32();
  if (static_cast<std::uint64_t>(count) > r.remaining() / 4U) {
    throw std::runtime_error(
        "myelin::io::decode_metadata_section: conteo excede el tamaño de la "
        "sección.");
  }
  std::vector<std::pair<std::string, std::string>> kv;
  kv.reserve(count);
  for (std::uint32_t i = 0U; i < count; ++i) {
    std::string k = r.read_string_u16();
    std::string v = r.read_string_u16();
    kv.emplace_back(std::move(k), std::move(v));
  }
  if (!r.eof()) {
    throw std::runtime_error(
        "myelin::io::decode_metadata_section: bytes sobrantes en sección.");
  }
  return kv;
}

inline std::vector<std::uint8_t>
encode_sequential_arch_section(const std::vector<LayerDescriptor> &layers) {
  if (layers.size() > std::numeric_limits<std::uint32_t>::max()) {
    throw std::invalid_argument(
        "myelin::io::encode_sequential_arch_section: demasiadas capas.");
  }
  ByteWriter w;
  w.write_u32(static_cast<std::uint32_t>(layers.size()));
  for (const auto &ld : layers) {
    if (ld.hyperparams.size() > std::numeric_limits<std::uint32_t>::max()) {
      throw std::invalid_argument(
          "myelin::io::encode_sequential_arch_section: payload de capa "
          "demasiado grande.");
    }
    w.write_u16(static_cast<std::uint16_t>(ld.type));
    w.write_u16(ld.flags);
    w.write_u32(static_cast<std::uint32_t>(ld.hyperparams.size()));
    w.write_bytes(ld.hyperparams);
  }
  return w.take_bytes();
}

inline std::vector<LayerDescriptor>
decode_sequential_arch_section(std::span<const std::uint8_t> payload) {
  ByteReader r(payload);
  const std::uint32_t count = r.read_u32();
  if (static_cast<std::uint64_t>(count) > r.remaining() / 8U) {
    throw std::runtime_error(
        "myelin::io::decode_sequential_arch_section: conteo de capas excede "
        "los bytes disponibles.");
  }

  std::vector<LayerDescriptor> layers;
  layers.reserve(count);
  for (std::uint32_t i = 0U; i < count; ++i) {
    LayerDescriptor ld;
    ld.type = static_cast<LayerType>(r.read_u16());
    ld.flags = r.read_u16();
    const std::uint32_t hp_bytes = r.read_u32();
    if (hp_bytes > r.remaining()) {
      throw std::runtime_error(
          "myelin::io::decode_sequential_arch_section: hyperparams_bytes "
          "excede el tamaño de la sección.");
    }
    auto slice = r.read_bytes(hp_bytes);
    ld.hyperparams.assign(slice.begin(), slice.end());
    layers.push_back(std::move(ld));
  }

  if (!r.eof()) {
    throw std::runtime_error(
        "myelin::io::decode_sequential_arch_section: bytes sobrantes en "
        "sección.");
  }
  return layers;
}

inline std::vector<std::uint8_t>
encode_tensor_table_section(const std::vector<TensorRecord> &tensors) {
  if (tensors.size() > std::numeric_limits<std::uint32_t>::max()) {
    throw std::invalid_argument(
        "myelin::io::encode_tensor_table_section: demasiados tensores.");
  }

  ByteWriter w;
  w.write_u32(static_cast<std::uint32_t>(tensors.size()));
  for (const auto &tr : tensors) {
    if (tr.shape.empty() || tr.shape.size() > kMaxTensorRank) {
      throw std::invalid_argument(
          "myelin::io::encode_tensor_table_section: rank inválido para '" +
          tr.name + "'.");
    }
    const std::size_t elem_size = dtype_size(tr.dtype);
    if (elem_size == 0U) {
      throw std::invalid_argument(
          "myelin::io::encode_tensor_table_section: dtype inválido.");
    }
    std::uint64_t expected_bytes = 0ULL;
    if (!checked_mul_u64(tr.num_elements(),
                         static_cast<std::uint64_t>(elem_size),
                         expected_bytes) ||
        expected_bytes != static_cast<std::uint64_t>(tr.raw_data.size())) {
      throw std::invalid_argument(
          "myelin::io::encode_tensor_table_section: tamaño de raw_data no "
          "coincide con shape * dtype_size en '" +
          tr.name + "'.");
    }

    w.write_string_u16(tr.name);
    w.write_u8(static_cast<std::uint8_t>(tr.dtype));
    w.write_u8(static_cast<std::uint8_t>(tr.shape.size()));
    for (std::uint64_t dim : tr.shape) {
      w.write_u64(dim);
    }
    w.write_u64(static_cast<std::uint64_t>(tr.raw_data.size()));
    w.write_bytes(tr.raw_data);
  }
  return w.take_bytes();
}

inline std::vector<TensorRecord>
decode_tensor_table_section(std::span<const std::uint8_t> payload) {
  ByteReader r(payload);
  const std::uint32_t count = r.read_u32();
  // Cada entrada ocupa al menos: name_len(2) + dtype(1) + rank(1) + data_bytes(8) = 12 bytes
  if (static_cast<std::uint64_t>(count) > r.remaining() / 12U) {
    throw std::runtime_error(
        "myelin::io::decode_tensor_table_section: conteo de tensores excede "
        "los bytes disponibles.");
  }

  std::vector<TensorRecord> tensors;
  tensors.reserve(count);
  for (std::uint32_t i = 0U; i < count; ++i) {
    TensorRecord tr;
    tr.name = r.read_string_u16();

    const std::uint8_t raw_dtype = r.read_u8();
    if (!is_valid_dtype(raw_dtype)) {
      throw std::runtime_error(
          "myelin::io::decode_tensor_table_section: dtype inválido en '" +
          tr.name + "'.");
    }
    tr.dtype = static_cast<DType>(raw_dtype);
    const std::size_t elem_size = dtype_size(tr.dtype);

    const std::uint8_t rank = r.read_u8();
    if (rank == 0U || rank > kMaxTensorRank) {
      throw std::runtime_error(
          "myelin::io::decode_tensor_table_section: rank inválido (" +
          std::to_string(rank) + ") en '" + tr.name + "'.");
    }
    if (static_cast<std::size_t>(rank) * sizeof(std::uint64_t) >
        r.remaining()) {
      throw std::runtime_error(
          "myelin::io::decode_tensor_table_section: shape truncado en '" +
          tr.name + "'.");
    }

    tr.shape.resize(rank);
    std::uint64_t num_elems = 1ULL;
    for (std::uint8_t d = 0U; d < rank; ++d) {
      tr.shape[d] = r.read_u64();
      if (!checked_mul_u64(num_elems, tr.shape[d], num_elems)) {
        throw std::runtime_error(
            "myelin::io::decode_tensor_table_section: desbordamiento en "
            "dimensiones de '" +
            tr.name + "'.");
      }
    }

    std::uint64_t expected_bytes = 0ULL;
    if (!checked_mul_u64(num_elems, static_cast<std::uint64_t>(elem_size),
                         expected_bytes)) {
      throw std::runtime_error(
          "myelin::io::decode_tensor_table_section: desbordamiento en tamaño "
          "en bytes de '" +
          tr.name + "'.");
    }

    const std::uint64_t stored_bytes = r.read_u64();
    if (stored_bytes != expected_bytes) {
      throw std::runtime_error(
          "myelin::io::decode_tensor_table_section: data_bytes no coincide con "
          "shape * dtype_size en '" +
          tr.name + "'.");
    }
    if (stored_bytes > static_cast<std::uint64_t>(r.remaining())) {
      throw std::runtime_error(
          "myelin::io::decode_tensor_table_section: data_bytes excede los "
          "bytes restantes del archivo en '" +
          tr.name + "'.");
    }

    auto raw_slice = r.read_bytes(static_cast<std::size_t>(stored_bytes));
    tr.raw_data.assign(raw_slice.begin(), raw_slice.end());
    tensors.push_back(std::move(tr));
  }

  if (!r.eof()) {
    throw std::runtime_error(
        "myelin::io::decode_tensor_table_section: bytes sobrantes en sección.");
  }
  return tensors;
}

// --- Helpers de lectura/escritura en disco ---

inline void write_file_bytes(const std::string &filepath,
                             std::span<const std::uint8_t> bytes) {
  std::ofstream ofs(filepath, std::ios::binary | std::ios::trunc);
  if (!ofs) {
    throw std::runtime_error("myelin::io::write_file_bytes: no se pudo abrir " +
                             filepath);
  }
  if (!bytes.empty()) {
    ofs.write(reinterpret_cast<const char *>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
  }
  ofs.flush();
  if (!ofs.good()) {
    throw std::runtime_error(
        "myelin::io::write_file_bytes: error al escribir " + filepath);
  }
}

inline std::vector<std::uint8_t> read_file_bytes(const std::string &filepath) {
  std::ifstream ifs(filepath, std::ios::binary | std::ios::ate);
  if (!ifs) {
    throw std::runtime_error("myelin::io::read_file_bytes: no se pudo abrir " +
                             filepath);
  }
  const std::ifstream::pos_type end_pos = ifs.tellg();
  if (end_pos < 0) {
    throw std::runtime_error(
        "myelin::io::read_file_bytes: no se pudo determinar el tamaño de " +
        filepath);
  }
  const auto total_size = static_cast<std::size_t>(end_pos);
  ifs.seekg(0, std::ios::beg);

  std::vector<std::uint8_t> buffer(total_size);
  if (total_size > 0U) {
    ifs.read(reinterpret_cast<char *>(buffer.data()),
             static_cast<std::streamsize>(total_size));
    if (!ifs.good()) {
      throw std::runtime_error(
          "myelin::io::read_file_bytes: error al leer " + filepath);
    }
  }
  return buffer;
}

} // namespace myelin::io
