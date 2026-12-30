#include <cstdint>
#include <iostream>
#include <span>
#include <string>
#include <vector>

#include <myelin/io/myelin_format.hpp>

#if defined(EIGEN_WORLD_VERSION) || defined(EIGEN_MAJOR_VERSION)
#error "myelin_format.hpp no debe depender de Eigen."
#endif

namespace io = myelin::io;

int main() {
  int failures = 0;
  auto check = [&](bool cond, const char *msg) {
    if (!cond) {
      std::cerr << "FAIL: " << msg << '\n';
      ++failures;
    }
  };

  // Vector estándar IEEE 802.3 CRC32: "123456789" -> 0xCBF43926
  const std::string probe = "123456789";
  const auto *probe_ptr = reinterpret_cast<const std::uint8_t *>(probe.data());
  const std::uint32_t c =
      io::crc32(std::span<const std::uint8_t>(probe_ptr, probe.size()));
  check(c == 0xCBF43926U, "CRC32 debe coincidir con el vector IEEE 802.3");

  // Round-trip de contenedor + TensorTable rank=3 (extensible) + modelo clásico
  io::TensorRecord tr;
  tr.name = "w_conv_like";
  tr.dtype = io::DType::Float32;
  tr.shape = {2ULL, 1ULL, 3ULL};
  io::ByteWriter bw;
  for (int i = 0; i < 6; ++i) {
    bw.write_f32(static_cast<float>(i) * 0.5f - 1.0f);
  }
  tr.raw_data = bw.take_bytes();

  io::MyelinFile file;
  file.header.model_kind = io::ModelKind::ClassicalML;
  file.header.default_dtype = io::DType::Float32;
  file.sections.push_back(io::SectionRecord{
      static_cast<std::uint32_t>(io::SectionTag::TensorTable),
      io::kSectionFlagNone, io::encode_tensor_table_section({tr})});

  const auto encoded = io::encode_container(file);

  // Recorrido secuencial puro tipo C11 con ByteReader sobre (ptr, remaining)
  {
    const std::size_t body_len = encoded.size() - io::kFileFooterBytes;
    io::ByteReader scan(std::span<const std::uint8_t>(encoded.data(), body_len));
    (void)scan.read_bytes(io::kMagic.size());
    (void)scan.read_u16(); // version_major
    (void)scan.read_u16(); // version_minor
    (void)scan.read_u16(); // model_kind
    (void)scan.read_u8();  // default_dtype
    (void)scan.read_u8();  // flags
    const std::uint32_t n_sec = scan.read_u32();
    const std::uint64_t p_bytes = scan.read_u64();
    const std::uint32_t res = scan.read_u32();

    check(scan.position() == io::kFileHeaderBytes && res == 0U &&
              p_bytes == scan.remaining() && n_sec == 1U,
          "Cabecera fija de 32 bytes debe ser recorrible secuencialmente");
    const std::uint32_t tag = scan.read_u32();
    (void)scan.read_u32(); // section flags
    const std::uint64_t sec_len = scan.read_u64();
    (void)scan.read_bytes(static_cast<std::size_t>(sec_len));
    check(tag == static_cast<std::uint32_t>(io::SectionTag::TensorTable) &&
              scan.eof(),
          "Recorrido TLV secuencial debe consumir exactamente hasta el pie CRC");
  }

  const auto decoded = io::decode_container(encoded);
  check(decoded.header.version_major == io::kFormatVersionMajor &&
            decoded.header.model_kind == io::ModelKind::ClassicalML,
        "Cabecera decodificada incorrecta");
  check(decoded.sections.size() == 1U, "Debe haber 1 sección");

  const auto dec_tensors =
      io::decode_tensor_table_section(decoded.sections[0].payload);
  check(dec_tensors.size() == 1U && dec_tensors[0].name == "w_conv_like" &&
            dec_tensors[0].shape ==
                (std::vector<std::uint64_t>{2ULL, 1ULL, 3ULL}) &&
            dec_tensors[0].raw_data == tr.raw_data,
        "TensorRecord rank=3 debe sobrevivir round-trip sin Eigen");

  if (failures > 0) {
    std::cerr << "test_format_standalone: " << failures << " fallos.\n";
    return 1;
  }
  std::cout << "test_format_standalone: OK\n";
  return 0;
}
