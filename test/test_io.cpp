#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <myelin/myelin.hpp>

using myelin::Matrixd;
using myelin::Matrixf;
using myelin::MatrixT;
using myelin::NoGradGuard;
using myelin::RowVectord;
using myelin::Tensord;
using myelin::Tensorf;
using myelin::TensorT;
namespace data = myelin::data;
namespace io = myelin::io;
namespace nn = myelin::nn;

namespace {

int g_failures = 0;

void check(bool cond, const char *msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << '\n';
    ++g_failures;
  }
}

template <typename Exc, typename Fn>
void check_throws(Fn &&fn, const char *msg) {
  bool caught = false;
  try {
    fn();
  } catch (const Exc &) {
    caught = true;
  } catch (...) {
    caught = false;
  }
  check(caught, msg);
}

struct ScopedFileRemover {
  std::string path;
  ~ScopedFileRemover() { std::remove(path.c_str()); }
};

template <typename Scalar>
bool matrices_bitwise_equal(const MatrixT<Scalar> &a,
                            const MatrixT<Scalar> &b) {
  if (a.rows() != b.rows() || a.cols() != b.cols()) {
    return false;
  }
  if (a.size() == 0) {
    return true;
  }
  return std::memcmp(a.data(), b.data(),
                     static_cast<std::size_t>(a.size()) * sizeof(Scalar)) == 0;
}

void patch_crc32(std::vector<std::uint8_t> &bytes) {
  const std::size_t body = bytes.size() - io::kFileFooterBytes;
  const std::uint32_t c =
      io::crc32(std::span<const std::uint8_t>(bytes.data(), body));
  io::ByteWriter w;
  w.write_u32(c);
  std::memcpy(bytes.data() + body, w.bytes().data(), io::kFileFooterBytes);
}

template <typename Scalar> void test_roundtrip_bit_exact(const char *tag) {
  nn::manual_seed(2026ULL);

  // Modelo con todas las capas soportadas + variantes sin bias / sin affine /
  // con running stats poblados.
  nn::SequentialT<Scalar> model;
  model.template emplace<nn::LinearT<Scalar>>(4, 6, false,
                                              nn::InitScheme::HeNormal)
      .template emplace<nn::BatchNorm1dT<Scalar>>(6, static_cast<Scalar>(1e-5),
                                                  static_cast<Scalar>(0.2),
                                                  true, true)
      .template emplace<nn::LeakyReLUT<Scalar>>(static_cast<Scalar>(0.15))
      .template emplace<nn::DropoutT<Scalar>>(static_cast<Scalar>(0.25))
      .template emplace<nn::LinearT<Scalar>>(6, 5, true,
                                             nn::InitScheme::XavierUniform)
      .template emplace<nn::LayerNormT<Scalar>>(5, static_cast<Scalar>(1e-5),
                                                true)
      .template emplace<nn::TanhT<Scalar>>()
      .template emplace<nn::BatchNorm1dT<Scalar>>(5, static_cast<Scalar>(1e-5),
                                                  static_cast<Scalar>(0.1),
                                                  false, false)
      .template emplace<nn::ReLUT<Scalar>>()
      .template emplace<nn::LinearT<Scalar>>(5, 3, true,
                                             nn::InitScheme::XavierNormal)
      .template emplace<nn::SigmoidT<Scalar>>()
      .template emplace<nn::SoftmaxT<Scalar>>();

  // Columna 3 constante (2.0) para verificar StandardScaler sin NaN
  MatrixT<Scalar> x_train(4, 4);
  x_train << static_cast<Scalar>(1.2), static_cast<Scalar>(-0.5),
      static_cast<Scalar>(3.4), static_cast<Scalar>(2.0),
      static_cast<Scalar>(-2.1), static_cast<Scalar>(0.8),
      static_cast<Scalar>(0.3), static_cast<Scalar>(2.0),
      static_cast<Scalar>(0.7), static_cast<Scalar>(1.9),
      static_cast<Scalar>(-1.4), static_cast<Scalar>(2.0),
      static_cast<Scalar>(2.5), static_cast<Scalar>(-1.2),
      static_cast<Scalar>(0.9), static_cast<Scalar>(2.0);

  data::StandardScalerT<Scalar> scaler(static_cast<Scalar>(1e-6));
  const MatrixT<Scalar> x_scaled = scaler.fit_transform(x_train);

  // Dos pasos en train() para poblar running_mean y running_var reales
  (void)model(TensorT<Scalar>::from_matrix(x_scaled, false));
  (void)model(TensorT<Scalar>::from_matrix(
      x_scaled * static_cast<Scalar>(1.1), false));

  const std::vector<std::pair<std::string, std::string>> meta = {
      {"producer", "myElin"},
      {"precision", tag},
      {"task", "unit_test"},
  };

  const std::string filepath =
      std::string("test_io_roundtrip_") + tag + ".myelin";
  ScopedFileRemover cleanup{filepath};
  io::save_model<Scalar>(model, filepath, &scaler, meta);

  auto loaded_pkg = io::load_model_package<Scalar>(filepath);

  check(loaded_pkg.metadata == meta,
        "Metadatos cargados deben coincidir exactamente");
  check(loaded_pkg.scaler.has_value() && loaded_pkg.scaler->is_fitted() &&
            loaded_pkg.scaler->eps() == scaler.eps(),
        "StandardScaler debe cargarse ajustado y preservar eps");
  check(matrices_bitwise_equal(loaded_pkg.scaler->transform(x_train), x_scaled),
        "StandardScaler cargado debe producir salida bit-exacta");

  // Comparar parámetros y buffers bit a bit
  const auto orig_params = model.parameters();
  const auto load_params = loaded_pkg.model.parameters();
  check(orig_params.size() == load_params.size(),
        "Número de parámetros cargados debe coincidir");
  for (std::size_t i = 0; i < orig_params.size(); ++i) {
    check(matrices_bitwise_equal(orig_params[i].const_matrix(),
                                 load_params[i].const_matrix()),
          "Parámetro cargado debe ser bit-exacto");
  }

  const auto orig_bufs = model.buffers();
  const auto load_bufs = loaded_pkg.model.buffers();
  check(orig_bufs.size() == load_bufs.size(),
        "Número de buffers (BatchNorm running stats) debe coincidir");
  for (std::size_t i = 0; i < orig_bufs.size(); ++i) {
    check(matrices_bitwise_equal(orig_bufs[i], load_bufs[i]),
          "Buffer cargado debe ser bit-exacto");
  }

  // Comparar inferencia bit a bit en eval() + NoGradGuard
  MatrixT<Scalar> x_eval(2, 4);
  x_eval << static_cast<Scalar>(0.4), static_cast<Scalar>(-1.1),
      static_cast<Scalar>(2.2), static_cast<Scalar>(2.0),
      static_cast<Scalar>(-0.9), static_cast<Scalar>(1.6),
      static_cast<Scalar>(-0.3), static_cast<Scalar>(2.0);

  nn::EvalGuard g1(model);
  nn::EvalGuard g2(loaded_pkg.model);
  NoGradGuard ng;

  const TensorT<Scalar> out_orig =
      model(TensorT<Scalar>::from_matrix(scaler.transform(x_eval), false));
  const TensorT<Scalar> out_load = loaded_pkg.model(
      TensorT<Scalar>::from_matrix(loaded_pkg.scaler->transform(x_eval), false));

  check(matrices_bitwise_equal(out_orig.const_matrix(),
                               out_load.const_matrix()),
        "Inferencia eval() tras cargar .myelin debe ser bit-exacta");
}

void test_optional_and_mandatory_unknown_sections() {
  nn::manual_seed(7ULL);
  nn::Sequential model;
  model.emplace<nn::Linear>(2, 3).emplace<nn::ReLU>();

  const auto base_bytes = io::serialize_model<float>(model);
  io::MyelinFile container = io::decode_container(base_bytes);

  // 1) Sección desconocida marcada como opcional -> debe saltarse bien
  container.sections.push_back(io::SectionRecord{
      static_cast<std::uint32_t>(io::SectionTag::QuantParams),
      io::kSectionFlagOptional, {0xAAU, 0xBBU, 0xCCU, 0xDDU}});
  const auto with_opt = io::encode_container(container);
  const auto pkg_ok = io::deserialize_model<float>(with_opt);
  check(pkg_ok.model.size() == 2U,
        "Sección desconocida opcional debe ignorarse sin error");

  // 2) Marcarla como obligatoria -> debe rechazarla
  container.sections.back().flags = io::kSectionFlagNone;
  const auto with_mand = io::encode_container(container);
  check_throws<std::runtime_error>(
      [&]() { (void)io::deserialize_model<float>(with_mand); },
      "Sección desconocida obligatoria debe lanzar runtime_error");
}

void test_scaler_from_stats() {
  RowVectord m(2);
  m << 10.0, 5.0;
  RowVectord s(2);
  s << 2.0, 0.0;

  const auto sc = data::StandardScalerd::from_stats(m, s, 1e-4);
  check(sc.is_fitted() && sc.eps() == 1e-4 && sc.scale()(0) == 2.0 &&
            sc.scale()(1) == 1.0,
        "from_stats debe activar fitted_, preservar eps y proteger std == 0");

  Matrixd x(2, 2);
  x << 12.0, 5.0, 8.0, 5.0;
  const Matrixd z = sc.transform(x);
  check(z.allFinite() && std::abs(z(0, 0) - 1.0) < 1e-12 &&
            std::abs(z(1, 0) + 1.0) < 1e-12 && z(0, 1) == 0.0 && z(1, 1) == 0.0,
        "from_stats debe transformar columnas normales y constantes sin NaN");

  RowVectord bad_s(2);
  bad_s << 1.0, -0.5;
  check_throws<std::invalid_argument>(
      [&]() { (void)data::StandardScalerd::from_stats(m, bad_s); },
      "from_stats con std_dev negativo debe lanzar invalid_argument");
}

void test_corruption_truncation_and_anti_oom() {
  nn::manual_seed(11ULL);
  nn::Sequential model;
  model.emplace<nn::Linear>(3, 2).emplace<nn::Tanh>();
  const auto valid = io::serialize_model<float>(model);

  // 1) Buffer vacío y truncado en cabecera / cuerpo / footer
  check_throws<std::runtime_error>(
      []() { (void)io::deserialize_model<float>({}); },
      "Buffer vacío debe fallar");
  check_throws<std::runtime_error>(
      [&]() {
        (void)io::deserialize_model<float>(
            std::span<const std::uint8_t>(valid.data(), 16U));
      },
      "Cabecera truncada debe fallar");
  check_throws<std::runtime_error>(
      [&]() {
        (void)io::deserialize_model<float>(
            std::span<const std::uint8_t>(valid.data(), valid.size() - 5U));
      },
      "Payload truncado debe fallar");

  // 2) Bytes extra al final (falla CRC) y bytes sobrantes CON CRC válido (falla longitud)
  {
    auto extra = valid;
    extra.push_back(0x00U);
    check_throws<std::runtime_error>(
        [&]() { (void)io::deserialize_model<float>(extra); },
        "Archivo con bytes extra debe fallar");

    auto extra_crc = valid;
    extra_crc.insert(extra_crc.end() - io::kFileFooterBytes, 0x42U);
    patch_crc32(extra_crc);
    check_throws<std::runtime_error>(
        [&]() { (void)io::deserialize_model<float>(extra_crc); },
        "Bytes sobrantes con CRC válido deben fallar por longitud exacta");
  }

  // 3) Cabecera mágica corrupta
  {
    auto bad_magic = valid;
    bad_magic[0] = 'X';
    check_throws<std::runtime_error>(
        [&]() { (void)io::deserialize_model<float>(bad_magic); },
        "Magic inválido debe fallar");
  }

  // 4) Bit flip en payload -> detectado por CRC32
  {
    auto flipped = valid;
    flipped[io::kFileHeaderBytes + 8U] ^= 0x01U;
    check_throws<std::runtime_error>(
        [&]() { (void)io::deserialize_model<float>(flipped); },
        "Bit flip en payload debe ser detectado por CRC32");
  }

  // 5) Versión mayor incompatible (con CRC recalculado válido)
  {
    auto bad_ver = valid;
    bad_ver[8] = 99U; // version_major = 99
    bad_ver[9] = 0U;
    patch_crc32(bad_ver);
    check_throws<std::runtime_error>(
        [&]() { (void)io::deserialize_model<float>(bad_ver); },
        "Versión mayor incompatible debe fallar");
  }

  // 6) Desajuste de dtype (guardado en float32, cargado en double)
  check_throws<std::runtime_error>(
      [&]() { (void)io::deserialize_model<double>(valid); },
      "Cargar modelo float32 como double debe lanzar runtime_error");

  // 7) Anti-OOM #1: multiplicación de shape con desbordamiento uint64 (CRC válido)
  {
    io::ByteWriter sec;
    sec.write_u32(1U);
    sec.write_string_u16("bomb_overflow");
    sec.write_u8(static_cast<std::uint8_t>(io::DType::Float32));
    sec.write_u8(2U);
    sec.write_u64(0x100000000ULL);
    sec.write_u64(0x100000000ULL); // 2^32 * 2^32 = overflow u64
    sec.write_u64(0ULL);

    io::MyelinFile malicious;
    malicious.sections.push_back(io::SectionRecord{
        static_cast<std::uint32_t>(io::SectionTag::TensorTable),
        io::kSectionFlagNone, sec.take_bytes()});
    const auto crafted = io::encode_container(malicious);

    check_throws<std::runtime_error>(
        [&]() {
          const auto dec = io::decode_container(crafted);
          (void)io::decode_tensor_table_section(dec.sections[0].payload);
        },
        "Shape con overflow aritmético debe rechazarse antes de reservar");
  }

  // 8) Anti-OOM #2: tensor de 4 GB declarado en un archivo de < 100 bytes
  {
    io::ByteWriter sec;
    sec.write_u32(1U);
    sec.write_string_u16("bomb_huge");
    sec.write_u8(static_cast<std::uint8_t>(io::DType::Float32));
    sec.write_u8(2U);
    sec.write_u64(1000000ULL);
    sec.write_u64(1000ULL);
    sec.write_u64(4000000000ULL);

    io::MyelinFile malicious;
    malicious.sections.push_back(io::SectionRecord{
        static_cast<std::uint32_t>(io::SectionTag::TensorTable),
        io::kSectionFlagNone, sec.take_bytes()});
    const auto crafted = io::encode_container(malicious);

    check_throws<std::runtime_error>(
        [&]() {
          const auto dec = io::decode_container(crafted);
          (void)io::decode_tensor_table_section(dec.sections[0].payload);
        },
        "Tensor mayor que los bytes restantes debe rechazarse sin OOM");
  }

  // 9) Anti-OOM #3: rank > kMaxTensorRank
  {
    io::ByteWriter sec;
    sec.write_u32(1U);
    sec.write_string_u16("bad_rank");
    sec.write_u8(static_cast<std::uint8_t>(io::DType::Float32));
    sec.write_u8(static_cast<std::uint8_t>(io::kMaxTensorRank + 1U));
    check_throws<std::runtime_error>(
        [&]() { (void)io::decode_tensor_table_section(sec.bytes()); },
        "rank > kMaxTensorRank debe fallar");
  }

  // 10) Anti-OOM #4: Linear gigante (1e6 x 1e6) en SequentialArch sin tensor
  {
    io::ByteWriter hp;
    hp.write_u64(1000000ULL);
    hp.write_u64(1000000ULL);
    hp.write_u8(0U);
    io::LayerDescriptor ld{io::LayerType::Linear, 0U, hp.take_bytes()};

    io::MyelinFile malicious;
    malicious.sections.push_back(io::SectionRecord{
        static_cast<std::uint32_t>(io::SectionTag::SequentialArch),
        io::kSectionFlagNone, io::encode_sequential_arch_section({ld})});
    malicious.sections.push_back(io::SectionRecord{
        static_cast<std::uint32_t>(io::SectionTag::TensorTable),
        io::kSectionFlagNone, io::encode_tensor_table_section({})});
    const auto crafted = io::encode_container(malicious);

    check_throws<std::runtime_error>(
        [&]() { (void)io::deserialize_model<float>(crafted); },
        "Linear gigante sin tensor en TensorTable debe fallar antes de "
        "reservar");
  }

  // 11) Modelo vacío y ruta inexistente
  check_throws<std::invalid_argument>(
      []() {
        nn::Sequential empty_model;
        (void)io::serialize_model<float>(empty_model);
      },
      "Serializar Sequential vacío debe lanzar invalid_argument");

  check_throws<std::runtime_error>(
      []() { (void)io::load_model<float>("/no_existe_myelin_dir/m.myelin"); },
      "Cargar ruta inexistente debe lanzar runtime_error");
}

} // namespace

int main() {
  test_roundtrip_bit_exact<float>("f32");
  test_roundtrip_bit_exact<double>("f64");
  test_optional_and_mandatory_unknown_sections();
  test_scaler_from_stats();
  test_corruption_truncation_and_anti_oom();

  if (g_failures > 0) {
    std::cerr << "test_io: " << g_failures << " fallos.\n";
    return 1;
  }

  std::cout << "test_io: OK\n";
  return 0;
}
