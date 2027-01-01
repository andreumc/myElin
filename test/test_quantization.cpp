#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include <myelin/myelin.hpp>

using myelin::Loss;
using myelin::Matrixd;
using myelin::Matrixf;
using myelin::NoGradGuard;
using myelin::Tensorf;
namespace data = myelin::data;
namespace infer = myelin::infer;
namespace io = myelin::io;
namespace metrics = myelin::metrics;
namespace nn = myelin::nn;
namespace optim = myelin::optim;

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

void test_round_nearest_even() {
  check(infer::round_nearest_even_i64(0.0) == 0LL, "RNE(0.0) == 0");
  check(infer::round_nearest_even_i64(0.5) == 0LL, "RNE(0.5) == 0 (par)");
  check(infer::round_nearest_even_i64(1.5) == 2LL, "RNE(1.5) == 2 (par)");
  check(infer::round_nearest_even_i64(2.5) == 2LL, "RNE(2.5) == 2 (par)");
  check(infer::round_nearest_even_i64(3.5) == 4LL, "RNE(3.5) == 4 (par)");
  check(infer::round_nearest_even_i64(-0.5) == 0LL, "RNE(-0.5) == 0 (par)");
  check(infer::round_nearest_even_i64(-1.5) == -2LL, "RNE(-1.5) == -2 (par)");
  check(infer::round_nearest_even_i64(-2.5) == -2LL, "RNE(-2.5) == -2 (par)");
  check(infer::round_nearest_even_i64(0.49) == 0LL, "RNE(0.49) == 0");
  check(infer::round_nearest_even_i64(0.51) == 1LL, "RNE(0.51) == 1");
  check(infer::round_nearest_even_i64(-0.51) == -1LL, "RNE(-0.51) == -1");
}

void test_exact_int8_int32_arithmetic_and_relu_fusion() {
  nn::Sequential model;
  auto lin = std::make_shared<nn::Linear>(3, 2, true, nn::InitScheme::Zeros);
  lin->weight().matrix() << 1.27f, -0.635f,
                           -0.635f,  1.27f,
                            0.0f,    0.635f;
  lin->bias().matrix() << 0.1f, -0.5f;
  model.add(lin);
  model.emplace<nn::ReLU>();

  // Calibración con max_abs = 1.27 -> act_scale = 0.01 exacto (en float)
  Matrixf x_cal(2, 3);
  x_cal << 1.27f, -0.50f, 0.25f,
          -0.25f,  0.75f, -1.00f;

  const auto qm = infer::quantize_ptq(model, x_cal);
  check(qm.num_stages() == 1U && qm.num_quantized_linear() == 1U,
        "Linear -> ReLU debe fusionarse en 1 sola etapa QuantizedLinearLayer");

  const auto *ql = std::get_if<infer::QuantizedLinearLayer>(&qm.stages[0]);
  check(ql != nullptr && ql->fuse_relu,
        "La etapa 0 debe ser QuantizedLinearLayer con fuse_relu=true");

  // Entradas de prueba separadas del conjunto de calibración
  Matrixf x_test(2, 3);
  x_test << 0.50f, -0.25f, 0.75f,
           -1.00f, -0.80f, -0.40f;

  const Matrixf y_q = qm.predict(x_test);

  // Cálculo de referencia int8 -> int32 paso a paso
  const float act_scale = 1.27f / 127.0f;
  const float inv_act = 1.0f / act_scale;
  const float w_scales[2] = {1.27f / 127.0f, 1.27f / 127.0f};

  for (Eigen::Index r = 0; r < x_test.rows(); ++r) {
    std::int8_t qx[3];
    for (int i = 0; i < 3; ++i) {
      qx[i] = infer::quantize_symmetric_i8(x_test(r, i), inv_act);
    }
    for (int j = 0; j < 2; ++j) {
      const float eff_s = act_scale * w_scales[j];
      const auto qb = static_cast<std::int32_t>(infer::round_nearest_even_i64(
          static_cast<double>(lin->bias()(0, j)) / static_cast<double>(eff_s)));
      std::int32_t acc = qb;
      for (int i = 0; i < 3; ++i) {
        const std::int8_t qw = infer::quantize_symmetric_i8(
            lin->weight()(i, j), 1.0f / w_scales[j]);
        acc += static_cast<std::int32_t>(qx[i]) * static_cast<std::int32_t>(qw);
      }
      if (acc < 0) {
        acc = 0;
      }
      const float expected = static_cast<float>(acc) * eff_s;
      check(y_q(r, j) == expected,
            "Salida cuantizada debe coincidir exactamente con la referencia "
            "int8 -> int32");
    }
  }
}

void test_dead_channels_and_zero_calibration() {
  // Caso 1: canal muerto en pesos (columna 1 = 0) con sesgo positivo y negativo
  {
    nn::Sequential model;
    auto lin = std::make_shared<nn::Linear>(3, 3, true, nn::InitScheme::Zeros);
    lin->weight().matrix() << 0.5f, 0.0f, 0.0f,
                             -0.4f, 0.0f, 0.0f,
                              0.2f, 0.0f, 0.0f;
    lin->bias().matrix() << 0.1f, 2.5f, -1.5f;
    model.add(lin);
    model.emplace<nn::ReLU>();

    Matrixf x_cal(2, 3);
    x_cal << 1.0f, -0.5f, 0.3f,
            -0.8f,  0.4f, 0.9f;

    const auto qm = infer::quantize_ptq(model, x_cal);
    const Matrixf y_q = qm.predict(x_cal);

    check(y_q.allFinite(), "Canales muertos no deben producir NaN/Inf");
    for (Eigen::Index r = 0; r < y_q.rows(); ++r) {
      check(std::abs(y_q(r, 1) - 2.5f) < 1e-6f,
            "Canal muerto con sesgo positivo debe devolver su sesgo exacto");
      check(y_q(r, 2) == 0.0f,
            "Canal muerto con sesgo negativo + ReLU fusionada debe dar 0");
    }

    // Round-trip .myelin con bias_fallback activo
    const auto blob = infer::serialize_quantized_model(qm);
    const auto reloaded = infer::deserialize_quantized_model(blob);
    const Matrixf y_rel = reloaded.predict(x_cal);
    check(std::memcmp(y_q.data(), y_rel.data(),
                      static_cast<std::size_t>(y_q.size()) * sizeof(float)) == 0,
          "Round-trip .myelin con canales muertos debe ser bit-exacto");
  }

  // Caso 2: calibración completamente nula (act_scale == 0)
  {
    nn::Sequential model;
    auto lin = std::make_shared<nn::Linear>(2, 2, true, nn::InitScheme::Zeros);
    lin->weight().matrix() << 1.0f, -1.0f, 0.5f, 0.5f;
    lin->bias().matrix() << 1.25f, -0.75f;
    model.add(lin);

    Matrixf x_zero = Matrixf::Zero(4, 2);
    const auto qm = infer::quantize_ptq(model, x_zero);
    const Matrixf y_q = qm.predict(x_zero);
    check(y_q.allFinite() && std::abs(y_q(0, 0) - 1.25f) < 1e-6f &&
              std::abs(y_q(0, 1) + 0.75f) < 1e-6f,
          "act_scale == 0 debe manejarse sin división por cero ni NaN");
  }

  // Caso 3: sesgo gigante respecto a eff_scale -> debe activar bias_fallback sin overflow int32
  {
    nn::Sequential model;
    auto lin = std::make_shared<nn::Linear>(2, 2, true, nn::InitScheme::Zeros);
    lin->weight().matrix() << 1e-4f, 1.0f,
                             -1e-4f, 0.5f;
    lin->bias().matrix() << 100.0f, 0.25f;
    model.add(lin);
    model.emplace<nn::ReLU>();

    Matrixf x_cal(2, 2);
    x_cal << 1e-2f, -1e-2f,
             5e-3f,  1e-2f;

    const auto qm = infer::quantize_ptq(model, x_cal);
    const auto *ql = std::get_if<infer::QuantizedLinearLayer>(&qm.stages[0]);
    check(ql != nullptr && ql->has_bias_fallback && ql->q_bias[0] == 0,
          "Sesgo fuera de rango int32 debe desviarse a bias_fallback");
    const Matrixf y_q = qm.predict(x_cal);
    check(y_q.allFinite() && std::abs(y_q(0, 0) - 100.0f) < 1e-2f,
          "Salida con bias_fallback por overflow int32 debe mantenerse exacta");
  }
}

void test_fp32_fallbacks_and_non_adjacent_stages() {
  nn::manual_seed(123ULL);
  // StandardScaler -> ReLU -> Linear -> LeakyReLU -> BatchNorm1d -> Sigmoid ->
  // Softmax (ni Scaler ni BN son plegables; todas las no linealidades en FP32)
  nn::Sequential model;
  model.emplace<nn::ReLU>()
      .emplace<nn::Linear>(3, 4, true, nn::InitScheme::XavierUniform)
      .emplace<nn::LeakyReLU>(0.2f)
      .emplace<nn::BatchNorm1d>(4, 1e-5f, 0.2f, true, true)
      .emplace<nn::Sigmoid>()
      .emplace<nn::Softmax>();

  std::mt19937_64 rng(77ULL);
  std::normal_distribution<float> dist(0.0f, 1.5f);
  Matrixf x_cal(64, 3);
  Matrixf x_test(16, 3);
  for (Eigen::Index r = 0; r < x_cal.rows(); ++r) {
    for (Eigen::Index c = 0; c < 3; ++c) {
      x_cal(r, c) = dist(rng) + static_cast<float>(c) * 2.0f;
    }
  }
  for (Eigen::Index r = 0; r < x_test.rows(); ++r) {
    for (Eigen::Index c = 0; c < 3; ++c) {
      x_test(r, c) = dist(rng) + static_cast<float>(c) * 2.0f;
    }
  }

  data::StandardScaler scaler;
  const Matrixf x_cal_s = scaler.fit_transform(x_cal);
  (void)model(Tensorf::from_matrix(x_cal_s, false)); // poblar running stats

  const auto qm = infer::quantize_ptq(model, x_cal, {}, &scaler);
  check(qm.input_scaler.has_value() && qm.input_affine.has_value(),
        "StandardScaler no adyacente debe conservarse como etapa afín FP32");
  check(qm.num_quantized_linear() == 1U && qm.num_stages() == 6U,
        "Número de etapas con fallbacks FP32 incorrecto");

  nn::EvalGuard eg(model);
  NoGradGuard ng;
  const Matrixf y_fp32 =
      model(Tensorf::from_matrix(scaler.transform(x_test), false))
          .const_matrix();
  const Matrixf y_int8 = qm.predict(x_test);

  const float max_err = (y_fp32 - y_int8).cwiseAbs().maxCoeff();
  check(y_int8.allFinite() && max_err < 0.03f,
        "Error FP32 vs INT8 con fallbacks (LeakyReLU/BN/Sigmoid/Softmax) "
        "debe estar acotado");

  // Round-trip completo en .myelin
  const auto blob = infer::serialize_quantized_model(qm);
  const auto reloaded = infer::deserialize_quantized_model(blob);
  const Matrixf y_rel = reloaded.predict(x_test);
  check(std::memcmp(y_int8.data(), y_rel.data(),
                    static_cast<std::size_t>(y_int8.size()) * sizeof(float)) ==
            0,
        "Round-trip .myelin con etapas FP32 fallback debe ser bit-exacto");
}

void test_pytorch_imported_model_ptq(const std::string &fixtures_dir) {
  auto pkg =
      io::load_model_package<float>(fixtures_dir + "/pytorch_model_f32.myelin");

  // Conjunto de calibración determinista SEPARADO del conjunto de prueba
  std::mt19937_64 rng(202601ULL);
  std::normal_distribution<float> n0(0.0f, 1.0f);
  Matrixf x_cal(128, 4);
  for (Eigen::Index r = 0; r < x_cal.rows(); ++r) {
    x_cal(r, 0) = 10.5f + 2.5f * n0(rng);
    x_cal(r, 1) = 0.01f + 0.04f * n0(rng);
    x_cal(r, 2) = 0.8f + 1.6f * n0(rng);
    x_cal(r, 3) = 5.0f; // columna constante del fixture
  }

  // Conjunto de test disjunto (generado con otra semilla)
  std::mt19937_64 rng_test(202602ULL);
  Matrixf x_test(32, 4);
  for (Eigen::Index r = 0; r < x_test.rows(); ++r) {
    x_test(r, 0) = 10.5f + 2.5f * n0(rng_test);
    x_test(r, 1) = 0.01f + 0.04f * n0(rng_test);
    x_test(r, 2) = 0.8f + 1.6f * n0(rng_test);
    x_test(r, 3) = 5.0f;
  }

  nn::EvalGuard eg(pkg.model);
  NoGradGuard ng;
  const Matrixf y_fp32 =
      pkg.model(Tensorf::from_matrix(pkg.scaler->transform(x_test), false))
          .const_matrix();

  for (infer::CalibrationMethod method :
       {infer::CalibrationMethod::MinMax,
        infer::CalibrationMethod::Percentile}) {
    infer::QuantConfig cfg;
    cfg.method = method;
    cfg.percentile = 99.5;
    cfg.fuse_relu = true;

    const auto qm = infer::quantize_ptq(pkg, x_cal, cfg);

    // En pytorch_model_f32.myelin: 4 Linear, 1 LeakyReLU, 1 LayerNorm,
    // 1 ReLU tras LayerNorm (NO fusionable con Linear), 1 Tanh => 8 etapas
    check(qm.num_quantized_linear() == 4U && qm.num_stages() == 8U,
          "El fixture PyTorch debe conservar ReLU tras LayerNorm sin fusionar "
          "erróneamente");
    check(qm.input_scaler.has_value() && qm.input_affine.has_value(),
          "Por defecto en PTQ, StandardScaler se conserva como etapa afín FP32 "
          "para preservar el rango dinámico entre sensores");

    const Matrixf y_int8 = qm.predict(x_test);
    const float mae =
        (y_fp32 - y_int8).cwiseAbs().sum() / static_cast<float>(y_fp32.size());
    const float max_err = (y_fp32 - y_int8).cwiseAbs().maxCoeff();
    check(y_int8.allFinite() && mae < 0.01f && max_err < 0.05f,
          "Degradación PTQ INT8 sobre modelo real de PyTorch debe ser muy baja");

    // Verificar guardado/carga en disco .myelin cuantizado
    const std::string qpath = "test_quant_pytorch.myelin";
    ScopedFileRemover cleanup{qpath};
    infer::save_quantized_model(qm, qpath);
    const auto reloaded = infer::load_quantized_model(qpath);
    const Matrixf y_rel = reloaded.predict(x_test);
    check(std::memcmp(y_int8.data(), y_rel.data(),
                      static_cast<std::size_t>(y_int8.size()) * sizeof(float)) ==
              0,
          "Recarga de pytorch_model cuantizado debe ser bit-exacta");
  }

  // Verificar también opt-in fold_input_scaler=true (pliega el scaler en Linear_0)
  {
    infer::QuantConfig fold_cfg;
    fold_cfg.fold_input_scaler = true;
    const auto qm_folded = infer::quantize_ptq(pkg, x_cal, fold_cfg);
    check(!qm_folded.input_scaler.has_value() &&
              !qm_folded.input_affine.has_value(),
          "fold_input_scaler=true debe absorber StandardScaler en Linear_0");
    check(qm_folded.predict(x_test).allFinite(),
          "Predicción con fold_input_scaler=true debe ser finita");
  }

  // Verificar también instanciación con Scalar = double (fixture f64)
  {
    auto pkg_d = io::load_model_package<double>(fixtures_dir +
                                                "/pytorch_model_f64.myelin");
    const Matrixd x_cal_d = x_cal.cast<double>();
    const Matrixd x_test_d = x_test.cast<double>();
    nn::EvalGuard eg_d(pkg_d.model);
    const Matrixf y_fp64_as_f =
        pkg_d.model(myelin::Tensord::from_matrix(
                        pkg_d.scaler->transform(x_test_d), false))
            .const_matrix()
            .cast<float>();
    const auto qm_d = infer::quantize_ptq(pkg_d, x_cal_d);
    const Matrixf y_int8_d = qm_d.predict(x_test);
    const float mae_d = (y_fp64_as_f - y_int8_d).cwiseAbs().sum() /
                        static_cast<float>(y_fp64_as_f.size());
    check(y_int8_d.allFinite() && mae_d < 0.01f,
          "quantize_ptq<double> debe cuantizar limpiamente modelos float64");
  }
}

void test_spiral_accuracy_and_compression_ratio() {
  // Generar espiral de 3 clases con 3 particiones disjuntas: train, cal, test
  auto make_spiral = [](std::size_t per_class, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> noise(0.0f, 0.12f);
    const Eigen::Index total = static_cast<Eigen::Index>(per_class * 3U);
    Matrixf X(total, 2);
    Matrixf y = Matrixf::Zero(total, 3);
    Eigen::Index row = 0;
    for (int cls = 0; cls < 3; ++cls) {
      for (std::size_t i = 0; i < per_class; ++i) {
        const float t = static_cast<float>(i + 1U) /
                        static_cast<float>(per_class);
        const float theta = t * 4.0f + static_cast<float>(cls) * 2.0943951f +
                            noise(rng);
        X(row, 0) = t * std::sin(theta);
        X(row, 1) = t * std::cos(theta);
        y(row, cls) = 1.0f;
        ++row;
      }
    }
    return std::make_pair(std::move(X), std::move(y));
  };

  const auto [x_tr, y_tr] = make_spiral(80U, 1001ULL);
  const auto [x_cal, y_cal] = make_spiral(40U, 2002ULL);
  const auto [x_te, y_te] = make_spiral(60U, 3003ULL);
  (void)y_cal;

  nn::manual_seed(42ULL);
  nn::Sequential model;
  model.emplace<nn::Linear>(2, 32, true, nn::InitScheme::HeNormal)
      .emplace<nn::ReLU>()
      .emplace<nn::Linear>(32, 32, true, nn::InitScheme::HeNormal)
      .emplace<nn::ReLU>()
      .emplace<nn::Linear>(32, 3, true, nn::InitScheme::XavierNormal);

  optim::AdamW opt(model.parameters(), 0.03f, 0.9f, 0.999f, 1e-8f, 1e-4f);
  nn::Trainer trainer(model, opt, Loss::SoftmaxCrossEntropy);
  data::TensorDataset ds(x_tr, y_tr);
  nn::FitConfig cfg;
  cfg.epochs = 180;
  cfg.batch_size = 32;
  cfg.seed = 42ULL;
  cfg.compute_metrics = false;
  cfg.verbose = false;
  trainer.fit(ds, cfg);

  const Matrixf preds_fp32 = trainer.predict(x_te);
  const double acc_fp32 = metrics::accuracy_score(y_te, preds_fp32);

  const auto qm = infer::quantize_ptq(model, x_cal);
  check(qm.num_stages() == 3U && qm.num_quantized_linear() == 3U,
        "Espiral (3 Linear + 2 ReLU) debe fusionarse en 3 etapas");

  const Matrixf preds_int8 = qm.predict(x_te);
  const double acc_int8 = metrics::accuracy_score(y_te, preds_int8);

  check(acc_fp32 >= 0.93, "Exactitud FP32 en espiral debe ser >= 93%");
  check(acc_int8 >= 0.90 && (acc_fp32 - acc_int8) <= 0.04,
        "Exactitud PTQ INT8 en espiral debe mantenerse cercana a FP32");

  // Comprobar ahorro real de tamaño en .myelin cuantizado vs FP32
  const auto bytes_fp32 = io::serialize_model<float>(model);
  const auto bytes_int8 = infer::serialize_quantized_model(qm);
  check(bytes_int8.size() < bytes_fp32.size(),
        "Archivo .myelin cuantizado int8 debe ocupar menos que FP32");

  // Incompatibilidad cruzada segura entre cargadores FP32 e INT8
  check_throws<std::runtime_error>(
      [&]() { (void)io::deserialize_model<float>(bytes_int8); },
      "deserialize_model<float> debe rechazar archivo cuantizado int8");
  check_throws<std::runtime_error>(
      [&]() { (void)infer::deserialize_quantized_model(bytes_fp32); },
      "deserialize_quantized_model debe rechazar archivo FP32");
}

void test_validations() {
  nn::Sequential m;
  m.emplace<nn::Linear>(3, 2);

  Matrixf empty_x(0, 3);
  check_throws<std::invalid_argument>(
      [&]() { (void)infer::quantize_ptq(m, empty_x); },
      "quantize_ptq con calibración vacía debe lanzar");

  Matrixf bad_cal(2, 3);
  bad_cal << 1.0f, std::numeric_limits<float>::quiet_NaN(), 0.0f,
             0.0f, 1.0f, 2.0f;
  check_throws<std::invalid_argument>(
      [&]() { (void)infer::quantize_ptq(m, bad_cal); },
      "quantize_ptq con NaN en calibración debe lanzar");

  infer::QuantConfig bad_cfg;
  bad_cfg.method = infer::CalibrationMethod::Percentile;
  bad_cfg.percentile = 0.0;
  Matrixf ok_cal = Matrixf::Ones(2, 3);
  check_throws<std::invalid_argument>(
      [&]() { (void)infer::quantize_ptq(m, ok_cal, bad_cfg); },
      "quantize_ptq con percentile <= 0 debe lanzar");

  // Bit flip en archivo cuantizado -> detectado por CRC32
  const auto qm = infer::quantize_ptq(m, ok_cal);
  auto corrupt = infer::serialize_quantized_model(qm);
  corrupt[corrupt.size() - 8U] ^= 0x55U;
  check_throws<std::runtime_error>(
      [&]() { (void)infer::deserialize_quantized_model(corrupt); },
      "Archivo .myelin cuantizado corrupto debe fallar por CRC32");
}

} // namespace

int main(int argc, char **argv) {
  std::string fixtures_dir = std::string(MYELIN_SOURCE_DIR) + "/test/fixtures";
  if (argc > 1) {
    fixtures_dir = argv[1];
  }

  test_round_nearest_even();
  test_exact_int8_int32_arithmetic_and_relu_fusion();
  test_dead_channels_and_zero_calibration();
  test_fp32_fallbacks_and_non_adjacent_stages();
  test_pytorch_imported_model_ptq(fixtures_dir);
  test_spiral_accuracy_and_compression_ratio();
  test_validations();

  if (g_failures > 0) {
    std::cerr << "test_quantization: " << g_failures << " fallos.\n";
    return 1;
  }

  std::cout << "test_quantization: OK\n";
  return 0;
}
