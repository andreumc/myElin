#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <myelin/myelin.hpp>

using myelin::Matrixd;
using myelin::Matrixf;
using myelin::MatrixT;
using myelin::NoGradGuard;
using myelin::TensorT;
namespace data = myelin::data;
namespace infer = myelin::infer;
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

template <typename DerivedA, typename DerivedB>
void check_matrix_allclose(const Eigen::MatrixBase<DerivedA> &actual,
                           const Eigen::MatrixBase<DerivedB> &expected,
                           double atol, double rtol, const char *msg) {
  if (actual.rows() != expected.rows() || actual.cols() != expected.cols()) {
    std::cerr << "FAIL: " << msg << " (formas distintas)\n";
    ++g_failures;
    return;
  }
  double worst = 0.0;
  double worst_tol = 0.0;
  bool ok = true;
  for (Eigen::Index r = 0; r < actual.rows(); ++r) {
    for (Eigen::Index c = 0; c < actual.cols(); ++c) {
      const double a = static_cast<double>(actual(r, c));
      const double e = static_cast<double>(expected(r, c));
      if (!std::isfinite(a) || !std::isfinite(e)) {
        ok = false;
        worst = std::numeric_limits<double>::infinity();
        break;
      }
      const double diff = std::abs(a - e);
      const double tol = atol + rtol * std::max(std::abs(a), std::abs(e));
      if (diff > tol) {
        ok = false;
        if (diff > worst) {
          worst = diff;
          worst_tol = tol;
        }
      }
    }
  }
  if (!ok) {
    std::cerr << "FAIL: " << msg << " (worst_err=" << worst
              << ", tol=" << worst_tol << ")\n";
    ++g_failures;
  }
}

template <typename Scalar>
void test_float_engine_full_pipeline(double atol, double rtol) {
  nn::manual_seed(2026ULL);

  // Cubre todas las capas: Linear (con/sin bias), BatchNorm1d (plegable y no
  // plegable), Dropout, ReLU (fusionable y no fusionable), LeakyReLU,
  // LayerNorm, Tanh, Sigmoid, Softmax y StandardScaler.
  nn::SequentialT<Scalar> model;
  model
      .template emplace<nn::LinearT<Scalar>>(4, 10, false,
                                             nn::InitScheme::HeNormal)
      .template emplace<nn::BatchNorm1dT<Scalar>>(
          10, static_cast<Scalar>(1e-4), static_cast<Scalar>(0.2), true, true)
      .template emplace<nn::ReLUT<Scalar>>()
      .template emplace<nn::DropoutT<Scalar>>(static_cast<Scalar>(0.3))
      .template emplace<nn::LinearT<Scalar>>(10, 6, true,
                                             nn::InitScheme::XavierUniform)
      .template emplace<nn::LeakyReLUT<Scalar>>(static_cast<Scalar>(0.15))
      .template emplace<nn::BatchNorm1dT<Scalar>>(
          6, static_cast<Scalar>(1e-3), static_cast<Scalar>(0.15), false, true)
      .template emplace<nn::LayerNormT<Scalar>>(6, static_cast<Scalar>(1e-5),
                                                true)
      .template emplace<nn::TanhT<Scalar>>()
      .template emplace<nn::LinearT<Scalar>>(6, 4, true,
                                             nn::InitScheme::XavierNormal)
      .template emplace<nn::SigmoidT<Scalar>>()
      .template emplace<nn::SoftmaxT<Scalar>>();

  MatrixT<Scalar> x_tr(6, 4);
  x_tr << static_cast<Scalar>(12.0), static_cast<Scalar>(-0.4),
      static_cast<Scalar>(3.1), static_cast<Scalar>(5.0),
      static_cast<Scalar>(8.5), static_cast<Scalar>(0.2),
      static_cast<Scalar>(-1.7), static_cast<Scalar>(5.0),
      static_cast<Scalar>(15.2), static_cast<Scalar>(0.7),
      static_cast<Scalar>(0.5), static_cast<Scalar>(5.0),
      static_cast<Scalar>(9.1), static_cast<Scalar>(-0.1),
      static_cast<Scalar>(2.0), static_cast<Scalar>(5.0),
      static_cast<Scalar>(11.3), static_cast<Scalar>(0.5),
      static_cast<Scalar>(-0.9), static_cast<Scalar>(5.0),
      static_cast<Scalar>(14.0), static_cast<Scalar>(-0.6),
      static_cast<Scalar>(1.2), static_cast<Scalar>(5.0);

  data::StandardScalerT<Scalar> scaler;
  const MatrixT<Scalar> x_tr_s = scaler.fit_transform(x_tr);
  (void)model(TensorT<Scalar>::from_matrix(x_tr_s, false));
  (void)model(TensorT<Scalar>::from_matrix(x_tr_s * static_cast<Scalar>(1.1),
                                           false));

  nn::EvalGuard eg(model);
  NoGradGuard ng;
  const MatrixT<Scalar> y_ref =
      model(TensorT<Scalar>::from_matrix(scaler.transform(x_tr), false))
          .const_matrix();

  // Con y sin fusión Linear -> ReLU
  for (bool fuse_relu : {true, false}) {
    infer::EngineConfig cfg;
    cfg.fuse_relu = fuse_relu;
    auto engine = infer::InferenceEngineT<Scalar>::from_sequential(
        model, &scaler, cfg, {{"mode", fuse_relu ? "fused" : "plain"}});

    check(!engine.is_quantized() && engine.in_features() == 4U &&
              engine.out_features() == 4U && engine.scratch_bytes() > 0U,
          "Metadatos de InferenceEngine flotante incorrectos");

    // 1) predict_matrix (batch completo)
    const MatrixT<Scalar> y_eng = engine.predict_matrix(x_tr);
    check_matrix_allclose(y_eng, y_ref, atol, rtol,
                          "InferenceEngine predict_matrix vs Sequential::eval");

    // 2) predict() fila a fila sobre std::span
    for (Eigen::Index r = 0; r < x_tr.rows(); ++r) {
      std::array<Scalar, 4> in_row{};
      std::array<Scalar, 4> out_row{};
      for (std::size_t c = 0U; c < 4U; ++c) {
        in_row[c] = x_tr(r, static_cast<Eigen::Index>(c));
      }
      engine.predict(in_row, out_row);
      for (std::size_t c = 0U; c < 4U; ++c) {
        const double diff = std::abs(
            static_cast<double>(out_row[c]) -
            static_cast<double>(y_ref(r, static_cast<Eigen::Index>(c))));
        check(diff <= atol + rtol * std::abs(static_cast<double>(
                                        y_ref(r, static_cast<Eigen::Index>(c)))),
              "InferenceEngine predict(span) debe igualar Sequential::eval");
      }
    }
  }
}

void test_non_adjacent_scaler_and_pytorch_fixtures(
    const std::string &fixtures_dir) {
  // 1) StandardScaler no plegable (seguido de ReLU)
  {
    nn::manual_seed(99ULL);
    nn::Sequentiald model;
    model.emplace<nn::ReLUd>()
        .emplace<nn::Lineard>(3, 4, true, nn::InitScheme::XavierUniform)
        .emplace<nn::Tanhd>();

    Matrixd x(4, 3);
    x << 10.0, -2.0, 5.0,
         20.0,  0.0, 5.0,
         30.0,  2.0, 5.0,
         25.0, -1.0, 5.0;
    data::StandardScalerd scaler;
    const Matrixd xs = scaler.fit_transform(x);

    nn::EvalGuard eg(model);
    NoGradGuard ng;
    const Matrixd y_ref =
        model(TensorT<double>::from_matrix(xs, false)).const_matrix();

    auto eng = infer::InferenceEngined::from_sequential(model, &scaler);
    check(eng.num_stages() == 4U,
          "StandardScaler no plegable debe quedar como etapa afín explícita");
    check_matrix_allclose(eng.predict_matrix(x), y_ref, 1e-12, 1e-12,
                          "InferenceEngine con StandardScaler no plegable");
  }

  // 2) Carga directa desde fixtures .myelin de PyTorch (FP32, FP64 e INT8)
  Matrixf x_raw(3, 4);
  x_raw << 12.5f, -0.04f, 3.2f, 5.0f,
            8.0f,  0.02f, -1.7f, 5.0f,
           15.2f,  0.07f, 0.5f, 5.0f;

  {
    const std::string f32_path = fixtures_dir + "/pytorch_model_f32.myelin";
    auto pkg = io::load_model_package<float>(f32_path);
    auto eng_f32 = infer::InferenceEngine::from_file(f32_path);

    nn::EvalGuard eg(pkg.model);
    NoGradGuard ng;
    const Matrixf y_ref =
        pkg.model(TensorT<float>::from_matrix(pkg.scaler->transform(x_raw),
                                              false))
            .const_matrix();
    check_matrix_allclose(eng_f32.predict_matrix(x_raw), y_ref, 1e-6, 1e-5,
                          "InferenceEngine FP32 desde pytorch_model_f32.myelin");

    // INT8 desde QuantizedModel y desde .myelin en disco -> bit-exacto
    std::mt19937_64 rng(4242ULL);
    std::normal_distribution<float> n0(0.0f, 1.0f);
    Matrixf x_cal(64, 4);
    for (Eigen::Index r = 0; r < x_cal.rows(); ++r) {
      x_cal(r, 0) = 10.5f + 2.5f * n0(rng);
      x_cal(r, 1) = 0.01f + 0.04f * n0(rng);
      x_cal(r, 2) = 0.8f + 1.6f * n0(rng);
      x_cal(r, 3) = 5.0f;
    }

    const auto qm = infer::quantize_ptq(pkg, x_cal);
    const Matrixf y_q_ref = qm.predict(x_raw);

    auto eng_i8_mem = infer::InferenceEngine::from_quantized(qm);
    check(eng_i8_mem.is_quantized() &&
              eng_i8_mem.precision() == infer::EnginePrecision::Int8,
          "Engine INT8 debe reportar precision Int8");
    const Matrixf y_q_eng = eng_i8_mem.predict_matrix(x_raw);
    check(std::memcmp(y_q_ref.data(), y_q_eng.data(),
                      static_cast<std::size_t>(y_q_ref.size()) *
                          sizeof(float)) == 0,
          "InferenceEngine INT8 debe coincidir bit a bit con QuantizedModel");

    const std::string qpath = "test_engine_int8_roundtrip.myelin";
    ScopedFileRemover cleanup{qpath};
    infer::save_quantized_model(qm, qpath);
    auto eng_i8_file = infer::InferenceEngine::from_file(qpath);
    check(eng_i8_file.is_quantized(),
          "InferenceEngine::from_file debe autodetectar .myelin INT8");
    const Matrixf y_q_file = eng_i8_file.predict_matrix(x_raw);
    check(std::memcmp(y_q_ref.data(), y_q_file.data(),
                      static_cast<std::size_t>(y_q_ref.size()) *
                          sizeof(float)) == 0,
          "InferenceEngine::from_file INT8 debe ser bit-exacto");

    // Cargar un archivo INT8 en InferenceEngined (double) debe fallar limpio
    check_throws<std::runtime_error>(
        [&]() { (void)infer::InferenceEngined::from_file(qpath); },
        "InferenceEngined::from_file debe rechazar archivo INT8");
  }

  {
    const std::string f64_path = fixtures_dir + "/pytorch_model_f64.myelin";
    auto pkg = io::load_model_package<double>(f64_path);
    auto eng_f64 = infer::InferenceEngined::from_file(f64_path);
    const Matrixd x_raw_d = x_raw.cast<double>();

    nn::EvalGuard eg(pkg.model);
    NoGradGuard ng;
    const Matrixd y_ref =
        pkg.model(TensorT<double>::from_matrix(pkg.scaler->transform(x_raw_d),
                                               false))
            .const_matrix();
    check_matrix_allclose(eng_f64.predict_matrix(x_raw_d), y_ref, 1e-12, 1e-12,
                          "InferenceEngine FP64 desde pytorch_model_f64.myelin");
  }
}

void test_validations() {
  nn::Sequential m;
  m.emplace<nn::Linear>(3, 2).emplace<nn::ReLU>();
  auto eng = infer::InferenceEngine::from_sequential(m);

  std::array<float, 3> in_ok = {1.0f, 2.0f, 3.0f};
  std::array<float, 2> out_ok = {0.0f, 0.0f};
  std::array<float, 4> bad_in = {};
  std::array<float, 3> bad_out = {};

  check_throws<std::invalid_argument>(
      [&]() { eng.predict(bad_in, out_ok); },
      "predict con tamaño de input incorrecto debe lanzar");
  check_throws<std::invalid_argument>(
      [&]() { eng.predict(in_ok, bad_out); },
      "predict con tamaño de output incorrecto debe lanzar");

  // Buffers solapados -> debe lanzar invalid_argument
  std::array<float, 4> shared = {1.0f, 2.0f, 3.0f, 4.0f};
  check_throws<std::invalid_argument>(
      [&]() {
        eng.predict(std::span<const float>(shared.data(), 3U),
                    std::span<float>(shared.data() + 1U, 2U));
      },
      "predict con spans solapados debe lanzar invalid_argument");

  check_throws<std::invalid_argument>(
      [&]() {
        eng.predict_batch(std::span<const float>(in_ok),
                          std::span<float>(out_ok), 2U);
      },
      "predict_batch con tamaño inconsistente con batch_size debe lanzar");

  // Modelo sin capas con dimensión deducible
  check_throws<std::invalid_argument>(
      []() {
        nn::Sequential act_only;
        act_only.emplace<nn::ReLU>().emplace<nn::Tanh>();
        (void)infer::InferenceEngine::from_sequential(act_only);
      },
      "Modelo sin dimensión deducible debe lanzar invalid_argument");

  // BatchNorm1d sin running stats
  check_throws<std::invalid_argument>(
      []() {
        nn::Sequential no_stats;
        no_stats.emplace<nn::Linear>(3, 4)
            .emplace<nn::BatchNorm1d>(4, 1e-5f, 0.1f, true, false);
        (void)infer::InferenceEngine::from_sequential(no_stats);
      },
      "BatchNorm1d con track_running_stats=false debe lanzar invalid_argument");
}

} // namespace

int main(int argc, char **argv) {
  std::string fixtures_dir = std::string(MYELIN_SOURCE_DIR) + "/test/fixtures";
  if (argc > 1) {
    fixtures_dir = argv[1];
  }

  test_float_engine_full_pipeline<float>(1e-6, 1e-5);
  test_float_engine_full_pipeline<double>(1e-12, 1e-12);
  test_non_adjacent_scaler_and_pytorch_fixtures(fixtures_dir);
  test_validations();

  if (g_failures > 0) {
    std::cerr << "test_inference_engine: " << g_failures << " fallos.\n";
    return 1;
  }

  std::cout << "test_inference_engine: OK\n";
  return 0;
}
