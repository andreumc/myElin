#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <myelin/myelin.hpp>

using myelin::Matrixd;
using myelin::MatrixT;
using myelin::NoGradGuard;
using myelin::TensorT;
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

template <typename DerivedA, typename DerivedB>
void check_matrix_allclose(const Eigen::MatrixBase<DerivedA> &actual,
                           const Eigen::MatrixBase<DerivedB> &expected,
                           double atol, double rtol, const char *msg) {
  if (actual.rows() != expected.rows() || actual.cols() != expected.cols()) {
    std::cerr << "FAIL: " << msg << " (formas distintas: " << actual.rows()
              << "x" << actual.cols() << " vs " << expected.rows() << "x"
              << expected.cols() << ")\n";
    ++g_failures;
    return;
  }

  double worst_abs = 0.0;
  double worst_tol = 0.0;
  bool ok = true;
  for (Eigen::Index r = 0; r < actual.rows(); ++r) {
    for (Eigen::Index c = 0; c < actual.cols(); ++c) {
      const double a = static_cast<double>(actual(r, c));
      const double e = static_cast<double>(expected(r, c));
      if (!std::isfinite(a) || !std::isfinite(e)) {
        ok = false;
        worst_abs = std::numeric_limits<double>::infinity();
        break;
      }
      const double diff = std::abs(a - e);
      const double tol = atol + rtol * std::max(std::abs(a), std::abs(e));
      if (diff > tol) {
        ok = false;
        if (diff > worst_abs) {
          worst_abs = diff;
          worst_tol = tol;
        }
      }
    }
  }

  if (!ok) {
    std::cerr << "FAIL: " << msg << " (worst_abs_err=" << worst_abs
              << ", tol=" << worst_tol << ")\n";
    ++g_failures;
  }
}

class IoFixture {
public:
  explicit IoFixture(const std::string &filepath) {
    std::ifstream ifs(filepath);
    if (!ifs) {
      throw std::runtime_error(
          "No se pudo abrir '" + filepath +
          "'. Ejecuta: python3 scripts/export_pytorch_to_myelin.py "
          "--generate-fixtures");
    }

    std::string line;
    std::size_t line_no = 0U;
    while (std::getline(ifs, line)) {
      ++line_no;
      if (line.empty() || line[0] == '#') {
        continue;
      }
      std::istringstream header(line);
      std::string kind;
      std::string key;
      Eigen::Index rows = 0;
      Eigen::Index cols = 0;
      if (!(header >> kind >> key >> rows >> cols) || kind != "MATRIX" ||
          rows < 0 || cols < 0) {
        throw std::runtime_error("Fixture inválido en línea " +
                                 std::to_string(line_no));
      }

      std::string data_line;
      if (!std::getline(ifs, data_line)) {
        throw std::runtime_error("Faltan datos para matriz '" + key + "'");
      }
      ++line_no;
      std::istringstream vals(data_line);
      Matrixd mat(rows, cols);
      for (Eigen::Index r = 0; r < rows; ++r) {
        for (Eigen::Index c = 0; c < cols; ++c) {
          if (!(vals >> mat(r, c))) {
            throw std::runtime_error("Datos incompletos en matriz '" + key +
                                     "'");
          }
        }
      }
      matrices_.emplace(std::move(key), std::move(mat));
    }
  }

  const Matrixd &matrix(const std::string &key) const {
    auto it = matrices_.find(key);
    if (it == matrices_.end()) {
      throw std::runtime_error("Falta matriz en fixture: " + key);
    }
    return it->second;
  }

private:
  std::unordered_map<std::string, Matrixd> matrices_;
};

template <typename Scalar>
void verify_imported_model(const std::string &fixtures_dir,
                           const IoFixture &io_fix, const std::string &tag,
                           double atol, double rtol) {
  const std::string model_path =
      fixtures_dir + "/pytorch_model_" + tag + ".myelin";
  auto pkg = io::load_model_package<Scalar>(model_path);

  // 1) Metadatos y StandardScaler
  bool has_producer = false;
  bool has_precision = false;
  for (const auto &[k, v] : pkg.metadata) {
    if (k == "producer" && v == "pytorch") {
      has_producer = true;
    }
    if (k == "precision" && v == tag) {
      has_precision = true;
    }
  }
  check(has_producer && has_precision,
        "Metadatos exportados desde PyTorch incorrectos");
  check(pkg.scaler.has_value() && pkg.scaler->is_fitted(),
        "StandardScaler debe cargarse ajustado desde .myelin");
  check(std::abs(static_cast<double>(pkg.scaler->eps()) - 1e-6) < 1e-12,
        "StandardScaler eps personalizado (1e-6) debe preservarse");
  check(static_cast<double>(pkg.scaler->scale()(3)) == 1.0,
        "Columna constante en StandardScaler debe tener scale=1");

  // 2) Inspección estructural de capas e hiperparámetros explícitos
  check(pkg.model.size() == 11U,
        "Arquitectura importada desde PyTorch debe tener 11 capas");
  if (pkg.model.size() == 11U) {
    const auto *l0 =
        dynamic_cast<const nn::LinearT<Scalar> *>(pkg.model[0].get());
    const auto *bn0 =
        dynamic_cast<const nn::BatchNorm1dT<Scalar> *>(pkg.model[1].get());
    const auto *lrelu =
        dynamic_cast<const nn::LeakyReLUT<Scalar> *>(pkg.model[2].get());
    const auto *drop =
        dynamic_cast<const nn::DropoutT<Scalar> *>(pkg.model[3].get());
    const auto *l1 =
        dynamic_cast<const nn::LinearT<Scalar> *>(pkg.model[4].get());
    const auto *ln0 =
        dynamic_cast<const nn::LayerNormT<Scalar> *>(pkg.model[5].get());
    const auto *bn1 =
        dynamic_cast<const nn::BatchNorm1dT<Scalar> *>(pkg.model[8].get());

    check(l0 != nullptr && !l0->has_bias() && l0->in_features() == 4 &&
              l0->out_features() == 8,
          "Capa 0 debe ser Linear(4->8, bias=false)");
    check(bn0 != nullptr && bn0->has_affine() && bn0->tracks_running_stats() &&
              std::abs(static_cast<double>(bn0->eps()) - 1e-4) < 1e-10 &&
              std::abs(static_cast<double>(bn0->momentum()) - 0.2) < 1e-7,
          "Capa 1 debe ser BatchNorm1d(8, eps=1e-4, momentum=0.2, affine=true)");
    check(lrelu != nullptr &&
              std::abs(static_cast<double>(lrelu->alpha()) - 0.15) < 1e-7,
          "Capa 2 debe ser LeakyReLU(alpha=0.15)");
    check(drop != nullptr &&
              std::abs(static_cast<double>(drop->drop_prob()) - 0.25) < 1e-7,
          "Capa 3 debe ser Dropout(p=0.25)");
    check(l1 != nullptr && l1->has_bias(),
          "Capa 4 debe ser Linear(8->6, bias=true)");
    check(ln0 != nullptr && ln0->has_affine() &&
              std::abs(static_cast<double>(ln0->eps()) - 1e-4) < 1e-10,
          "Capa 5 debe ser LayerNorm(6, eps=1e-4, affine=true)");
    check(bn1 != nullptr && !bn1->has_affine() && bn1->tracks_running_stats() &&
              std::abs(static_cast<double>(bn1->eps()) - 1e-3) < 1e-10,
          "Capa 8 debe ser BatchNorm1d(5, eps=1e-3, affine=false)");
  }

  // 3) Paridad numérica de StandardScaler + inferencia eval() (batch=4 y batch=1)
  const MatrixT<Scalar> x_raw = io_fix.matrix("X_raw").template cast<Scalar>();
  const MatrixT<Scalar> x_single_raw =
      io_fix.matrix("X_single_raw").template cast<Scalar>();

  const MatrixT<Scalar> x_scaled = pkg.scaler->transform(x_raw);
  const MatrixT<Scalar> x_single_scaled = pkg.scaler->transform(x_single_raw);

  check_matrix_allclose(x_scaled, io_fix.matrix("X_scaled_" + tag), atol, rtol,
                        "StandardScaler importado vs PyTorch");

  nn::EvalGuard eval_guard(pkg.model);
  NoGradGuard no_grad;

  const TensorT<Scalar> y_batch =
      pkg.model(TensorT<Scalar>::from_matrix(x_scaled, false));
  const TensorT<Scalar> y_single =
      pkg.model(TensorT<Scalar>::from_matrix(x_single_scaled, false));

  check_matrix_allclose(y_batch.const_view(), io_fix.matrix("Y_batch_" + tag),
                        atol, rtol, "Inferencia eval() batch=4 vs PyTorch");
  check_matrix_allclose(y_single.const_view(), io_fix.matrix("Y_single_" + tag),
                        atol, rtol, "Inferencia eval() batch=1 vs PyTorch");

  // 4) Re-serialización desde C++ debe producir salida bit-exacta
  const auto re_bytes =
      io::serialize_model<Scalar>(pkg.model, &(*pkg.scaler), pkg.metadata);
  auto reloaded = io::deserialize_model<Scalar>(re_bytes);
  nn::EvalGuard eval_guard2(reloaded.model);
  const TensorT<Scalar> y_reloaded =
      reloaded.model(TensorT<Scalar>::from_matrix(
          reloaded.scaler->transform(x_raw), false));
  const bool bitwise_same =
      std::memcmp(y_batch.data_ptr(), y_reloaded.data_ptr(),
                  static_cast<std::size_t>(y_batch.size()) * sizeof(Scalar)) ==
      0;
  check(bitwise_same,
        "Re-serialización C++ de un modelo importado de PyTorch debe ser "
        "bit-exacta");
}

} // namespace

int main(int argc, char **argv) {
  std::string fixtures_dir = std::string(MYELIN_SOURCE_DIR) + "/test/fixtures";
  if (argc > 1) {
    fixtures_dir = argv[1];
  }

  try {
    const IoFixture io_fix(fixtures_dir + "/pytorch_model_io.txt");
    verify_imported_model<float>(fixtures_dir, io_fix, "f32", 1e-6, 1e-5);
    verify_imported_model<double>(fixtures_dir, io_fix, "f64", 1e-11, 1e-11);
  } catch (const std::exception &e) {
    std::cerr << "FAIL: excepción en test_pytorch_import: " << e.what() << '\n';
    return 1;
  }

  if (g_failures > 0) {
    std::cerr << "test_pytorch_import: " << g_failures << " fallos.\n";
    return 1;
  }

  std::cout << "test_pytorch_import: OK\n";
  return 0;
}
