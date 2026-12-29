#include <cmath>
#include <iostream>
#include <type_traits>

#include <myelin/myelin.hpp>

using myelin::FloatingScalar;
using myelin::Loss;
using myelin::Matrixd;
using myelin::Matrixf;
using myelin::ScalarTraits;
namespace data = myelin::data;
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

void test_types_and_traits() {
  static_assert(std::is_same_v<Matrixf::Scalar, float>);
  static_assert(std::is_same_v<Matrixd::Scalar, double>);
  static_assert(Matrixf::IsRowMajor == 1);
  static_assert(Matrixd::IsRowMajor == 1);
  static_assert(FloatingScalar<float> && FloatingScalar<double>);
  static_assert(!FloatingScalar<int>);

  check(ScalarTraits<double>::bce_eps <
            static_cast<double>(ScalarTraits<float>::bce_eps),
        "bce_eps en double debe ser menor que en float");
}

void test_linear_precision_float_vs_double() {
  Matrixf Xf(4, 2);
  Xf << -1.0f, -1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f, 1.0f;

  Matrixf yf(4, 1);
  for (Eigen::Index i = 0; i < 4; ++i) {
    yf(i, 0) = 2.0f * Xf(i, 0) - 3.0f * Xf(i, 1) + 1.0f;
  }

  Matrixd Xd = Xf.cast<double>();
  Matrixd yd = yf.cast<double>();

  nn::manual_seed(7ULL);
  nn::Sequentialf model_f;
  model_f.emplace<nn::Linearf>(2, 1, true, nn::InitScheme::XavierUniform);
  optim::SGDf opt_f(model_f.parameters(), 0.1f);
  nn::Trainerf trainer_f(model_f, opt_f, Loss::MSE);

  data::TensorDatasetf ds_f(Xf, yf);
  nn::FitConfigf cfg_f;
  cfg_f.epochs = 250;
  cfg_f.batch_size = 0;
  cfg_f.shuffle = false;
  cfg_f.compute_metrics = false;
  cfg_f.verbose = false;
  trainer_f.fit(ds_f, cfg_f);

  const Matrixf preds_f = trainer_f.predict(Xf);
  const float mse_f =
      (preds_f - yf).squaredNorm() / static_cast<float>(yf.size());
  check(std::isfinite(mse_f) && mse_f < 1e-10f,
        "float32 debe converger en regresión lineal (MSE < 1e-10)");

  nn::manual_seed(7ULL);
  nn::Sequentiald model_d;
  model_d.emplace<nn::Lineard>(2, 1, true, nn::InitScheme::XavierUniform);
  optim::SGDd opt_d(model_d.parameters(), 0.1);
  nn::Trainerd trainer_d(model_d, opt_d, Loss::MSE);

  data::TensorDatasetd ds_d(Xd, yd);
  nn::FitConfigd cfg_d;
  cfg_d.epochs = 250;
  cfg_d.batch_size = 0;
  cfg_d.shuffle = false;
  cfg_d.compute_metrics = false;
  cfg_d.verbose = false;
  trainer_d.fit(ds_d, cfg_d);

  const Matrixd preds_d = trainer_d.predict(Xd);
  const double mse_d =
      (preds_d - yd).squaredNorm() / static_cast<double>(yd.size());
  check(std::isfinite(mse_d) && mse_d < 1e-20,
        "float64 debe superar el suelo de float32 (MSE < 1e-20)");
  check(mse_d < static_cast<double>(mse_f) || mse_d < 1e-20,
        "MSE en double debe reflejar precisión doble real");
}

void test_double_xor_and_reproducibility() {
  Matrixd X(4, 2);
  X << 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0;

  Matrixd y(4, 1);
  y << 0.0, 1.0, 1.0, 0.0;

  data::TensorDatasetd ds(X, y);
  nn::FitConfigd cfg;
  cfg.epochs = 400;
  cfg.batch_size = 3;
  cfg.seed = 42ULL;
  cfg.verbose = false;

  auto train_once = [&]() {
    nn::manual_seed(42ULL);
    nn::Sequentiald model;
    model.emplace<nn::Lineard>(2, 8, true, nn::InitScheme::XavierUniform)
        .emplace<nn::Tanhd>()
        .emplace<nn::Lineard>(8, 1, true, nn::InitScheme::XavierUniform);
    optim::Adamd opt(model.parameters(), 0.03);
    nn::Trainerd trainer(model, opt, Loss::BCEWithLogits);
    trainer.fit(ds, cfg);
    return trainer.predict(X);
  };

  const Matrixd p1 = train_once();
  const Matrixd p2 = train_once();

  for (Eigen::Index i = 0; i < 4; ++i) {
    check(std::isfinite(p1(i, 0)), "predicción double finita en XOR");
    check((p1(i, 0) > 0.0) == (y(i, 0) > 0.5),
          "clasificación XOR en double correcta");
    check(p1(i, 0) == p2(i, 0),
          "misma semilla en double debe dar resultados idénticos");
  }
}

} // namespace

int main() {
  test_types_and_traits();
  test_linear_precision_float_vs_double();
  test_double_xor_and_reproducibility();

  if (g_failures > 0) {
    std::cerr << "test_precision: " << g_failures << " fallos.\n";
    return 1;
  }

  std::cout << "test_precision: OK\n";
  return 0;
}
