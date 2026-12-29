#include <cmath>
#include <iostream>
#include <stdexcept>

#include <myelin/myelin.hpp>

using myelin::Loss;
using myelin::Matrix;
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

template <typename Fn> void check_throws_invalid_arg(Fn &&fn, const char *msg) {
  bool caught = false;
  try {
    fn();
  } catch (const std::invalid_argument &) {
    caught = true;
  } catch (...) {
    caught = false;
  }
  check(caught, msg);
}

void test_adam_minibatch_remainder() {
  // 10 muestras con batch_size = 3 -> último batch de tamaño 1
  Matrix X(10, 2);
  Matrix y(10, 1);
  for (Eigen::Index i = 0; i < 10; ++i) {
    const float x1 = static_cast<float>(i) * 0.2f;
    const float x2 = static_cast<float>(9 - i) * 0.15f;
    X(i, 0) = x1;
    X(i, 1) = x2;
    y(i, 0) = 2.0f * x1 - 3.0f * x2 + 1.0f;
  }

  nn::manual_seed(42ULL);
  nn::Sequential model;
  model.emplace<nn::Linear>(2, 1, true, nn::InitScheme::XavierUniform);

  optim::Adam opt(model.parameters(), 0.02f);
  nn::Trainer trainer(model, opt, Loss::MSE);

  data::TensorDataset ds(X, y);
  nn::FitConfig cfg;
  cfg.epochs = 800;
  cfg.batch_size = 3;
  cfg.seed = 42ULL;
  cfg.verbose = false;

  trainer.fit(ds, cfg);

  const Matrix preds = trainer.predict(X);
  const float mse = (preds - y).squaredNorm() / static_cast<float>(y.size());
  check(std::isfinite(mse), "MSE debe ser finito con Adam y resto de batch");
  check(mse < 1e-2f, "Regresión lineal con Adam mini-batch debe converger");
}

void test_xor_minibatch_and_fullbatch() {
  Matrix X(4, 2);
  X << 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 1.0f;

  Matrix y(4, 1);
  y << 0.0f, 1.0f, 1.0f, 0.0f;

  data::TensorDataset ds(X, y);

  // batch_size = 3 fuerza resto de 1 muestra por época
  nn::manual_seed(42ULL);
  nn::Sequential model_mb;
  model_mb.emplace<nn::Linear>(2, 8, true, nn::InitScheme::XavierUniform)
      .emplace<nn::Tanh>()
      .emplace<nn::Linear>(8, 1, true, nn::InitScheme::XavierUniform);

  optim::Adam opt_mb(model_mb.parameters(), 0.03f);
  nn::Trainer trainer_mb(model_mb, opt_mb, Loss::BCEWithLogits);

  nn::FitConfig cfg;
  cfg.epochs = 400;
  cfg.batch_size = 3;
  cfg.seed = 42ULL;
  cfg.verbose = false;

  trainer_mb.fit(ds, cfg);
  const Matrix preds_mb = trainer_mb.predict(X);
  for (Eigen::Index i = 0; i < 4; ++i) {
    const bool pred_cls = preds_mb(i, 0) > 0.0f;
    const bool true_cls = y(i, 0) > 0.5f;
    check(std::isfinite(preds_mb(i, 0)), "Predicción XOR mini-batch finita");
    check(pred_cls == true_cls, "Clasificación XOR mini-batch correcta");
  }

  // Segundo modelo independiente (full-batch)
  nn::manual_seed(42ULL);
  nn::Sequential model_fb;
  model_fb.emplace<nn::Linear>(2, 8, true, nn::InitScheme::XavierUniform)
      .emplace<nn::Tanh>()
      .emplace<nn::Linear>(8, 1, true, nn::InitScheme::XavierUniform);

  optim::Adam opt_fb(model_fb.parameters(), 0.03f);
  nn::Trainer trainer_fb(model_fb, opt_fb, Loss::BCEWithLogits);

  cfg.batch_size = 0;
  trainer_fb.fit(ds, cfg);
  const Matrix preds_fb = trainer_fb.predict(X);
  for (Eigen::Index i = 0; i < 4; ++i) {
    const bool pred_cls = preds_fb(i, 0) > 0.0f;
    const bool true_cls = y(i, 0) > 0.5f;
    check(pred_cls == true_cls, "Clasificación XOR full-batch correcta");
  }
}

void test_validations() {
  nn::Sequential model;
  model.emplace<nn::Linear>(2, 1, true, nn::InitScheme::XavierUniform);

  optim::Adam opt(model.parameters(), 0.01f);
  nn::Trainer trainer(model, opt, Loss::MSE);

  Matrix X(2, 2);
  X << 0.0f, 1.0f, 1.0f, 0.0f;
  Matrix y(2, 1);
  y << 1.0f, 2.0f;
  data::TensorDataset ds(X, y);

  nn::FitConfig cfg;
  cfg.verbose = false;
  cfg.epochs = 0;
  check_throws_invalid_arg([&]() { (void)trainer.fit(ds, cfg); },
                           "epochs == 0 debe lanzar invalid_argument");

  Matrix empty_X(0, 2);
  Matrix empty_y(0, 1);
  data::TensorDataset empty_ds(empty_X, empty_y);
  cfg.epochs = 10;
  check_throws_invalid_arg([&]() { (void)trainer.fit(empty_ds, cfg); },
                           "Dataset vacío en fit debe lanzar invalid_argument");

  trainer.fit(ds, cfg);
  Matrix bad_X(2, 3);
  bad_X.setZero();
  check_throws_invalid_arg([&]() { (void)trainer.predict(bad_X); },
                           "X con columnas inválidas en predict debe lanzar");

  const Matrix empty_pred = trainer.predict(empty_X);
  check(empty_pred.rows() == 0 && empty_pred.cols() == 1,
        "predict con 0 filas debe devolver matriz (0, out_dim)");
}

} // namespace

int main() {
  test_adam_minibatch_remainder();
  test_xor_minibatch_and_fullbatch();
  test_validations();

  if (g_failures > 0) {
    std::cerr << "test_smoke: " << g_failures << " fallos.\n";
    return 1;
  }

  std::cout << "test_smoke: OK\n";
  return 0;
}
