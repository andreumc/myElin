#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <myelin/myelin.hpp>

using myelin::Loss;
using myelin::Matrixd;
using myelin::Matrixf;
using myelin::Tensord;
using myelin::Tensorf;
namespace nn = myelin::nn;
namespace optim = myelin::optim;
namespace data = myelin::data;
namespace metrics = myelin::metrics;

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << '\n';
    ++g_failures;
  }
}

bool approx(double a, double b, double tol = 1e-9) {
  return std::isfinite(a) && std::isfinite(b) && std::abs(a - b) <= tol;
}

template <typename Exc, typename Fn>
void check_throws(Fn&& fn, const char* msg) {
  bool caught = false;
  try {
    fn();
  } catch (const Exc&) {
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

void test_regression_and_csv_history() {
  // Regresión lineal exacta en double: y = 2*x0 - 3*x1 + 1
  constexpr Eigen::Index kN = 40;
  Matrixd X(kN, 2);
  Matrixd Y(kN, 1);
  std::mt19937 rng(17);
  std::uniform_real_distribution<double> u(-2.0, 2.0);
  for (Eigen::Index i = 0; i < kN; ++i) {
    X(i, 0) = u(rng);
    X(i, 1) = u(rng);
    Y(i, 0) = 2.0 * X(i, 0) - 3.0 * X(i, 1) + 1.0;
  }

  data::TensorDatasetd full_ds(X, Y);
  auto [tr_ds, va_ds] = data::train_val_split(full_ds, 0.25, true, 17ULL);

  nn::manual_seed(17ULL);
  nn::Sequentiald model;
  model.emplace<nn::Lineard>(2, 1, true, nn::InitScheme::XavierUniform);

  optim::AdamWd opt(model.parameters(), 0.1, 0.9, 0.999, 1e-8, 0.0);
  nn::Trainerd trainer(model, opt, Loss::MSE);

  const std::string csv_path = "test_trainer_history_tmp.csv";
  ScopedFileRemover cleanup{csv_path};

  nn::FitConfigd cfg;
  cfg.epochs = 120;
  cfg.batch_size = 0;
  cfg.history_csv_path = csv_path;

  const nn::FitHistory hist = trainer.fit(tr_ds, va_ds, cfg);
  check(hist.metric_name == "r2", "Métrica de MSE debe ser r2");
  check(hist.size() == 120 && !hist.stopped_early, "Historial debe contener 120 épocas sin early stopping");
  check(hist.epochs.back().val_loss < 1e-4 && hist.epochs.back().val_metric > 0.999,
        "Regresión lineal en double debe alcanzar R^2 > 0.999");

  const nn::EvalResult eval_res = trainer.evaluate(va_ds);
  check(approx(eval_res.loss, hist.best_val_loss, 1e-12),
        "Tras restore_best_weights evaluate() debe coincidir con best_val_loss");

  const Matrixd preds = trainer.predict(va_ds.inputs());
  check(approx(metrics::r2_score(va_ds.targets(), preds), eval_res.metric, 1e-9),
        "predict() y evaluate() deben coincidir exactamente en R^2");

  // Verifica el CSV generado
  std::ifstream ifs(csv_path);
  check(ifs.good(), "history_csv_path debe crear archivo CSV legible");
  std::string header;
  std::getline(ifs, header);
  check(header == "epoch,lr,train_loss,val_loss,train_r2,val_r2,elapsed_ms",
        "Cabecera del CSV de historial incorrecta");
  std::size_t data_lines = 0;
  std::string line;
  while (std::getline(ifs, line)) {
    if (!line.empty()) {
      ++data_lines;
    }
  }
  check(data_lines == 120, "CSV de historial debe contener 120 filas de datos");
}

void test_early_stopping_and_bn_snapshot_restore() {
  // Dataset pequeño con etiquetas ruidosas + red grande con BatchNorm1d ->
  // val_loss toca mínimo pronto y luego empeora por overfitting.
  std::mt19937 rng(99);
  std::normal_distribution<double> n0(0.0, 1.0);

  auto make_noisy = [&](Eigen::Index n_samples) {
    Matrixd X(n_samples, 6);
    Matrixd Y = Matrixd::Zero(n_samples, 3);
    for (Eigen::Index i = 0; i < n_samples; ++i) {
      for (Eigen::Index c = 0; c < 6; ++c) {
        X(i, c) = n0(rng);
      }
      const double score = X(i, 0) - 0.5 * X(i, 1);
      Eigen::Index cls = (score < -0.5) ? 0 : ((score < 0.5) ? 1 : 2);
      // 25% de ruido en etiquetas para forzar overfitting rápido
      if (i % 4 == 0) {
        cls = (cls + 1) % 3;
      }
      Y(i, cls) = 1.0;
    }
    return data::TensorDatasetd(std::move(X), std::move(Y));
  };

  const auto tr_ds = make_noisy(48);
  const auto va_ds = make_noisy(60);

  nn::manual_seed(99ULL);
  nn::Sequentiald model;
  model.emplace<nn::Lineard>(6, 32, false, nn::InitScheme::HeNormal)
      .emplace<nn::BatchNorm1dd>(32)
      .emplace<nn::LeakyReLUd>(0.05)
      .emplace<nn::Lineard>(32, 3, true, nn::InitScheme::XavierNormal);

  // Comprueba que Sequential expone los 2 buffers del BatchNorm1d
  check(model.buffers().size() == 2, "Sequential con 1 BatchNorm1d debe exponer 2 buffers");

  optim::AdamWd opt(model.parameters(), 0.05, 0.9, 0.999, 1e-8, 0.0);
  nn::Trainerd trainer(model, opt, Loss::SoftmaxCrossEntropy);

  nn::FitConfigd cfg;
  cfg.epochs = 150;
  cfg.batch_size = 16;
  cfg.patience = 5;
  cfg.min_delta = 1e-4;
  cfg.restore_best_weights = true;
  cfg.seed = 99ULL;

  const nn::FitHistory hist = trainer.fit(tr_ds, va_ds, cfg);
  check(hist.stopped_early, "Early stopping debe dispararse ante overfitting en datos ruidosos");
  check(hist.size() < cfg.epochs, "Early stopping debe detenerse antes de agotar todas las épocas");
  check(hist.best_epoch >= 1 && hist.best_epoch < hist.size(), "best_epoch debe preceder a la época de parada");

  // La evaluación tras restaurar pesos + buffers de BatchNorm1d debe igualar
  // exactamente best_val_loss.
  const nn::EvalResult restored = trainer.evaluate(va_ds, cfg.batch_size);
  check(approx(restored.loss, hist.best_val_loss, 1e-11),
        "Restaurar pesos + buffers BatchNorm1d debe reproducir best_val_loss");
}

void test_partial_fit_continuity_and_callbacks() {
  Matrixf X(4, 2);
  X << 0.0f, 0.0f,
       0.0f, 1.0f,
       1.0f, 0.0f,
       1.0f, 1.0f;
  Matrixf Y(4, 1);
  Y << 0.0f, 1.0f, 1.0f, 0.0f;
  data::TensorDatasetf ds(X, Y);

  nn::manual_seed(42ULL);
  nn::Sequential model;
  model.emplace<nn::Linear>(2, 10, true, nn::InitScheme::XavierUniform)
      .emplace<nn::Tanh>()
      .emplace<nn::Linear>(10, 1, true, nn::InitScheme::XavierUniform);

  optim::AdamW opt(model.parameters(), 0.05f, 0.9f, 0.999f, 1e-8f, 1e-4f);
  optim::CosineAnnealingLR sched(opt, 240, 0.005f, 10, 0.1f);
  nn::Trainer trainer(model, opt, Loss::BCEWithLogits, &sched);

  std::size_t cb_calls = 0;
  nn::FitConfig cfg;
  cfg.epochs = 120;
  cfg.batch_size = 0;
  cfg.clip_grad_norm = 5.0f;
  cfg.on_epoch_end = [&](const nn::EpochLog&) { ++cb_calls; };

  const nn::FitHistory h1 = trainer.partial_fit(ds, cfg);
  check(h1.size() == 120 && trainer.current_epoch() == 120, "Primer partial_fit debe acumular 120 épocas");

  const nn::FitHistory h2 = trainer.partial_fit(ds, cfg);
  check(h2.size() == 240 && trainer.current_epoch() == 240, "Segundo partial_fit debe continuar hasta 240 épocas");
  check(cb_calls == 240, "Callback on_epoch_end debe llamarse 240 veces");
  check(h2.epochs.front().epoch == 1 && h2.epochs.back().epoch == 240,
        "Numeración de épocas en partial_fit debe ser continua (1..240)");
  check(h2.epochs.back().train_loss < 0.05 && approx(h2.epochs.back().train_metric, 1.0, 1e-6),
        "XOR con partial_fit en dos tramos debe alcanzar accuracy=1.0");

  // evaluate() debe preservar el modo training anterior del modelo
  model.train(true);
  const nn::EvalResult ev = trainer.evaluate(ds);
  check(model.is_training(), "evaluate() debe restaurar el modo train() previo del modelo");
  check(approx(ev.metric, 1.0, 1e-6), "evaluate() XOR debe dar accuracy=1.0");
}

void test_validations() {
  nn::Sequentiald model;
  model.emplace<nn::Lineard>(2, 2);
  model.emplace<nn::BatchNorm1dd>(2);
  optim::SGDd opt(model.parameters(), 0.01);
  nn::Trainerd trainer(model, opt, Loss::MSE);

  data::TensorDatasetd empty_ds(Matrixd(0, 2), Matrixd(0, 2));
  data::TensorDatasetd small_ds(Matrixd::Ones(3, 2), Matrixd::Ones(3, 2));

  nn::FitConfigd cfg;
  cfg.epochs = 5;

  check_throws<std::invalid_argument>([&]() { (void)trainer.fit(empty_ds, cfg); },
                                      "fit() con dataset vacío debe lanzar invalid_argument");

  check_throws<std::invalid_argument>([&]() { (void)trainer.fit(small_ds, empty_ds, cfg); },
                                      "fit() con validación vacía debe lanzar invalid_argument");

  cfg.epochs = 0;
  check_throws<std::invalid_argument>([&]() { (void)trainer.fit(small_ds, cfg); },
                                      "fit() con epochs == 0 debe lanzar invalid_argument");

  cfg.epochs = 5;
  cfg.patience = 3;
  check_throws<std::invalid_argument>([&]() { (void)trainer.fit(small_ds, cfg); },
                                      "Early stopping sin dataset de validación debe lanzar invalid_argument");

  cfg.patience = 0;
  cfg.clip_grad_norm = -1.0;
  check_throws<std::invalid_argument>([&]() { (void)trainer.fit(small_ds, cfg); },
                                      "clip_grad_norm < 0 debe lanzar invalid_argument");

  cfg.clip_grad_norm = 0.0;
  cfg.batch_size = 10;
  cfg.drop_last = true;
  check_throws<std::invalid_argument>([&]() { (void)trainer.fit(small_ds, cfg); },
                                      "batch_size > size con drop_last=true debe lanzar invalid_argument");

  check_throws<std::invalid_argument>([&]() { model.set_buffers({}); },
                                      "Sequential::set_buffers con conteo incorrecto debe lanzar");
}

} // namespace

int main() {
  test_regression_and_csv_history();
  test_early_stopping_and_bn_snapshot_restore();
  test_partial_fit_continuity_and_callbacks();
  test_validations();

  if (g_failures > 0) {
    std::cerr << "test_trainer: " << g_failures << " fallos.\n";
    return 1;
  }

  std::cout << "test_trainer: OK\n";
  return 0;
}
