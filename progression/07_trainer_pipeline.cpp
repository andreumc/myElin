#include <chrono>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "common.hpp"

namespace {

myelin::nn::Sequential build_spiral_mlp(float dropout_p) {
  namespace nn = myelin::nn;
  nn::manual_seed(myelin_prog::kModelSeed);

  nn::Sequential model;
  model.emplace<nn::Linear>(myelin_prog::kInputDim, myelin_prog::kHiddenDim, false, nn::InitScheme::HeNormal)
      .emplace<nn::BatchNorm1d>(myelin_prog::kHiddenDim)
      .emplace<nn::LeakyReLU>(0.05f);
  if (dropout_p > 0.0f) {
    model.emplace<nn::Dropout>(dropout_p);
  }

  model.emplace<nn::Linear>(myelin_prog::kHiddenDim, myelin_prog::kHiddenDim, false, nn::InitScheme::HeNormal)
      .emplace<nn::BatchNorm1d>(myelin_prog::kHiddenDim)
      .emplace<nn::LeakyReLU>(0.05f);
  if (dropout_p > 0.0f) {
    model.emplace<nn::Dropout>(dropout_p);
  }

  model.emplace<nn::Linear>(myelin_prog::kHiddenDim, myelin_prog::kNumClasses, true, nn::InitScheme::XavierNormal);
  return model;
}

} // namespace

int main(int argc, char** argv) {
  bool verbose = false;
  std::string log_csv_path;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "-v" || arg == "--verbose") {
      verbose = true;
    } else if (arg == "--log-csv" && i + 1 < argc) {
      log_csv_path = argv[++i];
    } else if (arg == "-h" || arg == "--help") {
      std::cout << "Uso: " << argv[0] << " [--verbose] [--log-csv historial.csv]\n"
                << "  Hito 07 (Commits 13-14): CSV, StandardScaler, nn::Trainer, EarlyStopping, partial_fit y "
                   "ClassificationReport.\n";
      return 0;
    }
  }

  namespace nn = myelin::nn;
  namespace optim = myelin::optim;
  namespace data = myelin::data;
  namespace metrics = myelin::metrics;

  myelin_prog::print_banner("Hito 07 — Pipeline completo: CSV + StandardScaler + Trainer + EarlyStopping + Métricas");

  const auto ds_raw = myelin_prog::make_spiral_dataset<float>();

  // --- Parte A: Espiral estándar — Trainer completo vs EarlyStopping ---
  std::cout << "\n[Parte A] Espiral estándar — comparación sin vs con EarlyStopping (300 épocas max)";
  data::TensorDatasetf tr_std(ds_raw.x_train, ds_raw.y_train);
  data::TensorDatasetf va_std(ds_raw.x_val, ds_raw.y_val);

  std::vector<myelin_prog::MetricsRow> rows_a;

  // A1: Sin early stopping (300 épocas completas)
  {
    auto model = build_spiral_mlp(0.1f);
    optim::AdamW opt(model.parameters(), 0.01f, 0.9f, 0.999f, 1e-8f, 5e-3f);
    optim::CosineAnnealingLR sched(opt, myelin_prog::kDefaultEpochs, 4e-4f, 15, 0.1f);
    nn::Trainer trainer(model, opt, myelin::Loss::SoftmaxCrossEntropy, &sched);

    nn::FitConfig cfg;
    cfg.epochs = myelin_prog::kDefaultEpochs;
    cfg.batch_size = 32;
    cfg.clip_grad_norm = 5.0f;
    cfg.patience = 0;
    cfg.restore_best_weights = false;
    cfg.seed = myelin_prog::kModelSeed;
    cfg.verbose = verbose;

    const auto t0 = std::chrono::steady_clock::now();
    (void)trainer.fit(tr_std, va_std, cfg);
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    const auto tr_ev = trainer.evaluate(tr_std);
    const auto va_ev = trainer.evaluate(va_std);
    rows_a.push_back(
        {"Trainer (300 ep, sin EarlyStop)", tr_ev.loss, va_ev.loss, tr_ev.metric * 100.0, va_ev.metric * 100.0, ms});
  }

  // A2: Con EarlyStopping + restauración de mejores pesos + buffers BN
  nn::FitHistory es_hist;
  metrics::ClassificationReport es_report;
  {
    auto model = build_spiral_mlp(0.1f);
    optim::AdamW opt(model.parameters(), 0.01f, 0.9f, 0.999f, 1e-8f, 5e-3f);
    optim::CosineAnnealingLR sched(opt, myelin_prog::kDefaultEpochs, 4e-4f, 15, 0.1f);
    nn::Trainer trainer(model, opt, myelin::Loss::SoftmaxCrossEntropy, &sched);

    nn::FitConfig cfg;
    cfg.epochs = myelin_prog::kDefaultEpochs;
    cfg.batch_size = 32;
    cfg.clip_grad_norm = 5.0f;
    cfg.patience = 25;
    cfg.min_delta = 1e-4;
    cfg.restore_best_weights = true;
    cfg.seed = myelin_prog::kModelSeed;
    cfg.verbose = verbose;
    cfg.history_csv_path = log_csv_path;

    const auto t0 = std::chrono::steady_clock::now();
    es_hist = trainer.fit(tr_std, va_std, cfg);
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    const auto tr_ev = trainer.evaluate(tr_std);
    const auto va_ev = trainer.evaluate(va_std);
    const std::string tag = "Trainer + EarlyStop (ep " + std::to_string(es_hist.size()) + ", best " +
                            std::to_string(es_hist.best_epoch) + ")";
    rows_a.push_back({tag, tr_ev.loss, va_ev.loss, tr_ev.metric * 100.0, va_ev.metric * 100.0, ms});

    const myelin::Matrixf val_logits = trainer.predict(ds_raw.x_val);
    es_report = metrics::classification_report(ds_raw.y_val, val_logits);
  }

  myelin_prog::print_table(rows_a);
  std::cout << "Informe detallado en validación (modelo restaurado en época " << es_hist.best_epoch << "):\n"
            << es_report.to_string({"Espiral 0", "Espiral 1", "Espiral 2"}) << '\n';

  // --- Parte B: Pipeline CSV + StandardScaler + partial_fit sobre sensores mal
  // escalados (sin necesidad de BatchNorm en la entrada) ---
  std::cout << "[Parte B] Pipeline CSV -> StandardScaler -> partial_fit (2 tramos de 75 épocas)\n"
               "          sobre sensores mal escalados (x0*100+50, x1*0.01-5)\n";

  auto serialize_distorted_csv = [](const myelin::Matrixf& X, const myelin::Matrixf& Y) {
    std::ostringstream oss;
    oss << "sensor_x,sensor_y,clase\n";
    const auto labels = data::argmax_rows(Y);
    for (Eigen::Index r = 0; r < X.rows(); ++r) {
      const float sx = X(r, 0) * 100.0f + 50.0f;
      const float sy = X(r, 1) * 0.01f - 5.0f;
      oss << sx << ',' << sy << ',' << labels[static_cast<std::size_t>(r)] << '\n';
    }
    return oss.str();
  };

  std::istringstream iss_tr(serialize_distorted_csv(ds_raw.x_train, ds_raw.y_train));
  std::istringstream iss_va(serialize_distorted_csv(ds_raw.x_val, ds_raw.y_val));
  const auto ds_tr_csv = data::make_classification_dataset(data::parse_csv<float>(iss_tr), -1, 3);
  const auto ds_va_csv = data::make_classification_dataset(data::parse_csv<float>(iss_va), -1, 3);

  // Ajuste de StandardScaler estrictamente sobre train
  data::StandardScalerf scaler;
  data::TensorDatasetf tr_scaled(scaler.fit_transform(ds_tr_csv.inputs()), ds_tr_csv.targets());
  data::TensorDatasetf va_scaled(scaler.transform(ds_va_csv.inputs()), ds_va_csv.targets());

  nn::manual_seed(myelin_prog::kModelSeed);
  nn::Sequential clean_mlp;
  clean_mlp.emplace<nn::Linear>(2, 64, true, nn::InitScheme::HeNormal)
      .emplace<nn::LeakyReLU>(0.05f)
      .emplace<nn::Linear>(64, 64, true, nn::InitScheme::HeNormal)
      .emplace<nn::LeakyReLU>(0.05f)
      .emplace<nn::Linear>(64, 3, true, nn::InitScheme::XavierNormal);

  optim::AdamW opt_b(clean_mlp.parameters(), 0.015f, 0.9f, 0.999f, 1e-8f, 1e-3f);
  optim::CosineAnnealingLR sched_b(opt_b, 150, 5e-4f, 10, 0.1f);
  nn::Trainer trainer_b(clean_mlp, opt_b, myelin::Loss::SoftmaxCrossEntropy, &sched_b);

  nn::FitConfig cfg_b;
  cfg_b.epochs = 75;
  cfg_b.batch_size = 32;
  cfg_b.clip_grad_norm = 5.0f;
  cfg_b.restore_best_weights = true;
  cfg_b.seed = myelin_prog::kModelSeed;
  cfg_b.verbose = verbose;

  const auto t0 = std::chrono::steady_clock::now();
  (void)trainer_b.partial_fit(tr_scaled, va_scaled, cfg_b);
  const auto hist_b = trainer_b.partial_fit(tr_scaled, va_scaled, cfg_b);
  const auto t1 = std::chrono::steady_clock::now();
  const double ms_b = std::chrono::duration<double, std::milli>(t1 - t0).count();

  const auto tr_ev_b = trainer_b.evaluate(tr_scaled);
  const auto va_ev_b = trainer_b.evaluate(va_scaled);
  myelin_prog::print_table({{"CSV + StandardScaler + partial_fit", tr_ev_b.loss, va_ev_b.loss, tr_ev_b.metric * 100.0,
                             va_ev_b.metric * 100.0, ms_b}});

  std::cout << "  Épocas acumuladas con partial_fit: " << hist_b.size()
            << " | Mejor val_loss en época: " << hist_b.best_epoch << '\n';
  if (!log_csv_path.empty()) {
    std::cout << "  Historial CSV guardado en: " << log_csv_path << '\n';
  } else {
    std::cout << "  Tip: pasa --log-csv /tmp/hito07_hist.csv para exportar la curva de entrenamiento.\n";
  }

  return 0;
}
