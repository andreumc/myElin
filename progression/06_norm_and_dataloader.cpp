#include <chrono>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "common.hpp"

namespace {

enum class NormKind { None, BatchNorm, LayerNorm };

struct ExpConfig {
  std::string label;
  NormKind norm = NormKind::None;
  bool input_bn = false;
  std::size_t batch_size = 0; // 0 = full-batch
  float dropout_p = 0.0f;
  float lr = 0.025f;
  float weight_decay = 1e-4f;
  std::size_t epochs = myelin_prog::kDefaultEpochs;
};

myelin_prog::MetricsRow run_experiment(const ExpConfig &cfg,
                                       const myelin::Matrixf &x_tr_mat,
                                       const myelin::Matrixf &y_tr_mat,
                                       const myelin::Matrixf &x_va_mat,
                                       const myelin::Matrixf &y_va_mat,
                                       bool verbose) {
  namespace nn = myelin::nn;
  namespace optim = myelin::optim;
  namespace data = myelin::data;

  nn::manual_seed(myelin_prog::kModelSeed);

  nn::Sequential model;
  if (cfg.input_bn) {
    model.emplace<nn::BatchNorm1d>(myelin_prog::kInputDim);
  }

  const bool use_bias = (cfg.norm != NormKind::BatchNorm);

  model.emplace<nn::Linear>(myelin_prog::kInputDim, myelin_prog::kHiddenDim,
                            use_bias, nn::InitScheme::HeNormal);
  if (cfg.norm == NormKind::BatchNorm) {
    model.emplace<nn::BatchNorm1d>(myelin_prog::kHiddenDim);
  } else if (cfg.norm == NormKind::LayerNorm) {
    model.emplace<nn::LayerNorm>(myelin_prog::kHiddenDim);
  }
  model.emplace<nn::LeakyReLU>(0.05f);
  if (cfg.dropout_p > 0.0f) {
    model.emplace<nn::Dropout>(cfg.dropout_p);
  }

  model.emplace<nn::Linear>(myelin_prog::kHiddenDim, myelin_prog::kHiddenDim,
                            use_bias, nn::InitScheme::HeNormal);
  if (cfg.norm == NormKind::BatchNorm) {
    model.emplace<nn::BatchNorm1d>(myelin_prog::kHiddenDim);
  } else if (cfg.norm == NormKind::LayerNorm) {
    model.emplace<nn::LayerNorm>(myelin_prog::kHiddenDim);
  }
  model.emplace<nn::LeakyReLU>(0.05f);
  if (cfg.dropout_p > 0.0f) {
    model.emplace<nn::Dropout>(cfg.dropout_p);
  }

  model.emplace<nn::Linear>(myelin_prog::kHiddenDim, myelin_prog::kNumClasses,
                            true, nn::InitScheme::XavierNormal);

  if (verbose) {
    std::cout << "\n--- " << cfg.label << " ---\n" << model.summary();
  }

  optim::AdamW opt(model.parameters(), cfg.lr, 0.9f, 0.999f, 1e-8f,
                   cfg.weight_decay);
  optim::CosineAnnealingLR sched(opt, cfg.epochs, cfg.lr * 0.04f, 15, 0.1f);

  data::TensorDatasetf train_ds(x_tr_mat, y_tr_mat);
  const std::size_t eff_bs =
      (cfg.batch_size == 0) ? train_ds.size() : cfg.batch_size;
  const bool do_shuffle = (cfg.batch_size != 0);
  const bool drop_last = (cfg.norm == NormKind::BatchNorm && eff_bs > 1 &&
                          (train_ds.size() % eff_bs == 1));
  data::DataLoaderf train_loader(train_ds, eff_bs, do_shuffle, drop_last,
                                 myelin_prog::kModelSeed);

  myelin::Tensorf X_tr = myelin::Tensorf::from_matrix(x_tr_mat, false);
  myelin::Tensorf Y_tr = myelin::Tensorf::from_matrix(y_tr_mat, false);
  myelin::Tensorf X_va = myelin::Tensorf::from_matrix(x_va_mat, false);
  myelin::Tensorf Y_va = myelin::Tensorf::from_matrix(y_va_mat, false);

  const auto t0 = std::chrono::steady_clock::now();

  for (std::size_t epoch = 1; epoch <= cfg.epochs; ++epoch) {
    model.train();
    double epoch_loss = 0.0;
    std::size_t seen = 0;

    for (const auto &batch : train_loader) {
      opt.zero_grad();
      myelin::Tensorf logits = model(batch.inputs);
      myelin::Tensorf loss =
          myelin::softmax_cross_entropy_loss(batch.targets, logits);
      loss.backward();
      (void)optim::clip_grad_norm(opt, 5.0f);
      opt.step();

      epoch_loss +=
          static_cast<double>(loss.item()) * static_cast<double>(batch.size());
      seen += static_cast<std::size_t>(batch.size());
    }

    sched.step();

    if (verbose && (epoch == 1 || epoch % 50 == 0 || epoch == cfg.epochs)) {
      model.eval();
      myelin::NoGradGuard ng;
      myelin::Tensorf va_logits = model(X_va);
      myelin::Tensorf va_loss =
          myelin::softmax_cross_entropy_loss(Y_va, va_logits);
      std::cout << "  Epoch " << std::setw(3) << epoch
                << " | lr=" << std::fixed << std::setprecision(4)
                << opt.learning_rate()
                << " | tr_loss=" << (epoch_loss / static_cast<double>(seen))
                << " | va_loss=" << va_loss.item()
                << " | va_acc=" << std::setprecision(1)
                << myelin_prog::classification_accuracy(va_logits, Y_va)
                << "%\n";
    }
  }

  const auto t1 = std::chrono::steady_clock::now();
  const double elapsed_ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count();

  model.eval();
  myelin::NoGradGuard ng;
  myelin::Tensorf tr_logits = model(X_tr);
  myelin::Tensorf va_logits = model(X_va);
  const double tr_loss = static_cast<double>(
      myelin::softmax_cross_entropy_loss(Y_tr, tr_logits).item());
  const double va_loss = static_cast<double>(
      myelin::softmax_cross_entropy_loss(Y_va, va_logits).item());

  return myelin_prog::MetricsRow{
      cfg.label, tr_loss, va_loss,
      myelin_prog::classification_accuracy(tr_logits, Y_tr),
      myelin_prog::classification_accuracy(va_logits, Y_va), elapsed_ms};
}

} // namespace

int main(int argc, char **argv) {
  const bool verbose = myelin_prog::parse_verbose_flag(
      argc, argv,
      "Hito 06 (Commit 12): BatchNorm1d, LayerNorm y DataLoader en "
      "mini-batches (espiral estándar y sensores mal escalados).");

  myelin_prog::print_banner(
      "Hito 06 — Normalización (BatchNorm1d/LayerNorm) y DataLoader mini-batch");

  const auto ds = myelin_prog::make_spiral_dataset<float>();

  // --- Parte A: Espiral estándar (comparable directamente con Hitos 01–05) ---
  std::cout << "\n[Parte A] Espiral estándar (360 train / 300 val, 300 épocas)";
  std::vector<myelin_prog::MetricsRow> rows_std;
  rows_std.push_back(run_experiment(
      {"Full-batch sin norm (ref. Hito 05)", NormKind::None, false, 0, 0.0f,
       0.025f, 1e-4f, myelin_prog::kDefaultEpochs},
      ds.x_train, ds.y_train, ds.x_val, ds.y_val, verbose));
  rows_std.push_back(run_experiment(
      {"DataLoader(32) + LayerNorm", NormKind::LayerNorm, false, 32, 0.0f,
       0.01f, 1e-3f, myelin_prog::kDefaultEpochs},
      ds.x_train, ds.y_train, ds.x_val, ds.y_val, verbose));
  rows_std.push_back(run_experiment(
      {"DataLoader(32) + BatchNorm1d", NormKind::BatchNorm, false, 32, 0.0f,
       0.01f, 1e-3f, myelin_prog::kDefaultEpochs},
      ds.x_train, ds.y_train, ds.x_val, ds.y_val, verbose));
  rows_std.push_back(run_experiment(
      {"DataLoader(32) + BN + Dropout(0.1)", NormKind::BatchNorm, false, 32,
       0.1f, 0.01f, 5e-3f, myelin_prog::kDefaultEpochs},
      ds.x_train, ds.y_train, ds.x_val, ds.y_val, verbose));
  myelin_prog::print_table(rows_std);

  // --- Parte B: Sensores mal escalados (x0 * 100 + 50, x1 * 0.01 - 5) ---
  auto distort = [](const myelin::Matrixf &X) {
    myelin::Matrixf out = X;
    out.col(0) = out.col(0).array() * 100.0f + 50.0f;
    out.col(1) = out.col(1).array() * 0.01f - 5.0f;
    return out;
  };

  const myelin::Matrixf x_tr_bad = distort(ds.x_train);
  const myelin::Matrixf x_va_bad = distort(ds.x_val);

  std::cout << "[Parte B] Prueba de estrés — características mal escaladas "
               "(x0*100+50, x1*0.01-5 | 150 épocas)";
  std::vector<myelin_prog::MetricsRow> rows_bad;
  rows_bad.push_back(run_experiment(
      {"Mal escalado: sin normalización", NormKind::None, false, 32, 0.0f,
       0.01f, 1e-4f, 150},
      x_tr_bad, ds.y_train, x_va_bad, ds.y_val, verbose));
  rows_bad.push_back(run_experiment(
      {"Mal escalado: + BatchNorm1d", NormKind::BatchNorm, true, 32, 0.0f,
       0.01f, 1e-3f, 150},
      x_tr_bad, ds.y_train, x_va_bad, ds.y_val, verbose));
  myelin_prog::print_table(rows_bad);

  return 0;
}
