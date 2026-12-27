#include <chrono>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "common.hpp"

namespace {

enum class OptimMode { SGDBase, SGDNesterov, RMSprop, AdamWCosine };

myelin_prog::MetricsRow run_optim_experiment(
    const std::string &label, OptimMode mode,
    const myelin::Tensorf &X_tr, const myelin::Tensorf &Y_tr,
    const myelin::Tensorf &X_va, const myelin::Tensorf &Y_va, bool verbose) {
  namespace optim = myelin::optim;

  // Mismos pesos iniciales exactos para comparar solo el optimizador/scheduler
  std::mt19937_64 rng(myelin_prog::kModelSeed);
  myelin::Tensorf W1 = myelin::Tensorf::from_matrix(
      myelin_prog::init_he_normal<float>(myelin_prog::kInputDim,
                                         myelin_prog::kHiddenDim, rng),
      true);
  myelin::Tensorf b1 = myelin::Tensorf::zeros(1, myelin_prog::kHiddenDim, true);
  myelin::Tensorf W2 = myelin::Tensorf::from_matrix(
      myelin_prog::init_he_normal<float>(myelin_prog::kHiddenDim,
                                         myelin_prog::kHiddenDim, rng),
      true);
  myelin::Tensorf b2 = myelin::Tensorf::zeros(1, myelin_prog::kHiddenDim, true);
  myelin::Tensorf W3 = myelin::Tensorf::from_matrix(
      myelin_prog::init_xavier_normal<float>(myelin_prog::kHiddenDim,
                                             myelin_prog::kNumClasses, rng),
      true);
  myelin::Tensorf b3 =
      myelin::Tensorf::zeros(1, myelin_prog::kNumClasses, true);

  std::vector<myelin::Tensorf> params = {W1, b1, W2, b2, W3, b3};

  auto forward = [&](const myelin::Tensorf &X) {
    myelin::Tensorf h1 =
        myelin::leaky_relu(myelin::add_row_bias(myelin::matmul(X, W1), b1), 0.05f);
    myelin::Tensorf h2 =
        myelin::leaky_relu(myelin::add_row_bias(myelin::matmul(h1, W2), b2), 0.05f);
    return myelin::add_row_bias(myelin::matmul(h2, W3), b3);
  };

  std::unique_ptr<optim::Optimizer> opt;
  std::unique_ptr<optim::LRScheduler> sched;
  bool use_clip = false;

  switch (mode) {
  case OptimMode::SGDBase:
    opt = std::make_unique<optim::SGD>(params, 0.25f);
    break;
  case OptimMode::SGDNesterov: {
    optim::SGDConfig cfg;
    cfg.learning_rate = 0.15f;
    cfg.momentum = 0.9f;
    cfg.nesterov = true;
    opt = std::make_unique<optim::SGD>(params, cfg);
    break;
  }
  case OptimMode::RMSprop:
    opt = std::make_unique<optim::RMSprop>(params, 0.01f, 0.99f, 1e-8f, 0.0f,
                                           0.5f, true);
    break;
  case OptimMode::AdamWCosine:
    opt = std::make_unique<optim::AdamW>(params, 0.025f, 0.9f, 0.999f, 1e-8f,
                                         1e-3f);
    sched = std::make_unique<optim::CosineAnnealingLR>(
        *opt, myelin_prog::kDefaultEpochs, 0.001f, 20, 0.1f);
    use_clip = true;
    break;
  }

  const auto t0 = std::chrono::steady_clock::now();

  for (std::size_t epoch = 1; epoch <= myelin_prog::kDefaultEpochs; ++epoch) {
    opt->zero_grad();
    myelin::Tensorf logits = forward(X_tr);
    myelin::Tensorf loss = myelin::softmax_cross_entropy_loss(Y_tr, logits);
    loss.backward();

    if (use_clip) {
      (void)optim::clip_grad_norm(*opt, 5.0f);
    }

    opt->step();
    if (sched) {
      sched->step();
    }

    if (verbose &&
        (epoch == 1 || epoch % 100 == 0 || epoch == myelin_prog::kDefaultEpochs)) {
      std::cout << "  [" << label << "] Epoch " << std::setw(3) << epoch
                << " | lr=" << std::fixed << std::setprecision(4)
                << opt->learning_rate() << " | train_ce=" << loss.item()
                << " | train_acc=" << std::setprecision(1)
                << myelin_prog::classification_accuracy(logits, Y_tr) << "%\n";
    }
  }

  const auto t1 = std::chrono::steady_clock::now();
  const double elapsed_ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count();

  myelin::NoGradGuard ng;
  myelin::Tensorf tr_logits = forward(X_tr);
  myelin::Tensorf va_logits = forward(X_va);
  const double tr_loss =
      static_cast<double>(myelin::softmax_cross_entropy_loss(Y_tr, tr_logits).item());
  const double va_loss =
      static_cast<double>(myelin::softmax_cross_entropy_loss(Y_va, va_logits).item());

  return myelin_prog::MetricsRow{
      label, tr_loss, va_loss,
      myelin_prog::classification_accuracy(tr_logits, Y_tr),
      myelin_prog::classification_accuracy(va_logits, Y_va), elapsed_ms};
}

} // namespace

int main(int argc, char **argv) {
  const bool verbose = myelin_prog::parse_verbose_flag(
      argc, argv,
      "Hito 04: comparativa SGD vs Nesterov vs RMSprop vs AdamW + "
      "CosineAnnealingLR(warmup) + clip_grad_norm.");

  myelin_prog::print_banner(
      "Hito 04 — Optimizadores desacoplados, Gradient Clipping y LR Schedulers",
      "bf9fb01 -> 38dd633",
      "SGD(Nesterov), RMSprop(centered), AdamW, clip_grad_norm, CosineWarmup",
      "Capas modulares nn::Linear/Sequential, Dropout, BatchNorm, DataLoader");

  const auto ds_raw = myelin_prog::make_spiral_dataset<float>();
  myelin::Tensorf X_tr = myelin::Tensorf::from_matrix(ds_raw.x_train, false);
  myelin::Tensorf Y_tr = myelin::Tensorf::from_matrix(ds_raw.y_train, false);
  myelin::Tensorf X_va = myelin::Tensorf::from_matrix(ds_raw.x_val, false);
  myelin::Tensorf Y_va = myelin::Tensorf::from_matrix(ds_raw.y_val, false);

  std::vector<myelin_prog::MetricsRow> rows;
  rows.push_back(run_optim_experiment("SGD base (lr=0.25)", OptimMode::SGDBase,
                                      X_tr, Y_tr, X_va, Y_va, verbose));
  rows.push_back(run_optim_experiment("SGD + Nesterov(0.9)",
                                      OptimMode::SGDNesterov, X_tr, Y_tr, X_va,
                                      Y_va, verbose));
  rows.push_back(run_optim_experiment("RMSprop centered + momentum",
                                      OptimMode::RMSprop, X_tr, Y_tr, X_va,
                                      Y_va, verbose));
  rows.push_back(run_optim_experiment("AdamW + CosineWarmup + Clip",
                                      OptimMode::AdamWCosine, X_tr, Y_tr, X_va,
                                      Y_va, verbose));

  myelin_prog::print_table(rows);
  return 0;
}
