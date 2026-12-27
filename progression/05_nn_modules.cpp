#include <chrono>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "common.hpp"

namespace {

myelin_prog::MetricsRow run_nn_model(
    const std::string &label, float dropout_p, float weight_decay,
    const myelin::Tensorf &X_tr, const myelin::Tensorf &Y_tr,
    const myelin::Tensorf &X_va, const myelin::Tensorf &Y_va, bool verbose) {
  namespace nn = myelin::nn;
  namespace optim = myelin::optim;

  nn::manual_seed(myelin_prog::kModelSeed);

  nn::Sequential model;
  model.emplace<nn::Linear>(myelin_prog::kInputDim, myelin_prog::kHiddenDim,
                            true, nn::InitScheme::HeNormal)
      .emplace<nn::LeakyReLU>(0.05f);
  if (dropout_p > 0.0f) {
    model.emplace<nn::Dropout>(dropout_p);
  }
  model.emplace<nn::Linear>(myelin_prog::kHiddenDim, myelin_prog::kHiddenDim,
                            true, nn::InitScheme::HeNormal)
      .emplace<nn::LeakyReLU>(0.05f);
  if (dropout_p > 0.0f) {
    model.emplace<nn::Dropout>(dropout_p);
  }
  model.emplace<nn::Linear>(myelin_prog::kHiddenDim, myelin_prog::kNumClasses,
                            true, nn::InitScheme::XavierNormal);

  if (verbose) {
    std::cout << "\n--- " << label << " ---\n" << model.summary();
  }

  optim::AdamW opt(model.parameters(), 0.025f, 0.9f, 0.999f, 1e-8f,
                   weight_decay);
  optim::CosineAnnealingLR sched(opt, myelin_prog::kDefaultEpochs, 0.001f, 20,
                                 0.1f);

  const auto t0 = std::chrono::steady_clock::now();

  for (std::size_t epoch = 1; epoch <= myelin_prog::kDefaultEpochs; ++epoch) {
    model.train();
    opt.zero_grad();

    myelin::Tensorf logits = model(X_tr);
    myelin::Tensorf loss = myelin::softmax_cross_entropy_loss(Y_tr, logits);
    loss.backward();
    (void)optim::clip_grad_norm(opt, 5.0f);

    opt.step();
    sched.step();

    if (verbose &&
        (epoch == 1 || epoch % 50 == 0 || epoch == myelin_prog::kDefaultEpochs)) {
      model.eval();
      myelin::NoGradGuard ng;
      myelin::Tensorf va_logits = model(X_va);
      myelin::Tensorf va_loss =
          myelin::softmax_cross_entropy_loss(Y_va, va_logits);
      std::cout << "  Epoch " << std::setw(3) << epoch
                << " | lr=" << std::fixed << std::setprecision(4)
                << opt.learning_rate() << " | tr_loss=" << loss.item()
                << " | va_loss=" << va_loss.item()
                << " | tr_acc=" << std::setprecision(1)
                << myelin_prog::classification_accuracy(logits, Y_tr) << "%"
                << " | va_acc="
                << myelin_prog::classification_accuracy(va_logits, Y_va)
                << "%\n";
    }
  }

  const auto t1 = std::chrono::steady_clock::now();
  const double elapsed_ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count();

  // Evaluación con model.eval() (desactiva Dropout) + NoGradGuard
  model.eval();
  myelin::NoGradGuard ng;
  myelin::Tensorf tr_logits = model(X_tr);
  myelin::Tensorf va_logits = model(X_va);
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
      "Hito 05 (Commit 11): MLP con nn::Sequential, Linear, LeakyReLU y "
      "Dropout.");

  myelin_prog::print_banner(
      "Hito 05 — Capa modular myelin::nn (Sequential, Linear, Dropout, eval/train)",
      "Commit 11 (HEAD)",
      "nn::Module, nn::Linear, activaciones, nn::Dropout, nn::Sequential, summary()",
      "BatchNorm1d/LayerNorm, DataLoader mini-batch, métricas avanzadas, int8");

  const auto ds_raw = myelin_prog::make_spiral_dataset<float>();
  myelin::Tensorf X_tr = myelin::Tensorf::from_matrix(ds_raw.x_train, false);
  myelin::Tensorf Y_tr = myelin::Tensorf::from_matrix(ds_raw.y_train, false);
  myelin::Tensorf X_va = myelin::Tensorf::from_matrix(ds_raw.x_val, false);
  myelin::Tensorf Y_va = myelin::Tensorf::from_matrix(ds_raw.y_val, false);

  std::vector<myelin_prog::MetricsRow> rows;
  rows.push_back(run_nn_model("nn::Sequential (sin Dropout)", 0.0f, 1e-4f,
                              X_tr, Y_tr, X_va, Y_va, verbose));
  rows.push_back(run_nn_model("nn::Sequential + Dropout(0.15) + WD", 0.15f,
                              1e-2f, X_tr, Y_tr, X_va, Y_va, verbose));

  myelin_prog::print_table(rows);
  return 0;
}
