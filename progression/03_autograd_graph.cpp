#include <chrono>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "common.hpp"

int main(int argc, char **argv) {
  bool verbose = false;
  std::string dot_path;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "-v" || arg == "--verbose") {
      verbose = true;
    } else if (arg == "--dot" && i + 1 < argc) {
      dot_path = argv[++i];
    } else if (arg == "-h" || arg == "--help") {
      std::cout << "Uso: " << argv[0] << " [--verbose] [--dot salida.dot]\n"
                << "  Hito 03: motor de autograd dinámico + NoGradGuard + "
                   "SGD manual.\n";
      return 0;
    }
  }

  myelin_prog::print_banner(
      "Hito 03 — Motor de Autograd (grafo dinámico + NoGradGuard + export .dot)",
      "1bd429a -> 3f79fa0",
      "Tensor, operadores diferenciables, backward() automático, NoGradGuard, .dot",
      "Optimizadores (Nesterov/RMSprop/AdamW), LR schedulers, capas nn::");

  const auto ds_raw = myelin_prog::make_spiral_dataset<float>();
  myelin::Tensorf X_tr = myelin::Tensorf::from_matrix(ds_raw.x_train, false);
  myelin::Tensorf Y_tr = myelin::Tensorf::from_matrix(ds_raw.y_train, false);
  myelin::Tensorf X_va = myelin::Tensorf::from_matrix(ds_raw.x_val, false);
  myelin::Tensorf Y_va = myelin::Tensorf::from_matrix(ds_raw.y_val, false);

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

  constexpr float kLr = 0.25f;
  const auto t0 = std::chrono::steady_clock::now();

  for (std::size_t epoch = 1; epoch <= myelin_prog::kDefaultEpochs; ++epoch) {
    for (auto &p : params) {
      p.zero_grad();
    }

    myelin::Tensorf logits = forward(X_tr);
    myelin::Tensorf loss = myelin::softmax_cross_entropy_loss(Y_tr, logits);

    if (epoch == 1 && !dot_path.empty()) {
      myelin::write_dot_file(loss, dot_path, "progression_03_autograd");
      std::cout << "\n  Grafo computacional guardado en: " << dot_path
                << "\n";
    }

    // Ya no hay ni una sola ecuación de gradiente escrita a mano
    loss.backward();

    // Sin myelin::optim todavía: paso SGD manual sobre las vistas de datos
    for (auto &p : params) {
      auto data = p.view();
      data -= kLr * p.const_grad();
    }

    if (verbose &&
        (epoch == 1 || epoch % 50 == 0 || epoch == myelin_prog::kDefaultEpochs)) {
      std::cout << "  Epoch " << std::setw(3) << epoch
                << " | train_ce=" << std::fixed << std::setprecision(4)
                << loss.item() << " | train_acc=" << std::setprecision(1)
                << myelin_prog::classification_accuracy(logits, Y_tr) << "%\n";
    }
  }

  const auto t1 = std::chrono::steady_clock::now();
  const double elapsed_ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count();

  // Evaluación limpia sin construir grafo gracias a NoGradGuard
  myelin::NoGradGuard ng;
  myelin::Tensorf tr_logits = forward(X_tr);
  myelin::Tensorf va_logits = forward(X_va);
  const double tr_loss =
      static_cast<double>(myelin::softmax_cross_entropy_loss(Y_tr, tr_logits).item());
  const double va_loss =
      static_cast<double>(myelin::softmax_cross_entropy_loss(Y_va, va_logits).item());

  myelin_prog::print_table(
      {{"Autograd + NoGradGuard + SGD manual", tr_loss, va_loss,
        myelin_prog::classification_accuracy(tr_logits, Y_tr),
        myelin_prog::classification_accuracy(va_logits, Y_va), elapsed_ms}});
  std::cout << "  Tip: pasa --dot /tmp/hito03.dot para exportar el grafo de "
               "este MLP.\n";
  return 0;
}
