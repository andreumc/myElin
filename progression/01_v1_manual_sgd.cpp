#include <chrono>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <random>

#include "common.hpp"

int main(int argc, char **argv) {
  const bool verbose = myelin_prog::parse_verbose_flag(
      argc, argv,
      "Hito 01 (v1.0.0): MLP 2->64->64->3 en float32 con backprop manual, "
      "Sigmoid, MSE y SGD puro.");

  myelin_prog::print_banner(
      "Hito 01 — Núcleo inicial v1.0.0 (backprop manual + Sigmoid + MSE)");

  const auto ds = myelin_prog::make_spiral_dataset<float>();
  std::mt19937_64 rng(myelin_prog::kModelSeed);

  // Pesos sueltos (sin Tensor ni nn::Linear)
  myelin::Matrixf W1 = myelin_prog::init_xavier_normal<float>(
      myelin_prog::kInputDim, myelin_prog::kHiddenDim, rng);
  myelin::Matrixf b1 = myelin::Matrixf::Zero(1, myelin_prog::kHiddenDim);
  myelin::Matrixf W2 = myelin_prog::init_xavier_normal<float>(
      myelin_prog::kHiddenDim, myelin_prog::kHiddenDim, rng);
  myelin::Matrixf b2 = myelin::Matrixf::Zero(1, myelin_prog::kHiddenDim);
  myelin::Matrixf W3 = myelin_prog::init_xavier_normal<float>(
      myelin_prog::kHiddenDim, myelin_prog::kNumClasses, rng);
  myelin::Matrixf b3 = myelin::Matrixf::Zero(1, myelin_prog::kNumClasses);

  constexpr float kLr = 0.5f;
  const auto t0 = std::chrono::steady_clock::now();

  myelin::Matrixf Z1, A1, Z2, A2, Z3, A3;
  myelin::Matrixf dA3(ds.y_train.rows(), ds.y_train.cols());
  myelin::Matrixf dZ3, dW3, db3, dA2, dZ2, dW2, db2, dA1, dZ1, dW1, db1;

  for (std::size_t epoch = 1; epoch <= myelin_prog::kDefaultEpochs; ++epoch) {
    // --- Forward manual ---
    Z1 = ds.x_train * W1;
    Z1.rowwise() += b1.row(0);
    A1 = myelin::activation_forward<float>(Z1, myelin::Activation::Sigmoid,
                                           myelin::kDefaultLeakyAlpha<float>);

    Z2 = A1 * W2;
    Z2.rowwise() += b2.row(0);
    A2 = myelin::activation_forward<float>(Z2, myelin::Activation::Sigmoid,
                                           myelin::kDefaultLeakyAlpha<float>);

    Z3 = A2 * W3;
    Z3.rowwise() += b3.row(0);
    A3 = myelin::activation_forward<float>(Z3, myelin::Activation::Sigmoid,
                                           myelin::kDefaultLeakyAlpha<float>);

    const float tr_loss =
        myelin::loss_and_grad<float>(ds.y_train, A3, myelin::Loss::MSE, dA3,
                                     myelin::kDefaultHuberDelta<float>);

    // --- Backward manual (regla de la cadena capa por capa) ---
    dZ3 = myelin::activation_backward<float>(Z3, A3, dA3,
                                             myelin::Activation::Sigmoid,
                                             myelin::kDefaultLeakyAlpha<float>);
    dW3 = A2.transpose() * dZ3;
    db3 = dZ3.colwise().sum();
    dA2 = dZ3 * W3.transpose();

    dZ2 = myelin::activation_backward<float>(Z2, A2, dA2,
                                             myelin::Activation::Sigmoid,
                                             myelin::kDefaultLeakyAlpha<float>);
    dW2 = A1.transpose() * dZ2;
    db2 = dZ2.colwise().sum();
    dA1 = dZ2 * W2.transpose();

    dZ1 = myelin::activation_backward<float>(Z1, A1, dA1,
                                             myelin::Activation::Sigmoid,
                                             myelin::kDefaultLeakyAlpha<float>);
    dW1 = ds.x_train.transpose() * dZ1;
    db1 = dZ1.colwise().sum();

    // --- Actualización SGD manual ---
    W1 -= kLr * dW1;
    b1 -= kLr * db1;
    W2 -= kLr * dW2;
    b2 -= kLr * db2;
    W3 -= kLr * dW3;
    b3 -= kLr * db3;

    if (verbose && (epoch == 1 || epoch % 50 == 0 ||
                    epoch == myelin_prog::kDefaultEpochs)) {
      std::cout << "  Epoch " << std::setw(3) << epoch
                << " | train_mse=" << std::fixed << std::setprecision(4)
                << tr_loss << " | train_acc=" << std::setprecision(1)
                << myelin_prog::classification_accuracy(A3, ds.y_train)
                << "%\n";
    }
  }

  const auto t1 = std::chrono::steady_clock::now();
  const double elapsed_ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count();

  auto eval_split = [&](const myelin::Matrixf &X, const myelin::Matrixf &Y) {
    myelin::Matrixf z1 = X * W1;
    z1.rowwise() += b1.row(0);
    myelin::Matrixf a1 = myelin::activation_forward<float>(
        z1, myelin::Activation::Sigmoid, myelin::kDefaultLeakyAlpha<float>);
    myelin::Matrixf z2 = a1 * W2;
    z2.rowwise() += b2.row(0);
    myelin::Matrixf a2 = myelin::activation_forward<float>(
        z2, myelin::Activation::Sigmoid, myelin::kDefaultLeakyAlpha<float>);
    myelin::Matrixf z3 = a2 * W3;
    z3.rowwise() += b3.row(0);
    myelin::Matrixf a3 = myelin::activation_forward<float>(
        z3, myelin::Activation::Sigmoid, myelin::kDefaultLeakyAlpha<float>);
    const float loss = myelin::loss_value<float>(
        Y, a3, myelin::Loss::MSE, myelin::kDefaultHuberDelta<float>);
    return std::make_pair(static_cast<double>(loss),
                          myelin_prog::classification_accuracy(a3, Y));
  };

  const auto [tr_loss, tr_acc] = eval_split(ds.x_train, ds.y_train);
  const auto [va_loss, va_acc] = eval_split(ds.x_val, ds.y_val);

  myelin_prog::print_table({{"v1.0.0: Manual + Sigmoid + MSE (f32)", tr_loss,
                             va_loss, tr_acc, va_acc, elapsed_ms}});
  return 0;
}
