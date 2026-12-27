#include <chrono>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>

#include "common.hpp"

namespace {

template <typename Scalar> struct ManualMLP {
  using Mat = myelin::MatrixT<Scalar>;

  Mat W1, b1, W2, b2, W3, b3;
  Mat Z1, A1, Z2, A2, Z3;
  Mat dW1, db1, dW2, db2, dW3, db3;
  Scalar alpha = static_cast<Scalar>(0.05);

  ManualMLP(Eigen::Index in_d, Eigen::Index hid_d, Eigen::Index out_d,
            std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    W1 = myelin_prog::init_he_normal<Scalar>(in_d, hid_d, rng);
    b1 = Mat::Zero(1, hid_d);
    W2 = myelin_prog::init_he_normal<Scalar>(hid_d, hid_d, rng);
    b2 = Mat::Zero(1, hid_d);
    W3 = myelin_prog::init_xavier_normal<Scalar>(hid_d, out_d, rng);
    b3 = Mat::Zero(1, out_d);
  }

  Mat forward(const Mat &X) {
    Z1 = X * W1;
    Z1.rowwise() += b1.row(0);
    A1 = myelin::activation_forward<Scalar>(Z1, myelin::Activation::LeakyReLU,
                                            alpha);

    Z2 = A1 * W2;
    Z2.rowwise() += b2.row(0);
    A2 = myelin::activation_forward<Scalar>(Z2, myelin::Activation::LeakyReLU,
                                            alpha);

    Z3 = A2 * W3;
    Z3.rowwise() += b3.row(0);
    return Z3;
  }

  Scalar forward_and_backward(const Mat &X, const Mat &Y) {
    const Mat logits = forward(X);
    Mat dZ3(Y.rows(), Y.cols());
    const Scalar loss = myelin::loss_and_grad<Scalar>(
        Y, logits, myelin::Loss::SoftmaxCrossEntropy, dZ3,
        myelin::kDefaultHuberDelta<Scalar>);

    // Regla de la cadena manual (ya sin derivada separada de Softmax gracias a
    // la pérdida fusionada)
    dW3 = A2.transpose() * dZ3;
    db3 = dZ3.colwise().sum();
    const Mat dA2 = dZ3 * W3.transpose();

    const Mat dZ2 = myelin::activation_backward<Scalar>(
        Z2, A2, dA2, myelin::Activation::LeakyReLU, alpha);
    dW2 = A1.transpose() * dZ2;
    db2 = dZ2.colwise().sum();
    const Mat dA1 = dZ2 * W2.transpose();

    const Mat dZ1 = myelin::activation_backward<Scalar>(
        Z1, A1, dA1, myelin::Activation::LeakyReLU, alpha);
    dW1 = X.transpose() * dZ1;
    db1 = dZ1.colwise().sum();

    return loss;
  }

  void sgd_step(Scalar lr) {
    W1 -= lr * dW1;
    b1 -= lr * db1;
    W2 -= lr * dW2;
    b2 -= lr * db2;
    W3 -= lr * dW3;
    b3 -= lr * db3;
  }
};

template <typename Scalar>
myelin_prog::MetricsRow run_precision(const std::string &label, bool verbose) {
  const auto ds = myelin_prog::make_spiral_dataset<Scalar>();
  ManualMLP<Scalar> mlp(myelin_prog::kInputDim, myelin_prog::kHiddenDim,
                        myelin_prog::kNumClasses, myelin_prog::kModelSeed);

  constexpr Scalar kLr = static_cast<Scalar>(0.25);
  const auto t0 = std::chrono::steady_clock::now();

  for (std::size_t epoch = 1; epoch <= myelin_prog::kDefaultEpochs; ++epoch) {
    const Scalar loss = mlp.forward_and_backward(ds.x_train, ds.y_train);
    mlp.sgd_step(kLr);

    if (verbose &&
        (epoch == 1 || epoch % 50 == 0 || epoch == myelin_prog::kDefaultEpochs)) {
      std::cout << "  [" << label << "] Epoch " << std::setw(3) << epoch
                << " | train_ce=" << std::fixed << std::setprecision(4) << loss
                << " | train_acc=" << std::setprecision(1)
                << myelin_prog::classification_accuracy(mlp.Z3, ds.y_train)
                << "%\n";
    }
  }

  const auto t1 = std::chrono::steady_clock::now();
  const double elapsed_ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count();

  const auto tr_logits = mlp.forward(ds.x_train);
  const auto va_logits = mlp.forward(ds.x_val);
  const double tr_loss = static_cast<double>(myelin::loss_value<Scalar>(
      ds.y_train, tr_logits, myelin::Loss::SoftmaxCrossEntropy,
      myelin::kDefaultHuberDelta<Scalar>));
  const double va_loss = static_cast<double>(myelin::loss_value<Scalar>(
      ds.y_val, va_logits, myelin::Loss::SoftmaxCrossEntropy,
      myelin::kDefaultHuberDelta<Scalar>));

  return myelin_prog::MetricsRow{
      label, tr_loss, va_loss,
      myelin_prog::classification_accuracy(tr_logits, ds.y_train),
      myelin_prog::classification_accuracy(va_logits, ds.y_val), elapsed_ms};
}

} // namespace

int main(int argc, char **argv) {
  const bool verbose = myelin_prog::parse_verbose_flag(
      argc, argv,
      "Hito 02 (v1.1.0): precisión float/double, LeakyReLU, "
      "SoftmaxCrossEntropy fusionado y gradcheck.");

  myelin_prog::print_banner(
      "Hito 02 — Core v1.1.0 (float/double + LeakyReLU + SoftmaxCE + gradcheck)",
      "86f1114 -> c6a55a3 (v1.1.0)",
      "Plantillas float/double, LeakyReLU/Tanh, SoftmaxCE fusionado, gradcheck",
      "Tensor, grafo de autograd, optimizadores adaptativos, schedulers, nn");

  // 1) Verificación numérica en double sobre un mini-MLP antes de entrenar
  {
    const auto ds_d = myelin_prog::make_spiral_dataset<double>(4, 2);
    ManualMLP<double> tiny(myelin_prog::kInputDim, 8, myelin_prog::kNumClasses,
                           myelin_prog::kModelSeed);
    (void)tiny.forward_and_backward(ds_d.x_train, ds_d.y_train);

    auto eval_loss = [&]() {
      const auto logits = tiny.forward(ds_d.x_train);
      return myelin::loss_value<double>(
          ds_d.y_train, logits, myelin::Loss::SoftmaxCrossEntropy,
          myelin::kDefaultHuberDelta<double>);
    };

    const bool ok_w1 = myelin::check_gradient(tiny.W1, tiny.dW1, eval_loss).passed;
    const bool ok_w2 = myelin::check_gradient(tiny.W2, tiny.dW2, eval_loss).passed;
    const bool ok_w3 = myelin::check_gradient(tiny.W3, tiny.dW3, eval_loss).passed;
    std::cout << "\n  [v1.1.0] Gradcheck manual en double (W1/W2/W3): "
              << ((ok_w1 && ok_w2 && ok_w3) ? "PASS" : "FAIL") << '\n';
  }

  // 2) Entrenamiento comparando float32 vs float64 con backprop manual
  const auto row_f = run_precision<float>("v1.1.0: Manual + LeakyReLU+CE (f32)",
                                          verbose);
  const auto row_d = run_precision<double>("v1.1.0: Manual + LeakyReLU+CE (f64)",
                                           verbose);

  myelin_prog::print_table({row_f, row_d});
  return 0;
}
