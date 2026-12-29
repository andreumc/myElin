#include <Eigen/Dense>
#include <chrono>
#include <cstddef>
#include <iomanip>
#include <iostream>

#include <myelin/myelin.hpp>

using myelin::Loss;
using myelin::Matrix;
using myelin::NoGradGuard;
using myelin::Tensorf;
namespace data = myelin::data;
namespace nn = myelin::nn;
namespace optim = myelin::optim;

namespace {

void benchmark_matmul(Eigen::Index N) {
  std::cout << "=== 1. Benchmark GEMM (" << N << " x " << N
            << " float32) ===\n";

  Matrix A = Matrix::Random(N, N);
  Matrix B = Matrix::Random(N, N);
  Matrix C(N, N);

  // Warm-up (despierta hilos de OpenMP y calienta cachés)
  C.noalias() = A * B;

  constexpr int runs = 5;
  const auto t0 = std::chrono::steady_clock::now();
  for (int r = 0; r < runs; ++r) {
    C.noalias() = A * B;
  }
  const auto t1 = std::chrono::steady_clock::now();

  const double elapsed_sec =
      std::chrono::duration<double>(t1 - t0).count() / runs;
  const double flops = 2.0 * static_cast<double>(N) * N * N;
  const double gflops = (flops / elapsed_sec) / 1e9;

  std::cout << std::fixed << std::setprecision(2)
            << "Tiempo medio: " << (elapsed_sec * 1000.0) << " ms\n"
            << "Rendimiento:  " << gflops << " GFLOPS\n"
            << "Checksum:     " << C(0, 0) << "\n\n";
}

void benchmark_compact_mlp() {
  std::cout << "=== 2. Inferencia MLP Compacto (16 -> 64 -> 64 -> 4, "
               "float32, autograd+NoGrad) ===\n";

  nn::manual_seed(42ULL);
  nn::Sequential model;
  model.emplace<nn::Linear>(16, 64, true, nn::InitScheme::HeNormal)
      .emplace<nn::LeakyReLU>(0.05f)
      .emplace<nn::Linear>(64, 64, true, nn::InitScheme::HeNormal)
      .emplace<nn::LeakyReLU>(0.05f)
      .emplace<nn::Linear>(64, 4, true, nn::InitScheme::XavierNormal);

  nn::EvalGuard eval_guard(model);
  NoGradGuard no_grad;

  auto run_batch = [&](Eigen::Index batch_size, std::size_t iters) {
    Tensorf x = Tensorf::from_matrix(Matrix::Random(batch_size, 16), false);

    // Warm-up
    for (std::size_t i = 0; i < 200; ++i) {
      (void)model(x);
    }

    double checksum = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < iters; ++i) {
      Tensorf out = model(x);
      checksum += static_cast<double>(out(0, 0));
    }
    const auto t1 = std::chrono::steady_clock::now();

    const double total_us =
        std::chrono::duration<double, std::micro>(t1 - t0).count();
    const double us_per_batch = total_us / static_cast<double>(iters);
    const double us_per_sample = us_per_batch / static_cast<double>(batch_size);

    std::cout << std::fixed << std::setprecision(2) << "  batch=" << std::setw(2)
              << batch_size << " (" << iters << " iters) | " << std::setw(7)
              << us_per_batch << " us/batch | " << std::setw(6) << us_per_sample
              << " us/muestra | checksum=" << std::setprecision(3) << checksum
              << '\n';
  };

  run_batch(1, 20000);
  run_batch(32, 5000);
  std::cout << '\n';
}

void benchmark_neural_net() {
  std::cout << "=== 3. Entrenamiento Red Neuronal Densa (512 -> 1024 -> 512 "
               "-> 64) ===\n";

  constexpr Eigen::Index samples = 4096;
  constexpr Eigen::Index in_features = 512;
  constexpr Eigen::Index out_features = 64;

  // Datos sintéticos: objetivo no lineal y = sin(X * W_true)
  Matrix X = Matrix::Random(samples, in_features);
  Matrix W_true = Matrix::Random(in_features, out_features) * 0.1f;
  Matrix y = (X * W_true).array().sin().matrix();

  nn::manual_seed(42ULL);
  nn::Sequential model;
  model.emplace<nn::Linear>(in_features, 1024, true, nn::InitScheme::HeUniform)
      .emplace<nn::ReLU>()
      .emplace<nn::Linear>(1024, 512, true, nn::InitScheme::HeUniform)
      .emplace<nn::ReLU>()
      .emplace<nn::Linear>(512, out_features, true,
                           nn::InitScheme::XavierUniform);

  optim::Adam opt(model.parameters(), 0.001f);
  nn::Trainer trainer(model, opt, Loss::MSE);

  data::TensorDataset ds(X, y);
  nn::FitConfig cfg;
  cfg.epochs = 30;
  cfg.batch_size = 256;
  cfg.compute_metrics = false;
  cfg.verbose = true;
  cfg.log_every = 5;

  const auto t0 = std::chrono::steady_clock::now();
  trainer.fit(ds, cfg);
  const auto t1 = std::chrono::steady_clock::now();

  const double total_sec = std::chrono::duration<double>(t1 - t0).count();
  const Matrix preds = trainer.predict(Matrix(X.topRows(5)));

  std::cout << std::fixed << std::setprecision(3)
            << "\nTiempo total entrenamiento: " << total_sec << " s\n"
            << "Muestra pred[0, 0..3]: " << preds.row(0).head(4) << "\n"
            << "Muestra real[0, 0..3]: " << y.row(0).head(4) << "\n";
}

} // namespace

int main() {
  std::cout << "Hilos OpenMP activos en Eigen: " << Eigen::nbThreads()
            << "\n\n";

  benchmark_matmul(8192);
  benchmark_compact_mlp();
  benchmark_neural_net();

  return 0;
}
