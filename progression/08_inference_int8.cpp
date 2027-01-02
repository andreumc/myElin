// Hito 08 (v2.2.0): Plegado algebraico, cuantización PTQ int8 e InferenceEngine
// zero-allocation sobre el problema de espiral de 3 clases.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <myelin/myelin.hpp>

using myelin::Loss;
using myelin::Matrixf;
using myelin::NoGradGuard;
using myelin::Tensorf;
namespace data = myelin::data;
namespace infer = myelin::infer;
namespace io = myelin::io;
namespace metrics = myelin::metrics;
namespace nn = myelin::nn;
namespace optim = myelin::optim;

namespace {

struct ScopedFileRemover {
  std::string path;
  ~ScopedFileRemover() { std::remove(path.c_str()); }
};

std::pair<Matrixf, Matrixf> make_spiral(std::size_t per_class,
                                        std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> noise(0.0f, 0.12f);
  const auto total = static_cast<Eigen::Index>(per_class * 3U);
  Matrixf X(total, 2);
  Matrixf y = Matrixf::Zero(total, 3);
  Eigen::Index row = 0;
  for (int cls = 0; cls < 3; ++cls) {
    for (std::size_t i = 0U; i < per_class; ++i) {
      const float t =
          static_cast<float>(i + 1U) / static_cast<float>(per_class);
      const float theta =
          t * 4.2f + static_cast<float>(cls) * 2.0943951f + noise(rng);
      // Escalas distintas en x0 y x1 para ejercitar el plegado de StandardScaler
      X(row, 0) = 15.0f * (t * std::sin(theta)) + 4.0f;
      X(row, 1) = 0.05f * (t * std::cos(theta)) - 0.1f;
      y(row, cls) = 1.0f;
      ++row;
    }
  }
  return {std::move(X), std::move(y)};
}

template <typename Fn>
std::array<double, 3> measure_p50_p95_p99_us(Fn &&fn, std::size_t iters) {
  for (std::size_t i = 0U; i < 500U; ++i) {
    fn(i);
  }
  std::vector<double> us;
  us.reserve(iters);
  for (std::size_t i = 0U; i < iters; ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    fn(i);
    const auto t1 = std::chrono::steady_clock::now();
    us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
  }
  std::sort(us.begin(), us.end());
  const std::size_t n = us.size() - 1U;
  return {us[static_cast<std::size_t>(0.50 * static_cast<double>(n))],
          us[static_cast<std::size_t>(0.95 * static_cast<double>(n))],
          us[static_cast<std::size_t>(0.99 * static_cast<double>(n))]};
}

} // namespace

int main() {
  Eigen::setNbThreads(1);

  std::cout << "=== Hito 08 (v2.2.0): Folding, PTQ INT8 e InferenceEngine "
               "zero-allocation ===\n";

  // 1) Particiones disjuntas: entrenamiento, calibración PTQ y test
  const auto [x_tr_raw, y_tr] = make_spiral(100U, 1001ULL);
  const auto [x_cal_raw, y_cal] = make_spiral(40U, 2002ULL);
  const auto [x_te_raw, y_te] = make_spiral(80U, 3003ULL);
  (void)y_cal;

  data::StandardScaler scaler;
  const Matrixf x_tr = scaler.fit_transform(x_tr_raw);

  // 2) Entrenamiento con BatchNorm1d + Dropout + AdamW + CosineAnnealingLR
  nn::manual_seed(42ULL);
  nn::Sequential model;
  model.emplace<nn::Linear>(2, 48, false, nn::InitScheme::HeNormal)
      .emplace<nn::BatchNorm1d>(48)
      .emplace<nn::ReLU>()
      .emplace<nn::Dropout>(0.1f)
      .emplace<nn::Linear>(48, 48, false, nn::InitScheme::HeNormal)
      .emplace<nn::BatchNorm1d>(48)
      .emplace<nn::ReLU>()
      .emplace<nn::Linear>(48, 3, true, nn::InitScheme::XavierNormal);

  optim::AdamW opt(model.parameters(), 0.03f, 0.9f, 0.999f, 1e-8f, 1e-4f);
  optim::CosineAnnealingLR sched(opt, 180, 0.002f, 10, 0.2f);
  nn::Trainer trainer(model, opt, Loss::SoftmaxCrossEntropy, &sched);

  data::TensorDataset tr_ds(x_tr, y_tr);
  nn::FitConfig cfg;
  cfg.epochs = 180;
  cfg.batch_size = 32;
  cfg.seed = 42ULL;
  cfg.compute_metrics = false;
  cfg.verbose = false;
  trainer.fit(tr_ds, cfg);

  // 3) Guardar .myelin FP32 -> plegar -> cuantizar PTQ INT8 -> guardar .myelin INT8
  const std::string fp32_path = "prog08_fp32.myelin";
  const std::string int8_path = "prog08_int8.myelin";
  ScopedFileRemover rm_fp32{fp32_path};
  ScopedFileRemover rm_int8{int8_path};

  io::save_model(model, fp32_path, &scaler, {{"hito", "08"}});
  const auto pkg = io::load_model_package<float>(fp32_path);

  const auto folded = infer::fold_model(pkg);
  const auto qmodel = infer::quantize_ptq(pkg, x_cal_raw);
  infer::save_quantized_model(qmodel, int8_path);

  const std::size_t fp32_bytes = io::read_file_bytes(fp32_path).size();
  const std::size_t int8_bytes = io::read_file_bytes(int8_path).size();

  // 4) Cargar InferenceEngine FP32 e INT8 directamente desde disco
  auto eng_fp32 = infer::InferenceEngine::from_file(fp32_path);
  auto eng_int8 = infer::InferenceEngine::from_file(int8_path);

  const Matrixf y_seq = trainer.predict(scaler.transform(x_te_raw));
  const Matrixf y_fp32 = eng_fp32.predict_matrix(x_te_raw);
  const Matrixf y_int8 = eng_int8.predict_matrix(x_te_raw);

  const double acc_seq = metrics::accuracy_score(y_te, y_seq);
  const double acc_fp32 = metrics::accuracy_score(y_te, y_fp32);
  const double acc_int8 = metrics::accuracy_score(y_te, y_int8);
  const float fold_diff = (y_seq - y_fp32).cwiseAbs().maxCoeff();
  const float quant_mae =
      (y_fp32 - y_int8).cwiseAbs().sum() / static_cast<float>(y_fp32.size());

  // 5) Latencia batch=1 (p50 / p95 / p99)
  std::array<float, 2> sample_in = {x_te_raw(0, 0), x_te_raw(0, 1)};
  std::array<float, 3> sample_out = {};
  volatile float sink = 0.0f;

  const auto lat_fp32 = measure_p50_p95_p99_us(
      [&](std::size_t i) {
        sample_in[0] = x_te_raw(static_cast<Eigen::Index>(i % 240U), 0);
        sample_in[1] = x_te_raw(static_cast<Eigen::Index>(i % 240U), 1);
        eng_fp32.predict(sample_in, sample_out);
        sink += sample_out[0];
      },
      5000U);

  const auto lat_int8 = measure_p50_p95_p99_us(
      [&](std::size_t i) {
        sample_in[0] = x_te_raw(static_cast<Eigen::Index>(i % 240U), 0);
        sample_in[1] = x_te_raw(static_cast<Eigen::Index>(i % 240U), 1);
        eng_int8.predict(sample_in, sample_out);
        sink += sample_out[0];
      },
      5000U);

  std::cout << std::fixed << std::setprecision(2);
  std::cout << "Plegado: " << folded.stats.original_layers << " -> "
            << folded.stats.folded_layers << " capas ("
            << folded.stats.dropouts_pruned << " Dropout podado, "
            << folded.stats.batchnorms_folded
            << " BatchNorm1d plegados, StandardScaler plegado="
            << (folded.stats.scaler_folded ? "si" : "no") << ")\n";
  std::cout << "Tamaño .myelin: FP32=" << fp32_bytes
            << " B | INT8=" << int8_bytes << " B ("
            << (static_cast<double>(fp32_bytes) /
                static_cast<double>(int8_bytes))
            << "x menor)\n";
  std::cout << "Exactitud test: Sequential=" << (acc_seq * 100.0)
            << "% | Engine FP32=" << (acc_fp32 * 100.0)
            << "% | Engine INT8=" << (acc_int8 * 100.0) << "%\n";
  std::cout << "Error numérico: max|Seq - EngFP32|=" << std::scientific
            << std::setprecision(2) << fold_diff
            << " | MAE(FP32 vs INT8)=" << quant_mae << std::fixed
            << std::setprecision(2) << '\n';
  std::cout << "Latencia batch=1 (p50/p95/p99 us): "
            << "FP32=" << lat_fp32[0] << "/" << lat_fp32[1] << "/"
            << lat_fp32[2] << " | INT8=" << lat_int8[0] << "/" << lat_int8[1]
            << "/" << lat_int8[2] << " (scratch=" << eng_int8.scratch_bytes()
            << " B)\n";

  (void)sink;
  return (acc_fp32 >= 0.90 && acc_int8 >= 0.88 && fold_diff < 1e-4f) ? 0 : 1;
}
