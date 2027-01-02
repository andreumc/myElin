// Ejemplo end-to-end de robótica/sensores (v2.2.0):
//   Sensores IMU + odometría (9 canales en escalas físicas dispares)
//   -> StandardScaler -> entrenamiento (Trainer + EarlyStopping) -> .myelin FP32
//   -> fold_model -> quantize_ptq -> .myelin INT8
//   -> InferenceEngine::from_file -> bucle de control en tiempo real (std::span).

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
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <myelin/myelin.hpp>

using myelin::Loss;
using myelin::Matrixf;
namespace data = myelin::data;
namespace infer = myelin::infer;
namespace io = myelin::io;
namespace metrics = myelin::metrics;
namespace nn = myelin::nn;
namespace optim = myelin::optim;

namespace {

constexpr std::size_t kNumChannels = 9U;
constexpr std::size_t kNumRegimes = 4U;
constexpr const char *kRegimeNames[kNumRegimes] = {"Flat", "Rough", "Slope",
                                                   "Slip"};

struct ScopedFileRemover {
  std::string path;
  bool keep = false;
  ~ScopedFileRemover() {
    if (!keep) {
      std::remove(path.c_str());
    }
  }
};

// Simulador sintético de telemetría de un rover (9 canales):
//   [0..2] acelerómetro (m/s^2)   [3..5] giroscopio (rad/s)
//   [6..7] vel. ruedas izq/der (rpm)  [8] corriente total motor (A)
std::pair<Matrixf, Matrixf> generate_rover_telemetry(std::size_t per_class,
                                                     std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> n0(0.0f, 1.0f);

  const auto total = static_cast<Eigen::Index>(per_class * kNumRegimes);
  Matrixf X(total, static_cast<Eigen::Index>(kNumChannels));
  Matrixf y = Matrixf::Zero(total, static_cast<Eigen::Index>(kNumRegimes));

  Eigen::Index row = 0;
  for (std::size_t cls = 0U; cls < kNumRegimes; ++cls) {
    for (std::size_t i = 0U; i < per_class; ++i) {
      float ax = 0.0f, ay = 0.0f, az = 9.81f;
      float gx = 0.0f, gy = 0.0f, gz = 0.0f;
      float rpm_l = 120.0f, rpm_r = 120.0f, current = 4.2f;

      if (cls == 0U) { // Flat: estable, baja vibración, consumo nominal
        ax = 0.10f * n0(rng);
        ay = 0.10f * n0(rng);
        az = 9.81f + 0.15f * n0(rng);
        gx = 0.02f * n0(rng);
        gy = 0.02f * n0(rng);
        gz = 0.03f * n0(rng);
        rpm_l = 120.0f + 5.0f * n0(rng);
        rpm_r = rpm_l + 1.5f * n0(rng);
        current = 4.0f + 0.3f * n0(rng);
      } else if (cls == 1U) { // Rough: alta vibración en IMU y sacudidas
        ax = 0.8f * n0(rng);
        ay = 0.8f * n0(rng);
        az = 9.81f + 1.8f * n0(rng);
        gx = 0.35f * n0(rng);
        gy = 0.35f * n0(rng);
        gz = 0.25f * n0(rng);
        rpm_l = 105.0f + 12.0f * n0(rng);
        rpm_r = 105.0f + 12.0f * n0(rng);
        current = 5.8f + 0.9f * n0(rng);
      } else if (cls == 2U) { // Slope: gravedad proyectada en ax, par alto
        const float pitch = 0.28f + 0.06f * n0(rng); // ~16 deg
        ax = 9.81f * std::sin(pitch) + 0.15f * n0(rng);
        ay = 0.15f * n0(rng);
        az = 9.81f * std::cos(pitch) + 0.20f * n0(rng);
        gx = 0.03f * n0(rng);
        gy = 0.05f * n0(rng);
        gz = 0.04f * n0(rng);
        rpm_l = 85.0f + 6.0f * n0(rng);
        rpm_r = rpm_l + 2.0f * n0(rng);
        current = 9.5f + 0.8f * n0(rng);
      } else { // Slip: asimetría de ruedas, baja carga de corriente y guiñada
        ax = 0.25f * n0(rng);
        ay = 0.40f * n0(rng);
        az = 9.81f + 0.35f * n0(rng);
        gx = 0.06f * n0(rng);
        gy = 0.06f * n0(rng);
        gz = 0.45f + 0.18f * n0(rng);
        rpm_l = 165.0f + 15.0f * n0(rng);
        rpm_r = 95.0f + 12.0f * n0(rng);
        current = 2.6f + 0.4f * n0(rng);
      }

      X(row, 0) = ax;
      X(row, 1) = ay;
      X(row, 2) = az;
      X(row, 3) = gx;
      X(row, 4) = gy;
      X(row, 5) = gz;
      X(row, 6) = rpm_l;
      X(row, 7) = rpm_r;
      X(row, 8) = current;
      y(row, static_cast<Eigen::Index>(cls)) = 1.0f;
      ++row;
    }
  }
  return {std::move(X), std::move(y)};
}

std::size_t argmax(std::span<const float> v) noexcept {
  std::size_t best = 0U;
  for (std::size_t i = 1U; i < v.size(); ++i) {
    if (v[i] > v[best]) {
      best = i;
    }
  }
  return best;
}

} // namespace

int main(int argc, char **argv) {
  Eigen::setNbThreads(1);
  const bool keep_artifacts =
      (argc > 1 && std::string(argv[1]) == "--keep-artifacts");

  std::cout << "=== myElin v" << myelin::kVersionString
            << " — Pipeline End-to-End de Robótica / Sensores ===\n\n";

  // 1) Datos disjuntos: train, val, calibración PTQ y test
  const auto [x_tr_raw, y_tr] = generate_rover_telemetry(160U, 101ULL);
  const auto [x_va_raw, y_va] = generate_rover_telemetry(50U, 202ULL);
  const auto [x_cal_raw, y_cal] = generate_rover_telemetry(60U, 303ULL);
  const auto [x_te_raw, y_te] = generate_rover_telemetry(80U, 404ULL);
  (void)y_cal;

  // 2) Normalización y entrenamiento compacto
  data::StandardScaler scaler;
  const Matrixf x_tr = scaler.fit_transform(x_tr_raw);
  const Matrixf x_va = scaler.transform(x_va_raw);

  nn::manual_seed(42ULL);
  nn::Sequential model;
  model.emplace<nn::Linear>(9, 32, false, nn::InitScheme::HeNormal)
      .emplace<nn::BatchNorm1d>(32)
      .emplace<nn::ReLU>()
      .emplace<nn::Dropout>(0.1f)
      .emplace<nn::Linear>(32, 24, false, nn::InitScheme::HeNormal)
      .emplace<nn::BatchNorm1d>(24)
      .emplace<nn::ReLU>()
      .emplace<nn::Linear>(24, 4, true, nn::InitScheme::XavierNormal);

  optim::AdamW opt(model.parameters(), 0.02f, 0.9f, 0.999f, 1e-8f, 1e-4f);
  optim::CosineAnnealingLR sched(opt, 80, 0.001f, 8, 0.2f);
  nn::Trainer trainer(model, opt, Loss::SoftmaxCrossEntropy, &sched);

  data::TensorDataset tr_ds(x_tr, y_tr);
  data::TensorDataset va_ds(x_va, y_va);
  nn::FitConfig cfg;
  cfg.epochs = 80;
  cfg.batch_size = 32;
  cfg.seed = 42ULL;
  cfg.patience = 15;
  cfg.restore_best_weights = true;
  cfg.verbose = false;

  const auto history = trainer.fit(tr_ds, va_ds, cfg);
  std::cout << "[1/5] Entrenamiento completado en " << history.size()
            << " épocas (mejor val_loss=" << std::fixed << std::setprecision(4)
            << history.best_val_loss << " en época " << history.best_epoch
            << ")\n";

  // 3) Exportación del paquete completo (modelo + StandardScaler) a .myelin FP32
  const std::string fp32_path = "rover_terrain_fp32.myelin";
  const std::string int8_path = "rover_terrain_int8.myelin";
  ScopedFileRemover rm_fp32{fp32_path, keep_artifacts};
  ScopedFileRemover rm_int8{int8_path, keep_artifacts};

  io::save_model(model, fp32_path, &scaler,
                 {{"task", "rover_terrain_regime"}, {"channels", "9"}});
  const auto pkg = io::load_model_package<float>(fp32_path);

  // 4) Plegado algebraico (Dropout + BatchNorm1d + StandardScaler -> Linear)
  const auto folded = infer::fold_model(pkg);
  std::cout << "[2/5] Plegado algebraico: " << folded.stats.original_layers
            << " -> " << folded.stats.folded_layers << " capas "
            << "(Scaler plegado=" << (folded.stats.scaler_folded ? "si" : "no")
            << ", BN plegados=" << folded.stats.batchnorms_folded << ")\n";

  // 5) Cuantización PTQ INT8 calibrada sobre lote separado + guardado .myelin
  infer::QuantConfig qcfg;
  qcfg.method = infer::CalibrationMethod::Percentile;
  qcfg.percentile = 99.5;
  qcfg.fuse_relu = true;
  const auto qmodel = infer::quantize_ptq(pkg, x_cal_raw, qcfg);
  infer::save_quantized_model(qmodel, int8_path);

  const std::size_t fp32_bytes = io::read_file_bytes(fp32_path).size();
  const std::size_t int8_bytes = io::read_file_bytes(int8_path).size();
  std::cout << "[3/5] Artefactos .myelin: FP32=" << fp32_bytes
            << " B | INT8=" << int8_bytes << " B (" << std::setprecision(2)
            << (static_cast<double>(fp32_bytes) /
                static_cast<double>(int8_bytes))
            << "x compresión)\n";

  // 6) Despliegue en InferenceEngine::from_file y evaluación offline
  auto eng_fp32 = infer::InferenceEngine::from_file(fp32_path);
  auto eng_int8 = infer::InferenceEngine::from_file(int8_path);

  const double acc_fp32 =
      metrics::accuracy_score(y_te, eng_fp32.predict_matrix(x_te_raw));
  const double acc_int8 =
      metrics::accuracy_score(y_te, eng_int8.predict_matrix(x_te_raw));
  std::cout << "[4/5] Exactitud sobre telemetría cruda de test: "
            << "Engine FP32=" << (acc_fp32 * 100.0)
            << "% | Engine INT8=" << (acc_int8 * 100.0) << "%\n";

  // 7) Simulación de bucle de control en tiempo real (batch=1, 0 heap allocs)
  std::array<float, kNumChannels> sensor_frame{};
  std::array<float, kNumRegimes> logits{};
  std::vector<double> lat_fp32_us;
  std::vector<double> lat_int8_us;
  constexpr std::size_t kControlTicks = 4000U;
  lat_fp32_us.reserve(kControlTicks);
  lat_int8_us.reserve(kControlTicks);

  // Warm-up
  for (std::size_t t = 0U; t < 200U; ++t) {
    eng_fp32.predict(sensor_frame, logits);
    eng_int8.predict(sensor_frame, logits);
  }

  std::size_t correct_ticks = 0U;
  for (std::size_t t = 0U; t < kControlTicks; ++t) {
    const auto idx = static_cast<Eigen::Index>(
        t % static_cast<std::size_t>(x_te_raw.rows()));
    for (std::size_t c = 0U; c < kNumChannels; ++c) {
      sensor_frame[c] = x_te_raw(idx, static_cast<Eigen::Index>(c));
    }

    const auto a0 = std::chrono::steady_clock::now();
    eng_fp32.predict(sensor_frame, logits);
    const auto a1 = std::chrono::steady_clock::now();
    lat_fp32_us.push_back(
        std::chrono::duration<double, std::micro>(a1 - a0).count());

    const auto b0 = std::chrono::steady_clock::now();
    eng_int8.predict(sensor_frame, logits);
    const auto b1 = std::chrono::steady_clock::now();
    lat_int8_us.push_back(
        std::chrono::duration<double, std::micro>(b1 - b0).count());

    Eigen::Index true_cls = 0;
    y_te.row(idx).maxCoeff(&true_cls);
    if (argmax(logits) == static_cast<std::size_t>(true_cls)) {
      ++correct_ticks;
    }
  }

  std::sort(lat_fp32_us.begin(), lat_fp32_us.end());
  std::sort(lat_int8_us.begin(), lat_int8_us.end());
  const std::size_t p50_i =
      static_cast<std::size_t>(0.50 * (kControlTicks - 1U));
  const std::size_t p99_i =
      static_cast<std::size_t>(0.99 * (kControlTicks - 1U));

  std::cout << "[5/5] Bucle de control (" << kControlTicks
            << " ticks, batch=1, scratch FP32=" << eng_fp32.scratch_bytes()
            << " B, INT8=" << eng_int8.scratch_bytes() << " B):\n";
  std::cout << "      FP32 p50/p99 = " << lat_fp32_us[p50_i] << " / "
            << lat_fp32_us[p99_i] << " us | "
            << "INT8 p50/p99 = " << lat_int8_us[p50_i] << " / "
            << lat_int8_us[p99_i] << " us\n";
  std::cout << "      Última predicción: " << kRegimeNames[argmax(logits)]
            << " | Aciertos en bucle: " << correct_ticks << "/"
            << kControlTicks << '\n';

  return (acc_fp32 >= 0.95 && acc_int8 >= 0.93) ? 0 : 1;
}
