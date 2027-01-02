#include <Eigen/Core>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/resource.h>
#endif

#include <myelin/myelin.hpp>

using myelin::Matrixf;
using myelin::NoGradGuard;
using myelin::Tensorf;
using myelin::Vectorf;
namespace infer = myelin::infer;
namespace io = myelin::io;
namespace nn = myelin::nn;

namespace {

volatile double g_sink = 0.0;

struct MemoryUsageKB {
  long current_rss_kb = -1;
  long peak_rss_kb = -1;
};

MemoryUsageKB read_memory_usage_kb() {
  MemoryUsageKB mem;
#if defined(__linux__)
  std::ifstream ifs("/proc/self/status");
  std::string line;
  while (std::getline(ifs, line)) {
    if (line.rfind("VmRSS:", 0) == 0) {
      std::istringstream iss(line.substr(6));
      iss >> mem.current_rss_kb;
    } else if (line.rfind("VmHWM:", 0) == 0) {
      std::istringstream iss(line.substr(6));
      iss >> mem.peak_rss_kb;
    }
  }
#elif defined(__APPLE__)
  struct rusage ru {};
  if (getrusage(RUSAGE_SELF, &ru) == 0) {
    mem.peak_rss_kb = static_cast<long>(ru.ru_maxrss / 1024L);
  }
#endif
  return mem;
}

struct LatencyStatsUs {
  double p50 = 0.0;
  double p95 = 0.0;
  double p99 = 0.0;
  double max = 0.0;
  double mean = 0.0;
};

LatencyStatsUs summarize_latencies(std::vector<double> samples) {
  std::sort(samples.begin(), samples.end());
  auto pct = [&](double q) -> double {
    const double idx = q * static_cast<double>(samples.size() - 1U);
    return samples[static_cast<std::size_t>(idx)];
  };
  double sum = 0.0;
  for (double v : samples) {
    sum += v;
  }
  LatencyStatsUs s;
  s.p50 = pct(0.50);
  s.p95 = pct(0.95);
  s.p99 = pct(0.99);
  s.max = samples.back();
  s.mean = sum / static_cast<double>(samples.size());
  return s;
}

template <typename Fn>
LatencyStatsUs measure_latency_us(Fn &&fn, std::size_t warmup_iters,
                                  std::size_t measured_iters) {
  for (std::size_t i = 0U; i < warmup_iters; ++i) {
    fn(i);
  }

  std::vector<double> samples_us;
  samples_us.reserve(measured_iters);
  for (std::size_t i = 0U; i < measured_iters; ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    fn(i);
    const auto t1 = std::chrono::steady_clock::now();
    samples_us.push_back(
        std::chrono::duration<double, std::micro>(t1 - t0).count());
  }
  return summarize_latencies(std::move(samples_us));
}

// MLP equivalente escrito directamente en Eigen puro (sin TensorT ni
// InferenceEngine), con pesos RowMajor (out x in), buffers ping-pong y
// .noalias()
struct RawEigenMlp {
  struct Layer {
    Matrixf weight_t;
    Vectorf bias;
    bool relu = false;
  };

  std::vector<Layer> layers;
  Vectorf buf_a;
  Vectorf buf_b;

  static RawEigenMlp from_sequential(const nn::Sequential &model) {
    RawEigenMlp raw;
    Eigen::Index max_dim = 0;
    const auto &ls = model.layers();
    for (std::size_t i = 0U; i < ls.size(); ++i) {
      if (const auto *lin = dynamic_cast<const nn::Linear *>(ls[i].get())) {
        Layer l;
        l.weight_t = lin->weight().const_view().transpose();
        l.bias = lin->has_bias()
                     ? Vectorf(lin->bias().const_view().row(0).transpose())
                     : Vectorf(Vectorf::Zero(lin->out_features()));
        if (i + 1U < ls.size() &&
            dynamic_cast<const nn::ReLU *>(ls[i + 1U].get()) != nullptr) {
          l.relu = true;
          ++i;
        }
        max_dim = std::max({max_dim, lin->in_features(), lin->out_features()});
        raw.layers.push_back(std::move(l));
      }
    }
    raw.buf_a = Vectorf::Zero(max_dim);
    raw.buf_b = Vectorf::Zero(max_dim);
    return raw;
  }

  void predict(const float *in_ptr, std::size_t in_dim, float *out_ptr,
               std::size_t out_dim) noexcept {
    const float *cur_ptr = in_ptr;
    Eigen::Index cur_dim = static_cast<Eigen::Index>(in_dim);
    bool to_a = true;

    for (std::size_t idx = 0U; idx < layers.size(); ++idx) {
      const auto &l = layers[idx];
      const bool is_last = (idx + 1U == layers.size());
      const Eigen::Index next_dim = l.weight_t.rows();
      float *dst_ptr =
          is_last ? out_ptr : (to_a ? buf_a.data() : buf_b.data());
      if (!is_last) {
        to_a = !to_a;
      }

      Eigen::Map<const Vectorf> in_map(cur_ptr, cur_dim);
      Eigen::Map<Vectorf> out_map(dst_ptr, next_dim);
      out_map.noalias() = l.weight_t * in_map;
      out_map += l.bias;
      if (l.relu) {
        out_map.array() = out_map.array().max(0.0f);
      }

      cur_ptr = dst_ptr;
      cur_dim = next_dim;
    }
    (void)out_dim;
  }
};

struct ArchSpec {
  const char *label;
  Eigen::Index d0;
  Eigen::Index d1;
  Eigen::Index d2;
  Eigen::Index d3;
  std::size_t warmup;
  std::size_t iters;
};

void print_row(const char *backend, const LatencyStatsUs &st, double size_kb,
               double mae_vs_fp32) {
  std::cout << "  " << std::left << std::setw(28) << backend << std::right
            << std::fixed << std::setprecision(2) << std::setw(8) << st.p50
            << std::setw(9) << st.p95 << std::setw(9) << st.p99 << std::setw(10)
            << st.max << std::setw(10) << size_kb;
  if (mae_vs_fp32 >= 0.0) {
    std::cout << std::setw(12) << std::setprecision(5) << mae_vs_fp32;
  } else {
    std::cout << std::setw(12) << "-";
  }
  std::cout << '\n';
}

void run_arch_benchmark(const ArchSpec &spec) {
  nn::manual_seed(2026ULL);
  nn::Sequential model;
  model.emplace<nn::Linear>(spec.d0, spec.d1, true, nn::InitScheme::HeNormal)
      .emplace<nn::ReLU>()
      .emplace<nn::Linear>(spec.d1, spec.d2, true, nn::InitScheme::HeNormal)
      .emplace<nn::ReLU>()
      .emplace<nn::Linear>(spec.d2, spec.d3, true,
                           nn::InitScheme::XavierNormal);

  // Calibración y lote de entradas deterministas para evitar patrones constantes
  std::mt19937_64 rng(777ULL);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  Matrixf x_cal(128, spec.d0);
  for (Eigen::Index r = 0; r < x_cal.rows(); ++r) {
    for (Eigen::Index c = 0; c < spec.d0; ++c) {
      x_cal(r, c) = dist(rng);
    }
  }

  constexpr std::size_t kPoolSize = 64U;
  std::vector<std::vector<float>> input_pool(
      kPoolSize, std::vector<float>(static_cast<std::size_t>(spec.d0)));
  Matrixf x_eval(static_cast<Eigen::Index>(kPoolSize), spec.d0);
  for (std::size_t k = 0U; k < kPoolSize; ++k) {
    for (Eigen::Index c = 0; c < spec.d0; ++c) {
      const float v = dist(rng);
      input_pool[k][static_cast<std::size_t>(c)] = v;
      x_eval(static_cast<Eigen::Index>(k), c) = v;
    }
  }

  auto raw_eigen = RawEigenMlp::from_sequential(model);
  auto eng_fp32 = infer::InferenceEngine::from_sequential(model);
  auto qm = infer::quantize_ptq(model, x_cal);
  auto eng_int8 = infer::InferenceEngine::from_quantized(qm);

  const double fp32_kb =
      static_cast<double>(io::serialize_model<float>(model).size()) / 1024.0;
  const double int8_kb =
      static_cast<double>(infer::serialize_quantized_model(qm).size()) / 1024.0;

  const Matrixf y_fp32 = eng_fp32.predict_matrix(x_eval);
  const Matrixf y_int8 = eng_int8.predict_matrix(x_eval);
  const double int8_mae =
      static_cast<double>((y_fp32 - y_int8).cwiseAbs().sum()) /
      static_cast<double>(y_fp32.size());

  std::vector<float> out_buf(static_cast<std::size_t>(spec.d3), 0.0f);

  // 1) Eigen puro (FP32)
  const auto st_raw = measure_latency_us(
      [&](std::size_t i) {
        const auto &inp = input_pool[i % kPoolSize];
        raw_eigen.predict(inp.data(), inp.size(), out_buf.data(),
                          out_buf.size());
        g_sink += static_cast<double>(out_buf[0]);
      },
      spec.warmup, spec.iters);

  // 2) myElin InferenceEngine (FP32)
  const auto st_fp32 = measure_latency_us(
      [&](std::size_t i) {
        const auto &inp = input_pool[i % kPoolSize];
        eng_fp32.predict(inp, out_buf);
        g_sink += static_cast<double>(out_buf[0]);
      },
      spec.warmup, spec.iters);

  // 3) myElin InferenceEngine (INT8 portable C++20)
  const auto st_int8 = measure_latency_us(
      [&](std::size_t i) {
        const auto &inp = input_pool[i % kPoolSize];
        eng_int8.predict(inp, out_buf);
        g_sink += static_cast<double>(out_buf[0]);
      },
      spec.warmup, spec.iters);

  // 4) myElin Sequential::eval() + NoGradGuard (referencia de autograd)
  nn::EvalGuard eval_guard(model);
  NoGradGuard no_grad;
  std::vector<Tensorf> tensor_pool;
  tensor_pool.reserve(kPoolSize);
  for (std::size_t k = 0U; k < kPoolSize; ++k) {
    Matrixf row = x_eval.row(static_cast<Eigen::Index>(k));
    tensor_pool.push_back(Tensorf::from_matrix(std::move(row), false));
  }
  const auto st_seq = measure_latency_us(
      [&](std::size_t i) {
        const Tensorf out = model(tensor_pool[i % kPoolSize]);
        g_sink += static_cast<double>(out(0, 0));
      },
      spec.warmup / 2U, spec.iters / 2U);

  std::cout << "\n=== " << spec.label << " (" << spec.d0 << " -> " << spec.d1
            << " -> " << spec.d2 << " -> " << spec.d3
            << ") | batch=1 | iters=" << spec.iters << " ===\n";
  std::cout << "  " << std::left << std::setw(28) << "Backend" << std::right
            << std::setw(8) << "p50(us)" << std::setw(9) << "p95(us)"
            << std::setw(9) << "p99(us)" << std::setw(10) << "max(us)"
            << std::setw(10) << ".myelinKB" << std::setw(12) << "MAE_vs_F32\n";
  std::cout << "  " << std::string(86, '-') << '\n';

  print_row("Eigen puro (FP32)", st_raw, fp32_kb, 0.0);
  print_row("myElin Engine (FP32)", st_fp32, fp32_kb, 0.0);
  print_row("myElin Engine (INT8)", st_int8, int8_kb, int8_mae);
  print_row("myElin Sequential (NoGrad)", st_seq, fp32_kb, 0.0);
}

} // namespace

int main() {
  Eigen::setNbThreads(1);

  std::cout << "myElin v" << myelin::kVersionString
            << " — Benchmark de inferencia CPU (batch=1, 1 hilo)\n";

  const ArchSpec specs[] = {
      {"MLP Control (Tiny)", 16, 64, 64, 4, 2000U, 20000U},
      {"MLP Sensores (Compact)", 32, 128, 128, 8, 1000U, 10000U},
      {"MLP Denso (Medium)", 128, 256, 256, 16, 500U, 5000U},
  };

  for (const auto &spec : specs) {
    run_arch_benchmark(spec);
  }

  const MemoryUsageKB mem = read_memory_usage_kb();
  std::cout << "\nMemoria del proceso C++ (RSS actual / pico VmHWM): "
            << std::fixed << std::setprecision(2)
            << (static_cast<double>(mem.current_rss_kb) / 1024.0) << " MB / "
            << (static_cast<double>(mem.peak_rss_kb) / 1024.0) << " MB\n";
  std::cout << "Checksum anti-DCE: " << std::setprecision(3) << g_sink << '\n';
  return 0;
}
