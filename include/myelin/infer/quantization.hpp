#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include <myelin/core/types.hpp>
#include <myelin/data/preprocessing.hpp>
#include <myelin/infer/folding.hpp>
#include <myelin/io/myelin_format.hpp>
#include <myelin/io/serializer.hpp>
#include <myelin/nn/activations.hpp>
#include <myelin/nn/containers.hpp>
#include <myelin/nn/linear.hpp>
#include <myelin/nn/norm.hpp>

namespace myelin::infer {

inline constexpr std::uint16_t kQuantFormatVersion = 1U;
inline constexpr std::uint8_t kQuantSchemeSymPerChannel = 1U;
inline constexpr std::uint8_t kQuantRoundingRNE = 1U;

enum class CalibrationMethod : std::uint8_t {
  MinMax = 1U,
  Percentile = 2U
};

struct QuantConfig {
  CalibrationMethod method = CalibrationMethod::MinMax;
  double percentile = 99.9; // Solo usado con Percentile; rango (0, 100]
  bool fuse_relu = true;    // Fusionar Linear -> ReLU en el clamp int32
  // En PTQ per-tensor int8, mantener StandardScaler como etapa afín FP32 evita
  // colapsar el rango dinámico cuando las entradas tienen escalas físicas muy
  // dispares. Activar solo si todas las características ya comparten escala.
  bool fold_input_scaler = false;
};

// Redondeo determinista round-to-nearest-even (independiente del estado FPU).
// Precondición: x finito y dentro del rango seguro de int64_t.
inline std::int64_t round_nearest_even_i64(double x) noexcept {
  const double f = std::floor(x);
  const double diff = x - f;
  if (diff > 0.5) {
    return static_cast<std::int64_t>(f) + 1LL;
  }
  if (diff < 0.5) {
    return static_cast<std::int64_t>(f);
  }
  const auto fi = static_cast<std::int64_t>(f);
  return ((fi & 1LL) != 0LL) ? (fi + 1LL) : fi;
}

inline std::int8_t quantize_symmetric_i8(float value,
                                         float inv_scale) noexcept {
  if (inv_scale <= 0.0f) {
    return std::int8_t{0};
  }
  const double scaled = std::clamp(
      static_cast<double>(value) * static_cast<double>(inv_scale), -127.0,
      127.0);
  return static_cast<std::int8_t>(round_nearest_even_i64(scaled));
}

// --- Estructuras de inferencia cuantizada (desacopladas de TensorT) ---

struct QuantizedLinearLayer {
  std::size_t in_features = 0U;
  std::size_t out_features = 0U;
  float act_scale = 0.0f;
  float inv_act_scale = 0.0f;
  bool fuse_relu = false;
  bool has_bias_fallback = false;

  // Pesos int8 en layout RowMajor (out_features x in_features) para producto
  // escalar contiguo por canal de salida.
  std::vector<std::int8_t> q_weights;
  std::vector<float> weight_scales;    // tamaño out_features (>= 0)
  std::vector<float> effective_scales; // act_scale * weight_scales[j]
  std::vector<std::int32_t> q_bias;    // tamaño out_features
  std::vector<float> bias_fallback;    // vacío si !has_bias_fallback

  void forward_sample(std::span<const float> input,
                      std::span<std::int8_t> q_in_scratch,
                      std::span<float> output) const noexcept {
    if (inv_act_scale > 0.0f) {
      for (std::size_t i = 0U; i < in_features; ++i) {
        q_in_scratch[i] = quantize_symmetric_i8(input[i], inv_act_scale);
      }
    } else {
      std::fill_n(q_in_scratch.data(), in_features, std::int8_t{0});
    }

    for (std::size_t j = 0U; j < out_features; ++j) {
      const float eff_s = effective_scales[j];
      if (eff_s <= 0.0f) {
        float val = has_bias_fallback ? bias_fallback[j] : 0.0f;
        if (fuse_relu && val < 0.0f) {
          val = 0.0f;
        }
        output[j] = val;
        continue;
      }

      const std::int8_t *w_row = q_weights.data() + j * in_features;
      std::int32_t acc = q_bias[j];
      for (std::size_t i = 0U; i < in_features; ++i) {
        acc += static_cast<std::int32_t>(q_in_scratch[i]) *
               static_cast<std::int32_t>(w_row[i]);
      }

      if (!has_bias_fallback || bias_fallback[j] == 0.0f) {
        if (fuse_relu && acc < 0) {
          acc = 0;
        }
        output[j] = static_cast<float>(acc) * eff_s;
      } else {
        float val = static_cast<float>(acc) * eff_s + bias_fallback[j];
        if (fuse_relu && val < 0.0f) {
          val = 0.0f;
        }
        output[j] = val;
      }
    }
  }
};

struct AffineStage {
  std::vector<float> scale;
  std::vector<float> shift;

  void forward_sample(std::span<const float> input,
                      std::span<float> output) const noexcept {
    const std::size_t n = scale.size();
    for (std::size_t i = 0U; i < n; ++i) {
      output[i] = input[i] * scale[i] + shift[i];
    }
  }
};

// Conserva los parámetros originales de BatchNorm1d (para .myelin) junto a su
// forma afín precomputada (para inferencia plana FP32).
struct BatchNormEvalStage {
  std::size_t num_features = 0U;
  float eps = 1e-5f;
  float momentum = 0.1f;
  bool affine = true;
  std::vector<float> weight;
  std::vector<float> bias;
  std::vector<float> running_mean;
  std::vector<float> running_var;
  AffineStage precomputed;
};

struct ReLUStage {};

struct LeakyReLUStage {
  float alpha = 0.01f;
};

struct SigmoidStage {};
struct TanhStage {};
struct SoftmaxStage {};

struct LayerNormStage {
  std::size_t num_features = 0U;
  float eps = 1e-5f;
  bool affine = true;
  std::vector<float> weight;
  std::vector<float> bias;

  void forward_sample(std::span<const float> input,
                      std::span<float> output) const noexcept {
    const std::size_t n = num_features;
    double mean = 0.0;
    for (std::size_t i = 0U; i < n; ++i) {
      mean += static_cast<double>(input[i]);
    }
    mean /= static_cast<double>(n);

    double var = 0.0;
    for (std::size_t i = 0U; i < n; ++i) {
      const double diff = static_cast<double>(input[i]) - mean;
      var += diff * diff;
    }
    var /= static_cast<double>(n);

    const double inv_std = 1.0 / std::sqrt(var + static_cast<double>(eps));
    for (std::size_t i = 0U; i < n; ++i) {
      const double norm = (static_cast<double>(input[i]) - mean) * inv_std;
      if (affine) {
        output[i] = static_cast<float>(norm * static_cast<double>(weight[i]) +
                                       static_cast<double>(bias[i]));
      } else {
        output[i] = static_cast<float>(norm);
      }
    }
  }
};

using QuantizedStage =
    std::variant<QuantizedLinearLayer, BatchNormEvalStage, ReLUStage,
                 LeakyReLUStage, SigmoidStage, TanhStage, SoftmaxStage,
                 LayerNormStage>;

struct QuantizedModel {
  std::size_t in_features = 0U;
  std::size_t out_features = 0U;
  std::size_t max_activation_dim = 0U;
  std::size_t max_quant_input_dim = 0U;

  std::optional<data::StandardScalerf> input_scaler;
  std::optional<AffineStage> input_affine;
  std::vector<QuantizedStage> stages;
  std::vector<std::pair<std::string, std::string>> metadata;

  std::size_t num_stages() const noexcept { return stages.size(); }

  std::size_t num_quantized_linear() const noexcept {
    std::size_t count = 0U;
    for (const auto &st : stages) {
      if (std::holds_alternative<QuantizedLinearLayer>(st)) {
        ++count;
      }
    }
    return count;
  }

  // Inferencia de 1 muestra sobre buffers externos preasignados (sin reservas)
  void predict_sample(std::span<const float> input, std::span<float> output,
                      std::span<float> ping, std::span<float> pong,
                      std::span<std::int8_t> q_scratch) const {
    if (stages.empty()) {
      throw std::logic_error(
          "infer::QuantizedModel::predict_sample: modelo cuantizado vacío.");
    }
    if (input.size() != in_features || output.size() != out_features) {
      throw std::invalid_argument(
          "infer::QuantizedModel::predict_sample: dimensiones de entrada/salida "
          "incompatibles.");
    }
    if (ping.size() < max_activation_dim || pong.size() < max_activation_dim ||
        q_scratch.size() < max_quant_input_dim) {
      throw std::invalid_argument(
          "infer::QuantizedModel::predict_sample: buffers de trabajo "
          "insuficientes.");
    }

    std::size_t cur_dim = in_features;
    std::span<const float> cur_in = input;
    bool next_to_ping = true;

    auto next_buf = [&]() -> std::span<float> {
      auto dst = next_to_ping ? ping : pong;
      next_to_ping = !next_to_ping;
      return dst;
    };

    if (input_affine.has_value()) {
      auto dst = next_buf();
      input_affine->forward_sample(cur_in, dst.subspan(0U, cur_dim));
      cur_in = dst.subspan(0U, cur_dim);
    }

    for (std::size_t s = 0U; s < stages.size(); ++s) {
      const bool is_last = (s + 1U == stages.size());
      const auto &stage = stages[s];

      if (const auto *qlin = std::get_if<QuantizedLinearLayer>(&stage)) {
        auto dst = is_last ? output : next_buf().subspan(0U, qlin->out_features);
        qlin->forward_sample(cur_in, q_scratch.subspan(0U, qlin->in_features),
                             dst);
        cur_dim = qlin->out_features;
        cur_in = dst;
      } else if (const auto *bn = std::get_if<BatchNormEvalStage>(&stage)) {
        auto dst = is_last ? output : next_buf().subspan(0U, cur_dim);
        bn->precomputed.forward_sample(cur_in, dst);
        cur_in = dst;
      } else if (std::holds_alternative<ReLUStage>(stage)) {
        auto dst = is_last ? output : next_buf().subspan(0U, cur_dim);
        for (std::size_t i = 0U; i < cur_dim; ++i) {
          dst[i] = (cur_in[i] > 0.0f) ? cur_in[i] : 0.0f;
        }
        cur_in = dst;
      } else if (const auto *lrelu = std::get_if<LeakyReLUStage>(&stage)) {
        auto dst = is_last ? output : next_buf().subspan(0U, cur_dim);
        const float a = lrelu->alpha;
        for (std::size_t i = 0U; i < cur_dim; ++i) {
          dst[i] = (cur_in[i] >= 0.0f) ? cur_in[i] : (a * cur_in[i]);
        }
        cur_in = dst;
      } else if (std::holds_alternative<SigmoidStage>(stage)) {
        auto dst = is_last ? output : next_buf().subspan(0U, cur_dim);
        for (std::size_t i = 0U; i < cur_dim; ++i) {
          const float x = cur_in[i];
          if (x >= 0.0f) {
            dst[i] = 1.0f / (1.0f + std::exp(-x));
          } else {
            const float ex = std::exp(x);
            dst[i] = ex / (1.0f + ex);
          }
        }
        cur_in = dst;
      } else if (std::holds_alternative<TanhStage>(stage)) {
        auto dst = is_last ? output : next_buf().subspan(0U, cur_dim);
        for (std::size_t i = 0U; i < cur_dim; ++i) {
          dst[i] = std::tanh(cur_in[i]);
        }
        cur_in = dst;
      } else if (std::holds_alternative<SoftmaxStage>(stage)) {
        auto dst = is_last ? output : next_buf().subspan(0U, cur_dim);
        float max_v = cur_in[0];
        for (std::size_t i = 1U; i < cur_dim; ++i) {
          if (cur_in[i] > max_v) {
            max_v = cur_in[i];
          }
        }
        double sum_e = 0.0;
        for (std::size_t i = 0U; i < cur_dim; ++i) {
          const float e = std::exp(cur_in[i] - max_v);
          dst[i] = e;
          sum_e += static_cast<double>(e);
        }
        const float inv_sum = static_cast<float>(1.0 / sum_e);
        for (std::size_t i = 0U; i < cur_dim; ++i) {
          dst[i] *= inv_sum;
        }
        cur_in = dst;
      } else if (const auto *ln = std::get_if<LayerNormStage>(&stage)) {
        auto dst = is_last ? output : next_buf().subspan(0U, cur_dim);
        ln->forward_sample(cur_in, dst);
        cur_in = dst;
      }
    }
  }

  Matrixf predict(const Eigen::Ref<const Matrixf> &inputs) const {
    if (stages.empty()) {
      throw std::logic_error(
          "infer::QuantizedModel::predict: modelo cuantizado vacío.");
    }
    if (inputs.cols() != static_cast<Eigen::Index>(in_features)) {
      throw std::invalid_argument(
          "infer::QuantizedModel::predict: número de columnas incompatible.");
    }
    Matrixf out(inputs.rows(), static_cast<Eigen::Index>(out_features));
    if (inputs.rows() == 0) {
      return out;
    }

    std::vector<float> ping(max_activation_dim, 0.0f);
    std::vector<float> pong(max_activation_dim, 0.0f);
    std::vector<std::int8_t> q_scratch(max_quant_input_dim, std::int8_t{0});
    std::vector<float> row_in(in_features, 0.0f);

    for (Eigen::Index r = 0; r < inputs.rows(); ++r) {
      for (std::size_t c = 0U; c < in_features; ++c) {
        row_in[c] = inputs(r, static_cast<Eigen::Index>(c));
      }
      std::span<float> out_row(
          out.data() + static_cast<std::size_t>(r) * out_features,
          out_features);
      predict_sample(row_in, out_row, ping, pong, q_scratch);
    }
    return out;
  }
};

namespace quant_detail {

// Máximo in_features garantizado sin overflow en acumulador int32 con int8 [-127, 127]
inline constexpr std::size_t kMaxSafeInt32DotFeatures =
    static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) / 16129U;

inline double max_safe_quant_bias(std::size_t in_features) noexcept {
  // Máximo valor absoluto del producto escalar int8*int8: 127*127 * in_features
  const double dot_bound = 16129.0 * static_cast<double>(in_features);
  const double int32_max =
      static_cast<double>(std::numeric_limits<std::int32_t>::max());
  const double margin = int32_max - dot_bound - 1.0;
  return (margin > 0.0) ? margin : 0.0;
}

inline bool all_finite(std::span<const float> values) noexcept {
  for (float v : values) {
    if (!std::isfinite(v)) {
      return false;
    }
  }
  return true;
}

inline float compute_abs_threshold(const Matrixf &mat, const QuantConfig &cfg) {
  const auto n = static_cast<std::size_t>(mat.size());
  if (n == 0U) {
    return 0.0f;
  }

  if (cfg.method == CalibrationMethod::MinMax) {
    return mat.cwiseAbs().maxCoeff();
  }

  if (!(cfg.percentile > 0.0 && cfg.percentile <= 100.0) ||
      !std::isfinite(cfg.percentile)) {
    throw std::invalid_argument(
        "infer::quantize_ptq: percentile debe estar en (0, 100].");
  }

  std::vector<float> abs_vals(n);
  const float *ptr = mat.data();
  for (std::size_t i = 0U; i < n; ++i) {
    abs_vals[i] = std::abs(ptr[i]);
  }

  const double pos =
      (cfg.percentile / 100.0) * static_cast<double>(abs_vals.size() - 1U);
  const auto lo = static_cast<std::size_t>(std::floor(pos));
  const auto hi = static_cast<std::size_t>(std::ceil(pos));

  std::nth_element(abs_vals.begin(),
                   abs_vals.begin() + static_cast<std::ptrdiff_t>(lo),
                   abs_vals.end());
  const float v_lo = abs_vals[lo];
  if (lo == hi) {
    return v_lo;
  }
  const float v_hi =
      *std::min_element(abs_vals.begin() + static_cast<std::ptrdiff_t>(lo + 1U),
                        abs_vals.end());
  const double frac = pos - static_cast<double>(lo);
  return static_cast<float>(static_cast<double>(v_lo) * (1.0 - frac) +
                            static_cast<double>(v_hi) * frac);
}

inline BatchNormEvalStage
make_bn_eval_stage(std::size_t n_feat, float eps, float momentum, bool affine,
                   std::vector<float> weight, std::vector<float> bias,
                   std::vector<float> running_mean,
                   std::vector<float> running_var) {
  if (!std::isfinite(eps) || eps <= 0.0f) {
    throw std::runtime_error(
        "infer::BatchNormEvalStage: eps debe ser finito y > 0.");
  }
  if (!all_finite(running_mean) || !all_finite(running_var)) {
    throw std::runtime_error(
        "infer::BatchNormEvalStage: running_mean/running_var contienen NaN o "
        "Inf.");
  }
  if (affine && (!all_finite(weight) || !all_finite(bias))) {
    throw std::runtime_error(
        "infer::BatchNormEvalStage: weight/bias contienen NaN o Inf.");
  }

  BatchNormEvalStage st;
  st.num_features = n_feat;
  st.eps = eps;
  st.momentum = momentum;
  st.affine = affine;
  st.weight = std::move(weight);
  st.bias = std::move(bias);
  st.running_mean = std::move(running_mean);
  st.running_var = std::move(running_var);
  st.precomputed.scale.resize(n_feat);
  st.precomputed.shift.resize(n_feat);

  for (std::size_t c = 0U; c < n_feat; ++c) {
    const double denom =
        static_cast<double>(st.running_var[c]) + static_cast<double>(st.eps);
    if (denom <= 0.0) {
      throw std::runtime_error(
          "infer::BatchNormEvalStage: running_var + eps debe ser > 0.");
    }
    const double inv_std = 1.0 / std::sqrt(denom);
    const double sc =
        st.affine ? (static_cast<double>(st.weight[c]) * inv_std) : inv_std;
    const double sh =
        (st.affine ? static_cast<double>(st.bias[c]) : 0.0) -
        static_cast<double>(st.running_mean[c]) * sc;
    st.precomputed.scale[c] = static_cast<float>(sc);
    st.precomputed.shift[c] = static_cast<float>(sh);
  }
  return st;
}

inline io::TensorRecord pack_i8_matrix(std::string name, std::size_t rows,
                                       std::size_t cols,
                                       std::span<const std::int8_t> values) {
  io::TensorRecord rec;
  rec.name = std::move(name);
  rec.dtype = io::DType::Int8;
  rec.shape = {static_cast<std::uint64_t>(rows),
               static_cast<std::uint64_t>(cols)};
  rec.raw_data.resize(values.size());
  for (std::size_t i = 0U; i < values.size(); ++i) {
    rec.raw_data[i] = std::bit_cast<std::uint8_t>(values[i]);
  }
  return rec;
}

inline std::vector<std::int8_t>
unpack_i8_matrix(const io::TensorRecord &rec, std::size_t expected_rows,
                 std::size_t expected_cols) {
  if (rec.dtype != io::DType::Int8 || rec.shape.size() != 2U ||
      rec.shape[0] != static_cast<std::uint64_t>(expected_rows) ||
      rec.shape[1] != static_cast<std::uint64_t>(expected_cols)) {
    throw std::runtime_error(
        "infer::deserialize_quantized_model: dtype/shape inválido en tensor "
        "int8 '" +
        rec.name + "'.");
  }
  std::vector<std::int8_t> out(rec.raw_data.size());
  for (std::size_t i = 0U; i < rec.raw_data.size(); ++i) {
    const auto v = std::bit_cast<std::int8_t>(rec.raw_data[i]);
    if (v < std::int8_t{-127}) {
      throw std::runtime_error(
          "infer::deserialize_quantized_model: peso int8 fuera del rango "
          "simétrico [-127, 127] en '" +
          rec.name + "'.");
    }
    out[i] = v;
  }
  return out;
}

inline io::TensorRecord pack_i32_row(std::string name,
                                     std::span<const std::int32_t> values) {
  io::TensorRecord rec;
  rec.name = std::move(name);
  rec.dtype = io::DType::Int32;
  rec.shape = {1ULL, static_cast<std::uint64_t>(values.size())};
  io::ByteWriter w;
  w.reserve(values.size() * sizeof(std::int32_t));
  for (std::int32_t v : values) {
    w.write_u32(std::bit_cast<std::uint32_t>(v));
  }
  rec.raw_data = w.take_bytes();
  return rec;
}

inline std::vector<std::int32_t>
unpack_i32_row(const io::TensorRecord &rec, std::size_t expected_cols) {
  if (rec.dtype != io::DType::Int32 || rec.shape.size() != 2U ||
      rec.shape[0] != 1ULL ||
      rec.shape[1] != static_cast<std::uint64_t>(expected_cols)) {
    throw std::runtime_error(
        "infer::deserialize_quantized_model: dtype/shape inválido en tensor "
        "int32 '" +
        rec.name + "'.");
  }
  io::ByteReader r(rec.raw_data);
  std::vector<std::int32_t> out(expected_cols);
  for (std::size_t i = 0U; i < expected_cols; ++i) {
    out[i] = std::bit_cast<std::int32_t>(r.read_u32());
  }
  if (!r.eof()) {
    throw std::runtime_error(
        "infer::deserialize_quantized_model: bytes sobrantes en '" + rec.name +
        "'.");
  }
  return out;
}

inline io::TensorRecord pack_f32_row(std::string name,
                                     std::span<const float> values) {
  io::TensorRecord rec;
  rec.name = std::move(name);
  rec.dtype = io::DType::Float32;
  rec.shape = {1ULL, static_cast<std::uint64_t>(values.size())};
  io::ByteWriter w;
  w.reserve(values.size() * sizeof(float));
  for (float v : values) {
    w.write_f32(v);
  }
  rec.raw_data = w.take_bytes();
  return rec;
}

inline std::vector<float> unpack_f32_row(const io::TensorRecord &rec,
                                         std::size_t expected_cols) {
  if (rec.dtype != io::DType::Float32 || rec.shape.size() != 2U ||
      rec.shape[0] != 1ULL ||
      rec.shape[1] != static_cast<std::uint64_t>(expected_cols)) {
    throw std::runtime_error(
        "infer::deserialize_quantized_model: dtype/shape inválido en tensor "
        "float32 '" +
        rec.name + "'.");
  }
  io::ByteReader r(rec.raw_data);
  std::vector<float> out(expected_cols);
  for (std::size_t i = 0U; i < expected_cols; ++i) {
    out[i] = r.read_f32();
  }
  if (!r.eof()) {
    throw std::runtime_error(
        "infer::deserialize_quantized_model: bytes sobrantes en '" + rec.name +
        "'.");
  }
  return out;
}

struct QuantParamEntry {
  std::uint32_t layer_index = 0U;
  bool fuse_relu = false;
  bool has_bias_fallback = false;
  float act_scale = 0.0f;
};

inline std::vector<std::uint8_t>
encode_quant_params_section(const std::vector<QuantParamEntry> &entries) {
  io::ByteWriter w;
  w.write_u16(kQuantFormatVersion);
  w.write_u8(kQuantSchemeSymPerChannel);
  w.write_u8(kQuantRoundingRNE);
  w.write_u32(static_cast<std::uint32_t>(entries.size()));
  for (const auto &e : entries) {
    w.write_u32(e.layer_index);
    w.write_u8(e.fuse_relu ? 1U : 0U);
    w.write_u8(e.has_bias_fallback ? 1U : 0U);
    w.write_f32(e.act_scale);
  }
  return w.take_bytes();
}

inline std::unordered_map<std::uint32_t, QuantParamEntry>
decode_quant_params_section(std::span<const std::uint8_t> payload) {
  io::ByteReader r(payload);
  const std::uint16_t ver = r.read_u16();
  if (ver != kQuantFormatVersion) {
    throw std::runtime_error(
        "infer::deserialize_quantized_model: versión de QuantParams no "
        "soportada.");
  }
  const std::uint8_t scheme = r.read_u8();
  const std::uint8_t rounding = r.read_u8();
  if (scheme != kQuantSchemeSymPerChannel || rounding != kQuantRoundingRNE) {
    throw std::runtime_error(
        "infer::deserialize_quantized_model: esquema o redondeo de QuantParams "
        "no soportado.");
  }
  const std::uint32_t count = r.read_u32();
  // Cada entrada ocupa u32(4) + u8(1) + u8(1) + f32(4) = 10 bytes
  std::uint64_t need_bytes = 0ULL;
  if (!io::checked_mul_u64(count, 10ULL, need_bytes) ||
      need_bytes != static_cast<std::uint64_t>(r.remaining())) {
    throw std::runtime_error(
        "infer::deserialize_quantized_model: tamaño de sección QuantParams "
        "inconsistente.");
  }

  std::unordered_map<std::uint32_t, QuantParamEntry> map;
  map.reserve(count);
  for (std::uint32_t i = 0U; i < count; ++i) {
    QuantParamEntry e;
    e.layer_index = r.read_u32();
    const std::uint8_t fr = r.read_u8();
    const std::uint8_t bf = r.read_u8();
    e.act_scale = r.read_f32();
    if ((fr != 0U && fr != 1U) || (bf != 0U && bf != 1U) ||
        !std::isfinite(e.act_scale) || e.act_scale < 0.0f) {
      throw std::runtime_error(
          "infer::deserialize_quantized_model: parámetros inválidos en "
          "QuantParams.");
    }
    e.fuse_relu = (fr == 1U);
    e.has_bias_fallback = (bf == 1U);
    if (!map.emplace(e.layer_index, e).second) {
      throw std::runtime_error(
          "infer::deserialize_quantized_model: layer_index duplicado en "
          "QuantParams.");
    }
  }
  return map;
}

} // namespace quant_detail

// --- Calibración y cuantización PTQ int8 -> int32 ---

template <FloatingScalar Scalar>
QuantizedModel quantize_ptq(
    const nn::SequentialT<Scalar> &model,
    const std::type_identity_t<Eigen::Ref<const MatrixT<Scalar>>>
        &calibration_inputs,
    const QuantConfig &cfg = {},
    const data::StandardScalerT<Scalar> *scaler = nullptr,
    const std::vector<std::pair<std::string, std::string>> &metadata = {}) {
  if (calibration_inputs.rows() == 0 || calibration_inputs.cols() == 0) {
    throw std::invalid_argument(
        "infer::quantize_ptq: calibration_inputs no puede estar vacío.");
  }
  if (!calibration_inputs.allFinite()) {
    throw std::invalid_argument(
        "infer::quantize_ptq: calibration_inputs contiene NaN o Inf.");
  }
  if (cfg.method == CalibrationMethod::Percentile &&
      (!(cfg.percentile > 0.0 && cfg.percentile <= 100.0) ||
       !std::isfinite(cfg.percentile))) {
    throw std::invalid_argument(
        "infer::quantize_ptq: percentile debe estar en (0, 100].");
  }

  // 1) Plegado algebraico previo (Dropout -> BatchNorm1d; StandardScaler solo
  //    si cfg.fold_input_scaler=true, para no degradar el rango dinámico int8)
  if (scaler != nullptr && !scaler->is_fitted()) {
    throw std::invalid_argument(
        "infer::quantize_ptq: StandardScaler debe estar ajustado (fit).");
  }
  const data::StandardScalerT<Scalar> *scaler_for_fold =
      cfg.fold_input_scaler ? scaler : nullptr;
  const auto folded = fold_model<Scalar>(model, scaler_for_fold, metadata);

  QuantizedModel qmodel;
  qmodel.metadata = folded.package.metadata;
  qmodel.in_features = static_cast<std::size_t>(calibration_inputs.cols());
  qmodel.max_activation_dim = qmodel.in_features;

  Matrixf cur_act = calibration_inputs.template cast<float>();

  const data::StandardScalerT<Scalar> *active_scaler = nullptr;
  if (!cfg.fold_input_scaler && scaler != nullptr) {
    active_scaler = scaler;
  } else if (folded.package.scaler.has_value()) {
    active_scaler = &(*folded.package.scaler);
  }

  if (active_scaler != nullptr) {
    const auto &sc = *active_scaler;
    if (sc.num_features() != cur_act.cols()) {
      throw std::invalid_argument(
          "infer::quantize_ptq: columnas de calibration_inputs incompatibles "
          "con StandardScaler.");
    }
    qmodel.input_scaler.emplace(data::StandardScalerf::from_stats(
        sc.mean().template cast<float>(), sc.std_dev().template cast<float>(),
        static_cast<float>(sc.eps())));
    const auto aff_f = extract_scaler_affine(*qmodel.input_scaler);
    AffineStage stage_aff;
    stage_aff.scale.assign(aff_f.scale.data(),
                           aff_f.scale.data() + aff_f.scale.cols());
    stage_aff.shift.assign(aff_f.shift.data(),
                           aff_f.shift.data() + aff_f.shift.cols());
    cur_act = aff_f.apply(cur_act);
    qmodel.input_affine.emplace(std::move(stage_aff));
  }

  // 2) Calibración capa a capa en FP32 + cuantización de cada Linear
  const auto &layers = folded.package.model.layers();
  for (std::size_t idx = 0U; idx < layers.size(); ++idx) {
    const auto *raw = layers[idx].get();

    if (const auto *lin = dynamic_cast<const nn::LinearT<Scalar> *>(raw)) {
      if (cur_act.cols() != lin->in_features()) {
        throw std::invalid_argument(
            "infer::quantize_ptq: dimensión de entrada incompatible en capa "
            "Linear " +
            std::to_string(idx) + ".");
      }

      const auto in_f = static_cast<std::size_t>(lin->in_features());
      const auto out_f = static_cast<std::size_t>(lin->out_features());
      if (in_f > quant_detail::kMaxSafeInt32DotFeatures) {
        throw std::invalid_argument(
            "infer::quantize_ptq: in_features excede el límite seguro sin "
            "overflow del acumulador int32.");
      }

      const bool fuse_next_relu =
          cfg.fuse_relu && (idx + 1U < layers.size()) &&
          (dynamic_cast<const nn::ReLUT<Scalar> *>(layers[idx + 1U].get()) !=
           nullptr);

      QuantizedLinearLayer ql;
      ql.in_features = in_f;
      ql.out_features = out_f;
      ql.fuse_relu = fuse_next_relu;

      const float act_abs_max =
          quant_detail::compute_abs_threshold(cur_act, cfg);
      ql.act_scale = (act_abs_max > 0.0f) ? (act_abs_max / 127.0f) : 0.0f;
      ql.inv_act_scale = (ql.act_scale > 0.0f) ? (1.0f / ql.act_scale) : 0.0f;

      ql.q_weights.resize(out_f * in_f, std::int8_t{0});
      ql.weight_scales.resize(out_f, 0.0f);
      ql.effective_scales.resize(out_f, 0.0f);
      ql.q_bias.resize(out_f, std::int32_t{0});

      const Matrixf w_mat = lin->weight().const_view().template cast<float>();
      const RowVectorf b_vec =
          lin->has_bias()
              ? RowVectorf(
                    lin->bias().const_view().row(0).template cast<float>())
              : RowVectorf(RowVectorf::Zero(lin->out_features()));

      const double bias_limit = quant_detail::max_safe_quant_bias(in_f);
      std::vector<float> fallback_tmp(out_f, 0.0f);
      bool need_fallback = false;

      for (std::size_t j = 0U; j < out_f; ++j) {
        const auto j_idx = static_cast<Eigen::Index>(j);
        const float max_w = w_mat.col(j_idx).cwiseAbs().maxCoeff();
        const float w_scale = (max_w > 0.0f) ? (max_w / 127.0f) : 0.0f;
        const float inv_w_scale = (w_scale > 0.0f) ? (1.0f / w_scale) : 0.0f;

        ql.weight_scales[j] = w_scale;
        const float eff_s = ql.act_scale * w_scale;
        ql.effective_scales[j] = eff_s;

        std::int8_t *w_row = ql.q_weights.data() + j * in_f;
        for (std::size_t i = 0U; i < in_f; ++i) {
          w_row[i] = quantize_symmetric_i8(
              w_mat(static_cast<Eigen::Index>(i), j_idx), inv_w_scale);
        }

        const float bf = b_vec(j_idx);
        if (eff_s > 0.0f) {
          const double scaled_b =
              static_cast<double>(bf) / static_cast<double>(eff_s);
          if (std::isfinite(scaled_b) && std::abs(scaled_b) <= bias_limit) {
            ql.q_bias[j] =
                static_cast<std::int32_t>(round_nearest_even_i64(scaled_b));
          } else {
            ql.q_bias[j] = 0;
            fallback_tmp[j] = bf;
            need_fallback = true;
          }
        } else {
          ql.q_bias[j] = 0;
          if (bf != 0.0f) {
            fallback_tmp[j] = bf;
            need_fallback = true;
          }
        }
      }

      if (need_fallback) {
        ql.has_bias_fallback = true;
        ql.bias_fallback = std::move(fallback_tmp);
      }

      // Propagar activaciones de calibración en FP32 para las capas siguientes
      Matrixf next_act = cur_act * w_mat;
      next_act.rowwise() += b_vec;
      if (fuse_next_relu) {
        next_act = next_act.cwiseMax(0.0f);
        ++idx;
      }
      cur_act = std::move(next_act);

      qmodel.max_quant_input_dim = std::max(qmodel.max_quant_input_dim, in_f);
      qmodel.max_activation_dim = std::max(qmodel.max_activation_dim, out_f);
      qmodel.stages.emplace_back(std::move(ql));
    } else if (dynamic_cast<const nn::ReLUT<Scalar> *>(raw) != nullptr) {
      cur_act = cur_act.cwiseMax(0.0f);
      qmodel.stages.emplace_back(ReLUStage{});
    } else if (const auto *lrelu =
                   dynamic_cast<const nn::LeakyReLUT<Scalar> *>(raw)) {
      const float a = static_cast<float>(lrelu->alpha());
      cur_act = (cur_act.array() >= 0.0f)
                    .select(cur_act.array(), cur_act.array() * a)
                    .matrix();
      qmodel.stages.emplace_back(LeakyReLUStage{a});
    } else if (dynamic_cast<const nn::SigmoidT<Scalar> *>(raw) != nullptr) {
      for (Eigen::Index i = 0; i < cur_act.size(); ++i) {
        const float x = cur_act.data()[i];
        if (x >= 0.0f) {
          cur_act.data()[i] = 1.0f / (1.0f + std::exp(-x));
        } else {
          const float ex = std::exp(x);
          cur_act.data()[i] = ex / (1.0f + ex);
        }
      }
      qmodel.stages.emplace_back(SigmoidStage{});
    } else if (dynamic_cast<const nn::TanhT<Scalar> *>(raw) != nullptr) {
      cur_act = cur_act.array().tanh().matrix();
      qmodel.stages.emplace_back(TanhStage{});
    } else if (dynamic_cast<const nn::SoftmaxT<Scalar> *>(raw) != nullptr) {
      const auto max_row = cur_act.rowwise().maxCoeff();
      const auto shifted = (cur_act.colwise() - max_row).array().exp();
      const auto sums = shifted.rowwise().sum();
      cur_act = (shifted.colwise() / sums).matrix();
      qmodel.stages.emplace_back(SoftmaxStage{});
    } else if (const auto *bn =
                   dynamic_cast<const nn::BatchNorm1dT<Scalar> *>(raw)) {
      if (!bn->tracks_running_stats()) {
        throw std::invalid_argument(
            "infer::quantize_ptq: BatchNorm1d con track_running_stats=false "
            "no es soportado en inferencia estática PTQ.");
      }
      if (cur_act.cols() != bn->num_features()) {
        throw std::invalid_argument(
            "infer::quantize_ptq: dimensión incompatible en BatchNorm1d.");
      }
      const auto n_feat = static_cast<std::size_t>(bn->num_features());
      std::vector<float> w_v;
      std::vector<float> b_v;
      if (bn->has_affine()) {
        const RowVectorf wf =
            bn->weight().const_view().row(0).template cast<float>();
        const RowVectorf bf =
            bn->bias().const_view().row(0).template cast<float>();
        w_v.assign(wf.data(), wf.data() + wf.cols());
        b_v.assign(bf.data(), bf.data() + bf.cols());
      }
      const RowVectorf rm = bn->running_mean().template cast<float>();
      const RowVectorf rv = bn->running_var().template cast<float>();
      std::vector<float> rm_v(rm.data(), rm.data() + rm.cols());
      std::vector<float> rv_v(rv.data(), rv.data() + rv.cols());

      auto bn_st = quant_detail::make_bn_eval_stage(
          n_feat, static_cast<float>(bn->eps()),
          static_cast<float>(bn->momentum()), bn->has_affine(), std::move(w_v),
          std::move(b_v), std::move(rm_v), std::move(rv_v));

      for (Eigen::Index r = 0; r < cur_act.rows(); ++r) {
        std::span<float> row_span(
            cur_act.data() + static_cast<std::size_t>(r) * n_feat, n_feat);
        bn_st.precomputed.forward_sample(row_span, row_span);
      }
      qmodel.stages.emplace_back(std::move(bn_st));
    } else if (const auto *ln =
                   dynamic_cast<const nn::LayerNormT<Scalar> *>(raw)) {
      if (cur_act.cols() != ln->num_features()) {
        throw std::invalid_argument(
            "infer::quantize_ptq: dimensión incompatible en LayerNorm.");
      }
      const auto n_feat = static_cast<std::size_t>(ln->num_features());
      LayerNormStage ln_st;
      ln_st.num_features = n_feat;
      ln_st.eps = static_cast<float>(ln->eps());
      ln_st.affine = ln->has_affine();
      if (ln_st.affine) {
        const RowVectorf wf =
            ln->weight().const_view().row(0).template cast<float>();
        const RowVectorf bf =
            ln->bias().const_view().row(0).template cast<float>();
        ln_st.weight.assign(wf.data(), wf.data() + wf.cols());
        ln_st.bias.assign(bf.data(), bf.data() + bf.cols());
      }

      Matrixf next_act(cur_act.rows(), cur_act.cols());
      for (Eigen::Index r = 0; r < cur_act.rows(); ++r) {
        std::span<const float> in_row(
            cur_act.data() + static_cast<std::size_t>(r) * n_feat, n_feat);
        std::span<float> out_row(
            next_act.data() + static_cast<std::size_t>(r) * n_feat, n_feat);
        ln_st.forward_sample(in_row, out_row);
      }
      cur_act = std::move(next_act);
      qmodel.stages.emplace_back(std::move(ln_st));
    } else {
      throw std::runtime_error(
          "infer::quantize_ptq: tipo de capa no soportado ('" + raw->name() +
          "').");
    }
  }

  qmodel.out_features = static_cast<std::size_t>(cur_act.cols());
  qmodel.max_activation_dim =
      std::max(qmodel.max_activation_dim, qmodel.out_features);
  return qmodel;
}

template <FloatingScalar Scalar>
QuantizedModel quantize_ptq(
    const io::ModelPackageT<Scalar> &pkg,
    const std::type_identity_t<Eigen::Ref<const MatrixT<Scalar>>>
        &calibration_inputs,
    const QuantConfig &cfg = {}) {
  const data::StandardScalerT<Scalar> *scaler_ptr =
      pkg.scaler.has_value() ? &(*pkg.scaler) : nullptr;
  return quantize_ptq<Scalar>(pkg.model, calibration_inputs, cfg, scaler_ptr,
                              pkg.metadata);
}

// --- Serialización y carga en formato .myelin v1 (SectionTag::QuantParams) ---

inline std::vector<std::uint8_t>
serialize_quantized_model(const QuantizedModel &model) {
  if (model.stages.empty()) {
    throw std::invalid_argument(
        "infer::serialize_quantized_model: el modelo cuantizado está vacío.");
  }

  std::vector<io::LayerDescriptor> descriptors;
  std::vector<io::TensorRecord> tensors;
  std::vector<quant_detail::QuantParamEntry> q_entries;
  descriptors.reserve(model.stages.size());

  for (std::size_t idx = 0U; idx < model.stages.size(); ++idx) {
    const std::string prefix = "layer." + std::to_string(idx) + ".";
    const auto &stage = model.stages[idx];
    io::LayerDescriptor ld;

    if (const auto *ql = std::get_if<QuantizedLinearLayer>(&stage)) {
      ld.type = io::LayerType::Linear;
      io::ByteWriter hp;
      hp.write_u64(static_cast<std::uint64_t>(ql->in_features));
      hp.write_u64(static_cast<std::uint64_t>(ql->out_features));
      hp.write_u8(1U); // bias siempre presente en forma cuantizada
      ld.hyperparams = hp.take_bytes();

      tensors.push_back(quant_detail::pack_i8_matrix(
          prefix + "q_weight", ql->out_features, ql->in_features,
          ql->q_weights));
      tensors.push_back(
          quant_detail::pack_i32_row(prefix + "q_bias", ql->q_bias));
      tensors.push_back(quant_detail::pack_f32_row(prefix + "weight_scales",
                                                   ql->weight_scales));
      if (ql->has_bias_fallback) {
        tensors.push_back(quant_detail::pack_f32_row(prefix + "bias_fallback",
                                                     ql->bias_fallback));
      }

      q_entries.push_back(quant_detail::QuantParamEntry{
          static_cast<std::uint32_t>(idx), ql->fuse_relu, ql->has_bias_fallback,
          ql->act_scale});
    } else if (std::holds_alternative<ReLUStage>(stage)) {
      ld.type = io::LayerType::ReLU;
    } else if (const auto *lrelu = std::get_if<LeakyReLUStage>(&stage)) {
      ld.type = io::LayerType::LeakyReLU;
      io::ByteWriter hp;
      hp.write_f64(static_cast<double>(lrelu->alpha));
      ld.hyperparams = hp.take_bytes();
    } else if (std::holds_alternative<SigmoidStage>(stage)) {
      ld.type = io::LayerType::Sigmoid;
    } else if (std::holds_alternative<TanhStage>(stage)) {
      ld.type = io::LayerType::Tanh;
    } else if (std::holds_alternative<SoftmaxStage>(stage)) {
      ld.type = io::LayerType::Softmax;
    } else if (const auto *bn = std::get_if<BatchNormEvalStage>(&stage)) {
      ld.type = io::LayerType::BatchNorm1d;
      io::ByteWriter hp;
      hp.write_u64(static_cast<std::uint64_t>(bn->num_features));
      hp.write_f64(static_cast<double>(bn->eps));
      hp.write_f64(static_cast<double>(bn->momentum));
      hp.write_u8(bn->affine ? 1U : 0U);
      hp.write_u8(1U); // track_running_stats siempre true
      ld.hyperparams = hp.take_bytes();

      if (bn->affine) {
        tensors.push_back(
            quant_detail::pack_f32_row(prefix + "weight", bn->weight));
        tensors.push_back(
            quant_detail::pack_f32_row(prefix + "bias", bn->bias));
      }
      tensors.push_back(quant_detail::pack_f32_row(prefix + "running_mean",
                                                   bn->running_mean));
      tensors.push_back(
          quant_detail::pack_f32_row(prefix + "running_var", bn->running_var));
    } else if (const auto *ln = std::get_if<LayerNormStage>(&stage)) {
      ld.type = io::LayerType::LayerNorm;
      io::ByteWriter hp;
      hp.write_u64(static_cast<std::uint64_t>(ln->num_features));
      hp.write_f64(static_cast<double>(ln->eps));
      hp.write_u8(ln->affine ? 1U : 0U);
      ld.hyperparams = hp.take_bytes();

      if (ln->affine) {
        tensors.push_back(
            quant_detail::pack_f32_row(prefix + "weight", ln->weight));
        tensors.push_back(
            quant_detail::pack_f32_row(prefix + "bias", ln->bias));
      }
    }

    descriptors.push_back(std::move(ld));
  }

  io::MyelinFile file;
  file.header.version_major = io::kFormatVersionMajor;
  file.header.version_minor = io::kFormatVersionMinor;
  file.header.model_kind = io::ModelKind::SequentialNN;
  file.header.default_dtype = io::DType::Int8;

  if (!model.metadata.empty()) {
    file.sections.push_back(io::SectionRecord{
        static_cast<std::uint32_t>(io::SectionTag::Metadata),
        io::kSectionFlagOptional, io::encode_metadata_section(model.metadata)});
  }
  if (model.input_scaler.has_value()) {
    file.sections.push_back(io::SectionRecord{
        static_cast<std::uint32_t>(io::SectionTag::StandardScaler),
        io::kSectionFlagNone,
        io::detail::encode_scaler_section<float>(*model.input_scaler)});
  }

  file.sections.push_back(io::SectionRecord{
      static_cast<std::uint32_t>(io::SectionTag::SequentialArch),
      io::kSectionFlagNone, io::encode_sequential_arch_section(descriptors)});
  file.sections.push_back(io::SectionRecord{
      static_cast<std::uint32_t>(io::SectionTag::TensorTable),
      io::kSectionFlagNone, io::encode_tensor_table_section(tensors)});
  file.sections.push_back(io::SectionRecord{
      static_cast<std::uint32_t>(io::SectionTag::QuantParams),
      io::kSectionFlagNone,
      quant_detail::encode_quant_params_section(q_entries)});

  return io::encode_container(file);
}

inline QuantizedModel
deserialize_quantized_model(std::span<const std::uint8_t> bytes) {
  const io::MyelinFile file = io::decode_container(bytes);
  if (file.header.model_kind != io::ModelKind::SequentialNN) {
    throw std::runtime_error(
        "infer::deserialize_quantized_model: el archivo no es SequentialNN.");
  }
  if (file.header.default_dtype != io::DType::Int8) {
    throw std::runtime_error(
        std::string("infer::deserialize_quantized_model: dtype esperado int8, "
                    "encontrado ") +
        io::dtype_name(file.header.default_dtype) + ".");
  }

  QuantizedModel qmodel;
  bool has_arch = false;
  bool has_tensors = false;
  bool has_qparams = false;
  std::vector<io::LayerDescriptor> descriptors;
  std::vector<io::TensorRecord> tensors;
  std::unordered_map<std::uint32_t, quant_detail::QuantParamEntry> q_map;

  for (const auto &sec : file.sections) {
    const auto tag = static_cast<io::SectionTag>(sec.tag);
    switch (tag) {
    case io::SectionTag::Metadata:
      qmodel.metadata = io::decode_metadata_section(sec.payload);
      break;
    case io::SectionTag::StandardScaler: {
      auto sc = io::detail::decode_scaler_section<float>(sec.payload);
      const auto aff_f = extract_scaler_affine(sc);
      AffineStage stage_aff;
      stage_aff.scale.assign(aff_f.scale.data(),
                             aff_f.scale.data() + aff_f.scale.cols());
      stage_aff.shift.assign(aff_f.shift.data(),
                             aff_f.shift.data() + aff_f.shift.cols());
      qmodel.in_features = static_cast<std::size_t>(sc.num_features());
      qmodel.input_scaler.emplace(std::move(sc));
      qmodel.input_affine.emplace(std::move(stage_aff));
      break;
    }
    case io::SectionTag::SequentialArch:
      if (has_arch) {
        throw std::runtime_error(
            "infer::deserialize_quantized_model: SequentialArch duplicada.");
      }
      descriptors = io::decode_sequential_arch_section(sec.payload);
      has_arch = true;
      break;
    case io::SectionTag::TensorTable:
      if (has_tensors) {
        throw std::runtime_error(
            "infer::deserialize_quantized_model: TensorTable duplicada.");
      }
      tensors = io::decode_tensor_table_section(sec.payload);
      has_tensors = true;
      break;
    case io::SectionTag::QuantParams:
      if (has_qparams) {
        throw std::runtime_error(
            "infer::deserialize_quantized_model: QuantParams duplicada.");
      }
      q_map = quant_detail::decode_quant_params_section(sec.payload);
      has_qparams = true;
      break;
    default:
      if ((sec.flags & io::kSectionFlagOptional) == 0U) {
        throw std::runtime_error(
            "infer::deserialize_quantized_model: sección obligatoria "
            "desconocida.");
      }
      break;
    }
  }

  if (!has_arch || !has_tensors || !has_qparams || descriptors.empty()) {
    throw std::runtime_error(
        "infer::deserialize_quantized_model: faltan secciones obligatorias "
        "(SequentialArch / TensorTable / QuantParams).");
  }

  std::unordered_map<std::string, const io::TensorRecord *> tensor_map;
  tensor_map.reserve(tensors.size());
  for (const auto &tr : tensors) {
    if (!tensor_map.emplace(tr.name, &tr).second) {
      throw std::runtime_error(
          "infer::deserialize_quantized_model: tensor duplicado '" + tr.name +
          "'.");
    }
  }

  std::size_t running_dim = qmodel.in_features;
  for (std::size_t idx = 0U; idx < descriptors.size(); ++idx) {
    const auto &ld = descriptors[idx];
    const std::string prefix = "layer." + std::to_string(idx) + ".";
    io::ByteReader hp(ld.hyperparams);

    switch (ld.type) {
    case io::LayerType::Linear: {
      const std::uint64_t in_f = hp.read_u64();
      const std::uint64_t out_f = hp.read_u64();
      const std::uint8_t bias_flag = hp.read_u8();
      if (!hp.eof() || bias_flag != 1U) {
        throw std::runtime_error(
            "infer::deserialize_quantized_model: hiperparámetros inválidos en "
            "Linear cuantizada.");
      }
      const auto in_sz = static_cast<std::size_t>(
          io::detail::checked_dim_to_index(in_f, "Linear.in"));
      const auto out_sz = static_cast<std::size_t>(
          io::detail::checked_dim_to_index(out_f, "Linear.out"));
      if (in_sz > quant_detail::kMaxSafeInt32DotFeatures) {
        throw std::runtime_error(
            "infer::deserialize_quantized_model: Linear.in excede el límite "
            "seguro sin overflow int32.");
      }

      auto q_it = q_map.find(static_cast<std::uint32_t>(idx));
      if (q_it == q_map.end()) {
        throw std::runtime_error(
            "infer::deserialize_quantized_model: falta entrada QuantParams "
            "para Linear " +
            std::to_string(idx) + ".");
      }
      const auto &qe = q_it->second;

      QuantizedLinearLayer ql;
      ql.in_features = in_sz;
      ql.out_features = out_sz;
      ql.act_scale = qe.act_scale;
      ql.inv_act_scale = (qe.act_scale > 0.0f) ? (1.0f / qe.act_scale) : 0.0f;
      ql.fuse_relu = qe.fuse_relu;
      ql.has_bias_fallback = qe.has_bias_fallback;

      ql.q_weights = quant_detail::unpack_i8_matrix(
          io::detail::require_tensor(tensor_map, prefix + "q_weight"), out_sz,
          in_sz);
      ql.q_bias = quant_detail::unpack_i32_row(
          io::detail::require_tensor(tensor_map, prefix + "q_bias"), out_sz);
      ql.weight_scales = quant_detail::unpack_f32_row(
          io::detail::require_tensor(tensor_map, prefix + "weight_scales"),
          out_sz);
      if (ql.has_bias_fallback) {
        ql.bias_fallback = quant_detail::unpack_f32_row(
            io::detail::require_tensor(tensor_map, prefix + "bias_fallback"),
            out_sz);
        if (!quant_detail::all_finite(ql.bias_fallback)) {
          throw std::runtime_error(
              "infer::deserialize_quantized_model: bias_fallback contiene NaN "
              "o Inf.");
        }
      }

      const double bias_limit = quant_detail::max_safe_quant_bias(in_sz);
      ql.effective_scales.resize(out_sz);
      for (std::size_t j = 0U; j < out_sz; ++j) {
        if (!std::isfinite(ql.weight_scales[j]) || ql.weight_scales[j] < 0.0f) {
          throw std::runtime_error(
              "infer::deserialize_quantized_model: weight_scale inválido.");
        }
        if (std::abs(static_cast<double>(ql.q_bias[j])) > bias_limit) {
          throw std::runtime_error(
              "infer::deserialize_quantized_model: q_bias excede el margen "
              "seguro de acumulación int32.");
        }
        ql.effective_scales[j] = ql.act_scale * ql.weight_scales[j];
      }

      if (qmodel.in_features == 0U) {
        qmodel.in_features = in_sz;
      } else if (running_dim != 0U && running_dim != in_sz) {
        throw std::runtime_error(
            "infer::deserialize_quantized_model: dimensiones inconsistentes "
            "entre capas.");
      }
      running_dim = out_sz;
      qmodel.max_quant_input_dim = std::max(qmodel.max_quant_input_dim, in_sz);
      qmodel.max_activation_dim =
          std::max({qmodel.max_activation_dim, in_sz, out_sz});
      qmodel.stages.emplace_back(std::move(ql));
      break;
    }

    case io::LayerType::ReLU:
      if (!hp.eof()) {
        throw std::runtime_error(
            "infer::deserialize_quantized_model: ReLU no espera parámetros.");
      }
      qmodel.stages.emplace_back(ReLUStage{});
      break;

    case io::LayerType::LeakyReLU: {
      const double alpha = hp.read_f64();
      if (!hp.eof() || !std::isfinite(alpha) || alpha < 0.0) {
        throw std::runtime_error(
            "infer::deserialize_quantized_model: parámetros inválidos en "
            "LeakyReLU.");
      }
      qmodel.stages.emplace_back(LeakyReLUStage{static_cast<float>(alpha)});
      break;
    }

    case io::LayerType::Sigmoid:
      if (!hp.eof()) {
        throw std::runtime_error(
            "infer::deserialize_quantized_model: Sigmoid no espera "
            "parámetros.");
      }
      qmodel.stages.emplace_back(SigmoidStage{});
      break;

    case io::LayerType::Tanh:
      if (!hp.eof()) {
        throw std::runtime_error(
            "infer::deserialize_quantized_model: Tanh no espera parámetros.");
      }
      qmodel.stages.emplace_back(TanhStage{});
      break;

    case io::LayerType::Softmax:
      if (!hp.eof()) {
        throw std::runtime_error(
            "infer::deserialize_quantized_model: Softmax no espera "
            "parámetros.");
      }
      qmodel.stages.emplace_back(SoftmaxStage{});
      break;

    case io::LayerType::BatchNorm1d: {
      const std::uint64_t n_feat = hp.read_u64();
      const double eps = hp.read_f64();
      const double mom = hp.read_f64();
      const std::uint8_t aff_flag = hp.read_u8();
      const std::uint8_t trk_flag = hp.read_u8();
      if (!hp.eof() || (aff_flag != 0U && aff_flag != 1U) || trk_flag != 1U ||
          !std::isfinite(eps) || eps <= 0.0 || !std::isfinite(mom) ||
          mom < 0.0 || mom > 1.0) {
        throw std::runtime_error(
            "infer::deserialize_quantized_model: parámetros inválidos en "
            "BatchNorm1d.");
      }
      const auto n_sz = static_cast<std::size_t>(
          io::detail::checked_dim_to_index(n_feat, "BatchNorm1d.num_features"));
      if (running_dim != 0U && running_dim != n_sz) {
        throw std::runtime_error(
            "infer::deserialize_quantized_model: dimensión de BatchNorm1d "
            "incompatible con la capa anterior.");
      }
      const bool affine = (aff_flag == 1U);
      std::vector<float> w_v;
      std::vector<float> b_v;
      if (affine) {
        w_v = quant_detail::unpack_f32_row(
            io::detail::require_tensor(tensor_map, prefix + "weight"), n_sz);
        b_v = quant_detail::unpack_f32_row(
            io::detail::require_tensor(tensor_map, prefix + "bias"), n_sz);
      }
      auto rm_v = quant_detail::unpack_f32_row(
          io::detail::require_tensor(tensor_map, prefix + "running_mean"),
          n_sz);
      auto rv_v = quant_detail::unpack_f32_row(
          io::detail::require_tensor(tensor_map, prefix + "running_var"), n_sz);

      if (qmodel.in_features == 0U) {
        qmodel.in_features = n_sz;
      }
      running_dim = n_sz;
      qmodel.max_activation_dim = std::max(qmodel.max_activation_dim, n_sz);
      qmodel.stages.emplace_back(quant_detail::make_bn_eval_stage(
          n_sz, static_cast<float>(eps), static_cast<float>(mom), affine,
          std::move(w_v), std::move(b_v), std::move(rm_v), std::move(rv_v)));
      break;
    }

    case io::LayerType::LayerNorm: {
      const std::uint64_t n_feat = hp.read_u64();
      const double eps = hp.read_f64();
      const std::uint8_t aff_flag = hp.read_u8();
      if (!hp.eof() || (aff_flag != 0U && aff_flag != 1U) ||
          !std::isfinite(eps) || eps <= 0.0) {
        throw std::runtime_error(
            "infer::deserialize_quantized_model: parámetros inválidos en "
            "LayerNorm.");
      }
      const auto n_sz = static_cast<std::size_t>(
          io::detail::checked_dim_to_index(n_feat, "LayerNorm.num_features"));
      if (running_dim != 0U && running_dim != n_sz) {
        throw std::runtime_error(
            "infer::deserialize_quantized_model: dimensión de LayerNorm "
            "incompatible con la capa anterior.");
      }
      LayerNormStage ln_st;
      ln_st.num_features = n_sz;
      ln_st.eps = static_cast<float>(eps);
      ln_st.affine = (aff_flag == 1U);
      if (ln_st.affine) {
        ln_st.weight = quant_detail::unpack_f32_row(
            io::detail::require_tensor(tensor_map, prefix + "weight"), n_sz);
        ln_st.bias = quant_detail::unpack_f32_row(
            io::detail::require_tensor(tensor_map, prefix + "bias"), n_sz);
        if (!quant_detail::all_finite(ln_st.weight) ||
            !quant_detail::all_finite(ln_st.bias)) {
          throw std::runtime_error(
              "infer::deserialize_quantized_model: weight/bias de LayerNorm "
              "contienen NaN o Inf.");
        }
      }

      if (qmodel.in_features == 0U) {
        qmodel.in_features = n_sz;
      }
      running_dim = n_sz;
      qmodel.max_activation_dim = std::max(qmodel.max_activation_dim, n_sz);
      qmodel.stages.emplace_back(std::move(ln_st));
      break;
    }

    default:
      throw std::runtime_error(
          "infer::deserialize_quantized_model: LayerType no soportado.");
    }
  }

  if (q_map.size() != qmodel.num_quantized_linear()) {
    throw std::runtime_error(
        "infer::deserialize_quantized_model: existen entradas sobrantes en "
        "QuantParams que no corresponden a capas Linear.");
  }

  if (qmodel.in_features == 0U || running_dim == 0U) {
    throw std::runtime_error(
        "infer::deserialize_quantized_model: no se pudieron determinar las "
        "dimensiones del modelo.");
  }
  qmodel.out_features = running_dim;
  qmodel.max_activation_dim = std::max(
      {qmodel.max_activation_dim, qmodel.in_features, qmodel.out_features});
  return qmodel;
}

inline void save_quantized_model(const QuantizedModel &model,
                                 const std::string &filepath) {
  io::write_file_bytes(filepath, serialize_quantized_model(model));
}

inline QuantizedModel load_quantized_model(const std::string &filepath) {
  return deserialize_quantized_model(io::read_file_bytes(filepath));
}

} // namespace myelin::infer
