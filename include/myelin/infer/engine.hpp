#pragma once

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <myelin/core/types.hpp>
#include <myelin/data/preprocessing.hpp>
#include <myelin/infer/folding.hpp>
#include <myelin/infer/quantization.hpp>
#include <myelin/io/myelin_format.hpp>
#include <myelin/io/serializer.hpp>
#include <myelin/nn/activations.hpp>
#include <myelin/nn/containers.hpp>
#include <myelin/nn/linear.hpp>
#include <myelin/nn/norm.hpp>

namespace myelin::infer {

enum class EnginePrecision : std::uint8_t {
  Float32 = 1U,
  Float64 = 2U,
  Int8 = 3U
};

struct EngineConfig {
  bool fuse_relu = true; // Fusionar Linear -> ReLU en la ruta flotante
};

namespace engine_detail {

template <typename T, typename U>
inline bool spans_overlap(std::span<T> a, std::span<U> b) noexcept {
  if (a.empty() || b.empty()) {
    return false;
  }
  const auto a_begin = reinterpret_cast<std::uintptr_t>(a.data());
  const auto a_end = a_begin + a.size_bytes();
  const auto b_begin = reinterpret_cast<std::uintptr_t>(b.data());
  const auto b_end = b_begin + b.size_bytes();
  return a_begin < b_end && b_begin < a_end;
}

template <FloatingScalar Scalar> struct DenseLinearStageT {
  std::size_t in_features = 0U;
  std::size_t out_features = 0U;
  bool has_bias = false;
  bool fuse_relu = false;

  // Almacenado en RowMajor (out_features x in_features) para gemv contiguo
  // sin temporales dinámicos: out = weight_t * in + bias
  MatrixT<Scalar> weight_t;
  VectorT<Scalar> bias;

  void forward_sample(std::span<const Scalar> input,
                      std::span<Scalar> output) const noexcept {
    Eigen::Map<const VectorT<Scalar>> in_map(
        input.data(), static_cast<Eigen::Index>(in_features));
    Eigen::Map<VectorT<Scalar>> out_map(
        output.data(), static_cast<Eigen::Index>(out_features));

    out_map.noalias() = weight_t * in_map;
    if (has_bias) {
      out_map += bias;
    }
    if (fuse_relu) {
      out_map.array() = out_map.array().max(Scalar{0});
    }
  }
};

template <FloatingScalar Scalar> struct FlatAffineStageT {
  VectorT<Scalar> scale;
  VectorT<Scalar> shift;

  std::size_t num_features() const noexcept {
    return static_cast<std::size_t>(scale.size());
  }

  void forward_sample(std::span<const Scalar> input,
                      std::span<Scalar> output) const noexcept {
    const Eigen::Index n = scale.size();
    Eigen::Map<const VectorT<Scalar>> in_map(input.data(), n);
    Eigen::Map<VectorT<Scalar>> out_map(output.data(), n);
    out_map.array() = in_map.array() * scale.array() + shift.array();
  }
};

struct FlatReLUStage {};

template <FloatingScalar Scalar> struct FlatLeakyReLUStageT {
  Scalar alpha = static_cast<Scalar>(0.01);
};

struct FlatSigmoidStage {};
struct FlatTanhStage {};
struct FlatSoftmaxStage {};

template <FloatingScalar Scalar> struct FlatLayerNormStageT {
  std::size_t num_features = 0U;
  Scalar eps = static_cast<Scalar>(1e-5);
  bool affine = true;
  VectorT<Scalar> weight;
  VectorT<Scalar> bias;

  void forward_sample(std::span<const Scalar> input,
                      std::span<Scalar> output) const noexcept {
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
        const auto idx = static_cast<Eigen::Index>(i);
        output[i] = static_cast<Scalar>(norm * static_cast<double>(weight(idx)) +
                                        static_cast<double>(bias(idx)));
      } else {
        output[i] = static_cast<Scalar>(norm);
      }
    }
  }
};

template <FloatingScalar Scalar>
using FloatStageT =
    std::variant<DenseLinearStageT<Scalar>, FlatAffineStageT<Scalar>,
                 FlatReLUStage, FlatLeakyReLUStageT<Scalar>, FlatSigmoidStage,
                 FlatTanhStage, FlatSoftmaxStage, FlatLayerNormStageT<Scalar>>;

} // namespace engine_detail

// Motor de inferencia CPU determinista y zero-allocation sobre buffers
// ping-pong preasignados (sin TensorT, sin shared_ptr y sin grafo de autograd).
template <FloatingScalar Scalar> class InferenceEngineT {
public:
  using ScalarType = Scalar;

  static InferenceEngineT
  from_sequential(const nn::SequentialT<Scalar> &model,
                  const data::StandardScalerT<Scalar> *scaler = nullptr,
                  const EngineConfig &cfg = {},
                  const std::vector<std::pair<std::string, std::string>>
                      &metadata = {}) {
    const auto folded = fold_model<Scalar>(model, scaler, metadata);
    return from_folded(folded, cfg);
  }

  static InferenceEngineT from_package(const io::ModelPackageT<Scalar> &pkg,
                                       const EngineConfig &cfg = {}) {
    const auto folded = fold_model<Scalar>(pkg);
    return from_folded(folded, cfg);
  }

  static InferenceEngineT from_folded(const FoldResultT<Scalar> &folded,
                                      const EngineConfig &cfg = {}) {
    if (folded.package.model.empty()) {
      throw std::invalid_argument(
          "infer::InferenceEngine: el modelo plegado está vacío.");
    }

    InferenceEngineT eng;
    eng.precision_ = std::is_same_v<Scalar, float> ? EnginePrecision::Float32
                                                   : EnginePrecision::Float64;
    eng.metadata_ = folded.package.metadata;

    std::size_t known_in = 0U;
    std::size_t cur_dim = 0U;
    std::size_t max_dim = 0U;

    auto bind_dim = [&](std::size_t expected_dim, const char *ctx) {
      if (expected_dim == 0U) {
        throw std::invalid_argument(std::string("infer::InferenceEngine: ") +
                                    ctx + " tiene dimensión 0.");
      }
      if (cur_dim == 0U) {
        known_in = expected_dim;
        cur_dim = expected_dim;
      } else if (cur_dim != expected_dim) {
        throw std::invalid_argument(
            std::string("infer::InferenceEngine: dimensión incompatible en ") +
            ctx + " (esperada " + std::to_string(cur_dim) + ", recibida " +
            std::to_string(expected_dim) + ").");
      }
      max_dim = std::max(max_dim, expected_dim);
    };

    if (folded.explicit_input_affine.has_value()) {
      const auto &aff = *folded.explicit_input_affine;
      const auto n = static_cast<std::size_t>(aff.num_features());
      bind_dim(n, "StandardScaler");
      engine_detail::FlatAffineStageT<Scalar> st;
      st.scale = aff.scale.transpose();
      st.shift = aff.shift.transpose();
      eng.float_stages_.emplace_back(std::move(st));
    } else if (folded.package.scaler.has_value()) {
      const auto aff = extract_scaler_affine(*folded.package.scaler);
      const auto n = static_cast<std::size_t>(aff.num_features());
      bind_dim(n, "StandardScaler");
      engine_detail::FlatAffineStageT<Scalar> st;
      st.scale = aff.scale.transpose();
      st.shift = aff.shift.transpose();
      eng.float_stages_.emplace_back(std::move(st));
    }

    const auto &layers = folded.package.model.layers();
    for (std::size_t idx = 0U; idx < layers.size(); ++idx) {
      const auto *raw = layers[idx].get();

      if (const auto *lin = dynamic_cast<const nn::LinearT<Scalar> *>(raw)) {
        const auto in_f = static_cast<std::size_t>(lin->in_features());
        const auto out_f = static_cast<std::size_t>(lin->out_features());
        bind_dim(in_f, "Linear");

        const bool fuse_next_relu =
            cfg.fuse_relu && (idx + 1U < layers.size()) &&
            (dynamic_cast<const nn::ReLUT<Scalar> *>(layers[idx + 1U].get()) !=
             nullptr);

        engine_detail::DenseLinearStageT<Scalar> st;
        st.in_features = in_f;
        st.out_features = out_f;
        st.has_bias = lin->has_bias();
        st.fuse_relu = fuse_next_relu;
        st.weight_t = lin->weight().const_view().transpose();
        if (lin->has_bias()) {
          st.bias = lin->bias().const_view().row(0).transpose();
        }
        eng.float_stages_.emplace_back(std::move(st));

        cur_dim = out_f;
        max_dim = std::max(max_dim, out_f);
        if (fuse_next_relu) {
          ++idx;
        }
      } else if (dynamic_cast<const nn::ReLUT<Scalar> *>(raw) != nullptr) {
        eng.float_stages_.emplace_back(engine_detail::FlatReLUStage{});
      } else if (const auto *lrelu =
                     dynamic_cast<const nn::LeakyReLUT<Scalar> *>(raw)) {
        eng.float_stages_.emplace_back(
            engine_detail::FlatLeakyReLUStageT<Scalar>{lrelu->alpha()});
      } else if (dynamic_cast<const nn::SigmoidT<Scalar> *>(raw) != nullptr) {
        eng.float_stages_.emplace_back(engine_detail::FlatSigmoidStage{});
      } else if (dynamic_cast<const nn::TanhT<Scalar> *>(raw) != nullptr) {
        eng.float_stages_.emplace_back(engine_detail::FlatTanhStage{});
      } else if (dynamic_cast<const nn::SoftmaxT<Scalar> *>(raw) != nullptr) {
        eng.float_stages_.emplace_back(engine_detail::FlatSoftmaxStage{});
      } else if (const auto *bn =
                     dynamic_cast<const nn::BatchNorm1dT<Scalar> *>(raw)) {
        if (!bn->tracks_running_stats()) {
          throw std::invalid_argument(
              "infer::InferenceEngine: BatchNorm1d con "
              "track_running_stats=false no es soportado en inferencia "
              "estática.");
        }
        const auto n = static_cast<std::size_t>(bn->num_features());
        bind_dim(n, "BatchNorm1d");
        const auto aff = extract_batchnorm_affine(*bn);
        engine_detail::FlatAffineStageT<Scalar> st;
        st.scale = aff.scale.transpose();
        st.shift = aff.shift.transpose();
        eng.float_stages_.emplace_back(std::move(st));
      } else if (const auto *ln =
                     dynamic_cast<const nn::LayerNormT<Scalar> *>(raw)) {
        const auto n = static_cast<std::size_t>(ln->num_features());
        bind_dim(n, "LayerNorm");
        engine_detail::FlatLayerNormStageT<Scalar> st;
        st.num_features = n;
        st.eps = ln->eps();
        st.affine = ln->has_affine();
        if (st.affine) {
          st.weight = ln->weight().const_view().row(0).transpose();
          st.bias = ln->bias().const_view().row(0).transpose();
        }
        eng.float_stages_.emplace_back(std::move(st));
      } else {
        throw std::runtime_error(
            "infer::InferenceEngine: tipo de capa no soportado ('" +
            raw->name() + "').");
      }
    }

    if (known_in == 0U || cur_dim == 0U || eng.float_stages_.empty()) {
      throw std::invalid_argument(
          "infer::InferenceEngine: no se pudieron deducir las dimensiones del "
          "modelo (requiere al menos una capa con dimensión conocida).");
    }

    eng.in_features_ = known_in;
    eng.out_features_ = cur_dim;
    eng.ping_.assign(max_dim, Scalar{0});
    eng.pong_.assign(max_dim, Scalar{0});
    return eng;
  }

  static InferenceEngineT from_quantized(QuantizedModel qmodel)
    requires std::same_as<Scalar, float>
  {
    if (qmodel.stages.empty() || qmodel.in_features == 0U ||
        qmodel.out_features == 0U) {
      throw std::invalid_argument(
          "infer::InferenceEngine::from_quantized: QuantizedModel vacío o "
          "inválido.");
    }

    InferenceEngineT eng;
    eng.precision_ = EnginePrecision::Int8;
    eng.in_features_ = qmodel.in_features;
    eng.out_features_ = qmodel.out_features;
    eng.metadata_ = qmodel.metadata;

    const std::size_t act_dim = std::max(
        {qmodel.max_activation_dim, qmodel.in_features, qmodel.out_features});
    eng.ping_.assign(act_dim, 0.0f);
    eng.pong_.assign(act_dim, 0.0f);
    eng.q_scratch_.assign(qmodel.max_quant_input_dim, std::int8_t{0});
    eng.quantized_model_.emplace(std::move(qmodel));
    return eng;
  }

  static InferenceEngineT from_bytes(std::span<const std::uint8_t> bytes,
                                     const EngineConfig &cfg = {}) {
    const io::MyelinFile container = io::decode_container(bytes);
    if (container.header.default_dtype == io::DType::Int8) {
      if constexpr (std::is_same_v<Scalar, float>) {
        return from_quantized(deserialize_quantized_model(bytes));
      } else {
        throw std::runtime_error(
            "infer::InferenceEngine: un modelo .myelin INT8 debe cargarse con "
            "InferenceEnginef (float).");
      }
    }
    return from_package(io::deserialize_model<Scalar>(bytes), cfg);
  }

  static InferenceEngineT from_file(const std::string &filepath,
                                    const EngineConfig &cfg = {}) {
    return from_bytes(io::read_file_bytes(filepath), cfg);
  }

  // --- Introspección ---

  EnginePrecision precision() const noexcept { return precision_; }
  bool is_quantized() const noexcept {
    return precision_ == EnginePrecision::Int8;
  }
  std::size_t in_features() const noexcept { return in_features_; }
  std::size_t out_features() const noexcept { return out_features_; }

  std::size_t num_stages() const noexcept {
    if constexpr (std::is_same_v<Scalar, float>) {
      if (quantized_model_.has_value()) {
        return quantized_model_->num_stages() +
               (quantized_model_->input_affine.has_value() ? 1U : 0U);
      }
    }
    return float_stages_.size();
  }

  std::size_t scratch_bytes() const noexcept {
    return (ping_.size() + pong_.size()) * sizeof(Scalar) + q_scratch_.size();
  }

  const std::vector<std::pair<std::string, std::string>> &
  metadata() const noexcept {
    return metadata_;
  }

  // --- Inferencia determinista ZERO-ALLOCATION (batch = 1 y por lotes) ---

  void predict(std::span<const Scalar> input, std::span<Scalar> output) {
    if (input.size() != in_features_ || output.size() != out_features_) {
      throw std::invalid_argument(
          "infer::InferenceEngine::predict: dimensiones de input/output "
          "incompatibles.");
    }
    if (engine_detail::spans_overlap(input, output)) {
      throw std::invalid_argument(
          "infer::InferenceEngine::predict: los buffers input y output no "
          "pueden solaparse en memoria.");
    }

    if constexpr (std::is_same_v<Scalar, float>) {
      if (quantized_model_.has_value()) {
        quantized_model_->predict_sample(input, output, ping_, pong_,
                                         q_scratch_);
        return;
      }
    }

    run_float_sample(input, output);
  }

  // Ejecuta batch_size muestras fila a fila sobre los mismos buffers
  // preasignados (0 reservas dinámicas en heap para cualquier batch_size).
  void predict_batch(std::span<const Scalar> inputs, std::span<Scalar> outputs,
                     std::size_t batch_size) {
    if (batch_size > 0U &&
        (batch_size > std::numeric_limits<std::size_t>::max() / in_features_ ||
         batch_size >
             std::numeric_limits<std::size_t>::max() / out_features_)) {
      throw std::invalid_argument(
          "infer::InferenceEngine::predict_batch: desbordamiento en "
          "batch_size.");
    }
    if (inputs.size() != batch_size * in_features_ ||
        outputs.size() != batch_size * out_features_) {
      throw std::invalid_argument(
          "infer::InferenceEngine::predict_batch: tamaños de buffer "
          "incompatibles con batch_size.");
    }
    if (batch_size == 0U) {
      return;
    }
    if (engine_detail::spans_overlap(inputs, outputs)) {
      throw std::invalid_argument(
          "infer::InferenceEngine::predict_batch: los buffers inputs y outputs "
          "no pueden solaparse en memoria.");
    }

    for (std::size_t b = 0U; b < batch_size; ++b) {
      predict(inputs.subspan(b * in_features_, in_features_),
              outputs.subspan(b * out_features_, out_features_));
    }
  }

  // Conveniencia para evaluación offline (reserva únicamente la matriz devuelta)
  MatrixT<Scalar>
  predict_matrix(const Eigen::Ref<const MatrixT<Scalar>> &inputs) {
    if (inputs.cols() != static_cast<Eigen::Index>(in_features_)) {
      throw std::invalid_argument(
          "infer::InferenceEngine::predict_matrix: número de columnas "
          "incompatible.");
    }
    MatrixT<Scalar> out(inputs.rows(),
                        static_cast<Eigen::Index>(out_features_));
    if (inputs.rows() == 0) {
      return out;
    }

    if (inputs.innerStride() == 1 && inputs.outerStride() == inputs.cols()) {
      predict_batch(
          std::span<const Scalar>(inputs.data(),
                                  static_cast<std::size_t>(inputs.size())),
          std::span<Scalar>(out.data(), static_cast<std::size_t>(out.size())),
          static_cast<std::size_t>(inputs.rows()));
    } else {
      const MatrixT<Scalar> contiguous_in = inputs;
      predict_batch(
          std::span<const Scalar>(
              contiguous_in.data(),
              static_cast<std::size_t>(contiguous_in.size())),
          std::span<Scalar>(out.data(), static_cast<std::size_t>(out.size())),
          static_cast<std::size_t>(contiguous_in.rows()));
    }
    return out;
  }

private:
  InferenceEngineT() = default;

  void run_float_sample(std::span<const Scalar> input,
                        std::span<Scalar> output) noexcept {
    std::size_t cur_dim = in_features_;
    std::span<const Scalar> cur_in = input;
    bool next_to_ping = true;

    auto next_buf = [&](std::size_t n) noexcept -> std::span<Scalar> {
      auto dst = next_to_ping ? std::span<Scalar>(ping_.data(), n)
                              : std::span<Scalar>(pong_.data(), n);
      next_to_ping = !next_to_ping;
      return dst;
    };

    const std::size_t n_stages = float_stages_.size();
    for (std::size_t s = 0U; s < n_stages; ++s) {
      const bool is_last = (s + 1U == n_stages);
      const auto &stage = float_stages_[s];

      if (const auto *lin =
              std::get_if<engine_detail::DenseLinearStageT<Scalar>>(&stage)) {
        auto dst = is_last ? output : next_buf(lin->out_features);
        lin->forward_sample(cur_in, dst);
        cur_dim = lin->out_features;
        cur_in = dst;
      } else if (const auto *aff =
                     std::get_if<engine_detail::FlatAffineStageT<Scalar>>(
                         &stage)) {
        auto dst = is_last ? output : next_buf(cur_dim);
        aff->forward_sample(cur_in, dst);
        cur_in = dst;
      } else if (std::holds_alternative<engine_detail::FlatReLUStage>(stage)) {
        auto dst = is_last ? output : next_buf(cur_dim);
        for (std::size_t i = 0U; i < cur_dim; ++i) {
          dst[i] = (cur_in[i] > Scalar{0}) ? cur_in[i] : Scalar{0};
        }
        cur_in = dst;
      } else if (const auto *lrelu =
                     std::get_if<engine_detail::FlatLeakyReLUStageT<Scalar>>(
                         &stage)) {
        auto dst = is_last ? output : next_buf(cur_dim);
        const Scalar a = lrelu->alpha;
        for (std::size_t i = 0U; i < cur_dim; ++i) {
          dst[i] = (cur_in[i] >= Scalar{0}) ? cur_in[i] : (a * cur_in[i]);
        }
        cur_in = dst;
      } else if (std::holds_alternative<engine_detail::FlatSigmoidStage>(
                     stage)) {
        auto dst = is_last ? output : next_buf(cur_dim);
        for (std::size_t i = 0U; i < cur_dim; ++i) {
          const Scalar x = cur_in[i];
          if (x >= Scalar{0}) {
            dst[i] = Scalar{1} / (Scalar{1} + std::exp(-x));
          } else {
            const Scalar ex = std::exp(x);
            dst[i] = ex / (Scalar{1} + ex);
          }
        }
        cur_in = dst;
      } else if (std::holds_alternative<engine_detail::FlatTanhStage>(stage)) {
        auto dst = is_last ? output : next_buf(cur_dim);
        for (std::size_t i = 0U; i < cur_dim; ++i) {
          dst[i] = std::tanh(cur_in[i]);
        }
        cur_in = dst;
      } else if (std::holds_alternative<engine_detail::FlatSoftmaxStage>(
                     stage)) {
        auto dst = is_last ? output : next_buf(cur_dim);
        Scalar max_v = cur_in[0];
        for (std::size_t i = 1U; i < cur_dim; ++i) {
          if (cur_in[i] > max_v) {
            max_v = cur_in[i];
          }
        }
        double sum_e = 0.0;
        for (std::size_t i = 0U; i < cur_dim; ++i) {
          const Scalar e = std::exp(cur_in[i] - max_v);
          dst[i] = e;
          sum_e += static_cast<double>(e);
        }
        const Scalar inv_sum = static_cast<Scalar>(1.0 / sum_e);
        for (std::size_t i = 0U; i < cur_dim; ++i) {
          dst[i] *= inv_sum;
        }
        cur_in = dst;
      } else if (const auto *ln =
                     std::get_if<engine_detail::FlatLayerNormStageT<Scalar>>(
                         &stage)) {
        auto dst = is_last ? output : next_buf(cur_dim);
        ln->forward_sample(cur_in, dst);
        cur_in = dst;
      }
    }
  }

  EnginePrecision precision_ = EnginePrecision::Float32;
  std::size_t in_features_ = 0U;
  std::size_t out_features_ = 0U;

  std::vector<engine_detail::FloatStageT<Scalar>> float_stages_;
  std::optional<QuantizedModel> quantized_model_; // Usado solo en Scalar=float

  // Buffers ping-pong preasignados (nunca crecen en predict)
  std::vector<Scalar> ping_;
  std::vector<Scalar> pong_;
  std::vector<std::int8_t> q_scratch_;
  std::vector<std::pair<std::string, std::string>> metadata_;
};

using InferenceEnginef = InferenceEngineT<float>;
using InferenceEngined = InferenceEngineT<double>;
using InferenceEngine = InferenceEnginef;

} // namespace myelin::infer
