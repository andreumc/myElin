#pragma once

#include <cmath>
#include <cstddef>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <myelin/core/types.hpp>
#include <myelin/data/preprocessing.hpp>
#include <myelin/io/serializer.hpp>
#include <myelin/nn/activations.hpp>
#include <myelin/nn/containers.hpp>
#include <myelin/nn/dropout.hpp>
#include <myelin/nn/linear.hpp>
#include <myelin/nn/norm.hpp>

namespace myelin::infer {

// Transformación afín por característica: y = x * scale + shift
template <FloatingScalar Scalar> struct AffineParamsT {
  RowVectorT<Scalar> scale;
  RowVectorT<Scalar> shift;

  Eigen::Index num_features() const noexcept { return scale.cols(); }
  bool empty() const noexcept { return scale.cols() == 0; }

  MatrixT<Scalar> apply(const Eigen::Ref<const MatrixT<Scalar>> &x) const {
    if (empty()) {
      throw std::logic_error(
          "infer::AffineParams::apply: parámetros afines vacíos.");
    }
    if (x.cols() != num_features()) {
      throw std::invalid_argument(
          "infer::AffineParams::apply: número de columnas incompatible.");
    }
    MatrixT<Scalar> out(x.rows(), x.cols());
    if (x.rows() == 0) {
      return out;
    }
    out = ((x.array().rowwise() * scale.array()).rowwise() + shift.array())
              .matrix();
    return out;
  }
};

struct FoldStats {
  std::size_t original_layers = 0U;
  std::size_t folded_layers = 0U;
  std::size_t dropouts_pruned = 0U;
  std::size_t batchnorms_folded = 0U;
  std::size_t batchnorms_kept = 0U;
  bool scaler_folded = false;
};

template <FloatingScalar Scalar> struct FoldResultT {
  io::ModelPackageT<Scalar> package;
  std::optional<AffineParamsT<Scalar>> explicit_input_affine;
  FoldStats stats;
};

namespace detail {

struct AffineDouble {
  RowVectorT<double> scale;
  RowVectorT<double> shift;
};

template <FloatingScalar Scalar>
AffineDouble compute_scaler_affine_double(
    const data::StandardScalerT<Scalar> &scaler) {
  if (!scaler.is_fitted()) {
    throw std::invalid_argument(
        "infer::folding: StandardScaler debe estar ajustado (fit).");
  }
  const RowVectorT<double> mean_d = scaler.mean().template cast<double>();
  const RowVectorT<double> scale_d = scaler.scale().template cast<double>();
  if (!mean_d.allFinite() || !scale_d.allFinite() ||
      (scale_d.array() <= 0.0).any()) {
    throw std::invalid_argument(
        "infer::folding: parámetros de StandardScaler inválidos.");
  }

  AffineDouble aff;
  aff.scale = (1.0 / scale_d.array()).matrix();
  aff.shift = (-mean_d.array() * aff.scale.array()).matrix();
  return aff;
}

template <FloatingScalar Scalar>
AffineDouble compute_batchnorm_affine_double(
    const nn::BatchNorm1dT<Scalar> &bn) {
  if (!bn.tracks_running_stats()) {
    throw std::invalid_argument(
        "infer::folding: BatchNorm1d con track_running_stats=false no define "
        "una transformación afín estática.");
  }

  const RowVectorT<double> mean_d = bn.running_mean().template cast<double>();
  const RowVectorT<double> var_d = bn.running_var().template cast<double>();
  const double eps_d = static_cast<double>(bn.eps());
  if (!mean_d.allFinite() || !var_d.allFinite() ||
      (var_d.array() + eps_d <= 0.0).any()) {
    throw std::invalid_argument(
        "infer::folding: running_mean/running_var de BatchNorm1d inválidos.");
  }

  const auto inv_std = (1.0 / (var_d.array() + eps_d).sqrt()).eval();

  AffineDouble aff;
  if (bn.has_affine()) {
    const RowVectorT<double> gamma_d =
        bn.weight().const_view().row(0).template cast<double>();
    const RowVectorT<double> beta_d =
        bn.bias().const_view().row(0).template cast<double>();
    aff.scale = (gamma_d.array() * inv_std).matrix();
    aff.shift = (beta_d.array() - mean_d.array() * aff.scale.array()).matrix();
  } else {
    aff.scale = inv_std.matrix();
    aff.shift = (-mean_d.array() * aff.scale.array()).matrix();
  }
  return aff;
}

template <FloatingScalar Scalar>
std::shared_ptr<nn::LinearT<Scalar>>
clone_linear(const nn::LinearT<Scalar> &src) {
  auto dst = std::make_shared<nn::LinearT<Scalar>>(
      src.in_features(), src.out_features(), src.has_bias(),
      nn::InitScheme::Zeros);
  dst->weight().matrix() = src.weight().const_view();
  if (src.has_bias()) {
    dst->bias().matrix() = src.bias().const_view();
  }
  return dst;
}

template <FloatingScalar Scalar>
std::shared_ptr<nn::BatchNorm1dT<Scalar>>
clone_batchnorm(const nn::BatchNorm1dT<Scalar> &src) {
  auto dst = std::make_shared<nn::BatchNorm1dT<Scalar>>(
      src.num_features(), src.eps(), src.momentum(), src.has_affine(),
      src.tracks_running_stats());
  if (src.has_affine()) {
    dst->weight().matrix() = src.weight().const_view();
    dst->bias().matrix() = src.bias().const_view();
  }
  if (src.tracks_running_stats()) {
    dst->set_buffers(src.buffers());
  }
  return dst;
}

template <FloatingScalar Scalar>
std::shared_ptr<nn::LayerNormT<Scalar>>
clone_layernorm(const nn::LayerNormT<Scalar> &src) {
  auto dst = std::make_shared<nn::LayerNormT<Scalar>>(
      src.num_features(), src.eps(), src.has_affine());
  if (src.has_affine()) {
    dst->weight().matrix() = src.weight().const_view();
    dst->bias().matrix() = src.bias().const_view();
  }
  return dst;
}

template <FloatingScalar Scalar>
std::shared_ptr<nn::ModuleT<Scalar>>
clone_layer_for_eval(const nn::ModuleT<Scalar> &layer) {
  if (const auto *lin = dynamic_cast<const nn::LinearT<Scalar> *>(&layer)) {
    return clone_linear(*lin);
  }
  if (dynamic_cast<const nn::ReLUT<Scalar> *>(&layer) != nullptr) {
    return std::make_shared<nn::ReLUT<Scalar>>();
  }
  if (const auto *lrelu =
          dynamic_cast<const nn::LeakyReLUT<Scalar> *>(&layer)) {
    return std::make_shared<nn::LeakyReLUT<Scalar>>(lrelu->alpha());
  }
  if (dynamic_cast<const nn::SigmoidT<Scalar> *>(&layer) != nullptr) {
    return std::make_shared<nn::SigmoidT<Scalar>>();
  }
  if (dynamic_cast<const nn::TanhT<Scalar> *>(&layer) != nullptr) {
    return std::make_shared<nn::TanhT<Scalar>>();
  }
  if (dynamic_cast<const nn::SoftmaxT<Scalar> *>(&layer) != nullptr) {
    return std::make_shared<nn::SoftmaxT<Scalar>>();
  }
  if (const auto *bn =
          dynamic_cast<const nn::BatchNorm1dT<Scalar> *>(&layer)) {
    return clone_batchnorm(*bn);
  }
  if (const auto *ln = dynamic_cast<const nn::LayerNormT<Scalar> *>(&layer)) {
    return clone_layernorm(*ln);
  }
  throw std::runtime_error(
      "infer::fold_model: tipo de capa no soportado ('" + layer.name() + "').");
}

template <FloatingScalar Scalar>
std::shared_ptr<nn::LinearT<Scalar>>
absorb_batchnorm_into_linear(const nn::LinearT<Scalar> &lin,
                             const nn::BatchNorm1dT<Scalar> &bn) {
  if (lin.out_features() != bn.num_features()) {
    throw std::invalid_argument(
        "infer::fold_model: out_features de Linear (" +
        std::to_string(lin.out_features()) +
        ") distinto de num_features de BatchNorm1d (" +
        std::to_string(bn.num_features()) + ").");
  }

  const AffineDouble aff = compute_batchnorm_affine_double(bn);
  const MatrixT<double> w_d =
      lin.weight().const_view().template cast<double>();
  const RowVectorT<double> b_d =
      lin.has_bias()
          ? RowVectorT<double>(
                lin.bias().const_view().row(0).template cast<double>())
          : RowVectorT<double>(RowVectorT<double>::Zero(lin.out_features()));

  // Cada columna j de W (in x out) se escala por aff.scale(j)
  const MatrixT<double> w_folded =
      (w_d.array().rowwise() * aff.scale.array()).matrix();
  const RowVectorT<double> b_folded =
      (b_d.array() * aff.scale.array() + aff.shift.array()).matrix();

  auto out_lin = std::make_shared<nn::LinearT<Scalar>>(
      lin.in_features(), lin.out_features(), true, nn::InitScheme::Zeros);
  out_lin->weight().matrix() = w_folded.template cast<Scalar>();
  out_lin->bias().matrix().row(0) = b_folded.template cast<Scalar>();
  return out_lin;
}

template <FloatingScalar Scalar>
std::shared_ptr<nn::LinearT<Scalar>>
absorb_scaler_into_linear(const data::StandardScalerT<Scalar> &scaler,
                          const nn::LinearT<Scalar> &lin) {
  if (scaler.num_features() != lin.in_features()) {
    throw std::invalid_argument(
        "infer::fold_model: num_features de StandardScaler (" +
        std::to_string(scaler.num_features()) +
        ") distinto de in_features de la primera Linear (" +
        std::to_string(lin.in_features()) + ").");
  }

  const AffineDouble aff = compute_scaler_affine_double(scaler);
  const MatrixT<double> w_d =
      lin.weight().const_view().template cast<double>();
  const RowVectorT<double> b_d =
      lin.has_bias()
          ? RowVectorT<double>(
                lin.bias().const_view().row(0).template cast<double>())
          : RowVectorT<double>(RowVectorT<double>::Zero(lin.out_features()));

  // Cada fila i de W (in x out) se escala por aff.scale(i); b' = b + shift * W
  const Eigen::Array<double, Eigen::Dynamic, 1> col_scale =
      aff.scale.transpose().array();
  const MatrixT<double> w_folded =
      (w_d.array().colwise() * col_scale).matrix();
  const RowVectorT<double> b_folded = b_d + aff.shift * w_d;

  auto out_lin = std::make_shared<nn::LinearT<Scalar>>(
      lin.in_features(), lin.out_features(), true, nn::InitScheme::Zeros);
  out_lin->weight().matrix() = w_folded.template cast<Scalar>();
  out_lin->bias().matrix().row(0) = b_folded.template cast<Scalar>();
  return out_lin;
}

} // namespace detail

// Extrae la representación afín explícita (scale * x + shift) de un StandardScaler
template <FloatingScalar Scalar>
AffineParamsT<Scalar>
extract_scaler_affine(const data::StandardScalerT<Scalar> &scaler) {
  const auto aff = detail::compute_scaler_affine_double(scaler);
  return AffineParamsT<Scalar>{aff.scale.template cast<Scalar>(),
                               aff.shift.template cast<Scalar>()};
}

// Extrae la representación afín explícita (scale * x + shift) de un BatchNorm1d en eval()
template <FloatingScalar Scalar>
AffineParamsT<Scalar>
extract_batchnorm_affine(const nn::BatchNorm1dT<Scalar> &bn) {
  const auto aff = detail::compute_batchnorm_affine_double(bn);
  return AffineParamsT<Scalar>{aff.scale.template cast<Scalar>(),
                               aff.shift.template cast<Scalar>()};
}

// Plegado algebraico en orden estricto:
//   1.º Podar Dropout
//   2.º Plegar BatchNorm1d (eval, incl. affine=false) en Linear inmediatamente previa
//   3.º Plegar StandardScaler en la primera capa si es Linear (si no, se conserva
//       como etapa afín explícita sin plegar erróneamente).
template <FloatingScalar Scalar>
FoldResultT<Scalar> fold_model(
    const nn::SequentialT<Scalar> &model,
    const data::StandardScalerT<Scalar> *scaler = nullptr,
    const std::vector<std::pair<std::string, std::string>> &metadata = {}) {
  if (model.empty()) {
    throw std::invalid_argument(
        "infer::fold_model: no se puede plegar un Sequential vacío.");
  }
  if (scaler != nullptr && !scaler->is_fitted()) {
    throw std::invalid_argument(
        "infer::fold_model: StandardScaler debe estar ajustado (fit).");
  }

  FoldResultT<Scalar> result;
  result.package.metadata = metadata;
  result.stats.original_layers = model.size();

  // --- Paso 1: Podar todas las capas Dropout ---
  std::vector<const nn::ModuleT<Scalar> *> pruned;
  pruned.reserve(model.size());
  for (const auto &layer_ptr : model.layers()) {
    if (dynamic_cast<const nn::DropoutT<Scalar> *>(layer_ptr.get()) !=
        nullptr) {
      ++result.stats.dropouts_pruned;
      continue;
    }
    pruned.push_back(layer_ptr.get());
  }

  if (pruned.empty()) {
    throw std::invalid_argument(
        "infer::fold_model: el modelo solo contenía capas Dropout y quedó "
        "vacío tras la poda.");
  }

  // --- Paso 2: Plegar BatchNorm1d en la Linear inmediatamente anterior ---
  std::vector<std::shared_ptr<nn::ModuleT<Scalar>>> stage2;
  stage2.reserve(pruned.size());

  for (const auto *raw : pruned) {
    if (const auto *bn = dynamic_cast<const nn::BatchNorm1dT<Scalar> *>(raw)) {
      if (bn->tracks_running_stats() && !stage2.empty()) {
        if (const auto *prev_lin =
                dynamic_cast<const nn::LinearT<Scalar> *>(stage2.back().get())) {
          stage2.back() = detail::absorb_batchnorm_into_linear(*prev_lin, *bn);
          ++result.stats.batchnorms_folded;
          continue;
        }
      }
      stage2.push_back(detail::clone_batchnorm(*bn));
      ++result.stats.batchnorms_kept;
    } else {
      stage2.push_back(detail::clone_layer_for_eval(*raw));
    }
  }

  // --- Paso 3: Plegar StandardScaler en la primera Linear (si es capa 0) ---
  if (scaler != nullptr) {
    if (const auto *first_lin =
            dynamic_cast<const nn::LinearT<Scalar> *>(stage2.front().get())) {
      stage2.front() = detail::absorb_scaler_into_linear(*scaler, *first_lin);
      result.stats.scaler_folded = true;
    } else {
      result.package.scaler.emplace(*scaler);
      result.explicit_input_affine.emplace(extract_scaler_affine(*scaler));
      result.stats.scaler_folded = false;
    }
  }

  for (auto &layer : stage2) {
    result.package.model.add(std::move(layer));
  }
  result.package.model.eval();
  result.stats.folded_layers = result.package.model.size();

  return result;
}

template <FloatingScalar Scalar>
FoldResultT<Scalar> fold_model(const io::ModelPackageT<Scalar> &pkg) {
  const data::StandardScalerT<Scalar> *scaler_ptr =
      pkg.scaler.has_value() ? &(*pkg.scaler) : nullptr;
  return fold_model<Scalar>(pkg.model, scaler_ptr, pkg.metadata);
}

using AffineParamsf = AffineParamsT<float>;
using AffineParamsd = AffineParamsT<double>;
using AffineParams = AffineParamsf;

using FoldResultf = FoldResultT<float>;
using FoldResultd = FoldResultT<double>;
using FoldResult = FoldResultf;

} // namespace myelin::infer
