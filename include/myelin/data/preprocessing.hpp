#pragma once

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <myelin/autograd/tensor.hpp>

namespace myelin::data {

// Codificación one-hot de etiquetas enteras en [0, num_classes)
template <typename Scalar = float>
MatrixT<Scalar> one_hot_encode(const std::vector<Eigen::Index> &labels,
                               Eigen::Index num_classes) {
  static_assert(is_supported_scalar_v<Scalar>,
                "myelin::data solo soporta float y double.");

  if (num_classes <= 0) {
    throw std::invalid_argument(
        "data::one_hot_encode: num_classes debe ser > 0.");
  }

  const Eigen::Index n_rows = static_cast<Eigen::Index>(labels.size());
  MatrixT<Scalar> out = MatrixT<Scalar>::Zero(n_rows, num_classes);

  for (Eigen::Index r = 0; r < n_rows; ++r) {
    const Eigen::Index cls = labels[static_cast<std::size_t>(r)];
    if (cls < 0 || cls >= num_classes) {
      throw std::out_of_range(
          "data::one_hot_encode: etiqueta fuera de [0, num_classes).");
    }
    out(r, cls) = Scalar{1};
  }
  return out;
}

// Índice del máximo por fila sobre cualquier matriz o vista de Eigen
template <typename Derived>
std::vector<Eigen::Index>
argmax_rows(const Eigen::MatrixBase<Derived> &scores) {
  using Scalar = typename Derived::Scalar;
  static_assert(is_supported_scalar_v<Scalar>,
                "myelin::data solo soporta float y double.");

  if (scores.cols() == 0) {
    throw std::invalid_argument(
        "data::argmax_rows: la matriz debe tener al menos una columna.");
  }

  std::vector<Eigen::Index> result(static_cast<std::size_t>(scores.rows()));
  for (Eigen::Index r = 0; r < scores.rows(); ++r) {
    Eigen::Index best_col = 0;
    scores.row(r).maxCoeff(&best_col);
    result[static_cast<std::size_t>(r)] = best_col;
  }
  return result;
}

template <typename Scalar>
std::vector<Eigen::Index> argmax_rows(const TensorT<Scalar> &scores) {
  return argmax_rows(scores.const_view());
}

// Estandarización por columna: z = (x - mean) / std
// Columnas constantes (std <= eps) quedan centradas en 0 con escala 1.
template <typename Scalar> class StandardScalerT {
  static_assert(is_supported_scalar_v<Scalar>,
                "myelin::data solo soporta float y double.");

public:
  using MatrixType = MatrixT<Scalar>;
  using RowVectorType = RowVectorT<Scalar>;
  using TensorType = TensorT<Scalar>;

  explicit StandardScalerT(Scalar eps = static_cast<Scalar>(1e-8)) : eps_(eps) {
    if (!std::isfinite(eps_) || eps_ <= Scalar{0}) {
      throw std::invalid_argument(
          "data::StandardScaler: eps debe ser finito y > 0.");
    }
  }

  static StandardScalerT from_stats(RowVectorType mean, RowVectorType std_dev,
                                    Scalar eps = static_cast<Scalar>(1e-8)) {
    StandardScalerT scaler(eps);
    if (mean.cols() == 0 || mean.cols() != std_dev.cols()) {
      throw std::invalid_argument(
          "data::StandardScaler::from_stats: mean y std_dev deben tener la "
          "misma longitud > 0.");
    }
    if (!mean.allFinite() || !std_dev.allFinite() ||
        (std_dev.array() < Scalar{0}).any()) {
      throw std::invalid_argument(
          "data::StandardScaler::from_stats: mean debe ser finito y std_dev "
          "finito y >= 0.");
    }
    scaler.mean_ = std::move(mean);
    scaler.std_ = std::move(std_dev);
    scaler.scale_.resize(scaler.std_.cols());
    for (Eigen::Index c = 0; c < scaler.std_.cols(); ++c) {
      scaler.scale_(c) =
          (scaler.std_(c) > scaler.eps_) ? scaler.std_(c) : Scalar{1};
    }
    scaler.fitted_ = true;
    return scaler;
  }

  StandardScalerT &fit(const Eigen::Ref<const MatrixType> &X) {
    if (X.rows() == 0 || X.cols() == 0) {
      throw std::invalid_argument(
          "data::StandardScaler::fit: X debe contener al menos un elemento.");
    }

    const Eigen::Index n_rows = X.rows();
    const Eigen::Index n_cols = X.cols();
    mean_.resize(n_cols);
    std_.resize(n_cols);
    scale_.resize(n_cols);

    const double inv_n = 1.0 / static_cast<double>(n_rows);
    for (Eigen::Index c = 0; c < n_cols; ++c) {
      double sum_v = 0.0;
      for (Eigen::Index r = 0; r < n_rows; ++r) {
        sum_v += static_cast<double>(X(r, c));
      }
      const double col_mean = sum_v * inv_n;

      double sq_sum = 0.0;
      for (Eigen::Index r = 0; r < n_rows; ++r) {
        const double diff = static_cast<double>(X(r, c)) - col_mean;
        sq_sum += diff * diff;
      }
      const double col_std = std::sqrt(sq_sum * inv_n);

      mean_(c) = static_cast<Scalar>(col_mean);
      std_(c) = static_cast<Scalar>(col_std);
      scale_(c) = (col_std > static_cast<double>(eps_))
                      ? static_cast<Scalar>(col_std)
                      : Scalar{1};
    }

    fitted_ = true;
    return *this;
  }

  StandardScalerT &fit(const TensorType &X) {
    MatrixType tmp(X.rows(), X.cols());
    if (!X.empty()) {
      tmp = X.const_view();
    }
    return fit(tmp);
  }

  MatrixType transform(const Eigen::Ref<const MatrixType> &X) const {
    ensure_fitted("StandardScaler::transform");
    validate_cols(X.cols(), "StandardScaler::transform");

    MatrixType out(X.rows(), X.cols());
    if (X.rows() == 0) {
      return out;
    }
    out = ((X.array().rowwise() - mean_.array()).rowwise() / scale_.array())
              .matrix();
    return out;
  }

  TensorType transform(const TensorType &X) const {
    MatrixType tmp(X.rows(), X.cols());
    if (!X.empty()) {
      tmp = X.const_view();
    }
    return TensorType::from_matrix(transform(tmp), false);
  }

  MatrixType fit_transform(const Eigen::Ref<const MatrixType> &X) {
    fit(X);
    return transform(X);
  }

  TensorType fit_transform(const TensorType &X) {
    fit(X);
    return transform(X);
  }

  MatrixType
  inverse_transform(const Eigen::Ref<const MatrixType> &X_scaled) const {
    ensure_fitted("StandardScaler::inverse_transform");
    validate_cols(X_scaled.cols(), "StandardScaler::inverse_transform");

    MatrixType out(X_scaled.rows(), X_scaled.cols());
    if (X_scaled.rows() == 0) {
      return out;
    }
    out = ((X_scaled.array().rowwise() * scale_.array()).rowwise() +
           mean_.array())
              .matrix();
    return out;
  }

  bool is_fitted() const noexcept { return fitted_; }
  Eigen::Index num_features() const noexcept {
    return fitted_ ? mean_.cols() : 0;
  }
  Scalar eps() const noexcept { return eps_; }

  const RowVectorType &mean() const {
    ensure_fitted("StandardScaler::mean");
    return mean_;
  }

  const RowVectorType &std_dev() const {
    ensure_fitted("StandardScaler::std_dev");
    return std_;
  }

  const RowVectorType &scale() const {
    ensure_fitted("StandardScaler::scale");
    return scale_;
  }

private:
  void ensure_fitted(const char *caller) const {
    if (!fitted_) {
      throw std::logic_error(std::string("data::") + caller +
                             ": debes llamar a fit() antes de usar el scaler.");
    }
  }

  void validate_cols(Eigen::Index cols, const char *caller) const {
    if (cols != mean_.cols()) {
      throw std::invalid_argument(
          std::string("data::") + caller + ": número de columnas (" +
          std::to_string(cols) + ") distinto de num_features (" +
          std::to_string(mean_.cols()) + ").");
    }
  }

  Scalar eps_;
  bool fitted_ = false;
  RowVectorType mean_;
  RowVectorType std_;
  RowVectorType scale_;
};

// Escalado lineal por columna al rango [feature_min, feature_max]
template <typename Scalar> class MinMaxScalerT {
  static_assert(is_supported_scalar_v<Scalar>,
                "myelin::data solo soporta float y double.");

public:
  using MatrixType = MatrixT<Scalar>;
  using RowVectorType = RowVectorT<Scalar>;
  using TensorType = TensorT<Scalar>;

  explicit MinMaxScalerT(Scalar feature_min = Scalar{0},
                         Scalar feature_max = Scalar{1},
                         Scalar eps = static_cast<Scalar>(1e-12))
      : feature_min_(feature_min), feature_max_(feature_max), eps_(eps) {
    if (!std::isfinite(feature_min_) || !std::isfinite(feature_max_) ||
        feature_min_ >= feature_max_) {
      throw std::invalid_argument(
          "data::MinMaxScaler: se requiere feature_min < feature_max "
          "(finitos).");
    }
    if (!std::isfinite(eps_) || eps_ <= Scalar{0}) {
      throw std::invalid_argument(
          "data::MinMaxScaler: eps debe ser finito y > 0.");
    }
  }

  MinMaxScalerT &fit(const Eigen::Ref<const MatrixType> &X) {
    if (X.rows() == 0 || X.cols() == 0) {
      throw std::invalid_argument(
          "data::MinMaxScaler::fit: X debe contener al menos un elemento.");
    }

    data_min_ = X.colwise().minCoeff();
    data_max_ = X.colwise().maxCoeff();
    data_range_ = data_max_ - data_min_;
    fitted_ = true;
    return *this;
  }

  MinMaxScalerT &fit(const TensorType &X) {
    MatrixType tmp(X.rows(), X.cols());
    if (!X.empty()) {
      tmp = X.const_view();
    }
    return fit(tmp);
  }

  MatrixType transform(const Eigen::Ref<const MatrixType> &X) const {
    ensure_fitted("MinMaxScaler::transform");
    validate_cols(X.cols(), "MinMaxScaler::transform");

    const Eigen::Index n_rows = X.rows();
    const Eigen::Index n_cols = X.cols();
    MatrixType out(n_rows, n_cols);
    if (n_rows == 0) {
      return out;
    }

    const Scalar target_span = feature_max_ - feature_min_;
    for (Eigen::Index c = 0; c < n_cols; ++c) {
      const Scalar span = data_range_(c);
      if (span <= eps_) {
        out.col(c).setConstant(feature_min_);
      } else {
        const Scalar factor = target_span / span;
        out.col(c) =
            ((X.col(c).array() - data_min_(c)) * factor + feature_min_)
                .matrix();
      }
    }
    return out;
  }

  TensorType transform(const TensorType &X) const {
    MatrixType tmp(X.rows(), X.cols());
    if (!X.empty()) {
      tmp = X.const_view();
    }
    return TensorType::from_matrix(transform(tmp), false);
  }

  MatrixType fit_transform(const Eigen::Ref<const MatrixType> &X) {
    fit(X);
    return transform(X);
  }

  TensorType fit_transform(const TensorType &X) {
    fit(X);
    return transform(X);
  }

  MatrixType
  inverse_transform(const Eigen::Ref<const MatrixType> &X_scaled) const {
    ensure_fitted("MinMaxScaler::inverse_transform");
    validate_cols(X_scaled.cols(), "MinMaxScaler::inverse_transform");

    const Eigen::Index n_rows = X_scaled.rows();
    const Eigen::Index n_cols = X_scaled.cols();
    MatrixType out(n_rows, n_cols);
    if (n_rows == 0) {
      return out;
    }

    const Scalar inv_target_span = Scalar{1} / (feature_max_ - feature_min_);
    for (Eigen::Index c = 0; c < n_cols; ++c) {
      const Scalar span = data_range_(c);
      if (span <= eps_) {
        out.col(c).setConstant(data_min_(c));
      } else {
        const Scalar factor = span * inv_target_span;
        out.col(c) =
            ((X_scaled.col(c).array() - feature_min_) * factor + data_min_(c))
                .matrix();
      }
    }
    return out;
  }

  bool is_fitted() const noexcept { return fitted_; }
  Eigen::Index num_features() const noexcept {
    return fitted_ ? data_min_.cols() : 0;
  }
  Scalar feature_min() const noexcept { return feature_min_; }
  Scalar feature_max() const noexcept { return feature_max_; }

  const RowVectorType &data_min() const {
    ensure_fitted("MinMaxScaler::data_min");
    return data_min_;
  }

  const RowVectorType &data_max() const {
    ensure_fitted("MinMaxScaler::data_max");
    return data_max_;
  }

private:
  void ensure_fitted(const char *caller) const {
    if (!fitted_) {
      throw std::logic_error(std::string("data::") + caller +
                             ": debes llamar a fit() antes de usar el scaler.");
    }
  }

  void validate_cols(Eigen::Index cols, const char *caller) const {
    if (cols != data_min_.cols()) {
      throw std::invalid_argument(
          std::string("data::") + caller + ": número de columnas (" +
          std::to_string(cols) + ") distinto de num_features (" +
          std::to_string(data_min_.cols()) + ").");
    }
  }

  Scalar feature_min_;
  Scalar feature_max_;
  Scalar eps_;
  bool fitted_ = false;
  RowVectorType data_min_;
  RowVectorType data_max_;
  RowVectorType data_range_;
};

using StandardScalerf = StandardScalerT<float>;
using StandardScalerd = StandardScalerT<double>;
using StandardScaler = StandardScalerf;

using MinMaxScalerf = MinMaxScalerT<float>;
using MinMaxScalerd = MinMaxScalerT<double>;
using MinMaxScaler = MinMaxScalerf;

} // namespace myelin::data
