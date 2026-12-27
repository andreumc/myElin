#pragma once

#include <cmath>
#include <cstddef>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <myelin/autograd/no_grad.hpp>
#include <myelin/nn/module.hpp>

namespace myelin::nn {

namespace norm_detail {

template <typename Scalar>
using Array2D = Eigen::Array<Scalar, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

template <typename Scalar>
using RowArray = Eigen::Array<Scalar, 1, Eigen::Dynamic, Eigen::RowMajor>;

template <typename Scalar>
using ColArray = Eigen::Array<Scalar, Eigen::Dynamic, 1>;

} // namespace norm_detail

// Normalización por lote 1D sobre entradas (N, C):
// - En train() usa media/varianza del lote y actualiza running_mean/running_var
// - En eval() (si track_running_stats=true) usa las estadísticas acumuladas
template <typename Scalar>
class BatchNorm1dT : public ModuleT<Scalar> {
public:
  using Base = ModuleT<Scalar>;
  using TensorType = typename Base::TensorType;
  using MatrixType = typename Base::MatrixType;
  using RowVectorType = RowVectorT<Scalar>;

  explicit BatchNorm1dT(Eigen::Index num_features, Scalar eps = static_cast<Scalar>(1e-5),
                        Scalar momentum = static_cast<Scalar>(0.1), bool affine = true, bool track_running_stats = true)
      : num_features_(num_features), eps_(eps), momentum_(momentum), affine_(affine),
        track_running_stats_(track_running_stats) {
    if (num_features_ <= 0) {
      throw std::invalid_argument("nn::BatchNorm1d: num_features debe ser > 0.");
    }
    if (!std::isfinite(eps_) || eps_ <= Scalar{0}) {
      throw std::invalid_argument("nn::BatchNorm1d: eps debe ser finito y > 0.");
    }
    if (!std::isfinite(momentum_) || momentum_ < Scalar{0} || momentum_ > Scalar{1}) {
      throw std::invalid_argument("nn::BatchNorm1d: momentum debe ser finito y estar en [0, 1].");
    }

    if (affine_) {
      weight_.emplace(TensorType::ones(1, num_features_, true));
      bias_.emplace(TensorType::zeros(1, num_features_, true));
    }

    if (track_running_stats_) {
      running_mean_ = RowVectorType::Zero(num_features_);
      running_var_ = RowVectorType::Ones(num_features_);
    }
  }

  TensorType forward(const TensorType& input) override {
    if (!input.is_cpu()) {
      throw std::runtime_error("nn::BatchNorm1d::forward: el tensor de entrada debe estar en CPU.");
    }
    if (input.cols() != num_features_) {
      throw std::invalid_argument("nn::BatchNorm1d::forward: número de columnas (" + std::to_string(input.cols()) +
                                  ") distinto de num_features (" + std::to_string(num_features_) + ").");
    }

    const Eigen::Index n_rows = input.rows();
    const bool use_batch_stats = this->is_training() || !track_running_stats_;

    if (n_rows == 0) {
      return TensorType::zeros(0, num_features_, false);
    }
    if (this->is_training() && n_rows < 2) {
      throw std::invalid_argument("nn::BatchNorm1d::forward: en modo train() se requieren al menos 2 "
                                  "muestras por lote.");
    }

    using Array2D = norm_detail::Array2D<Scalar>;
    using RowArray = norm_detail::RowArray<Scalar>;

    const Array2D x_arr = input.const_view().array();
    RowArray inv_std(1, num_features_);
    Array2D x_hat(n_rows, num_features_);

    if (use_batch_stats) {
      const RowArray mean = x_arr.colwise().mean();
      const Array2D x_centered = x_arr.rowwise() - mean;
      const RowArray var_biased = x_centered.square().colwise().mean();
      inv_std = Scalar{1} / (var_biased + eps_).sqrt();
      x_hat = x_centered.rowwise() * inv_std;

      if (this->is_training() && track_running_stats_) {
        const Scalar bessel = static_cast<Scalar>(n_rows) / static_cast<Scalar>(n_rows - 1);
        const RowArray var_unbiased = var_biased * bessel;
        const Scalar keep = Scalar{1} - momentum_;
        running_mean_.array() = keep * running_mean_.array() + momentum_ * mean;
        running_var_.array() = keep * running_var_.array() + momentum_ * var_unbiased;
        ++num_batches_tracked_;
      }
    } else {
      const RowArray r_mean = running_mean_.array();
      const RowArray r_var = running_var_.array();
      inv_std = Scalar{1} / (r_var + eps_).sqrt();
      x_hat = (x_arr.rowwise() - r_mean).rowwise() * inv_std;
    }

    MatrixType res(n_rows, num_features_);
    if (affine_) {
      const RowArray gamma = weight_->const_view().row(0).array();
      const RowArray beta = bias_->const_view().row(0).array();
      res = ((x_hat.rowwise() * gamma).rowwise() + beta).matrix();
    } else {
      res = x_hat.matrix();
    }

    TensorType out = TensorType::from_matrix(std::move(res), false);

    const bool need_grad = is_grad_enabled() &&
                           (input.requires_grad() || (affine_ && (weight_->requires_grad() || bias_->requires_grad())));

    if (need_grad) {
      std::vector<std::shared_ptr<typename TensorType::Impl>> parents;
      parents.reserve(affine_ ? 3 : 1);
      parents.push_back(input.impl());
      if (affine_) {
        parents.push_back(weight_->impl());
        parents.push_back(bias_->impl());
      }

      std::optional<TensorType> w_opt = weight_;
      std::optional<TensorType> b_opt = bias_;
      const bool affine_flag = affine_;

      out.set_autograd(
          "BatchNorm1d", std::move(parents),
          [in = input, w_opt = std::move(w_opt), b_opt = std::move(b_opt), x_hat_saved = std::move(x_hat),
           inv_std_saved = std::move(inv_std), use_batch_stats, affine_flag](const MatrixType& grad_out) mutable {
            const Array2D dy = grad_out.array();
            const Eigen::Index n = grad_out.rows();

            if (affine_flag) {
              if (b_opt->requires_grad()) {
                MatrixType d_beta(1, grad_out.cols());
                d_beta = grad_out.colwise().sum();
                b_opt->accumulate_grad(d_beta);
              }
              if (w_opt->requires_grad()) {
                MatrixType d_gamma(1, grad_out.cols());
                d_gamma = (dy * x_hat_saved).colwise().sum().matrix();
                w_opt->accumulate_grad(d_gamma);
              }
            }

            if (!in.requires_grad()) {
              return;
            }

            const Array2D d_xhat = affine_flag ? Array2D(dy.rowwise() * w_opt->const_view().row(0).array()) : dy;

            if (use_batch_stats) {
              const RowArray sum_dxhat = d_xhat.colwise().sum();
              const RowArray sum_dxhat_xhat = (d_xhat * x_hat_saved).colwise().sum();
              const Scalar inv_n = Scalar{1} / static_cast<Scalar>(n);
              const RowArray scale = inv_std_saved * inv_n;

              Array2D dx_arr = (static_cast<Scalar>(n) * d_xhat).rowwise() - sum_dxhat;
              dx_arr -= x_hat_saved.rowwise() * sum_dxhat_xhat;
              const MatrixType dx = (dx_arr.rowwise() * scale).matrix();
              in.accumulate_grad(dx);
            } else {
              const MatrixType dx = (d_xhat.rowwise() * inv_std_saved).matrix();
              in.accumulate_grad(dx);
            }
          });
    }

    return out;
  }

  std::vector<TensorType> parameters() const override {
    if (affine_) {
      return {*weight_, *bias_};
    }
    return {};
  }

  std::vector<MatrixType> buffers() const override {
    if (!track_running_stats_) {
      return {};
    }
    MatrixType r_mean = running_mean_;
    MatrixType r_var = running_var_;
    return {std::move(r_mean), std::move(r_var)};
  }

  void set_buffers(const std::vector<MatrixType>& bufs) override {
    if (!track_running_stats_) {
      if (!bufs.empty()) {
        throw std::invalid_argument("nn::BatchNorm1d::set_buffers: track_running_stats está desactivado.");
      }
      return;
    }
    if (bufs.size() != 2 || bufs[0].rows() != 1 || bufs[0].cols() != num_features_ || bufs[1].rows() != 1 ||
        bufs[1].cols() != num_features_) {
      throw std::invalid_argument("nn::BatchNorm1d::set_buffers: se esperan 2 matrices (1, num_features).");
    }
    running_mean_ = bufs[0].row(0);
    running_var_ = bufs[1].row(0);
  }

  void reset_running_stats() {
    if (track_running_stats_) {
      running_mean_.setZero();
      running_var_.setOnes();
      num_batches_tracked_ = 0;
    }
  }

  Eigen::Index num_features() const noexcept { return num_features_; }
  Scalar eps() const noexcept { return eps_; }
  Scalar momentum() const noexcept { return momentum_; }
  bool has_affine() const noexcept { return affine_; }
  bool tracks_running_stats() const noexcept { return track_running_stats_; }
  std::size_t num_batches_tracked() const noexcept { return num_batches_tracked_; }

  const RowVectorType& running_mean() const {
    if (!track_running_stats_) {
      throw std::logic_error("nn::BatchNorm1d::running_mean: track_running_stats está "
                             "desactivado.");
    }
    return running_mean_;
  }

  const RowVectorType& running_var() const {
    if (!track_running_stats_) {
      throw std::logic_error("nn::BatchNorm1d::running_var: track_running_stats está "
                             "desactivado.");
    }
    return running_var_;
  }

  TensorType& weight() {
    if (!affine_) {
      throw std::logic_error("nn::BatchNorm1d::weight: la capa fue creada con affine=false.");
    }
    return *weight_;
  }

  const TensorType& weight() const {
    if (!affine_) {
      throw std::logic_error("nn::BatchNorm1d::weight: la capa fue creada con affine=false.");
    }
    return *weight_;
  }

  TensorType& bias() {
    if (!affine_) {
      throw std::logic_error("nn::BatchNorm1d::bias: la capa fue creada con affine=false.");
    }
    return *bias_;
  }

  const TensorType& bias() const {
    if (!affine_) {
      throw std::logic_error("nn::BatchNorm1d::bias: la capa fue creada con affine=false.");
    }
    return *bias_;
  }

  std::string name() const override { return "BatchNorm1d(" + std::to_string(num_features_) + ")"; }

private:
  Eigen::Index num_features_;
  Scalar eps_;
  Scalar momentum_;
  bool affine_;
  bool track_running_stats_;
  std::optional<TensorType> weight_;
  std::optional<TensorType> bias_;
  RowVectorType running_mean_;
  RowVectorType running_var_;
  std::size_t num_batches_tracked_ = 0;
};

// Normalización por capa sobre la última dimensión de entradas (N, C):
// normaliza cada muestra de forma independiente (idéntico en train y eval).
template <typename Scalar>
class LayerNormT : public ModuleT<Scalar> {
public:
  using Base = ModuleT<Scalar>;
  using TensorType = typename Base::TensorType;
  using MatrixType = typename Base::MatrixType;

  explicit LayerNormT(Eigen::Index num_features, Scalar eps = static_cast<Scalar>(1e-5), bool elementwise_affine = true)
      : num_features_(num_features), eps_(eps), elementwise_affine_(elementwise_affine) {
    if (num_features_ <= 0) {
      throw std::invalid_argument("nn::LayerNorm: num_features debe ser > 0.");
    }
    if (!std::isfinite(eps_) || eps_ <= Scalar{0}) {
      throw std::invalid_argument("nn::LayerNorm: eps debe ser finito y > 0.");
    }

    if (elementwise_affine_) {
      weight_.emplace(TensorType::ones(1, num_features_, true));
      bias_.emplace(TensorType::zeros(1, num_features_, true));
    }
  }

  TensorType forward(const TensorType& input) override {
    if (!input.is_cpu()) {
      throw std::runtime_error("nn::LayerNorm::forward: el tensor de entrada debe estar en CPU.");
    }
    if (input.cols() != num_features_) {
      throw std::invalid_argument("nn::LayerNorm::forward: número de columnas (" + std::to_string(input.cols()) +
                                  ") distinto de num_features (" + std::to_string(num_features_) + ").");
    }

    const Eigen::Index n_rows = input.rows();
    if (n_rows == 0) {
      return TensorType::zeros(0, num_features_, false);
    }

    using Array2D = norm_detail::Array2D<Scalar>;
    using RowArray = norm_detail::RowArray<Scalar>;
    using ColArray = norm_detail::ColArray<Scalar>;

    const Array2D x_arr = input.const_view().array();
    const ColArray mean = x_arr.rowwise().mean();
    const Array2D x_centered = x_arr.colwise() - mean;
    const ColArray var = x_centered.square().rowwise().mean();
    ColArray inv_std = Scalar{1} / (var + eps_).sqrt();
    Array2D x_hat = x_centered.colwise() * inv_std;

    MatrixType res(n_rows, num_features_);
    if (elementwise_affine_) {
      const RowArray gamma = weight_->const_view().row(0).array();
      const RowArray beta = bias_->const_view().row(0).array();
      res = ((x_hat.rowwise() * gamma).rowwise() + beta).matrix();
    } else {
      res = x_hat.matrix();
    }

    TensorType out = TensorType::from_matrix(std::move(res), false);

    const bool need_grad =
        is_grad_enabled() &&
        (input.requires_grad() || (elementwise_affine_ && (weight_->requires_grad() || bias_->requires_grad())));

    if (need_grad) {
      std::vector<std::shared_ptr<typename TensorType::Impl>> parents;
      parents.reserve(elementwise_affine_ ? 3 : 1);
      parents.push_back(input.impl());
      if (elementwise_affine_) {
        parents.push_back(weight_->impl());
        parents.push_back(bias_->impl());
      }

      std::optional<TensorType> w_opt = weight_;
      std::optional<TensorType> b_opt = bias_;
      const bool affine_flag = elementwise_affine_;

      out.set_autograd("LayerNorm", std::move(parents),
                       [in = input, w_opt = std::move(w_opt), b_opt = std::move(b_opt), x_hat_saved = std::move(x_hat),
                        inv_std_saved = std::move(inv_std), affine_flag](const MatrixType& grad_out) mutable {
                         const Array2D dy = grad_out.array();
                         const Eigen::Index c_dim = grad_out.cols();

                         if (affine_flag) {
                           if (b_opt->requires_grad()) {
                             MatrixType d_beta(1, c_dim);
                             d_beta = grad_out.colwise().sum();
                             b_opt->accumulate_grad(d_beta);
                           }
                           if (w_opt->requires_grad()) {
                             MatrixType d_gamma(1, c_dim);
                             d_gamma = (dy * x_hat_saved).colwise().sum().matrix();
                             w_opt->accumulate_grad(d_gamma);
                           }
                         }

                         if (!in.requires_grad()) {
                           return;
                         }

                         const Array2D d_xhat =
                             affine_flag ? Array2D(dy.rowwise() * w_opt->const_view().row(0).array()) : dy;

                         const ColArray sum_dxhat = d_xhat.rowwise().sum();
                         const ColArray sum_dxhat_xhat = (d_xhat * x_hat_saved).rowwise().sum();
                         const Scalar inv_c = Scalar{1} / static_cast<Scalar>(c_dim);
                         const ColArray scale = inv_std_saved * inv_c;

                         Array2D dx_arr = (static_cast<Scalar>(c_dim) * d_xhat).colwise() - sum_dxhat;
                         dx_arr -= x_hat_saved.colwise() * sum_dxhat_xhat;
                         const MatrixType dx = (dx_arr.colwise() * scale).matrix();
                         in.accumulate_grad(dx);
                       });
    }

    return out;
  }

  std::vector<TensorType> parameters() const override {
    if (elementwise_affine_) {
      return {*weight_, *bias_};
    }
    return {};
  }

  Eigen::Index num_features() const noexcept { return num_features_; }
  Scalar eps() const noexcept { return eps_; }
  bool has_affine() const noexcept { return elementwise_affine_; }

  TensorType& weight() {
    if (!elementwise_affine_) {
      throw std::logic_error("nn::LayerNorm::weight: la capa fue creada con "
                             "elementwise_affine=false.");
    }
    return *weight_;
  }

  const TensorType& weight() const {
    if (!elementwise_affine_) {
      throw std::logic_error("nn::LayerNorm::weight: la capa fue creada con "
                             "elementwise_affine=false.");
    }
    return *weight_;
  }

  TensorType& bias() {
    if (!elementwise_affine_) {
      throw std::logic_error("nn::LayerNorm::bias: la capa fue creada con "
                             "elementwise_affine=false.");
    }
    return *bias_;
  }

  const TensorType& bias() const {
    if (!elementwise_affine_) {
      throw std::logic_error("nn::LayerNorm::bias: la capa fue creada con "
                             "elementwise_affine=false.");
    }
    return *bias_;
  }

  std::string name() const override { return "LayerNorm(" + std::to_string(num_features_) + ")"; }

private:
  Eigen::Index num_features_;
  Scalar eps_;
  bool elementwise_affine_;
  std::optional<TensorType> weight_;
  std::optional<TensorType> bias_;
};

using BatchNorm1df = BatchNorm1dT<float>;
using BatchNorm1dd = BatchNorm1dT<double>;
using BatchNorm1d = BatchNorm1df;

using LayerNormf = LayerNormT<float>;
using LayerNormd = LayerNormT<double>;
using LayerNorm = LayerNormf;

} // namespace myelin::nn
