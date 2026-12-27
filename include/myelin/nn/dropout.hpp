#pragma once

#include <cmath>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

#include <myelin/autograd/autograd.hpp>
#include <myelin/nn/module.hpp>

namespace myelin::nn {

// Inverted Dropout: escala por 1 / (1 - p) en train(), identidad en eval()
template <typename Scalar> class DropoutT : public ModuleT<Scalar> {
public:
  using Base = ModuleT<Scalar>;
  using TensorType = typename Base::TensorType;
  using MatrixType = typename Base::MatrixType;

  explicit DropoutT(Scalar p = static_cast<Scalar>(0.5)) : p_(p) {
    if (!std::isfinite(p_) || p_ < Scalar{0} || p_ >= Scalar{1}) {
      throw std::invalid_argument(
          "nn::Dropout: la probabilidad p debe ser finita y estar en [0, 1).");
    }
  }

  TensorType forward(const TensorType &input) override {
    if (!input.is_cpu()) {
      throw std::runtime_error(
          "nn::Dropout::forward: el tensor de entrada debe estar en CPU.");
    }

    if (!this->is_training() || p_ == Scalar{0} || input.empty()) {
      return input;
    }

    const double keep_prob = 1.0 - static_cast<double>(p_);
    const Scalar scale = static_cast<Scalar>(1.0 / keep_prob);
    std::bernoulli_distribution keep_dist(keep_prob);
    auto &rng = default_rng();

    MatrixType mask_mat(input.rows(), input.cols());
    for (Eigen::Index r = 0; r < input.rows(); ++r) {
      for (Eigen::Index c = 0; c < input.cols(); ++c) {
        mask_mat(r, c) = keep_dist(rng) ? scale : Scalar{0};
      }
    }

    TensorType mask = TensorType::from_matrix(std::move(mask_mat), false);
    return input * mask;
  }

  Scalar drop_prob() const noexcept { return p_; }

  std::string name() const override {
    std::ostringstream oss;
    oss << "Dropout(p=" << p_ << ")";
    return oss.str();
  }

private:
  Scalar p_;
};

using Dropoutf = DropoutT<float>;
using Dropoutd = DropoutT<double>;
using Dropout = Dropoutf;

} // namespace myelin::nn
