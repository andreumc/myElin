#pragma once

#include <cmath>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <myelin/autograd/autograd.hpp>
#include <myelin/nn/module.hpp>

namespace myelin::nn {

enum class InitScheme {
  XavierUniform,
  XavierNormal,
  HeUniform,
  HeNormal,
  Zeros
};

template <typename Scalar> class LinearT : public ModuleT<Scalar> {
public:
  using Base = ModuleT<Scalar>;
  using TensorType = typename Base::TensorType;
  using MatrixType = typename Base::MatrixType;

  LinearT(Eigen::Index in_features, Eigen::Index out_features,
          bool use_bias = true, InitScheme init = InitScheme::HeUniform)
      : in_features_(in_features), out_features_(out_features),
        weight_(TensorType::from_matrix(
            init_weights(in_features, out_features, init), true)) {
    if (use_bias) {
      bias_.emplace(TensorType::zeros(1, out_features_, true));
    }
  }

  TensorType forward(const TensorType &input) override {
    if (!input.is_cpu()) {
      throw std::runtime_error(
          "nn::Linear::forward: el tensor de entrada debe estar en CPU.");
    }
    if (input.cols() != in_features_) {
      throw std::invalid_argument("nn::Linear::forward: número de columnas (" +
                                  std::to_string(input.cols()) +
                                  ") distinto de in_features (" +
                                  std::to_string(in_features_) + ").");
    }

    TensorType out = matmul(input, weight_);
    if (bias_.has_value()) {
      out = add_row_bias(out, *bias_);
    }
    return out;
  }

  std::vector<TensorType> parameters() const override {
    if (bias_.has_value()) {
      return {weight_, *bias_};
    }
    return {weight_};
  }

  std::string name() const override {
    return "Linear(" + std::to_string(in_features_) + " -> " +
           std::to_string(out_features_) +
           (bias_.has_value() ? ", bias=true)" : ", bias=false)");
  }

  Eigen::Index in_features() const noexcept { return in_features_; }
  Eigen::Index out_features() const noexcept { return out_features_; }
  bool has_bias() const noexcept { return bias_.has_value(); }

  TensorType &weight() noexcept { return weight_; }
  const TensorType &weight() const noexcept { return weight_; }

  TensorType &bias() {
    if (!bias_.has_value()) {
      throw std::logic_error("nn::Linear::bias: la capa fue creada sin bias.");
    }
    return *bias_;
  }

  const TensorType &bias() const {
    if (!bias_.has_value()) {
      throw std::logic_error("nn::Linear::bias: la capa fue creada sin bias.");
    }
    return *bias_;
  }

private:
  static MatrixType init_weights(Eigen::Index in_f, Eigen::Index out_f,
                                 InitScheme scheme) {
    if (in_f <= 0 || out_f <= 0) {
      throw std::invalid_argument(
          "nn::Linear: in_features y out_features deben ser > 0.");
    }

    MatrixType mat(in_f, out_f);
    if (scheme == InitScheme::Zeros) {
      mat.setZero();
      return mat;
    }

    auto &rng = default_rng();
    const double fan_in = static_cast<double>(in_f);
    const double fan_out = static_cast<double>(out_f);

    if (scheme == InitScheme::XavierUniform ||
        scheme == InitScheme::HeUniform) {
      const double limit = (scheme == InitScheme::XavierUniform)
                               ? std::sqrt(6.0 / (fan_in + fan_out))
                               : std::sqrt(6.0 / fan_in);
      std::uniform_real_distribution<double> dist(-limit, limit);
      for (Eigen::Index r = 0; r < in_f; ++r) {
        for (Eigen::Index c = 0; c < out_f; ++c) {
          mat(r, c) = static_cast<Scalar>(dist(rng));
        }
      }
      return mat;
    }

    const double stddev = (scheme == InitScheme::XavierNormal)
                              ? std::sqrt(2.0 / (fan_in + fan_out))
                              : std::sqrt(2.0 / fan_in);
    std::normal_distribution<double> dist(0.0, stddev);
    for (Eigen::Index r = 0; r < in_f; ++r) {
      for (Eigen::Index c = 0; c < out_f; ++c) {
        mat(r, c) = static_cast<Scalar>(dist(rng));
      }
    }
    return mat;
  }

  Eigen::Index in_features_;
  Eigen::Index out_features_;
  TensorType weight_;
  std::optional<TensorType> bias_;
};

using Linearf = LinearT<float>;
using Lineard = LinearT<double>;
using Linear = Linearf;

} // namespace myelin::nn
