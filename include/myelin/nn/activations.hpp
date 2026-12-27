#pragma once

#include <cmath>
#include <stdexcept>
#include <string>

#include <myelin/autograd/autograd.hpp>
#include <myelin/nn/module.hpp>

namespace myelin::nn {

template <typename Scalar> class ReLUT : public ModuleT<Scalar> {
public:
  using TensorType = typename ModuleT<Scalar>::TensorType;

  TensorType forward(const TensorType &input) override {
    return myelin::relu(input);
  }

  std::string name() const override { return "ReLU"; }
};

template <typename Scalar> class LeakyReLUT : public ModuleT<Scalar> {
public:
  using TensorType = typename ModuleT<Scalar>::TensorType;

  explicit LeakyReLUT(Scalar alpha = kDefaultLeakyAlpha<Scalar>)
      : alpha_(alpha) {
    if (!std::isfinite(alpha_) || alpha_ < Scalar{0}) {
      throw std::invalid_argument(
          "nn::LeakyReLU: alpha debe ser finito y >= 0.");
    }
  }

  TensorType forward(const TensorType &input) override {
    return myelin::leaky_relu(input, alpha_);
  }

  Scalar alpha() const noexcept { return alpha_; }
  std::string name() const override { return "LeakyReLU"; }

private:
  Scalar alpha_;
};

template <typename Scalar> class SigmoidT : public ModuleT<Scalar> {
public:
  using TensorType = typename ModuleT<Scalar>::TensorType;

  TensorType forward(const TensorType &input) override {
    return myelin::sigmoid(input);
  }

  std::string name() const override { return "Sigmoid"; }
};

template <typename Scalar> class TanhT : public ModuleT<Scalar> {
public:
  using TensorType = typename ModuleT<Scalar>::TensorType;

  TensorType forward(const TensorType &input) override {
    return myelin::tanh(input);
  }

  std::string name() const override { return "Tanh"; }
};

template <typename Scalar> class SoftmaxT : public ModuleT<Scalar> {
public:
  using TensorType = typename ModuleT<Scalar>::TensorType;

  TensorType forward(const TensorType &input) override {
    return myelin::softmax(input);
  }

  std::string name() const override { return "Softmax"; }
};

using ReLUf = ReLUT<float>;
using ReLUd = ReLUT<double>;
using ReLU = ReLUf;

using LeakyReLUf = LeakyReLUT<float>;
using LeakyReLUd = LeakyReLUT<double>;
using LeakyReLU = LeakyReLUf;

using Sigmoidf = SigmoidT<float>;
using Sigmoidd = SigmoidT<double>;
using Sigmoid = Sigmoidf;

using Tanhf = TanhT<float>;
using Tanhd = TanhT<double>;
using Tanh = Tanhf;

using Softmaxf = SoftmaxT<float>;
using Softmaxd = SoftmaxT<double>;
using Softmax = Softmaxf;

} // namespace myelin::nn
