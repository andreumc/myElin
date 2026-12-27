#pragma once

#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <myelin/autograd/tensor.hpp>

namespace myelin::nn {

// Generador PRNG thread-local para inicialización de pesos y capas estocásticas
inline std::mt19937_64& default_rng() {
  thread_local std::mt19937_64 rng(42ULL);
  return rng;
}

inline void manual_seed(std::uint64_t seed) {
  default_rng().seed(seed);
}

// Clase base para todas las capas y contenedores diferenciables de myelin::nn
template <typename Scalar>
class ModuleT {
  static_assert(is_supported_scalar_v<Scalar>, "myelin::nn solo soporta float y double.");

public:
  using TensorType = TensorT<Scalar>;
  using MatrixType = MatrixT<Scalar>;

  virtual ~ModuleT() = default;

  virtual TensorType forward(const TensorType& input) = 0;

  TensorType operator()(const TensorType& input) { return forward(input); }

  virtual std::vector<TensorType> parameters() const { return {}; }

  virtual std::vector<MatrixType> buffers() const { return {}; }

  virtual void set_buffers(const std::vector<MatrixType>& bufs) {
    if (!bufs.empty()) {
      throw std::invalid_argument("nn::Module::set_buffers: este módulo no contiene buffers.");
    }
  }

  virtual void train(bool mode = true) { training_ = mode; }

  void eval() { train(false); }

  bool is_training() const noexcept { return training_; }

  void zero_grad() {
    for (auto& p : parameters()) {
      p.zero_grad();
    }
  }

  std::size_t num_parameters() const {
    std::size_t total = 0;
    for (const auto& p : parameters()) {
      total += static_cast<std::size_t>(p.size());
    }
    return total;
  }

  virtual std::string name() const { return "Module"; }

protected:
  bool training_ = true;
};

using Modulef = ModuleT<float>;
using Moduled = ModuleT<double>;
using Module = Modulef;

} // namespace myelin::nn
