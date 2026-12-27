#pragma once

#include <cstddef>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

#include <myelin/nn/module.hpp>

namespace myelin::nn {

template <typename Scalar> class SequentialT : public ModuleT<Scalar> {
public:
  using Base = ModuleT<Scalar>;
  using ModuleType = ModuleT<Scalar>;
  using TensorType = typename Base::TensorType;

  SequentialT() = default;

  explicit SequentialT(std::vector<std::shared_ptr<ModuleType>> layers) {
    layers_.reserve(layers.size());
    for (auto &layer : layers) {
      add(std::move(layer));
    }
  }

  SequentialT &add(std::shared_ptr<ModuleType> layer) {
    if (!layer) {
      throw std::invalid_argument(
          "nn::Sequential::add: no se admite una capa nula.");
    }
    layer->train(this->is_training());
    layers_.push_back(std::move(layer));
    return *this;
  }

  template <typename Layer, typename... Args>
  SequentialT &emplace(Args &&...args) {
    static_assert(std::is_base_of_v<ModuleType, Layer>,
                  "nn::Sequential::emplace requiere una subclase de ModuleT.");
    return add(std::make_shared<Layer>(std::forward<Args>(args)...));
  }

  TensorType forward(const TensorType &input) override {
    TensorType x = input;
    for (const auto &layer : layers_) {
      x = layer->forward(x);
    }
    return x;
  }

  std::vector<TensorType> parameters() const override {
    std::vector<TensorType> params;
    std::unordered_set<const void *> seen;
    for (const auto &layer : layers_) {
      for (auto &p : layer->parameters()) {
        if (p.impl() && seen.insert(p.impl().get()).second) {
          params.push_back(std::move(p));
        }
      }
    }
    return params;
  }

  void train(bool mode = true) override {
    this->training_ = mode;
    for (auto &layer : layers_) {
      layer->train(mode);
    }
  }

  std::size_t size() const noexcept { return layers_.size(); }
  bool empty() const noexcept { return layers_.empty(); }

  std::shared_ptr<ModuleType> at(std::size_t idx) const {
    if (idx >= layers_.size()) {
      throw std::out_of_range("nn::Sequential::at: índice fuera de rango.");
    }
    return layers_[idx];
  }

  std::shared_ptr<ModuleType> operator[](std::size_t idx) const {
    return at(idx);
  }

  const std::vector<std::shared_ptr<ModuleType>> &layers() const noexcept {
    return layers_;
  }

  std::string name() const override { return "Sequential"; }

  std::string summary() const {
    std::ostringstream oss;
    oss << "Sequential (\n";
    for (std::size_t i = 0; i < layers_.size(); ++i) {
      oss << "  [" << i << "] " << layers_[i]->name()
          << " (params: " << layers_[i]->num_parameters() << ")\n";
    }
    oss << ") | Total params: " << this->num_parameters() << "\n";
    return oss.str();
  }

private:
  std::vector<std::shared_ptr<ModuleType>> layers_;
};

using Sequentialf = SequentialT<float>;
using Sequentiald = SequentialT<double>;
using Sequential = Sequentialf;

} // namespace myelin::nn
