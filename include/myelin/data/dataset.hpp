#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include <myelin/autograd/tensor.hpp>

namespace myelin::data {

template <typename Scalar> struct BatchT {
  static_assert(is_supported_scalar_v<Scalar>,
                "myelin::data solo soporta float y double.");

  TensorT<Scalar> inputs;
  TensorT<Scalar> targets;

  Eigen::Index size() const { return inputs.rows(); }
  bool empty() const { return inputs.rows() == 0; }
};

template <typename Scalar> class DatasetT {
  static_assert(is_supported_scalar_v<Scalar>,
                "myelin::data solo soporta float y double.");

public:
  using BatchType = BatchT<Scalar>;

  virtual ~DatasetT() = default;

  virtual std::size_t size() const = 0;
  virtual Eigen::Index input_dim() const = 0;
  virtual Eigen::Index target_dim() const = 0;
  virtual BatchType
  get_batch(const std::vector<Eigen::Index> &indices) const = 0;

  bool empty() const { return size() == 0; }
};

// Dataset en memoria respaldado por matrices RowMajor (X, Y)
template <typename Scalar> class TensorDatasetT : public DatasetT<Scalar> {
public:
  using Base = DatasetT<Scalar>;
  using MatrixType = MatrixT<Scalar>;
  using TensorType = TensorT<Scalar>;
  using BatchType = typename Base::BatchType;

  TensorDatasetT(MatrixType inputs, MatrixType targets)
      : inputs_(std::move(inputs)), targets_(std::move(targets)) {
    if (inputs_.rows() != targets_.rows()) {
      throw std::invalid_argument(
          "data::TensorDataset: inputs y targets deben tener el mismo número "
          "de filas.");
    }
  }

  TensorDatasetT(const TensorType &inputs, const TensorType &targets) {
    if (!inputs.is_cpu() || !targets.is_cpu()) {
      throw std::runtime_error(
          "data::TensorDataset: los tensores deben estar en CPU.");
    }
    if (inputs.rows() != targets.rows()) {
      throw std::invalid_argument(
          "data::TensorDataset: inputs y targets deben tener el mismo número "
          "de filas.");
    }
    inputs_.resize(inputs.rows(), inputs.cols());
    targets_.resize(targets.rows(), targets.cols());
    if (!inputs.empty()) {
      inputs_ = inputs.const_view();
    }
    if (!targets.empty()) {
      targets_ = targets.const_view();
    }
  }

  std::size_t size() const override {
    return static_cast<std::size_t>(inputs_.rows());
  }

  Eigen::Index input_dim() const override { return inputs_.cols(); }
  Eigen::Index target_dim() const override { return targets_.cols(); }

  BatchType
  get_batch(const std::vector<Eigen::Index> &indices) const override {
    const Eigen::Index n = static_cast<Eigen::Index>(indices.size());
    MatrixType bx(n, inputs_.cols());
    MatrixType by(n, targets_.cols());

    for (Eigen::Index i = 0; i < n; ++i) {
      const Eigen::Index idx = indices[static_cast<std::size_t>(i)];
      if (idx < 0 || idx >= inputs_.rows()) {
        throw std::out_of_range(
            "data::TensorDataset::get_batch: índice fuera de rango.");
      }
      if (inputs_.cols() > 0) {
        bx.row(i) = inputs_.row(idx);
      }
      if (targets_.cols() > 0) {
        by.row(i) = targets_.row(idx);
      }
    }

    return BatchType{TensorType::from_matrix(std::move(bx), false),
                     TensorType::from_matrix(std::move(by), false)};
  }

  const MatrixType &inputs() const noexcept { return inputs_; }
  const MatrixType &targets() const noexcept { return targets_; }

private:
  MatrixType inputs_;
  MatrixType targets_;
};

// Divide un TensorDataset en (train, val) de forma determinista
template <typename Scalar>
std::pair<TensorDatasetT<Scalar>, TensorDatasetT<Scalar>>
train_val_split(const TensorDatasetT<Scalar> &dataset, double val_ratio,
                bool shuffle = true, std::uint64_t seed = 42ULL) {
  if (!std::isfinite(val_ratio) || val_ratio <= 0.0 || val_ratio >= 1.0) {
    throw std::invalid_argument(
        "data::train_val_split: val_ratio debe ser finito y estar en (0, 1).");
  }
  const std::size_t total = dataset.size();
  if (total < 2) {
    throw std::invalid_argument(
        "data::train_val_split: el dataset debe tener al menos 2 muestras.");
  }

  std::size_t val_n = static_cast<std::size_t>(
      std::llround(val_ratio * static_cast<double>(total)));
  val_n = std::clamp<std::size_t>(val_n, 1, total - 1);
  const std::size_t train_n = total - val_n;

  std::vector<Eigen::Index> order(total);
  std::iota(order.begin(), order.end(), Eigen::Index{0});
  if (shuffle) {
    std::mt19937_64 rng(seed);
    std::shuffle(order.begin(), order.end(), rng);
  }

  std::vector<Eigen::Index> train_idx(
      order.begin(), order.begin() + static_cast<std::ptrdiff_t>(train_n));
  std::vector<Eigen::Index> val_idx(
      order.begin() + static_cast<std::ptrdiff_t>(train_n), order.end());

  auto train_batch = dataset.get_batch(train_idx);
  auto val_batch = dataset.get_batch(val_idx);

  return {TensorDatasetT<Scalar>(std::move(train_batch.inputs.matrix()),
                                 std::move(train_batch.targets.matrix())),
          TensorDatasetT<Scalar>(std::move(val_batch.inputs.matrix()),
                                 std::move(val_batch.targets.matrix()))};
}

using Batchf = BatchT<float>;
using Batchd = BatchT<double>;
using Batch = Batchf;

using Datasetf = DatasetT<float>;
using Datasetd = DatasetT<double>;
using Dataset = Datasetf;

using TensorDatasetf = TensorDatasetT<float>;
using TensorDatasetd = TensorDatasetT<double>;
using TensorDataset = TensorDatasetf;

} // namespace myelin::data
