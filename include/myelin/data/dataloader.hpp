#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <myelin/core/rng.hpp>
#include <myelin/data/dataset.hpp>

namespace myelin::data {

// Iterador de mini-batches sobre cualquier DatasetT<Scalar> con barajado
// determinista por época y soporte de range-based for.
template <typename Scalar>
class DataLoaderT {
  static_assert(is_supported_scalar_v<Scalar>, "myelin::data solo soporta float y double.");

public:
  using DatasetType = DatasetT<Scalar>;
  using BatchType = BatchT<Scalar>;

  class Iterator {
  public:
    Iterator(const DatasetType* dataset, std::shared_ptr<std::vector<Eigen::Index>> order, std::size_t batch_size,
             std::size_t batch_idx)
        : dataset_(dataset), order_(std::move(order)), batch_size_(batch_size), batch_idx_(batch_idx) {}

    BatchType operator*() const {
      const std::size_t start = batch_idx_ * batch_size_;
      const std::size_t end = std::min(start + batch_size_, order_->size());
      std::vector<Eigen::Index> slice(order_->begin() + static_cast<std::ptrdiff_t>(start),
                                      order_->begin() + static_cast<std::ptrdiff_t>(end));
      return dataset_->get_batch(slice);
    }

    Iterator& operator++() {
      ++batch_idx_;
      return *this;
    }

    bool operator==(const Iterator& other) const noexcept { return batch_idx_ == other.batch_idx_; }

    bool operator!=(const Iterator& other) const noexcept { return !(*this == other); }

  private:
    const DatasetType* dataset_;
    std::shared_ptr<std::vector<Eigen::Index>> order_;
    std::size_t batch_size_;
    std::size_t batch_idx_;
  };

  DataLoaderT(const DatasetType& dataset, std::size_t batch_size, bool shuffle = false, bool drop_last = false,
              std::uint64_t seed = 42ULL)
      : dataset_(dataset), batch_size_(batch_size), shuffle_(shuffle), drop_last_(drop_last), rng_(seed) {
    if (batch_size_ == 0) {
      throw std::invalid_argument("data::DataLoader: batch_size debe ser > 0.");
    }
  }

  std::size_t num_batches() const noexcept {
    const std::size_t n = dataset_.size();
    if (n == 0) {
      return 0;
    }
    if (drop_last_) {
      return n / batch_size_;
    }
    return (n + batch_size_ - 1) / batch_size_;
  }

  std::size_t batch_size() const noexcept { return batch_size_; }
  bool shuffle() const noexcept { return shuffle_; }
  bool drop_last() const noexcept { return drop_last_; }
  std::size_t epoch_count() const noexcept { return epoch_count_; }

  void reset_seed(std::uint64_t seed) {
    rng_.seed(seed);
    epoch_count_ = 0;
  }

  const std::mt19937_64 &rng() const noexcept { return rng_; }
  void set_rng(const std::mt19937_64 &rng) { rng_ = rng; }
  void set_epoch_count(std::size_t count) noexcept { epoch_count_ = count; }

  std::string rng_state() const { return serialize_prng(rng_); }
  void set_rng_state(const std::string &state) {
    rng_ = deserialize_prng(state);
  }

  Iterator begin() {
    const std::size_t n = dataset_.size();
    auto order = std::make_shared<std::vector<Eigen::Index>>(n);
    std::iota(order->begin(), order->end(), Eigen::Index{0});
    if (shuffle_ && n > 1) {
      std::shuffle(order->begin(), order->end(), rng_);
    }
    ++epoch_count_;
    return Iterator(&dataset_, std::move(order), batch_size_, 0);
  }

  Iterator end() const { return Iterator(&dataset_, nullptr, batch_size_, num_batches()); }

private:
  const DatasetType& dataset_;
  std::size_t batch_size_;
  bool shuffle_;
  bool drop_last_;
  std::mt19937_64 rng_;
  std::size_t epoch_count_ = 0;
};

using DataLoaderf = DataLoaderT<float>;
using DataLoaderd = DataLoaderT<double>;
using DataLoader = DataLoaderf;

} // namespace myelin::data
